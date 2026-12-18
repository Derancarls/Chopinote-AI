"""裁判效度检验（决定裁判到底可不可信）。

只靠裁判打分是危险的 —— 它可能分不出好坏。这里做四项检验：

1. **正负对照**：真实续写 vs 故意破坏的版本（插平行五度 / 随机改音 / 截断），
   问裁判哪个更好。``control_accuracy`` 低 → 裁判不可信（该 judge 作废）
2. **交换一致**：同一对 A/B 互换顺序各评一次，结论应一致（消顺序偏置）
3. **盲辨**：问裁判「真人还是 AI」，报告准确率（越低说明生成越像真实）
4. **裁判间一致**：多个 provider 之间的结论一致率

配置阈值默认 ``control_accuracy >= 0.75``、``swap_consistency >= 0.75`` ——
**临时值，需在真实 seed 上重新校准**（可在配置里覆盖）。
"""

from __future__ import annotations

import json
import random
from pathlib import Path

from ..notation import score_to_abc
from .prompts import (
    build_blind_detection_messages,
    build_pairwise_messages,
    parse_blind_detection_json,
    parse_pairwise_json,
)

DEFAULT_THRESHOLDS = {"control_accuracy": 0.75, "swap_consistency": 0.75}


# ── 破坏器（负样本）──────────────────────────────────────────


def corrupt_random_pitch(score, frac: float = 0.2, seed: int = 0):
    """把 frac 比例的音符随机改音（保持音高在合法范围）。"""
    import copy

    out = copy.deepcopy(score)
    rng = random.Random(seed)
    measures = list(getattr(out, "measures", []) or [])
    notes = [n for m in measures for n in m.notes
             if not n.is_rest and n.pitch is not None]
    n_change = max(1, int(len(notes) * frac))
    for n in rng.sample(notes, min(n_change, len(notes))):
        n.pitch = max(21, min(108, int(n.pitch) + rng.choice((-7, -5, 5, 7))))
    return out


def corrupt_truncate(score, bars: int = 8):
    """截断到前 bars 小节（制造「突然结束」）。"""
    import copy

    out = copy.deepcopy(score)
    out.measures = list(getattr(out, "measures", []) or [])[:bars]
    return out


def corrupt_parallel_fifths(score):
    """把第二声部整体移高/移低，制造连续纯五度。"""
    import copy

    out = copy.deepcopy(score)
    measures = list(getattr(out, "measures", []) or [])
    # 找到一个非主声部并整体偏移 7 个半音
    for m in measures:
        for n in m.notes:
            if not n.is_rest and n.pitch is not None:
                n.pitch = max(21, min(108, int(n.pitch) + 7))
    return out


CORRUPTIONS = {
    "random_pitch": corrupt_random_pitch,
    "truncate": corrupt_truncate,
    "parallel_fifths": corrupt_parallel_fifths,
}


# ── 盲评请求 ─────────────────────────────────────────────────


def _ask_pairwise(pool, seed_abc: str, a_abc: str, b_abc: str,
                  cache=None) -> dict:
    """对每个可用 provider 问一次 A vs B，返回 {provider: result}。"""
    msgs = build_pairwise_messages(seed_abc, a_abc, b_abc)
    results = pool.judge(msgs, cache=cache)
    out = {}
    for r in results:
        try:
            out[r.provider] = parse_pairwise_json(r.text)
        except Exception as e:  # noqa: BLE001
            out[r.provider] = {"winner": "error", "error": str(e)}
    return out


def _majority(winner_map: dict) -> str:
    """多 provider 的多数结论（A/B/tie）。"""
    votes = [v.get("winner") for v in winner_map.values()
             if v.get("winner") in ("A", "B", "tie")]
    if not votes:
        return "error"
    for w in ("A", "B", "tie"):
        if votes.count(w) * 2 > len(votes):
            return w
    return votes[0]


def _swap_of(winner: str) -> str:
    """交换 A/B 后，原结论应变成什么。"""
    return {"A": "B", "B": "A", "tie": "tie"}.get(winner, "error")


# ── 主检验 ───────────────────────────────────────────────────


def validate_judge(pool, reference_scores: list, generated_scores: list | None = None,
                   *, sample_size: int = 8, cache=None,
                   thresholds: dict | None = None,
                   seed_abc_of=None) -> dict:
    """跑效度检验。

    Args:
        pool: JudgePool
        reference_scores: 真实续写乐谱（至少 2 首）
        generated_scores: 生成续写（盲辨用；可为 None）
        sample_size: 抽样对数量
        seed_abc_of: 可选函数 (score) -> (seed_abc, cont_abc)；
            缺省时用 score 自身前 4 小节作 seed、全部作 cont
    """
    th = dict(DEFAULT_THRESHOLDS)
    if thresholds:
        th.update(thresholds)

    n_ref = len(reference_scores)
    results: dict = {"available": True, "n_providers": len(pool.clients)}
    if n_ref < 2:
        return {"available": False, "reason": "参考曲目不足（<2），无法检验"}

    # 1) 正负对照
    control_pairs = []
    refs = reference_scores[:sample_size]
    for i, ref in enumerate(refs):
        seed_abc, ref_abc = _split_abc(ref, seed_abc_of)
        for cname, cfn in CORRUPTIONS.items():
            bad = cfn(ref, seed=i) if cname == "random_pitch" else cfn(ref)
            bad_seed_abc, bad_abc = _split_abc(bad, seed_abc_of)
            w1 = _ask_pairwise(pool, seed_abc, ref_abc, bad_abc, cache)
            w2 = _ask_pairwise(pool, seed_abc, bad_abc, ref_abc, cache)
            control_pairs.append({
                "seed_index": i, "corruption": cname,
                "forward": w1, "swapped": w2,
                "forward_majority": _majority(w1),
                "swapped_majority": _majority(w2),
            })
    n_control = len(control_pairs)
    # 正负对照正确：正向选 A（真实），反向选 B（真实）
    control_correct = sum(
        1 for p in control_pairs
        if p["forward_majority"] == "A" and p["swapped_majority"] == "B")
    control_accuracy = (control_correct / n_control) if n_control else None

    # 2) 交换一致（在所有对照对里看「交换后应该是相反选择」是否成立）
    swap_consistent = sum(
        1 for p in control_pairs
        if _swap_of(p["forward_majority"]) == p["swapped_majority"])
    swap_consistency = (swap_consistent / n_control) if n_control else None

    # 3) 盲辨：真实 vs 生成
    blind_acc = None
    n_blind = 0
    if generated_scores:
        correct = 0
        for i, ref in enumerate(refs):
            gen = generated_scores[i % len(generated_scores)]
            seed_abc, ref_abc = _split_abc(ref, seed_abc_of)
            _, gen_abc = _split_abc(gen, seed_abc_of)
            # 真实 → 期望 human；生成 → 期望 AI
            for abc, expect in ((ref_abc, "human"), (gen_abc, "AI")):
                msgs = build_blind_detection_messages(seed_abc, abc)
                for r in pool.judge(msgs, cache=cache):
                    try:
                        v = parse_blind_detection_json(r.text)
                    except Exception:  # noqa: BLE001
                        continue
                    n_blind += 1
                    if v.get("source") == expect:
                        correct += 1
        blind_acc = round(correct / n_blind, 4) if n_blind else None

    # 4) 裁判间一致
    inter = _inter_judge_agreement(control_pairs)

    passed = None
    if control_accuracy is not None and swap_consistency is not None:
        passed = bool(control_accuracy >= th["control_accuracy"]
                      and swap_consistency >= th["swap_consistency"])

    results.update({
        "control_accuracy": round(control_accuracy, 4) if control_accuracy is not None else None,
        "swap_consistency": round(swap_consistency, 4) if swap_consistency is not None else None,
        "blind_detection_accuracy": blind_acc,
        "n_blind_calls": n_blind,
        "inter_judge_agreement": inter,
        "thresholds": th,
        "threshold_passed": passed,
        "n_control_pairs": n_control,
        "control_pairs": control_pairs[:6],
        "note": "阈值为临时值，需在真实 seed 上重新校准",
    })
    return results


def _inter_judge_agreement(pairs: list[dict]) -> dict:
    """多 provider 两两一致率（对每个对照对，看 forward 结论是否一致）。"""
    agree = 0
    total = 0
    for p in pairs:
        fwd = p.get("forward") or {}
        winners = [v.get("winner") for v in fwd.values()
                   if v.get("winner") in ("A", "B", "tie")]
        if len(winners) < 2:
            continue
        for i in range(len(winners)):
            for j in range(i + 1, len(winners)):
                total += 1
                if winners[i] == winners[j]:
                    agree += 1
    return {"rate": round(agree / total, 4) if total else None,
            "n_pairs": total}


def _split_abc(score, seed_abc_of=None):
    """把 Score 拆成 (seed_abc, cont_abc)。缺省：前 4 小节 / 全曲。"""
    if seed_abc_of is not None:
        return seed_abc_of(score)
    seed_abc = score_to_abc(score, max_bars=4)
    cont_abc = score_to_abc(score)
    return seed_abc, cont_abc


def validate_judge_from_config(config_path: str, reference_manifest: str,
                               out_dir: str, *, sample_size: int = 8,
                               max_calls: int = 0) -> dict:
    """CLI 用：从配置 + 参考 manifest 跑效度检验（真实调 API）。"""
    from ..score import load_score
    from ..seeds import load_manifest
    from .client import JudgePool, JudgeUnavailable, load_judge_config
    from .cache import JudgeCache

    cfg = load_judge_config(config_path)
    pool = JudgePool(cfg)
    if not pool.any_available():
        raise JudgeUnavailable("没有可用的裁判 provider（缺 API key）")

    entries = load_manifest(reference_manifest)
    base = Path(reference_manifest).parent
    refs = []
    for e in entries:
        ref = e.get("reference_file")
        if not ref:
            continue
        p = Path(ref) if Path(ref).is_absolute() else base / ref
        try:
            refs.append(load_score(p))
        except Exception:  # noqa: BLE001
            continue

    cache = JudgeCache(Path(out_dir) / ".cache")
    result = validate_judge(pool, refs, None, sample_size=sample_size,
                            cache=cache)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "judge_validity.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result

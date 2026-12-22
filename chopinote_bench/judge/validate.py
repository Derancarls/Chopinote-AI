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

# Seed 小节数：与 bench 的续写任务定义一致（seed = 前 4 小节）。
SEED_BARS = 4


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


class CorruptionError(Exception):
    """负样本构造失败：无法在给定的 Score 上可靠制造目标违规。"""


def corrupt_parallel_fifths(score):
    """构造一个**确实**含平行纯五度的负样本。

    旧实现对全部非休止音符统一 +7 半音：所有声部一起移动，音程关系被完整
    保留，因此**不会**制造平行五度（实测违规数为 0），负样本是无效的。

    新策略（只改一个声部的两个音符）：
      1. 按 bench 检测器 ``check_parallel_fifths_score`` 的口径选两个声部
         ``(low, high)``——注意它用的是 ``separate_voices`` 的分组结果，
         未必等于 ``Note.voice``，所以这里**按同样的分组**定位音符对象，
         只改 ``high``，``low`` 完全不动；
      2. 找连续两小节 ``(m1, m2)``，两小节里两个声部都有非休止音符；
      3. 把 ``high`` 在 m1 / m2 的最低音分别改成与 ``low`` 构成纯五度的音
         （``low ± 7``），于是连续两小节都构成纯五度；
      4. 两次移动方向一致且都非零 —— 同向平行；
      5. 用 bench 的 ``check_parallel_fifths_score`` 验证，构造后必须真的有
         违规，否则抛 ``CorruptionError``（绝不返回看似成功实则无效的 Score）。

    只修改被选中的那两个音符，其余声部与小节原样保留（深拷贝，不改输入）。
    候选音高必须落在 [21, 108]；不满足则跳过该候选。

    Raises:
        CorruptionError: 单声部、找不到连续两小节可用音符、候选全部无法
            构成同向纯五度、或构造后检测不到违规时。
    """
    import copy

    from ..theory_rules import check_parallel_fifths_score

    LOW, HIGH = 21, 108
    out = copy.deepcopy(score)
    measures = list(getattr(out, "measures", []) or [])
    if not measures:
        raise CorruptionError("Score 没有小节，无法构造平行五度")

    # ── 按检测器口径定位音符对象 ──────────────────────────────
    # 检测器逐小节取「该声部的 min(pitch)」，因此只需改动每小节该声部的最低音。
    # 分组规则与 separate_voices 一致：有 voice>1 的音符 → 直接按 Note.voice；
    # 否则按 staff 分组、再按中位数拆低/高两条。两种情况都归一到
    # 「小节号 → 最低音音符对象」的映射。
    pitched = [n for m in measures for n in m.notes
               if not n.is_rest and n.pitch is not None]
    if not pitched:
        raise CorruptionError("Score 没有带音高的非休止音符")

    # 检测器按「非休止音符」判断是否有 voice 标记（不看 pitch 是否为 None），
    # 这里必须同口径，否则分组会与检测器不一致。
    has_voice_info = any(n.voice > 1 for m in measures for n in m.notes
                         if not n.is_rest)

    def _group_key(n):
        if has_voice_info:
            return ("voice", n.voice)
        return ("staff", n.staff)

    # 按「小节在 measures 列表中的下标」建索引：检测器逐小节按列表顺序推进，
    # 任一声部缺音就重置 prev_is_fifth，因此配对必须用**列表相邻**的小节，
    # 用小节号相邻会误配（跳号小节在检测器眼里不连续）。
    groups: dict = {}
    for idx, m in enumerate(measures):
        for n in m.notes:
            if n.is_rest or n.pitch is None:
                continue
            groups.setdefault(_group_key(n), {}).setdefault(idx, [])
            groups[_group_key(n)][idx].append(n)

    # 无 voice 信息时，一个 staff 可能同时含低/高两条旋律：按中位数拆开，
    # 保持与 separate_voices 相同的边界。
    if not has_voice_info:
        split: dict = {}
        for key, per_measure in groups.items():
            all_pitches = [n.pitch for ns in per_measure.values() for n in ns]
            if len(all_pitches) < 4:
                split[key] = per_measure
                continue
            median = sorted(all_pitches)[len(all_pitches) // 2]
            low_part = {i: [n for n in ns if n.pitch <= median]
                        for i, ns in per_measure.items()}
            high_part = {i: [n for n in ns if n.pitch > median]
                         for i, ns in per_measure.items()}
            low_part = {i: ns for i, ns in low_part.items() if ns}
            high_part = {i: ns for i, ns in high_part.items() if ns}
            if low_part and high_part:
                split[(key[0], key[1], "low")] = low_part
                split[(key[0], key[1], "high")] = high_part
            else:
                split[key] = per_measure
        groups = split

    # 每组 → {小节下标: 该小节最低音的音符对象}
    def _min_note_map(per_measure):
        out_map = {}
        for i, ns in per_measure.items():
            out_map[i] = min(ns, key=lambda n: n.pitch)
        return out_map

    candidates = {k: _min_note_map(v) for k, v in groups.items()}
    candidates = {k: v for k, v in candidates.items() if v}
    if len(candidates) < 2:
        raise CorruptionError(
            f"需要至少两个声部才能构造平行五度，实际 {len(candidates)} 个")

    keys = sorted(candidates,
                  key=lambda k: min(n.pitch for n in candidates[k].values()))
    low_key, high_key = keys[-2], keys[-1]
    low_map, high_map = candidates[low_key], candidates[high_key]

    tried = 0
    for a in range(len(measures) - 1):
        b = a + 1
        if a not in low_map or a not in high_map:
            continue
        if b not in low_map or b not in high_map:
            continue
        na, nb = high_map[a], high_map[b]
        orig_a, orig_b = int(na.pitch), int(nb.pitch)
        low_a, low_b = int(low_map[a].pitch), int(low_map[b].pitch)
        tried += 1
        for target_a in (low_a + 7, low_a - 7):
            target_b = low_b + 7 if target_a > low_a else low_b - 7
            if not (LOW <= target_a <= HIGH and LOW <= target_b <= HIGH):
                continue
            # 同向平行：两声部的位移方向一致，且都不为零
            d_low = low_b - low_a
            d_high = target_b - target_a
            if d_low == 0 or d_high == 0:
                continue
            if (d_low > 0) != (d_high > 0):
                continue
            na.pitch, nb.pitch = target_a, target_b
            if check_parallel_fifths_score(out):
                return out
            na.pitch, nb.pitch = orig_a, orig_b

    raise CorruptionError(
        f"无法构造平行五度（检查 {tried} 组相邻小节）：找不到能同时满足纯五度、"
        f"同向移动且音高在 [{LOW}, {HIGH}] 内的位置")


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
                   seed_abc_of=None,
                   seed_abcs: list[str | None] | None = None) -> dict:
    """跑效度检验。

    Args:
        pool: JudgePool
        reference_scores: 真实续写乐谱（至少 2 首）
        generated_scores: 生成续写（盲辨用；可为 None）
        sample_size: 抽样对数量
        seed_abc_of: 可选函数 (score) -> (seed_abc, cont_abc)。传入时优先使用。
        seed_abcs: 与 ``reference_scores`` 按**位置**对齐的真实 seed ABC
            （来自 Reference Manifest 的 ``file``）。非 None 的位置用真实 seed，
            continuation 用整首续写（续写本身不含 seed）；None 的位置按
            ``SEED_BARS`` 切分，seed 与 continuation 严格不重叠。
            破坏版沿用同一个真实 seed，保证对照公平。
    """
    th = dict(DEFAULT_THRESHOLDS)
    if thresholds:
        th.update(thresholds)

    n_ref = len(reference_scores)
    results: dict = {"available": True, "n_providers": len(pool.clients)}
    if n_ref < 2:
        return {"available": False, "reason": "参考曲目不足（<2），无法检验"}

    def _real_seed(idx: int) -> str | None:
        if not seed_abcs or idx >= len(seed_abcs):
            return None
        return seed_abcs[idx]

    # 1) 正负对照
    control_pairs = []
    skipped_corruptions = []
    skipped_splits = []
    refs = reference_scores[:sample_size]
    for i, ref in enumerate(refs):
        real_seed = _real_seed(i)
        try:
            seed_abc, ref_abc = _split_abc(ref, seed_abc_of, seed_abc=real_seed)
        except SplitError as e:
            # 没有有效 continuation：明确记为 skipped，不拿含 seed 重复的
            # 整首去问裁判（那会评估到 seed 本身）
            skipped_splits.append({"seed_index": i, "reason": str(e)})
            continue
        for cname, cfn in CORRUPTIONS.items():
            try:
                bad = cfn(ref, seed=i) if cname == "random_pitch" else cfn(ref)
            except CorruptionError as e:
                # 构造不出有效负样本：明确记为 skipped，不拿无效样本去问裁判
                skipped_corruptions.append({
                    "seed_index": i, "corruption": cname, "reason": str(e)})
                continue
            try:
                bad_seed_abc, bad_abc = _split_abc(
                    bad, seed_abc_of, seed_abc=real_seed)
            except SplitError as e:
                # 破坏后小节数可能不足（truncate）→ 同样明确跳过
                skipped_corruptions.append({
                    "seed_index": i, "corruption": cname,
                    "reason": f"split: {e}"})
                continue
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
            real_seed = _real_seed(i)
            try:
                seed_abc, ref_abc = _split_abc(ref, seed_abc_of,
                                               seed_abc=real_seed)
                _, gen_abc = _split_abc(gen, seed_abc_of, seed_abc=real_seed)
            except SplitError:
                # 没有有效 continuation 的样本不参与盲辨（不重复评估 seed）
                continue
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
        # 构造不出有效负样本的对：不计入 control_accuracy，但必须可见
        "skipped_corruptions": skipped_corruptions,
        # 没有有效 continuation 的参考：不参与检验，但必须可见
        "skipped_splits": skipped_splits,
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


class SplitError(Exception):
    """Seed / Continuation 切分无效：没有可用的 continuation。"""


def slice_score(score, start: int, end: int | None = None):
    """按小节切出 ``[start, end)``，返回新的 Score（深拷贝，不改输入）。

    切的是**真实小节内容**（含全部声部、小节线、休止符），不是只改计数。
    拼接 ``slice_score(s, 0, k).measures + slice_score(s, k).measures`` 必须
    还原原 Score 的小节顺序与内容。
    """
    import copy

    out = copy.deepcopy(score)
    measures = list(getattr(out, "measures", []) or [])
    out.measures = measures[start:end]
    return out


def split_seed_continuation(score, seed_bars: int = SEED_BARS):
    """把 Score 切成 ``(seed_score, cont_score)``，两者**严格不重叠**。

    - seed = 前 ``seed_bars`` 小节（不足则取全部）；
    - cont = 第 ``seed_bars`` 小节**之后**的全部小节（不再包含 seed）。

    32 小节 → 4 + 28。不复制 seed、不填充虚构小节。

    Raises:
        SplitError: 小节数 <= ``seed_bars``，没有有效 continuation。
    """
    measures = list(getattr(score, "measures", []) or [])
    n = len(measures)
    k = min(int(seed_bars), n)
    if n <= int(seed_bars):
        raise SplitError(
            f"Score 只有 {n} 小节，不多于 seed 的 {seed_bars} 小节，"
            f"没有有效 continuation")
    return slice_score(score, 0, k), slice_score(score, k)


def _split_abc(score, seed_abc_of=None, seed_bars: int = SEED_BARS,
               seed_abc: str | None = None):
    """把 Score 拆成 ``(seed_abc, cont_abc)``，seed 与 continuation 不重叠。

    旧实现：``seed_abc = score_to_abc(score, max_bars=4)``、
    ``cont_abc = score_to_abc(score)`` —— continuation 是**整首**，seed 在里面
    重复出现，裁判实际比较的内容与「续写」定义不一致。

    现在按小节真正切开：seed = 前 ``seed_bars`` 小节，cont = 之后的全部小节。

    Args:
        score: bench ``Score``。
        seed_abc_of: 可选函数 ``(score) -> (seed_abc, cont_abc)``，优先级最高
            （保留旧接口）。
        seed_bars: seed 小节数，默认 ``SEED_BARS``（4）。
        seed_abc: 显式给定的 seed ABC（来自 Reference Manifest 的**真实 seed**）。
            续写本身不含 seed，此时 continuation 用整首 score，不自行重新划分。

    Returns:
        ``(seed_abc, cont_abc)``

    Raises:
        SplitError: 没有有效 continuation（见 ``split_seed_continuation``）。
    """
    if seed_abc_of is not None:
        return seed_abc_of(score)
    if seed_abc is not None:
        return seed_abc, score_to_abc(score)
    seed_score, cont_score = split_seed_continuation(score, seed_bars)
    return score_to_abc(seed_score), score_to_abc(cont_score)


def _seed_abc_of_from_manifest(entries: list[dict], base: Path):
    """按 manifest 的真实 seed 建立 ``seed_id -> seed_abc`` 映射。

    manifest 每条记录同时带 ``file``（真实 seed，固定 ``SEED_BARS`` 小节）与
    ``reference_file``（真实续写）。续写本身**不含** seed，所以直接用真实 seed
    作 seed、整首续写作 continuation，不自行重新划分。

    返回 ``(seed_abc_by_id, n_mapped)``：键是 manifest 的 ``seed_id``（不是
    Score 对象的 ``id()`` —— 调用方重新 ``load_score`` 后对象不同，按对象
    标识查表必然落空）。
    """
    from ..score import load_score

    seed_abc_by_id: dict[str, str] = {}
    for e in entries:
        seed_file = e.get("file")
        seed_id = e.get("seed_id")
        if not seed_file or not seed_id:
            continue
        sp = Path(seed_file) if Path(seed_file).is_absolute() else base / seed_file
        try:
            seed_score = load_score(sp)
        except Exception:  # noqa: BLE001
            continue
        seed_abc_by_id[str(seed_id)] = score_to_abc(seed_score)

    return seed_abc_by_id, len(seed_abc_by_id)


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
    ref_seed_ids = []
    for e in entries:
        ref = e.get("reference_file")
        if not ref:
            continue
        p = Path(ref) if Path(ref).is_absolute() else base / ref
        try:
            refs.append(load_score(p))
        except Exception:  # noqa: BLE001
            continue
        ref_seed_ids.append(str(e.get("seed_id") or ""))

    # 优先用 manifest 的真实 seed（续写本身不含 seed，无需重新划分）
    seed_abc_by_id, n_mapped = _seed_abc_of_from_manifest(entries, base)
    seed_abcs = [seed_abc_by_id.get(sid) for sid in ref_seed_ids]

    cache = JudgeCache(Path(out_dir) / ".cache")
    result = validate_judge(pool, refs, None, sample_size=sample_size,
                            cache=cache, seed_abcs=seed_abcs)
    result["n_manifest_seed_mappings"] = n_mapped
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "judge_validity.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result

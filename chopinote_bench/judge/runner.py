"""把 LLM 裁判接入评测流程（L5）。

- 无配置 / 无 API key → ``available: false, reason``（不伪造分数）
- 绝对打分：对每个 seed 抽样 k 个续写，按 5 个维度打 1–5 分
- 成对比较：续写 vs 参考（真实），**A/B 双向各评一次**（交换顺序消偏置）
- 结果按 provider 汇总，同时给 ``inter_judge_agreement``
"""

from __future__ import annotations

from ..notation import score_to_abc
from .prompts import (
    DIMENSIONS,
    build_absolute_messages,
    build_pairwise_messages,
    parse_absolute_json,
    parse_pairwise_json,
)


def _dim_names() -> list[str]:
    return [k for k, _ in DIMENSIONS]


def evaluate_with_judge(parsed: list[dict], seed_scores: dict,
                        reference_scores: list | None, judge_config,
                        *, judge_k: int = 1, max_calls: int = 0,
                        debate: bool = False) -> dict:
    """L5 主入口。``judge_config`` 可为 None（用默认 DeepSeek）或 yaml 路径。

    ``debate=True`` → 成对比较走多角色/辩论式（`judge.debate.evaluate_debate`）；
    绝对评分仍是单 prompt。
    """
    try:
        from .client import JudgePool, JudgeUnavailable, load_judge_config
    except Exception as e:  # noqa: BLE001
        return {"available": False, "reason": f"judge_import_failed: {e}"}
    try:
        cfg = load_judge_config(judge_config) if judge_config else load_judge_config(None)
        pool = JudgePool(cfg)
    except Exception as e:  # noqa: BLE001
        return {"available": False, "reason": f"judge_config_error: {e}"}

    if not pool.any_available():
        return {"available": False,
                "reason": "missing_api_key",
                "providers": [p["name"] for p in cfg.get("providers") or []]}

    cache = None
    try:
        from .cache import JudgeCache
        cache = JudgeCache("benchmarks/.cache/judge")
    except Exception:  # noqa: BLE001
        cache = None

    n_calls = 0
    call_limit = int(max_calls or 0)

    def _limit_reached() -> bool:
        return call_limit > 0 and n_calls >= call_limit

    # 每个 seed 取前 judge_k 个样本做绝对打分
    by_seed: dict[str, list[dict]] = {}
    for p in parsed:
        by_seed.setdefault(p["seed_id"], []).append(p)
    for sid in by_seed:
        by_seed[sid].sort(key=lambda x: int(x["k"]))
        by_seed[sid] = by_seed[sid][:max(1, judge_k)]

    abs_scores: dict[str, list[int]] = {d: [] for d in _dim_names()}
    abs_rationales: list[str] = []
    absolute_errors = 0

    for sid, items in by_seed.items():
        seed_score = seed_scores.get(sid)
        if seed_score is None:
            continue
        seed_abc = score_to_abc(seed_score, max_bars=4)
        for it in items:
            if _limit_reached():
                break
            cont_abc = score_to_abc(it["score"])
            msgs = build_absolute_messages(seed_abc, cont_abc)
            n_calls += 1
            try:
                results = pool.judge(msgs, cache=cache)
            except JudgeUnavailable as e:
                absolute_errors += 1
                continue
            for r in results:
                try:
                    v = parse_absolute_json(r.text)
                except Exception:  # noqa: BLE001
                    absolute_errors += 1
                    continue
                for d in _dim_names():
                    abs_scores[d].append(int(v["scores"][d]))
                if v.get("rationale"):
                    abs_rationales.append(v["rationale"][:300])

    # 成对比较 vs 参考（A/B 双向）
    pairwise = {"win": 0, "tie": 0, "loss": 0, "n": 0,
                "inconsistent": 0}
    inconsistent_pairs = []
    debate_block = None
    if debate and reference_scores and parsed:
        from .debate import evaluate_debate
        debate_result = evaluate_debate(
            parsed, seed_scores, reference_scores, judge_config,
            debate_rounds=1, max_calls=call_limit - n_calls,
            cache=cache)
        if debate_result.get("available"):
            pairwise = debate_result.get("pairwise") or pairwise
            debate_block = {
                "roles": debate_result.get("roles"),
                "by_role": debate_result.get("by_role"),
                "debate": debate_result.get("debate"),
            }
            n_calls += int(debate_result.get("n_calls", 0))
        # 走辩论后不再走下面的普通成对比较
        return _finish_l5(pool, cfg, n_calls, call_limit, absolute,
                          pairwise, debate_block, abs_rationales,
                          absolute_errors)
    if reference_scores and parsed:
        n_ref = len(reference_scores)
        refs = reference_scores[:n_ref]
        for idx, it in enumerate(parsed):
            if _limit_reached():
                break
            seed_score = seed_scores.get(it["seed_id"])
            if seed_score is None:
                continue
            ref = refs[idx % len(refs)]
            seed_abc = score_to_abc(seed_score, max_bars=4)
            gen_abc = score_to_abc(it["score"])
            ref_abc = score_to_abc(ref)

            outcomes = []
            for swap in (False, True):
                if _limit_reached():
                    break
                a, b = (ref_abc, gen_abc) if not swap else (gen_abc, ref_abc)
                msgs = build_pairwise_messages(seed_abc, a, b)
                n_calls += 1
                try:
                    results = pool.judge(msgs, cache=cache)
                except JudgeUnavailable:
                    continue
                for r in results:
                    try:
                        v = parse_pairwise_json(r.text)
                    except Exception:  # noqa: BLE001
                        continue
                    # 归一化到「生成 vs 参考」视角：
                    #   不交换时 A=参考 B=生成 → B 胜表示生成更好
                    #   交换时 A=生成 B=参考 → A 胜表示生成更好
                    w = v["winner"]
                    if w == "tie":
                        outcomes.append("tie")
                    elif (not swap and w == "B") or (swap and w == "A"):
                        outcomes.append("gen_better")
                    else:
                        outcomes.append("ref_better")
            if not outcomes:
                continue
            pairwise["n"] += 1
            if len(set(outcomes)) > 1:
                pairwise["inconsistent"] += 1
                inconsistent_pairs.append(idx)
            gen_better = sum(1 for o in outcomes if o == "gen_better")
            ref_better = sum(1 for o in outcomes if o == "ref_better")
            if gen_better > ref_better:
                pairwise["win"] += 1
            elif ref_better > gen_better:
                pairwise["loss"] += 1
            else:
                pairwise["tie"] += 1

    from ..report import mean_std

    absolute = {d: mean_std(abs_scores[d]) for d in _dim_names()}
    n_pair = pairwise["n"]
    pairwise["win_rate"] = (round(
        (pairwise["win"] + 0.5 * pairwise["tie"]) / n_pair, 6)
        if n_pair else None)
    pairwise["swap_inconsistency_rate"] = (round(
        pairwise["inconsistent"] / n_pair, 6) if n_pair else None)

    return _finish_l5(pool, cfg, n_calls, call_limit, absolute,
                      pairwise, debate_block, abs_rationales,
                      absolute_errors)


def _finish_l5(pool, cfg, n_calls, call_limit, absolute, pairwise,
               debate_block, abs_rationales, absolute_errors) -> dict:
    """组装 L5 结果 dict。"""
    out = {
        "available": True,
        "providers": [c.name for c in pool.clients],
        "n_calls": n_calls,
        "max_calls": call_limit,
        "absolute": absolute,
        "absolute_errors": absolute_errors,
        "pairwise": pairwise,
        "rationales_sample": abs_rationales[:5],
        "usage": {"prompt_tokens": pool.usage.prompt_tokens,
                  "completion_tokens": pool.usage.completion_tokens},
    }
    if debate_block is not None:
        out["debate"] = debate_block
    return out

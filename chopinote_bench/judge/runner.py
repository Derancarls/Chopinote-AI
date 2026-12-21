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


def pair_with_references(parsed: list[dict], references) -> tuple[list[dict], dict]:
    """按 ``seed_id`` 为每个 generated item 配对参考续写（普通/辩论裁判共用）。

    ``references`` 可为 ``_load_reference_scores`` 的返回 dict（``by_seed`` +
    ``mode``），或旧的裸乐谱 list（视为 unpaired，没有 seed 信息）。

    Returns:
        ``pairs``: 每项 ``{"item", "ref", "ref_seed_id"}``，仅含成功配对的样本；
        ``summary``: ``{"n_total", "n_matched", "n_unmatched", "n_missing_seed",
        "unmatched_seed_ids", "mode"}``。

    匹配只看 ``seed_id``，与 parsed / manifest 的顺序和 K 的排列无关；
    没有参考的 seed 不会被其他 seed 的参考补位。
    """
    by_seed = {}
    mode = "unpaired"
    if isinstance(references, dict):
        by_seed = dict(references.get("by_seed") or {})
        mode = references.get("mode") or "unpaired"
    elif references:
        # 旧式裸列表：无 seed 信息，不能做严格配对
        by_seed = {}
        mode = "unpaired"

    pairs: list[dict] = []
    unmatched_seed_ids: set[str] = set()
    n_missing_seed = 0
    for it in parsed:
        sid = it.get("seed_id")
        ref = by_seed.get(sid)
        if ref is None:
            if sid is None:
                n_missing_seed += 1
            else:
                unmatched_seed_ids.add(sid)
            continue
        pairs.append({"item": it, "ref": ref, "ref_seed_id": sid})
    return pairs, {
        "n_total": len(parsed),
        "n_matched": len(pairs),
        "n_unmatched": len(parsed) - len(pairs),
        "n_missing_seed": n_missing_seed,
        "unmatched_seed_ids": sorted(unmatched_seed_ids),
        "mode": mode,
    }


def evaluate_with_judge(parsed: list[dict], seed_scores: dict,
                        references, judge_config,
                        *, judge_k: int = 1, max_calls: int = 0,
                        debate: bool = False) -> dict:
    """L5 主入口。``judge_config`` 可为 None（用默认 DeepSeek）或 yaml 路径。

    ``references``：``_load_reference_scores`` 的返回 dict（按 seed_id 配对）；
    传入裸乐谱 list 时视为 unpaired（无 seed 信息，不能做严格配对）。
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

    # 绝对分在分支分叉之前构造：普通 / 辩论两条路径共用同一份真实打分
    from ..report import mean_std

    absolute = {d: mean_std(abs_scores[d]) for d in _dim_names()}

    # 成对比较 vs 参考：按 seed_id 配对（普通 / 辩论共用同一规则）
    pairwise = {"win": 0, "tie": 0, "loss": 0, "n": 0,
                "inconsistent": 0}
    inconsistent_pairs = []
    debate_block = None
    pairs, ref_summary = pair_with_references(parsed, references)
    debate_providers: list[str] = []
    if pairs and parsed:
        if debate:
            from .debate import evaluate_debate
            debate_result = evaluate_debate(
                parsed, seed_scores, references, judge_config,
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
                debate_providers = _merge_debate_usage(pool, debate_result)
            else:
                pairwise = _finalize_pairwise(pairwise)
            # 走辩论后不再走下面的普通成对比较
            return _finish_l5(pool, cfg, n_calls, call_limit, absolute,
                              pairwise, debate_block, abs_rationales,
                              absolute_errors, ref_summary,
                              extra_providers=debate_providers)
        for idx, pr in enumerate(pairs):
            it = pr["item"]
            if _limit_reached():
                break
            seed_score = seed_scores.get(it["seed_id"])
            if seed_score is None:
                continue
            ref = pr["ref"]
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

    pairwise = _finalize_pairwise(pairwise)
    return _finish_l5(pool, cfg, n_calls, call_limit, absolute,
                      pairwise, debate_block, abs_rationales,
                      absolute_errors, ref_summary)


def _finalize_pairwise(pairwise: dict) -> dict:
    """补上 win_rate / swap_inconsistency_rate（普通 / 辩论路径同一口径）。"""
    out = dict(pairwise)
    n_pair = out["n"]
    out["win_rate"] = (round(
        (out["win"] + 0.5 * out["tie"]) / n_pair, 6) if n_pair else None)
    out["swap_inconsistency_rate"] = (round(
        out["inconsistent"] / n_pair, 6) if n_pair else None)
    return out


def _merge_debate_usage(pool, debate_result: dict) -> list[str]:
    """把辩论裁判内层 pool 的 token usage 并入外层 pool，返回辩论侧 providers。

    ``evaluate_debate`` 自己构造 ``JudgePool``，所有辩论调用的 token 记在
    那个内层对象上；不合并的话 ``_finish_l5`` 报出的 usage 会漏掉整段辩论。
    """
    from .client import JudgeUsage

    inner = debate_result.get("usage")
    if isinstance(inner, dict):
        u = JudgeUsage(prompt_tokens=int(inner.get("prompt_tokens", 0)),
                       completion_tokens=int(inner.get("completion_tokens", 0)))
        pool.usage.add(u)
    return [str(n) for n in debate_result.get("providers") or []]


def _finish_l5(pool, cfg, n_calls, call_limit, absolute, pairwise,
               debate_block, abs_rationales, absolute_errors,
               reference_pairing: dict | None = None,
               extra_providers: list[str] | None = None) -> dict:
    """组装 L5 结果 dict。"""
    providers = [c.name for c in pool.clients]
    for name in extra_providers or []:
        if name not in providers:
            providers.append(name)
    out = {
        "available": True,
        "providers": providers,
        "n_calls": n_calls,
        "max_calls": call_limit,
        "absolute": absolute,
        "absolute_errors": absolute_errors,
        "pairwise": pairwise,
        "rationales_sample": abs_rationales[:5],
        "usage": {"prompt_tokens": pool.usage.prompt_tokens,
                  "completion_tokens": pool.usage.completion_tokens},
    }
    if reference_pairing is not None:
        out["reference_pairing"] = reference_pairing
    if debate_block is not None:
        out["debate"] = debate_block
    return out

"""多角色 / 辩论式 LLM 裁判（v1.1，参考 TAMJ 多智能体评审思路）。

- 每个角色（``DEFAULT_ROLES``）对同一对续写独立裁决一次（A/B 双向各一次）
- ``debate_rounds ≥ 1`` 时，每个角色再带着其他角色首轮结论辩论一次，
  给出最终裁决
- 汇总：每对取**多数票**（角色首轮结论）→ win/tie/loss；同时按角色分别
  报告（`by_role`），并给出辩论改变了多少裁决（`changed_verdict_rate`）

无 key / 无 provider → 沿用 ``JudgeUnavailable``（不伪造分数）。
全部测试用 FakeClient，不发真实请求。
"""

from __future__ import annotations

from ..notation import score_to_abc
from .prompts import (
    DEFAULT_ROLES,
    build_debate_messages,
    build_role_pairwise_messages,
    parse_pairwise_json,
)


# W4.9: 多数票的**统一标签空间** = gen_better / ref_better / tie。
# 调用方（`_normalize_to_gen_side`）产出的就是这三个标签；旧 `_majority`
# 只认 "A"/"B"/"tie"，于是每一对都返回 "error"（`first_verdicts` 全空、
# 辩论轮直接跳过、汇总里的 win/tie/loss 恒 0）。
_MAJORITY_LABELS = ("gen_better", "ref_better", "tie")


def _majority(winners: list[str]) -> str:
    """多数票（gen_better/ref_better/tie）；平票取票数最多者（稳定 tie-break）。"""
    votes = [w for w in winners if w in _MAJORITY_LABELS]
    if not votes:
        return "error"
    for w in _MAJORITY_LABELS:
        if votes.count(w) * 2 > len(votes):
            return w
    # 无绝对多数 → 取票数最多的（稳定 tie-break）
    counts = {w: votes.count(w) for w in _MAJORITY_LABELS}
    return max(counts, key=lambda w: (counts[w], -_MAJORITY_LABELS.index(w)))


def _normalize_to_gen_side(winner: str, swap: bool) -> str | None:
    """把 A/B 视角归一化为「生成 vs 参考」视角。

    - 不交换：A=参考, B=生成 → B 胜表示生成更好
    - 交换：A=生成, B=参考 → A 胜表示生成更好
    """
    if winner == "tie":
        return "tie"
    if (not swap and winner == "B") or (swap and winner == "A"):
        return "gen_better"
    if (not swap and winner == "A") or (swap and winner == "B"):
        return "ref_better"
    return None


def evaluate_debate(parsed: list[dict], seed_scores: dict,
                    references, judge_config,
                    *, debate_rounds: int = 1, max_calls: int = 0,
                    roles: list[str] | None = None,
                    cache=None) -> dict:
    """跑多角色/辩论式成对比较。

    参考续写按 ``seed_id`` 配对（与普通裁判共用了
    ``judge.runner.pair_with_references``），不按列表顺序取模。

    Returns:
        ``{"available": True, "providers", "roles", "n_calls",
        "pairwise": {win, tie, loss, n, win_rate, swap_inconsistency_rate},
        "by_role": {role: {win, tie, loss, n, win_rate}},
        "debate": {rounds, changed_verdict_rate, n_pairs},
        "reference_pairing": {...},
        "usage": {...}}``
    """
    from .client import JudgePool, JudgeUnavailable, load_judge_config
    from .runner import pair_with_references

    try:
        cfg = load_judge_config(judge_config) if judge_config else load_judge_config(None)
        pool = JudgePool(cfg)
    except Exception as e:  # noqa: BLE001
        return {"available": False, "reason": f"judge_config_error: {e}"}

    if not pool.any_available():
        return {"available": False, "reason": "missing_api_key",
                "providers": [p["name"] for p in cfg.get("providers") or []]}

    if cache is None:
        try:
            from .cache import JudgeCache
            cache = JudgeCache("benchmarks/.cache/judge")
        except Exception:  # noqa: BLE001
            cache = None

    role_names = list(roles or DEFAULT_ROLES.keys())
    pairs, ref_summary = pair_with_references(parsed, references)
    if not pairs:
        return {"available": False, "reason": "no_reference_for_pairwise",
                "providers": [c.name for c in pool.clients],
                "roles": role_names,
                "reference_pairing": ref_summary}

    n_calls = 0
    call_limit = int(max_calls or 0)

    def _limit() -> bool:
        return call_limit > 0 and n_calls >= call_limit

    pairwise = {"win": 0, "tie": 0, "loss": 0, "n": 0, "inconsistent": 0}
    by_role: dict[str, dict] = {
        r: {"win": 0, "tie": 0, "loss": 0, "n": 0} for r in role_names}
    changed_pairs = 0
    debated_pairs = 0

    for pr in pairs:
        if _limit():
            break
        it = pr["item"]
        seed_score = seed_scores.get(it["seed_id"])
        if seed_score is None:
            continue
        ref = pr["ref"]
        seed_abc = score_to_abc(seed_score, max_bars=4)
        gen_abc = score_to_abc(it["score"])
        ref_abc = score_to_abc(ref)

        # ── 首轮：每个角色 A/B 双向 ──
        first_round: dict[str, list[str]] = {r: [] for r in role_names}
        for swap in (False, True):
            if _limit():
                break
            a, b = (ref_abc, gen_abc) if not swap else (gen_abc, ref_abc)
            for role in role_names:
                if _limit():
                    break
                msgs = build_role_pairwise_messages(seed_abc, a, b, role)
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
                    norm = _normalize_to_gen_side(v["winner"], swap)
                    if norm:
                        first_round[role].append(norm)

        # 首轮结论（每角色多数）
        first_verdicts: dict[str, str] = {
            r: _majority(first_round[r]) for r in role_names
            if first_round[r]}

        # ── 辩论轮 ──
        final_verdicts = dict(first_verdicts)
        if debate_rounds >= 1 and len(first_verdicts) >= 2:
            debated_pairs += 1
            for _round in range(debate_rounds):
                new_verdicts = {}
                for role in role_names:
                    if role not in first_verdicts:
                        continue
                    peers = [
                        {"role": other, "winner": v,
                         "rationale": ""}
                        for other, v in (final_verdicts.items())
                        if other != role]
                    if not peers:
                        continue
                    if _limit():
                        break
                    # 辩论时固定 A=参考 B=生成（简化：单向）
                    msgs = build_debate_messages(
                        seed_abc, ref_abc, gen_abc, role, peers)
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
                        norm = _normalize_to_gen_side(v["winner"], False)
                        if norm:
                            new_verdicts[role] = norm
                if new_verdicts:
                    final_verdicts.update(new_verdicts)
            if final_verdicts != first_verdicts:
                changed_pairs += 1

        # ── 汇总 ──
        final_list = [v for v in final_verdicts.values() if v in
                      ("gen_better", "ref_better", "tie")]
        if not final_list:
            continue
        pairwise["n"] += 1
        if len(set(final_list)) > 1:
            pairwise["inconsistent"] += 1
        gb = sum(1 for v in final_list if v == "gen_better")
        rb = sum(1 for v in final_list if v == "ref_better")
        if gb > rb:
            pairwise["win"] += 1
        elif rb > gb:
            pairwise["loss"] += 1
        else:
            pairwise["tie"] += 1

        # 按角色统计（用最终裁决）
        for role, v in final_verdicts.items():
            if v not in ("gen_better", "ref_better", "tie"):
                continue
            by_role[role]["n"] += 1
            if v == "gen_better":
                by_role[role]["win"] += 1
            elif v == "ref_better":
                by_role[role]["loss"] += 1
            else:
                by_role[role]["tie"] += 1

    n_pair = pairwise["n"]
    pairwise["win_rate"] = (round(
        (pairwise["win"] + 0.5 * pairwise["tie"]) / n_pair, 6)
        if n_pair else None)
    pairwise["swap_inconsistency_rate"] = (round(
        pairwise["inconsistent"] / n_pair, 6) if n_pair else None)
    for role in role_names:
        rn = by_role[role]["n"]
        by_role[role]["win_rate"] = (round(
            (by_role[role]["win"] + 0.5 * by_role[role]["tie"]) / rn, 6)
            if rn else None)

    return {
        "available": True,
        "providers": [c.name for c in pool.clients],
        "roles": role_names,
        "n_calls": n_calls,
        "max_calls": call_limit,
        "pairwise": pairwise,
        "by_role": by_role,
        "reference_pairing": ref_summary,
        "debate": {
            "rounds": int(debate_rounds),
            "n_pairs": debated_pairs,
            "changed_verdict_rate": (round(changed_pairs / debated_pairs, 6)
                                     if debated_pairs else None),
        },
        "usage": {"prompt_tokens": pool.usage.prompt_tokens,
                  "completion_tokens": pool.usage.completion_tokens},
    }

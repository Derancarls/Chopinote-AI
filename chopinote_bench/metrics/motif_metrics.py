"""动机多样性 `motif_diversity`（L3 子块 3）。

核心原则：**多样性不能只看一个数**（随机噪声的「多样性」也最高）。丰富度
（ttr / 熵 / 每小节类型数）与重复/结构（重复率 / 长程率 / 间隔 / 变形率）
必须成对报告。

定义（v1.1 冻结）：
- 声部序列：按 ``(staff, voice)`` 收集 ``(bar_position, pitch)``，
  ``bar_position = measure_index + onset / measure_length``（连续，变拍号也成立）
- 动机类型 = 相邻 ``MOTIF_N=4`` 音的有符号音程元组 ``(Δ1,Δ2,Δ3)``（移调不变）
- 变形：倒影 I = ``(-d1,-d2,-d3)``；逆行 R = ``(-d3,-d2,-d1)``；
  逆行倒影 RI = ``(d3,d2,d1)``

指标（见 `evaluate_motif_diversity`）：
`n_motif_types` / `n_motif_occurrences` / `motif_ttr` / `motif_norm_entropy` /
`motif_types_per_bar` / `motif_repetition_rate` / `motif_long_range_rate` /
`motif_mean_recurrence_gap_bars` / `motif_transformation_rate` /
`longest_repeated_motif_notes`

跨样本多样性：`sample_motif_js`（同一 seed 的 K 个样本的动机类型分布两两 JS）。

数据门槛：全曲非休止音符 <4 → ``available:false, reason:"too_few_notes"``；
否则 available（即使各声部都 <4 音 → occurrences=0，相关指标 None）。
"""

from __future__ import annotations

import math
from collections import Counter

from ..version import MOTIF_MIN_BAR_GAP, MOTIF_MAX_REPEAT_NOTES, MOTIF_N
from .beatgrid import measure_length_quarters

_EPS = 1e-9


# ── 声部序列 ─────────────────────────────────────────────────


def voice_sequences(score) -> dict[tuple[int, int], list[tuple[float, int]]]:
    """按 (staff, voice) 收集 ``(bar_position, pitch)``，按时间排序。

    ``bar_position`` = 小节顺序号 + 小节内 onset / 该小节长度（连续坐标）。
    同一位置的多个音（和弦）按音高排序以保持确定。
    """
    measures = list(getattr(score, "measures", []) or [])
    seqs: dict[tuple[int, int], list[tuple[float, int]]] = {}
    for mi, m in enumerate(measures):
        mlen = measure_length_quarters(getattr(m, "time_signature", (4, 4)))
        for n in m.notes:
            if n.is_rest or n.pitch is None:
                continue
            vkey = (int(getattr(n, "staff", 1) or 1),
                    int(getattr(n, "voice", 1) or 1))
            pos = float(mi) + float(n.onset) / max(mlen, _EPS)
            seqs.setdefault(vkey, []).append((pos, int(n.pitch)))
    for vkey in seqs:
        seqs[vkey].sort(key=lambda t: (t[0], t[1]))
    return seqs


def _intervals(pitches: list[int]) -> list[int]:
    """相邻音高差（半音）序列。"""
    return [pitches[i + 1] - pitches[i] for i in range(len(pitches) - 1)]


def _motif_types(seq: list[tuple[float, int]],
                 n: int = MOTIF_N) -> list[tuple[tuple[int, ...], float]]:
    """从 (bar_position, pitch) 序列提取动机类型。

    Returns: ``[(type_tuple, start_bar_position), ...]``；n 音窗口 → n-1 音程。
    """
    if len(seq) < n:
        return []
    out = []
    k = n - 1
    ivs = _intervals([p for _, p in seq])
    for i in range(len(ivs) - k + 1):
        out.append((tuple(ivs[i:i + k]), seq[i][0]))
    return out


def transformations(t: tuple[int, ...]) -> tuple[tuple[int, ...], ...]:
    """动机类型的三种变形：倒影 I、逆行 R、逆行倒影 RI。"""
    inv = tuple(-d for d in t)
    retro = tuple(reversed(t))
    retro_inv = tuple(reversed(inv))
    return inv, retro, retro_inv


# ── 单曲评估 ─────────────────────────────────────────────────


def evaluate_motif_diversity(score) -> dict:
    """对一首曲计算动机多样性（10 指标）。

    Returns:
        ``{"available": bool, "reason"?: str, ...指标...}``
    """
    measures = list(getattr(score, "measures", []) or [])
    n_bars = len(measures)
    n_notes = sum(1 for m in measures for n in m.notes
                  if not n.is_rest and n.pitch is not None)
    if n_notes < MOTIF_N:
        return {"available": False, "reason": "too_few_notes",
                "n_notes": n_notes}

    seqs = voice_sequences(score)

    # 收集全曲所有动机出现：(type, start_position)
    occurrences: list[tuple[tuple[int, ...], float]] = []
    for vkey, seq in seqs.items():
        occurrences.extend(_motif_types(seq))

    n_occ = len(occurrences)
    if n_occ == 0:
        return {
            "available": True,
            "n_notes": n_notes,
            "n_motif_types": 0,
            "n_motif_occurrences": 0,
            "motif_ttr": None,
            "motif_norm_entropy": None,
            "motif_types_per_bar": 0.0,
            "motif_repetition_rate": None,
            "motif_long_range_rate": None,
            "motif_mean_recurrence_gap_bars": None,
            "motif_transformation_rate": None,
            "longest_repeated_motif_notes": None,
            "note": "each_voice_fewer_than_4_notes",
        }

    type_counts: Counter = Counter(t for t, _ in occurrences)
    positions: dict[tuple[int, ...], list[float]] = {}
    for t, pos in occurrences:
        positions.setdefault(t, []).append(pos)
    for t in positions:
        positions[t].sort()

    n_types = len(type_counts)

    # 1) n_motif_types / 2) n_motif_occurrences（已在上面）
    # 3) motif_ttr
    motif_ttr = n_types / n_occ

    # 4) motif_norm_entropy
    if n_types <= 1:
        motif_norm_entropy = 0.0
    else:
        h = 0.0
        for c in type_counts.values():
            p = c / n_occ
            h -= p * math.log2(p)
        motif_norm_entropy = h / math.log2(n_types)

    # 5) motif_types_per_bar
    motif_types_per_bar = (n_types / n_bars) if n_bars else 0.0

    # 6) motif_repetition_rate：出现 ≥2 次类型的出现数占比
    repeated_occ = sum(c for c in type_counts.values() if c >= 2)
    motif_repetition_rate = repeated_occ / n_occ

    # 7) motif_long_range_rate：重复类型中，与前次间隔 ≥ MOTIF_MIN_BAR_GAP 的比例
    repeated_types = [t for t, c in type_counts.items() if c >= 2]
    gaps: list[float] = []
    for t in sorted(repeated_types):
        ps = positions[t]
        for i in range(1, len(ps)):
            gaps.append(ps[i] - ps[i - 1])
    long_range = [g for g in gaps if g >= MOTIF_MIN_BAR_GAP - 1e-9]
    motif_long_range_rate = (len(long_range) / len(gaps)) if gaps else None

    # 8) motif_mean_recurrence_gap_bars
    motif_mean_recurrence_gap_bars = (
        sum(gaps) / len(gaps) if gaps else None)

    # 9) motif_transformation_rate：重复类型中 I/R/RI 也出现的比例
    type_set = set(type_counts)
    transformed = 0
    for t in repeated_types:
        forms = transformations(t)
        if any(f in type_set for f in forms):
            transformed += 1
    motif_transformation_rate = (
        transformed / len(repeated_types) if repeated_types else None)

    # 10) longest_repeated_motif_notes
    longest_repeated = _longest_repeated_motif_notes(seqs)

    return {
        "available": True,
        "n_notes": n_notes,
        "n_motif_types": n_types,
        "n_motif_occurrences": n_occ,
        "motif_ttr": round(motif_ttr, 6),
        "motif_norm_entropy": round(motif_norm_entropy, 6),
        "motif_types_per_bar": round(motif_types_per_bar, 6),
        "motif_repetition_rate": round(motif_repetition_rate, 6),
        "motif_long_range_rate": (round(motif_long_range_rate, 6)
                                  if motif_long_range_rate is not None
                                  else None),
        "motif_mean_recurrence_gap_bars": (
            round(motif_mean_recurrence_gap_bars, 6)
            if motif_mean_recurrence_gap_bars is not None else None),
        "motif_transformation_rate": (round(motif_transformation_rate, 6)
                                      if motif_transformation_rate is not None
                                      else None),
        "longest_repeated_motif_notes": longest_repeated,
    }


def _longest_repeated_motif_notes(seqs: dict) -> int | None:
    """从 n=4 向上扫描，返回出现 ≥2 次的最大动机音数；没有重复 → None。"""
    max_n = max(MOTIF_N, int(MOTIF_MAX_REPEAT_NOTES))
    longest = None
    for n in range(MOTIF_N, max_n + 1):
        seen: Counter = Counter()
        for seq in seqs.values():
            if len(seq) < n:
                continue
            pitches = [p for _, p in seq]
            ivs = _intervals(pitches)
            k = n - 1
            for i in range(len(ivs) - k + 1):
                seen[tuple(ivs[i:i + k])] += 1
        if any(c >= 2 for c in seen.values()):
            longest = n
        else:
            # 更长也不会重复（若 n 无重复，n+1 必然也无重复 —— 子序列包含
            # 相同前缀，但为了稳健直接 break）
            break
    return longest


# ── 跨样本多样性 ─────────────────────────────────────────────


def _motif_type_hist(score) -> Counter:
    """单曲的动机类型计数（用于样本间 JS）。"""
    seqs = voice_sequences(score)
    counts: Counter = Counter()
    for seq in seqs.values():
        for t, _pos in _motif_types(seq):
            counts[t] += 1
    return counts


def sample_motif_js(scores_by_seed: dict[str, list]) -> dict:
    """同一 seed 的 K 个样本之间，动机类型分布的 JS 散度均值。

    Args:
        scores_by_seed: ``{seed_id: [Score, ...]}``

    Returns:
        ``{"available": bool, "reason"?: str, "mean_js": float|None,
        "std_js": float|None, "n_seeds": int, "n_pairs": int}``
    """
    from ..features import js_divergence

    per_seed_means: list[float] = []
    n_pairs = 0
    for seed_id, scores in (scores_by_seed or {}).items():
        if not scores or len(scores) < 2:
            continue
        hists = [_motif_type_hist(sc) for sc in scores]
        all_types = sorted(set().union(*[h.keys() for h in hists]))
        if not all_types:
            continue
        idx = {t: i for i, t in enumerate(all_types)}
        vecs = []
        for h in hists:
            v = [0.0] * len(all_types)
            for t, c in h.items():
                v[idx[t]] = float(c)
            vecs.append(v)
        pair_js = []
        for i in range(len(vecs)):
            for j in range(i + 1, len(vecs)):
                pair_js.append(js_divergence(vecs[i], vecs[j]))
                n_pairs += 1
        if pair_js:
            per_seed_means.append(sum(pair_js) / len(pair_js))

    if not per_seed_means:
        return {"available": False,
                "reason": "need_multiple_samples_per_seed",
                "mean_js": None, "std_js": None,
                "n_seeds": 0, "n_pairs": 0}

    mean = sum(per_seed_means) / len(per_seed_means)
    if len(per_seed_means) > 1:
        var = sum((x - mean) ** 2 for x in per_seed_means) / (
            len(per_seed_means) - 1)
        std = math.sqrt(var)
    else:
        std = 0.0
    return {
        "available": True,
        "mean_js": round(mean, 6),
        "std_js": round(std, 6),
        "n_seeds": len(per_seed_means),
        "n_pairs": n_pairs,
    }

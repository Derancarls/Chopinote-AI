"""L4 与 seed 的关系（续写场景）。

逐 (seed, 续写) 对计算：
- 调性一致（tonic + mode）
- 拍号一致
- seed vs 续写 的分布 JS（pitch_class / interval / duration 均值）
- 密度比（续写 notes/bar ÷ seed notes/bar）
- 动机 3-gram 复现率（同声部连续音程精确匹配）
- 轮廓 3-gram 复现率（音程方向序列，允许移调）
"""

from __future__ import annotations

from collections import Counter

from ..features import js_divergence, extract_piece_features
from ..score import bar_count


def _key_of(score) -> tuple[int | None, str | None]:
    """取乐谱的 (tonic_pc, mode)。优先第一小节的 key_signature/mode。"""
    measures = getattr(score, "measures", []) or []
    for m in measures:
        ks = getattr(m, "key_signature", None)
        if ks:
            from .theory import _tonic_pc_of
            return _tonic_pc_of(ks), str(getattr(m, "mode", "") or "").lower()
    return None, None


def _time_sig_of(score) -> tuple[int, int] | None:
    measures = getattr(score, "measures", []) or []
    for m in measures:
        ts = getattr(m, "time_signature", None)
        if ts:
            return tuple(ts)
    return None


def _voice_sequences(score):
    """按 (小节号, onset) 排序后的同声部音高序列。"""
    seqs: dict[tuple, list[tuple[int, float, int]]] = {}
    for m in getattr(score, "measures", []) or []:
        for n in m.notes:
            if n.is_rest or n.pitch is None:
                continue
            vkey = (int(getattr(n, "staff", 1) or 1),
                    int(getattr(n, "voice", 1) or 1))
            seqs.setdefault(vkey, []).append(
                (m.number, float(n.onset), int(n.pitch)))
    out = {}
    for vkey, items in seqs.items():
        items.sort(key=lambda t: (t[0], t[1]))
        out[vkey] = [p for _, _, p in items]
    return out


def _interval_ngrams(seq: list[int], n: int = 3) -> Counter:
    """音程（半音数）n-gram 计数。"""
    ivs = [seq[i + 1] - seq[i] for i in range(len(seq) - 1)]
    if len(ivs) < n:
        return Counter()
    return Counter(tuple(ivs[i:i + n]) for i in range(len(ivs) - n + 1))


def _contour_ngrams(seq: list[int], n: int = 3) -> Counter:
    """轮廓（方向符号）n-gram 计数，允许移调。"""
    dirs = []
    for i in range(len(seq) - 1):
        d = seq[i + 1] - seq[i]
        dirs.append(1 if d > 0 else (-1 if d < 0 else 0))
    if len(dirs) < n:
        return Counter()
    return Counter(tuple(dirs[i:i + n]) for i in range(len(dirs) - n + 1))


def _merge_ngrams(score, n: int = 3) -> tuple[Counter, Counter]:
    """跨声部合并 n-gram 计数。"""
    iv_all: Counter = Counter()
    ct_all: Counter = Counter()
    for seq in _voice_sequences(score).values():
        iv_all.update(_interval_ngrams(seq, n))
        ct_all.update(_contour_ngrams(seq, n))
    return iv_all, ct_all


def evaluate_pair(seed_score, cont_score) -> dict:
    """单个 (seed, 续写) 对的 L4 指标。"""
    seed_key, seed_mode = _key_of(seed_score)
    cont_key, cont_mode = _key_of(cont_score)
    key_match = (seed_key is not None and seed_key == cont_key
                 and (not seed_mode or not cont_mode or seed_mode == cont_mode))

    seed_ts = _time_sig_of(seed_score)
    cont_ts = _time_sig_of(cont_score)
    ts_match = (seed_ts is not None and seed_ts == cont_ts)

    fs = extract_piece_features(seed_score)
    fc = extract_piece_features(cont_score)
    js_parts = [
        js_divergence(fs["pitch_class_hist"], fc["pitch_class_hist"]),
        js_divergence(fs["interval_hist"], fc["interval_hist"]),
        js_divergence(fs["duration_hist"], fc["duration_hist"]),
    ]
    js = sum(js_parts) / len(js_parts)

    seed_bars = max(bar_count(seed_score), 1)
    cont_bars = max(bar_count(cont_score), 1)
    seed_density = fs["density"]
    cont_density = fc["density"]
    density_ratio = (cont_density / seed_density) if seed_density > 0 else None

    seed_iv, seed_ct = _merge_ngrams(seed_score)
    cont_iv, cont_ct = _merge_ngrams(cont_score)

    def _recall(a: Counter, b: Counter) -> float:
        total = sum(a.values())
        if total == 0:
            return 0.0
        hit = sum(min(cnt, b.get(gram, 0)) for gram, cnt in a.items())
        return hit / total

    # W4.6: perceived_key_match —— 用 K-S 估计的调性（而非谱面调号）判断
    # 续写是否仍停在 seed 的调上。
    #
    # 旧实现 `aggregate_continuation` 一直在读 `p.get("perceived_key_match")`，
    # 但没有任何地方写入该字段 → `perceived_key_match_rate` 恒为 None、
    # `perceived_key_match_reason` 永远报「无法估计调性」。这里补上真实计算：
    # 分别对 seed 与续写做 Krumhansl-Schmuckler 估计，比较 (tonic_pc, mode)。
    perceived_key_match = None
    perceived_reason = None
    try:
        from .tonality import estimate_key_from_score, notated_key
        seed_est = estimate_key_from_score(seed_score)
        cont_est = estimate_key_from_score(cont_score)
        if seed_est is not None and cont_est is not None:
            perceived_key_match = bool(
                seed_est["tonic_pc"] == cont_est["tonic_pc"]
                and seed_est["mode"] == cont_est["mode"])
        else:
            perceived_reason = "无法估计调性（样本不足或直方图退化）"
        _ = notated_key  # 保留引用：notated_key 是 L1 侧的谱面调号来源
    except Exception as _e:  # noqa: BLE001
        perceived_reason = f"perceived_key_match 计算失败: {_e}"

    return {
        "key_match": bool(key_match),
        "time_sig_match": bool(ts_match),
        "seed_vs_cont_js": round(js, 6),
        "density_ratio": density_ratio,
        "motif_recurrence": round(_recall(seed_iv, cont_iv), 6),
        "contour_recurrence": round(_recall(seed_ct, cont_ct), 6),
        "perceived_key_match": perceived_key_match,
        "perceived_key_match_reason": perceived_reason,
    }


def aggregate_continuation(pairs: list[dict]) -> dict:
    """聚合 L4。返回 report 的 ``L4_continuation`` 节。"""
    n = len(pairs)
    if n == 0:
        return {"available": False, "reason": "no_pairs"}

    def _rate(flags):
        return round(sum(1 for f in flags if f) / n, 6) if n else None

    js_vals = [p["seed_vs_cont_js"] for p in pairs
               if p.get("seed_vs_cont_js") is not None]
    ratios = [p["density_ratio"] for p in pairs
              if p.get("density_ratio") is not None]
    motif = [p["motif_recurrence"] for p in pairs
             if p.get("motif_recurrence") is not None]
    contour = [p["contour_recurrence"] for p in pairs
               if p.get("contour_recurrence") is not None]

    from ..report import bootstrap_ci, mean_std

    out = {
        "available": True,
        "n_pairs": n,
        "key_match_rate": _rate([p.get("key_match") for p in pairs]),
        "time_sig_match_rate": _rate([p.get("time_sig_match") for p in pairs]),
        "seed_vs_cont_js": round(sum(js_vals) / len(js_vals), 6) if js_vals else None,
        "seed_vs_cont_js_ci": bootstrap_ci(js_vals),
        "density_ratio": mean_std(ratios),
        "motif_recurrence_rate": (round(sum(motif) / len(motif), 6)
                                  if motif else None),
        "contour_recurrence_rate": (round(sum(contour) / len(contour), 6)
                                    if contour else None),
    }
    # v1.1: perceived_key_match_rate（K-S 估计调性一致率）
    perceived = [p.get("perceived_key_match") for p in pairs
                 if p.get("perceived_key_match") is not None]
    out["perceived_key_match_rate"] = _rate(perceived) if perceived else None
    out["perceived_key_match_reason"] = (
        None if perceived else "无法估计调性（样本不足或直方图退化）")
    return out

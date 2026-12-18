"""乐谱层特征提取 + JS 散度（纯 Python，无 numpy 依赖）。

这些特征用于 L2 分布保真度（与真实参考集比较）与判别性 AUC（真实 vs 生成）。
全部基于 ``Score``（MusicXML 乐谱层），**与模型/tokenizer 无关**。
"""

from __future__ import annotations

import math

# ── 固定分桶（不随语料变化，保证跨模型可比）────────────────────
DURATION_BUCKETS = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)  # 最后一桶 >= 4.0
N_DURATION_BUCKETS = len(DURATION_BUCKETS) + 1

PITCH_CLASS_DIM = 12
INTERVAL_DIM = 12


# ── 归一化工具 ───────────────────────────────────────────────


def _normalize(counts: list[float]) -> list[float]:
    total = sum(counts)
    if total <= 0:
        return [0.0] * len(counts)
    return [c / total for c in counts]


def _duration_bucket(q: float) -> int:
    """时值 → 固定桶索引。"""
    for i, edge in enumerate(DURATION_BUCKETS):
        if q < edge - 1e-9:
            return i
    return len(DURATION_BUCKETS)


# ── 单曲特征 ─────────────────────────────────────────────────


def extract_piece_features(score) -> dict:
    """提取单曲特征。

    返回 dict:
        pitch_class_hist: 12 维（归一化）
        interval_hist:    12 维（同声部相邻音，|Δ| % 12，归一化）
        duration_hist:    8 维（固定桶，归一化）
        density:          非休止音符 / 小节
        polyphony_max:    同一 (小节, onset) 同时发声的最大音数
        polyphony_mean:   同一 (小节, onset) 同时发声的平均音数
    """
    measures = list(getattr(score, "measures", []) or [])
    n_bars = len(measures)

    pc_counts = [0] * PITCH_CLASS_DIM
    dur_counts = [0] * N_DURATION_BUCKETS
    iv_counts = [0] * INTERVAL_DIM

    # 按声部收集音高序列（用于音程）
    voice_pitches: dict[int, list[int]] = {}
    # (小节号, onset) → 音高集合
    sonorities: dict[tuple[int, float], set[int]] = {}
    n_notes = 0

    for m in measures:
        for n in m.notes:
            if n.is_rest or n.pitch is None:
                continue
            n_notes += 1
            pc = int(n.pitch) % 12
            pc_counts[pc] += 1
            dur_counts[_duration_bucket(float(n.duration))] += 1
            # 声部键用 (staff, voice) 组合 —— 不同 staff 的同 voice 可能是
            # 两套独立声部（钢琴左右手）
            vkey = (int(getattr(n, "staff", 1) or 1),
                    int(getattr(n, "voice", 1) or 1))
            voice_pitches.setdefault(vkey, []).append(int(n.pitch))
            sonorities.setdefault(
                (m.number, round(float(n.onset), 6)), set()).add(int(n.pitch))

    # 音程：同声部按 (小节号, onset) 顺序
    for vkey in voice_pitches:
        voices_notes = []
        for m in measures:
            for n in m.notes:
                if n.is_rest or n.pitch is None:
                    continue
                vk = (int(getattr(n, "staff", 1) or 1),
                      int(getattr(n, "voice", 1) or 1))
                if vk == vkey:
                    voices_notes.append((m.number, float(n.onset), int(n.pitch)))
        voices_notes.sort(key=lambda t: (t[0], t[1]))
        for i in range(len(voices_notes) - 1):
            iv = abs(voices_notes[i + 1][2] - voices_notes[i][2]) % 12
            iv_counts[iv] += 1

    if sonorities:
        sizes = [len(v) for v in sonorities.values()]
        poly_max = max(sizes)
        poly_mean = sum(sizes) / len(sizes)
    else:
        poly_max = 0
        poly_mean = 0.0

    return {
        "pitch_class_hist": _normalize(pc_counts),
        "interval_hist": _normalize(iv_counts),
        "duration_hist": _normalize(dur_counts),
        "density": (n_notes / n_bars) if n_bars else 0.0,
        "polyphony_max": float(poly_max),
        "polyphony_mean": float(poly_mean),
    }


# ── 聚合与向量化 ─────────────────────────────────────────────


def aggregate_features(features_list: list[dict]) -> dict:
    """把多首曲子的特征聚合成一个「分布画像」（逐直方图取均值 + 标量均值）。"""
    if not features_list:
        return {
            "pitch_class_hist": [0.0] * PITCH_CLASS_DIM,
            "interval_hist": [0.0] * INTERVAL_DIM,
            "duration_hist": [0.0] * N_DURATION_BUCKETS,
            "density": 0.0,
            "polyphony_max": 0.0,
            "polyphony_mean": 0.0,
            "n": 0,
        }
    n = len(features_list)
    out = {
        "pitch_class_hist": [0.0] * PITCH_CLASS_DIM,
        "interval_hist": [0.0] * INTERVAL_DIM,
        "duration_hist": [0.0] * N_DURATION_BUCKETS,
        "density": 0.0,
        "polyphony_max": 0.0,
        "polyphony_mean": 0.0,
        "n": n,
    }
    for f in features_list:
        for key, dim in (("pitch_class_hist", PITCH_CLASS_DIM),
                         ("interval_hist", INTERVAL_DIM),
                         ("duration_hist", N_DURATION_BUCKETS)):
            vals = f.get(key) or []
            for i in range(min(dim, len(vals))):
                out[key][i] += vals[i]
        for key in ("density", "polyphony_max", "polyphony_mean"):
            out[key] += float(f.get(key, 0.0))
    for key, dim in (("pitch_class_hist", PITCH_CLASS_DIM),
                     ("interval_hist", INTERVAL_DIM),
                     ("duration_hist", N_DURATION_BUCKETS)):
        out[key] = [v / n for v in out[key]]
    for key in ("density", "polyphony_max", "polyphony_mean"):
        out[key] = out[key] / n
    return out


FEATURE_VECTOR_KEYS = (
    ("pitch_class_hist", PITCH_CLASS_DIM),
    ("interval_hist", INTERVAL_DIM),
    ("duration_hist", N_DURATION_BUCKETS),
)

SCALAR_KEYS = ("density", "polyphony_max", "polyphony_mean")


def feature_matrix(features_list: list[dict]) -> list[list[float]]:
    """曲目级特征向量（每条 36 维：12+12+8+3）。

    直方图分量直接拼接；标量分量按常数缩放避免量纲压过直方图（仅影响
    AUC 的数值条件，不改变可分性排序 —— 逻辑回归会做标准化）。
    """
    rows: list[list[float]] = []
    for f in features_list:
        row: list[float] = []
        for key, dim in FEATURE_VECTOR_KEYS:
            vals = f.get(key) or []
            row.extend(float(vals[i]) if i < len(vals) else 0.0
                       for i in range(dim))
        for key in SCALAR_KEYS:
            row.append(float(f.get(key, 0.0)))
        rows.append(row)
    return rows


# ── JS 散度 ──────────────────────────────────────────────────


def js_divergence(p: list[float], q: list[float], eps: float = 1e-12) -> float:
    """Jensen-Shannon 散度（对称，底 2，范围 [0, 1]）。

    两条未归一化向量也可（内部归一化）。两向量长度取较短者。
    """
    n = min(len(p), len(q))
    if n == 0:
        return 0.0
    pv = _normalize([float(p[i]) for i in range(n)])
    qv = _normalize([float(q[i]) for i in range(n)])
    if sum(pv) == 0 and sum(qv) == 0:
        return 0.0
    m = [(pv[i] + qv[i]) / 2.0 for i in range(n)]

    def _kl(a, b):
        s = 0.0
        for i in range(n):
            if a[i] <= 0:
                continue
            s += a[i] * math.log((a[i] + eps) / (b[i] + eps), 2)
        return s

    val = 0.5 * _kl(pv, m) + 0.5 * _kl(qv, m)
    return max(0.0, min(1.0, val))


def histogram_overlap(p: list[float], q: list[float]) -> float:
    """两条直方图的重叠面积（``Σ min(p_i, q_i)``，都在 [0,1]）。

    与 JS 散度互补：重叠面积可读作「相似度」（1 = 完全相同，0 = 完全不重叠），
    参考 smg_metric 的 PD/DD 指标（Pitch/Duration Distribution similarity）。
    """
    n = min(len(p), len(q))
    if n == 0:
        return 0.0
    pv = _normalize([float(p[i]) for i in range(n)])
    qv = _normalize([float(q[i]) for i in range(n)])
    if sum(pv) == 0 and sum(qv) == 0:
        return 0.0
    return max(0.0, min(1.0, sum(min(pv[i], qv[i]) for i in range(n))))


def feature_js(generated: dict, reference: dict) -> dict:
    """两套聚合特征的逐项 JS 散度 + 均值。"""
    out = {}
    for key, _dim in FEATURE_VECTOR_KEYS:
        out[key] = js_divergence(generated.get(key) or [],
                                 reference.get(key) or [])
    # 标量也给出相对差异（不作为 JS，单列）
    for key in SCALAR_KEYS:
        g = float(generated.get(key, 0.0))
        r = float(reference.get(key, 0.0))
        out[f"{key}_rel"] = (abs(g - r) / r) if r > 0 else None
    return out

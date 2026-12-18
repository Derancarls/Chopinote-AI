"""调性稳定性 `tonal_stability`（L3 子块 2）+ 调内音指标（PISR / OOK / SC / PCE / 短窗熵）。

方法（纯 Python、确定、不依赖语料标定）：
- 调性估计：Krumhansl-Schmuckler 模板相关（12 主音 × 2 模式 Pearson r 取最大）
- 音阶：**大调自然大调 7 音；小调 = 自然小调 ∪ 和声小调（8 个 pc）** ——
  小调不含升七级的话，导音会被误判为调外
- 权重口径：K-S 与 PCE/短窗熵用**音符计数**（文档写明）；OOK 用 16 分步长

指标（见 `evaluate_tonal_stability`）：
`key_confidence` / `key_margin` / `window_key_agreement` /
`window_tonic_agreement` / `key_signature_agreement` / `in_key_note_rate` /
`out_of_key_step_rate` / `pitch_class_entropy` / `scale_consistency` /
`pitch_in_scale_rate` / `modulation_count` / `related_modulation_rate` /
`window_pc_entropy_beat` / `window_pc_entropy_1bar` / `window_pc_entropy_4bar`

数据门槛：直方图总权重 0 或方差 0（只有 1 个 PC）→ 估计失败（None）；
分窗有效窗口 <2 → 窗口一致率 None + reason。
"""

from __future__ import annotations

import math

from ..version import KEY_WINDOW_BARS, KEY_WINDOW_MIN_NOTES, OOK_STEP_QUARTERS
from .beatgrid import measure_beats, iter_beat_windows, notes_in_window

# ── 常量（v1.1 冻结）──────────────────────────────────────────

# Krumhansl-Schmuckler 调性轮廓
KS_MAJOR = (6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88)
KS_MINOR = (6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17)

# 大调音阶（半音偏移，自然大调 7 音）
MAJOR_SCALE = (0, 2, 4, 5, 7, 9, 11)
# 小调：自然小调 ∪ 和声小调（8 个 pc：0,2,3,5,7,8,10,11）
MINOR_SCALE = (0, 2, 3, 5, 7, 8, 10, 11)

_PC_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
_EPS = 1e-9


# ── 基础：直方图与调估计 ──────────────────────────────────────


def pitch_class_histogram(score, weighted: bool = True) -> list[float]:
    """全曲 12 维音级直方图。

    Args:
        weighted=True: 按音符时值加权（用于调性估计）
        weighted=False: 按音符计数（用于熵/PCE）
    """
    hist = [0.0] * 12
    for m in getattr(score, "measures", []) or []:
        for n in m.notes:
            if n.is_rest or n.pitch is None:
                continue
            w = float(n.duration) if weighted else 1.0
            hist[int(n.pitch) % 12] += w
    return hist


def _pearson(a: tuple, b: list[float]) -> float:
    """两向量 Pearson 相关；任一方方差 0 → 0.0（无相关定义）。"""
    n = len(a)
    ma = sum(a) / n
    mb = sum(b) / n
    va = sum((x - ma) ** 2 for x in a)
    vb = sum((x - mb) ** 2 for x in b)
    if va <= _EPS or vb <= _EPS:
        return 0.0
    cov = sum((a[i] - ma) * (b[i] - mb) for i in range(n))
    return cov / math.sqrt(va * vb)


def _rotate(hist: list[float], shift: int) -> list[float]:
    """把直方图按 ``shift`` 旋转（让主音对齐模板的第 0 位）。"""
    return [hist[(i + shift) % 12] for i in range(12)]


def estimate_key(hist: list[float]) -> dict | None:
    """Krumhansl-Schmuckler 调性估计。

    Returns:
        ``{"tonic_pc", "tonic_name", "mode", "r", "margin", "second_r",
        "key"}`` 或 ``None``（无音符 / 方差 0）
    """
    if not hist or sum(hist) <= _EPS:
        return None
    # 只有 1 个非零音级 → 相关无定义（方差虽非 0，但没有比较意义）
    if sum(1 for v in hist if v > _EPS) < 2:
        return None
    scores = []
    for tonic in range(12):
        rot = _rotate(hist, tonic)
        for mode, template in (("major", KS_MAJOR), ("minor", KS_MINOR)):
            r = _pearson(template, rot)
            scores.append((r, tonic, mode))
    # 排序：r 降序；平局按 (tonic 升序, major 优先) 保持确定
    scores.sort(key=lambda t: (-t[0], t[1], 0 if t[2] == "major" else 1))
    best = scores[0]
    second = scores[1] if len(scores) > 1 else (0.0, 0, "major")
    return {
        "tonic_pc": best[1],
        "tonic_name": _PC_NAMES[best[1]],
        "mode": best[2],
        "r": round(best[0], 6),
        "second_r": round(second[0], 6),
        "margin": round(best[0] - second[0], 6),
        "key": f"{_PC_NAMES[best[1]]}_{best[2]}",
    }


def estimate_key_from_score(score) -> dict | None:
    """从乐谱直接估计调（时值加权 PC 直方图）。"""
    return estimate_key(pitch_class_histogram(score, weighted=True))


def notated_key(score) -> tuple[int, str] | None:
    """谱面调号 → ``(tonic_pc, mode)``；无调号 → None。"""
    from .theory import _is_minor_key, _tonic_pc_of

    for m in getattr(score, "measures", []) or []:
        ks = getattr(m, "key_signature", None)
        if ks:
            mode = ("minor" if _is_minor_key(ks, getattr(m, "mode", None))
                    else "major")
            return _tonic_pc_of(ks), mode
    return None


# ── 音阶集合 ─────────────────────────────────────────────────


def scale_pcs(tonic_pc: int, mode: str) -> set[int]:
    """调内音级集合（主音 pc + 音阶偏移）。小调含和声小调的升七级。"""
    steps = MINOR_SCALE if mode == "minor" else MAJOR_SCALE
    return {(tonic_pc + s) % 12 for s in steps}


def in_scale_rate(score, tonic_pc: int, mode: str) -> float | None:
    """音符数落入调内音阶的比例（PISR）。无音符 → None。"""
    scale = scale_pcs(tonic_pc, mode)
    total = 0
    inside = 0
    for m in getattr(score, "measures", []) or []:
        for n in m.notes:
            if n.is_rest or n.pitch is None:
                continue
            total += 1
            if int(n.pitch) % 12 in scale:
                inside += 1
    return (inside / total) if total else None


def scale_consistency(score) -> float | None:
    """SC：24 个大小调里 PISR 的最大值。"""
    best = None
    for tonic in range(12):
        for mode in ("major", "minor"):
            r = in_scale_rate(score, tonic, mode)
            if r is not None and (best is None or r > best):
                best = r
    return best


def out_of_key_step_rate(score, tonic_pc: int, mode: str) -> float | None:
    """OOK：16 分音符步长中含调外音的步数比例。

    每小节按 ``OOK_STEP_QUARTERS`` 切步；某步内与它重叠的任何音符有调外音
    则记该步为 out-of-key。比例 = out-of-key 步数 / 全部步数。
    """
    scale = scale_pcs(tonic_pc, mode)
    total_steps = 0
    bad_steps = 0
    for m in getattr(score, "measures", []) or []:
        notes = [(float(n.onset), float(n.onset) + float(n.duration),
                  int(n.pitch) % 12)
                 for n in m.notes if not n.is_rest and n.pitch is not None]
        cap = _measure_cap(m)
        if cap <= _EPS:
            continue
        n_steps = max(1, int(round(cap / OOK_STEP_QUARTERS)))
        for s in range(n_steps):
            start = s * OOK_STEP_QUARTERS
            end = start + OOK_STEP_QUARTERS
            total_steps += 1
            pcs = {pc for ns, ne, pc in notes
                   if min(ne, end) - max(ns, start) > _EPS}
            if pcs and any(pc not in scale for pc in pcs):
                bad_steps += 1
    return (bad_steps / total_steps) if total_steps else None


def _measure_cap(m) -> float:
    """小节长度（四分音符）。"""
    ts = getattr(m, "time_signature", (4, 4))
    try:
        num, den = int(ts[0]), int(ts[1])
        return float(num) * 4.0 / float(den)
    except (TypeError, ValueError, ZeroDivisionError):
        return 4.0


# ── 熵 ───────────────────────────────────────────────────────


def pitch_class_entropy(hist: list[float]) -> float | None:
    """Shannon 熵（bits）：``-Σ p log2 p``；范围 [0, log2(12)]。"""
    total = sum(hist)
    if total <= _EPS:
        return None
    h = 0.0
    for c in hist:
        if c <= 0:
            continue
        p = c / total
        h -= p * math.log2(p)
    return h


def normalized_entropy(hist: list[float]) -> float | None:
    """归一化熵：``H / log2(12)`` ∈ [0,1]；无音符 → None。"""
    h = pitch_class_entropy(hist)
    if h is None:
        return None
    return h / math.log2(12)


# ── 分窗 / 转调 ──────────────────────────────────────────────


def _split_windows(score) -> list[tuple[int, list]]:
    """按 ``KEY_WINDOW_BARS`` 小节切不重叠块：``[(win_idx, [measures])]``。"""
    measures = list(getattr(score, "measures", []) or [])
    if not measures:
        return []
    size = max(1, int(KEY_WINDOW_BARS))
    out = []
    for i in range(0, len(measures), size):
        chunk = measures[i:i + size]
        if chunk:
            out.append((i // size, chunk))
    return out


def _window_hist(chunk: list) -> list[float]:
    hist = [0.0] * 12
    for m in chunk:
        for n in m.notes:
            if n.is_rest or n.pitch is None:
                continue
            hist[int(n.pitch) % 12] += 1.0
    return hist


def window_keys(score) -> list[dict]:
    """每块（4 小节）的调性估计，仅返回有效块。"""
    out = []
    for wi, chunk in _split_windows(score):
        n_notes = sum(1 for m in chunk for n in m.notes
                      if not n.is_rest and n.pitch is not None)
        if n_notes < KEY_WINDOW_MIN_NOTES:
            continue
        hist = _window_hist(chunk)
        est = estimate_key(hist)
        if est is None:
            continue
        est["window_index"] = wi
        out.append(est)
    return out


def _is_related_key(a: dict, b: dict) -> bool:
    """b 是否是 a 的近关系调（属 / 下属 / 关系大小调）。"""
    ta, ma = a["tonic_pc"], a["mode"]
    tb, mb = b["tonic_pc"], b["mode"]
    if ma == mb:
        # 同模式：属（+7）、下属（+5）
        return (tb - ta) % 12 in (7, 5)
    if ma == "major":
        # 大调 → 关系小调：+9，同主音小调：0
        return (tb - ta) % 12 in (9, 0)
    # 小调 → 关系大调：+3，同主音大调：0
    return (tb - ta) % 12 in (3, 0)


# ── 短窗熵 ───────────────────────────────────────────────────


def _short_window_entropies(score, kind: str) -> list[float]:
    """按窗口类型算归一化音级熵列表。

    kind:
      - "beat": 拍窗（拍长见 `beatgrid.measure_beats`）
      - "1bar": 每小节
      - "4bar": 每 4 小节块
    """
    out: list[float] = []
    if kind == "beat":
        for m, _wi, start, length, _strong in iter_beat_windows(score):
            notes = notes_in_window(m, start, length)
            if not notes:
                continue
            hist = [0.0] * 12
            for n, _ov in notes:
                hist[int(n.pitch) % 12] += 1.0
            e = normalized_entropy(hist)
            if e is not None:
                out.append(e)
        return out

    measures = list(getattr(score, "measures", []) or [])
    if kind == "1bar":
        chunks = [[m] for m in measures]
    else:  # 4bar
        chunks = [measures[i:i + 4] for i in range(0, len(measures), 4)]
    for chunk in chunks:
        if not chunk:
            continue
        hist = _window_hist(chunk)
        if sum(hist) <= _EPS:
            continue
        e = normalized_entropy(hist)
        if e is not None:
            out.append(e)
    return out


def _mean(vals: list[float]) -> float | None:
    if not vals:
        return None
    return round(sum(vals) / len(vals), 6)


# ── 单曲评估 ─────────────────────────────────────────────────


def evaluate_tonal_stability(score) -> dict:
    """对一首曲计算调性稳定性 + 调内音/短窗熵指标。

    Returns:
        ``{"available": bool, "reason"?: str, ...指标..., "detected_key": ...}``
    """
    measures = list(getattr(score, "measures", []) or [])
    n_notes = sum(1 for m in measures for n in m.notes
                  if not n.is_rest and n.pitch is not None)
    if n_notes == 0:
        return {"available": False, "reason": "no_notes",
                "n_notes": 0}

    # K-S 全曲估计（时值加权）
    global_est = estimate_key_from_score(score)
    if global_est is None:
        return {"available": False, "reason": "cannot_estimate_key",
                "n_notes": n_notes}

    tonic = global_est["tonic_pc"]
    mode = global_est["mode"]

    # key_confidence / key_margin
    key_confidence = global_est["r"]
    key_margin = global_est["margin"]

    # 分窗
    wkeys = window_keys(score)
    n_win = len(wkeys)
    window_key_agreement = None
    window_tonic_agreement = None
    if n_win >= 2:
        same_key = sum(
            1 for w in wkeys
            if w["tonic_pc"] == tonic and w["mode"] == mode)
        same_tonic = sum(1 for w in wkeys if w["tonic_pc"] == tonic)
        window_key_agreement = same_key / n_win
        window_tonic_agreement = same_tonic / n_win

    # 谱面调号一致性
    nk = notated_key(score)
    key_signature_agreement = None
    if nk is not None:
        key_signature_agreement = (nk[0] == tonic and nk[1] == mode)

    # 调内指标：优先用全局估计调（与 K-S 一致）；无调号也照算
    pisr = in_scale_rate(score, tonic, mode)
    sc_rate = scale_consistency(score)
    ook = out_of_key_step_rate(score, tonic, mode)
    pce = pitch_class_entropy(pitch_class_histogram(score, weighted=False))

    # 转调统计
    modulation_count = None
    related_modulation_rate = None
    if n_win >= 2:
        mods = 0
        related = 0
        for i in range(1, n_win):
            prev, cur = wkeys[i - 1], wkeys[i]
            if (prev["tonic_pc"], prev["mode"]) != (cur["tonic_pc"], cur["mode"]):
                mods += 1
                if _is_related_key(prev, cur):
                    related += 1
        modulation_count = mods
        related_modulation_rate = (related / mods) if mods else None

    # 短窗熵
    beat_ent = _short_window_entropies(score, "beat")
    bar_ent = _short_window_entropies(score, "1bar")
    four_ent = _short_window_entropies(score, "4bar")

    return {
        "available": True,
        "n_notes": n_notes,
        "detected_key": {
            "tonic_pc": tonic, "mode": mode,
            "key": global_est["key"], "r": global_est["r"],
            "margin": global_est["margin"],
        },
        "key_confidence": round(key_confidence, 6),
        "key_margin": round(key_margin, 6),
        "window_key_agreement": (round(window_key_agreement, 6)
                                 if window_key_agreement is not None else None),
        "window_tonic_agreement": (round(window_tonic_agreement, 6)
                                    if window_tonic_agreement is not None
                                    else None),
        "window_key_reason": (None if n_win >= 2
                              else f"有效窗口不足（{n_win} < 2）"),
        "key_signature_agreement": key_signature_agreement,
        "in_key_note_rate": round(pisr, 6) if pisr is not None else None,
        "out_of_key_step_rate": round(ook, 6) if ook is not None else None,
        "pitch_class_entropy": round(pce, 6) if pce is not None else None,
        "scale_consistency": round(sc_rate, 6) if sc_rate is not None else None,
        "pitch_in_scale_rate": round(pisr, 6) if pisr is not None else None,
        "modulation_count": modulation_count,
        "related_modulation_rate": (round(related_modulation_rate, 6)
                                    if related_modulation_rate is not None
                                    else None),
        "window_pc_entropy_beat": _mean(beat_ent),
        "window_pc_entropy_1bar": _mean(bar_ent),
        "window_pc_entropy_4bar": _mean(four_ent),
    }

"""和弦识别与和声稳定性 `harmony_stability`（L3 子块 1）。

方法（全部纯 Python、确定、不用 ML）：
- 每「一拍」为窗口（拍长/强拍见 `beatgrid`），收集与该窗口重叠的音符，
  按重叠时值加权得到 12 维音级（PC）权重
- `cnt/total ≥ STRUCTURAL_PC_MIN` 的 PC 视为「结构音」，其余当经过/邻音
- 与 12 根 × 9 个和弦模板匹配，覆盖率 `fit = Σ(结构音权重∩模板)/Σ(结构音权重)`
- 调内判定按 `(根音 pc, 三和弦质量)` 与当前调的音级表比较；功能映射给出
  T/SD/D，用于 `functional_validity`

指标（7 项，见 `evaluate_harmony_stability`）：
`chord_explainability` / `chord_fit_mean` / `diatonic_chord_rate` /
`functional_validity` / `harmonic_rhythm_changes_per_bar` /
`harmonic_rhythm_strong_beat_rate` / `harmonic_rhythm_interval_cv`

**数据门槛**：有效窗口需同时满足「≥2 个不同 PC 且 ≥2 个音符重叠」；若全曲没有
任何有效窗口（纯单声部 / 无同时发声）→ `available:false,
reason:"insufficient_polyphony"`。
"""

from __future__ import annotations

from .beatgrid import (
    iter_beat_windows,
    measure_length_quarters,
    measure_beats,
    notes_in_window,
)

# ── 常量（v1.1 冻结）──────────────────────────────────────────

STRUCTURAL_PC_MIN = 0.10      # 结构音阈值：权重占比 ≥ 0.10
CHORD_EXPLAINABLE_FIT = 0.80  # best fit ≥ 0.8 记为「可解释」
_EPS = 1e-9

# 三和弦 / 七和弦音程（根音为 0）
TRIAD_QUALITIES = {
    "maj": (0, 4, 7),
    "min": (0, 3, 7),
    "dim": (0, 3, 6),
    "aug": (0, 4, 8),
}
SEVENTH_QUALITIES = {
    "maj7": (0, 4, 7, 11),
    "min7": (0, 3, 7, 10),
    "dom7": (0, 4, 7, 10),
    "dim7": (0, 3, 6, 9),
    "m7b5": (0, 3, 6, 10),
}
# 模板枚举顺序固定（root 0..11，再按三和弦→七和弦、按字典序），用于 tie-break
_QUALITY_ORDER = tuple(TRIAD_QUALITIES) + tuple(SEVENTH_QUALITIES)

# 七和弦 → 三和弦质量（用于调内判定与功能映射）
_TRIAD_OF = {
    "maj": "maj", "min": "min", "dim": "dim", "aug": "aug",
    "maj7": "maj", "min7": "min", "dom7": "maj", "dim7": "dim", "m7b5": "dim",
}

# 大调：音级 → 三和弦质量（0=I, 1=ii, ..., 6=vii°），按半音偏移
_DIATONIC_MAJOR = {
    0: "maj", 2: "min", 4: "min", 5: "maj", 7: "maj", 9: "min", 11: "dim",
}
# 小调：自然小调 ∪ 和声小调（用集合：同一音级可能同时允许大三和弦与小三和弦，
# 例如第 5 级既可作和声小调的 V（maj）也可作自然小调的 v（min））
_DIATONIC_MINOR = {
    (0, "min"),    # i
    (2, "dim"),    # ii°
    (3, "maj"),    # III
    (5, "min"),    # iv
    (7, "maj"),    # V（和声小调）
    (7, "min"),    # v（自然小调）
    (8, "maj"),    # VI
    (10, "maj"),   # VII
    (11, "dim"),   # vii°（和声小调）
}
# 小调额外允许：III+（和声小调把 III 的三音升高）
_EXTRA_MINOR = {(3, "aug")}

# 功能映射：根音半音偏移 → "T" / "SD" / "D"
_FUNC_MAJOR = {0: "T", 4: "T", 9: "T", 2: "SD", 5: "SD", 7: "D", 11: "D"}
_FUNC_MINOR = {
    0: "T", 3: "T", 8: "T", 10: "T",     # i, III, VI, VII（自然小调侧）
    2: "SD", 5: "SD",                     # ii°, iv
    7: "D", 11: "D",                      # V, vii°
    # v（自然小调属）也归 D
}
_VALID_PROGRESSIONS = {
    "T": {"T", "SD", "D"},
    "SD": {"SD", "D", "T"},
    "D": {"D", "T"},
}


# ── 和弦匹配 ─────────────────────────────────────────────────


def _pc_weights(notes_with_overlap) -> list[float]:
    """按重叠时值加权 → 12 维 PC 权重（未归一化）。"""
    w = [0.0] * 12
    for n, ov in notes_with_overlap:
        w[int(n.pitch) % 12] += float(ov)
    return w


def _structural_pcs(weights: list[float]) -> list[int]:
    """权重占比 ≥ 阈值（且 >0）的 PC 列表（按权重降序、pc 升序稳定）。"""
    total = sum(weights)
    if total <= _EPS:
        return []
    th = total * STRUCTURAL_PC_MIN
    pcs = [pc for pc, v in enumerate(weights) if v >= th and v > 0]
    pcs.sort(key=lambda pc: (-weights[pc], pc))
    return pcs


def match_chord(weights: list[float],
                bass_pc: int | None = None) -> dict | None:
    """在 12×9 模板里找覆盖率最高的和弦。

    Args:
        weights: 12 维 PC 权重（时值加权）
        bass_pc: 可选最低音的 PC —— **固定低音优先**：和弦根音等于低音时
            在平局中胜出（同一组音可以解释为多个和弦，例如 F A C 既可以是
            F 大调也可以是 Dm7；用最低音定根音更符合听感）

    Returns ``{"root", "quality", "triad", "fit"}`` 或 ``None``（无结构音）。
    """
    structural = _structural_pcs(weights)
    if not structural:
        return None
    total = sum(weights)
    if total <= _EPS:
        return None

    best = None
    best_fit = -1.0
    best_rank = None
    for root in range(12):
        for q_idx, quality in enumerate(_QUALITY_ORDER):
            ivs = (TRIAD_QUALITIES.get(quality)
                   or SEVENTH_QUALITIES.get(quality))
            chord_pcs = {(root + iv) % 12 for iv in ivs}
            covered = sum(weights[pc] for pc in structural if pc in chord_pcs)
            fit = covered / total
            # 平局排序：低音=根音优先 → 三和弦优先（枚举序）→ 根音 pc 升序
            is_bass = 0 if (bass_pc is not None and root == bass_pc) else 1
            rank = (is_bass, q_idx, root)
            if (fit > best_fit + 1e-12) or (
                    abs(fit - best_fit) <= 1e-12
                    and (best_rank is None or rank < best_rank)):
                best_fit = fit
                best_rank = rank
                best = {"root": root, "quality": quality,
                        "triad": _TRIAD_OF[quality], "fit": fit}
    return best


# ── 调内 / 功能 ──────────────────────────────────────────────


def is_diatonic_chord(root: int, triad: str, tonic: int,
                      mode: str) -> bool:
    """和弦 (根音 pc, 三和弦质量) 是否属给定调内。"""
    rel = (root - tonic) % 12
    if mode == "minor":
        return (rel, triad) in _DIATONIC_MINOR or (rel, triad) in _EXTRA_MINOR
    return _DIATONIC_MAJOR.get(rel) == triad


def chord_function(root: int, tonic: int, mode: str) -> str | None:
    """和弦功能（T / SD / D）；调外或无功能 → None。"""
    rel = (root - tonic) % 12
    if mode == "minor":
        return _FUNC_MINOR.get(rel)
    return _FUNC_MAJOR.get(rel)


def is_valid_progression(prev_func: str | None, next_func: str | None) -> bool | None:
    """相邻和弦功能转移是否合法；任一端无功能 → None。"""
    if prev_func is None or next_func is None:
        return None
    return next_func in _VALID_PROGRESSIONS.get(prev_func, set())


# ── 单曲评估 ─────────────────────────────────────────────────


def evaluate_harmony_stability(score, key_info: dict | None = None) -> dict:
    """对一首曲计算和声稳定性（7 指标）。

    Args:
        score: bench ``Score`` IR
        key_info: 可选 ``{"tonic_pc": int, "mode": "major"|"minor"}``；
            缺省时从谱面调号取（``_key_info_from_score``），都没有则调内相关
            指标为 None

    Returns:
        ``{"available": bool, "reason"?: str, "n_valid_windows": int,
        "chord_explainability": float|None, ..., "chord_sequence": ...}``
    """
    if key_info is None:
        key_info = _key_info_from_score(score)
    tonic = key_info.get("tonic_pc") if key_info else None
    mode = key_info.get("mode") if key_info else None

    measures = list(getattr(score, "measures", []) or [])
    n_bars = len(measures)
    if n_bars == 0:
        return {"available": False, "reason": "no_measures",
                "n_valid_windows": 0}

    total_notes = sum(
        1 for m in measures for n in m.notes
        if not n.is_rest and n.pitch is not None)
    if total_notes == 0:
        return {"available": False, "reason": "no_notes",
                "n_valid_windows": 0}

    # 逐拍窗口
    windows = []   # 每个有效拍窗口
    measure_index = 0
    last_number = None
    for m, _wi, start, length, strong in iter_beat_windows(score):
        if m.number != last_number:
            if last_number is not None:
                measure_index += 1
            last_number = m.number
        notes = notes_in_window(m, start, length)
        distinct_pcs = {int(n.pitch) % 12 for n, _ in notes}
        if len(notes) < 2 or len(distinct_pcs) < 2:
            continue                      # 无效窗口：不参与统计
        weights = _pc_weights(notes)
        bass_pc = min(int(n.pitch) for n, _ in notes) % 12
        chord = match_chord(weights, bass_pc=bass_pc)
        if chord is None:
            continue
        windows.append({
            "measure_number": m.number,
            "measure_index": measure_index,
            "start": start,
            "strong": strong,
            "measure_length": measure_length_quarters(
                getattr(m, "time_signature", (4, 4))),
            "chord": chord,
        })

    n_valid = len(windows)
    if n_valid == 0:
        return {"available": False, "reason": "insufficient_polyphony",
                "n_valid_windows": 0}

    # ── 1) chord_explainability / 2) chord_fit_mean ──
    explainable = [w for w in windows
                   if w["chord"]["fit"] >= CHORD_EXPLAINABLE_FIT - _EPS]
    chord_explainability = len(explainable) / n_valid
    chord_fit_mean = sum(w["chord"]["fit"] for w in windows) / n_valid

    # ── 3) diatonic_chord_rate ──
    diatonic_chord_rate = None
    if tonic is not None and mode in ("major", "minor"):
        diatonic = sum(
            1 for w in windows
            if is_diatonic_chord(w["chord"]["root"], w["chord"]["triad"],
                                 tonic, mode))
        diatonic_chord_rate = diatonic / n_valid

    # ── 4) functional_validity ──
    functional_validity = None
    if tonic is not None and mode in ("major", "minor"):
        funcs = [chord_function(w["chord"]["root"], tonic, mode)
                 for w in windows]
        valid = 0
        total_pairs = 0
        for i in range(len(funcs) - 1):
            res = is_valid_progression(funcs[i], funcs[i + 1])
            if res is None:
                continue
            total_pairs += 1
            if res:
                valid += 1
        functional_validity = (valid / total_pairs) if total_pairs else None

    # ── 5) harmonic_rhythm_changes_per_bar ──
    # 和弦标签 = (root, triad)
    labels = [(w["chord"]["root"], w["chord"]["triad"]) for w in windows]
    changes = []
    for i in range(1, len(labels)):
        if labels[i] != labels[i - 1]:
            changes.append(i)
    changes_per_bar = len(changes) / n_bars

    # ── 6) harmonic_rhythm_strong_beat_rate ──
    strong_beat_rate = None
    if changes:
        strong_beat_rate = (sum(1 for i in changes if windows[i]["strong"])
                             / len(changes))

    # ── 7) harmonic_rhythm_interval_cv ──
    interval_cv = None
    if len(changes) >= 2:
        positions = [
            _window_position(w) for w in windows
        ]
        intervals = [positions[i] - positions[i - 1] for i in changes[1:]]
        intervals = [iv for iv in intervals if iv > 0]
        if len(intervals) >= 2:
            mean = sum(intervals) / len(intervals)
            if mean > _EPS:
                var = sum((x - mean) ** 2 for x in intervals) / len(intervals)
                interval_cv = (var ** 0.5) / mean

    return {
        "available": True,
        "n_valid_windows": n_valid,
        "chord_explainability": round(chord_explainability, 6),
        "chord_fit_mean": round(chord_fit_mean, 6),
        "diatonic_chord_rate": (round(diatonic_chord_rate, 6)
                                 if diatonic_chord_rate is not None else None),
        "functional_validity": (round(functional_validity, 6)
                                 if functional_validity is not None else None),
        "harmonic_rhythm_changes_per_bar": round(changes_per_bar, 6),
        "harmonic_rhythm_strong_beat_rate": (
            round(strong_beat_rate, 6) if strong_beat_rate is not None else None),
        "harmonic_rhythm_interval_cv": (
            round(interval_cv, 6) if interval_cv is not None else None),
        "detected_key": key_info,
    }


def _window_position(w: dict) -> float:
    """窗口起点的小节位置（用于变化间隔，连续坐标）。"""
    # 用 measure_number 作为整数部分；小节号可能不从 1 开始/不连续，
    # 这里用「小节序号 + 小节内 onset/小节长」——由调用方保证同序
    mlen = w.get("measure_length") or 4.0
    return float(w.get("measure_index", 0)) + float(w["start"]) / max(mlen, _EPS)


def _key_info_from_score(score) -> dict | None:
    """从谱面调号取 (tonic_pc, mode)；无调号 → None。"""
    from .theory import _is_minor_key, _tonic_pc_of

    for m in getattr(score, "measures", []) or []:
        ks = getattr(m, "key_signature", None)
        if ks:
            mode = ("minor" if _is_minor_key(ks, getattr(m, "mode", None))
                    else "major")
            return {"tonic_pc": _tonic_pc_of(ks), "mode": mode}
    return None

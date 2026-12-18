"""L3 音乐质量（乐理规则）—— Score 级，**自包含**。

乐理规则来自 ``chopinote_bench.theory_rules``（bench 自己维护的一份，
不再 import ``chopinote_abc.constraints`` —— bench 必须能独立运行）。

包含：
- 平行五度 / 平行八度 / 声部间距 / 声部交叉 / 导音解决
- 结尾终止式判定（正格 PAC/IAC / 半终止 HC / 变格 PC / 阻碍 DC）
- **v1.1 乐理层三子块**：和声稳定性（`harmony_stability`，7 指标）、
  调性稳定性（`tonal_stability`，15 指标）、动机多样性（`motif_diversity`，10 指标）

v1 明确**不做**（需要更可靠的乐理判据）：
- 乐句边界处的终止式检测
- 不协和音解决率

注意：这里只做**客观计数/统计**（每条规则多少违规 → per_100_bars；各乐理
指标为裸数值），**不做** ABC 引擎 C 层那种加权总分（那是单曲生成质量评分，
不是 benchmark 指标）；报告也**不合成总分**。
"""

from __future__ import annotations

from collections import Counter

from ..score import bar_count

# ── 终结式判定（自包含实现，避免依赖 chopinote_abc 的私有函数）──

_KEY_PC = {
    'C': 0, 'C#': 1, 'Db': 1, 'D': 2, 'D#': 3, 'Eb': 3,
    'E': 4, 'Fb': 4, 'E#': 4, 'F': 5, 'F#': 6, 'Gb': 6,
    'G': 7, 'G#': 8, 'Ab': 8, 'A': 9, 'A#': 10, 'Bb': 10,
    'B': 11, 'Cb': 11, 'B#': 11,
    # music21 的降号写法：用 `-` 而不是 `b`（如 `E-` = Eb、`A-` = Ab）
    'C-': 11, 'D-': 1, 'E-': 3, 'F-': 4, 'G-': 6, 'A-': 8, 'B-': 10,
}


def _tonic_pc_of(key_signature: str | None) -> int:
    if not key_signature:
        return 0
    name = str(key_signature).split('_')[0]
    if name.endswith('m'):
        name = name[:-1]
    return _KEY_PC.get(name, 0)


def _is_minor_key(key_signature: str | None, mode: str | None = None) -> bool:
    if mode:
        return str(mode).lower().startswith('min')
    ks = str(key_signature or '')
    return ks.endswith('m') or '_minor' in ks


def _chord_root(pitches: list[int]) -> int | None:
    """由音高集合估计和弦根音（模板匹配 + 低音加权）。"""
    pcs = {int(p) % 12 for p in pitches}
    if not pcs:
        return None
    bass_pc = min(pitches) % 12
    best_root, best_score = bass_pc, float('-inf')
    for root in range(12):
        for intervals in ((0, 4, 7), (0, 3, 7), (0, 3, 6), (0, 4, 8)):
            chord_pcs = {(root + i) % 12 for i in intervals}
            covered = len(chord_pcs & pcs)
            extras = len(pcs - chord_pcs)
            score = covered * 3.0 - extras * 0.5
            if root == bass_pc:
                score += 1.5
            if score > best_score:
                best_score, best_root = score, root
    return best_root


def ending_cadence(score) -> str | None:
    """判定结尾两小节的和声终止类型。

    返回 ``"PAC" | "IAC" | "HC" | "PC" | "DC" | None``。只用最后两小节的
    最后两个 sonority（按 onset 分组），避免把整小节当和弦。
    """
    measures = [m for m in (getattr(score, "measures", []) or []) if m.notes]
    if len(measures) < 2:
        return None
    last_two = measures[-2:]
    last = last_two[-1]
    tonic = _tonic_pc_of(getattr(last, "key_signature", None))
    is_minor = _is_minor_key(getattr(last, "key_signature", None),
                             getattr(last, "mode", None))

    sonorities: list[tuple[int, float, list[int]]] = []
    for idx, m in enumerate(last_two):
        by_onset: dict[float, list[int]] = {}
        for n in m.notes:
            if n.is_rest or n.pitch is None:
                continue
            by_onset.setdefault(round(float(n.onset), 6), []).append(int(n.pitch))
        for onset, pitches in by_onset.items():
            sonorities.append((idx, onset, pitches))
    if len(sonorities) < 2:
        return None
    sonorities.sort(key=lambda t: (t[0], t[1]))

    prev_pitches = sonorities[-2][2]
    final_pitches = sonorities[-1][2]
    prev_root = _chord_root(prev_pitches)
    final_root = _chord_root(final_pitches)
    if prev_root is None or final_root is None:
        return None

    prev_rel = (prev_root - tonic) % 12
    final_rel = (final_root - tonic) % 12

    dominant = 7
    tonic_rel = 0
    subdominant = 5
    relative_minor = 9 if not is_minor else 8
    relative_major = 3

    # 正格终止：属 → 主
    if prev_rel == dominant and final_rel == tonic_rel:
        # PAC vs IAC：结尾是否落在主音（最高/最低音里有主音）且主和弦三音齐全
        final_pcs = {int(p) % 12 for p in final_pitches}
        third = (tonic_rel + (3 if is_minor else 4)) % 12
        fifth = (tonic_rel + 7) % 12
        triad_complete = {tonic_rel, third, fifth} <= final_pcs
        top_is_tonic = (max(final_pitches) % 12) == tonic_rel
        return "PAC" if (triad_complete and top_is_tonic) else "IAC"

    # 半终止：终点停在属和弦
    if final_rel == dominant:
        return "HC"

    # 变格：下属 → 主
    if prev_rel == subdominant and final_rel == tonic_rel:
        return "PC"

    # 阻碍终止：属 → 六级（或关系小调）
    if prev_rel == dominant and final_rel in (relative_minor, relative_major):
        return "DC"

    return None


# ── 规则统计 ─────────────────────────────────────────────────


def _local_rules():
    """bench 自有的 Score 级乐理规则表（自包含，不依赖主体仓库）。"""
    try:
        from .. import theory_rules as T
        return T
    except Exception:  # noqa: BLE001
        return None


RULE_NAMES = (
    ("parallel_fifth", "parallel_fifths"),
    ("parallel_octave", "parallel_octaves"),
    ("voice_distance", "voice_distance"),
    ("voice_crossing", "voice_crossing"),
    ("leading_tone_unresolved", "leading_tone"),
)


def evaluate_theory_rules(score) -> dict:
    """对一首乐谱运行 Score 级乐理规则 + 乐理层三子块。

    Returns:
        {
          "per_rule": {rule_key: count},
          "ending_cadence": type|None,
          "harmony_stability": {...},   # v1.1
          "tonal_stability": {...},     # v1.1
          "motif_diversity": {...},     # v1.1
        }
    """
    T = _local_rules()
    per_rule: dict[str, int] = {label: 0 for _rule, label in RULE_NAMES}
    if T is not None:
        try:
            violations = []
            for rule in T.SCORE_RULES:
                violations.extend(rule(score))
            for v in violations:
                for rule_name, label in RULE_NAMES:
                    if getattr(v, "rule", "") == rule_name:
                        per_rule[label] += 1
        except Exception:  # noqa: BLE001  (规则失败不崩整场)
            pass
    out = {
        "per_rule": per_rule,
        "ending_cadence": ending_cadence(score),
    }
    # v1.1 乐理层三子块（失败不崩整场）
    try:
        from . import chords as CH
        out["harmony_stability"] = CH.evaluate_harmony_stability(score)
    except Exception as e:  # noqa: BLE001
        out["harmony_stability"] = {"available": False,
                                     "reason": f"harmony_error: {e}"}
    try:
        from . import tonality as TN
        out["tonal_stability"] = TN.evaluate_tonal_stability(score)
    except Exception as e:  # noqa: BLE001
        out["tonal_stability"] = {"available": False,
                                   "reason": f"tonal_error: {e}"}
    try:
        from . import motif_metrics as MM
        out["motif_diversity"] = MM.evaluate_motif_diversity(score)
    except Exception as e:  # noqa: BLE001
        out["motif_diversity"] = {"available": False,
                                   "reason": f"motif_error: {e}"}
    return out


def aggregate_theory(results: list[dict], total_bars: int,
                     sample_motif_js: dict | None = None) -> dict:
    """聚合 L3。返回 report 的 ``L3_theory`` 节。

    结构：
    - 平铺的规则违规计数与 ``ending_cadence``（v1.0 兼容）
    - ``harmony_stability`` / ``tonal_stability`` / ``motif_diversity`` 三个子块
      （v1.1）：每个指标是 ``{"mean","std","n"}``（数值）或
      ``{"rate","count","n"}``（布尔）；子块不可用时 ``available:false`` +
      ``reason``
    - ``motif_diversity.sample_motif_js``（跨样本多样性，由 runner 传入）
    """
    n = len(results)
    if n == 0:
        return {"available": False, "reason": "no_samples"}
    if total_bars <= 0:
        total_bars = 1

    out: dict = {"available": True}
    for _rule, label in RULE_NAMES:
        count = sum(int((r.get("per_rule") or {}).get(label, 0))
                    for r in results)
        out[label] = {
            "count": count,
            "per_100_bars": round(count * 100.0 / total_bars, 4),
        }

    cad_types = Counter()
    for r in results:
        cad = r.get("ending_cadence")
        cad_types[cad or "None"] += 1
    authentic = cad_types.get("PAC", 0) + cad_types.get("IAC", 0)
    out["ending_cadence"] = {
        "types": dict(cad_types),
        "authentic_rate": round(authentic / n, 6),
        "n": n,
    }

    # ── v1.1 三项子块 ──
    out["harmony_stability"] = _aggregate_subblock(
        [r.get("harmony_stability") for r in results],
        _HARMONY_METRICS, _HARMONY_BOOL_METRICS, _HARMONY_METADATA)
    out["tonal_stability"] = _aggregate_subblock(
        [r.get("tonal_stability") for r in results],
        _TONAL_METRICS, _TONAL_BOOL_METRICS, _TONAL_METADATA)
    motif_block = _aggregate_subblock(
        [r.get("motif_diversity") for r in results],
        _MOTIF_METRICS, _MOTIF_BOOL_METRICS, _MOTIF_METADATA)
    motif_block["sample_motif_js"] = (
        sample_motif_js if sample_motif_js is not None
        else {"available": False, "reason": "no_multi_sample_data"})
    out["motif_diversity"] = motif_block
    return out


# ── 子块指标清单（v1.1 冻结）──────────────────────────────────

_HARMONY_METRICS = (
    "chord_explainability", "chord_fit_mean", "diatonic_chord_rate",
    "functional_validity", "harmonic_rhythm_changes_per_bar",
    "harmonic_rhythm_strong_beat_rate", "harmonic_rhythm_interval_cv",
)
_HARMONY_BOOL_METRICS = ()

_TONAL_METRICS = (
    "key_confidence", "key_margin", "window_key_agreement",
    "window_tonic_agreement", "in_key_note_rate", "out_of_key_step_rate",
    "pitch_class_entropy", "scale_consistency", "pitch_in_scale_rate",
    "modulation_count", "related_modulation_rate",
    "window_pc_entropy_beat", "window_pc_entropy_1bar",
    "window_pc_entropy_4bar",
)
_TONAL_BOOL_METRICS = ("key_signature_agreement",)

_MOTIF_METRICS = (
    "n_motif_types", "n_motif_occurrences", "motif_ttr",
    "motif_norm_entropy", "motif_types_per_bar", "motif_repetition_rate",
    "motif_long_range_rate", "motif_mean_recurrence_gap_bars",
    "motif_transformation_rate", "longest_repeated_motif_notes",
)
_MOTIF_BOOL_METRICS = ()

_HARMONY_METADATA = ("n_valid_windows", "detected_key")
_TONAL_METADATA = ("n_notes", "detected_key")
_MOTIF_METADATA = ("n_notes",)


def _aggregate_subblock(per_sample: list[dict | None],
                        metrics: tuple[str, ...],
                        bool_metrics: tuple[str, ...] = (),
                        metadata: tuple[str, ...] = ()) -> dict:
    """把逐样本子块结果聚合为 ``{available, <metric>: {mean,std,n}|{rate,count,n}}``。

    - 存在至少一个 ``available=True`` 的样本 → ``available=True``
    - 否则 → ``available=False`` + ``reason``（取第一个可用 reason）
    - 布尔指标用 ``{rate,count,n}``；数值用 ``mean_std``（None 不计入）
    """
    from ..report import mean_std, rate as _rate

    valid = [b for b in per_sample if isinstance(b, dict) and b.get("available")]
    if not valid:
        reason = "no_valid_samples"
        for b in per_sample:
            if isinstance(b, dict) and b.get("reason"):
                reason = b["reason"]
                break
        return {"available": False, "reason": reason}

    out: dict = {"available": True, "n_samples": len(valid)}
    for m in metrics:
        vals = [b.get(m) for b in valid if isinstance(b.get(m), (int, float))
                and not isinstance(b.get(m), bool)]
        out[m] = mean_std([float(v) for v in vals])
    for m in bool_metrics:
        flags = [bool(b.get(m)) for b in valid if b.get(m) is not None]
        out[m] = _rate(flags)
    for m in metadata:
        # 元数据：取第一个可用样本的值（detected_key 等）
        for b in valid:
            if b.get(m) is not None:
                out[m] = b[m]
                break
    return out


def count_bars(scores: list) -> int:
    return sum(bar_count(s) for s in scores)

"""Chopinote Bench 自有乐理规则（**自包含**）。

从 ``chopinote_abc.constraints`` 的 **Score 级规则**迁入，bench 自己维护。
这些是纯乐理判据（平行五度/八度、声部间距/交叉、导音解决），不含任何
模型/tokenizer/语料知识 —— 但 bench 必须能脱离主体仓库独立运行，所以复制
一份、由 bench 自己冻结。

**不要**把 ``chopinote_abc.constraints.evaluate_theory`` 的加权评分搬过来 ——
那是 ABC 引擎 C 层的「单曲生成质量评分」，bench 只做**客观计数**（见
``metrics/theory.py`` 的聚合），两者不是一回事。
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Violation:
    """一次乐理违规记录。"""
    rule: str
    measure: int
    voice: int | None
    severity: str          # "error" / "warning" / "suggestion"
    description: str
    details: dict = field(default_factory=dict)


# ── 声部分离 ─────────────────────────────────────────────────


def separate_voices(score) -> dict[int, list]:
    """按声部分组。

    返回 ``{voice_id: [(pitch, onset, duration, measure_number, staff)]}``。

    有 voice 标记（>1）→ 直接用；否则按 staff 聚类后按中位数拆成低/高两条。
    这段逻辑与 ``chopinote_abc.constraints.separate_voices`` 完全一致，因为
    L3 的规则语义依赖它。
    """
    raw: dict[int, list] = {}
    has_voice_info = False

    for m in score.measures:
        for n in m.notes:
            if n.is_rest:
                continue
            if n.voice > 1:
                has_voice_info = True
            raw.setdefault(n.voice, []).append(
                (n.pitch, n.onset, n.duration, m.number, n.staff))

    if has_voice_info:
        return raw

    clustered: dict[int, list] = {}
    staff_notes: dict[int, list] = {}
    for m in score.measures:
        for n in m.notes:
            if n.is_rest or n.pitch is None:
                continue
            staff_notes.setdefault(n.staff, []).append(
                (n.pitch, n.onset, n.duration, m.number, n.staff))

    voice_id = 1
    for staff, notes in sorted(staff_notes.items()):
        if len(notes) < 4:
            clustered[voice_id] = notes
            voice_id += 1
        else:
            pitches = [n[0] for n in notes if n[0] is not None]
            if not pitches:
                clustered[voice_id] = notes
                voice_id += 1
                continue
            median = sorted(pitches)[len(pitches) // 2]
            low_voice = [n for n in notes if n[0] is not None and n[0] <= median]
            high_voice = [n for n in notes if n[0] is not None and n[0] > median]
            if low_voice and high_voice:
                clustered[voice_id] = low_voice
                clustered[voice_id + 1] = high_voice
                voice_id += 2
            else:
                clustered[voice_id] = notes
                voice_id += 1

    return clustered


def _voice_pitches_by_measure(voice_notes: list, measure_number: int) -> list[int]:
    return [n[0] for n in voice_notes
            if n[3] == measure_number and n[0] is not None]


def key_to_tonic(key_name: str | None) -> int | None:
    """调名 → 主音音级（0–11）。

    支持 ``C_major`` / ``F#_minor`` 形式，也支持 music21 的降号写法
    （``E-_major`` = E♭、``A-`` = A♭）—— 不认识这些会让降号调上的检查静默跳过。
    """
    if not key_name:
        return None
    name = str(key_name).split("_")[0]
    key_map = {
        "C": 0, "C#": 1, "Db": 1, "D": 2, "D#": 3, "Eb": 3,
        "E": 4, "Fb": 4, "F": 5, "F#": 6, "Gb": 6,
        "G": 7, "G#": 8, "Ab": 8, "A": 9, "A#": 10, "Bb": 10,
        "B": 11, "Cb": 11,
        # music21 的降号写法（`-` 代替 `b`）
        "C-": 11, "D-": 1, "E-": 3, "F-": 4, "G-": 6, "A-": 8, "B-": 10,
    }
    return key_map.get(name)


# ── Score 级规则 ─────────────────────────────────────────────


def check_parallel_fifths_score(score) -> list[Violation]:
    """平行五度（相邻小节同两声部都是纯五度）。

    v0.4.4-fix17: 旧实现每对声部找到**第一处**就 ``break``，计数上限等于
    声部对数 —— 再除以 ``total_bars`` 归一化后，32 小节全平行五度与只有
    1 处违规得到同样的 ``per_100_bars``。现在逐小节计数。
    """
    voices = separate_voices(score)
    voice_ids = sorted(voices.keys())
    violations = []

    for i in range(len(voice_ids)):
        for j in range(i + 1, len(voice_ids)):
            v1 = voices[voice_ids[i]]
            v2 = voices[voice_ids[j]]
            prev_is_fifth = False
            for m in score.measures:
                p1 = _voice_pitches_by_measure(v1, m.number)
                p2 = _voice_pitches_by_measure(v2, m.number)
                if p1 and p2:
                    interval = abs(min(p1) - min(p2)) % 12
                    is_fifth = interval == 7
                    if is_fifth and prev_is_fifth:
                        violations.append(Violation(
                            "parallel_fifth", m.number, voice_ids[i],
                            "warning", "平行五度"))
                    prev_is_fifth = is_fifth
                else:
                    prev_is_fifth = False
    return violations


def check_parallel_octaves_score(score) -> list[Violation]:
    """平行八度。

    v0.4.4-fix17: 同 ``check_parallel_fifths_score`` —— 去掉每对声部的
    ``break``，逐小节计数。
    """
    voices = separate_voices(score)
    voice_ids = sorted(voices.keys())
    violations = []

    for i in range(len(voice_ids)):
        for j in range(i + 1, len(voice_ids)):
            v1 = voices[voice_ids[i]]
            v2 = voices[voice_ids[j]]
            prev_is_octave = False
            for m in score.measures:
                p1 = _voice_pitches_by_measure(v1, m.number)
                p2 = _voice_pitches_by_measure(v2, m.number)
                if p1 and p2:
                    interval = abs(min(p1) - min(p2)) % 12
                    is_octave = interval == 0
                    if is_octave and prev_is_octave:
                        violations.append(Violation(
                            "parallel_octave", m.number, voice_ids[i],
                            "warning", "平行八度"))
                    prev_is_octave = is_octave
                else:
                    prev_is_octave = False
    return violations


def check_voice_distance_score(score) -> list[Violation]:
    """相邻声部间距 > 12 半音。"""
    voices = separate_voices(score)
    voice_ids = sorted(voices.keys())
    violations = []
    if len(voice_ids) < 2:
        return violations

    for i in range(len(voice_ids) - 1):
        v_low = voices[voice_ids[i]]
        v_high = voices[voice_ids[i + 1]]
        for m in score.measures:
            p_low = _voice_pitches_by_measure(v_low, m.number)
            p_high = _voice_pitches_by_measure(v_high, m.number)
            if p_low and p_high:
                dist = min(p_high) - max(p_low)
                if dist > 12:
                    violations.append(Violation(
                        "voice_distance", m.number, voice_ids[i],
                        "warning",
                        f"声部 {voice_ids[i]}-{voice_ids[i+1]} 间距 {dist} > 12"))
    return violations


def check_voice_crossing_score(score) -> list[Violation]:
    """声部交叉。"""
    voices = separate_voices(score)
    voice_ids = sorted(voices.keys())
    if len(voice_ids) < 2:
        return []
    violations = []
    for m in score.measures:
        for i in range(len(voice_ids)):
            for j in range(i + 1, len(voice_ids)):
                p_low = _voice_pitches_by_measure(voices[voice_ids[i]], m.number)
                p_high = _voice_pitches_by_measure(voices[voice_ids[j]], m.number)
                if p_low and p_high and max(p_low) > min(p_high):
                    violations.append(Violation(
                        "voice_crossing", m.number, voice_ids[i],
                        "warning",
                        f"声部 {voice_ids[i]}/{voice_ids[j]} 交叉"))
                    break
            else:
                continue
            break
    return violations


def check_leading_tone_score(score) -> list[Violation]:
    """导音未上行解决到主音。"""
    violations = []
    for m in score.measures:
        key_name = m.key_signature
        if not key_name:
            continue
        tonic = key_to_tonic(key_name)
        if tonic is None:
            continue
        leading_tone = (tonic + 11) % 12
        pitches = [(n.pitch, n.onset) for n in m.notes
                   if not n.is_rest and n.pitch is not None]
        pitches.sort(key=lambda x: x[1])
        for i in range(len(pitches) - 1):
            p1_class = pitches[i][0] % 12
            p2_class = pitches[i + 1][0] % 12
            if p1_class == leading_tone and p2_class != tonic:
                violations.append(Violation(
                    "leading_tone_unresolved", m.number, None,
                    "suggestion", "导音未上行解决到主音"))
    return violations


# ── 规则表 ───────────────────────────────────────────────────

SCORE_RULES = [
    check_parallel_fifths_score,
    check_parallel_octaves_score,
    check_voice_distance_score,
    check_voice_crossing_score,
    check_leading_tone_score,
]

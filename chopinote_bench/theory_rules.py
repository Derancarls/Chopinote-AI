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

import bisect
from dataclasses import dataclass, field

from .score import measure_length_quarters


_EPS = 1e-6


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


def _group_voice_notes(score) -> dict[int, list]:
    """按声部身份分组 → ``{voice_id: [(measure_index, measure, note), ...]}``。

    有 voice 标记（任一非休止音符 ``voice > 1``）→ 直接用 ``Note.voice``；
    否则按 staff 聚类后按中位数拆成低/高两条。这是 ``separate_voices`` 的
    唯一分组实现，避免两处逻辑漂移。
    """
    all_notes: list[tuple[int, object, object]] = []
    has_voice_info = False
    for m_idx, m in enumerate(getattr(score, "measures", []) or []):
        for n in m.notes:
            if n.is_rest:
                continue
            if n.voice > 1:
                has_voice_info = True
            if n.pitch is None:
                continue
            all_notes.append((m_idx, m, n))

    groups: dict[int, list] = {}
    if has_voice_info:
        for item in all_notes:
            groups.setdefault(int(item[2].voice), []).append(item)
        return groups

    staff_notes: dict[int, list] = {}
    for item in all_notes:
        staff_notes.setdefault(item[2].staff, []).append(item)

    voice_id = 1
    for _staff, items in sorted(staff_notes.items()):
        if len(items) < 4:
            groups[voice_id] = items
            voice_id += 1
            continue
        pitches = sorted(item[2].pitch for item in items)
        median = pitches[len(pitches) // 2]
        low_voice = [item for item in items if item[2].pitch <= median]
        high_voice = [item for item in items if item[2].pitch > median]
        if low_voice and high_voice:
            groups[voice_id] = low_voice
            groups[voice_id + 1] = high_voice
            voice_id += 2
        else:
            groups[voice_id] = items
            voice_id += 1
    return groups


def separate_voices(score) -> dict[int, list]:
    """按声部分组。

    返回 ``{voice_id: [(pitch, onset, duration, measure_number, staff)]}``。

    有 voice 标记（>1）→ 直接用；否则按 staff 聚类后按中位数拆成低/高两条。
    这段逻辑与 ``chopinote_abc.constraints.separate_voices`` 完全一致，因为
    L3 的规则语义依赖它。
    """
    return {
        vid: [(n.pitch, n.onset, n.duration, m.number, n.staff)
              for (_m_idx, m, n) in items]
        for vid, items in _group_voice_notes(score).items()
    }


def _voice_pitches_by_measure(voice_notes: list, measure_number: int) -> list[int]:
    return [n[0] for n in voice_notes
            if n[3] == measure_number and n[0] is not None]


# ── 事件级声部进行（v0.4.6）──────────────────────────────────
#
# 旧实现只看「相邻小节里两声部的最低音是否保持同一纯音程」，不检查声部
# 是否真的移动 —— 持续五度（两声部都不动）、斜向进行（一声部不动）、反向
# 进行（两声部反向移动但音程不变）都会被误判为平行；同时按小节取最低音
# 还会把和弦/多音声部混在一起。v0.4.6 改为事件级声部进行：
#   * 声部身份沿用 ``_group_voice_notes`` 的分组；
#   * 每个声部把音符展开成全局时间（四分音符为单位）的 [start, end) 区间；
#   * 以两声部共同发声的时刻（音符起始点并集）为比较点，取该时刻的发声音
#     高；若某声部未发声、或同时有多个不同音高（和弦/歧义），跳过该点；
#   * 只有两声部都移动、方向一致（同向）、且前后音程都是纯五/纯八度时
#     才计为平行；持续/斜向/反向/音程改变的进行都不计；
#   * 两声部之间若任一声部有休止/空档，不跨空档比较；
#   * 违规小节号记第二个事件 t1 所在的小节。


def _measure_offsets(measures) -> list[float]:
    starts: list[float] = []
    t = 0.0
    for m in measures:
        starts.append(t)
        t += measure_length_quarters(m)
    return starts


def _measure_number_at(t: float, measures, starts: list[float]) -> int:
    if not measures:
        return 0
    idx = bisect.bisect_right(starts, t + _EPS) - 1
    idx = min(max(idx, 0), len(measures) - 1)
    return int(measures[idx].number)


def _voice_timelines(score):
    """返回 ({voice: [(start, end, pitch), ...]}, measures, starts)。"""
    measures = list(getattr(score, "measures", []) or [])
    starts = _measure_offsets(measures)
    timelines: dict[int, list[tuple[float, float, int]]] = {}
    for vid, items in _group_voice_notes(score).items():
        events = []
        for m_idx, _m, n in items:
            start = starts[m_idx] + float(n.onset)
            end = start + float(n.duration)
            if end <= start + _EPS:
                continue
            events.append((start, end, int(n.pitch)))
        events.sort()
        timelines[vid] = events
    return timelines, measures, starts


def _pitch_series(events: list[tuple[float, float, int]],
                  times: list[float]) -> list[int | None]:
    """在给定时间点上取该声部的发声音高；未发声或和弦歧义 → None。"""
    out: list[int | None] = []
    active: list[tuple[float, int]] = []
    idx = 0
    n = len(events)
    for t in times:
        while idx < n and events[idx][0] <= t + _EPS:
            active.append((events[idx][1], events[idx][2]))
            idx += 1
        active = [(e, p) for (e, p) in active if e > t + _EPS]
        pitches = {p for (_e, p) in active}
        if len(pitches) == 1:
            out.append(next(iter(pitches)))
        else:
            out.append(None)
    return out


def _motion_kind(move_a: int, move_b: int,
                 interval_before: int, interval_after: int) -> str:
    if move_a == 0 and move_b == 0:
        return "static"
    if move_a == 0 or move_b == 0:
        return "oblique"
    if (move_a > 0) != (move_b > 0):
        return "contrary"
    if interval_before == interval_after:
        return "parallel"
    return "similar"


def _motion_transitions(score) -> list[dict]:
    """枚举所有声部对之间的事件级运动（含非违规，用于可解释性/测试）。

    比较点 = 各声部音符起始点 ∪ 各小节起点（小节起点用于识别休止/空档：
    任一声部在该点没有发声音高 → 该点跳过，前后不跨空档比较）。
    """
    timelines, measures, starts = _voice_timelines(score)
    voice_ids = sorted(timelines)
    if len(voice_ids) < 2:
        return []

    all_times = sorted({s for evs in timelines.values()
                        for (s, _e, _p) in evs} | set(starts))
    if len(all_times) < 2:
        return []

    series = {vid: _pitch_series(timelines[vid], all_times) for vid in voice_ids}
    transitions: list[dict] = []
    for i in range(len(voice_ids)):
        for j in range(i + 1, len(voice_ids)):
            va, vb = voice_ids[i], voice_ids[j]
            seq_a, seq_b = series[va], series[vb]
            prev: tuple[float, int, int] | None = None
            for t, pa, pb in zip(all_times, seq_a, seq_b):
                if pa is None or pb is None:
                    prev = None
                    continue
                if prev is None:
                    prev = (t, pa, pb)
                    continue
                t0, pa0, pb0 = prev
                move_a = pa - pa0
                move_b = pb - pb0
                interval_before = abs(pa0 - pb0) % 12
                interval_after = abs(pa - pb) % 12
                transitions.append({
                    "voice_a": va,
                    "voice_b": vb,
                    "times": (t0, t),
                    "pitches_before": (pa0, pb0),
                    "pitches_after": (pa, pb),
                    "moves": (move_a, move_b),
                    "interval_before": interval_before,
                    "interval_after": interval_after,
                    "motion": _motion_kind(move_a, move_b,
                                           interval_before, interval_after),
                    "measure": _measure_number_at(t, measures, starts),
                })
                prev = (t, pa, pb)
    return transitions


def _parallel_perfect_violations(score, target_interval: int,
                                 rule: str, label: str) -> list[Violation]:
    violations: list[Violation] = []
    for tr in _motion_transitions(score):
        if tr["motion"] != "parallel":
            continue
        if (tr["interval_before"] != target_interval
                or tr["interval_after"] != target_interval):
            continue
        violations.append(Violation(
            rule=rule,
            measure=int(tr["measure"]),
            voice=int(tr["voice_a"]),
            severity="warning",
            description=label,
            details={
                "motion": tr["motion"],
                "interval_before": tr["interval_before"],
                "interval_after": tr["interval_after"],
                "voice_a": tr["voice_a"],
                "voice_b": tr["voice_b"],
                "times": list(tr["times"]),
                "pitches_before": list(tr["pitches_before"]),
                "pitches_after": list(tr["pitches_after"]),
                "moves": list(tr["moves"]),
            },
        ))
    return violations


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
    """平行五度（v0.4.6 事件级声部进行）。

    判据：两个不同声部在相邻的两个共同发声音符事件之间，**都移动**、
    移动**方向一致**（同向），且前后音程都是纯五度（mod 12 == 7）。
    持续五度、斜向进行、反向进行、音程改变的进行都不计入。
    """
    return _parallel_perfect_violations(score, 7, "parallel_fifth", "平行五度")


def check_parallel_octaves_score(score) -> list[Violation]:
    """平行八度（v0.4.6 事件级声部进行）。

    判据同 ``check_parallel_fifths_score``，音程改为纯八度/同度（mod 12 == 0）。
    """
    return _parallel_perfect_violations(score, 0, "parallel_octave", "平行八度")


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

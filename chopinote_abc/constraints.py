"""B1 硬约束后端 — 音乐理论规则。

分为两层:
  - Token 级: 生成时实时检查（B1 层使用），不依赖 MusicXML 解析
  - Score 级: 生成后完整评估（C 层使用），依赖 parser.py 的 Score 对象
"""

from __future__ import annotations

import bisect
from dataclasses import dataclass, field
from typing import Optional


_EPS = 1e-6


# ═══════════════════════════════════════════════════════════════
#  Token 级约束 — B 层实时使用（不依赖 Score/MusicXML）
# ═══════════════════════════════════════════════════════════════

@dataclass
class TokenConstraint:
    """Token 级约束结果。"""
    rule: str
    banned_token_ids: list[int] = field(default_factory=list)
    severity: str = "hard"        # "hard" / "soft"
    description: str = ""


def _extract_voice_notes(bar_tokens: list[int], tokenizer
                         ) -> dict[int, list[tuple[int, int]]]:
    """从 token 流里按声部提取音符：{voice: [(note_token_id, interval), ...]}。

    关键：必须按 `<Voice N>` 归属配对，而不是排序后按索引硬配。
    排序抹掉了声部身份，会让 V0 的高音和 V3 的低音被当成"相邻声部"，
    从而产生大量假阳性。
    """
    out: dict[int, list[tuple[int, int]]] = {}
    cur_voice = None
    pending_tid = None
    for t in bar_tokens:
        try:
            s = tokenizer.decode_token(t)
        except Exception:  # noqa: BLE001
            continue
        if s.startswith(tokenizer.VOICE):
            try:
                cur_voice = int(s[len(tokenizer.VOICE) + 1:-1])
            except ValueError:
                cur_voice = None
        elif s.startswith(tokenizer.NOTE_ON) and cur_voice is not None:
            try:
                iv = int(s[len(tokenizer.NOTE_ON) + 1:-1])
            except ValueError:
                continue
            pending_tid = t
            out.setdefault(cur_voice, []).append((t, iv))
    return out


def _prev_voice_notes(prev_bar_notes: list[int], tokenizer) -> dict[int, list[int]]:
    """把上一小节留下的 interval 列表整理成 {voice: [interval]}。

    调用方传入的 prev_bar_notes 若已是 dict 则直接归一化；若是 interval
    列表（旧接口），按出现顺序平均分配到已知声部（退化为单声部比较）。
    """
    if isinstance(prev_bar_notes, dict):
        out: dict[int, list[int]] = {}
        for k, v in prev_bar_notes.items():
            if isinstance(v, (list, tuple)):
                out[int(k)] = [int(x) for x in v]
            elif v is not None:
                out[int(k)] = [int(v)]
        return out
    if isinstance(prev_bar_notes, (list, tuple)):
        return {0: [int(x) for x in prev_bar_notes]}
    return {0: [int(prev_bar_notes)]}


def check_parallel_fifths_octaves_tokens(
    bar_tokens: list[int],
    prev_bar_notes,
    tokenizer,
) -> list[TokenConstraint]:
    """Token 级平行五度/八度检测。

    判据（严格版）：两个**不同声部**在两个相邻小节之间，同时：
      1. 音程类别（mod 12）相同；
      2. 该音程是纯五度（7）或纯八度/同度（0）；
      3. 两个声部都发生了移动（排除共同保持音）。

    返回的 constraint 里 banned_token_ids 是**会形成平行进行的那个
    Note_ON token**，B1 层可以直接合并进禁令集合。
    """
    cur = _extract_voice_notes(bar_tokens, tokenizer)
    prev = _prev_voice_notes(prev_bar_notes, tokenizer)
    voices = sorted(set(cur) & set(prev))
    if len(voices) < 2:
        return []

    constraints: list[TokenConstraint] = []
    for a_i in range(len(voices)):
        for b_i in range(a_i + 1, len(voices)):
            va, vb = voices[a_i], voices[b_i]
            ca, cb = cur[va], cur[vb]
            pa, pb = prev[va], prev[vb]
            if not (ca and cb and pa and pb):
                continue
            # 取各声部本小节的首音与前一小节末音
            iv_a_now, iv_b_now = ca[0][1], cb[0][1]
            iv_a_prev, iv_b_prev = pa[-1], pb[-1]

            iv_prev = abs(iv_b_prev - iv_a_prev) % 12
            iv_now = abs(iv_b_now - iv_a_now) % 12
            if iv_prev not in (0, 7) or iv_now != iv_prev:
                continue
            moved_a = iv_a_now != iv_a_prev
            moved_b = iv_b_now != iv_b_prev
            if not (moved_a and moved_b):
                continue                       # 共同保持音不算平行

            kind = '五度' if iv_prev == 7 else '八度'
            constraints.append(TokenConstraint(
                rule='parallel_fifth' if iv_prev == 7 else 'parallel_octave',
                banned_token_ids=[ca[0][0], cb[0][0]],
                severity='hard',
                description=f'V{va}/V{vb} 平行{kind}',
            ))
    return constraints


def check_voice_crossing_tokens(
    bar_tokens: list[int],
    prev_bar_notes=None,
    tokenizer=None,
) -> list[TokenConstraint]:
    """Token 级声部交叉检测。

    定义：低编号槽（V0=最高）的音高 **低于** 高编号槽（末槽=最低）时，
    记为声部交叉。原实现的判据「相邻升序音跨度 > 12」既不是声部交叉的
    定义，又因为返回空禁令而完全无效，本次重写。

    槽号约定（v0.4.5）：槽位按线平均音高降序 —— V0 最高、末槽最低。
    因此正常情况下 V0 的 pitch > V1 > ... > 末槽（interval 越大音越高）。
    """
    if tokenizer is None:
        return []
    cur = _extract_voice_notes(bar_tokens, tokenizer)
    if len(cur) < 2:
        return []

    # 各声部取首个音
    first: dict[int, tuple[int, int]] = {}
    for v, notes in cur.items():
        if notes:
            first[v] = notes[0]
    voices = sorted(first)
    if len(voices) < 2:
        return []

    constraints: list[TokenConstraint] = []
    for i in range(len(voices) - 1):
        hi_v, lo_v = voices[i], voices[i + 1]
        hi_tid, hi_iv = first[hi_v]
        lo_tid, lo_iv = first[lo_v]
        # 高编号 = 低音区，其 interval 不该大于低编号（高音区）
        if lo_iv > hi_iv:
            constraints.append(TokenConstraint(
                rule='voice_crossing',
                banned_token_ids=[lo_tid],
                severity='hard',
                description=f'V{lo_v} 越过 V{hi_v}',
            ))
    return constraints


def check_extreme_jump_tokens(
    bar_tokens: list[int],
    prev_bar_last_note,
    tokenizer,
    max_jump: int = 24,
) -> list[TokenConstraint]:
    """Token 级极端跳跃检测。

    原实现只生成 description、banned_token_ids 恒为空，等于没有约束力。
    本次改为返回**真正的禁令**：把超出 max_jump 的那个 Note_ON 禁掉。

    prev_bar_last_note 可以是：
      - int：上一小节最后一个音（单声部退化用法）
      - dict：{voice: last_interval}
    """
    if prev_bar_last_note is None:
        return []
    cur = _extract_voice_notes(bar_tokens, tokenizer)

    def _prev_for(v: int):
        if isinstance(prev_bar_last_note, dict):
            return prev_bar_last_note.get(v)
        return prev_bar_last_note

    constraints: list[TokenConstraint] = []
    for v, notes in cur.items():
        prev_iv = _prev_for(v)
        if prev_iv is None or not notes:
            continue
        tid, iv = notes[0]
        jump = abs(iv - prev_iv)
        if jump > max_jump:
            constraints.append(TokenConstraint(
                rule='extreme_jump',
                banned_token_ids=[tid],
                severity='hard',
                description=f'V{v} 跳跃 {jump} 半音 > {max_jump}',
            ))
    return constraints


# ═══════════════════════════════════════════════════════════════
#  Score 级规则 — C 层使用（依赖 parser.py）
# ═══════════════════════════════════════════════════════════════


@dataclass
class Violation:
    """规则违反记录。"""
    rule: str
    measure: int
    voice: int | None
    severity: str         # "error" / "warning" / "suggestion"
    description: str
    details: dict = field(default_factory=dict)


def _group_voice_notes(score) -> dict[int, list]:
    """按声部身份分组 → {voice_id: [(measure_index, measure, note), ...]}。

    有 voice 标记（任一非休止音符 ``voice > 1``）→ 直接用 ``Note.voice``；
    否则按 staff 聚类后按中位数拆成低/高两条。``separate_voices`` 与
    并行进行检测共用这一分组，避免两处逻辑漂移。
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
    """返回 {voice_id: [(pitch, onset, duration, measure_number, staff)]}。

    如果 MusicXML 有 voice 标记 → 直接使用。
    没有 voice 标记（或所有 voice=1）→ 按 staff + pitch 聚类。
    """
    return {
        vid: [(n.pitch, n.onset, n.duration, m.number, n.staff)
              for (_m_idx, m, n) in items]
        for vid, items in _group_voice_notes(score).items()
    }


def _voice_pitches_by_measure(voice_notes: list, measure_number: int) -> list[int]:
    """获取某声部在某小节的音高列表。"""
    return [n[0] for n in voice_notes if n[3] == measure_number and n[0] is not None]


# ── 事件级声部进行（v0.4.6）──────────────────────────────────
#
# 旧实现只看「相邻小节里两声部的最低音是否保持同一纯音程」，不检查声部
# 是否真的移动 —— 持续五度（两声部都不动）、斜向进行（一声部不动）、反向
# 进行（两声部反向移动但音程不变）都会被误判为平行；按小节取最低音还会
# 把和弦/多音声部混在一起。v0.4.6 改为事件级声部进行：
#   * 声部身份沿用 ``_group_voice_notes`` 的分组；
#   * 每个声部把音符展开成全局时间（四分音符为单位）的 [start, end) 区间；
#   * 比较点 = 各声部音符起始点 ∪ 各小节起点（小节起点用于识别休止/空档：
#     任一声部在该点没有发声音高 → 该点跳过，前后不跨空档比较）；
#   * 同一声部在同一时刻有多个不同音高（和弦/歧义）→ 该点跳过；
#   * 只有两声部都移动、方向一致（同向）、且前后音程都是纯五/纯八度时
#     才计为平行；持续/斜向/反向/音程改变的进行都不计；
#   * 违规小节号记第二个事件 t1 所在的小节。


def _measure_length_quarters(measure) -> float:
    ts = getattr(measure, "time_signature", None)
    try:
        num, den = ts
        return float(num) * 4.0 / float(den)
    except (TypeError, ValueError, ZeroDivisionError):
        return 4.0


def _measure_offsets(measures) -> list[float]:
    starts: list[float] = []
    t = 0.0
    for m in measures:
        starts.append(t)
        t += _measure_length_quarters(m)
    return starts


def _measure_number_at(t: float, measures, starts: list[float]) -> int:
    if not measures:
        return 0
    idx = bisect.bisect_right(starts, t + _EPS) - 1
    idx = min(max(idx, 0), len(measures) - 1)
    return int(measures[idx].number)


def _voice_timelines(score):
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
    """枚举所有声部对之间的事件级运动（含非违规，用于可解释性/测试）。"""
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


def parallel_perfect_transitions(score) -> list[dict]:
    """返回所有**平行**进行的详细运动记录（持续/斜向/反向/音程改变已排除）。

    供 C 层 ``review_musicxml`` 逐 bar 归属违规用：``measure`` 字段是第二个
    事件 t1 所在小节号。
    """
    return [tr for tr in _motion_transitions(score)
            if tr["motion"] == "parallel"
            and tr["interval_after"] in (0, 7)]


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


# ── Score 级规则函数 ────────────────────────────────────────


def check_parallel_fifths_score(score) -> list[Violation]:
    """检测平行五度 (Score 级，v0.4.6 事件级声部进行)。

    判据：两个不同声部在相邻两个共同发声音符事件之间，都移动、方向一致
    （同向），且前后音程都是纯五度（mod 12 == 7）。持续五度、斜向进行、
    反向进行、音程改变的进行都不计入。
    """
    return _parallel_perfect_violations(score, 7, 'parallel_fifth', '平行五度')


def check_parallel_octaves_score(score) -> list[Violation]:
    """检测平行八度 (Score 级，v0.4.6 事件级声部进行)。"""
    return _parallel_perfect_violations(score, 0, 'parallel_octave', '平行八度')


def check_voice_distance_score(score) -> list[Violation]:
    """相邻声部间距 > 12 时警告。"""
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
                low_max = max(p_low)
                high_min = min(p_high)
                dist = high_min - low_max
                if dist > 12:
                    violations.append(Violation(
                        'voice_distance', m.number, voice_ids[i],
                        'warning', f'声部 {voice_ids[i]}-{voice_ids[i+1]} 间距 {dist} > 12'))

    return violations


def check_voice_crossing_score(score) -> list[Violation]:
    """检测声部交叉 (Score 级)。"""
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
                if p_low and p_high:
                    if max(p_low) > min(p_high):
                        violations.append(Violation(
                            'voice_crossing', m.number, voice_ids[i],
                            'warning', f'声部 {voice_ids[i]}/{voice_ids[j]} 交叉'))
                        break
            else:
                continue
            break
    return violations


def check_leading_tone_score(score) -> list[Violation]:
    """导音解决检测。"""
    violations = []
    for m in score.measures:
        key_name = m.key_signature
        if not key_name:
            continue
        tonic = _key_to_tonic(key_name)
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
                    'leading_tone_unresolved', m.number, None,
                    'suggestion', '导音未上行解决到主音'))
    return violations


def _key_to_tonic(key_name: str) -> int | None:
    """从调名获取 tonic MIDI class (0-11)。"""
    name = key_name.split('_')[0]
    key_map = {
        'C': 0, 'C#': 1, 'Db': 1, 'D': 2, 'D#': 3, 'Eb': 3,
        'E': 4, 'Fb': 4, 'F': 5, 'F#': 6, 'Gb': 6,
        'G': 7, 'G#': 8, 'Ab': 8, 'A': 9, 'A#': 10, 'Bb': 10,
        'B': 11, 'Cb': 11,
        # v0.4.3: music21 的降号写法是 `-`（`E-` = Eb、`A-` = Ab）。
        # 此前不认识 → 返回 None → 导音检查在降号调上静默跳过。
        'C-': 11, 'D-': 1, 'E-': 3, 'F-': 4, 'G-': 6, 'A-': 8, 'B-': 10,
    }
    return key_map.get(name)


# ── 全部 Score 级规则 ──────────────────────────────────────

SCORE_RULES = [
    check_parallel_fifths_score,
    check_parallel_octaves_score,
    check_voice_distance_score,
    check_voice_crossing_score,
    check_leading_tone_score,
]


def evaluate_theory(score) -> dict:
    """运行所有 Score 级理论规则。

    返回:
        {'score': float (0~1), 'violations': list[Violation], 'by_rule': dict}
    """
    all_violations = []
    for rule in SCORE_RULES:
        all_violations.extend(rule(score))

    penalty = sum(1 for v in all_violations if v.severity == 'error') * 0.15 + \
              sum(1 for v in all_violations if v.severity == 'warning') * 0.05

    score_val = max(0.0, 1.0 - penalty)

    by_rule: dict[str, list] = {}
    for v in all_violations:
        by_rule.setdefault(v.rule, []).append(v)

    return {
        'score': score_val,
        'violations': all_violations,
        'by_rule': {k: [{'measure': v.measure, 'severity': v.severity,
                          'description': v.description} for v in vals]
                    for k, vals in by_rule.items()},
        'n_violations': len(all_violations),
    }

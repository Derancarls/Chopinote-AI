"""v0.4.5-fix8 P2-02: Fast MIDI Converter 跨小节 Voice Slot 稳定性。

## 修复的问题

`_voice_split_piano_notes` 原先每个小节独立按「平均音高降序」给槽位编号。
一旦两小节之间声部音域交叉（两条线相互越过），槽号就会互换 —— 同一条
旋律线在不同小节被写成不同 Voice ID，模型看到的是断裂的声部身份。

修复：传入跨小节累积的 `voice_state`（每槽的最后音高 + 平均音高），用
匹配代价把本小节的线接续到上一小节的槽位；新线分空闲槽，消失的线槽位
释放。`voice_state` 为 None 时行为与旧实现完全一致（首小节语义不变）。
"""

import pytest

torch = pytest.importorskip('torch')

from chopinote_dataset.fast_converter import FastMIDIToREMI


def _n(pitch, dur=16, prog=0, sub=0):
    """构造一个 4-tuple 化的 note 事件（与 _voice_split_piano_notes 输入一致）。"""
    return (prog, sub, pitch, 4, dur, False)


def _split(pos_notes, state=None):
    return FastMIDIToREMI._voice_split_piano_notes(pos_notes, state)


def _pairs(out):
    """返回 {pitch: slot}。"""
    return {pitch: v for pos in out for (_p, v, pitch, *_rest) in out[pos]}


def _two_lines(high, low):
    """两条时间重叠的线（各自占一个槽）。"""
    return {0: [_n(high)], 4: [_n(low)]}


# ═══════════════════════════════════════════════════════════════════
#  1. 首小节行为不变（voice_state 为空 = 旧实现）
# ═══════════════════════════════════════════════════════════════════

def test_first_measure_unchanged_high_pitch_gets_slot0():
    """首小节仍按平均音高降序：高线 → 槽 0，低线 → 槽 1。"""
    out = _split(_two_lines(76, 50))
    assert _pairs(out) == {76: 0, 50: 1}


def test_no_state_matches_legacy_sorting():
    """不传 state 时输出与旧实现一致（下行为旧槽号）。"""
    out = _split(_two_lines(52, 48))
    assert _pairs(out) == {52: 0, 48: 1}


# ═══════════════════════════════════════════════════════════════════
#  2. 相邻两小节 Voice 平均音高交叉 → 槽位不得互换
# ═══════════════════════════════════════════════════════════════════

def test_crossing_lines_keep_slot_across_measures():
    """第二小节两线音域交叉时，槽号必须接续上一小节而非重新排序。"""
    state = {}
    m1 = _two_lines(76, 50)          # 高线→0，低线→1
    out1 = _split(m1, state)
    assert _pairs(out1) == {76: 0, 50: 1}

    # 低线从 50 升到 52；高线从 76 降到 48（两线交叉，48 < 52）
    m2 = _two_lines(52, 48)
    out2 = _split(m2, state)

    p = _pairs(out2)
    assert p[52] == 1, f'低线（50→52）槽位漂移: {p}'
    assert p[48] == 0, f'高线（76→48）槽位漂移: {p}'


def test_without_state_crossing_swaps_slots():
    """对照：无 state 时（旧行为）交叉会让槽号互换。"""
    out = _split(_two_lines(52, 48))
    assert _pairs(out) == {52: 0, 48: 1}, '旧行为会按音高重新排序'


def test_crossing_upward_keeps_slot():
    """反向交叉（低线升到高线之上）同样保持槽位。"""
    state = {}
    _split(_two_lines(70, 52), state)        # 70→0, 52→1
    out = _split(_two_lines(78, 50), state)  # 52→50 仍低，70→78 仍高
    assert _pairs(out) == {78: 0, 50: 1}


def test_nearest_pitch_cost_wins_when_ambiguous():
    """两线大幅交叉时按最近邻代价接续（音高信息唯一的判据）。

    上一小节槽 0=72、槽 1=60；本小节两条线为 58 与 64。
    两种解释的距离和：
      (58→槽0, 64→槽1) = |58-72| + |64-60| = 14 + 4 = 18
      (58→槽1, 64→槽0) = |58-60| + |64-72| =  2 + 8 = 10
    算法按最近邻选后者（58→槽1、64→槽0）。

    这是仅有音高信息时的**固有限制** —— 两条线完全互换位置时无法判定
    真实身份，只能选观测距离最小的解释。测试锁定这一确定行为，避免
    日后改动无意中改变它。
    """
    state = {}
    _split(_two_lines(72, 60), state)         # 72→0, 60→1
    out = _split(_two_lines(58, 64), state)
    p = _pairs(out)
    assert p == {58: 1, 64: 0}, f'最近邻代价接续结果变了: {p}'


def test_small_step_motion_keeps_slot():
    """小幅移动（< 两线间距）时最近邻能正确保持槽位。"""
    state = {}
    _split(_two_lines(72, 60), state)       # 72→0, 60→1
    # 高线降 3、低线升 4 —— 仍在各自邻域内，不交叉
    out = _split(_two_lines(69, 64), state)
    p = _pairs(out)
    assert p[69] == 0, f'高线小幅移动后槽位漂移: {p}'
    assert p[64] == 1, f'低线小幅移动后槽位漂移: {p}'


# ═══════════════════════════════════════════════════════════════════
#  3. 某条 Voice 在小节中短暂休止
# ═══════════════════════════════════════════════════════════════════

def test_voice_resting_one_measure_keeps_slot():
    """一条线短暂休止后回来，仍回到它原来的槽。"""
    state = {}
    _split(_two_lines(76, 50), state)          # 76→0, 50→1
    # 第二小节只有高线在响（低线休止）
    out2 = _split({0: [_n(74)]}, state)
    assert _pairs(out2)[74] == 0

    # 第三小节低线回来
    out3 = _split(_two_lines(72, 48), state)
    p = _pairs(out3)
    assert p[72] == 0 and p[48] == 1, f'休止后槽位未恢复: {p}'


def test_voice_absent_releases_slot():
    """消失的线不占用槽位 —— 新线可以拿到空出来的槽。"""
    state = {}
    _split(_two_lines(76, 50), state)           # 76→0, 50→1
    out2 = _split({0: [_n(74)]}, state)         # 低线消失
    assert _pairs(out2)[74] == 0

    # 新线出现：有槽 1 空闲 → 应复用空槽 1
    out3 = _split({0: [_n(74)], 4: [_n(40)]}, state)
    p = _pairs(out3)
    assert p[74] == 0
    assert p[40] == 1, f'新线应复用空闲槽 1，实际 {p}'


# ═══════════════════════════════════════════════════════════════════
#  4. 新 Voice 在后续小节加入
# ═══════════════════════════════════════════════════════════════════

def test_new_voice_gets_free_slot():
    """后续小节新增一条线，不得挤占已有线的槽位。"""
    state = {}
    _split(_two_lines(76, 50), state)          # 76→0, 50→1
    out = _split({0: [_n(76)], 4: [_n(52)], 8: [_n(64)]}, state)
    p = _pairs(out)
    assert p[76] == 0, f'高层线被挤占: {p}'
    assert p[52] == 1, f'低层线被挤占: {p}'
    assert p[64] == 2, f'新线应拿到槽 2，实际 {p}'


def test_new_voice_new_program_gets_own_slot():
    """不同乐器的新线同样分到独立槽位。"""
    state = {}
    _split(_two_lines(76, 50), state)
    out = _split({0: [_n(76)], 4: [_n(50)],
                  8: [_n(64, prog=40, sub=0)]}, state)
    p = {(prog, pitch): slot
         for pos in out for (prog, slot, pitch, *_r) in out[pos]}
    assert p[(0, 76)] == 0
    assert p[(0, 50)] == 1
    assert p[(40, 64)] == 2, f'新乐器线槽位冲突: {p}'


# ═══════════════════════════════════════════════════════════════════
#  5. 原有简单 Piano MIDI 分轨结果不退化
# ═══════════════════════════════════════════════════════════════════

def test_simple_melody_single_line_one_slot():
    """单旋律线（同一条线内音高起伏）仍然是 1 个槽。

    音符时值取 4 个 position（`dur=4`），三音首尾相接不重叠 → 同一条线。
    """
    pn = {0: [_n(72, dur=4)], 4: [_n(76, dur=4)], 8: [_n(74, dur=4)]}
    out = _split(pn)
    assert len({v for pos in out for (_p, v, *_r) in out[pos]}) == 1


def test_chord_stays_together():
    """和弦不被拆到多个槽（旧行为不变）。"""
    pn = {0: [_n(48), _n(52), _n(55)]}
    out = _split(pn)
    voices = {v for pos in out for (_p, v, *_r) in out[pos]}
    assert len(voices) == 1, f'和弦被拆开: {voices}'


def test_instruments_separated():
    """不同乐器仍分到不同槽。"""
    pn = {0: [_n(60, prog=0), _n(72, prog=40)]}
    out = _split(pn)
    by_prog = {}
    for pos in out:
        for prog, v, *_ in out[pos]:
            by_prog.setdefault(prog, set()).add(v)
    assert not (by_prog.get(0, set()) & by_prog.get(40, set())), \
        f'不同乐器共用槽位: {by_prog}'


# ═══════════════════════════════════════════════════════════════════
#  6. 状态结构正确性
# ═══════════════════════════════════════════════════════════════════

def test_state_records_tracks_with_pitch_info():
    """voice_state 必须记录每个槽位的最后音高与平均音高。"""
    state = {}
    _split(_two_lines(76, 50), state)
    assert 'tracks' in state, 'voice_state 未记录 tracks'
    slots = {t['slot'] for t in state['tracks']}
    assert slots == {0, 1}
    for t in state['tracks']:
        assert 'last_pitch' in t and 'avg_pitch' in t
        assert 'prog' in t and 'sub' in t


def test_state_carries_over_three_measures():
    """连续三小节逐步下降的线仍保持同一槽（不能逐节漂移）。"""
    state = {}
    _split(_two_lines(80, 60), state)     # 80→0, 60→1
    _split(_two_lines(74, 58), state)     # 74→0, 58→1
    out = _split(_two_lines(68, 56), state)
    p = _pairs(out)
    assert p[68] == 0, f'高层线三小节后漂移: {p}'
    assert p[56] == 1, f'低层线三小节后漂移: {p}'

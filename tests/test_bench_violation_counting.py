"""Chopinote Bench L3 违规计数回归测试（v0.4.4-fix17 / v0.4.6）。

v0.4.4-fix17：旧实现每对声部找到**第一处**违规就 ``break``，计数上限等于
声部对数。再除以 ``total_bars`` 归一化成 ``per_100_bars`` 后，32 小节全平行
五度与只有 1 处违规得到同样的分数 —— 评分无法区分「偶发违规」与「全程平行
五度」。修复后逐小节计数，违规数与实际违规小节数一致。

v0.4.6：平行五度/八度的定义改为**事件级声部进行** —— 只有两个声部都移动
且同向、前后音程都是纯五/八度才算平行。**持续保持**（两声部都不动）、
斜向（一声部不动）、反向进行不再计入。下面的 ``_parallel_score`` fixture
因此必须让两个声部真正移动（每小节同向上行），而不是保持固定音高 ——
旧 fixture 是「静态持续五度」，在正确语义下应当 0 违规。
"""

import pytest

from chopinote_bench.ir import Measure, Note, Score
from chopinote_bench.theory_rules import (
    check_parallel_fifths_score,
    check_parallel_octaves_score,
)


def _note(pitch, voice, onset=0.0, duration=4.0):
    return Note(pitch=pitch, onset=onset, duration=duration,
                duration_ticks=int(duration * 480), velocity=64,
                voice=voice, staff=1, is_rest=False,
                is_tie_start=False, is_tie_stop=False)


def _parallel_score(n_bars, interval=7, step=1):
    """构造 n_bars 小节真正做同向平行进行的乐谱。

    voice 1 = 低音，voice 2 = 高音，每小节两个声部都上行 ``step`` 半音，
    音程保持恒定（五度=7，八度=0 mod 12）→ 相邻小节之间是真正的平行进行。
    所有音符都是每小节持续整小节的长音（duration=4.0，拍容量 4.0）。
    """
    measures = []
    for i in range(n_bars):
        low = 48 + i * step
        high = low + interval + (12 if interval == 0 else 0)
        measures.append(Measure(
            number=i + 1, time_signature=(4, 4), key_signature='C_major',
            key_fifths=0, mode='major',
            notes=[_note(low, voice=1), _note(high, voice=2)]))
    return Score(measures=measures)


def _static_score(n_bars, interval=7):
    """两声部整首都保持不动（持续五度/八度）→ 按正确语义 0 违规。"""
    measures = []
    for i in range(n_bars):
        low = 48
        high = low + interval + (12 if interval == 0 else 0)
        measures.append(Measure(
            number=i + 1, time_signature=(4, 4), key_signature='C_major',
            key_fifths=0, mode='major',
            notes=[_note(low, voice=1), _note(high, voice=2)]))
    return Score(measures=measures)


def _single_violation_score():
    """只有一处平行五度：bar1 五度、bar2 五度、bar3 四度。"""
    measures = [
        Measure(number=1, time_signature=(4, 4), key_signature='C_major',
                key_fifths=0, mode='major',
                notes=[_note(48, 1), _note(55, 2)]),      # 五度
        Measure(number=2, time_signature=(4, 4), key_signature='C_major',
                key_fifths=0, mode='major',
                notes=[_note(50, 1), _note(57, 2)]),      # 五度 → 违规
        Measure(number=3, time_signature=(4, 4), key_signature='C_major',
                key_fifths=0, mode='major',
                notes=[_note(52, 1), _note(57, 2)]),      # 四度 → 结束
    ]
    return Score(measures=measures)


# ═══════════════════════════════════════════════════════════════════
#  平行五度
# ═══════════════════════════════════════════════════════════════════


def test_single_violation_counted_once():
    """一处平行五度 → 1 个违规。"""
    v = check_parallel_fifths_score(_single_violation_score())
    assert len(v) == 1, f'应为 1 处违规: {len(v)}'


def test_all_bars_parallel_counts_every_transition():
    """n 小节全平行五度 → n-1 个违规（旧实现只记 1 个）。"""
    n = 8
    v = check_parallel_fifths_score(_parallel_score(n, interval=7))
    assert len(v) == n - 1, (
        f'{n} 小节全平行五度应有 {n-1} 处违规，实际 {len(v)} '
        f'—— 旧实现每对声部找到第一处就 break')


def test_count_scales_with_length():
    """违规数随小节数线性增长（旧实现被声部对数封顶）。"""
    counts = [len(check_parallel_fifths_score(_parallel_score(n, 7)))
              for n in (4, 8, 16)]
    assert counts == [3, 7, 15], f'违规数应随长度增长: {counts}'


def test_long_all_parallel_exceeds_old_cap():
    """32 小节全平行五度的违规数远超旧上限（声部对数 = 1）。"""
    v = check_parallel_fifths_score(_parallel_score(32, 7))
    assert len(v) == 31, f'32 小节全平行应 31 处: {len(v)}'
    assert len(v) > 1, '旧实现会把 31 处压成 1 处'


def test_no_violation_when_interval_changes():
    """音程每小节都变 → 无平行五度。"""
    measures = []
    for i, (low, high) in enumerate([(48, 55), (48, 53), (48, 52), (48, 51)]):
        measures.append(Measure(
            number=i + 1, time_signature=(4, 4), key_signature='C_major',
            key_fifths=0, mode='major',
            notes=[_note(low, 1), _note(high, 2)]))
    v = check_parallel_fifths_score(Score(measures=measures))
    assert len(v) == 0, f'不应有违规: {len(v)}'


def test_violation_records_measure_number():
    """违规记录的小节号应逐个递增（证明没有 break 提前返回）。"""
    v = check_parallel_fifths_score(_parallel_score(5, 7))
    numbers = sorted(x.measure for x in v)
    assert numbers == [2, 3, 4, 5], f'违规小节号应逐个递增: {numbers}'


# ═══════════════════════════════════════════════════════════════════
#  平行八度
# ═══════════════════════════════════════════════════════════════════


def test_octave_single_violation():
    measures = [
        Measure(number=1, time_signature=(4, 4), key_signature='C_major',
                key_fifths=0, mode='major',
                notes=[_note(48, 1), _note(60, 2)]),     # 八度
        Measure(number=2, time_signature=(4, 4), key_signature='C_major',
                key_fifths=0, mode='major',
                notes=[_note(50, 1), _note(62, 2)]),     # 八度 → 违规
        Measure(number=3, time_signature=(4, 4), key_signature='C_major',
                key_fifths=0, mode='major',
                notes=[_note(52, 1), _note(55, 2)]),     # 三度 → 结束
    ]
    v = check_parallel_octaves_score(Score(measures=measures))
    assert len(v) == 1, f'应为 1 处违规: {len(v)}'


def test_octave_all_bars_counted():
    n = 6
    v = check_parallel_octaves_score(_parallel_score(n, interval=0))
    assert len(v) == n - 1, f'{n} 小节全平行八度应有 {n-1} 处: {len(v)}'


def test_octave_count_scales():
    counts = [len(check_parallel_octaves_score(_parallel_score(n, 0)))
              for n in (3, 6, 12)]
    assert counts == [2, 5, 11], f'违规数应随长度增长: {counts}'


# ═══════════════════════════════════════════════════════════════════
#  归一化后的可区分性（评分口径）
# ═══════════════════════════════════════════════════════════════════


def test_per_100_bars_distinguishes_one_from_many():
    """归一化后仍能区分「1 处」与「全程」。

    旧实现下两者 per_100_bars 相同（都被压成 1 个违规）。
    """
    one = len(check_parallel_fifths_score(_single_violation_score()))
    many = len(check_parallel_fifths_score(_parallel_score(32, 7)))
    rate_one = one / 3 * 100
    rate_many = many / 32 * 100
    assert rate_many > rate_one, (
        f'全程平行({rate_many:.1f}/100bars) 应高于偶发({rate_one:.1f}/100bars)')

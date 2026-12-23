"""MIDI 多乐器声部线装配的回归测试（v0.4.5，承接 fix15）。

历史：v0.4.4-fix15 发现 `_split_to_four_voices` 的分组 key 只用 `sub`、
忽略 `_prog`，把 Piano part0 与 Violin part0（都是 sub=0）混成一个 part。
那次的修复只是把分组 key 换成 `(prog, sub)`，输出仍是按音高排名的固定
四声部 SATB。

v0.4.5 把「声部」的定义从「音高排名」改成**源谱声部线**：
  - MusicXML：`<voice>` 严格单声部（实测 (staff, voice) 0 重叠），和弦共享
    同一个 `<voice>`；槽位 = `(part, voice)` 线；
  - MIDI / PDMX：没有原谱 voice 标签，用启发式 —— 同一 `(prog, sub)` 内、
    同一 onset 上**时值相同**的一组音算一个和弦（一条线），线与线按「最近
    空闲」复用，槽号按线平均音高降序。

所以本文件验证的是：
  A/B 每条线（和弦、旋律）不被拆散；
  C/D 不同乐器 / 不同 sub 不合并（fix15 的回归）；
  E 声部槽合法范围 [0, MAX_VOICE_SLOTS)；
  F 输出有序、不丢音；
  G fast_converter 与 converter 语义一致。
"""

import pytest

from chopinote_dataset.converter import _BaseREMI
from chopinote_dataset.tokenizer import REMITokenizer


class _Converter(_BaseREMI):
    """只用于调用 `_split_to_four_voices` 的最小实例。"""

    def __init__(self):
        self.tokenizer = REMITokenizer()
        self.grid_size = 32
        self.quarter_per_position = 0.25


@pytest.fixture(scope='module')
def conv():
    return _Converter()


def _note(prog, sub, pitch, m=0, pos=0, vel=4, dur=4):
    """merged 条目: (measure, pos, prog, sub, priority, kind, data)"""
    return (m, pos, prog, sub, 2, 'n', (pitch, vel, dur))


def _split(conv, merged):
    out = conv._split_to_four_voices(list(merged))
    return [(it[2], it[6][0], it[3]) for it in out if it[5] == 'n']


def _voice_of(conv, merged, prog, pitch):
    for p, pt, v in _split(conv, merged):
        if p == prog and pt == pitch:
            return v
    raise AssertionError(f'prog={prog} pitch={pitch} 未找到')


# ═══════════════════════════════════════════════════════════════════
#  A. 和弦是一个整体，不被按音高拆开
# ═══════════════════════════════════════════════════════════════════

def test_chord_stays_together(conv):
    """同一 onset 同时值的一个和弦 → 一条线 → 一个槽。"""
    merged = [_note(0, 0, 48), _note(0, 0, 52), _note(0, 0, 55)]
    voices = {v for _, _, v in _split(conv, merged)}
    assert len(voices) == 1, f'和弦被拆到多个声部: {voices}'


def test_high_chord_stays_together(conv):
    merged = [_note(0, 0, 72), _note(0, 0, 76), _note(0, 0, 79)]
    voices = {v for _, _, v in _split(conv, merged)}
    assert len(voices) == 1, f'和弦被拆到多个声部: {voices}'


def test_different_durations_split_chords(conv):
    """同一 part 同一 onset 但时值不同 → 两个和弦/两条线 → 两个槽。"""
    merged = [
        _note(0, 0, 76, dur=2), _note(0, 0, 72, dur=2),
        _note(0, 0, 55, dur=4), _note(0, 0, 52, dur=4),
    ]
    voices = {v for _, _, v in _split(conv, merged)}
    assert len(voices) == 2, f'两个不同时值的和弦应分属两条线: {voices}'


# ═══════════════════════════════════════════════════════════════════
#  B. 旋律线：同一 part 的连续单音不被音高排名切碎
# ═══════════════════════════════════════════════════════════════════

def test_melody_stays_in_one_slot(conv):
    """同一 part 的连续单音（不同音高、不同 onset）全程一个槽。"""
    merged = [_note(0, 0, p, pos=i * 4) for i, p in enumerate([72, 76, 74, 72])]
    voices = {v for _, _, v in _split(conv, merged)}
    assert len(voices) == 1, f'旋律被按音高拆开: {voices}'


def test_single_note_still_assigned(conv):
    """单个音也必须拿到合法槽（槽 0）。"""
    assert _voice_of(conv, [_note(0, 0, 72)], 0, 72) == 0


def test_melody_plus_bass_two_lines(conv):
    """同一 part 的旋律 + 持续低音（时值不同）→ 两条线。"""
    merged = [
        _note(0, 0, 72, dur=2), _note(0, 0, 48, dur=4),
    ]
    assert len({v for _, _, v in _split(conv, merged)}) == 2


# ═══════════════════════════════════════════════════════════════════
#  C. 不同乐器（prog）不得被合并 —— fix15 回归
# ═══════════════════════════════════════════════════════════════════

def test_piano_violin_not_merged(conv):
    merged = [
        _note(0, 0, 60), _note(0, 0, 64),      # Piano (prog=0, sub=0)
        _note(40, 0, 72), _note(40, 0, 76),    # Violin (prog=40, sub=0)
    ]
    piano_voices = {v for p, _, v in _split(conv, merged) if p == 0}
    violin_voices = {v for p, _, v in _split(conv, merged) if p == 40}
    assert not (piano_voices & violin_voices), (
        f'Piano {piano_voices} 与 Violin {violin_voices} 声部重叠 —— '
        f'不同乐器被混入同一组')


def test_piano_violin_higher_pitch_gets_lower_slot(conv):
    """槽号按线的平均音高降序：小提琴更高 → 槽号更小。"""
    merged = [
        _note(0, 0, 60), _note(0, 0, 64),
        _note(40, 0, 72), _note(40, 0, 76),
    ]
    assert _voice_of(conv, merged, 40, 76) < _voice_of(conv, merged, 0, 60)


def test_piano_violin_same_sub_id_distinguished(conv):
    merged = [_note(0, 0, 60), _note(40, 0, 72)]
    v_piano = _voice_of(conv, merged, 0, 60)
    v_violin = _voice_of(conv, merged, 40, 72)
    assert v_piano != v_violin, (
        f'同号 sub 的不同乐器拿到同一声部 {v_piano}')


def test_piano_cello_not_merged(conv):
    merged = [
        _note(0, 0, 48), _note(0, 0, 52),
        _note(42, 0, 60), _note(42, 0, 64),
    ]
    piano_voices = {v for p, _, v in _split(conv, merged) if p == 0}
    cello_voices = {v for p, _, v in _split(conv, merged) if p == 42}
    assert not (piano_voices & cello_voices)


@pytest.mark.parametrize('prog_a,prog_b', [(0, 40), (0, 42), (40, 42), (24, 73)])
def test_same_sub_different_programs_always_distinguished(conv, prog_a, prog_b):
    merged = [_note(prog_a, 0, 55), _note(prog_b, 0, 72)]
    va = _voice_of(conv, merged, prog_a, 55)
    vb = _voice_of(conv, merged, prog_b, 72)
    assert va != vb, f'prog{prog_a} 与 prog{prog_b} 的 sub=0 被合并'


def test_three_instruments_same_sub(conv):
    merged = [_note(0, 0, 48), _note(40, 0, 64), _note(42, 0, 55)]
    voices = [v for _, _, v in _split(conv, merged)]
    assert len(set(voices)) == 3, f'三个乐器应拿到三个不同声部: {voices}'


def test_same_sub_different_prog_with_chords(conv):
    merged = [
        _note(0, 0, 60), _note(0, 0, 64), _note(0, 0, 67),
        _note(40, 0, 72), _note(40, 0, 76),
    ]
    piano_voices = {v for p, _, v in _split(conv, merged) if p == 0}
    violin_voices = {v for p, _, v in _split(conv, merged) if p == 40}
    assert not (piano_voices & violin_voices)


# ═══════════════════════════════════════════════════════════════════
#  D. 同一 program 多个 sub 仍是不同 part
# ═══════════════════════════════════════════════════════════════════

def test_same_program_multiple_subtracks_preserved(conv):
    merged = [_note(0, 0, 76, dur=2), _note(0, 1, 60, dur=2), _note(0, 2, 48, dur=2)]
    voices = [v for _, _, v in _split(conv, merged)]
    assert len(set(voices)) == 3, f'三个 sub 应拿到三个不同声部: {voices}'


def test_same_program_two_subtracks_distinct(conv):
    merged = [
        _note(0, 0, 72), _note(0, 0, 76),
        _note(0, 1, 48), _note(0, 1, 52),
    ]
    hi = {v for p, _, v in _split(conv, merged) if p == 0}
    assert len(hi) == 2, f'两个 sub 两个和弦应分到两个槽: {hi}'


def test_multi_program_multi_subtrack(conv):
    merged = [
        _note(0, 0, 76), _note(0, 1, 48),      # Piano 双手
        _note(40, 0, 67),                       # Violin
        _note(42, 0, 52),                       # Cello
    ]
    piano_hi = _voice_of(conv, merged, 0, 76)
    piano_lo = _voice_of(conv, merged, 0, 48)
    violin = _voice_of(conv, merged, 40, 67)
    cello = _voice_of(conv, merged, 42, 52)
    assert len({piano_hi, piano_lo, violin, cello}) == 4, (
        f'四个 part 应拿到四个不同声部: '
        f'{piano_hi},{piano_lo},{violin},{cello}')


# ═══════════════════════════════════════════════════════════════════
#  E. 声部槽合法范围
# ═══════════════════════════════════════════════════════════════════

def test_voice_ids_within_valid_range(conv):
    merged = [
        _note(0, 0, 60), _note(0, 0, 64), _note(0, 1, 48), _note(0, 1, 52),
        _note(40, 0, 72), _note(42, 0, 55), _note(40, 1, 67),
    ]
    voices = [v for _, _, v in _split(conv, merged)]
    assert all(0 <= v < REMITokenizer.MAX_VOICE_SLOTS for v in voices), (
        f'voice 越界: {voices}')
    assert max(voices) < 8


def test_never_exceeds_max_voice_slots(conv):
    """很多条线时槽号仍不越界（压缩到 MAX_VOICE_SLOTS）。"""
    merged = [
        _note(i * 7, 0, 40 + i * 3, pos=i, dur=2)
        for i in range(30)
    ]
    voices = [v for _, _, v in _split(conv, merged)]
    assert all(0 <= v < REMITokenizer.MAX_VOICE_SLOTS for v in voices)


# ═══════════════════════════════════════════════════════════════════
#  F. 输出结构不变量
# ═══════════════════════════════════════════════════════════════════

def test_output_sorted_by_measure_pos_prog_voice(conv):
    merged = [
        _note(40, 0, 72), _note(0, 0, 60),
        _note(0, 1, 48), _note(42, 0, 55),
    ]
    out = conv._split_to_four_voices(list(merged))
    keys = [(it[0], it[1], it[2], it[3], it[4]) for it in out]
    assert keys == sorted(keys), f'输出未排序: {keys}'


def test_all_notes_get_a_voice(conv):
    merged = [
        _note(0, 0, 60), _note(0, 0, 64),
        _note(40, 0, 72), _note(42, 0, 55),
    ]
    out = conv._split_to_four_voices(list(merged))
    notes = [it for it in out if it[5] == 'n']
    assert len(notes) == 4, f'音符数量改变: {len(notes)}'


def test_no_fabricated_voice_for_missing_parts(conv):
    merged = [_note(0, 0, 60), _note(40, 0, 72)]
    voices = [v for _, _, v in _split(conv, merged)]
    assert len(voices) == 2
    assert len(set(voices)) == 2


def test_prog_preserved_in_output(conv):
    merged = [_note(0, 0, 60), _note(40, 0, 72)]
    out = conv._split_to_four_voices(list(merged))
    progs = {it[2] for it in out}
    assert progs == {0, 40}, f'Program 丢失: {progs}'


def test_empty_merged_returns_empty(conv):
    assert conv._split_to_four_voices([]) == []


def test_only_non_note_events(conv):
    merged = [
        (0, 0, 0, 0, 2.5, 'r', (4,)),
        (0, 0, 0, 0, 0, 'x', ('TimeSig', '4/4')),
    ]
    out = conv._split_to_four_voices(list(merged))
    assert len(out) == 2


def test_grace_notes_participate(conv):
    merged = [
        (0, 0, 0, 0, 1.5, 'g', ('appoggiatura', 72, 4, 2)),
        (0, 0, 40, 0, 1.5, 'g', ('appoggiatura', 55, 4, 2)),
    ]
    out = conv._split_to_four_voices(list(merged))
    voices = {it[3] for it in out}
    assert len(voices) == 2, f'两个乐器的 grace note 应分到不同声部: {voices}'


def test_single_note_per_instrument(conv):
    merged = [_note(0, 0, 72), _note(40, 0, 72)]
    voices = [v for _, _, v in _split(conv, merged)]
    assert len(set(voices)) == 2, (
        f'同音高不同乐器应分到不同声部: {voices}')


def test_drum_programs_excluded_by_midi_converter():
    from chopinote_dataset.converter import MIDIToREMI
    assert MIDIToREMI._DRUM_PROGRAMS == set(range(112, 128))


def test_explicit_lines_make_satb_one_to_one(conv):
    """传入显式（原谱）声部线时，4 条线 1:1 映射到 4 个槽。"""
    merged = [
        _note(0, 0, 72), _note(0, 0, 64), _note(0, 0, 55), _note(0, 0, 48),
    ]
    lines = [('p0', '1'), ('p0', '2'), ('p0', '3'), ('p0', '4')]
    out = conv._split_to_four_voices(list(merged), lines=lines)
    mapping = {it[6][0]: it[3] for it in out if it[5] == 'n'}
    assert mapping == {72: 0, 64: 1, 55: 2, 48: 3}


# ═══════════════════════════════════════════════════════════════════
#  G. fast_converter（mido 快速路径）—— 同一语义的第二处实现
# ═══════════════════════════════════════════════════════════════════

def _fast_split(pos_notes):
    from chopinote_dataset.fast_converter import FastMIDIToREMI
    return FastMIDIToREMI._voice_split_piano_notes(pos_notes)


def _fast_note(prog, sub, pitch, vel=4, dur=4):
    return (prog, sub, pitch, vel, dur, False)


def test_fast_converter_separates_instruments():
    pn = {0: [
        _fast_note(0, 0, 60), _fast_note(0, 0, 64),
        _fast_note(40, 0, 72), _fast_note(40, 0, 76),
    ]}
    out = _fast_split(pn)[0]
    piano = {v for p, v, *_ in out if p == 0}
    violin = {v for p, v, *_ in out if p == 40}
    assert not (piano & violin), (
        f'fast_converter: Piano {piano} 与 Violin {violin} 声部重叠')


def test_fast_converter_chord_stays_together():
    """和弦在 fast_converter 同样不被拆开。"""
    pn = {0: [_fast_note(0, 0, 48), _fast_note(0, 0, 52), _fast_note(0, 0, 55)]}
    out = _fast_split(pn)[0]
    voices = {v for _p, v, *_ in out}
    assert len(voices) == 1, f'和弦被拆开: {voices}'


def test_fast_converter_melody_keeps_one_slot():
    pn = {
        0: [_fast_note(0, 0, 72, dur=4)],
        4: [_fast_note(0, 0, 76, dur=4)],
        8: [_fast_note(0, 0, 74, dur=4)],
    }
    out = _fast_split(pn)
    voices = {v for pos in out for _p, v, *_ in out[pos]}
    assert len(voices) == 1, f'旋律被拆到多个槽: {voices}'


def test_fast_converter_matches_converter_semantics(conv):
    """两条实现对同一输入给出一致的声部槽分配。"""
    notes = [(0, 0, 60), (0, 0, 64), (40, 0, 72), (40, 0, 76)]
    pn = {0: [_fast_note(p, s, pt) for p, s, pt in notes]}
    fast_out = _fast_split(pn)[0]
    fast_map = {(p, pitch): v for p, v, pitch, *_ in fast_out}

    merged = [_note(p, s, pt) for p, s, pt in notes]
    slow_map = {(p, pitch): v for p, pitch, v in _split(conv, merged)}

    assert fast_map == slow_map, (
        f'两条实现不一致: fast={fast_map} converter={slow_map}')


def test_fast_converter_three_instruments():
    pn = {0: [
        _fast_note(0, 0, 48), _fast_note(40, 0, 64), _fast_note(42, 0, 55),
    ]}
    out = _fast_split(pn)[0]
    voices = [v for _p, v, *_ in out]
    assert len(set(voices)) == 3, f'三个乐器应拿到三个不同声部: {voices}'


def test_fast_converter_same_program_multi_subtrack():
    pn = {0: [
        _fast_note(0, 0, 76), _fast_note(0, 1, 60), _fast_note(0, 2, 48),
    ]}
    out = _fast_split(pn)[0]
    voices = [v for _p, v, *_ in out]
    assert len(set(voices)) == 3, f'三个 sub 应拿到三个不同声部: {voices}'


def test_fast_converter_single_note():
    pn = {0: [_fast_note(0, 0, 72)]}
    out = _fast_split(pn)[0]
    assert out[0][1] == 0


def test_fast_converter_grouping_uses_prog_not_only_sub():
    """回归：分组 key 必须含 prog。

    Piano 60/72 与 Violin 64/76 在同一 pos 上：若只按 sub 分组，Piano
    与 Violin 会被合成一个「和弦」，共享同一个槽。
    """
    pn = {0: [
        _fast_note(0, 0, 60), _fast_note(0, 0, 72),
        _fast_note(40, 0, 64), _fast_note(40, 0, 76),
    ]}
    out = _fast_split(pn)[0]
    piano = {v for p, v, *_ in out if p == 0}
    violin = {v for p, v, *_ in out if p == 40}
    assert not (piano & violin), (
        f'不同乐器被合并到同一槽: Piano {piano} Violin {violin}')

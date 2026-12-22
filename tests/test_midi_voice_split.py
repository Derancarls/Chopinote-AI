"""MIDI 多乐器 Voice 拆分正确性回归测试（v0.4.4-fix15）。

修复前：``_split_to_four_voices`` 的 ``pos_groups`` / ``sub_pitches`` /
``sub_median`` / ``sub_groups`` 全部只用 ``sub`` 作 key，**完全忽略 `_prog`**。
而 ``part_program_map`` 按 program **独立**计数 sub（``program_counts``），
因此 Piano part0 与 Violin part0 都是 ``sub=0`` —— 不同乐器被当成同一个
part 混在一起，再按音高排序分配 SATB，乐器身份丢失。

Voice 语义（`docs/ARCHITECTURE.md` §2.3 + `config.n_voice_ids` 注释）：
**全曲统一 SATB** —— `<Voice 0..3>` 是声部号，不是「乐器内声部」。
因此修复只改**分组 key**（用 (prog, sub) 区分乐器身份），输出仍是全曲
统一的 SATB，不改变声部编号空间。

本文件检查转换后的**实际声部标签**，不只检查转换是否成功。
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


def _voices(conv, merged):
    """返回 [(prog, pitch, voice), ...]"""
    out = conv._split_to_four_voices(list(merged))
    return [(it[2], it[6][0], it[3]) for it in out
            if it[5] == 'n']


def _voice_of(conv, merged, prog, pitch):
    for p, pt, v in _voices(conv, merged):
        if p == prog and pt == pitch:
            return v
    raise AssertionError(f'prog={prog} pitch={pitch} 未找到')


# ═══════════════════════════════════════════════════════════════════
#  A. 单钢琴 —— 原有转换行为不被破坏
# ═══════════════════════════════════════════════════════════════════


def test_single_piano_two_staves_unchanged(conv):
    """单钢琴双谱表：右手→V0/V1，左手→V3/V2（v0.4.2-fix7 语义不变）。"""
    merged = [
        _note(0, 0, 76),   # 右手高音
        _note(0, 0, 72),   # 右手次高
        _note(0, 1, 52),   # 左手
        _note(0, 1, 48),   # 左手最低
    ]
    assert _voice_of(conv, merged, 0, 76) == 0
    assert _voice_of(conv, merged, 0, 72) == 1
    assert _voice_of(conv, merged, 0, 52) == 2
    assert _voice_of(conv, merged, 0, 48) == 3


def test_single_piano_single_note_high(conv):
    """单 sub 高音区单音 → V0。"""
    assert _voice_of(conv, [_note(0, 0, 72)], 0, 72) == 0


def test_single_piano_single_note_low(conv):
    """单 sub 低音区单音 → V3。"""
    assert _voice_of(conv, [_note(0, 0, 48)], 0, 48) == 3


def test_single_piano_low_chord_stays_in_low_voices(conv):
    """单 sub 低音和弦不得占满 V0/V1（v0.4.2-fix7 的回归）。"""
    merged = [_note(0, 0, 48), _note(0, 0, 52), _note(0, 0, 55)]
    voices = {v for _, _, v in _voices(conv, merged)}
    assert voices <= {2, 3}, f'低音和弦不应占用 V0/V1: {voices}'


def test_single_piano_single_sub_high_chord(conv):
    merged = [_note(0, 0, 72), _note(0, 0, 76), _note(0, 0, 79)]
    voices = {v for _, _, v in _voices(conv, merged)}
    assert voices <= {0, 1}, f'高音和弦应落在 V0/V1: {voices}'


# ═══════════════════════════════════════════════════════════════════
#  B. 钢琴 + 小提琴
# ═══════════════════════════════════════════════════════════════════


def test_piano_violin_not_merged_into_one_group(conv):
    """两个不同 Program 的同号 sub 不得被当成同一 part。"""
    merged = [
        _note(0, 0, 60), _note(0, 0, 64),      # Piano (prog=0, sub=0)
        _note(40, 0, 72), _note(40, 0, 76),    # Violin (prog=40, sub=0)
    ]
    piano_voices = {v for p, _, v in _voices(conv, merged) if p == 0}
    violin_voices = {v for p, _, v in _voices(conv, merged) if p == 40}
    assert not (piano_voices & violin_voices), (
        f'Piano {piano_voices} 与 Violin {violin_voices} 声部重叠 —— '
        f'不同乐器被混入同一组')


def test_piano_violin_high_instrument_gets_soprano(conv):
    """音区更高的小提琴拿 V0/V1，钢琴拿 V2/V3。"""
    merged = [
        _note(0, 0, 60), _note(0, 0, 64),
        _note(40, 0, 72), _note(40, 0, 76),
    ]
    assert _voice_of(conv, merged, 40, 76) == 0
    assert _voice_of(conv, merged, 40, 72) == 1
    assert _voice_of(conv, merged, 0, 64) == 2
    assert _voice_of(conv, merged, 0, 60) == 3


def test_piano_violin_same_sub_id_distinguished(conv):
    """回归：prog0/sub0 与 prog40/sub0 必须被区分（旧实现会合并）。"""
    merged = [_note(0, 0, 60), _note(40, 0, 72)]
    v_piano = _voice_of(conv, merged, 0, 60)
    v_violin = _voice_of(conv, merged, 40, 72)
    assert v_piano != v_violin, (
        f'同号 sub 的不同乐器拿到同一声部 {v_piano} —— 分组 key 未含 prog')


# ═══════════════════════════════════════════════════════════════════
#  C. 钢琴 + 大提琴
# ═══════════════════════════════════════════════════════════════════


def test_piano_cello_not_merged(conv):
    merged = [
        _note(0, 0, 48), _note(0, 0, 52),
        _note(42, 0, 60), _note(42, 0, 64),
    ]
    piano_voices = {v for p, _, v in _voices(conv, merged) if p == 0}
    cello_voices = {v for p, _, v in _voices(conv, merged) if p == 42}
    assert not (piano_voices & cello_voices), (
        f'Piano {piano_voices} 与 Cello {cello_voices} 声部重叠')


def test_piano_cello_voice_assignment(conv):
    merged = [
        _note(0, 0, 48), _note(0, 0, 52),
        _note(42, 0, 60), _note(42, 0, 64),
    ]
    assert _voice_of(conv, merged, 42, 64) == 0
    assert _voice_of(conv, merged, 42, 60) == 1
    assert _voice_of(conv, merged, 0, 52) == 2
    assert _voice_of(conv, merged, 0, 48) == 3


# ═══════════════════════════════════════════════════════════════════
#  D. 两个不同 Program 具有相同 Subtrack ID
# ═══════════════════════════════════════════════════════════════════


@pytest.mark.parametrize('prog_a,prog_b', [(0, 40), (0, 42), (40, 42), (24, 73)])
def test_same_sub_different_programs_always_distinguished(conv, prog_a, prog_b):
    """任意两个不同 Program 的 sub=0 都必须被区分。"""
    merged = [_note(prog_a, 0, 55), _note(prog_b, 0, 72)]
    va = _voice_of(conv, merged, prog_a, 55)
    vb = _voice_of(conv, merged, prog_b, 72)
    assert va != vb, f'prog{prog_a} 与 prog{prog_b} 的 sub=0 被合并'


def test_three_instruments_same_sub(conv):
    """三个乐器都是 sub=0，各自独立分组。"""
    merged = [
        _note(0, 0, 48),
        _note(40, 0, 64),
        _note(42, 0, 55),
    ]
    voices = [v for _, _, v in _voices(conv, merged)]
    assert len(set(voices)) == 3, f'三个乐器应拿到三个不同声部: {voices}'


def test_same_sub_different_prog_with_chords(conv):
    """两个乐器各自的和弦不得互相挤占。"""
    merged = [
        _note(0, 0, 60), _note(0, 0, 64), _note(0, 0, 67),
        _note(40, 0, 72), _note(40, 0, 76),
    ]
    piano_voices = {v for p, _, v in _voices(conv, merged) if p == 0}
    violin_voices = {v for p, _, v in _voices(conv, merged) if p == 40}
    assert not (piano_voices & violin_voices)


# ═══════════════════════════════════════════════════════════════════
#  E. 同一 Program 有多个 Subtrack
# ═══════════════════════════════════════════════════════════════════


def test_same_program_multiple_subtracks_preserved(conv):
    """同一 program 的多个 sub 仍是不同 part。"""
    merged = [
        _note(0, 0, 76),
        _note(0, 1, 60),
        _note(0, 2, 48),
    ]
    voices = [v for _, _, v in _voices(conv, merged)]
    assert len(set(voices)) == 3, f'三个 sub 应拿到三个不同声部: {voices}'


def test_same_program_two_subtracks_hand_split(conv):
    """同 program 双 sub：高的→V0/V1，低的→V2/V3。"""
    merged = [
        _note(0, 0, 72), _note(0, 0, 76),
        _note(0, 1, 48), _note(0, 1, 52),
    ]
    assert _voice_of(conv, merged, 0, 76) == 0
    assert _voice_of(conv, merged, 0, 72) == 1
    assert _voice_of(conv, merged, 0, 52) == 2
    assert _voice_of(conv, merged, 0, 48) == 3


def test_multi_program_multi_subtrack(conv):
    """多乐器 × 多 sub 的组合。"""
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
#  F. 不同音域交叉的乐器
# ═══════════════════════════════════════════════════════════════════


def test_crossing_ranges_still_separated(conv):
    """音域交叉时乐器身份仍被保留（不因音高排序而混淆）。"""
    merged = [
        _note(0, 0, 84), _note(0, 0, 80),      # Piano 高
        _note(40, 0, 55), _note(40, 0, 50),    # Violin 低
    ]
    piano_voices = {v for p, _, v in _voices(conv, merged) if p == 0}
    violin_voices = {v for p, _, v in _voices(conv, merged) if p == 40}
    assert not (piano_voices & violin_voices), (
        f'音域交叉时乐器被混淆: Piano {piano_voices} Violin {violin_voices}')


def test_crossing_ranges_highest_wins_soprano(conv):
    """全曲统一 SATB：最高音拿 V0，不管它属于哪个乐器。"""
    merged = [
        _note(0, 0, 84), _note(0, 0, 80),
        _note(40, 0, 55), _note(40, 0, 50),
    ]
    assert _voice_of(conv, merged, 0, 84) == 0, '全曲最高音应为 V0'
    assert _voice_of(conv, merged, 40, 50) == 3, '全曲最低音应为 V3'


def test_interleaved_pitches_keep_part_identity(conv):
    """两个乐器的音高交错时，各自的 part 归属不变。"""
    merged = [
        _note(0, 0, 60), _note(0, 0, 72),
        _note(40, 0, 64), _note(40, 0, 76),
    ]
    piano = {v for p, _, v in _voices(conv, merged) if p == 0}
    violin = {v for p, _, v in _voices(conv, merged) if p == 40}
    assert not (piano & violin), f'交错音高下乐器被混淆: {piano} vs {violin}'


# ═══════════════════════════════════════════════════════════════════
#  G. 空 Track / Percussion / 异常输入
# ═══════════════════════════════════════════════════════════════════


def test_empty_merged_returns_empty(conv):
    assert conv._split_to_four_voices([]) == []


def test_only_non_note_events(conv):
    """只有非音符事件（休止符/标记）时不做声部分配。"""
    merged = [
        (0, 0, 0, 0, 2.5, 'r', (4,)),
        (0, 0, 0, 0, 0, 'x', ('TimeSig', '4/4')),
    ]
    out = conv._split_to_four_voices(list(merged))
    assert len(out) == 2


def test_grace_notes_participate(conv):
    """grace note ('g') 参与分组，pitch 在 data[1]。"""
    merged = [
        (0, 0, 0, 0, 1.5, 'g', ('appoggiatura', 72, 4, 2)),
        (0, 0, 40, 0, 1.5, 'g', ('appoggiatura', 55, 4, 2)),
    ]
    out = conv._split_to_four_voices(list(merged))
    voices = {it[3] for it in out}
    assert len(voices) == 2, f'两个乐器的 grace note 应分到不同声部: {voices}'


def test_single_note_per_instrument(conv):
    """每个乐器各一个音时不得挤进同一声部。"""
    merged = [_note(0, 0, 72), _note(40, 0, 72)]
    # 相同音高、不同乐器
    voices = [v for _, _, v in _voices(conv, merged)]
    assert len(set(voices)) == 2, (
        f'同音高不同乐器应分到不同声部: {voices}')


def test_drum_programs_excluded_by_midi_converter():
    """MIDI 转换器跳过鼓轨（program 112-127）。"""
    from chopinote_dataset.converter import MIDIToREMI
    assert MIDIToREMI._DRUM_PROGRAMS == set(range(112, 128))


def test_voice_ids_within_valid_range(conv):
    """所有分配的 voice 必须在 0-3 内。"""
    merged = [
        _note(0, 0, 60), _note(0, 0, 64), _note(0, 1, 48), _note(0, 1, 52),
        _note(40, 0, 72), _note(42, 0, 55), _note(40, 1, 67),
    ]
    voices = [v for _, _, v in _voices(conv, merged)]
    assert all(0 <= v <= 3 for v in voices), f'voice 越界: {voices}'


def test_output_sorted_by_measure_pos_prog_voice(conv):
    """输出按 (measure, pos, prog, voice, priority) 排序。"""
    merged = [
        _note(40, 0, 72), _note(0, 0, 60),
        _note(0, 1, 48), _note(42, 0, 55),
    ]
    out = conv._split_to_four_voices(list(merged))
    keys = [(it[0], it[1], it[2], it[3], it[4]) for it in out]
    assert keys == sorted(keys), f'输出未排序: {keys}'


def test_all_notes_get_a_voice(conv):
    """每个音符都必须被分配声部（不能漏）。"""
    merged = [
        _note(0, 0, 60), _note(0, 0, 64),
        _note(40, 0, 72), _note(42, 0, 55),
    ]
    out = conv._split_to_four_voices(list(merged))
    notes = [it for it in out if it[5] == 'n']
    assert len(notes) == 4, f'音符数量改变: {len(notes)}'


def test_no_fabricated_voice_for_missing_parts(conv):
    """不伪造声部：只有 2 个音时不会凭空产生 4 个声部。"""
    merged = [_note(0, 0, 60), _note(40, 0, 72)]
    voices = [v for _, _, v in _voices(conv, merged)]
    assert len(voices) == 2
    assert len(set(voices)) == 2


def test_prog_preserved_in_output(conv):
    """Program 信息在输出中保留（供 _assemble_events 发射 <Program>）。"""
    merged = [_note(0, 0, 60), _note(40, 0, 72)]
    out = conv._split_to_four_voices(list(merged))
    progs = {it[2] for it in out}
    assert progs == {0, 40}, f'Program 丢失: {progs}'


# ═══════════════════════════════════════════════════════════════════
#  fast_converter（mido 快速路径）—— 同一 bug 的第二处实现
# ═══════════════════════════════════════════════════════════════════


def _fast_split(pos_notes):
    from chopinote_dataset.fast_converter import FastMIDIToREMI
    return FastMIDIToREMI._voice_split_piano_notes(pos_notes)


def _fast_note(prog, sub, pitch, vel=4, dur=4):
    return (prog, sub, pitch, vel, dur, False)


def test_fast_converter_separates_instruments():
    """fast_converter 的多乐器同号 sub 不得合并。"""
    pn = {0: [
        _fast_note(0, 0, 60), _fast_note(0, 0, 64),
        _fast_note(40, 0, 72), _fast_note(40, 0, 76),
    ]}
    out = _fast_split(pn)[0]
    piano = {v for p, v, *_ in out if p == 0}
    violin = {v for p, v, *_ in out if p == 40}
    assert not (piano & violin), (
        f'fast_converter: Piano {piano} 与 Violin {violin} 声部重叠')


def test_fast_converter_single_piano_unchanged():
    """fast_converter 单钢琴双谱表行为不变。"""
    pn = {0: [
        _fast_note(0, 0, 76), _fast_note(0, 0, 72),
        _fast_note(0, 1, 48), _fast_note(0, 1, 52),
    ]}
    out = _fast_split(pn)[0]
    by_pitch = {pitch: v for _p, v, pitch, *_ in out}
    assert by_pitch[76] == 0
    assert by_pitch[72] == 1
    assert by_pitch[52] == 2
    assert by_pitch[48] == 3


def test_fast_converter_matches_converter_semantics(conv):
    """两条实现对同一输入给出一致的声部分配。"""
    pn = {0: [
        _fast_note(0, 0, 60), _fast_note(0, 0, 64),
        _fast_note(40, 0, 72), _fast_note(40, 0, 76),
    ]}
    fast_out = _fast_split(pn)[0]
    fast_map = {(p, pitch): v for p, v, pitch, *_ in fast_out}

    merged = [
        _note(0, 0, 60), _note(0, 0, 64),
        _note(40, 0, 72), _note(40, 0, 76),
    ]
    slow_map = {(p, pitch): v for p, pitch, v in _voices(conv, merged)}

    assert fast_map == slow_map, (
        f'两条实现不一致: fast={fast_map} converter={slow_map}')


def test_fast_converter_three_instruments():
    pn = {0: [
        _fast_note(0, 0, 48),
        _fast_note(40, 0, 64),
        _fast_note(42, 0, 55),
    ]}
    out = _fast_split(pn)[0]
    voices = [v for _p, v, *_ in out]
    assert len(set(voices)) == 3, f'三个乐器应拿到三个不同声部: {voices}'


def test_fast_converter_same_program_multi_subtrack():
    pn = {0: [
        _fast_note(0, 0, 76),
        _fast_note(0, 1, 60),
        _fast_note(0, 2, 48),
    ]}
    out = _fast_split(pn)[0]
    voices = [v for _p, v, *_ in out]
    assert len(set(voices)) == 3, f'三个 sub 应拿到三个不同声部: {voices}'


def test_fast_converter_single_note_unchanged():
    """单音位置仍归 V0（fast_converter 的既有行为）。"""
    pn = {0: [_fast_note(0, 0, 72)]}
    out = _fast_split(pn)[0]
    assert out[0][1] == 0


def test_fast_converter_crossing_ranges():
    """音高交错时乐器身份必须保留。

    Piano 60/72 与 Violin 64/76 交错：按 part 分组时 Violin 平均音高更高
    → V0/V1，Piano → V2/V3；若退化成只按 sub 分组，会走单手 pitch-rank
    fallback（76→V0, 72→V1, 64→V2, 60→V3），乐器被拆散。
    """
    pn = {0: [
        _fast_note(0, 0, 60), _fast_note(0, 0, 72),
        _fast_note(40, 0, 64), _fast_note(40, 0, 76),
    ]}
    out = _fast_split(pn)[0]
    by_key = {(p, pitch): v for p, v, pitch, *_ in out}
    # Violin 平均 70 > Piano 平均 66 → Violin 拿 V0/V1
    assert by_key[(40, 76)] == 0
    assert by_key[(40, 64)] == 1
    assert by_key[(0, 72)] == 2
    assert by_key[(0, 60)] == 3
    # 同一乐器的两个音必须落在同一对声部
    piano = {v for p, v, *_ in out if p == 0}
    violin = {v for p, v, *_ in out if p == 40}
    assert piano == {2, 3} and violin == {0, 1}, (
        f'乐器被拆散: Piano {piano} Violin {violin}')


def test_fast_converter_interleaved_keeps_part_identity():
    """交错音高下，同一乐器的音不得被另一乐器挤开。"""
    pn = {0: [
        _fast_note(0, 0, 60), _fast_note(0, 0, 72),
        _fast_note(40, 0, 64), _fast_note(40, 0, 76),
    ]}
    out = _fast_split(pn)[0]
    piano = {v for p, v, *_ in out if p == 0}
    violin = {v for p, v, *_ in out if p == 40}
    assert not (piano & violin), (
        f'交错音高下乐器声部重叠: Piano {piano} Violin {violin}')


def test_fast_converter_grouping_uses_prog_not_only_sub():
    """回归：分组 key 必须含 prog。

    用一组「按 part 分组」与「只按 sub 分组」结果不同的输入 —— 若分组
    key 退回成单独的 sub，Piano 与 Violin 会合并成一个组走 pitch-rank。
    """
    pn = {0: [
        _fast_note(0, 0, 60), _fast_note(0, 0, 72),
        _fast_note(40, 0, 64), _fast_note(40, 0, 76),
    ]}
    out = _fast_split(pn)[0]
    # 只按 sub 分组时会是 pitch-rank：76→V0, 72→V1, 64→V2, 60→V3，
    # 即 Piano 拿到 V1/V3（跨两对声部）。按 part 分组则 Piano 拿 V2/V3。
    piano = sorted(v for p, v, *_ in out if p == 0)
    assert piano == [2, 3], (
        f'Piano 应整体落在低音对 V2/V3，实际 {piano}（疑似退化为只按 sub 分组）')

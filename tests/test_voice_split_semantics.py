"""四声部拆分的语义回归测试（v0.4.2-fix7）。

背景：`_split_to_four_voices` 的 `sub` 字段是「同一 program 内第几个 part」
（见 converter.part_program_map 的构造），不是显式的左右手标签。对标准
钢琴双谱表它恰好是 0=右手 / 1=左手，但对单谱表、多轨、单手片段不成立。

旧实现有两个真实缺陷：

1. `n <= 1` 的短分支无条件把单音塞进 V0。于是「只有左手低音」的位置被标成
   女高音，手信息完全丢失。钢琴谱里左手长音、右手休止的位置不少见。

2. 单 sub 多音走 `v = rank`，一个只出现在低音区的左手和弦（C3-E3-G3）会
   占满 V0/V1/V2，把「女高音」「女低音」用在低音上——voice_samepos 偏置
   和按声部累计的 DurSat 都因此建立在错误归属上。

修复后：先按各 sub 的整体音区（中位数）判定它扮演高音手还是低音手，
再在手内分配声部。单音按手别归位，单 sub 多音整体定位到对应声部对。
"""

import pytest


@pytest.fixture
def split(tokenizer):
    """返回 (pitch → voice) 映射，方便断言。"""
    from chopinote_dataset.converter import MusicXMLToREMI

    conv = MusicXMLToREMI(grid_size=tokenizer.grid_size)

    def _run(cases):
        merged = conv._split_to_four_voices(list(cases))
        out = {}
        for m in merged:
            if m[5] not in ('n', 'g'):
                continue
            pitch = m[6][0] if m[5] == 'n' else m[6][1]
            out[pitch] = m[3]
        return out

    return _run


def _note(pos, sub, pitch, measure=1):
    """构造一个 merged 音符条目 (m, pos, prog, sub, pri, kind, data)。"""
    return (measure, pos, 0, sub, 2, 'n', (pitch, 60, 4, 1))


# ═══════════════════════════════════════════════════════════════════
#  单音：按手别归位，不再一律 V0
# ═══════════════════════════════════════════════════════════════════

def test_single_left_hand_note_goes_to_bass_voice(split):
    """只有左手低音 C3(48) 时必须是 V3，不能是 V0。

    这是修复前最直接的错误：单音短分支写死 V0，左手低音被标成女高音。
    """
    assert split([_note(0, 1, 48)]) == {48: 3}


def test_single_right_hand_note_stays_soprano(split):
    """右手高音 C5(72) 仍是 V0。"""
    assert split([_note(0, 0, 72)]) == {72: 0}


def test_single_note_uses_register_when_one_subtrack(split):
    """单 sub 且只有一个音时，用绝对音区判断（中央 C 为界）。"""
    high = split([_note(0, 0, 72)])
    low = split([_note(0, 0, 40)])
    assert high == {72: 0}
    assert low == {40: 3}


# ═══════════════════════════════════════════════════════════════════
#  双 sub（标准钢琴双手）：保持原有正确行为
# ═══════════════════════════════════════════════════════════════════

def test_two_hands_split_by_subtrack(split):
    """右手 C5 + 左手 C3 → 72 进 V0，48 进 V3。"""
    got = split([_note(0, 0, 72), _note(0, 1, 48)])
    assert got[72] == 0
    assert got[48] == 3


def test_two_hands_chords_follow_hand_not_rank(split):
    """双手各一个三音和弦：右手进 V0/V1，左手进 V3/V2。"""
    cases = [
        _note(0, 0, 79), _note(0, 0, 76), _note(0, 0, 72),   # 右手 G5 E5 C5
        _note(0, 1, 48), _note(0, 1, 52), _note(0, 1, 55),   # 左手 C3 E3 G3
    ]
    got = split(cases)
    # 右手：最高音 V0，其余 V1
    assert got[79] == 0
    assert got[76] == 1 and got[72] == 1
    # 左手：最低音 V3，其余 V2
    assert got[48] == 3
    assert got[52] == 2 and got[55] == 2


# ═══════════════════════════════════════════════════════════════════
#  单 sub 多音：按整体音区定位，不再无条件 V0/V1/V2
# ═══════════════════════════════════════════════════════════════════

def test_single_sub_low_chord_stays_in_bass_register(split):
    """左手和弦 C3-E3-G3 落在低音区，必须进 V2/V3，不能占 V0/V1。

    修复前 `v = rank` 会让 55→V0、52→V1、48→V2，把高音声部用在低音上。
    """
    got = split([_note(0, 1, 48), _note(0, 1, 52), _note(0, 1, 55)])
    assert got[48] == 3, '最低音应为男低音 V3'
    assert got[52] == 2 and got[55] == 2, '其余应为男高音 V2'
    assert 0 not in got.values(), '低音和弦不应占用 V0'
    assert 1 not in got.values(), '低音和弦不应占用 V1'


def test_single_sub_high_chord_stays_in_treble_register(split):
    """右手和弦 C5-E5-G5 落在高音区，进 V0/V1。"""
    got = split([_note(0, 0, 72), _note(0, 0, 76), _note(0, 0, 79)])
    assert got[79] == 0
    assert got[76] == 1 and got[72] == 1
    assert 3 not in got.values(), '高音和弦不应占用 V3'


def test_single_sub_overflow_collapses_into_pair(split):
    """单 sub 超过两音时，多余音并入该声部对的第二声部（不再溢出到另一端）。"""
    cases = [_note(0, 0, p) for p in (84, 81, 79, 76, 72)]  # 5 个高音
    got = split(cases)
    assert got[84] == 0, '最高音 → V0'
    assert all(got[p] == 1 for p in (81, 79, 76, 72)), '其余全部并入 V1'


# ═══════════════════════════════════════════════════════════════════
#  不变量：任何音都必须拿到合法声部
# ═══════════════════════════════════════════════════════════════════

@pytest.mark.parametrize('pitches', [
    [48], [72], [48, 72], [36, 48, 60, 72, 84],
    [40, 43, 47], [79, 76, 72], [60], [59], [61],
])
def test_every_note_gets_a_valid_voice(split, pitches):
    cases = [_note(i * 4, i % 2, p) for i, p in enumerate(pitches)]
    got = split(cases)
    assert len(got) == len(pitches), '每个音都要被分配'
    assert all(v in (0, 1, 2, 3) for v in got.values()), '声部必须是 0-3'


def test_no_voice_is_invented_for_empty_slots(tokenizer):
    """空缺声部不产生任何条目（不填 Rest 的语义，v0.3.4 起）。"""
    from chopinote_dataset.converter import MusicXMLToREMI

    conv = MusicXMLToREMI(grid_size=tokenizer.grid_size)
    out = conv._split_to_four_voices([_note(0, 0, 72)])
    notes = [m for m in out if m[5] in ('n', 'g')]
    assert len(notes) == 1, '单音位置只应产生 1 个条目，不应补出其他声部'
    assert notes[0][3] == 0

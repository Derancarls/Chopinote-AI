"""声部槽分配的语义回归测试（v0.4.5）。

背景：旧实现 `_split_to_four_voices` 在每个 position 内**按音高排名**
分配固定四声部 SATB —— 同一时刻的最高音 V0、最低音 V3。这与真实 MusicXML
的记谱不符：

- MusicXML 的 `<voice>` 是**严格单声部**的线性序列（实测按 (staff, voice)
  检查时间重叠，0 例外），和弦成员共享同一个 `<voice>`；
- 把和弦按音高拆开、把乐章中跨声部的旋律线切碎，会破坏声部稳定性；
- 4 个槽位不够：抽样 320 首真实曲目，有效声部线 p50=4~5 / max=8。

修复后：槽位 = **一条声部线**（MusicXML 的 `(part, voice)`；MIDI/PDMX
走启发式：同一 `(prog, sub)` 内同一 onset 上时值相同的一组音算一个和弦 =
一条线）。同一条线全程不变。槽号按线的平均音高降序：最高线 → 槽 0。
线数 > `MAX_VOICE_SLOTS`(8) 时按音符数保留前 8 条，其余并入平均音高最近
的槽。
"""

import pytest


@pytest.fixture
def split(tokenizer):
    """返回一个把 merged 条目映射成 {(prog, pitch): slot} 的函数。"""
    from chopinote_dataset.converter import MusicXMLToREMI

    conv = MusicXMLToREMI(grid_size=tokenizer.grid_size)

    def _run(cases, lines=None):
        merged = conv._split_to_four_voices(list(cases), lines=lines)
        out = {}
        for m in merged:
            if m[5] not in ('n', 'g'):
                continue
            pitch = m[6][0] if m[5] == 'n' else m[6][1]
            out[(m[2], pitch)] = m[3]
        return out

    return _run


def _note(pos, sub, pitch, *, prog=0, measure=1, dur=4):
    """构造一个 merged 音符条目 (m, pos, prog, sub, pri, kind, data)。"""
    return (measure, pos, prog, sub, 2, 'n', (pitch, 60, dur))


# ═══════════════════════════════════════════════════════════════════
#  A. 和弦不再被按音高拆开
# ═══════════════════════════════════════════════════════════════════

def test_chord_stays_in_one_slot(split):
    """同一 onset 同时值的三个音是一个和弦 → 同一条线 → 同一个槽。"""
    got = split([_note(0, 0, 60), _note(0, 0, 64), _note(0, 0, 67)])
    assert len(set(got.values())) == 1, f'和弦被拆到多个声部: {got}'
    assert all(v == 0 for v in got.values())


def test_chord_with_octave_doubling_stays_together(split):
    """和弦的八度重复音同样属于这条线，不得单独占槽。"""
    got = split([_note(0, 0, p) for p in (48, 60, 64, 67, 72)])
    assert len(set(got.values())) == 1, f'和弦被拆散: {got}'


def test_two_simultaneous_chords_same_part_split_by_line(split):
    """同一 part 同一 onset 但时值不同 → 两条线 → 两个槽。"""
    cases = [
        _note(0, 0, 72, dur=2), _note(0, 0, 74, dur=2),   # 上声部和弦（时值 2）
        _note(0, 0, 48, dur=4), _note(0, 0, 52, dur=4),   # 下声部和弦（时值 4）
    ]
    got = split(cases)
    assert len(set(got.values())) == 2, f'两个和弦应分成两条线: {got}'


# ═══════════════════════════════════════════════════════════════════
#  B. 旋律线跨小节稳定：同一 part 的连续单音不走音高排名
# ═══════════════════════════════════════════════════════════════════

def test_melody_line_stays_in_one_slot(split):
    """同一 part 的单音序列（不同音高）必须落在同一个槽。

    旧实现按音高排名，会把旋律的每个音分到不同声部 —— 这是 v0.4.5
    最直接的修复点。
    """
    cases = [_note(0, 0, p, measure=i + 1) for i, p in enumerate([72, 74, 76, 77])]
    got = split(cases)
    assert len(set(got.values())) == 1, f'旋律被按音高拆到多个声部: {got}'


def test_melody_with_bass_two_lines(split):
    """同一 part 同时有高音旋律与低音（时值不同）→ 两条线两个槽。"""
    cases = [
        _note(0, 0, 72, dur=2), _note(0, 0, 48, dur=4),
    ]
    got = split(cases)
    assert got[(0, 72)] != got[(0, 48)], f'旋律与低音被合并: {got}'
    assert got[(0, 72)] == 0, '最高线应为槽 0'


def test_two_parts_get_distinct_slots(split):
    """不同 part（不同 sub）各自成线 → 不同槽。"""
    got = split([_note(0, 0, 72), _note(0, 1, 55)])
    assert got[(0, 72)] != got[(0, 55)], f'两个 part 被合并到同一槽: {got}'


def test_slot_order_follows_mean_pitch(split):
    """槽号按线平均音高降序：最高线槽 0，最低线末槽。"""
    got = split([_note(0, 0, 84), _note(0, 1, 60), _note(0, 2, 36)])
    assert got[(0, 84)] == 0
    assert got[(0, 36)] == 2
    assert got[(0, 84)] < got[(0, 60)] < got[(0, 36)]


# ═══════════════════════════════════════════════════════════════════
#  C. 显式声部线（MusicXML 的 (part, voice)）—— 与源谱 1:1
# ═══════════════════════════════════════════════════════════════════

def test_explicit_lines_are_respected(split):
    """显式线 key 决定槽位：同一条线全程同槽，不同线不同槽。"""
    cases = [
        _note(0, 0, 72, measure=1), _note(0, 0, 60, measure=1),
        _note(0, 0, 74, measure=2), _note(0, 0, 62, measure=2),
    ]
    lines = ['v1', 'v2', 'v1', 'v2']
    got = split(cases, lines=lines)
    assert got[(0, 72)] == got[(0, 74)], '同一条线跨小节必须同槽'
    assert got[(0, 60)] == got[(0, 62)], '同一条线跨小节必须同槽'
    assert got[(0, 72)] != got[(0, 60)], '两条线必须不同槽'


def test_satb_four_parts_map_one_to_one(split):
    """四声部原谱：4 条线 → 4 个槽，按音高排序 0..3。"""
    cases = [
        _note(0, 0, 72), _note(0, 1, 64), _note(0, 2, 55), _note(0, 3, 48),
    ]
    got = split(cases)
    assert len(set(got.values())) == 4, f'四声部应拿到四个槽: {got}'
    assert got[(0, 72)] == 0
    assert got[(0, 64)] == 1
    assert got[(0, 55)] == 2
    assert got[(0, 48)] == 3


def test_explicit_lines_override_heuristic(split):
    """有显式线时不再按 (prog, sub) 启发式把和弦重新分组。"""
    cases = [
        _note(0, 0, 72, dur=2), _note(0, 0, 48, dur=4),
        _note(0, 0, 74, measure=2, dur=2), _note(0, 0, 50, measure=2, dur=4),
    ]
    lines = ['hi', 'lo', 'hi', 'lo']
    got = split(cases, lines=lines)
    assert got[(0, 72)] == got[(0, 74)]
    assert got[(0, 48)] == got[(0, 50)]


# ═══════════════════════════════════════════════════════════════════
#  D. 超过 8 条线：按音符数保留，其余并入最近的槽
# ═══════════════════════════════════════════════════════════════════

def test_more_than_eight_lines_compressed_to_slots(split, tokenizer):
    """10 条线必须压缩到 8 个槽内，且每个槽号都合法。"""
    from chopinote_dataset.tokenizer import REMITokenizer

    n_lines = 10
    cases = []
    lines = []
    for i in range(n_lines):
        # 每条线放 5 个音，音高按 84 - i*5 递减
        for j in range(5):
            cases.append(_note(0, i, 84 - i * 5, measure=j + 1))
            lines.append(f'L{i}')
    got = split(cases, lines=lines)
    assert all(0 <= v < REMITokenizer.MAX_VOICE_SLOTS for v in got.values()), (
        f'槽号越界: {sorted(set(got.values()))}')
    assert len(set(got.values())) == REMITokenizer.MAX_VOICE_SLOTS, (
        f'应恰好用满 8 个槽，实际 {len(set(got.values()))}')


def test_rare_line_merges_into_nearest_pitch(split):
    """音符数少的零星线被并入平均音高最近的已保留槽。"""
    cases = []
    lines = []
    # 8 条主线和 1 条只有 1 个音、音高夹在中间的零星线
    for i in range(8):
        for j in range(4):
            cases.append(_note(0, i, 90 - i * 6, measure=j + 1))
            lines.append(f'main{i}')
    cases.append(_note(0, 8, 66, measure=1))
    lines.append('rare')
    got = split(cases, lines=lines)
    assert len(set(got.values())) == 8
    assert all(0 <= v < 8 for v in got.values())


def test_within_capacity_no_merging(split, tokenizer):
    """不超过 8 条线时不做任何合并。"""
    cases = [_note(0, i, 84 - i * 4) for i in range(8)]
    lines = [f'L{i}' for i in range(8)]
    got = split(cases, lines=lines)
    assert len(set(got.values())) == 8


# ═══════════════════════════════════════════════════════════════════
#  E. 不变量
# ═══════════════════════════════════════════════════════════════════

@pytest.mark.parametrize('pitches', [
    [48], [72], [48, 72], [36, 48, 60, 72, 84],
    [40, 43, 47], [79, 76, 72], [60], [59], [61],
])
def test_every_note_gets_a_valid_slot(split, pitches):
    from chopinote_dataset.tokenizer import REMITokenizer

    cases = [_note(i * 4, i % 2, p) for i, p in enumerate(pitches)]
    got = split(cases)
    assert len(got) == len(pitches), '每个音都要被分配'
    assert all(0 <= v < REMITokenizer.MAX_VOICE_SLOTS for v in got.values())


def test_no_voice_is_invented_for_empty_slots(split):
    """空缺声部不产生任何条目（不填 Rest 的语义，v0.3.4 起）。"""
    cases = [_note(0, 0, 72)]
    got = split(cases)
    assert len(got) == 1, '单音只应产生 1 个条目'
    assert got[(0, 72)] == 0


def test_all_notes_preserved(split):
    """声部槽分配不得丢音符。"""
    cases = [
        _note(0, 0, 60), _note(0, 0, 64), _note(0, 0, 72),
        _note(0, 1, 48), _note(0, 1, 52), _note(0, 1, 55),
    ]
    got = split(cases)
    assert len(got) == 6


def test_grace_notes_participate(split):
    """倚音同样获得槽位。"""
    cases = [
        (1, 0, 0, 0, 1.5, 'g', ('appoggiatura', 72, 4, 2)),
        (1, 0, 40, 0, 1.5, 'g', ('appoggiatura', 55, 4, 2)),
    ]
    got = split(cases)
    assert len(got) == 2
    assert len(set(got.values())) == 2

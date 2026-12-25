"""v0.4.5-fix8 P2-01: MusicXML Staff-aware Voice Identity。

## 修复的问题

声部线原先按 `(part_idx, voice_id)` 认。但 MusicXML 的 `<voice>` 只在
**单张谱表内**唯一：同一个 Part 的两张谱表可以都用 `<voice>1</voice>`。
只按 voice 认线会把两条独立旋律并成一条。

另外 music21 只在 `<attributes><staves>N</staves>` 出现时才把多谱表 Part
拆成 `PartStaff`；如果文件只有 `<staff>` 标签而没写 `<staves>`，两张谱表的
音会落进同一个 Part 且 staff 信息被丢弃。

修复：
  1. 声部线 id 改为 `f'{staff}:{voice}'`（`_staff_id_of` 从 note.staff 取，
     缺省回退到 `PartStaff` id 的后缀，再不行退 `'1'`）；
  2. 解析前若发现「有多个 staff 号但没有 `<staves>` 声明」，补一个声明，
     让 music21 正常拆成多个 PartStaff。
"""

import pytest

torch = pytest.importorskip('torch')
pytest.importorskip('music21')

from chopinote_dataset.tokenizer import REMITokenizer


# ── MusicXML 构造辅助 ────────────────────────────────────────────────

_HEADER = '''<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE score-partwise PUBLIC "-//Recordare//DTD MusicXML 4.0 Partwise//EN"
 "http://www.musicxml.org/dtds/partwise.dtd">
<score-partwise version="4.0">
  <part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>4</divisions>
        <key><fifths>0</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
'''

_CLEFS = '''        <clef number="1"><sign>G</sign><line>2</line></clef>
        <clef number="2"><sign>F</sign><line>4</line></clef>
      </attributes>
'''

_CLOSE = '''    </measure>
  </part>
</score-partwise>
'''


def _note(step, octave, dur, voice='1', staff=None):
    st = f'<staff>{staff}</staff>' if staff is not None else ''
    return (f'      <note><pitch><step>{step}</step><octave>{octave}</octave>'
            f'</pitch><duration>{dur}</duration><voice>{voice}</voice>'
            f'<type>quarter</type>{st}</note>\n')


def _write(tmp_path, name, body, staves=None):
    st = f'        <staves>{staves}</staves>\n' if staves is not None else ''
    xml = _HEADER + st + _CLEFS + body + _CLOSE
    p = tmp_path / name
    p.write_text(xml, encoding='utf-8')
    return str(p)


def _voices_of(path):
    """转换后取出 (voice_slot, interval) 序列。"""
    from chopinote_dataset.converter import MusicXMLToREMI

    tk = REMITokenizer()
    toks = MusicXMLToREMI().convert(path)
    if isinstance(toks, tuple):
        toks = toks[0]
    ev = tk.detokenize(toks)
    cur = None
    out = []
    for typ, val in ev:
        if typ == REMITokenizer.VOICE:
            cur = val
        elif typ == REMITokenizer.NOTE_ON:
            out.append((cur, val))
    return out


# ═══════════════════════════════════════════════════════════════════
#  1. 单 Part 双 Staff 复用同一 voice id —— 不得被合并
# ═══════════════════════════════════════════════════════════════════

def test_two_staves_same_voice_not_merged(tmp_path):
    """两谱表都用 voice=1 时，必须得到两条独立的声部线（两个槽）。"""
    body = (_note('C', 5, 8, voice='1', staff=1)
            + _note('D', 5, 8, voice='1', staff=1)
            + '      <backup><duration>16</duration></backup>\n'
            + _note('C', 3, 8, voice='1', staff=2)
            + _note('D', 3, 8, voice='1', staff=2))
    path = _write(tmp_path, 'two_staff.musicxml', body, staves=2)

    pairs = _voices_of(path)
    slots = sorted({p[0] for p in pairs})
    assert len(slots) == 2, f'两个谱表被合并成了一条声部线: {slots}'
    assert len(pairs) == 4, f'音符数不对: {len(pairs)}'


def test_two_staves_without_staves_declaration(tmp_path):
    """只有 <staff> 标签、没有 <staves> 声明时也必须分开两个谱表。"""
    body = (_note('C', 5, 8, voice='1', staff=1)
            + _note('D', 5, 8, voice='1', staff=1)
            + '      <backup><duration>16</duration></backup>\n'
            + _note('C', 3, 8, voice='1', staff=2)
            + _note('D', 3, 8, voice='1', staff=2))
    path = _write(tmp_path, 'no_staves_decl.musicxml', body, staves=None)

    pairs = _voices_of(path)
    slots = sorted({p[0] for p in pairs})
    assert len(slots) == 2, (
        f'缺 <staves> 声明时两个谱表被合并（staff identity 丢失）: {slots}')
    assert len(pairs) == 4


def test_two_staves_distinct_note_counts(tmp_path):
    """两条声部线的音符数量必须各自正确。"""
    body = (_note('C', 5, 4, voice='1', staff=1)
            + _note('D', 5, 4, voice='1', staff=1)
            + _note('E', 5, 4, voice='1', staff=1)
            + _note('F', 5, 4, voice='1', staff=1)
            + '      <backup><duration>16</duration></backup>\n'
            + _note('C', 3, 8, voice='1', staff=2)
            + _note('G', 3, 8, voice='1', staff=2))
    path = _write(tmp_path, 'uneven.musicxml', body, staves=2)

    pairs = _voices_of(path)
    by_voice = {}
    for v, iv in pairs:
        by_voice.setdefault(v, []).append(iv)

    assert len(by_voice) == 2, f'应有两个声部槽，实际 {sorted(by_voice)}'
    counts = sorted(len(v) for v in by_voice.values())
    assert counts == [2, 4], f'两条线音符数应为 (2, 4)，实际 {counts}'


# ═══════════════════════════════════════════════════════════════════
#  2. 单 Staff 文件行为不变
# ═══════════════════════════════════════════════════════════════════

def test_single_staff_behavior_unchanged(tmp_path):
    """单谱表文件仍是一条声部线（全部落同一个槽）。"""
    body = (_note('C', 5, 4, voice='1', staff=1)
            + _note('D', 5, 4, voice='1', staff=1)
            + _note('E', 5, 4, voice='1', staff=1)
            + _note('F', 5, 4, voice='1', staff=1))
    path = _write(tmp_path, 'single.musicxml', body, staves=1)

    pairs = _voices_of(path)
    slots = {p[0] for p in pairs}
    assert len(slots) == 1, f'单谱表不该拆成多条线: {slots}'
    assert len(pairs) == 4


def test_single_staff_no_staff_tags(tmp_path):
    """没有任何 <staff> 标签的单谱表文件也要正常处理。"""
    body = (_note('C', 5, 4, voice='1')
            + _note('D', 5, 4, voice='1'))
    path = _write(tmp_path, 'no_staff_tags.musicxml', body, staves=None)

    pairs = _voices_of(path)
    assert len(pairs) == 2
    assert len({p[0] for p in pairs}) == 1


# ═══════════════════════════════════════════════════════════════════
#  3. 缺少 Staff 字段时能够正常处理
# ═══════════════════════════════════════════════════════════════════

def test_missing_staff_field_defaults_to_1():
    """`_staff_id_of` 在 note 无 staff 属性、part 无 Staff 后缀时退 '1'。"""
    from chopinote_dataset.converter import _staff_id_of
    from music21 import note as m21note, stream

    n = m21note.Note(60)
    part = stream.Part()
    part.id = 'P1'
    assert _staff_id_of(n, part) == '1'


def test_staff_id_from_partstaff_suffix():
    """`PartStaff` 的 id 后缀（P1-Staff2）可推断出 staff 号。"""
    from chopinote_dataset.converter import _staff_id_of
    from music21 import note as m21note, stream

    n = m21note.Note(60)
    part = stream.PartStaff()
    part.id = 'P1-Staff2'
    assert _staff_id_of(n, part) == '2'


# ═══════════════════════════════════════════════════════════════════
#  4. staff identity 进入 tokenization（不回退成仅 voice）
# ═══════════════════════════════════════════════════════════════════

def test_voice_line_id_contains_staff():
    """`_voice_line_id` 的返回值必须带上 staff 前缀。"""
    from chopinote_dataset.converter import _voice_line_id
    from music21 import note as m21note

    class _VoiceMap(dict):
        pass

    n = m21note.Note(60)
    n.staff = 2
    vm = _VoiceMap({id(n): '1'})
    line = _voice_line_id(n, vm, None)
    assert line.startswith('2:'), f'line id 缺 staff 前缀: {line}'
    assert line.count(':') == 1, f'格式应为 staff:voice: {line}'


def test_ensure_staves_declaration_noop_on_valid_file(tmp_path):
    """已有 <staves> 声明的文件不应被改写。"""
    from chopinote_dataset.converter import _ensure_staves_declaration

    body = (_note('C', 5, 8, voice='1', staff=1)
            + '      <backup><duration>16</duration></backup>\n'
            + _note('C', 3, 8, voice='1', staff=2))
    path = _write(tmp_path, 'valid.musicxml', body, staves=2)

    assert _ensure_staves_declaration(path) == path, \
        '已有 <staves> 的文件不应被临时改写'


def test_ensure_staves_declaration_injects_when_missing(tmp_path):
    """缺 <staves> 时返回临时文件，且该文件可被 music21 正常解析。"""
    from music21 import converter as m21conv, stream

    from chopinote_dataset.converter import _ensure_staves_declaration

    body = (_note('C', 5, 8, voice='1', staff=1)
            + '      <backup><duration>16</duration></backup>\n'
            + _note('C', 3, 8, voice='1', staff=2))
    path = _write(tmp_path, 'missing_decl.musicxml', body, staves=None)

    fixed = _ensure_staves_declaration(path)
    assert fixed != path, '缺 <staves> 时应产生修补后的临时文件'
    score = m21conv.parse(fixed)
    assert len(score.parts) == 2, '修补后应拆成两个 PartStaff'
    assert all(isinstance(p, stream.PartStaff) for p in score.parts)

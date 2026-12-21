"""低风险缺陷回归测试（v0.4.4-fix4）。

覆盖五个相互独立的修复：
1. KeyAnalyzer 模块不存在 → 分段调性检测永远为空（key_changes 恒为 []）
2. PedalMark 没有 type 属性 → 只发出 start，从不发 end
3. slur 锚点被 analyze 的 flatten 改写成绝对偏移 + 跨谱表小节身份匹配失败
4. renderer 的 octave-shift 方向与 music21 命名相反（8va→up 应为 down）
5. `.tokens` 文件格式（JSON 数组 vs 空格分隔）读写不一致
"""

import json
from pathlib import Path

import pytest

try:
    import music21  # noqa: F401
    _HAS_MUSIC21 = True
except ImportError:  # pragma: no cover
    _HAS_MUSIC21 = False

requires_music21 = pytest.mark.skipif(
    not _HAS_MUSIC21, reason='requires music21')

ROOT = Path(__file__).resolve().parent.parent


# ── 1. KeyAnalyzer ──────────────────────────────────────────────


@requires_music21
def test_key_changes_detects_established_modulation():
    """4 小节 C 大调 + 4 小节 G 大调 → 必须报出 [(0, C), (4, G)]。

    修复前 `analysis.key.KeyAnalyzer` 不存在，异常被 `except: pass` 吞掉，
    key_changes 恒为空列表。
    """
    from music21 import meter, note, stream

    from chopinote_dataset.converter import _key_changes_by_measure

    score = stream.Score()
    part = stream.Part()
    for i in range(8):
        m = stream.Measure(number=i + 1)
        m.timeSignature = meter.TimeSignature('4/4')
        pitches = ['C4', 'E4', 'G4', 'C5'] if i < 4 else ['G4', 'B4', 'D5', 'G5']
        for j, name in enumerate(pitches):
            m.insert(j, note.Note(name, quarterLength=1.0))
        part.append(m)
    score.append(part)

    changes = _key_changes_by_measure(score)
    assert changes, '分段调性检测没有产出任何变化'
    assert changes[0] == (0, 'C')
    assert any(m == 4 and k == 'G' for m, k in changes), changes


# ── 2. 踏板 ─────────────────────────────────────────────────────


@requires_music21
def test_pedal_spanner_emits_start_and_end():
    """PedalMark 没有 type 属性：按下与松开来自 getFirst()/getLast()。"""
    from music21 import expressions, meter, note, stream

    from chopinote_dataset.converter import _collect_pedal_events

    score = stream.Score()
    part = stream.Part()
    m = stream.Measure(number=1)
    m.timeSignature = meter.TimeSignature('4/4')
    a = note.Note('C4', quarterLength=1.0)
    b = note.Note('E4', quarterLength=1.0)
    m.insert(0, a)
    m.insert(1, b)
    pm = expressions.PedalMark()
    pm.addSpannedElements([a, b])
    m.insert(0, pm)
    part.append(m)
    score.append(part)

    events = _collect_pedal_events(part, 0, 0.25, 32)
    kinds = [ev[4] for ev in events]
    assert kinds == ['start', 'end'], events
    assert events[0][:2] == (0, 0)
    assert events[1][:2] == (0, 4)


@requires_music21
def test_conversion_emits_matching_pedal_starts_and_ends():
    from music21 import expressions, meter, note, stream

    from chopinote_dataset.converter import MusicXMLToREMI
    from chopinote_dataset.tokenizer import REMITokenizer

    score = stream.Score()
    part = stream.Part()
    m = stream.Measure(number=1)
    m.timeSignature = meter.TimeSignature('4/4')
    a = note.Note('C4', quarterLength=1.0)
    b = note.Note('E4', quarterLength=1.0)
    m.insert(0, a)
    m.insert(1, b)
    pm = expressions.PedalMark()
    pm.addSpannedElements([a, b])
    m.insert(0, pm)
    part.append(m)
    score.append(part)

    ids = MusicXMLToREMI().convert_score(score)
    events = REMITokenizer().detokenize(ids)
    pedal = [v for t, v in events if t == '<Pedal']
    assert pedal.count('start') == pedal.count('end') == 1, pedal


# ── 3. slur 锚点 ────────────────────────────────────────────────


@requires_music21
def test_key_analysis_does_not_mutate_slur_anchor_offset():
    """analyze('key') 会 flatten 整谱并把锚点偏移改写成绝对值。"""
    from music21 import meter, note, spanner, stream

    from chopinote_dataset.converter import _analyze_key_safe

    score = stream.Score()
    part = stream.Part()
    m = stream.Measure(number=1)
    m.timeSignature = meter.TimeSignature('4/4')
    n1 = note.Note('C4', quarterLength=1.0)
    n2 = note.Note('E4', quarterLength=1.0)
    m.insert(0, n1)
    m.insert(1, n2)
    m.insert(0, spanner.Slur([n1, n2]))
    part.append(m)
    score.append(part)

    slur = list(part.flatten().getElementsByClass(spanner.Slur))[0]
    anchor = slur.getFirst()
    before = anchor.getOffsetInHierarchy(m)

    _analyze_key_safe(score)

    assert anchor.getOffsetInHierarchy(m) == pytest.approx(before)


@requires_music21
def test_slur_emitted_at_note_positions_in_conversion():
    """slur 起止位置必须落在音符所在的小节/位置，而不是被改成绝对偏移。"""
    from music21 import meter, note, spanner, stream

    from chopinote_dataset.converter import MusicXMLToREMI
    from chopinote_dataset.tokenizer import REMITokenizer

    score = stream.Score()
    part = stream.Part()
    m1 = stream.Measure(number=1)
    m1.timeSignature = meter.TimeSignature('4/4')
    a = note.Note('C4', quarterLength=1.0)
    b = note.Note('E4', quarterLength=1.0)
    m1.insert(0, a)
    m1.insert(1, b)
    m1.insert(0, spanner.Slur([a, b]))
    m2 = stream.Measure(number=2)
    m2.insert(0, note.Note('G4', quarterLength=1.0))
    part.append(m1)
    part.append(m2)
    score.append(part)

    ids = MusicXMLToREMI().convert_score(score)
    events = REMITokenizer().detokenize(ids)

    bar_idx = -1
    pos = 0
    slur_positions = []
    for t, v in events:
        if t == '<Bar>':
            bar_idx += 1
            pos = 0
        elif t == '<Position':
            pos = int(v)
        elif t == '<Slur':
            slur_positions.append((bar_idx, pos, v))

    assert slur_positions, '没有产出任何 slur 事件'
    starts = [s for s in slur_positions if s[2] == 'start']
    ends = [s for s in slur_positions if s[2] == 'end']
    assert starts and ends
    assert starts[0][:2] == (0, 0), slur_positions
    assert ends[0][:2] == (0, 4), slur_positions


@requires_music21
def test_cross_staff_anchor_maps_to_same_measure_number():
    """锚点小节属于另一半谱表时，按小节号回退匹配。"""
    from music21 import meter, note, stream

    from chopinote_dataset.converter import _locate_measure_pos

    score = stream.Score()
    upper = stream.Part()
    lower = stream.Part()
    for part in (upper, lower):
        m = stream.Measure(number=1)
        m.timeSignature = meter.TimeSignature('4/4')
        m.insert(0, note.Note('C4', quarterLength=1.0))
        part.append(m)
    score.append(upper)
    score.append(lower)

    lower_note = list(lower.getElementsByClass('Measure')[0].notes)[0]
    assert _locate_measure_pos(lower_note, upper, 0.25, 32) == (0, 0)


def test_slur_pairing_keeps_overlapping_slurs():
    """同一 part 内重叠的 slur 不能被只留一个 open 项的 dict 覆盖。"""
    from chopinote_dataset.renderer import _pair_slurs

    events = [
        (0, 0, 0, 0, 'start'),
        (0, 4, 0, 0, 'start'),
        (0, 8, 0, 0, 'end'),
        (0, 12, 0, 0, 'end'),
    ]
    spans = _pair_slurs(events)
    assert len(spans) == 2, spans


# ── 4. 八度方向 ─────────────────────────────────────────────────


@requires_music21
def test_renderer_octave_8va_exports_as_down(tmp_path):
    """music21 的 8va（升高八度）在 MusicXML 中写作 type="down"。"""
    from chopinote_dataset.renderer import REMIToMusicXML
    from chopinote_dataset.tokenizer import REMITokenizer

    tk = REMITokenizer()
    events = [
        ('<BOS>', None),
        ('<Tonic', 'C'),
        ('<TimeSig', '4/4'),
        ('<Bar>', None),
        ('<Position', 0),
        ('<Program', 0),
        ('<Octave', '8va'),
        ('<Note_ON', 0),
        ('<Velocity', 80),
        ('<Duration', 4),
        ('<Position', 8),
        ('<Octave', 'end'),
        ('<Note_ON', 0),
        ('<Velocity', 80),
        ('<Duration', 4),
        ('<Bar>', None),
        ('<EOS>', None),
    ]
    out = str(tmp_path / 'oct.musicxml')
    REMIToMusicXML().render_from_tokens(tk.tokenize(events), out)
    xml = Path(out).read_text(encoding='utf-8')

    assert '<octave-shift type="down"' in xml
    assert '<octave-shift type="stop"' in xml
    assert '<octave-shift type="up"' not in xml


# ── 5. .tokens 格式 ─────────────────────────────────────────────


def test_token_file_roundtrip_json_canonical(tmp_path):
    from chopinote_dataset.tokenizer import read_token_file, write_token_file

    p = tmp_path / 'a.tokens'
    write_token_file(str(p), [1, 2, 3, 42])
    assert json.loads(p.read_text(encoding='utf-8')) == [1, 2, 3, 42]
    assert read_token_file(str(p)) == [1, 2, 3, 42]


def test_token_file_reads_legacy_whitespace_format(tmp_path):
    from chopinote_dataset.tokenizer import read_token_file

    p = tmp_path / 'legacy.tokens'
    p.write_text('1 2 3 42\n', encoding='utf-8')
    assert read_token_file(str(p)) == [1, 2, 3, 42]


def test_cli_save_tokens_roundtrips_through_loader(tmp_path):
    """save_to_musicxml(save_tokens=True) 写出的文件要能被 load_tokens_file 读回。"""
    from chopinote_dataset.tokenizer import REMITokenizer
    from chopinote_cli.main import load_tokens_file, save_to_musicxml

    tk = REMITokenizer()
    events = [
        ('<BOS>', None),
        ('<Tonic', 'C'),
        ('<TimeSig', '4/4'),
        ('<Bar>', None),
        ('<Position', 0),
        ('<Program', 0),
        ('<Note_ON', 0),
        ('<Velocity', 80),
        ('<Duration', 4),
        ('<Bar>', None),
        ('<EOS>', None),
    ]
    toks = tk.tokenize(events)
    out = tmp_path / 'cli.musicxml'
    save_to_musicxml(toks, tk, str(out), export_midi=False, save_tokens=True)

    tok_path = str(out).rsplit('.musicxml', 1)[0] + '.tokens'
    assert load_tokens_file(tok_path) == toks

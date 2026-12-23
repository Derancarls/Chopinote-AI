"""端到端声部线装配测试（v0.4.5）。

验证 MusicXML → REMI 转换把**原谱的 `<voice>` 线**1:1 映射到声部槽，
而不是像旧实现那样按音高重排成固定四声部 SATB。

覆盖 8 组：
  A. 和弦不按音高拆开（同一 `<voice>` 的和弦共用同一个槽）
  B. 原谱一条线全程稳定（跨小节的旋律不被切碎）
  C. SATB 四声部 1:1 映射
  D. >8 条线时压缩到 8 个槽（按音符数保留、其余并入最近音高）
  E. 声部容量契约：vocab==654 / n_voice_ids==9 / `<Voice 7>` → id 8
  F. MIDI 路径走启发式（无原谱 voice）
  G. renderer 按实际活跃槽位分半（不是固定 V0/V1 vs V2/V3）
  H. bench L1 声部上限 8
"""

import io
import zipfile

import pytest

from chopinote_dataset.tokenizer import REMITokenizer


# ═══════════════════════════════════════════════════════════════════
#  构造最小 MusicXML 的工具
# ═══════════════════════════════════════════════════════════════════

_XML_HEAD = """<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE score-partwise PUBLIC "-//Recordare//DTD MusicXML 3.1 Partwise//EN"
  "http://www.musicxml.org/dtds/partwise.dtd">
<score-partwise version="3.1">
  <part-list>
"""
_XML_PART_HEAD = """    <score-part id="P{pid}">
      <part-name>P{pid}</part-name>
      <score-instrument id="I{pid}"><instrument-name>P{pid}</instrument-name></score-instrument>
      <midi-instrument id="I{pid}"><midi-program>{prog}</midi-program></midi-instrument>
    </score-part>
"""
_XML_PART_BODY = """  <part id="P{pid}">
    <measure number="{m}">
      <attributes>
        <divisions>4</divisions>
        {timesig}
        {clef}
      </attributes>
{notes}
    </measure>
  </part>
"""
_XML_NOTE = """      <note>
        <pitch><step>{step}</step>{alter}<octave>{oct}</octave></pitch>
        <duration>{dur}</duration>
        <voice>{voice}</voice>
        <type>{typ}</type>
        <staff>{staff}</staff>
      </note>
"""


def _pitch_name(midi: int) -> tuple[str, int, str]:
    """MIDI → (step, octave, alter_xml)。alter 必须是独立子元素，不能写进 step。"""
    names = ['C', 'C', 'D', 'D', 'E', 'F', 'F', 'G', 'G', 'A', 'A', 'B']
    sharps = [0, 1, 0, 1, 0, 0, 1, 0, 1, 0, 1, 0]
    step = names[midi % 12]
    alter = sharps[midi % 12]
    alter_xml = f'<alter>{alter}</alter>' if alter else ''
    return step, midi // 12 - 1, alter_xml


def _make_musicxml(parts) -> bytes:
    """parts: [{'prog': 0, 'notes': [(midi, dur, voice, staff), ...]}]

    单小节 4/4，divisions=4（一个四分音符 = 4）。
    """
    out = [_XML_HEAD]
    for i, p in enumerate(parts):
        out.append(_XML_PART_HEAD.format(pid=i + 1, prog=p.get('prog', 0)))
    out.append('  </part-list>\n')
    for i, p in enumerate(parts):
        notes_xml = []
        for (midi, dur, voice, staff) in p['notes']:
            step, oct_, alter_xml = _pitch_name(midi)
            notes_xml.append(_XML_NOTE.format(
                step=step, alter=alter_xml, oct=oct_, dur=dur, voice=voice,
                typ='quarter', staff=staff))
        out.append(_XML_PART_BODY.format(
            pid=i + 1, m=1,
            timesig='<time><beats>4</beats><beat-type>4</beat-type></time>',
            clef='<clef><sign>G</sign><line>2</line></clef>',
            notes=''.join(notes_xml)))
    out.append('</score-partwise>\n')
    return ''.join(out).encode('utf-8')


def _to_mxl(xml: bytes) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w') as z:
        z.writestr('score.musicxml', xml)
        z.writestr('META-INF/container.xml',
                   '<?xml version="1.0" encoding="UTF-8"?><container/>')
    return buf.getvalue()


def _convert_musicxml(tmp_path, xml: bytes):
    """把最小 MusicXML 写到临时文件并跑转换，返回 (token_ids, events)。"""
    from chopinote_dataset.converter import MusicXMLToREMI

    path = tmp_path / 'score.musicxml'
    path.write_bytes(xml)
    conv = MusicXMLToREMI()
    tokens = conv.convert(str(path))
    return tokens


def _notes_with_slot(tokens):
    """从 token 序列里解析出 [(voice_slot, interval), ...]。"""
    tk = REMITokenizer()
    voice_tids = {tk.encode_token(f'<Voice {v}>'): v
                  for v in range(len(tk.VOICE_NAMES))}
    out = []
    cur = None
    for t in tokens:
        if t in voice_tids:
            cur = voice_tids[t]
        elif tk.NOTE_ON and tk.decode_token(t).startswith('<Note_ON'):
            if cur is not None:
                out.append((cur, tk.decode_token(t)))
    return out


# ═══════════════════════════════════════════════════════════════════
#  A. 和弦成组：同一 `<voice>` 的和弦不被按音高拆开
# ═══════════════════════════════════════════════════════════════════

def test_chord_same_voice_not_split(tmp_path):
    """一个三音和弦（同一 `<voice> 1`）必须全部落在同一个声部槽。"""
    xml = _make_musicxml([
        {'prog': 0, 'notes': [(60, 1, 1, 1), (64, 1, 1, 1), (67, 1, 1, 1)]},
    ])
    tokens = _convert_musicxml(tmp_path, xml)
    notes = _notes_with_slot(tokens)
    assert len(notes) == 3, f'token 里的音符数不对: {notes}'
    assert len({slot for slot, _ in notes}) == 1, (
        f'和弦被拆到多个声部槽: {notes}')


def test_chord_plus_melody_two_lines(tmp_path):
    """和弦（voice 2）+ 旋律（voice 1）→ 两条线、两个槽。"""
    xml = _make_musicxml([
        {'prog': 0, 'notes': [
            (72, 1, 1, 1), (60, 1, 2, 1), (64, 1, 2, 1), (67, 1, 2, 1),
        ]},
    ])
    tokens = _convert_musicxml(tmp_path, xml)
    notes = _notes_with_slot(tokens)
    assert len({slot for slot, _ in notes}) == 2, f'应两条线: {notes}'


# ═══════════════════════════════════════════════════════════════════
#  B. 一条原谱线全程稳定
# ═══════════════════════════════════════════════════════════════════

def test_one_voice_line_keeps_one_slot(tmp_path):
    """同一 `<voice>` 里不同音高的音，全程落在同一个声部槽。"""
    xml = _make_musicxml([
        {'prog': 0, 'notes': [(72, 1, 1, 1), (76, 1, 1, 1), (74, 1, 1, 1)]},
    ])
    tokens = _convert_musicxml(tmp_path, xml)
    notes = _notes_with_slot(tokens)
    assert len(notes) == 3
    assert len({slot for slot, _ in notes}) == 1, f'旋律被切碎: {notes}'


# ═══════════════════════════════════════════════════════════════════
#  C. SATB 四声部原谱 1:1 映射
# ═══════════════════════════════════════════════════════════════════

def test_satb_four_parts_one_to_one(tmp_path):
    """4 个独立 part（各 1 条 voice 线）→ 4 个不同声部槽。"""
    xml = _make_musicxml([
        {'prog': 52, 'notes': [(72, 1, 1, 1)]},
        {'prog': 52, 'notes': [(64, 1, 1, 1)]},
        {'prog': 52, 'notes': [(55, 1, 1, 1)]},
        {'prog': 52, 'notes': [(48, 1, 1, 1)]},
    ])
    tokens = _convert_musicxml(tmp_path, xml)
    notes = _notes_with_slot(tokens)
    assert len(notes) == 4
    assert len({slot for slot, _ in notes}) == 4, f'四声部被合并: {notes}'


def test_four_voices_in_one_part(tmp_path):
    """一个 part 里的 4 条 `<voice>` 线 → 4 个不同槽。"""
    xml = _make_musicxml([
        {'prog': 0, 'notes': [
            (72, 1, 1, 1), (64, 1, 2, 1), (55, 1, 3, 1), (48, 1, 4, 1),
        ]},
    ])
    tokens = _convert_musicxml(tmp_path, xml)
    notes = _notes_with_slot(tokens)
    assert len({slot for slot, _ in notes}) == 4, f'四声部被合并: {notes}'


# ═══════════════════════════════════════════════════════════════════
#  D. 超过 8 条线：压缩到 8 个槽
# ═══════════════════════════════════════════════════════════════════

def test_many_voices_compressed_to_eight_slots(tmp_path):
    """10 条 voice 线 → 最多 8 个槽，槽号不越界。"""
    notes = [(30 + i * 4, 1, i + 1, 1) for i in range(10)]
    xml = _make_musicxml([{'prog': 0, 'notes': notes}])
    tokens = _convert_musicxml(tmp_path, xml)
    parsed = _notes_with_slot(tokens)
    slots = {slot for slot, _ in parsed}
    assert max(slots) < REMITokenizer.MAX_VOICE_SLOTS, f'槽号越界: {slots}'
    assert len(slots) <= REMITokenizer.MAX_VOICE_SLOTS


# ═══════════════════════════════════════════════════════════════════
#  E. 声部容量契约
# ═══════════════════════════════════════════════════════════════════

def test_vocab_size_is_654(tokenizer):
    assert tokenizer.vocab_size == 654


def test_eight_voice_tokens_present(tokenizer):
    assert len(tokenizer.VOICE_NAMES) == 8
    for v in range(8):
        tid = tokenizer.encode_token(f'<Voice {v}>')
        assert tokenizer.decode_token(tid) == f'<Voice {v}>'


def test_figv_tokens_for_all_eight_voices(tokenizer):
    """per-voice FigV 覆盖 8 × 11 = 88 个 token。"""
    count = 0
    for v in range(8):
        for i, t in enumerate(tokenizer.FIGURATION_NAMES):
            if t == 'none':
                continue
            name = f'<FigV{v} {t}>'
            tid = tokenizer.encode_token(name)
            assert tokenizer.decode_token(tid) == name, f'缺失 {name}'
            count += 1
    assert count == 8 * 11 == 88


def test_n_voice_ids_is_nine(tokenizer):
    """ModelConfig.n_voice_ids 必须是 9（0=structural, 1..8=Voice 0..7）。"""
    from chopinote_model.config import ModelConfig

    cfg = ModelConfig()
    assert cfg.n_voice_ids == 9
    assert cfg.n_voices == 16, 'n_voices 是 voice_count 桶数，不能改'


def test_model_voice_ids_map_eight_slots(tokenizer):
    """`_build_voice_ids` / `_build_voicefig_ids` 支持到 `<Voice 7>`。"""
    import torch

    from chopinote_model.config import ModelConfig
    from chopinote_model.model import MusicTransformer

    cfg = ModelConfig(vocab_size=654, d_model=64, n_layers=1, n_heads=4,
                      d_ff=128, n_voice_ids=9)
    model = MusicTransformer(cfg)
    # `<Voice 7>` → voice id 8
    v7 = tokenizer.encode_token('<Voice 7>')
    ids = torch.tensor([[v7, tokenizer.encode_token('<Voice 0>')]])
    built = model._build_voice_ids(ids)
    assert int(built[0, 0]) == 8, f'Voice 7 应映射到 8，实际 {int(built[0, 0])}'
    assert int(built[0, 1]) == 1, f'Voice 0 应映射到 1，实际 {int(built[0, 1])}'


def test_vocab_fingerprint_reports_voice_slots(tokenizer):
    fp = tokenizer.vocab_fingerprint()
    assert fp['vocab_size'] == 654
    assert fp['max_voice_slots'] == 8
    assert fp['n_voice_tokens'] == 8
    assert fp['n_figv_tokens'] == 88


# ═══════════════════════════════════════════════════════════════════
#  F. MIDI 路径：无原谱 voice → 启发式
# ═══════════════════════════════════════════════════════════════════

def test_midi_path_uses_heuristic(tmp_path):
    """MIDI 没有 `<voice>` 标签，走 (prog, sub) + 和弦/空闲线启发式。"""
    from music21 import chord as m21chord, instrument, meter, note, stream

    from chopinote_dataset.converter import MIDIToREMI

    score = stream.Score()
    part = stream.Part()
    part.insert(0, instrument.Piano())
    measure = stream.Measure()
    measure.timeSignature = meter.TimeSignature('4/4')
    # 一个三音和弦（同时 onset、同时值）+ 一个旋律音
    measure.insert(0.0, m21chord.Chord(['C4', 'E4', 'G4'], quarterLength=1.0))
    measure.insert(1.0, note.Note('C5', quarterLength=1.0))
    part.append(measure)
    score.append(part)

    converter_ = MIDIToREMI()
    tokens = converter_.convert_score(score)
    tk = REMITokenizer()
    names = [tk.decode_token(t) for t in tokens]
    voice_slots = [int(n.split()[1].rstrip('>'))
                   for n in names if n.startswith('<Voice')]
    assert voice_slots, '没有产生任何声部 token'
    assert all(0 <= s < REMITokenizer.MAX_VOICE_SLOTS for s in voice_slots)


# ═══════════════════════════════════════════════════════════════════
#  G. renderer：按实际活跃槽位分半，而非固定 V0/V1 vs V2/V3
# ═══════════════════════════════════════════════════════════════════

def _parsed_with_piano_slots(slots):
    parts = {}
    for s in slots:
        parts[(0, s)] = {0: {0: [('n', 60, 0.5, 1.0)]}}
    return {'parts': parts, 'total_measures': 1, 'clef_per_measure': {}}


def test_renderer_splits_active_slots_in_half():
    """只有槽 0..1 时：槽 0 → 右手，槽 1 → 左手（不是全塞进右手）。"""
    from chopinote_dataset.renderer import REMIToMusicXML

    renderer = REMIToMusicXML()
    parsed = _parsed_with_piano_slots([0, 1])
    out = renderer._merge_piano_parts(parsed)
    keys = sorted(out['parts'].keys())
    assert keys == [(0, 0), (0, 1)], f'应合并成两行谱表: {keys}'


def test_renderer_eight_slots_split_four_four():
    """8 个槽（真实上限）→ 前 4 槽右手，后 4 槽左手。"""
    from chopinote_dataset.renderer import REMIToMusicXML

    renderer = REMIToMusicXML()
    parsed = _parsed_with_piano_slots(list(range(8)))
    out = renderer._merge_piano_parts(parsed)
    keys = sorted(out['parts'].keys())
    assert keys == [(0, 0), (0, 1)], f'8 槽应合并为两行谱表: {keys}'
    # 每个 hand 应汇集 4 个槽的条目
    for hand in (0, 1):
        n_items = sum(len(v) for positions in out['parts'][(0, hand)].values()
                      for v in positions.values())
        assert n_items == 4, f'手 {hand} 应汇集 4 个槽，实际 {n_items}'


def test_renderer_single_slot_piano():
    """只有 1 个槽的钢琴谱不应被拆成三行或丢音符。"""
    from chopinote_dataset.renderer import REMIToMusicXML

    renderer = REMIToMusicXML()
    parsed = _parsed_with_piano_slots([0])
    out = renderer._merge_piano_parts(parsed)
    keys = sorted(out['parts'].keys())
    assert (0, 0) in keys
    n_items = sum(len(v) for positions in out['parts'][(0, 0)].values()
                  for v in positions.values())
    assert n_items == 1


# ═══════════════════════════════════════════════════════════════════
#  H. bench L1：声部上限 8
# ═══════════════════════════════════════════════════════════════════

def test_bench_max_voices_is_eight():
    from chopinote_bench.metrics import legality as L

    assert L.MAX_VOICES == 8


def test_bench_metrics_version_bumped():
    from chopinote_bench import version as V

    assert V.METRICS_VERSION == "5"

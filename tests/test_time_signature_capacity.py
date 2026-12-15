"""拍号容量回归测试（v0.4.2）。

一个 position 固定为十六分音符（0.25 quarter），小节容量由拍号决定而非
grid_size：4/4 → 16，6/4 → 24，4/2 → 32。旧公式 quarter_per_position =
4.0 / grid_size 隐含"一小节 = 4 quarter"，导致 5/4、6/4、9/8、12/8、3/2、4/2
的小节后段被截断，且无论 grid_size 取多大都无法覆盖。

纯 Python 部分（bar_capacity / B1 容量规则）直接测；converter 端到端需要
music21，缺失时跳过。
"""

import importlib.util
import sys
import types
from pathlib import Path

import pytest

try:  # music21 is only needed by the converter end-to-end section below
    import music21  # noqa: F401
    _HAS_MUSIC21 = True
except ImportError:  # pragma: no cover
    _HAS_MUSIC21 = False

requires_music21 = pytest.mark.skipif(
    not _HAS_MUSIC21, reason='requires music21')

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def tokenizer():
    pkg = types.ModuleType('chopinote_dataset')
    pkg.__path__ = [str(ROOT / 'chopinote_dataset')]
    sys.modules.setdefault('chopinote_dataset', pkg)
    spec = importlib.util.spec_from_file_location(
        'chopinote_dataset.tokenizer', ROOT / 'chopinote_dataset/tokenizer.py')
    module = importlib.util.module_from_spec(spec)
    sys.modules['chopinote_dataset.tokenizer'] = module
    spec.loader.exec_module(module)
    return module.REMITokenizer()


def test_default_grid_covers_longest_meter(tokenizer):
    """默认 grid 必须容纳最长拍号 4/2（8 quarter = 32 个十六分）。"""
    assert tokenizer.grid_size >= 32
    assert tokenizer.bar_capacity('4/2') == 32


@pytest.mark.parametrize('sig,capacity', [
    ('4/4', 16), ('3/4', 12), ('2/4', 8), ('2/2', 16),
    ('5/4', 20), ('6/4', 24), ('3/2', 24), ('4/2', 32),
    ('3/8', 6), ('6/8', 12), ('9/8', 18), ('12/8', 24),
    ('5/8', 10), ('7/8', 14),
])
def test_bar_capacity_follows_meter(tokenizer, sig, capacity):
    assert tokenizer.bar_capacity(sig) == capacity


def test_bar_capacity_falls_back_on_bad_input(tokenizer):
    assert tokenizer.bar_capacity(None) == 16
    assert tokenizer.bar_capacity('bad') == 16
    assert tokenizer.bar_capacity('4/0') == 16


def test_bar_capacity_clamped_to_vocab(tokenizer):
    """容量不得超过 Position 词表上界。"""
    small = tokenizer.bar_capacity('4/2', grid_size=16)
    assert small == 16


def test_position_vocab_spans_full_bar(tokenizer):
    """4/2 的最后一个 position（31）必须有对应 token。"""
    tid = tokenizer.encode_token('<Position 31>')
    assert tokenizer.decode_token(tid) == '<Position 31>'
    tid = tokenizer.encode_token('<Duration 32>')
    assert tokenizer.decode_token(tid) == '<Duration 32>'


@pytest.fixture(scope="module")
def bans():
    """BHardBans 需要 decision 模块；注册包上下文以解析相对导入。"""
    pkg = types.ModuleType('chopinote_abc')
    pkg.__path__ = [str(ROOT / 'chopinote_abc')]
    sys.modules.setdefault('chopinote_abc', pkg)
    spec = importlib.util.spec_from_file_location(
        'chopinote_abc.decision', ROOT / 'chopinote_abc/decision.py')
    module = importlib.util.module_from_spec(spec)
    sys.modules['chopinote_abc.decision'] = module
    spec.loader.exec_module(module)
    return module.BHardBans()


def test_overflow_ban_uses_bar_capacity(bans, tokenizer):
    """6/4 小节 pos 20 处仍允许 Duration 4（容量 24，剩 4）。

    旧逻辑用 grid_size=16 当容量，pos 20 已"溢出"，会禁掉全部 Duration。
    """
    bans.ban_overflow_durations(
        0, cur_pos=20, tokenizer=tokenizer,
        grid_size=tokenizer.grid_size, cum_dur=[20, 0, 0, 0],
        bar_capacity=24)
    d4 = tokenizer.encode_token('<Duration 4>')
    d5 = tokenizer.encode_token('<Duration 5>')
    assert d4 not in bans.duration_overflow
    assert d5 in bans.duration_overflow


def test_note_on_not_banned_in_long_bar(bans, tokenizer):
    """6/4 小节 pos 20 不应被判"已满"。"""
    full = bans.ban_note_on_if_full(
        0, cur_pos=20, tokenizer=tokenizer,
        grid_size=tokenizer.grid_size, cum_dur=[20, 0, 0, 0],
        bar_capacity=24)
    assert full is False


def test_note_on_banned_at_true_capacity(bans, tokenizer):
    """4/4 小节 pos 16 才是真的满。"""
    full = bans.ban_note_on_if_full(
        0, cur_pos=16, tokenizer=tokenizer,
        grid_size=tokenizer.grid_size, cum_dur=[16, 0, 0, 0],
        bar_capacity=16)
    assert full is True


def test_legacy_call_without_capacity_uses_grid(bans, tokenizer):
    """不传 bar_capacity 的旧调用方回退到 grid_size 语义。"""
    bans.ban_overflow_durations(
        0, cur_pos=12, tokenizer=tokenizer,
        grid_size=16, cum_dur=[12, 0, 0, 0])
    d4 = tokenizer.encode_token('<Duration 4>')
    d5 = tokenizer.encode_token('<Duration 5>')
    assert d4 not in bans.duration_overflow
    assert d5 in bans.duration_overflow


# ── converter 端到端（需 music21）──────────────────────────────
# NOTE: this used to be a module-level `pytest.importorskip('music21')` placed
# here, which skipped EVERY test above it too — including the 22 pure-Python
# bar_capacity / B1-capacity tests that the `contracts` CI job (pytest only,
# no music21) is meant to run. Use a skipif marker on the music21 tests only.


def _write_meter_score(sig: str, n_notes: int, ql: float, path: str):
    from music21 import stream, note, meter, key, instrument, clef
    s = stream.Score()
    p = stream.Part()
    p.insert(0, instrument.Piano())
    p.insert(0, clef.TrebleClef())
    p.insert(0, key.Key('C'))
    m = stream.Measure(number=1)
    m.insert(0, meter.TimeSignature(sig))
    for _ in range(n_notes):
        m.append(note.Note('C4', quarterLength=ql))
    p.append(m)
    s.insert(0, p)
    s.write('musicxml', fp=path)


@pytest.mark.parametrize('sig,n_notes,ql,max_pos', [
    ('6/4', 6, 1.0, 20),
    ('4/2', 8, 1.0, 28),
    ('12/8', 12, 0.5, 22),
    ('5/4', 5, 1.0, 16),
    ('9/8', 9, 0.5, 16),
])
@requires_music21
def test_converter_keeps_all_notes_in_long_meters(sig, n_notes, ql, max_pos, tmp_path):
    """长拍号小节的每个音符都必须保留，position 不被截断。"""
    from chopinote_dataset.converter import MusicXMLToREMI
    from chopinote_dataset.tokenizer import REMITokenizer

    tk = REMITokenizer()
    fp = str(tmp_path / f'ts_{sig.replace("/", "_")}.musicxml')
    _write_meter_score(sig, n_notes, ql, fp)
    toks = MusicXMLToREMI().convert(fp)
    dec = [tk.decode_token(t) for t in toks]

    notes = sum(1 for d in dec if d.startswith('<Note_ON'))
    assert notes == n_notes, f'{sig}: 丢了 {n_notes - notes} 个音符'

    poss = [int(d.split(' ')[1][:-1]) for d in dec if d.startswith('<Position')]
    assert max(poss) == max_pos, f'{sig}: 最大 position {max(poss)} ≠ {max_pos}'


@requires_music21
def test_roundtrip_preserves_long_meter(tmp_path):
    """6/4 → token → MusicXML：时值与位置不丢失。"""
    from chopinote_dataset.converter import MusicXMLToREMI
    from chopinote_dataset.renderer import REMIToMusicXML
    from chopinote_dataset.tokenizer import REMITokenizer

    fp = str(tmp_path / 'in.musicxml')
    out = str(tmp_path / 'out.musicxml')
    _write_meter_score('6/4', 6, 1.0, fp)
    toks = MusicXMLToREMI().convert(fp)
    REMIToMusicXML().render_from_tokens(toks, out)

    from music21 import converter as m21conv
    score = m21conv.parse(out)
    notes = list(score.flatten().notes)
    assert len(notes) == 6
    # 6 个四分音符铺满 6 quarter 的小节
    assert sum(n.quarterLength for n in notes) == pytest.approx(6.0)

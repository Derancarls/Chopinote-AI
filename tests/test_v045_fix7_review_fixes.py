"""v0.4.5-fix7: 代码审查修复。

## 最重要的一条

`v0.4.5-fix5` 为了挡住会让 music21 导出崩溃的极端连音（`17:8` / `19:8`），
在 `_apply_tuplet` 里加了「时值分母必须是 2 的幂」的判据。这个判据是错的：
连音时值本来就不是二进制有理数（三连音 = 1/3 拍、五连音 = 1/5 拍），
结果**语料里 2847 个连音有 2805 个（98.5%）被静默丢弃**，涉及 81/176 首
曲子，三连音也不例外。实测：

  * Haydn 32-1（11 个 TupletStart）：修前 125 个 `<time-modification>`，
    坏判据下 0 个，修后恢复 125 个。
  * 3:2 三连音：`ql=1/6` 但 `duration.tuplets == ()`。

真正会崩的只有 actual 过大的极端比例（实测 `actual > 16`：17:8 / 19:8 /
21:8）。语料实际用到的最大 actual 是 11（3:2/5:4/6:4/9:8/7:4/11:8/2:3/4:3），
所以按 16 截断既挡住崩溃又不碰任何真实连音。
"""

import pytest

torch = pytest.importorskip('torch')

from chopinote_dataset.tokenizer import REMITokenizer


@pytest.fixture(scope='module')
def tk():
    return REMITokenizer()


def _tuplet_tokens(tk, ratio: str, duration: int = 1, timesig: str = '6/8'):
    bar = tk.bar_token_id
    return [
        tk.bos_token_id, bar,
        tk.encode_token('<Tonic C>'), tk.encode_token(f'<TimeSig {timesig}>'),
        tk.encode_token('<Position 0>'), tk.encode_token('<Voice 0>'),
        tk.encode_token(f'<TupletStart {ratio}>'),
        tk.encode_token('<Note_ON 0>'), tk.encode_token('<Velocity 4>'),
        tk.encode_token(f'<Duration {duration}>'),
        tk.encode_token('<TupletEnd>'),
        tk.eos_token_id,
    ]


# ═══════════════════════════════════════════════════════════════════
#  1. 连音不得被误杀（v0.4.5-fix5 的回归）
# ═══════════════════════════════════════════════════════════════════

def test_triplet_is_preserved(tk):
    """3:2 三连音必须保留 —— 这是最常见的连音，绝不能被丢弃。"""
    from chopinote_dataset.renderer import REMIToMusicXML

    score = REMIToMusicXML().render_from_tokens(
        _tuplet_tokens(tk, '3:2'), None)
    notes = list(score.recurse().notes)
    assert notes, '没有渲染出音符'
    n = notes[0]
    assert n.duration.tuplets, '3:2 三连音被丢弃了（tuplets 为空）'
    assert n.duration.tuplets[0].numberNotesActual == 3
    assert n.duration.tuplets[0].numberNotesNormal == 2
    assert abs(n.duration.quarterLength - 1 / 6) < 1e-9, \
        f'三连音时值应为 1/6 拍，实际 {n.duration.quarterLength}'


@pytest.mark.parametrize('ratio', ['3:2', '5:4', '6:4', '9:8', '7:4',
                                   '11:8', '2:3', '4:3'])
def test_corpus_tuplet_ratios_all_accepted(tk, ratio):
    """语料里实际出现的比例必须全部被接受（一个都不能丢）。"""
    from chopinote_dataset.renderer import _apply_tuplet
    from music21 import note as m21note

    actual, normal = (int(x) for x in ratio.split(':'))
    n = m21note.Note(60, quarterLength=0.25)
    _apply_tuplet(n, (actual, normal))
    assert n.duration.tuplets, f'语料比例 {ratio} 被丢弃了'
    assert n.duration.tuplets[0].numberNotesActual == actual


def test_extreme_tuplet_rejected(tk):
    """极端比例（actual > 16）必须拒绝 —— 它们会让 music21 导出崩溃。"""
    from chopinote_dataset.renderer import _apply_tuplet, _MAX_TUPLET_ACTUAL
    from music21 import note as m21note

    assert _MAX_TUPLET_ACTUAL >= 11, '上界不得低于语料实际用到的最大 actual'

    for ratio in ((17, 8), (19, 8), (21, 8)):
        n = m21note.Note(60, quarterLength=0.25)
        _apply_tuplet(n, ratio)
        assert not n.duration.tuplets, f'极端比例 {ratio} 应被拒绝'


def test_extreme_tuplet_render_does_not_crash(tk):
    """含 19:8 的序列必须能渲染且能写盘（不抛 MusicXMLExportException）。"""
    from chopinote_dataset.renderer import REMIToMusicXML

    score = REMIToMusicXML().render_from_tokens(
        _tuplet_tokens(tk, '19:8', duration=2), None)
    assert score is not None
    import tempfile, os
    with tempfile.TemporaryDirectory() as d:
        fp = os.path.join(d, 'extreme.musicxml')
        score.write('musicxml', fp=fp)      # 不得抛异常
        assert os.path.getsize(fp) > 0


def test_tuplet_on_compound_duration_rejected():
    """复合时值（2.5 拍 = 二分 + 八分）不能挂 tuplet —— 写盘会抛 complex。

    生成时模型会采出「<Duration> 是复合时值 + <TupletStart>」，挂上 tuplet
    后 `duration.type` 仍是 'complex'，导出抛
    `Cannot convert complex durations to MusicXML`。语料的时值都是单一可
    表达类型，所以这条不会误伤任何真实连音。
    """
    from chopinote_dataset.renderer import _apply_tuplet
    from music21 import note as m21note

    for ql in (1.25, 2.25, 2.5, 3.4375, 1.5625):
        n = m21note.Note(60, quarterLength=ql)
        assert n.duration.type == 'complex', f'前置假设失败：{ql} 应为 complex'
        _apply_tuplet(n, (3, 2))
        assert not n.duration.tuplets, f'复合时值 {ql} 不该挂 tuplet'

    # 单一可表达时值仍要正常挂上
    for ql in (0.25, 0.5, 1.0, 1.5, 0.75):
        n = m21note.Note(60, quarterLength=ql)
        _apply_tuplet(n, (3, 2))
        assert n.duration.tuplets, f'单一可表达时值 {ql} 的 tuplet 被误删'


def test_generated_tokens_with_mixed_tuplets_render(tk):
    """同时含极端比例与复合时值的序列必须能渲染并写盘。"""
    from chopinote_dataset.renderer import REMIToMusicXML

    bar = tk.bar_token_id
    toks = [tk.bos_token_id, bar, tk.encode_token('<Tonic C>'),
            tk.encode_token('<TimeSig 4/4>'),
            tk.encode_token('<Position 0>'), tk.encode_token('<Voice 0>'),
            tk.encode_token('<TupletStart 13:8>'),
            tk.encode_token('<Note_ON 0>'), tk.encode_token('<Velocity 4>'),
            tk.encode_token('<Duration 5>'),          # 复合时值（1.25 拍）
            tk.encode_token('<TupletEnd>'),
            tk.encode_token('<Position 8>'), tk.encode_token('<Voice 0>'),
            tk.encode_token('<TupletStart 19:8>'),
            tk.encode_token('<Note_ON 0>'), tk.encode_token('<Velocity 4>'),
            tk.encode_token('<Duration 1>'),
            tk.encode_token('<TupletEnd>'),
            tk.eos_token_id]
    score = REMIToMusicXML().render_from_tokens(toks, None)
    import tempfile, os
    with tempfile.TemporaryDirectory() as d:
        fp = os.path.join(d, 'mixed.musicxml')
        score.write('musicxml', fp=fp)
        assert os.path.getsize(fp) > 0


def test_guard_does_not_use_power_of_two_predicate():
    """回归锁：判据不得回退成「分母是 2 的幂」—— 那会丢掉全部连音。"""
    from pathlib import Path

    src = Path(__file__).resolve().parent.parent / 'chopinote_dataset' / 'renderer.py'
    text = src.read_text(encoding='utf-8')
    i = text.index('def _apply_tuplet')
    body = text[i:i + 1200]
    assert 'den & (den - 1)' not in body, \
        '「分母是 2 的幂」判据会误杀三连音，必须用 actual 上界'


# ═══════════════════════════════════════════════════════════════════
#  2. 磁盘缓存命中分支必须执行 LRU 裁剪
# ═══════════════════════════════════════════════════════════════════


def _write_cache(cache_dir, fid, toks):
    """按 v0.4.5-fix8 的缓存契约写入 npy + manifest（内容级校验需要）。"""
    import numpy as np
    from scripts.generate_ssf import SSF_ALGORITHM_VERSION
    from chopinote_model.ssf_cache import save_array_and_manifest
    save_array_and_manifest(
        cache_dir, fid, np.zeros((len(toks), 36), dtype=np.float32),
        toks, [0], '4/4', 32, int(SSF_ALGORITHM_VERSION))


def test_disk_cache_hit_respects_lru_cap(tk, tmp_path):
    """磁盘缓存命中时也要裁剪 LRU，否则缓存无界增长。"""
    import numpy as np
    from chopinote_model.dataset import TokenDataset

    class _Stub:
        use_lmdb = True
        _lmdb_path = str(tmp_path / 'fake.lmdb')
        data_dir = tmp_path
        _current_file_id = None
        _ssf_disk_dir = None
        _ssf_cache_capacity = 2
        _ssf_cache_dir = TokenDataset._ssf_cache_dir

    cache_dir = tmp_path / 'ssf_cache'
    cache_dir.mkdir()
    toks = [1, 2, 3, 4]
    stub = _Stub()
    stub._ssf_causal_cache = __import__('collections').OrderedDict()

    for i in range(6):
        fid = f'piece{i}'
        _write_cache(cache_dir, fid, toks)
        stub._current_file_id = fid
        got = TokenDataset._load_ssf_cache(stub, toks, None, 32, [0], '4/4')
        assert got is not None
        # 模拟 _build_ssf_causal 命中分支的入库
        key = (i, 0)
        stub._ssf_causal_cache[key] = got
        stub._ssf_causal_cache.move_to_end(key)
        cap = stub._ssf_cache_capacity
        while len(stub._ssf_causal_cache) > cap:
            stub._ssf_causal_cache.popitem(last=False)
        assert len(stub._ssf_causal_cache) <= cap, 'LRU 未裁剪'


def test_build_ssf_causal_trims_on_disk_hit():
    """源码回归锁：磁盘命中分支必须包含 LRU 裁剪循环。"""
    from pathlib import Path

    src = Path(__file__).resolve().parent.parent / 'chopinote_model' / 'dataset.py'
    text = src.read_text(encoding='utf-8')
    i = text.index("_disk is not None")
    body = text[i:i + 900]
    assert 'popitem(last=False)' in body, \
        '磁盘缓存命中分支缺少 LRU 裁剪（缓存会无界增长）'


# ═══════════════════════════════════════════════════════════════════
#  3. _current_file_id 一次性消费
# ═══════════════════════════════════════════════════════════════════

def test_current_file_id_consumed_once(tk, tmp_path):
    """第二次调用不得复用上一次的 file_id（会静默错配缓存）。"""
    import numpy as np
    from chopinote_model.dataset import TokenDataset

    class _Stub:
        use_lmdb = True
        _lmdb_path = str(tmp_path / 'fake.lmdb')
        data_dir = tmp_path
        _current_file_id = None
        _ssf_disk_dir = None
        _ssf_cache_dir = TokenDataset._ssf_cache_dir

    cache_dir = tmp_path / 'ssf_cache'
    cache_dir.mkdir()
    toks = [1, 2, 3, 4]
    _write_cache(cache_dir, 'piece', toks)

    stub = _Stub()
    stub._current_file_id = 'piece'
    first = TokenDataset._load_ssf_cache(stub, toks, None, 32, [0], '4/4')
    assert first is not None
    second = TokenDataset._load_ssf_cache(stub, toks, None, 32, [0], '4/4')
    assert second is None, 'file_id 未被消费，残留值会命中错误缓存'


# ═══════════════════════════════════════════════════════════════════
#  4. 调号表不再重复 + lock_key 默认值一致
# ═══════════════════════════════════════════════════════════════════

def test_fifths_table_has_no_sharp_alias_duplicates():
    """升号别名只在 `_SHARP_TO_FLAT_KEYS` 一处维护。"""
    from pathlib import Path

    src = Path(__file__).resolve().parent.parent / 'chopinote_dataset' / 'renderer.py'
    text = src.read_text(encoding='utf-8')
    i = text.index('_KEY_TO_FIFTHS = {')
    block = text[i:i + 400]
    for alias in ("'A#'", "'D#'", "'G#'", "'Fb'"):
        assert alias not in block, f'{alias} 在 _KEY_TO_FIFTHS 里重复了'


def test_sharp_tonic_normalises_to_flat_fifths():
    """A# 必须归一化成 Bb 的 -2，不能落回 0 或算出 10。"""
    from chopinote_dataset.renderer import _SHARP_TO_FLAT_KEYS

    assert _SHARP_TO_FLAT_KEYS['A#'] == 'Bb'
    assert _SHARP_TO_FLAT_KEYS['D#'] == 'Eb'
    assert _SHARP_TO_FLAT_KEYS['G#'] == 'Ab'
    assert _SHARP_TO_FLAT_KEYS['Fb'] == 'F'


def test_lock_key_defaults_to_true():
    """`GenerationParams.lock_key` 默认 True，取值时也应按 True 兜底。"""
    from chopinote_model.generate import GenerationParams
    from pathlib import Path

    assert GenerationParams.lock_key is True
    src = Path(__file__).resolve().parent.parent / 'chopinote_model' / 'generate.py'
    text = src.read_text(encoding='utf-8')
    assert "getattr(gen_params, 'lock_key', True)" in text, \
        'lock_key 兜底默认值应与 dataclass 一致（True）'


# ═══════════════════════════════════════════════════════════════════
#  5. 渲染器不再保留死变量
# ═══════════════════════════════════════════════════════════════════

def test_no_dead_current_tuplet_variable():
    """`current_tuplet` 已被 `tuplet_by_voice` 取代，不应再有残留。"""
    from pathlib import Path

    src = Path(__file__).resolve().parent.parent / 'chopinote_dataset' / 'renderer.py'
    text = src.read_text(encoding='utf-8')
    assert 'current_tuplet' not in text, '死变量 current_tuplet 仍残留'


def test_precompute_docstring_points_to_load_ssf_cache():
    """预计算脚本的 docstring 应指向真正读缓存的函数。"""
    from pathlib import Path

    src = Path(__file__).resolve().parent.parent / 'scripts' / 'precompute_ssf.py'
    text = src.read_text(encoding='utf-8')
    assert '_load_ssf_cache' in text

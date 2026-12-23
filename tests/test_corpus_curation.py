"""语料筛选过滤 + 长曲切分 + 分级 回归测试（v0.4.4-fix18）。

用极小合成 token 数据验证：

  * 源语料黑名单（Textbooks / Tests）被排除
  * 内容重复只保留一份
  * F1-F5 质量过滤能拒掉不健康的 token 序列
  * 超长曲目按 `<Bar>` 边界切成多段，每段带 BOS/EOS、小节完整
  * 切分后每段可溯源到 `source_file` / `part_index`
  * L1-L5 分级与 train/val 拆分能正确落盘
"""

import json
import subprocess
import sys
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parent.parent
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from chopinote_dataset.tokenizer import REMITokenizer


@pytest.fixture(scope='module')
def tk():
    return REMITokenizer(grid_size=32, velocity_levels=8)


def _bar_block(tk, n_bars, notes_per_bar=3):
    """构造一个「有调性、结构合理」的 token 序列（供 F1-F5 通过）。

    每个小节：<Bar> <Tonic C> <Position 0> <Voice 0> 若干音符，
    音符为 C 大调音阶内（保证 F1 调性清晰度 peakiness 足够）。
    """
    toks = [tk.bos_token_id]
    scale = [0, 2, 4, 5, 7, 9, 11]   # C 大调音级（半音）
    for b in range(n_bars):
        toks += [tk.bar_token_id, tk.encode_token('<Tonic C>')]
        for k in range(notes_per_bar):
            pos = k * 4
            toks += [
                tk.encode_token(f'<Position {pos}>'),
                tk.encode_token('<Voice 0>'),
                tk.encode_token(f'<Note_ON {scale[k % len(scale)]}>'),
                tk.encode_token('<Velocity 4>'),
                tk.encode_token('<Duration 4>'),
            ]
    toks.append(tk.eos_token_id)
    return toks


def _write_tokens(tk, path: Path, toks):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(toks), encoding='utf-8')


def _run_curate(args, cwd):
    return subprocess.run(
        [sys.executable, str(_REPO / 'scripts' / 'data' / 'curate_corpus.py'),
         *args],
        cwd=str(cwd), capture_output=True, text=True, timeout=300)


# ═══════════════════════════════════════════════════════════════════
#  切分逻辑（直接单测 _split_tokens_at_bars）
# ═══════════════════════════════════════════════════════════════════


def test_split_long_sequence_by_bars(tk):
    """300 小节超长序列被切成多段，每段独立带 BOS/EOS。"""
    from scripts.data.curate_corpus import _split_tokens_at_bars

    toks = _bar_block(tk, 300)
    chunks = _split_tokens_at_bars(toks, tk.bar_token_id,
                                   max_tokens=4096, bar_chunk=32)
    assert len(chunks) > 1, '超长序列必须被切成多段'
    for c in chunks:
        assert c[0] == tk.bos_token_id, '每段必须以 BOS 开头'
        assert c[-1] == tk.eos_token_id, '每段必须以 EOS 结尾'
        assert len(c) <= 4096, f'段长度超限: {len(c)}'


def test_split_preserves_total_bars(tk):
    """切分后各段的 bar 数之和等于原 bar 数（不丢小节）。"""
    from scripts.data.curate_corpus import _split_tokens_at_bars

    toks = _bar_block(tk, 300)
    orig_bars = toks.count(tk.bar_token_id)
    chunks = _split_tokens_at_bars(toks, tk.bar_token_id,
                                   max_tokens=4096, bar_chunk=32)
    part_bars = sum(c.count(tk.bar_token_id) for c in chunks)
    assert part_bars == orig_bars, (
        f'切分后小节数 {part_bars} != 原 {orig_bars}')


def test_split_short_sequence_unchanged(tk):
    """短序列不切（返回单段）。"""
    from scripts.data.curate_corpus import _split_tokens_at_bars

    toks = _bar_block(tk, 4)
    chunks = _split_tokens_at_bars(toks, tk.bar_token_id,
                                   max_tokens=4096, bar_chunk=32)
    assert len(chunks) == 1


def test_split_every_part_includes_bos_eos(tk):
    from scripts.data.curate_corpus import _split_tokens_at_bars

    toks = _bar_block(tk, 200)
    chunks = _split_tokens_at_bars(toks, tk.bar_token_id,
                                   max_tokens=4096, bar_chunk=32)
    for c in chunks:
        assert c[0] == tk.bos_token_id
        assert c[-1] == tk.eos_token_id


def test_split_bar_chunk_caps_length(tk):
    """bar_chunk 限制每段最多的小节数。"""
    from scripts.data.curate_corpus import _split_tokens_at_bars

    toks = _bar_block(tk, 100)
    chunks = _split_tokens_at_bars(toks, tk.bar_token_id,
                                   max_tokens=100000, bar_chunk=10)
    for c in chunks:
        assert c.count(tk.bar_token_id) <= 10


# ═══════════════════════════════════════════════════════════════════
#  filter：黑名单 / 去重 / F1-F5
# ═══════════════════════════════════════════════════════════════════


def _build_corpus_root(tmp_path, tk):
    """构造一个最小 raw 结构（含 Textbooks 与正常曲目）。"""
    raw = tmp_path / 'data' / 'raw'
    normal = raw / 'MusicXML' / 'openscore-lieder' / 'composer' / 'piece.mxl'
    normal.parent.mkdir(parents=True, exist_ok=True)
    normal.write_text('<xml/>', encoding='utf-8')

    tb = raw / 'MusicXML' / 'when-in-rome' / 'Corpus' / 'Textbooks' / \
        'Kostka' / 'ex.mxl'
    tb.parent.mkdir(parents=True, exist_ok=True)
    tb.write_text('<xml/>', encoding='utf-8')

    tokens_dir = tmp_path / 'data' / 'processed' / 'tokens_v0.3.4'
    tokens_dir.mkdir(parents=True, exist_ok=True)
    return tokens_dir


def test_blacklisted_source_excluded(tmp_path, tk):
    """Textbooks 路径下的文件被 source_blacklist 排除。"""
    tokens_dir = _build_corpus_root(tmp_path, tk)
    _write_tokens(tk, tokens_dir / 'normal.tokens', _bar_block(tk, 16))
    _write_tokens(tk, tokens_dir / 'textbook.tokens', _bar_block(tk, 16))
    src = {
        'normal.tokens': 'MusicXML/openscore-lieder/composer/piece.mxl',
        'textbook.tokens':
            'MusicXML/when-in-rome/Corpus/Textbooks/Kostka/ex.mxl',
    }
    (tokens_dir / 'token_source.json').write_text(
        json.dumps(src), encoding='utf-8')

    out = tmp_path / 'curated.json'
    r = _run_curate(['filter', '--tokens-dir', str(tokens_dir),
                     '--out', str(out)], tmp_path)
    assert r.returncode == 0, r.stderr[-800:]
    data = json.loads(out.read_text(encoding='utf-8'))
    rejected_files = {x['file'] for x in data['rejected']}
    assert 'textbook.tokens' in rejected_files, 'Textbooks 未被排除'
    rej = next(x for x in data['rejected'] if x['file'] == 'textbook.tokens')
    assert rej['filter'] == 'source_blacklist'


def test_duplicate_content_collapsed(tmp_path, tk):
    """内容完全相同的两个文件，只保留一份。"""
    tokens_dir = _build_corpus_root(tmp_path, tk)
    toks = _bar_block(tk, 16)
    _write_tokens(tk, tokens_dir / 'a.tokens', toks)
    _write_tokens(tk, tokens_dir / 'b.tokens', toks)
    (tokens_dir / 'token_source.json').write_text('{}', encoding='utf-8')

    out = tmp_path / 'curated.json'
    r = _run_curate(['filter', '--tokens-dir', str(tokens_dir),
                     '--out', str(out)], tmp_path)
    assert r.returncode == 0, r.stderr[-800:]
    data = json.loads(out.read_text(encoding='utf-8'))
    dups = [x for x in data['rejected'] if x['filter'] == 'duplicate']
    assert len(dups) == 1, f'应识别 1 个重复: {data["stats"]}'


def test_unhealthy_sequence_rejected(tmp_path, tk):
    """无音符 / 无小节的序列被 F1-F5 拒绝。"""
    tokens_dir = _build_corpus_root(tmp_path, tk)
    bad = [tk.bos_token_id] + [tk.encode_token('<Bar>')] * 5 + \
        [tk.eos_token_id]
    _write_tokens(tk, tokens_dir / 'bad.tokens', bad)
    (tokens_dir / 'token_source.json').write_text('{}', encoding='utf-8')

    out = tmp_path / 'curated.json'
    r = _run_curate(['filter', '--tokens-dir', str(tokens_dir),
                     '--out', str(out)], tmp_path)
    assert r.returncode == 0, r.stderr[-800:]
    data = json.loads(out.read_text(encoding='utf-8'))
    assert data['n_passed'] == 0
    assert any(x['filter'] in
               ('tonality_clarity', 'structural_sanity', 'too_short')
               for x in data['rejected'])


# ═══════════════════════════════════════════════════════════════════
#  split + levels 端到端
# ═══════════════════════════════════════════════════════════════════


def test_split_command_produces_traceable_parts(tmp_path, tk):
    """超长曲目切分后每段可溯源（source_file / part_index）。"""
    tokens_dir = _build_corpus_root(tmp_path, tk)
    _write_tokens(tk, tokens_dir / 'long.tokens', _bar_block(tk, 300))
    (tokens_dir / 'token_source.json').write_text('{}', encoding='utf-8')

    curated = tmp_path / 'curated.json'
    r = _run_curate(['filter', '--tokens-dir', str(tokens_dir),
                     '--out', str(curated)], tmp_path)
    assert r.returncode == 0, r.stderr[-800:]

    split_out = tmp_path / 'split_manifest.json'
    r = _run_curate(['split', '--manifest', str(curated),
                     '--max-tokens', '4096', '--bar-chunk', '32',
                     '--out', str(split_out)], tmp_path)
    assert r.returncode == 0, r.stderr[-800:]
    data = json.loads(split_out.read_text(encoding='utf-8'))
    parts = [p for p in data['pieces'] if p.get('split')]
    assert parts, '超长曲目未产出切分段'
    # `total_parts` 是切分产出的**总**段数（含被 F1-F5 拒绝的段）；
    # 顶层 `n_parts` 是**通过** F1-F5 的段数。两者语义不同。
    totals = {p['total_parts'] for p in parts}
    assert len(totals) == 1, f'total_parts 应一致: {totals}'
    n_total = totals.pop()
    for p in parts:
        assert p['source_file'] == 'long.tokens'
        assert p['part_index'] < n_total
    assert data['n_parts'] == len(parts), (
        f'通过 F1-F5 的段数应与 pieces 中 split 条目数一致: '
        f'{data["n_parts"]} vs {len(parts)}')
    assert data['n_parts'] <= n_total, '通过段数不应超过总段数'


def test_levels_split_writes_files(tmp_path, tk):
    """levels 生成 train_L*.txt / val_L*.txt 与 labels 文件。"""
    tokens_dir = _build_corpus_root(tmp_path, tk)
    _write_tokens(tk, tokens_dir / 'p1.tokens', _bar_block(tk, 20))
    _write_tokens(tk, tokens_dir / 'p2.tokens', _bar_block(tk, 24))
    (tokens_dir / 'token_source.json').write_text('{}', encoding='utf-8')

    curated = tmp_path / 'curated.json'
    _run_curate(['filter', '--tokens-dir', str(tokens_dir),
                 '--out', str(curated)], tmp_path)
    split_out = tmp_path / 'split_manifest.json'
    _run_curate(['split', '--manifest', str(curated),
                 '--out', str(split_out)], tmp_path)

    out_dir = tmp_path / 'out'
    r = _run_curate(['levels', '--manifest', str(split_out),
                     '--out-dir', str(out_dir),
                     '--train-ratio', '0.5'], tmp_path)
    assert r.returncode == 0, r.stderr[-800:]
    assert (out_dir / 'complexity_labels.json').is_file()
    labels = json.loads(
        (out_dir / 'complexity_labels.json').read_text(encoding='utf-8'))
    assert labels['by_level'], 'lables 里没有 by_level'
    train_files = list(out_dir.glob('train_L*.txt'))
    val_files = list(out_dir.glob('val_L*.txt'))
    assert train_files, '未生成 train_L*.txt'
    assert val_files, '未生成 val_L*.txt'


# ═══════════════════════════════════════════════════════════════════
#  配置修复：prepare_corpus 的 .mxl glob 与 .tokens 输出
# ═══════════════════════════════════════════════════════════════════


def test_prepare_corpus_scans_mxl(tmp_path):
    """prepare_corpus 的本地 glob 必须包含 *.mxl。"""
    src = (_REPO / 'scripts' / 'generate' / 'prepare_corpus.py').read_text(
        encoding='utf-8')
    assert "rglob('*.mxl')" in src, '未包含 .mxl 的 glob'


def test_prepare_corpus_writes_tokens_extension(tmp_path):
    """prepare_corpus 写 .tokens 到 tokens_v0.3.4 目录。"""
    src = (_REPO / 'scripts' / 'generate' / 'prepare_corpus.py').read_text(
        encoding='utf-8')
    assert "tokens_v0.3.4" in src, '输出目录未对齐 dataset 约定'
    assert ".tokens'" in src, 'token 扩展名未对齐 classify_complexity'


# ═══════════════════════════════════════════════════════════════════
#  music21 10.x: `.flat` 已移除，只能用 `.flatten()`
# ═══════════════════════════════════════════════════════════════════


def test_no_flat_attribute_usage():
    """processor.py / prepare_corpus.py 不得再用 `score.flat` / `part.flat`。

    music21 10.5.2 移除了 `Stream.flat`（只保留 `flatten()`），
    旧代码会让每一条 MIDI 预处理都抛 AttributeError 返回 None。
    """
    bad = []
    for rel in ('chopinote_dataset/processor.py',
                'scripts/generate/prepare_corpus.py'):
        for i, line in enumerate(
                (_REPO / rel).read_text(encoding='utf-8').splitlines(), 1):
            if '.flat.' in line or '.flat)' in line or '.flat,' in line:
                bad.append(f'{rel}:{i}: {line.strip()}')
    assert not bad, '仍在使用已移除的 .flat 属性:\n' + '\n'.join(bad)


def test_music21_score_has_no_flat():
    """锁定当前 music21 的 API：Score 没有 .flat，只有 .flatten()。"""
    from music21 import stream
    s = stream.Score()
    assert not hasattr(s, 'flat'), (
        'music21 的 Score 又有了 .flat —— 本测试的前提变了，请复查')
    assert hasattr(s, 'flatten')


def test_midi_preprocessor_returns_tokens(tmp_path):
    """MIDIPreprocessor.process_file 必须能产出 token（曾因 .flat 全返回 None）。

    用独立临时缓存目录：`data/cache/` 按文件 hash 缓存结果，若命中共享缓存
    就根本不会执行 `_extract_metadata`，测试也就抓不到回归。
    """
    import music21
    import yaml
    base = Path(music21.__file__).resolve().parent
    midis = sorted(list(base.rglob('*.mid')) + list(base.rglob('*.midi')))
    # 挑一个带真实音符的（testPrimitive 里有些是空的）
    pick = None
    for m in midis:
        if 'testPrimitive' in str(m):
            continue
        pick = m
        break
    if pick is None:
        pytest.skip('music21 自带 MIDI 不可用')

    # 临时 config：缓存/输出都指向 tmp_path
    cfg = yaml.safe_load((_REPO / 'config.yaml').read_text(encoding='utf-8'))
    storage = cfg['dataset']['storage']
    storage['processed_dir'] = str(tmp_path / 'processed')
    storage['cache_dir'] = str(tmp_path / 'cache')
    storage['token_dir'] = str(tmp_path / 'processed' / 'tokens')
    storage['metadata_dir'] = str(tmp_path / 'processed' / 'metadata')
    cfg_path = tmp_path / 'config.yaml'
    cfg_path.write_text(yaml.safe_dump(cfg), encoding='utf-8')

    from chopinote_dataset.processor import MIDIPreprocessor
    mp = MIDIPreprocessor(config_path=str(cfg_path))
    r = mp.process_file(str(pick), str(tmp_path / 'processed'))
    assert r is not None, 'MIDI 预处理返回 None（.flat 回归？）'
    assert r['num_tokens'] > 0
    # 缓存必须未命中过（确保真的执行了 _extract_metadata）
    assert mp.cache_hits == 0


def test_derived_parts_not_treated_as_sources(tmp_path, tk):
    """切分产出的 `__partNNN` 段不能被 stats/filter 当原始曲目重复计数。"""
    from scripts.data.curate_corpus import _iter_source_tokens, _is_derived_part
    tokens_dir = _build_corpus_root(tmp_path, tk)
    _write_tokens(tk, tokens_dir / 'song.tokens', _bar_block(tk, 16))
    _write_tokens(tk, tokens_dir / 'song__part000.tokens', _bar_block(tk, 8))
    _write_tokens(tk, tokens_dir / 'song__part001.tokens', _bar_block(tk, 8))

    assert _is_derived_part('song__part000.tokens')
    assert not _is_derived_part('song.tokens')
    names = {p.name for p in _iter_source_tokens(tokens_dir)}
    assert names == {'song.tokens'}, f'派生段被当成源文件: {names}'


def test_split_outputs_into_canonical_tokens_dir(tmp_path, tk):
    """切分段必须落在 tokens_v0.3.4/ 里，否则 dataset 解析不到。"""
    tokens_dir = _build_corpus_root(tmp_path, tk)
    _write_tokens(tk, tokens_dir / 'long.tokens', _bar_block(tk, 300))
    (tokens_dir / 'token_source.json').write_text('{}', encoding='utf-8')

    curated = tmp_path / 'curated.json'
    _run_curate(['filter', '--tokens-dir', str(tokens_dir),
                 '--out', str(curated)], tmp_path)
    split_out = tmp_path / 'split_manifest.json'
    _run_curate(['split', '--manifest', str(curated),
                 '--max-tokens', '4096', '--bar-chunk', '32',
                 '--out', str(split_out)], tmp_path)

    data = json.loads(split_out.read_text(encoding='utf-8'))
    parts = [p for p in data['pieces'] if p.get('split')]
    assert parts, '未产出切分段'
    for p in parts:
        # 段文件必须与原始 token 同目录（TokenDataset._resolve_path 约定）
        assert Path(p['file']).parent == tokens_dir, (
            f'切分段不在 tokens_v0.3.4 目录: {p["file"]}')
        assert Path(p['file']).is_file()


def test_levels_split_keeps_same_source_together(tmp_path, tk):
    """同一源曲目的分段不得跨 train/val（数据泄漏）。"""
    tokens_dir = _build_corpus_root(tmp_path, tk)
    # 多首长曲：每首都会被切成多段；按 piece 随机 split 必然有跨段的组。
    # 每首小节数不同 —— 内容完全相同的会被 `filter` 去重成 1 个源。
    for i in range(4):
        _write_tokens(tk, tokens_dir / f'long{i}.tokens',
                      _bar_block(tk, 300 + i))
    (tokens_dir / 'token_source.json').write_text('{}', encoding='utf-8')

    curated = tmp_path / 'curated.json'
    _run_curate(['filter', '--tokens-dir', str(tokens_dir),
                 '--out', str(curated)], tmp_path)
    split_out = tmp_path / 'split_manifest.json'
    _run_curate(['split', '--manifest', str(curated),
                 '--max-tokens', '4096', '--bar-chunk', '32',
                 '--out', str(split_out)], tmp_path)

    out_dir = tmp_path / 'out'
    r = _run_curate(['levels', '--manifest', str(split_out),
                     '--out-dir', str(out_dir),
                     '--train-ratio', '0.5'], tmp_path)
    assert r.returncode == 0, r.stderr[-800:]

    labels = json.loads(
        (out_dir / 'complexity_labels.json').read_text(encoding='utf-8'))
    # 用 split manifest 的 `source_file` 判定分组 —— 不要用 labels 里的
    # `group` 字段（它由被测代码算出，用它做断言等于自证）。
    by_file = {x['file']: x.get('source_file')
               for x in labels['pieces']}
    train_files = set()
    val_files = set()
    for f in out_dir.glob('train_L*.txt'):
        train_files |= {l.strip() for l in
                        f.read_text(encoding='utf-8').splitlines() if l.strip()}
    for f in out_dir.glob('val_L*.txt'):
        val_files |= {l.strip() for l in
                      f.read_text(encoding='utf-8').splitlines() if l.strip()}

    train_groups = {by_file[f] for f in train_files if f in by_file}
    val_groups = {by_file[f] for f in val_files if f in by_file}
    overlap = train_groups & val_groups
    assert not overlap, f'同源曲目跨 split（泄漏）: {overlap}'
    assert train_files and val_files, 'train/val 不能为空'

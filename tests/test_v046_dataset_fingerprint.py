"""v0.4.6 — 数据集指纹：内容哈希（split 文件 + LMDB 内容 + 外部引用 + 版本）。

纯 Python；LMDB 内容哈希部分在缺少 lmdb 库时跳过（其余测试仍运行）。
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
TOOLS = ROOT / 'experiments' / 'tools'
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))


def test_split_list_content_change_changes_hash(tmp_path):
    import archive
    lst = tmp_path / 'train.txt'
    lst.write_text('a.musicxml\nb.musicxml\n', encoding='utf-8')
    cfg = {'midi_train_list': str(lst)}
    h1 = archive.dataset_fingerprint(cfg)['hash']
    lst.write_text('a.musicxml\nc.musicxml\n', encoding='utf-8')
    h2 = archive.dataset_fingerprint(cfg)['hash']
    assert h1 != h2, '同路径、内容不同的 split 文件必须产生不同指纹'


def test_missing_split_list_reported(tmp_path):
    import archive
    fp = archive.dataset_fingerprint({'midi_train_list': str(tmp_path / 'nope.txt')})
    assert str(tmp_path / 'nope.txt') in fp['missing']


def test_external_list_entries_are_fingerprinted(tmp_path, monkeypatch):
    """列表条目指向仓库外的数据文件时，记录其 sha256；替换内容 → 指纹变化。"""
    import archive
    # 临时列表写到仓库根下（因为 dataset_fingerprint 对相对路径按 ROOT 解析）
    ext = tmp_path / 'external_data.bin'
    ext.write_bytes(b'v1-content')
    list_file = ROOT / 'experiments' / '_tmp_v046_ext_list.txt'
    list_file.write_text(str(ext) + '\n', encoding='utf-8')
    try:
        fp1 = archive.dataset_fingerprint({'midi_train_list': str(list_file)})
        refs = fp1.get('external_references') or []
        assert refs, '外部数据引用未被记录'
        assert refs[0]['size_bytes'] == len(b'v1-content')
        assert refs[0]['sha256']
        ext.write_bytes(b'v2-content-different')
        fp2 = archive.dataset_fingerprint({'midi_train_list': str(list_file)})
        assert fp1['hash'] != fp2['hash'], '外部数据内容变化必须改变指纹'
    finally:
        list_file.unlink()


def test_versions_recorded_separately():
    import archive
    fp = archive.dataset_fingerprint({})
    assert fp['schema_version'] == archive.DATA_SCHEMA_VERSION
    assert fp['preprocessing_version']['name'] == 'tokens_v0.3.4'
    assert fp['preprocessing_version']['tokenizer_vocab_size'] == 654
    assert 'dataset_version' in fp
    assert set(fp['data_versions']) == {'dataset_version', 'preprocessing_version',
                                        'schema_version'}


def test_lmdb_content_change_detected_at_same_path(tmp_path):
    lmdb = pytest.importorskip('lmdb')
    import archive
    db_dir = tmp_path / 'x.lmdb'
    env = lmdb.open(str(db_dir), map_size=8 * 1024 * 1024)
    with env.begin(write=True) as txn:
        txn.put(b'v6:f1:main', b'hello')
    env.close()
    cfg = {'lmdb_path': str(db_dir), 'use_lmdb': True}
    fp1 = archive.dataset_fingerprint(cfg)
    info1 = fp1['files']['lmdb']
    assert info1['content_hash_method'] == 'lmdb_entries_sha256'
    assert info1['content_sha256']
    assert info1['entry_count'] == 1

    # 同路径、同大小（同样 5 字节）但内容不同 → 必须检测出来
    env = lmdb.open(str(db_dir), map_size=8 * 1024 * 1024)
    with env.begin(write=True) as txn:
        txn.put(b'v6:f1:main', b'world')
    env.close()
    fp2 = archive.dataset_fingerprint(cfg)
    assert fp2['files']['lmdb']['content_sha256'] != info1['content_sha256']
    assert fp1['hash'] != fp2['hash'], 'LMDB 内容变化必须改变数据集指纹'


def test_lmdb_fallback_without_lmdb_lib_uses_stat_not_silent(tmp_path, monkeypatch):
    """lmdb 库不可用时不伪造 content_sha256，明确标注 fallback（非权威）。"""
    import archive
    fake_lmdb_dir = tmp_path / 'fake.lmdb'
    fake_lmdb_dir.mkdir()
    (fake_lmdb_dir / 'data.mdb').write_bytes(b'x' * 32)
    real_import = __import__

    def fake_import(name, *a, **kw):
        if name == 'lmdb':
            raise ImportError('no lmdb in this env')
        return real_import(name, *a, **kw)

    monkeypatch.setattr('builtins.__import__', fake_import)
    info = archive._lmdb_content_fingerprint(fake_lmdb_dir)
    assert info['content_sha256'] is None
    assert info['content_hash_method'] == 'stat_fallback'
    assert info['authoritative'] is False


def test_snapshot_fingerprint_missing_is_unavailable(tmp_path):
    import archive
    fp = archive.snapshot_fingerprint(str(tmp_path / 'missing.json'))
    assert fp['available'] is False
    assert fp['reason'] == 'snapshot_missing'
    assert fp['snapshot_sha256'] is None


def test_benchmark_dataset_fingerprint_marks_synthetic():
    import archive
    fp = archive.benchmark_dataset_fingerprint({
        'benchmark_mode': 'synthetic',
        'benchmark_synthetic_seeds': 2,
        'run_mode': 'development',
    })
    assert fp['is_synthetic'] is True
    assert fp['distribution_similarity_supported'] is False
    assert fp['research_ready'] is False
    assert 'synthetic' in fp.get('note', '')


def test_benchmark_dataset_fingerprint_research_not_ready_without_ref():
    import archive
    fp = archive.benchmark_dataset_fingerprint({
        'benchmark_mode': 'snapshot',
        'benchmark_snapshot': 'benchmarks/seeds/v1.1/snapshot.json',
        'run_mode': 'research',
    })
    assert fp['research_ready'] is False
    assert fp['reference_present'] is False


def test_reference_corpus_content_change_changes_benchmark_fingerprint(tmp_path):
    import archive
    ref = tmp_path / 'corpus.musicxml'
    ref.write_text('<score-partwise/>', encoding='utf-8')
    cfg = {'benchmark_mode': 'snapshot',
           'benchmark_reference_corpus': str(ref),
           'run_mode': 'research'}
    fp1 = archive.benchmark_dataset_fingerprint(cfg)
    assert fp1['reference_corpus']['exists'] is True
    assert fp1['reference_corpus']['sha256']
    ref.write_text('<score-partwise version="4.0"/>', encoding='utf-8')
    fp2 = archive.benchmark_dataset_fingerprint(cfg)
    assert fp1['reference_corpus']['sha256'] != fp2['reference_corpus']['sha256']
    assert fp1['fingerprint'] != fp2['fingerprint']

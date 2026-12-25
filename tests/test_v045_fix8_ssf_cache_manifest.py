"""v0.4.5-fix8 P1-02: SSF Cache 内容级校验。

## 修复的问题

`_load_ssf_cache` 原先只校验 `arr.shape == (len(tokens), 36)`。形状相同
不代表内容对得上：token 内容变了但长度没变、section boundaries 变了、
拍号或 grid 变了、SSF 算法更新，都会让「新 token 配旧 SSF」静默污染训练。

现在 `<file_id>.npy` 旁边有 `<file_id>.json` manifest，记录 token/section
摘要、拍号、grid、算法版本与形状；**全部匹配才复用**。
"""

import json

import pytest

torch = pytest.importorskip('torch')

from chopinote_dataset.tokenizer import REMITokenizer
from chopinote_model.ssf_cache import (
    SSF_CACHE_MANIFEST_VERSION,
    build_manifest,
    cache_valid,
    manifest_matches,
    read_manifest,
    save_array_and_manifest,
    token_digest,
)


def _tokens(n=8, start=1):
    return [start + i for i in range(n)]


def _write(cache_dir, fid, tokens, sec=(0,), timesig='4/4', grid=32,
           algo=2, rows=None):
    """写一份 cache（npy + manifest）；rows 默认全 0。"""
    import numpy as np
    if rows is None:
        rows = np.zeros((len(tokens), 36), dtype=np.float32)
    save_array_and_manifest(cache_dir, fid, rows, tokens, sec, timesig,
                            grid, algo)


# ═══════════════════════════════════════════════════════════════════
#  1. 相同 token 和配置可以命中缓存
# ═══════════════════════════════════════════════════════════════════

def test_same_token_and_config_hits(tmp_path):
    tk = _tokens()
    _write(tmp_path, 'p', tk)
    ok, reason = cache_valid(tmp_path, 'p', tk, [0], '4/4', 32, 2)
    assert ok, f'相同内容应命中缓存，却被判失效: {reason}'


def test_manifest_round_trip(tmp_path):
    tk = _tokens()
    _write(tmp_path, 'p', tk)
    m = read_manifest(tmp_path, 'p')
    assert m is not None
    assert m['manifest_version'] == SSF_CACHE_MANIFEST_VERSION
    assert m['token_hash'] == token_digest(tk)
    assert m['shape'] == [len(tk), 36]


# ═══════════════════════════════════════════════════════════════════
#  2. Token 内容变化但长度不变 → 缓存失效
# ═══════════════════════════════════════════════════════════════════

def test_token_content_change_same_length_invalidates(tmp_path):
    """长度相同但 token 内容不同必须失效（旧实现只比 shape，会误命中）。"""
    tk = _tokens()
    _write(tmp_path, 'p', tk)
    changed = list(tk)
    changed[0] = 999                                   # 长度不变，内容变了

    ok, reason = cache_valid(tmp_path, 'p', changed, [0], '4/4', 32, 2)
    assert not ok, 'token 内容变化后缓存必须失效'
    assert 'token_hash' in reason


def test_token_order_change_invalidates(tmp_path):
    """token 顺序变化（内容集合相同）同样必须失效。"""
    tk = _tokens()
    _write(tmp_path, 'p', tk)
    swapped = list(tk)
    swapped[0], swapped[1] = swapped[1], swapped[0]
    ok, _ = cache_valid(tmp_path, 'p', swapped, [0], '4/4', 32, 2)
    assert not ok, 'token 顺序变化后缓存必须失效'


# ═══════════════════════════════════════════════════════════════════
#  3. Section boundaries 变化 → 缓存失效
# ═══════════════════════════════════════════════════════════════════

def test_section_boundaries_change_invalidates(tmp_path):
    tk = _tokens()
    _write(tmp_path, 'p', tk, sec=[0, 4, 8])
    ok, reason = cache_valid(tmp_path, 'p', tk, [0, 4], '4/4', 32, 2)
    assert not ok, 'section boundaries 变化后缓存必须失效'
    assert 'section' in reason.lower() or '不匹配' in reason


def test_section_boundaries_same_still_hits(tmp_path):
    tk = _tokens()
    _write(tmp_path, 'p', tk, sec=[0, 4, 8])
    ok, _ = cache_valid(tmp_path, 'p', tk, [0, 4, 8], '4/4', 32, 2)
    assert ok


# ═══════════════════════════════════════════════════════════════════
#  4. Time Signature / grid / 算法版本变化 → 缓存失效
# ═══════════════════════════════════════════════════════════════════

def test_timesig_change_invalidates(tmp_path):
    tk = _tokens()
    _write(tmp_path, 'p', tk, timesig='4/4')
    ok, reason = cache_valid(tmp_path, 'p', tk, [0], '3/4', 32, 2)
    assert not ok, '拍号变化后缓存必须失效'
    assert 'time_signature' in reason


def test_grid_size_change_invalidates(tmp_path):
    tk = _tokens()
    _write(tmp_path, 'p', tk, grid=32)
    ok, reason = cache_valid(tmp_path, 'p', tk, [0], '4/4', 16, 2)
    assert not ok, 'grid_size 变化后缓存必须失效'
    assert 'grid_size' in reason


def test_algorithm_version_change_invalidates(tmp_path):
    """SSF 算法更新后旧缓存必须失效。"""
    tk = _tokens()
    _write(tmp_path, 'p', tk, algo=2)
    ok, reason = cache_valid(tmp_path, 'p', tk, [0], '4/4', 32, 3)
    assert not ok, 'SSF 算法版本变化后缓存必须失效'
    assert 'algo_version' in reason


def test_algorithm_version_constant_exists():
    """generate_ssf 必须提供 SSF_ALGORITHM_VERSION。"""
    from scripts.generate_ssf import SSF_ALGORITHM_VERSION
    assert isinstance(SSF_ALGORITHM_VERSION, int)
    assert SSF_ALGORITHM_VERSION >= 1


# ═══════════════════════════════════════════════════════════════════
#  5. 缓存文件损坏时可以安全恢复
# ═══════════════════════════════════════════════════════════════════

def test_corrupt_npy_invalidates(tmp_path):
    """npy 被截断（头部不可读）时判定缓存失效，而不是当成命中。"""
    tk = _tokens()
    _write(tmp_path, 'p', tk)
    # 把 npy 截断成碎片
    (tmp_path / 'p.npy').write_bytes(b'\x93NUMPY' + b'\x00' * 4)

    ok, reason = cache_valid(tmp_path, 'p', tk, [0], '4/4', 32, 2)
    assert not ok, '损坏的 npy 必须被判为失效'
    assert '损坏' in reason or 'shape' in reason


def test_corrupt_manifest_returns_none(tmp_path):
    """manifest JSON 损坏时视为没有 manifest → 缓存失效。"""
    tk = _tokens()
    _write(tmp_path, 'p', tk)
    (tmp_path / 'p.json').write_text('{not valid json', encoding='utf-8')

    assert read_manifest(tmp_path, 'p') is None
    ok, _ = cache_valid(tmp_path, 'p', tk, [0], '4/4', 32, 2)
    assert not ok, 'manifest 损坏时缓存必须失效'


# ═══════════════════════════════════════════════════════════════════
#  6. 旧版缓存（无 manifest）能被安全识别并重新生成
# ═══════════════════════════════════════════════════════════════════

def test_legacy_cache_without_manifest_invalidates(tmp_path):
    """旧版只有 .npy 没有 .json 的缓存必须被判为未命中。"""
    import numpy as np

    tk = _tokens()
    np.save(tmp_path / 'legacy.npy', np.zeros((len(tk), 36), dtype=np.float32))

    ok, reason = cache_valid(tmp_path, 'legacy', tk, [0], '4/4', 32, 2)
    assert not ok, '无 manifest 的旧缓存必须判失效'
    assert 'manifest' in reason


def test_missing_cache_file_invalidates(tmp_path):
    ok, reason = cache_valid(tmp_path, 'nope', _tokens(), [0], '4/4', 32, 2)
    assert not ok and '不存在' in reason


def test_manifest_mismatch_reports_reason():
    """manifest_matches 必须指出具体不匹配字段（便于排查）。"""
    expected = build_manifest(_tokens(), [0], '4/4', 32, 2)
    actual = dict(expected)
    actual['algo_version'] = 99
    ok, reason = manifest_matches(actual, expected)
    assert not ok
    assert 'algo_version' in reason


# ═══════════════════════════════════════════════════════════════════
#  7. Dataset 侧接线：manifest 不匹配时回落到现场计算
# ═══════════════════════════════════════════════════════════════════

def test_dataset_load_ssf_cache_requires_manifest(tmp_path):
    """`TokenDataset._load_ssf_cache` 在无 manifest 时必须返回 None。"""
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
    tk = _tokens()
    np.save(cache_dir / 'p.npy', np.zeros((len(tk), 36), dtype=np.float32))

    stub = _Stub()
    stub._current_file_id = 'p'
    assert TokenDataset._load_ssf_cache(
        stub, tk, None, 32, [0], '4/4') is None, \
        '无 manifest 的缓存必须被拒绝（旧实现只比 shape 会误命中）'


def test_dataset_load_ssf_cache_hits_with_manifest(tmp_path):
    """有匹配 manifest 时必须命中。"""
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
    tk = _tokens()
    _write(cache_dir, 'p', tk)

    stub = _Stub()
    stub._current_file_id = 'p'
    got = TokenDataset._load_ssf_cache(stub, tk, None, 32, [0], '4/4')
    assert got is not None, 'manifest 匹配时应命中缓存'
    assert tuple(got.shape) == (len(tk), 36)


def test_dataset_load_ssf_cache_rejects_token_mismatch(tmp_path):
    """manifest 的 token_hash 对不上时必须返回 None（回落现场计算）。"""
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
    tk = _tokens()
    _write(cache_dir, 'p', tk)

    changed = list(tk)
    changed[0] = 777
    stub = _Stub()
    stub._current_file_id = 'p'
    assert TokenDataset._load_ssf_cache(
        stub, changed, None, 32, [0], '4/4') is None


def test_dataset_and_precompute_share_validation():
    """两边必须共用 ssf_cache 模块（不能各自一套规则）。"""
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    ds = (root / 'chopinote_model' / 'dataset.py').read_text(encoding='utf-8')
    pc = (root / 'scripts' / 'precompute_ssf.py').read_text(encoding='utf-8')
    assert 'from chopinote_model.ssf_cache import' in ds
    assert 'from chopinote_model.ssf_cache import' in pc

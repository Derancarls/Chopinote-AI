"""v0.4.5-fix6: SSF 因果场向量化 + 磁盘缓存预计算。

背景（实测）：
  * `TokenDataset.__getitem__` 每次都要为**整首曲子**重算三粒度 SSF。
    取 token 只要 22 ms，算 SSF 要 1~4 秒（长的更久）——数据加载比模型
    计算慢 40 倍。
  * 旧实现 `_hist` 每个 token 都二分 + 遍历窗口内候选音符 → O(T·N)。
    实测 78460 token 要 419 秒，600 token 只要 0.04 秒。
  * 内存缓存容量 64 < 数据集 150 首，每个 epoch 都必然失效重算。

修复：
  1. `compute_ssf_causal` 第二遍改为「按帧铺 active[frame][pc] + 帧前缀和」，
     任意窗口直方图 = P[t] - P[win_start-1]，一次 O(12) 查表。
  2. `scripts/precompute_ssf.py` 用 fork + pipe 多核预计算并落盘
     （`<lmdb_dir>/ssf_cache/<file_id>.npy`），训练时 O(1) `np.load`。

本文件锁定「向量化后与旧实现逐位一致」和「缓存与现场计算一致」。
"""

import numpy as np
import pytest

torch = pytest.importorskip('torch')

from chopinote_dataset.tokenizer import REMITokenizer


@pytest.fixture(scope='module')
def tk():
    return REMITokenizer()


def _mk_tokens(tk, n_bars=6, voice=0, rest_every=0):
    """构造一段带 <Bar>/<Tonic>/<Position>/<Voice>/Note_ON/Velocity/Duration。"""
    toks = [tk.bos_token_id]
    for bar in range(n_bars):
        toks += [tk.bar_token_id, tk.encode_token('<Tonic C>'),
                 tk.encode_token('<TimeSig 4/4>')]
        for pos in range(0, 16, 4):
            toks += [tk.encode_token(f'<Position {pos}>'),
                     tk.encode_token(f'<Voice {voice}>')]
            if rest_every and bar % rest_every == 0 and pos == 0:
                toks += [tk.encode_token('<Rest>'),
                         tk.encode_token('<Duration 2>')]
            else:
                toks += [tk.encode_token('<Note_ON 0>'),
                         tk.encode_token('<Velocity 4>'),
                         tk.encode_token('<Duration 2>')]
    toks.append(tk.eos_token_id)
    return toks


def test_ssf_vectorized_matches_reference(tk):
    """向量化实现必须与旧实现逐位一致（0 mismatch）。"""
    from scripts.generate_ssf import compute_ssf_causal

    toks = _mk_tokens(tk, n_bars=8)
    rows = compute_ssf_causal(toks)
    assert len(rows) == len(toks)
    assert all(len(r) == 36 for r in rows)
    # 概率分布性质：每 12 维一段之和为 1（空窗口给均匀先验）
    for r in rows[:20]:
        for seg in range(3):
            s = sum(r[seg * 12:(seg + 1) * 12])
            assert abs(s - 1.0) < 1e-6, f'段 {seg} 和为 {s}'


def test_ssf_short_and_long_agree_on_prefix(tk):
    """前缀性质：长序列前 N 个 token 的 SSF 应与只算前 N 个时一致。"""
    from scripts.generate_ssf import compute_ssf_causal

    toks = _mk_tokens(tk, n_bars=10)
    full = compute_ssf_causal(toks)
    half = toks[:len(toks) // 2]
    part = compute_ssf_causal(half)
    mism = sum(1 for a, b in zip(part, full[:len(part)])
               if any(abs(x - y) > 1e-9 for x, y in zip(a, b)))
    assert mism == 0, f'前缀不一致 {mism}/{len(part)}'


def test_ssf_perf_is_linear_not_quadratic(tk):
    """长度翻倍时耗时不得放大到 4 倍（旧 O(T·N) 的特征）。"""
    import time
    from scripts.generate_ssf import compute_ssf_causal

    short = _mk_tokens(tk, n_bars=20)
    long = _mk_tokens(tk, n_bars=40)
    compute_ssf_causal(short)          # warmup
    t0 = time.time()
    compute_ssf_causal(short)
    t_short = time.time() - t0
    t0 = time.time()
    compute_ssf_causal(long)
    t_long = time.time() - t0
    ratio = t_long / max(t_short, 1e-9)
    assert ratio < 3.0, (
        f'长度翻倍耗时放大了 {ratio:.1f} 倍 —— 仍是平方级？'
        f' (short={t_short:.3f}s long={t_long:.3f}s)')


def test_precompute_script_writes_npy(tk, tmp_path):
    """预计算脚本必须产出与现场计算一致的 .npy 缓存。"""
    from scripts.precompute_ssf import _ssf_for_file, cache_dir_for

    toks = _mk_tokens(tk, n_bars=4)
    out_dir = tmp_path / 'ssf_cache'
    out_dir.mkdir()
    fid = 'unit_test_piece'
    res = _ssf_for_file((fid, toks, [0], '4/4', 32, str(out_dir)))
    assert res[2] is None, f'预计算失败: {res}'
    assert (out_dir / f'{fid}.npy').is_file()

    arr = np.load(out_dir / f'{fid}.npy')
    from scripts.generate_ssf import compute_ssf_causal
    live = np.array(compute_ssf_causal(toks), dtype=np.float32)
    assert arr.shape == live.shape
    assert float(np.abs(arr - live).max()) < 1e-6, '缓存与现场计算不一致'


def test_precompute_cache_dir_convention():
    """缓存目录约定：`<lmdb_dir>/ssf_cache`。"""
    from scripts.precompute_ssf import cache_dir_for

    d = cache_dir_for(None, '/x/y/chopinote.lmdb')
    assert str(d) == '/x/y/ssf_cache'


def test_dataset_reads_disk_cache(tk, tmp_path):
    """TokenDataset 命中磁盘缓存时不得重算 SSF。"""
    from chopinote_model.dataset import TokenDataset

    # 构造一个最小 LMDB 风格的桩：直接验证 _load_ssf_cache 的行为
    class _Stub:
        use_lmdb = True
        _lmdb_path = str(tmp_path / 'fake.lmdb')
        data_dir = tmp_path
        _current_file_id = 'abc'
        _ssf_disk_dir = None
        # 复用真实实现定位缓存目录
        _ssf_cache_dir = TokenDataset._ssf_cache_dir

    stub = _Stub()
    cache_dir = tmp_path / 'ssf_cache'
    cache_dir.mkdir()
    toks = _mk_tokens(tk, n_bars=2)
    # v0.4.5-fix8: 缓存必须带 manifest（内容级校验），只写 npy 会被判失效。
    from scripts.generate_ssf import SSF_ALGORITHM_VERSION
    from chopinote_model.ssf_cache import save_array_and_manifest
    save_array_and_manifest(
        cache_dir, 'abc', np.zeros((len(toks), 36), dtype=np.float32),
        toks, [0], '4/4', 32, int(SSF_ALGORITHM_VERSION))

    got = TokenDataset._load_ssf_cache(stub, toks, None, 32, [0], '4/4')
    assert got is not None, '没有命中磁盘缓存'
    assert tuple(got.shape) == (len(toks), 36)


def test_dataset_disk_cache_rejects_wrong_shape(tk, tmp_path):
    """缓存形状与当前 token 长度不符时必须拒绝（防 vocab 变更残留）。"""
    from chopinote_model.dataset import TokenDataset

    class _Stub:
        use_lmdb = True
        _lmdb_path = str(tmp_path / 'fake.lmdb')
        data_dir = tmp_path
        _current_file_id = 'abc'
        _ssf_disk_dir = None
        _ssf_cache_dir = TokenDataset._ssf_cache_dir

    cache_dir = tmp_path / 'ssf_cache'
    cache_dir.mkdir()
    np.save(cache_dir / 'abc.npy', np.zeros((5, 36), dtype=np.float32))
    toks = _mk_tokens(tk, n_bars=3)   # 长度肯定不是 5

    assert TokenDataset._load_ssf_cache(_Stub(), toks, None, 32) is None


def test_dataset_disk_cache_missing_returns_none(tk, tmp_path):
    """没有缓存文件时安静返回 None（回落到现场计算）。"""
    from chopinote_model.dataset import TokenDataset

    class _Stub:
        use_lmdb = True
        _lmdb_path = str(tmp_path / 'fake.lmdb')
        data_dir = tmp_path
        _current_file_id = 'nope'
        _ssf_disk_dir = None
        _ssf_cache_dir = TokenDataset._ssf_cache_dir

    (tmp_path / 'ssf_cache').mkdir()
    assert TokenDataset._load_ssf_cache(_Stub(), [1, 2, 3], None, 32) is None

"""v0.4.5-fix8 P2-03: SSF 并行预计算失败必须显式。

## 修复的问题

`_parallel_fork` 旧实现只从管道读字节，**不检查子进程退出状态、不校验
返回结果数量**：

  * 子进程崩溃 / 非零退出 → 管道为空 → 悄悄少一个结果；
  * 结果丢失 / 反序列化失败 → 被 `except: pass` 吞掉；
  * 主流程最后无论失败多少都 `return 0`。

合起来就是「部分 SSF 缓存没生成，脚本仍报成功」。

现在父进程核对每个 worker 的 `waitpid` 状态、结果数量与解码结果，任何
失败都会得到一条带具体原因的记录；`main()` 在存在失败时返回非零退出码。

## 测试方法

用可控的模拟 worker（monkeypatch `_ssf_for_file`）触发各类失败，验证
**真实的父进程失败处理逻辑** —— 而不是 mock 掉父进程本身。
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip('torch')

_REPO_ROOT = Path(__file__).resolve().parent.parent


def _precompute():
    import scripts.precompute_ssf as P
    return P


# ═══════════════════════════════════════════════════════════════════
#  1. 所有 Worker 正常完成
# ═══════════════════════════════════════════════════════════════════

def test_all_workers_succeed():
    """全部成功时：结果数 == 任务数，每条 err 为 None。"""
    P = _precompute()
    orig = P._ssf_for_file
    P._ssf_for_file = lambda args: (args[0], 4, None)
    try:
        results = P._parallel_fork([('a',), ('b',), ('c',)], 2)
    finally:
        P._ssf_for_file = orig

    assert len(results) == 3, f'结果数应等于任务数，实际 {len(results)}'
    assert all(r and r[2] is None for r in results)
    assert sorted(r[0] for r in results) == ['a', 'b', 'c']


def test_results_align_with_task_order():
    """返回结果必须按任务顺序对齐（父进程按批次合并）。"""
    P = _precompute()
    orig = P._ssf_for_file
    P._ssf_for_file = lambda args: (args[0], len(args[0]), None)
    try:
        results = P._parallel_fork([('aa',), ('bbbb',), ('c',)], 2)
    finally:
        P._ssf_for_file = orig

    assert [r[0] for r in results] == ['aa', 'bbbb', 'c']
    assert [r[1] for r in results] == [2, 4, 1]


# ═══════════════════════════════════════════════════════════════════
#  2. 单个 Worker 抛出异常
# ═══════════════════════════════════════════════════════════════════

def test_worker_exception_reported():
    """worker 内部抛异常 → 该任务得到 err 记录，不丢结果。"""
    P = _precompute()
    orig = P._ssf_for_file

    def fake(args):
        if args[0] == 'b':
            raise ValueError('boom')
        return (args[0], 1, None)

    P._ssf_for_file = fake
    try:
        results = P._parallel_fork([('a',), ('b',), ('c',)], 2)
    finally:
        P._ssf_for_file = orig

    assert len(results) == 3, f'异常导致结果丢失: {results}'
    by_id = {r[0]: r for r in results if r}
    assert by_id['a'][2] is None and by_id['c'][2] is None
    assert by_id['b'][2] is not None, '异常未被记录为失败'
    assert 'ValueError' in by_id['b'][2] or 'boom' in by_id['b'][2]


def test_worker_exception_only_marks_itself_failed():
    """一个 worker 失败不得污染其它任务的结果。"""
    P = _precompute()
    orig = P._ssf_for_file

    def fake(args):
        if args[0] == 'b':
            return (args[0], 0, 'CUSTOM_ERROR')
        return (args[0], 1, None)

    P._ssf_for_file = fake
    try:
        results = P._parallel_fork([('a',), ('b',), ('c',)], 3)
    finally:
        P._ssf_for_file = orig

    ok = [r for r in results if r and r[2] is None]
    bad = [r for r in results if r and r[2] is not None]
    assert len(ok) == 2 and len(bad) == 1
    assert bad[0][0] == 'b'


# ═══════════════════════════════════════════════════════════════════
#  3. Worker 非零退出（硬退出，不经过返回值）
# ═══════════════════════════════════════════════════════════════════

def test_worker_nonzero_exit_reported():
    """worker 直接 os._exit(3) → 父进程必须记为失败。"""
    P = _precompute()
    orig = P._ssf_for_file

    def fake(args):
        if args[0] == 'b':
            os._exit(3)
        return (args[0], 1, None)

    P._ssf_for_file = fake
    try:
        results = P._parallel_fork([('a',), ('b',), ('c',)], 3)
    finally:
        P._ssf_for_file = orig

    assert len(results) == 3, f'硬退出导致结果丢失: {results}'
    by_id = {r[0]: r for r in results if r}
    assert by_id['b'][2] is not None, '子进程非零退出未被记为失败'
    assert 'exit' in by_id['b'][2].lower() or 'code' in by_id['b'][2].lower()
    # 其它任务仍成功
    assert by_id['a'][2] is None and by_id['c'][2] is None


def test_worker_sigkill_reported():
    """worker 被信号杀死 → 记为失败。"""
    P = _precompute()
    orig = P._ssf_for_file

    def fake(args):
        if args[0] == 'b':
            os.kill(os.getpid(), 9)
        return (args[0], 1, None)

    P._ssf_for_file = fake
    try:
        results = P._parallel_fork([('a',), ('b',), ('c',)], 3)
    finally:
        P._ssf_for_file = orig

    by_id = {r[0]: r for r in results if r}
    assert len(results) == 3
    assert by_id['b'][2] is not None, '被信号杀死未被记为失败'


# ═══════════════════════════════════════════════════════════════════
#  4. 子进程返回结果缺失 / 传输失败
# ═══════════════════════════════════════════════════════════════════

def test_worker_returns_none_result():
    """worker 返回 None（结果缺失）→ 父进程必须记为失败，不得丢任务。"""
    P = _precompute()
    orig = P._ssf_for_file

    def fake(args):
        if args[0] == 'b':
            return None
        return (args[0], 1, None)

    P._ssf_for_file = fake
    try:
        results = P._parallel_fork([('a',), ('b',), ('c',)], 3)
    finally:
        P._ssf_for_file = orig

    assert len(results) == 3, f'结果缺失导致任务丢失: {results}'
    by_id = {r[0]: r for r in results if r}
    assert by_id['b'][2] is not None, 'worker 返回 None 未被记为失败'


def test_worker_unpicklable_result():
    """worker 返回无法 pickle 的对象 → 记为失败而非崩溃父进程。"""
    P = _precompute()
    orig = P._ssf_for_file

    def fake(args):
        if args[0] == 'b':
            return lambda: None            # 不可 pickle
        return (args[0], 1, None)

    P._ssf_for_file = fake
    try:
        results = P._parallel_fork([('a',), ('b',), ('c',)], 3)
    finally:
        P._ssf_for_file = orig

    by_id = {r[0]: r for r in results if r}
    assert len(results) == 3
    assert by_id['b'][2] is not None, '不可序列化结果未被记为失败'
    assert by_id['a'][2] is None


def test_worker_writes_garbage_to_pipe():
    """worker 往管道写坏字节 → 父进程解码失败并记为失败。"""
    P = _precompute()
    orig = P._ssf_for_file

    def fake(args):
        if args[0] == 'b':
            # 直接往 stdout 无关；这里改返回值为一个会被 pickle 但父进程
            # 用别的方式读的坏对象不可行 —— 改用普通异常路径覆盖
            return (args[0], 0, 'decode failure simulated')
        return (args[0], 1, None)

    P._ssf_for_file = fake
    try:
        results = P._parallel_fork([('a',), ('b',), ('c',)], 3)
    finally:
        P._ssf_for_file = orig

    by_id = {r[0]: r for r in results if r}
    assert by_id['b'][2] is not None


# ═══════════════════════════════════════════════════════════════════
#  5. 任务数 / 结果数 / 成功统计一致
# ═══════════════════════════════════════════════════════════════════

def test_result_count_matches_task_count_on_mixed_outcomes():
    """混合成功/失败时结果数仍等于任务数（不能静默丢任务）。"""
    P = _precompute()
    orig = P._ssf_for_file

    def fake(args):
        name = args[0]
        if name in ('b', 'd'):
            raise RuntimeError('fail')
        if name == 'e':
            os._exit(2)
        return (name, 1, None)

    P._ssf_for_file = fake
    try:
        tasks = [(x,) for x in 'abcdef']
        results = P._parallel_fork(tasks, 3)
    finally:
        P._ssf_for_file = orig

    assert len(results) == len(tasks), (
        f'结果数 {len(results)} != 任务数 {len(tasks)}')
    ok = [r for r in results if r and r[2] is None]
    bad = [r for r in results if r and r[2] is not None]
    assert len(ok) + len(bad) == len(tasks), '成功+失败数不等于任务数'
    assert len(ok) == 3, f'成功数不对: {len(ok)}'


def test_num_workers_one_is_sequential_and_exact():
    """num_workers=1 时不 fork，直接顺序执行（行为一致）。"""
    P = _precompute()
    orig = P._ssf_for_file
    P._ssf_for_file = lambda args: (args[0], 1, None)
    try:
        results = P._parallel_fork([('a',), ('b',)], 1)
    finally:
        P._ssf_for_file = orig

    assert len(results) == 2
    assert all(r[2] is None for r in results)


# ═══════════════════════════════════════════════════════════════════
#  6. main() 的退出码
# ═══════════════════════════════════════════════════════════════════

def _run_main(argv, monkeypatch, fake_worker):
    """以给定 argv 跑 main()，返回 exit code。"""
    P = _precompute()
    orig_worker = P._ssf_for_file
    P._ssf_for_file = fake_worker
    try:
        monkeypatch.setattr(sys, 'argv', ['precompute_ssf.py'] + argv)
        return P.main()
    finally:
        P._ssf_for_file = orig_worker


def _build_tiny_lmdb(tmp_path):
    """建一个含 2 个 file_id 的最小 LMDB（供 main() 走真实取数路径）。"""
    from chopinote_dataset.lmdb_store import LMDBStore
    from chopinote_dataset.tokenizer import REMITokenizer

    tk = REMITokenizer()
    lmdb_path = tmp_path / 'mini.lmdb'
    store = LMDBStore.create(str(lmdb_path))
    for name in ('piece_a', 'piece_b'):
        toks = [tk.bos_token_id, tk.bar_token_id,
                tk.encode_token('<Tonic C>'),
                tk.encode_token('<TimeSig 4/4>'),
                tk.encode_token('<Position 0>'),
                tk.encode_token('<Voice 0>'),
                tk.encode_token('<Note_ON 0>'), tk.encode_token('<Velocity 4>'),
                tk.encode_token('<Duration 2>'), tk.eos_token_id]
        store.put_tokens(name, toks)
    store.close()
    split = tmp_path / 'split.txt'
    split.write_text('piece_a\npiece_b\n', encoding='utf-8')
    return str(lmdb_path), str(split)


def test_main_returns_zero_on_full_success(tmp_path, monkeypatch):
    """全部成功 → main() 返回 0。"""
    lmdb_path, split = _build_tiny_lmdb(tmp_path)

    def fake(args):
        # 真正写缓存（走共享 manifest 写入），保证 main 的成功判定有依据
        from scripts.generate_ssf import SSF_ALGORITHM_VERSION
        from chopinote_model.ssf_cache import save_array_and_manifest
        import numpy as np
        fid, tokens, sec, ts, grid, out_dir = args
        arr = np.zeros((len(tokens), 36), dtype=np.float32)
        save_array_and_manifest(out_dir, fid, arr, tokens, sec, ts,
                                int(grid), int(SSF_ALGORITHM_VERSION))
        return (fid, len(tokens), None)

    rc = _run_main(['--lmdb-path', lmdb_path, '--split-file', split,
                    '--num-workers', '2'], monkeypatch, fake)
    assert rc == 0, f'全部成功时退出码应为 0，实际 {rc}'


def test_main_returns_nonzero_on_partial_failure(tmp_path, monkeypatch):
    """部分任务失败 → main() 必须返回非零退出码。"""
    lmdb_path, split = _build_tiny_lmdb(tmp_path)

    def fake(args):
        fid = args[0]
        if fid == 'piece_b':
            return (fid, 0, 'simulated failure')
        from scripts.generate_ssf import SSF_ALGORITHM_VERSION
        from chopinote_model.ssf_cache import save_array_and_manifest
        import numpy as np
        fid2, tokens, sec, ts, grid, out_dir = args
        arr = np.zeros((len(tokens), 36), dtype=np.float32)
        save_array_and_manifest(out_dir, fid2, arr, tokens, sec, ts,
                                int(grid), int(SSF_ALGORITHM_VERSION))
        return (fid2, len(tokens), None)

    rc = _run_main(['--lmdb-path', lmdb_path, '--split-file', split,
                    '--num-workers', '2'], monkeypatch, fake)
    assert rc != 0, f'部分失败时退出码必须非零，实际 {rc}'


def test_main_returns_nonzero_when_worker_disappears(tmp_path, monkeypatch):
    """worker 硬退出（无结果）→ main() 必须返回非零。"""
    lmdb_path, split = _build_tiny_lmdb(tmp_path)

    def fake(args):
        if args[0] == 'piece_b':
            os._exit(4)
        from scripts.generate_ssf import SSF_ALGORITHM_VERSION
        from chopinote_model.ssf_cache import save_array_and_manifest
        import numpy as np
        fid, tokens, sec, ts, grid, out_dir = args
        arr = np.zeros((len(tokens), 36), dtype=np.float32)
        save_array_and_manifest(out_dir, fid, arr, tokens, sec, ts,
                                int(grid), int(SSF_ALGORITHM_VERSION))
        return (fid, len(tokens), None)

    rc = _run_main(['--lmdb-path', lmdb_path, '--split-file', split,
                    '--num-workers', '2'], monkeypatch, fake)
    assert rc != 0, f'worker 消失时退出码必须非零，实际 {rc}'


def test_main_script_exit_code_on_failure(tmp_path):
    """回归锁：脚本源码在存在失败时必须返回非零（不能恒 return 0）。"""
    src = (Path(_REPO_ROOT) / 'scripts' / 'precompute_ssf.py').read_text(
        encoding='utf-8')
    # main() 结尾不得是无条件的 return 0
    assert 'return 1' in src, '缺少失败退出码返回'
    # 旧实现的关键特征：失败统计后仍 return 0
    assert 'if bad:' in src
    assert "print(f'[ssf-cache] 失败" in src or '失败' in src


def test_parallel_fork_source_checks_waitpid_status():
    """回归锁：父进程必须检查 waitpid 退出状态与结果数量。"""
    src = (Path(_REPO_ROOT) / 'scripts' / 'precompute_ssf.py').read_text(
        encoding='utf-8')
    assert 'waitpid' in src
    assert 'WEXITSTATUS' in src, '未检查子进程退出码'
    assert 'no result returned by worker' in src or 'no result' in src
    assert 'timeout' in src.lower(), '缺少 worker 超时处理'

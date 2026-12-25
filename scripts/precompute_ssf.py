#!/usr/bin/env python3
"""多核预计算 SSF 因果场 → 磁盘缓存，让训练时数据加载不再算 SSF。

## 为什么需要

`TokenDataset.__getitem__` 每次都要为**整首曲子**重算一遍三粒度 SSF。
纯 SQL 的取 token 只花 22 ms，而 SSF 要 1~4 秒（取决于曲子长度）——
数据加载因此比模型计算慢 40 倍。

SSF 只依赖 token 序列 + 段落边界，与训练超参无关，且同一首曲子在整个
训练过程中算出的结果完全一样。所以可以**一次算好、落盘复用**。

## 并行方式

本仓库的运行环境里 `/dev/shm` 不可写，`multiprocessing.Pool` / `Queue`
所需的 POSIX 信号量无法创建（`PermissionError`）。所以这里不用
`multiprocessing`，而是用 `os.fork` + 匿名 `pipe` 做并行，父子之间用
pickle 传结果 —— 实测可用。

## 用法

    python scripts/precompute_ssf.py \
        --lmdb-path data/processed/lmdb/chopinote_sample200.lmdb \
        --split-file data/processed/lmdb/chopinote_sample200.train.txt \
        --num-workers 6

缓存写在 `<lmdb_dir>/ssf_cache/<file_id>.npy`，`TokenDataset` 会自动读取
（见 `chopinote_model/dataset.py::_load_ssf_cache`）。
"""
from __future__ import annotations

import argparse
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def cache_dir_for(split_file: str | Path, lmdb_path: str | Path | None = None,
                  token_file: str | Path | None = None) -> Path:
    """SSF 缓存的落盘目录：`<data_dir>/ssf_cache/`。"""
    if lmdb_path:
        return Path(lmdb_path).parent / 'ssf_cache'
    if split_file:
        return Path(split_file).parent / 'ssf_cache'
    if token_file:
        return Path(token_file).parent / 'ssf_cache'
    return Path('data/processed/ssf_cache')


def _ssf_for_file(args: tuple):
    """Worker：算一首曲子的 SSF 并存盘（含内容级 manifest）。

    args = (file_id, tokens, section_start_bars, timesig, grid, out_dir)
    """
    file_id, tokens, sec_starts, timesig, grid, out_dir = args
    try:
        from scripts.generate_ssf import (
            compute_ssf_causal, SSF_ALGORITHM_VERSION)
        from chopinote_model.ssf_cache import save_array_and_manifest

        rows = compute_ssf_causal(
            tokens, section_start_bars=sec_starts,
            time_signature=timesig, grid_size=grid)
        arr = np.asarray(rows, dtype=np.float32)
        # v0.4.5-fix8: npy + manifest 一起原子写 —— manifest 记录 token /
        # section 摘要、拍号、grid 与算法版本，Dataset 据此判定能否复用。
        save_array_and_manifest(
            out_dir, file_id, arr, tokens, sec_starts, timesig,
            int(grid), int(SSF_ALGORITHM_VERSION))
        return (file_id, arr.shape[0], None)
    except Exception as e:  # noqa: BLE001
        return (file_id, 0, f'{type(e).__name__}: {e}')


def _timesig_of(tokens: list[int], tk) -> str:
    """与前向路径同口径：扫前 64 个 token 找第一个 <TimeSig>。"""
    ts_prefix = getattr(tk, 'TIMESIG', '<TimeSig')
    for tid in tokens[:64]:
        try:
            name = tk.decode_token(tid)
        except Exception:  # noqa: BLE001
            continue
        if isinstance(name, str) and name.startswith(ts_prefix):
            return name[len(ts_prefix):].strip().rstrip('>').strip()
    return '4/4'


def _section_starts_for(tokens: list[int], section_data: dict | None,
                        tk) -> list[int]:
    """与 `TokenDataset._section_start_bars_for` 完全同口径的段落起点。

    顺序必须一致：**先** `section_bar_boundaries`（真实语料走这条），
    再退回用 `section_token_positions` 换算。两条顺序颠倒会让 TonicField
    的按段重置点不同 —— 实测 5/6 首曲子的缓存与现场计算差 0.85~0.97。
    """
    if section_data:
        bars = section_data.get('section_bar_boundaries')
        if bars:
            clean = sorted({max(0, int(b)) for b in bars})
            if clean:
                return sorted({0} | set(clean))
        positions = section_data.get('section_token_positions')
        if positions:
            bar_tid = tk.bar_token_id
            wanted = {int(p) for p in positions}
            starts: list[int] = []
            bar = -1
            for i, tid in enumerate(tokens):
                if tid == bar_tid:
                    bar += 1
                if i in wanted:
                    starts.append(max(0, bar))
            if starts:
                return sorted({0} | set(starts))
    # 兜底：扫 token 流里的 <Section> 标记
    starts = []
    bar = -1
    bar_tid = tk.bar_token_id
    sec_prefix = tk.SECTION
    for tid in tokens:
        if tid == bar_tid:
            bar += 1
            continue
        try:
            name = tk.decode_token(tid)
        except Exception:  # noqa: BLE001
            continue
        if isinstance(name, str) and name.startswith(sec_prefix):
            starts.append(max(0, bar))
    if not starts:
        return [0]
    return sorted({0} | set(starts))


def _parallel_fork(tasks: list, num_workers: int,
                   timeout: float | None = None):
    """用 fork + pipe 并行执行；不用 multiprocessing（/dev/shm 不可写）。

    v0.4.5-fix8 (P2-03): 父进程必须核对**每一个**子进程的退出状态与返回
    结果。旧实现只看管道里有没有字节，吞掉了三类失败：

      1. 子进程崩溃 / 非零退出；
      2. 结果丢失（管道没数据或反序列化失败）；
      3. 超时挂死。

    合起来就是「部分缓存没生成，脚本仍返回 0」—— 大规模数据准备时最危险
    的静默失败。现在每个任务都会得到一个结果（成功或具体错误），并且
    对每个 worker 做 waitpid 状态检查。
    """
    if num_workers <= 1:
        return [_ssf_for_file(t) for t in tasks]

    import select
    import signal

    results: list = [None] * len(tasks)
    n = len(tasks)
    start = 0
    while start < n:
        batch = list(range(start, min(start + num_workers, n)))
        start += num_workers
        children = []
        for bi in batch:
            r, w = os.pipe()
            pid = os.fork()
            if pid == 0:
                # 子进程：算完写回父进程后退出。
                # v0.4.5-fix8 (P2-03): worker 异常也要**传回父进程**（旧实现
                # 只让子进程以非零码退出，父进程拿不到异常类型/消息，也分不清
                # 「任务失败」和「结果丢失」）。
                fid_child = tasks[bi][0]
                code = 0
                try:
                    os.close(r)
                    try:
                        result = _ssf_for_file(tasks[bi])
                    except BaseException as exc:  # noqa: BLE001
                        result = (fid_child, 0,
                                  f'{type(exc).__name__}: {exc}')
                    # worker 返回 None 同样视为失败（否则父进程会把它当成
                    # 「结果缺失」而丢任务）
                    if result is None:
                        result = (fid_child, 0, 'worker returned None')
                    payload = pickle.dumps(result)
                    view = memoryview(payload)
                    while view:
                        written = os.write(w, view)
                        view = view[written:]
                except BaseException:
                    code = 1
                finally:
                    try:
                        os.close(w)
                    except OSError:
                        pass
                os._exit(code)
            os.close(w)
            children.append((bi, pid, r))

        buffers: dict = {bi: bytearray() for bi, _, _ in children}
        open_fds = [r for _, _, r in children]
        deadline = (time.time() + timeout) if timeout else None
        timed_out = False
        while open_fds:
            wait = 1.0
            if deadline is not None:
                left = deadline - time.time()
                if left <= 0:
                    timed_out = True
                    break
                wait = min(1.0, left)
            try:
                ready, _, _ = select.select(open_fds, [], [], wait)
            except (OSError, ValueError):
                break
            for fd in ready:
                try:
                    chunk = os.read(fd, 1 << 20)
                except OSError:
                    chunk = b''
                if not chunk:
                    open_fds.remove(fd)
                    try:
                        os.close(fd)
                    except OSError:
                        pass
                else:
                    for bi, _, r in children:
                        if r == fd:
                            buffers[bi] += chunk
                            break

        if timed_out:
            for bi, pid, r in children:
                try:
                    os.kill(pid, signal.SIGKILL)
                except OSError:
                    pass
                try:
                    os.close(r)
                except OSError:
                    pass

        for bi, pid, r in children:
            fid = tasks[bi][0]
            # 回收子进程并检查退出状态（旧实现丢弃了 waitpid 的 status）
            status = None
            try:
                _, status = os.waitpid(pid, 0)
            except OSError:
                status = None
            exitcode = None
            if status is not None:
                exitcode = (os.WEXITSTATUS(status)
                            if os.WIFEXITED(status) else -1)

            if timed_out:
                results[bi] = (fid, 0, f'timeout after {timeout}s')
                continue
            if exitcode is None:
                results[bi] = (fid, 0, f'waitpid failed for pid {pid}')
                continue
            if exitcode != 0:
                results[bi] = (fid, 0, f'worker exited with code {exitcode}')
                continue
            raw = bytes(buffers.get(bi, b''))
            if not raw:
                results[bi] = (fid, 0, 'no result returned by worker')
                continue
            try:
                got = pickle.loads(raw)
            except Exception as e:  # noqa: BLE001
                results[bi] = (fid, 0,
                               f'result decode failed: {type(e).__name__}: {e}')
                continue
            # v0.4.5-fix8 (P2-03): 结构校验 —— 结果必须是 (file_id, rows, err)。
            # 旧实现直接信任反序列化回来的一切，None / 错误类型会让后续
            # `r[2]` 直接崩掉或静默算错成功数。
            if (not isinstance(got, tuple) or len(got) != 3
                    or not isinstance(got[2], (type(None), str))):
                results[bi] = (fid, 0,
                               f'malformed worker result: {type(got).__name__}')
                continue
            results[bi] = got
    return results


def main() -> int:
    ap = argparse.ArgumentParser(description='多核预计算 SSF 因果场 → 磁盘缓存')
    ap.add_argument('--lmdb-path', required=True)
    ap.add_argument('--split-file', default=None,
                    help='文件名列表（每行一个）。默认用 LMDB 的全部 file_ids')
    ap.add_argument('--num-workers', type=int, default=6)
    ap.add_argument('--force', action='store_true', help='覆盖已存在的缓存')
    ap.add_argument('--timeout', type=float, default=None,
                    help='单个 worker 超时秒数（默认不限制）')
    args = ap.parse_args()

    from chopinote_dataset.lmdb_store import LMDBStore
    from chopinote_dataset.tokenizer import REMITokenizer

    store = LMDBStore.open(args.lmdb_path, readonly=True)
    if args.split_file:
        file_ids = [l.strip() for l in Path(args.split_file).read_text(
            encoding='utf-8').splitlines() if l.strip()]
    else:
        import lmdb
        file_ids = []
        with store.env.begin(db=store.main_db) as txn:
            for k, _ in txn.cursor():
                ks = k.decode()
                if ks.endswith(':tokens'):
                    file_ids.append(ks.split(':', 1)[1].rsplit(':', 1)[0])

    out_dir = cache_dir_for(args.split_file, args.lmdb_path)
    out_dir.mkdir(parents=True, exist_ok=True)

    tk = REMITokenizer()
    from scripts.generate_ssf import SSF_ALGORITHM_VERSION
    from chopinote_model.ssf_cache import cache_valid

    tasks = []
    skipped = 0
    stale = 0
    missing_tokens: list[str] = []
    for fid in file_ids:
        try:
            tokens = store.get_tokens(fid)
        except Exception:
            missing_tokens.append(fid)
            continue
        if not tokens:
            missing_tokens.append(fid)
            continue
        sec = store.get_sec(fid)
        sec_starts = _section_starts_for(tokens, sec, tk)
        timesig = _timesig_of(tokens, tk)

        # v0.4.5-fix8: 不是「文件存在就跳过」—— 必须内容级校验通过。
        # 旧实现看 `.npy` 在不在，token/段落/拍号/算法变了也照样复用。
        if not args.force:
            ok, _reason = cache_valid(
                out_dir, fid, tokens, sec_starts, timesig,
                tk.grid_size, int(SSF_ALGORITHM_VERSION))
            if ok:
                skipped += 1
                continue
            if (out_dir / f'{fid}.npy').exists():
                stale += 1
        tasks.append((
            fid, tokens, sec_starts, timesig,
            tk.grid_size, str(out_dir),
        ))

    print(f'[ssf-cache] total={len(file_ids)} skipped={skipped} '
          f'stale={stale} missing_tokens={len(missing_tokens)} '
          f'to_compute={len(tasks)} workers={args.num_workers}')
    if missing_tokens:
        print(f'[ssf-cache] 警告: {len(missing_tokens)} 个 file_id 取不到 '
              f'tokens（示例: {missing_tokens[:3]}）')

    if not tasks:
        store.close()
        if missing_tokens:
            print('[ssf-cache] 有 file_id 取不到 tokens，退出码 1')
            return 1
        print('[ssf-cache] 无需计算')
        return 0

    t0 = time.time()
    results = _parallel_fork(tasks, args.num_workers, timeout=args.timeout)
    elapsed = time.time() - t0
    ok = sum(1 for r in results if r and r[2] is None)
    bad = [(r[0], r[2]) for r in results if r and r[2] is not None]
    lost = [tasks[i][0] for i, r in enumerate(results) if r is None]
    print(f'[ssf-cache] 完成 {ok}/{len(tasks)} 用时 {elapsed:.1f}s '
          f'({elapsed / max(ok, 1):.2f}s/曲)')
    if bad:
        print(f'[ssf-cache] 失败 {len(bad)}:')
        for f, e in bad[:20]:
            print(f'   {f}: {e}')
    if lost:
        print(f'[ssf-cache] 结果缺失 {len(lost)} 个: {lost[:5]}')
    store.close()

    # v0.4.5-fix8 (P2-03): 只有全部任务成功、且缓存校验通过才返回 0。
    # 旧实现无论失败多少都 `return 0`，让「部分缓存没生成」看起来成功。
    failed = len(bad) + len(lost) + len(missing_tokens)
    if failed:
        print(f'[ssf-cache] 共 {failed} 个任务未成功，退出码 1')
        return 1
    print('[ssf-cache] 全部完成')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

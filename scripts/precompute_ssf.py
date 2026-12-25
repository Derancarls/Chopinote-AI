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
（见 `chopinote_model/dataset.py::_build_ssf_causal`）。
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
    """Worker：算一首曲子的 SSF 并存盘。

    args = (file_id, tokens, section_start_bars, timesig, grid, out_dir)
    """
    file_id, tokens, sec_starts, timesig, grid, out_dir = args
    try:
        from scripts.generate_ssf import compute_ssf_causal
        rows = compute_ssf_causal(
            tokens, section_start_bars=sec_starts,
            time_signature=timesig, grid_size=grid)
        arr = np.asarray(rows, dtype=np.float32)
        out = Path(out_dir) / f'{file_id}.npy'
        tmp = out.with_suffix('.npy.tmp')
        # np.save 对不含 .npy 后缀的路径会自己补一个 .npy，导致 os.replace
        # 找不到临时文件 —— 传文件句柄避免这个行为。
        with open(tmp, 'wb') as fh:
            np.save(fh, arr)
        os.replace(tmp, out)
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


def _parallel_fork(tasks: list, num_workers: int):
    """用 fork + pipe 并行执行；不用 multiprocessing（/dev/shm 不可写）。"""
    if num_workers <= 1:
        return [_ssf_for_file(t) for t in tasks]

    results = []
    n = len(tasks)
    idx = 0
    while idx < n:
        batch = list(range(idx, min(idx + num_workers, n)))
        idx += num_workers
        children = []
        for bi in batch:
            r, w = os.pipe()
            pid = os.fork()
            if pid == 0:
                # 子进程：算完写回父进程后退出
                os.close(r)
                try:
                    payload = pickle.dumps(_ssf_for_file(tasks[bi]))
                    view = memoryview(payload)
                    while view:
                        written = os.write(w, view)
                        view = view[written:]
                except Exception:
                    pass
                finally:
                    try:
                        os.close(w)
                    finally:
                        os._exit(0)
            os.close(w)
            children.append((pid, r))
        for pid, r in children:
            chunks = []
            while True:
                b = os.read(r, 1 << 20)
                if not b:
                    break
                chunks.append(b)
            os.close(r)
            os.waitpid(pid, 0)
            raw = b''.join(chunks)
            if raw:
                try:
                    results.append(pickle.loads(raw))
                except Exception:
                    pass
    return results


def main() -> int:
    ap = argparse.ArgumentParser(description='多核预计算 SSF 因果场 → 磁盘缓存')
    ap.add_argument('--lmdb-path', required=True)
    ap.add_argument('--split-file', default=None,
                    help='文件名列表（每行一个）。默认用 LMDB 的全部 file_ids')
    ap.add_argument('--num-workers', type=int, default=6)
    ap.add_argument('--force', action='store_true', help='覆盖已存在的缓存')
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
    tasks = []
    skipped = 0
    for fid in file_ids:
        cache_file = out_dir / f'{fid}.npy'
        if cache_file.exists() and not args.force:
            skipped += 1
            continue
        try:
            tokens = store.get_tokens(fid)
        except Exception:
            continue
        if not tokens:
            continue
        sec = store.get_sec(fid)
        tasks.append((
            fid, tokens,
            _section_starts_for(tokens, sec, tk),
            _timesig_of(tokens, tk),
            tk.grid_size, str(out_dir),
        ))

    print(f'[ssf-cache] total={len(file_ids)} skipped={skipped} '
          f'to_compute={len(tasks)} workers={args.num_workers}')
    if not tasks:
        store.close()
        print('[ssf-cache] 无需计算')
        return 0

    t0 = time.time()
    results = _parallel_fork(tasks, args.num_workers)
    elapsed = time.time() - t0
    ok = sum(1 for _, n, err in results if err is None)
    bad = [(f, e) for f, _, e in results if e]
    print(f'[ssf-cache] 完成 {ok}/{len(tasks)} 用时 {elapsed:.1f}s '
          f'({elapsed / max(ok, 1):.2f}s/曲)')
    if bad:
        print(f'[ssf-cache] 失败 {len(bad)}:')
        for f, e in bad[:5]:
            print(f'   {f}: {e}')
    store.close()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

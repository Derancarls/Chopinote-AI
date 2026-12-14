#!/usr/bin/env python3
"""
分析 LMDB 中所有文件的段落长度分布 (token 数)。
用于确定模型上下文长度应该覆盖多少百分位的段落。

用法:
  python scripts/analyze_section_lengths.py \
      --lmdb-path /root/autodl-tmp/data/processed/lmdb/chopinote_v0.3.4.lmdb
"""
import os, sys, json, math, argparse, time, struct, multiprocessing as mp
from collections import Counter
import msgpack
import numpy as np


def _worker_init(lmdb_path: str):
    global _rstore
    from chopinote_dataset.lmdb_store import LMDBStore
    _rstore = LMDBStore.open(lmdb_path, readonly=True, map_size=350 * 1024**3)


def _process_one(file_id: str) -> tuple[int, int, list[int]]:
    """返回 (total_tokens, num_sections, section_token_counts)"""
    global _rstore
    try:
        total_tokens = _rstore.get_length(file_id)
        sec_data = _rstore.get_sec(file_id)
    except Exception:
        return None

    if total_tokens is None or total_tokens <= 0:
        return None

    if sec_data is None:
        # 无段落数据 → 整个文件就是一个段落
        return (total_tokens, 1, [total_tokens])

    section_positions = sec_data.get('section_token_positions', [0])
    section_ids = sec_data.get('section_ids', [1])

    if not section_ids:
        return (total_tokens, 1, [total_tokens])

    total_bars = len(section_ids)

    # 计算每个 section 的 token 数 (按 bar 比例估算)
    num_sections = len(section_positions)
    section_lengths = []

    for i in range(num_sections):
        start_bar = section_positions[i]
        end_bar = section_positions[i + 1] if i + 1 < num_sections else total_bars
        section_bars = end_bar - start_bar
        if section_bars > 0 and total_bars > 0:
            section_tokens = int(total_tokens * section_bars / total_bars)
            section_lengths.append(section_tokens)

    if not section_lengths:
        section_lengths = [total_tokens]

    return (total_tokens, num_sections, section_lengths)


def main():
    ap = argparse.ArgumentParser(description='段落长度分布分析')
    ap.add_argument('--lmdb-path', required=True)
    ap.add_argument('--num-workers', type=int, default=32)
    args = ap.parse_args()

    from chopinote_dataset.lmdb_store import LMDBStore

    print("[Phase 1] 收集所有 file_id 和总 token 长度...", flush=True)
    t0 = time.time()

    ro_store = LMDBStore.open(args.lmdb_path, readonly=True, map_size=350 * 1024**3)
    file_ids = []
    total_keys = 0
    with ro_store.env.begin(db=ro_store.main_db) as txn:
        cursor = txn.cursor()
        prefix = LMDBStore.version_prefix()
        cursor.set_range(prefix)
        for key, _ in cursor:
            if not key.startswith(prefix):
                break
            parts = key.decode('utf-8').split(':')
            if len(parts) >= 3 and parts[2] == 'sec':
                file_ids.append(parts[1])
                total_keys += 1
        cursor.close()
    ro_store.close()

    print(f"  共 {len(file_ids)} 个 sec 条目 ({time.time() - t0:.1f}s)", flush=True)
    print(f"  注: 多数文件仅1个 section, section_length ≈ total_tokens", flush=True)

    # ── 并行收集长度 ──
    print(f"\n[Phase 2] 并行收集 token 长度 ({args.num_workers} workers)...", flush=True)
    all_section_lengths = []
    all_file_lengths = []
    section_counts = Counter()
    errors = 0

    pool = mp.Pool(args.num_workers, initializer=_worker_init, initargs=(args.lmdb_path,))
    completed = 0
    total = len(file_ids)

    for result in pool.imap_unordered(_process_one, file_ids, chunksize=200):
        completed += 1
        if result is None:
            errors += 1
            continue
        total_tokens, num_sections, section_lengths = result
        all_file_lengths.append(total_tokens)
        all_section_lengths.extend(section_lengths)
        section_counts[num_sections] += 1

        if completed % 200000 == 0:
            print(f"  进度: {completed}/{total} ({100*completed/total:.0f}%), "
                  f"误差={errors}", flush=True)

    pool.terminate()
    pool.join()

    print(f"\n[Phase 3] 统计分布...", flush=True)
    file_lengths = np.array(all_file_lengths)
    section_lengths = np.array(all_section_lengths)

    print(f"\n{'='*60}")
    print(f"文件总数: {len(all_file_lengths):,}")
    print(f"段落总数: {len(all_section_lengths):,}")
    print(f"错误: {errors}")

    print(f"\n── 段落数分布 ──")
    for n, c in sorted(section_counts.items()):
        print(f"  {n:3d} 个段落: {c:7d} 文件 ({100*c/len(all_file_lengths):.1f}%)")

    print(f"\n── 文件总 token 长度分布 ──")
    _print_stats(file_lengths, "文件长度")

    print(f"\n── 段落 token 长度分布 (按 bar 比例拆分) ──")
    _print_stats(section_lengths, "段落长度")

    print(f"\n── 95% 覆盖率推荐上下文长度 ──")
    p95_file = np.percentile(file_lengths, 95)
    p95_section = np.percentile(section_lengths, 95)
    p99_file = np.percentile(file_lengths, 99)
    p99_section = np.percentile(section_lengths, 99)
    max_file = file_lengths.max()
    max_section = section_lengths.max()

    print(f"  文件级: P50={np.median(file_lengths):.0f}, P90={np.percentile(file_lengths,90):.0f}, "
          f"P95={p95_file:.0f}, P99={p99_file:.0f}, max={max_file}")
    print(f"  段落级: P50={np.median(section_lengths):.0f}, P90={np.percentile(section_lengths,90):.0f}, "
          f"P95={p95_section:.0f}, P99={p99_section:.0f}, max={max_section}")

    print(f"\n  ★ 覆盖95%段落需要: {p95_section:.0f} tokens → 向上取整到 2^n: {2**math.ceil(math.log2(p95_section)):.0f}")
    print(f"  ★ 覆盖95%文件需要:   {p95_file:.0f} tokens → 向上取整到 2^n: {2**math.ceil(math.log2(p95_file)):.0f}")
    print(f"  ★ 覆盖99%段落需要: {p99_section:.0f} tokens → 向上取整到 2^n: {2**math.ceil(math.log2(p99_section)):.0f}")

    # 桶分布
    print(f"\n── Token 长度桶分布 (段落级) ──")
    buckets = [256, 512, 1024, 1536, 2048, 3072, 4096, 6144, 8192, 16384, 32768]
    for b in buckets:
        pct = 100 * (section_lengths <= b).sum() / len(section_lengths)
        bar = '█' * int(pct / 2)
        print(f"  ≤{b:6d}: {pct:5.1f}%  {bar}")

    # 精确值表
    print(f"\n── 关键阈值 (段落级) ──")
    for pct in [50, 75, 80, 85, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 99.5, 99.9]:
        val = np.percentile(section_lengths, pct)
        print(f"  P{pct:5.1f}: {val:.0f} tokens")


def _print_stats(arr, label: str):
    pcts = [1, 5, 10, 25, 50, 75, 90, 95, 99]
    vals = np.percentile(arr, pcts)
    print(f"  mean={arr.mean():.0f}, std={arr.std():.0f}, min={arr.min()}, max={arr.max()}")
    for p, v in zip(pcts, vals):
        print(f"  P{p:2d}: {v:8.0f}")


if __name__ == '__main__':
    main()

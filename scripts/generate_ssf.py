#!/usr/bin/env python3
"""
SSF (Sliding Scale Field) 标注脚本 — v0.3.3 LMDB 版。
从 LMDB 读 token 数据，计算 SSF 三粒度 chroma 场，写回 LMDB。

SSF 编码规则 (主音锚定):
  - 12 维向量, 位置 0 = 主音, 位置 i = 距主音 i 个半音
  - TonicField:  段落级 PC histogram, 归一化
  - LocalField:  小节级 delta (稀疏, 仅存 |delta| > threshold)
  - BeatField:   节拍级, 每 bar 内相邻 Position token 间的 SSF 向量 (v0.3.3 新增)

用法:
  python scripts/generate_ssf.py annotate \
      --lmdb-path /root/autodl-tmp/data/processed/lmdb/chopinote_v0.3.4.lmdb \
      --num-workers 25
"""
import gc, os, sys, json, argparse, time, multiprocessing as mp
from collections import Counter
from pathlib import Path

# scripts/ 不是包；从仓库根或任意 CWD 直接运行脚本时，仓库根必须可 import。
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


# ── W4.3: SSF 计算实现已移入包内 `chopinote_model/ssf.py` ──────────
# `scripts/` 不在 pyproject 的 packages 里，pip 安装后
# `from scripts.generate_ssf import compute_ssf_causal` 会失败，而
# dataset.py / generate.py 都在运行时 import 它 —— 失败路径把 SSF 静默退化成
# 均匀分布（训练/推理条件错配且无报错）。现在本模块只做转发，保留原有
# import 路径与 CLI 行为。
from chopinote_model.ssf import (  # noqa: E402,F401
    LOCAL_DELTA_THRESHOLD,
    SSF_ALGORITHM_VERSION,
    IncrementalSSF,
    _beat_frames_of,
    compute_beat_field,
    compute_local_field,
    compute_ssf_causal,
    compute_ssf_from_tokens,
    compute_tonic_field,
    tonic_name_to_pc,
)

# ── Token ID 常量 ────────────────────────────────────────
# Note_ON id 范围现在由 `chopinote_model.ssf` 持有（W4.3）
from chopinote_model.ssf import (  # noqa: E402
    _NOTE_ON_MAX, _NOTE_ON_MIN, _NOTE_ON_ZERO,
)

_tonic_ids_cache: dict[int, str] | None = None
_position_ids_cache: dict[int, int] | None = None


def _get_tonic_ids() -> dict[int, str]:
    global _tonic_ids_cache
    if _tonic_ids_cache is not None:
        return _tonic_ids_cache
    from chopinote_dataset.tokenizer import REMITokenizer
    t = REMITokenizer(32, 8)
    mapping = {}
    for name in t.TONIC_NAMES:
        tid = t.encode_token(f'<Tonic {name}>')
        mapping[tid] = name
    _tonic_ids_cache = mapping
    return mapping


def _get_position_ids() -> dict[int, int]:
    global _position_ids_cache
    if _position_ids_cache is not None:
        return _position_ids_cache
    from chopinote_dataset.tokenizer import REMITokenizer
    t = REMITokenizer(32, 8)
    mapping = {}
    for i in range(t.grid_size):
        tid = t.encode_token(f'<Position {i}>')
        mapping[tid] = i
    _position_ids_cache = mapping
    return mapping


def _init_note_on_range():
    """薄封装：实际范围表在 `chopinote_model.ssf`（W4.3）。"""
    from chopinote_model.ssf import init_note_on_range
    init_note_on_range()


# ── Worker ───────────────────────────────────────────────

_worker_store = None  # 全局: 每个 worker 进程的只读 LMDB 句柄


def _worker_init(lmdb_path: str):
    """Pool initializer: 每个 worker 进程打开一次只读 LMDB。"""
    global _worker_store
    from chopinote_dataset.lmdb_store import LMDBStore
    _worker_store = LMDBStore.open(lmdb_path, readonly=True, map_size=250 * 1024**3)


def _process_one(file_id: str) -> dict:
    """Worker: 从 LMDB 读 token → 计算 SSF。"""
    global _worker_store
    store = _worker_store
    if store is None:
        return {'status': 'error', 'file_id': file_id, 'reason': 'store not initialized'}

    try:
        tokens = store.get_tokens(file_id)
        sec_data = store.get_sec(file_id)
    except Exception as e:
        return {'status': 'error', 'file_id': file_id, 'reason': str(e)}

    if not isinstance(tokens, list) or len(tokens) < 10:
        return {'status': 'skip', 'file_id': file_id, 'reason': 'too_short'}

    tonic_ids = _get_tonic_ids()
    pos_ids = _get_position_ids()

    try:
        data = compute_ssf_from_tokens(tokens, sec_data, tonic_ids, pos_ids)
    except Exception as e:
        return {'status': 'error', 'file_id': file_id, 'reason': str(e)}

    return {'status': 'ok', 'file_id': file_id, 'data': data}


# ── CLI ────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description='SSF annotation for v0.3.3 (LMDB)')
    ap.add_argument('command', choices=['annotate'])
    ap.add_argument('--lmdb-path', required=True, help='LMDB 路径 (读写)')
    ap.add_argument('--num-workers', type=int, default=16)
    args = ap.parse_args()

    _init_note_on_range()
    # 预暖缓存: fork 前加载 tokenizer
    _get_tonic_ids()
    _get_position_ids()

    from chopinote_dataset.lmdb_store import LMDBStore

    # v0.4.2-fix36: 进度文件目录可配置。
    #
    # 原先硬编码 `/root/autodl-tmp/` —— 该目录在非 AutoDL 环境（CI、本地
    # 开发、容器）不存在，且 `/root` 下往往无权创建子目录，导致脚本在
    # 写进度文件时直接 PermissionError 退出。
    # 现在优先用环境变量，否则退回 LMDB 同级的 `.progress/` 目录。
    _prog_dir = os.environ.get('CHOPINOTE_PROGRESS_DIR') or os.path.join(
        os.path.dirname(os.path.abspath(args.lmdb_path)), '.progress')
    try:
        os.makedirs(_prog_dir, exist_ok=True)
    except OSError:
        _prog_dir = os.path.join('/tmp', 'chopinote_progress')
        os.makedirs(_prog_dir, exist_ok=True)
    PENDING_FILE = os.path.join(_prog_dir, 'ssf_pending.txt')
    DONE_FILE = os.path.join(_prog_dir, 'ssf_done.txt')

    # ── Phase 1: 获取待处理列表 (进度文件优先, 避免重复扫描 LMDB) ──
    print("[Phase 1] 获取待处理列表...", flush=True)
    t0 = time.time()

    # 读取断点续跑记录
    done_ids = set()
    if os.path.exists(DONE_FILE):
        with open(DONE_FILE) as f:
            for line in f:
                line = line.strip()
                if line:
                    done_ids.add(line)
        print(f"  已完成 (from file): {len(done_ids)}", flush=True)

    if os.path.exists(PENDING_FILE):
        # ── 快速路径: 从进度文件恢复 ──
        print("  从进度文件恢复...", flush=True)
        pending_ids = []
        with open(PENDING_FILE) as f:
            for line in f:
                line = line.strip()
                if line and line not in done_ids:
                    pending_ids.append(line)
        print(f"  待标注: {len(pending_ids)} ({time.time() - t0:.1f}s)", flush=True)
    else:
        # ── 首次: 全量 LMDB 扫描 ──
        print("  首次运行, 扫描 LMDB (仅此一次)...", flush=True)
        ro_store = LMDBStore.open(args.lmdb_path, readonly=True, map_size=250 * 1024**3)
        try:
            # 合并两次扫描为一次: 收集 :ssf 和 :tokens 的 file_id
            has_ssf = set()
            tokens_fids = []
            seen = set()
            with ro_store.env.begin(db=ro_store.main_db) as txn:
                cursor = txn.cursor()
                prefix = LMDBStore.version_prefix()
                if cursor.set_range(prefix):
                    for key, _ in cursor:
                        if not key.startswith(prefix):
                            break
                        parts = key.decode('utf-8').split(':')
                        if len(parts) >= 3:
                            fid = parts[1]
                            dtype = parts[2]
                            if dtype == 'ssf':
                                has_ssf.add(fid)
                            elif dtype == 'tokens' and fid not in seen:
                                seen.add(fid)
                                if fid not in has_ssf:
                                    tokens_fids.append(fid)
                    cursor.close()
        finally:
            ro_store.close()

        # 过滤出待处理 (tokens 有但 ssf 无)
        pending_ids = [f for f in tokens_fids if f not in has_ssf]
        # 排除已完成的
        if done_ids:
            pending_ids = [f for f in pending_ids if f not in done_ids]

        print(f"  已有 SSF: {len(has_ssf)}")
        print(f"  总 tokens: {len(seen)}")
        print(f"  待标注: {len(pending_ids)}")
        print(f"  扫描耗时: {time.time() - t0:.1f}s", flush=True)

        # 保存进度文件供后续恢复
        with open(PENDING_FILE, 'w') as f:
            for fid in pending_ids:
                f.write(fid + '\n')
        print(f"  进度文件已保存: {PENDING_FILE}", flush=True)

    if not pending_ids:
        print("无需标注，全部完成。")
        return

    # ── Phase 2: 并行标注 ──
    # 关键 1: 先 fork pool, 再开 write_store (避免 LMDB fork 冲突)
    # 关键 2: 分块提交 imap, 每块 100K, 防止内部队列无限膨胀导致 CPU 暴涨
    print(f"\n[Phase 2] 启动 {args.num_workers} workers...", flush=True)
    stats = Counter()
    start = time.time()
    completed = 0
    error_samples = []
    total_pending = len(pending_ids)
    BATCH_SIZE = 2000
    WRITE_CHUNK = 100000  # 每次最多提交 10 万条到 imap 队列

    done_fh = open(DONE_FILE, 'a')
    pool = mp.Pool(args.num_workers, initializer=_worker_init,
                   initargs=(args.lmdb_path,))
    write_store = LMDBStore.open(args.lmdb_path, readonly=False, map_size=250 * 1024**3)

    try:
        # 分块处理: 避免 pool.imap_unordered 内部队列爆炸
        for chunk_start in range(0, len(pending_ids), WRITE_CHUNK):
            chunk = pending_ids[chunk_start:chunk_start + WRITE_CHUNK]
            batch = []

            for result in pool.imap_unordered(_process_one, chunk, chunksize=20):
                completed += 1
                status = result['status']
                stats[status] += 1

                if status == 'ok':
                    fid = result['file_id']
                    batch.append((fid, 'ssf', result['data']))
                    del result['data']
                elif len(error_samples) < 5:
                    error_samples.append(f"{result['file_id']}: {result.get('reason', '?')}")

                if len(batch) >= BATCH_SIZE:
                    _flush_batch(write_store, batch)
                    for fid, _, _ in batch:
                        done_fh.write(fid + '\n')
                    batch.clear()

                del result

                if completed % 50000 == 0:
                    elapsed = time.time() - start
                    rate = completed / max(1, elapsed)
                    eta = (total_pending - completed) / max(1, rate)
                    print(f"  进度: {completed}/{total_pending} "
                          f"({100*completed/total_pending:.0f}%), "
                          f"{rate:.0f} f/s, ETA {eta:.0f}s, "
                          f"ok={stats['ok']}, err={stats['error']}, skip={stats['skip']}",
                          flush=True)
                    if error_samples:
                        print(f"  错误样本: {error_samples[:3]}", flush=True)
                    gc.collect()

            # 每块结束刷盘 + 释放 imap 内部缓冲
            if batch:
                _flush_batch(write_store, batch)
                for fid, _, _ in batch:
                    done_fh.write(fid + '\n')
                batch.clear()
            done_fh.flush()
            gc.collect()

    finally:
        pool.terminate()
        pool.join()
        done_fh.close()
        write_store.close()

    elapsed = time.time() - start
    print(f"\n完成! {elapsed:.0f}s")
    print(f"  成功: {stats['ok']}")
    print(f"  错误: {stats['error']}")
    print(f"  跳过: {stats['skip']}")


def _flush_batch(store, batch: list):
    """批量写入 LMDB。"""
    if not batch:
        return
    with store.env.begin(db=store.main_db, write=True) as txn:
        for fid, dtype, data in batch:
            store._txn_put(txn, fid, dtype, data)


if __name__ == '__main__':
    main()

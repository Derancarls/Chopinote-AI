#!/usr/bin/env python3
"""终止式标注管道：从 func v3 beat_funcs + SSF beat_fields 检测 PAC/IAC/HC/DC/PC。

两种模式兼容：
  - Intra-bar (小节内):  前几拍 D → 后几拍 T
  - Cross-bar (跨小节):  bar N 末拍 D → bar N+1 首拍 T

输入: 主 LMDB (func v3 beat_funcs + SSF beat_fields)
输出: 主 LMDB, key v6:<file_id>:cadence (msgpack)

用法:
    python scripts/annotate_cadence.py annotate \\
        --lmdb-path /root/autodl-tmp/data/processed/lmdb/chopinote_v0.3.4.lmdb \\
        --file-list /root/autodl-tmp/data/processed/train.txt \\
        --num-workers 16
"""
import argparse
import logging
import multiprocessing
import os
import sys
import time
from pathlib import Path
from typing import Optional

# scripts/ 不是包；从仓库根或任意 CWD 直接运行脚本时，仓库根必须可 import。
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import msgpack

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    datefmt='%H:%M:%S',
)
logger = logging.getLogger(__name__)

# ═══════════════════════════════════════════════════════════════
#  阈值
# ═══════════════════════════════════════════════════════════════
HC_MIN_RATIO = 3.5          # D 功能 ratio ≥3.5 才算半终止
CADENCE_MIN_CONF = 0.42      # 最低置信度（weak D→T + 单边上下文过滤掉）
PAC_TONIC_THRESHOLD = 0.4
AUTH_RATIO_FALLBACK = 2.5
CONF_NORMALIZER = 4.0
MIN_CADENCE_BARS = 4          # 终止式最小间距（bar），防止过密


def _conf(b1: dict, b2: dict) -> float:
    r = (b1.get('ratio', 0) + b2.get('ratio', 0)) / 2
    return min(1.0, r / CONF_NORMALIZER)


def _context_bonus(d_idx: int, t_idx: int,
                   all_beats: list[dict]) -> float:
    """评估 D→T 的前后上下文，返回置信度乘数 [0.3, 1.3]。

    真正的终止式 = 乐句边界:
      - 前有 SD 或 SD→x→D 准备 (不是随便 T→D 路过)
      - 后有闭合信号 (T 延续 / non-func / 末尾)
      - 前后都有强信号 → 加分; 只有一边 → 中性; 两边都无 → 罚分
    """
    # ── 向前: 准备信号 (0=无, 1=弱, 2=强) ──
    pre_strength = 0
    for k in range(1, 4):  # 看前 1-3 beats
        pi = d_idx - k
        if pi < 0:
            pre_strength = max(pre_strength, 1)  # 开头 → 弱准备
            break
        pf = all_beats[pi].get('func', '')
        if pf == 'SD':
            pre_strength = 2  # SD → 强准备
            break
        elif pf == 'D':
            pre_strength = max(pre_strength, 1)  # D 延续 → 弱准备
        elif pf == 'T':
            # T→D: 看 T 之前有没有 SD
            for kk in range(k + 1, k + 3):
                ppi = d_idx - kk
                if ppi < 0:
                    break
                ppf = all_beats[ppi].get('func', '')
                if ppf == 'SD':
                    pre_strength = 2
                    break
            if pre_strength < 2:
                pre_strength = max(pre_strength, 1)
            break
        # non-func → continue looking back

    # ── 向后: 闭合信号 (0=无闭合/继续走, 1=弱闭合, 2=强闭合) ──
    post_strength = 0
    for k in range(1, 4):  # 看后 1-3 beats
        pi = t_idx + k
        if pi >= len(all_beats):
            post_strength = 2  # 数据末尾 → 强闭合
            break
        pf = all_beats[pi].get('func', '')
        if pf in ('non-func', ''):
            post_strength = 2  # 功能消失 → 强闭合
            break
        elif pf == 'T':
            post_strength = max(post_strength, 1)  # T 延续 → 弱闭合
        elif pf == 'SD':
            # SD after T → 继续发展, 不是闭合
            post_strength = min(post_strength, 0)
            break
        elif pf == 'D':
            # D after T → 很可能不是终点
            post_strength = min(post_strength, 0)
            break
        # 继续看

    # ── 组合评分 ──
    # 强准备 + 强闭合 → bonus ×1.3
    # 强准备 + 弱闭合 → ×1.1
    # 弱准备 + 强闭合 → ×1.1
    # 弱准备 + 弱闭合 → ×0.8 (不太确定的终止式)
    # 一边无信号 → ×0.5 (大概率不是)
    # 两边都无 → ×0.3 (几乎肯定不是)
    if pre_strength == 2 and post_strength == 2:
        return 1.3
    elif (pre_strength == 2 and post_strength >= 1) or (pre_strength >= 1 and post_strength == 2):
        return 1.1
    elif pre_strength >= 1 and post_strength >= 1:
        return 0.8
    elif pre_strength >= 1 or post_strength >= 1:
        return 0.35  # 只有一边有信号 → 严厉罚分
    else:
        return 0.2   # 两边都无 → 几乎肯定不是


def _classify_auth(bar_idx: int, beat_pos: int, t_beat: dict,
                   ssf_beat_fields: dict) -> str:
    """D→T 的终止类型：PAC（完全终止）/ IAC（不完全终止）。

    v0.4.2-fix39: 移除 `ratio > AUTH_RATIO_FALLBACK → PAC` 的 fallback。

    ## 为什么 fallback 是错的

    `ratio` 只表示「分类器对 T 这个判定有多确定」，与「和弦是否含主音
    根音」无关。功能模板扩展后（v0.4.2-fix37），T 包含 I / iii / vi
    三个级数 —— iii(E-G-B) 与 vi(A-C-E) 都不含主音根音。

    实测 clara_opus17_mv3 bar26 pos11：
        func=T, ratio=7.018（极高）但 SSF field[0]=0.000（不含主音）
        → fallback 判成 PAC，conf=1.3（全曲最高置信度）
        实际是 Em → D#dim，e 小调属和弦到减七，**根本不是终止式**

    高置信度的误报比低置信度更有害（会被当成可靠标签）。

    ## 修正

    只认 SSF 场的主音强度。没有 beat_field 时保守返回 IAC ——
    「不确定」优于「错误的 PAC」。
    """
    bar_beats = ssf_beat_fields.get(str(bar_idx), {})
    beat_field = bar_beats.get(str(beat_pos))
    if not beat_field or len(beat_field) < 12:
        # 没有 beat_field 无法判断 → 保守判 IAC
        return 'IAC'

    tonic = beat_field[0]
    # v0.4.2-fix39: PAC 要求**大三和弦三个音齐全**，不只是含主音。
    #
    # `field[0]` 是「相对主音的音级 0 强度」，它高只说明「含主音」，
    # 不说明「以主音为根音」。实测 clara_opus17_mv3 bar27 pos0：
    #     音级 B-C#-E-G，field[0]=0.667
    #     这是 e 小调的 III（G-B-D 的转位/变化），不是 I
    #     → 旧判据只凭 field[0] > 0.4 就判 PAC（conf 1.3，全曲最高）
    #
    # 完全终止（PAC）的和声定义是「属和弦解决到**主大三和弦**」，
    # 所以要求 root(0) / 三音(4) / 五音(7) 都有足够强度。
    third = beat_field[4]
    fifth = beat_field[7]
    if (tonic > PAC_TONIC_THRESHOLD
            and third > PAC_TONIC_THRESHOLD * 0.5
            and fifth > PAC_TONIC_THRESHOLD * 0.5):
        return 'PAC'
    # v0.4.2-fix41: IAC 同样要求**主和弦有足够音级**，不能只凭含主音。
    #
    # 与 fix39 的 PAC 是同一类缺陷（当时只修了 PAC）。`field[0]` 高只说明
    # 「含主音」，单音 D 也能让它 = 1.0。
    #
    # 实测 clara_polonaise3 bar47（m48，全曲结尾）：
    #     p4/p7 只有单个 D 音 → field[0]=1.0，但三音/五音都是 0
    #     → 旧判据判 IAC（conf 1.3，最高）
    #     实际乐曲结束在 G 大三和弦（D 大调的 IV），是**半终止**
    #
    # 全曲目 10 个 IAC 里 8 个的 T 拍只有 1~2 个活跃音级 —— 都不是真和弦。
    # 要求「活跃音级 >= 3」才认 IAC，否则返回空（不是终止式）。
    active = sum(1 for v in beat_field if v > 0.3)
    if tonic > 0.1 and active >= 3:
        return 'IAC'
    # 不是主和弦 → 不是终止式。返回空串让调用方跳过。
    return ''


# ═══════════════════════════════════════════════════════════════
#  核心检测
# ═══════════════════════════════════════════════════════════════

def detect_cadences(beat_funcs: list[dict],
                    ssf_beat_fields: dict) -> list[dict]:
    bars: dict[int, list[dict]] = {}
    for b in beat_funcs:
        bi = b.get('bar', 0)
        bars.setdefault(bi, []).append(b)

    bar_indices = sorted(bars.keys())

    # ── 构建扁平化全局 beat 列表用于上下文查询 ──
    all_beats_flat: list[dict] = []
    # (bar, pos) → global index
    beat_pos_to_global: dict[tuple[int, int], int] = {}
    for bi in bar_indices:
        for beat in bars[bi]:
            beat_pos_to_global[(bi, beat.get('pos', 0))] = len(all_beats_flat)
            all_beats_flat.append(beat)

    cadences: list[dict] = []

    for i in range(len(bar_indices)):
        cur_idx = bar_indices[i]
        cur_beats = bars[cur_idx]
        next_beats = bars.get(bar_indices[i + 1], []) if i + 1 < len(bar_indices) else []

        # 1. Intra-bar
        for j in range(len(cur_beats) - 1):
            f1, f2 = cur_beats[j].get('func', ''), cur_beats[j + 1].get('func', '')
            ct, conf = '', 0.0
            if f1 == 'D' and f2 == 'T':
                ct = _classify_auth(cur_idx, cur_beats[j + 1].get('pos', 0),
                                    cur_beats[j + 1], ssf_beat_fields)
                conf = _conf(cur_beats[j], cur_beats[j + 1])
                # 上下文窗口: ±2 beats
                d_global = beat_pos_to_global.get((cur_idx, cur_beats[j].get('pos', 0)))
                t_global = beat_pos_to_global.get((cur_idx, cur_beats[j + 1].get('pos', 0)))
                if d_global is not None and t_global is not None:
                    conf *= _context_bonus(d_global, t_global, all_beats_flat)
            elif f1 == 'D' and f2 == 'SDom':
                ct, conf = 'DC', _conf(cur_beats[j], cur_beats[j + 1])
            elif f1 == 'SD' and f2 == 'T':
                ct, conf = 'PC', _conf(cur_beats[j], cur_beats[j + 1])
            else:
                continue
            # v0.4.2-fix41: _classify_auth 可能返回空串（不是主和弦 →
            # 不是终止式），此时跳过而不是写入 type='' 的终止式。
            if ct and conf >= CADENCE_MIN_CONF:
                cadences.append(dict(bar=cur_idx, type=ct, cross_bar=False,
                    beat_v=cur_beats[j].get('pos', 0),
                    beat_i=cur_beats[j + 1].get('pos', 0),
                    confidence=round(conf, 4)))

        # 2. Intra-bar HC
        if cur_beats and cur_beats[-1].get('func') == 'D':
            d_beat = cur_beats[-1]
            d_ratio = d_beat.get('ratio', 0)
            has_prep = (len(cur_beats) > 1 and cur_beats[-2].get('func') in ('SD', 'T'))
            has_dt = any(cur_beats[j].get('func') == 'D'
                        and cur_beats[j + 1].get('func') == 'T'
                        for j in range(len(cur_beats) - 1))
            if not has_dt and d_ratio >= HC_MIN_RATIO and has_prep:
                cadences.append(dict(bar=cur_idx, type='HC', cross_bar=False,
                    beat_v=d_beat.get('pos', 0), beat_i=d_beat.get('pos', 0),
                    confidence=round(min(0.6, d_ratio / 5.0), 4)))

        # 3. Cross-bar
        if not cur_beats or not next_beats:
            continue
        f_cur, f_next = cur_beats[-1].get('func', ''), next_beats[0].get('func', '')
        ct, conf = '', 0.0
        if f_cur == 'D' and f_next == 'T':
            ct = _classify_auth(bar_indices[i + 1], next_beats[0].get('pos', 0),
                                next_beats[0], ssf_beat_fields)
            conf = _conf(cur_beats[-1], next_beats[0])
            # 上下文窗口: ±2 beats (跨 bar)
            d_global = beat_pos_to_global.get((cur_idx, cur_beats[-1].get('pos', 0)))
            t_global = beat_pos_to_global.get((bar_indices[i + 1], next_beats[0].get('pos', 0)))
            if d_global is not None and t_global is not None:
                conf *= _context_bonus(d_global, t_global, all_beats_flat)
        elif f_cur == 'D' and f_next == 'SDom':
            ct, conf = 'DC', _conf(cur_beats[-1], next_beats[0])
        elif f_cur == 'SD' and f_next == 'T':
            ct, conf = 'PC', _conf(cur_beats[-1], next_beats[0])
        elif f_cur == 'D' and f_next not in ('T', 'SDom'):
            d_ratio = cur_beats[-1].get('ratio', 0)
            if d_ratio >= HC_MIN_RATIO:
                already = any(c['bar'] == cur_idx and not c['cross_bar'] for c in cadences)
                if not already:
                    cadences.append(dict(bar=cur_idx, type='HC', cross_bar=True,
                        beat_v=cur_beats[-1].get('pos', 0),
                        beat_i=cur_beats[-1].get('pos', 0),
                        confidence=round(min(0.5, d_ratio / 6.0), 4)))
            continue
        # v0.4.2-fix41: 同上，跳过空类型
        if ct and conf >= CADENCE_MIN_CONF:
            cadences.append(dict(bar=bar_indices[i + 1], type=ct, cross_bar=True,
                beat_v=cur_beats[-1].get('pos', 0),
                beat_i=next_beats[0].get('pos', 0),
                confidence=round(conf, 4)))

    # Dedup same (bar, type) — 同 bar 同类型只保留 confidence 最高的
    seen = {}
    deduped = []
    for c in cadences:
        key = (c['bar'], c['type'])
        if key in seen:
            if c['confidence'] > seen[key]['confidence']:
                deduped.remove(seen[key])
                deduped.append(c)
                seen[key] = c
        else:
            deduped.append(c)
            seen[key] = c
    deduped.sort(key=lambda c: (c['bar'], c['beat_i']))

    # ── 间距过滤: 同文件内终止式至少间隔 MIN_CADENCE_BARS ──
    if MIN_CADENCE_BARS > 0 and len(deduped) > 1:
        deduped = _filter_by_spacing(deduped, MIN_CADENCE_BARS)

    return deduped


def _filter_by_spacing(cadences: list[dict], min_bars: int) -> list[dict]:
    """Greedy: 按 confidence 降序，保留高置信度，跳过间距内的低置信度。"""
    cadences.sort(key=lambda c: -c['confidence'])
    kept = []
    occupied_bars: set[int] = set()
    for c in cadences:
        bar = c['bar']
        # 检查是否与已保留的终止式太近
        if any(abs(bar - k) < min_bars for k in occupied_bars):
            continue
        kept.append(c)
        occupied_bars.add(bar)
    kept.sort(key=lambda c: (c['bar'], c['beat_i']))
    return kept


# ═══════════════════════════════════════════════════════════════
#  文件级标注
# ═══════════════════════════════════════════════════════════════

def annotate_file(store, file_id: str) -> Optional[dict]:
    raw_func = store.get_raw(file_id, 'func')
    if raw_func is None:
        return None
    func_obj = msgpack.unpackb(raw_func)
    beat_funcs = func_obj.get('beat_funcs', [])
    if not beat_funcs:
        return None

    ssf_beat_fields: dict = {}
    raw_ssf = store.get_raw(file_id, 'ssf')
    if raw_ssf:
        ssf_beat_fields = msgpack.unpackb(raw_ssf).get('beat_fields', {})

    cadences = detect_cadences(beat_funcs, ssf_beat_fields)
    # W4.13b: 检测不到终止式时也写一条**空标注**（`cadences: []`），
    # 而不是 `return None` 让调用方跳过写入。
    #
    # 旧行为下「已经标注过、只是这首曲子没有终止式」和「压根没标注」
    # 在 LMDB 里完全无法区分 —— 前者缺键 → `validate_condition_coverage`
    # 判成缺失 → 全量覆盖率检查把一个合法的空结果报成数据缺陷
    # （实测 v7 样例 195 首里正好有 1 首 9 小节的短曲命中）。
    # 空列表是合法标注（`_is_condition_present` 判 `isinstance(list)` 为真），
    # 不会影响训练侧条件分布（`_condition_record_nonzero` 仍判为全 0）。
    return dict(version=1, cadences=cadences or [])


# ═══════════════════════════════════════════════════════════════
#  Worker
# ═══════════════════════════════════════════════════════════════

def _worker_init(lmdb_path: str):
    global _worker_store
    from chopinote_dataset.lmdb_store import LMDBStore
    LMDBStore._instances.clear()
    _worker_store = LMDBStore.open(lmdb_path, readonly=True, map_size=400 * 1024**3)


def _worker_fn(file_id: str) -> tuple:
    global _worker_store
    try:
        result = annotate_file(_worker_store, file_id)
        return (file_id, result)
    except Exception as e:
        logger.warning(f"Worker error {file_id}: {e}")
        return (file_id, None)


# ═══════════════════════════════════════════════════════════════
#  CLI
# ═══════════════════════════════════════════════════════════════

def cmd_annotate(args):
    lmdb_path = args.lmdb_path
    num_workers = args.num_workers

    with open(args.file_list) as f:
        file_ids = [os.path.splitext(os.path.basename(l.strip()))[0]
                    for l in f if l.strip()]

    total = len(file_ids)
    logger.info(f"文件总数: {total}, workers: {num_workers}")
    logger.info(f"主 LMDB: {lmdb_path}")

    from chopinote_dataset.lmdb_store import LMDBStore

    # Skip already-annotated files (if not --force)
    if not args.force and os.path.exists(lmdb_path):
        LMDBStore._instances.clear()
        ms = LMDBStore.open(lmdb_path, readonly=True, map_size=400 * 1024**3)
        skipped = 0
        new_ids = []
        for fid in file_ids:
            if ms.has(fid, 'cadence'):
                skipped += 1
            else:
                new_ids.append(fid)
        ms.close()
        LMDBStore._instances.clear()
        if skipped:
            logger.info(f"跳过已有: {skipped}, 待处理: {len(new_ids)}")
        file_ids = new_ids

    if not file_ids:
        logger.info("没有需要处理的文件")
        return

    t0 = time.time()
    annotated = 0
    cadence_total = 0
    write_buf: dict[str, dict] = {}
    write_store = None

    if num_workers > 1:
        # Fork workers FIRST, then open main LMDB for writing
        LMDBStore._instances.clear()
        with multiprocessing.Pool(num_workers, initializer=_worker_init,
                                  initargs=(lmdb_path,)) as pool:
            # Open write store AFTER pool creation (fork safety)
            LMDBStore._instances.clear()
            write_store = LMDBStore.open(lmdb_path, readonly=False,
                                          map_size=400 * 1024**3)

            def flush():
                nonlocal cadence_total
                if not write_buf:
                    return
                with write_store.env.begin(db=write_store.main_db, write=True) as txn:
                    for fid, data in write_buf.items():
                        write_store.put_cadence(fid, data, txn=txn)
                        cadence_total += len(data.get('cadences', []))
                write_buf.clear()

            chunksize = max(1, min(500, len(file_ids) // num_workers // 4))
            for fid, result in pool.imap_unordered(_worker_fn, file_ids, chunksize=chunksize):
                annotated += 1
                if result is not None:
                    write_buf[fid] = result
                if len(write_buf) >= 5000:
                    flush()
                if annotated % 50000 == 0 or annotated == len(file_ids):
                    elapsed = time.time() - t0
                    rate = annotated / elapsed if elapsed > 0 else 0
                    eta = (len(file_ids) - annotated) / rate if rate > 0 else 0
                    logger.info(f"  [{annotated}/{len(file_ids)}] "
                               f"{100*annotated/len(file_ids):.0f}% "
                               f"({rate:.0f}/s, ETA {eta/60:.1f}min)")
    else:
        # Single-process: open main LMDB for reading+writing
        LMDBStore._instances.clear()
        main_store = LMDBStore.open(lmdb_path, readonly=False, map_size=400*1024**3)

        def flush():
            nonlocal cadence_total
            if not write_buf:
                return
            with main_store.env.begin(db=main_store.main_db, write=True) as txn:
                for fid, data in write_buf.items():
                    main_store.put_cadence(fid, data, txn=txn)
                    cadence_total += len(data.get('cadences', []))
            write_buf.clear()

        for i, fid in enumerate(file_ids):
            try:
                result = annotate_file(main_store, fid)
            except Exception as e:
                logger.warning(f"Error {fid}: {e}")
                result = None
            annotated += 1
            if result is not None:
                write_buf[fid] = result
            if len(write_buf) >= 5000:
                flush()
            if (i + 1) % 10000 == 0:
                logger.info(f"  [{i+1}/{len(file_ids)}] {100*(i+1)/len(file_ids):.0f}%")

    flush()
    if write_store is not None:
        write_store.close()
    elif num_workers <= 1:
        main_store.close()

    elapsed = time.time() - t0
    logger.info(f"完成: {annotated}/{len(file_ids)} 文件, "
               f"终止式: {cadence_total}, 耗时: {elapsed/60:.1f}min")


def cmd_check(args):
    from chopinote_dataset.lmdb_store import LMDBStore
    store = LMDBStore.open(args.lmdb_path, readonly=True, map_size=400 * 1024**3)

    with open(args.file_list) as f:
        file_ids = [os.path.splitext(os.path.basename(l.strip()))[0]
                    for l in f if l.strip()]

    total = len(file_ids)
    has_cadence = 0
    type_counts = {'PAC': 0, 'IAC': 0, 'HC': 0, 'DC': 0, 'PC': 0}
    file_counts = []

    for fid in file_ids:
        data = store.get_cadence(fid)
        if data and data.get('cadences'):
            has_cadence += 1
            cs = data['cadences']
            file_counts.append(len(cs))
            for c in cs:
                t = c.get('type', '?')
                type_counts[t] = type_counts.get(t, 0) + 1

    store.close()

    logger.info(f"文件总数: {total}")
    logger.info(f"有终止式: {has_cadence} ({100*has_cadence/max(1,total):.1f}%)")
    if file_counts:
        import numpy as np
        arr = np.array(file_counts)
        logger.info(f"终止式/文件: mean={arr.mean():.1f} median={np.median(arr):.0f} "
                   f"P10={np.percentile(arr,10):.0f} P90={np.percentile(arr,90):.0f}")
        for t in ['PAC', 'IAC', 'HC', 'DC', 'PC']:
            pct = 100 * type_counts[t] / max(1, sum(type_counts.values()))
            logger.info(f"  {t}: {type_counts[t]:>8} ({pct:.1f}%)")


def main():
    parser = argparse.ArgumentParser(description='终止式标注管道')
    sub = parser.add_subparsers(dest='command', required=True)

    pa = sub.add_parser('annotate', help='执行标注')
    pa.add_argument('--lmdb-path', required=True, help='主 LMDB 路径 (读写)')
    pa.add_argument('--file-list', required=True)
    pa.add_argument('--num-workers', type=int, default=8)
    pa.add_argument('--force', action='store_true', help='覆盖已有')

    pc = sub.add_parser('check', help='检查统计')
    pc.add_argument('--lmdb-path', required=True, help='主 LMDB 路径')
    pc.add_argument('--file-list', required=True)

    args = parser.parse_args()
    if args.command == 'annotate':
        cmd_annotate(args)
    elif args.command == 'check':
        cmd_check(args)


if __name__ == '__main__':
    main()

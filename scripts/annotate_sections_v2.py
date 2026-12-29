#!/usr/bin/env python3
"""段落重标注 v2 — 三层优先级边界检测 + 终止式驱动。

Tier 1 (最强): 原始谱面记号 — Repeat start/end, Jump da_capo/fine/segno/coda
Tier 2 (核心): 终止式 — PAC(强) > IAC/HC(中) > DC/PC(弱)
Tier 3 (补漏): 调性变化 / 密度突变 / 速度变化 / 休止间隔

输入: 主 LMDB (tokens + cadence + SSF beat_fields)
输出: 主 LMDB key v6:<file_id>:sec (覆盖旧版)

用法:
    python scripts/annotate_sections_v2.py annotate \
        --lmdb-path /.../chopinote_v0.3.4.lmdb \
        --file-list /.../train.txt \
        --num-workers 16
"""
import argparse, logging, os, sys, time
from collections import Counter
from pathlib import Path
from typing import Optional

# scripts/ 不是包；从仓库根或任意 CWD 直接运行脚本时，仓库根必须可 import。
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np

from chopinote_dataset.tokenizer import REMITokenizer

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    datefmt='%H:%M:%S',
)
logger = logging.getLogger(__name__)

# ═══════════════════════════════════════════════════════════════
#  边界信号权重
# ═══════════════════════════════════════════════════════════════

# Tier 1: 谱面记号
SCORE_MARKER_WEIGHT = 4.0     # Repeat/Jump token → 最强

# Tier 2: 终止式 (v0.3.4: 已做上下文过滤, 每条更可靠 → 权重上调)
CADENCE_WEIGHTS = {
    'PAC': 3.0,    # 完全终止 → 最强段落边界
    'IAC': 2.5,    # 不完全终止 → 强边界
    'HC':  2.0,    # 半终止 → 乐句/段落边界
    'DC':  0.6,    # 假终止 → 几乎不是边界
    'PC':  1.5,    # 变格终止 → 中等边界
}

# Tier 3: 弱信号 (v0.3.4: 终止式减少后, 弱信号补偿候选边界)
KEY_CHANGE_WEIGHT = 1.0
DENSITY_SHIFT_WEIGHT = 0.8
TEMPO_CHANGE_WEIGHT = 0.5

# 段落参数 (v0.3.4 适配：终止式最小间距=4, 段落最小=6 bar)
MIN_SECTION_BARS = 6
MAX_SECTION_BARS = 48     # 最长段落（超过会强制分段）
BOUNDARY_THRESHOLD = 0.6   # 调低: 终止式更少, 允许 Tier 3 信号起效

# ── Token ID：一律从 tokenizer 取，禁止硬编码整数 ──
#
# 这里曾经写死 BAR_TID=4 / POSITION_TIDS=range(5,21) / REPEAT_TIDS={386..389}
# / JUMP_TIDS={390..394}，全部是 grid=16 时代的 ID。v0.4.2 把 grid 扩到 32
# 之后这些 ID 全部位移，实测它们的真实含义是：
#
#   386 → <Dynamic p>     390 → <Dynamic ff>
#   387 → <Dynamic mp>    391 → <Dynamic fff>
#   388 → <Dynamic mf>    392 → <Dynamic ffff>
#   389 → <Dynamic f>     393 → <Dynamic sfz>
#                         394 → <Dynamic sfp>
#
# 也就是说段落划分会把「这里有个 forte」当成「这里有个反复记号」，
# 而段落标注是 section-aware attention (α/β/γ/δ) 的输入。
#
# 现在全部改为 encode_token 动态解析；找不到的记号退化为空集合，
# 不会静默地用错 ID。
_TK = REMITokenizer()


def _tid(name: str) -> int | None:
    """安全解析单个 token 名。

    注意：`encode_token` 对**未知 token 不会抛异常**，而是记一条 warning
    并返回 `<MASK>`(=3)。直接用它拼集合会把 MASK 当成真实记号 —— 那比
    原来的硬编码更糟（会对每一处 MASK 都触发边界信号）。
    所以这里先查词表确认存在，再取值。
    """
    try:
        tid = _TK.encode_token(name)
    except Exception:  # noqa: BLE001
        return None
    # encode_token 未知时静默返回 MASK，用它做哨兵排除
    if tid == _TK.encode_token('<MASK>'):
        try:
            if _TK.decode_token(tid) != name:
                return None
        except Exception:  # noqa: BLE001
            return None
    return tid


def _tids(*names: str) -> set[int]:
    """安全解析一组 token 名，忽略不存在的。"""
    return {t for t in (_tid(n) for n in names) if t is not None}


BAR_TID = _TK.bar_token_id
POSITION_TIDS = _tids(*[f'<Position {i}>' for i in range(_TK.grid_size)])

# v0.4.2-fix34: Note_ON 区间必须从 tokenizer 派生，不能硬编码。
#
# 原代码写死 `197 <= t <= 317`（grid=16 时代的遗留）。实测 grid=32 的真实
# 区间是 213..333：
#   197..212 被误当音符 → <Program 81/87/89 系列> 与 <Voice 0..3>
#       其中 <Voice> 每小节必发（converter.py 每声部一次），
#       所以**每个小节的密度都被系统性抬高**，正好污染 Tier-3 密度突变的
#       Z-score。
#   318..333 被漏掉 → <Note_ON 45> .. <Note_ON 60> 共 16 个真实高音。
_NOTE_ON_MIN = min(_tids(*[f'<Note_ON {i}>' for i in range(-60, 61)]))
_NOTE_ON_MAX = max(_tids(*[f'<Note_ON {i}>' for i in range(-60, 61)]))

# 谱面结构记号（v0.4.2-fix20）：按**词表里的真实名字**解析。
# 实测词表为：
#   <Repeat start> 418 / <Repeat end> 419
#   <Repeat volta_1> 420 / <Repeat volta_2> 421
#   <Jump da_capo> 422 / <Jump dal_segno> 423
#   <Jump segno> 424 / <Jump coda> 425 / <Jump fine> 426
# 原代码写死 {386..389}/{390..394}，在 grid=32 词表里实际是
# <Dynamic p> ~ <Dynamic sfp> —— 把力度记号当成了反复/跳转记号。
REPEAT_TIDS = _tids('<Repeat start>', '<Repeat end>',
                    '<Repeat volta_1>', '<Repeat volta_2>')
JUMP_TIDS = _tids('<Jump da_capo>', '<Jump dal_segno>', '<Jump segno>',
                  '<Jump coda>', '<Jump fine>')


def _find_bar_boundaries(tokens: list[int]) -> list[int]:
    """返回每个 <Bar> token 的索引位置。"""
    return [i for i, t in enumerate(tokens) if t == BAR_TID]


def _token_to_bar(tok_idx: int, bar_positions: list[int]) -> int:
    """token 索引 → bar 索引 (0-based)。"""
    for b in range(len(bar_positions) - 1, -1, -1):
        if tok_idx >= bar_positions[b]:
            return b
    return 0


def _build_boundary_signal(n_bars: int, bar_positions: list[int],
                           tokens: list[int], cadences: list[dict],
                           tonic_fields: list[list[float]],
                           sec_boundaries: list[int]) -> np.ndarray:
    """构建融合边界信号。

    Returns: (n_bars,) float array, 每个 bar 的边界置信度 [0, 1]。
    """
    signal = np.zeros(n_bars, dtype=np.float32)

    # ── Tier 1: 谱面记号 ──
    for tid_set, weight in [(REPEAT_TIDS, SCORE_MARKER_WEIGHT),
                             (JUMP_TIDS, SCORE_MARKER_WEIGHT)]:
        for i, t in enumerate(tokens):
            if t in tid_set:
                bar = _token_to_bar(i, bar_positions)
                if 0 < bar < n_bars:
                    signal[bar] = max(signal[bar], weight)

    # ── Tier 2: 终止式 ──
    # cadences 格式: [{bar, type, confidence, ...}, ...]
    for c in cadences:
        bar = c.get('bar', -1)
        ctype = c.get('type', '')
        conf = c.get('confidence', 0.5)
        if 0 <= bar < n_bars and ctype in CADENCE_WEIGHTS:
            w = CADENCE_WEIGHTS[ctype] * conf
            # 终止式信号加到终止 bar 的下一个 bar (新段落从下一 bar 开始)
            # 跨小节终止式: 解决在 bar N → 边界在 bar N
            # 小节内终止式: 在同一个 bar 内 → 边界也在该 bar
            boundary_bar = bar  # 新段落从当前 bar 开始
            if boundary_bar < n_bars:
                signal[boundary_bar] = max(signal[boundary_bar], w)

    # ── Tier 3: 调性变化 ──
    if tonic_fields and len(tonic_fields) > 1 and sec_boundaries:
        # 在旧段落边界处检查 TonicField 变化
        for i in range(1, len(sec_boundaries)):
            b_tok = sec_boundaries[i]
            bar = _token_to_bar(b_tok, bar_positions)
            if 0 < bar < n_bars:
                prev_tf = tonic_fields[i - 1] if i - 1 < len(tonic_fields) else None
                cur_tf = tonic_fields[i] if i < len(tonic_fields) else None
                if prev_tf and cur_tf:
                    # Cosine distance between TonicFields
                    p = np.array(prev_tf)
                    c = np.array(cur_tf)
                    cos_sim = np.dot(p, c) / (np.linalg.norm(p) * np.linalg.norm(c) + 1e-8)
                    change = 1.0 - cos_sim
                    if change > 0.2:  # significant key change
                        signal[bar] = max(signal[bar], KEY_CHANGE_WEIGHT * change)

    # ── Tier 3: 密度突变 ──
    # 计算每 bar 的 note density，检测 Z-score 突变
    bar_density = np.zeros(n_bars, dtype=np.float32)
    cur_bar = -1
    n_notes = 0
    n_tokens = 0
    for t in tokens:
        if t == BAR_TID:
            if cur_bar >= 0:
                bar_density[cur_bar] = n_notes / max(n_tokens, 1)
            cur_bar += 1
            n_notes = 0
            n_tokens = 0
        else:
            n_tokens += 1
            if _NOTE_ON_MIN <= t <= _NOTE_ON_MAX:
                n_notes += 1
    if cur_bar < n_bars:
        bar_density[cur_bar] = n_notes / max(n_tokens, 1)

    # Rolling Z-score
    window = 4
    for i in range(1, n_bars):
        start = max(0, i - window)
        end = min(n_bars, i + window + 1)
        local = bar_density[start:end]
        if len(local) > 2:
            mean = local.mean()
            std = local.std() + 1e-8
            z = abs(bar_density[i] - mean) / std
            if z > 2.5:
                signal[i] = max(signal[i], DENSITY_SHIFT_WEIGHT * min(z / 5.0, 1.0))

    # Don't normalize — Viterbi uses relative differences, threshold on raw weights
    return signal


def _viterbi_segmentation(signal: np.ndarray,
                          min_bars: int = MIN_SECTION_BARS,
                          max_bars: int = MAX_SECTION_BARS) -> np.ndarray:
    """Viterbi 解码最优分段。

    Returns: (n_bars,) int array, 1=边界, 0=非边界
    """
    n = len(signal)
    if n < min_bars * 2:
        return np.zeros(n, dtype=np.int32)

    # v0.4.2-fix34: 修正 DP 状态定义。
    #
    # 修复前 `dp[i]` 混入「不切分」状态（默认 best_j = i-1），回溯时又对
    # `back[i]` 无条件标记边界 —— 等于每个小节都可能被标成边界，
    # MIN_SECTION_BARS 约束**完全失效**。实测：两个强信号相隔 1/2/3/5 小节
    # 都会产出对应边界（间距 < 6）。
    #
    # 现在 `dp[i]` 明确定义为「**i 处是边界**时的最优分数」，转移只从
    # 满足 min_bars <= i - j <= max_bars 的前一个边界 j 出发。
    # 阈值过滤也移入 DP 内部（signal[i] 不够格就不允许在 i 处设边界），
    # 否则事后过滤会重新破坏长度约束。
    dp = np.full(n, -np.inf, dtype=np.float32)
    back = np.full(n, -1, dtype=np.int32)
    dp[0] = 0.0                      # bar 0 是隐含起点

    for i in range(1, n):
        # 阈值放进来：信号不够格的bar 不允许成为边界
        if signal[i] < BOUNDARY_THRESHOLD:
            continue
        search_start = max(0, i - max_bars)
        search_end = i - min_bars + 1          # j <= i - min_bars
        for j in range(search_start, search_end):
            if j < 0 or dp[j] == -np.inf:
                continue
            seg_len = i - j
            # 过长段落轻微罚分
            length_penalty = 0.0 if seg_len < 36 else 0.05 * (seg_len - 36) / 36
            score = dp[j] + float(signal[i]) - length_penalty
            if score > dp[i]:
                dp[i] = score
                back[i] = j

    # v0.4.2-fix36: 末段也必须满足 min_bars。
    #
    # 原先「末段不要求在 n-1 处有边界，取所有可达边界里分数最高的作为
    # 终点」——最后一个边界离 n-1 可以只有 1 小节。实测 clara_polonaise3
    # 的末段只有 1 小节、bach_bwv846 也是 1 小节、clara_opus17_mv3 有
    # 4 小节的段（MIN_SECTION_BARS=6）。
    #
    # 现在强制：选作终点的边界 i 必须满足 `n - i >= min_bars`（即末段
    # 至少 min_bars 小节）。
    #
    # v0.4.2-fix39: 试过「末段允许短到 3 小节」的例外，实测**无效** ——
    # BWV846 的 bar33 PAC 落在全曲**最后一个小节**（n=34，末段长度
    # 34-33=1），任何 min_bars > 1 的约束都会排除它。这不是「终止段被
    # 并入前段」，而是终止式本身在乐曲末尾，没有后续内容可分段。
    # 属于正常情况，不放宽。
    reachable = np.nonzero(np.isfinite(dp))[0]
    reachable = reachable[(n - reachable) >= min_bars]
    if reachable.size == 0:
        return np.zeros(n, dtype=np.int32)
    i = int(reachable[np.argmax(dp[reachable])])

    boundaries = np.zeros(n, dtype=np.int32)
    while i > 0:
        boundaries[i] = 1
        i = int(back[i])
        if i < 0:
            break

    return boundaries


def annotate_file(file_id: str, main_store) -> Optional[dict]:
    """标注单个文件的段落结构。

    Returns: sec dict for LMDB, or None.
    """
    # 读 tokens
    raw = main_store.get_raw(file_id, 'tokens')
    if raw is None:
        return None
    # lmdb_store packs tokens as uint32 LE (4 bytes each). Reading them as
    # uint16 doubled the token count and inflated every bar offset by 2x,
    # which corrupted both the Viterbi boundaries and section_token_positions.
    from chopinote_dataset.lmdb_store import _decode_tokens
    tokens = _decode_tokens(raw)
    n_tokens = len(tokens)
    if n_tokens < 50:
        return None

    # Bar 边界
    bar_positions = _find_bar_boundaries(tokens)
    n_bars = len(bar_positions)
    if n_bars < MIN_SECTION_BARS * 2:
        return _single_section(n_bars)

    # 读 cadence (v0.3.4: 从主 LMDB 读取)
    cadences = []
    cad_data = main_store.get_cadence(file_id)
    if cad_data:
        cadences = cad_data.get('cadences', [])

    # 读旧 SSF TonicField + section_boundaries (用于 Tier 3 调性变化）
    import msgpack
    tonic_fields = []
    sec_boundaries = [0]
    raw_ssf = main_store.get_raw(file_id, 'ssf')
    if raw_ssf:
        ssf_data = msgpack.unpackb(raw_ssf)
        tonic_fields = ssf_data.get('tonic_fields', [])
        sec_boundaries = ssf_data.get('section_boundaries', [0])

    # 构建边界信号
    signal = _build_boundary_signal(
        n_bars, bar_positions, tokens, cadences,
        tonic_fields, sec_boundaries)

    # Viterbi 分段
    boundaries = _viterbi_segmentation(signal)

    # 构建输出 — 只存 bar 边界 (紧凑格式，dataset 端展开)
    boundary_indices = [0] + [i for i in range(1, n_bars) if boundaries[i]]
    if len(boundary_indices) < 2:
        return _single_section(n_bars)

    section_attrs = []
    section_token_positions = []

    # W2.1: 段落类型由真实音乐信号推断（旧实现是 `(s % 22) or 14`）。
    section_types = _infer_section_types_for_file(
        tokens, bar_positions, boundary_indices)

    for s in range(len(boundary_indices)):
        bar_start = boundary_indices[s]
        bar_end = boundary_indices[s + 1] if s + 1 < len(boundary_indices) else n_bars
        tok_start = int(bar_positions[bar_start])
        section_token_positions.append(tok_start)
        _stype = (section_types[s] if s < len(section_types) else 14)
        section_attrs.append({
            'bars': bar_end - bar_start,
            'key': 0,
            'type': _stype,
        })

    return {
        'section_bar_boundaries': boundary_indices,
        'section_token_positions': section_token_positions,
        'section_attrs': section_attrs,
    }


def _single_section(n_bars: int) -> dict:
    """整曲只有一个段落时的标注。

    W2.1: 类型不再硬编码 14（section0）。单段曲目没有可比较的段落结构，
    用 ``section0`` 的语义 ID（由 structure_annotator.SECTION_TYPES 单一
    真源给出），并通过同一映射常量引用而非字面量。
    """
    from scripts.structure_annotator import SECTION_TYPES
    return {
        'section_bar_boundaries': [0],
        'section_token_positions': [0],
        'section_attrs': [{
            'bars': n_bars, 'key': 0,
            'type': SECTION_TYPES['section0'],
        }],
    }


def _infer_section_types_for_file(tokens, bar_positions,
                                  boundary_indices) -> list[int]:
    """W2.1: 用真实信号推断每个段落的**语义**类型。

    旧实现写 `'type': (s % 22) or 14` —— 纯按段落序号轮转，与音乐内容
    无关：每首曲子的第 1 段永远是 exposition、第 2 段永远是 development。
    模型因此学不到「段落类型 ↔ 音乐特征」的真实关联。

    这里改用 ``structure_annotator`` 已有的那套推断（奏鸣曲式检测 + 主题
    重复模式 + 回退编号），输入是它自己的小节特征（调性 / 音符密度 /
    反复记号 / 力度），边界用本模块 Viterbi 已经算出的结果。
    """
    from scripts.structure_annotator import (
        SECTION_TYPES, extract_bar_features, infer_section_types)
    try:
        _tk = REMITokenizer()
        token_strs = [_tk.decode_token(int(t)) for t in tokens]
    except Exception:  # noqa: BLE001
        token_strs = [str(t) for t in tokens]
    bars = extract_bar_features(token_strs)
    n_bars = len(bars)
    if n_bars <= 0:
        return []
    # 把边界索引转成 structure_annotator 期望的 bool 数组形式
    flags = np.zeros(n_bars, dtype=np.int32)
    for i in boundary_indices:
        if 0 <= i < n_bars:
            flags[i] = 1
    # infer_section_types 的约定：boundaries[i] 表示第 i 小节开始新段，
    # 且它内部会再补上 0 与 n-1。
    flags[0] = 1
    types = infer_section_types(bars, flags)
    if not types:
        return []
    return [int(t) if int(t) > 0 else int(SECTION_TYPES['section0'])
            for t in types]


# ═══════════════════════════════════════════════════════════════
#  Worker
# ═══════════════════════════════════════════════════════════════

def _worker_init(main_lmdb_path: str):
    global _worker_main
    from chopinote_dataset.lmdb_store import LMDBStore
    LMDBStore._instances.clear()
    _worker_main = LMDBStore.open(main_lmdb_path, readonly=True,
                                  map_size=400 * 1024**3)


def _worker_fn(file_id: str) -> tuple:
    global _worker_main
    try:
        result = annotate_file(file_id, _worker_main)
        return (file_id, result)
    except Exception as e:
        logger.warning(f"Worker error {file_id}: {e}")
        return (file_id, None)


# ═══════════════════════════════════════════════════════════════
#  CLI
# ═══════════════════════════════════════════════════════════════

def cmd_annotate(args):
    main_path = args.lmdb_path
    num_workers = args.num_workers

    with open(args.file_list) as f:
        file_ids = [os.path.splitext(os.path.basename(l.strip()))[0]
                    for l in f if l.strip()]

    total = len(file_ids)
    logger.info(f"文件: {total}, workers: {num_workers}")
    logger.info(f"主 LMDB: {main_path}")

    from chopinote_dataset.lmdb_store import LMDBStore
    import multiprocessing as mp

    t0 = time.time()
    annotated = 0
    sec_count = 0
    stats = Counter()

    if num_workers > 1:
        LMDBStore._instances.clear()
        with mp.Pool(num_workers, initializer=_worker_init,
                     initargs=(main_path,)) as pool:
            # Open main LMDB for writing AFTER pool creation
            write_store = LMDBStore.open(main_path, readonly=False,
                                         map_size=400 * 1024**3)
            write_buf = {}
            write_batch = 5000

            def flush():
                nonlocal sec_count
                if not write_buf:
                    return
                with write_store.env.begin(db=write_store.main_db,
                                           write=True) as txn:
                    for fid, data in write_buf.items():
                        write_store.put_sec(fid, data, txn=txn)
                        sec_count += len(data.get('section_attrs', []))
                write_buf.clear()

            chunksize = max(1, min(200, total // num_workers // 4))
            for fid, result in pool.imap_unordered(
                _worker_fn, file_ids, chunksize=chunksize
            ):
                annotated += 1
                stats['processed'] += 1
                if result is not None:
                    write_buf[fid] = result
                else:
                    stats['skipped'] += 1
                if len(write_buf) >= write_batch:
                    flush()
                if annotated % 100000 == 0 or annotated == total:
                    elapsed = time.time() - t0
                    rate = annotated / elapsed if elapsed > 0 else 0
                    eta = (total - annotated) / rate if rate > 0 else 0
                    logger.info(
                        f"  [{annotated}/{total}] "
                        f"{100*annotated/total:.0f}% "
                        f"({rate:.0f}/s, ETA {eta/60:.1f}min) "
                        f"secs={sec_count}"
                    )
            flush()
            write_store.close()
    else:
        _worker_init(main_path)
        write_store = LMDBStore.open(main_path, readonly=False,
                                     map_size=400 * 1024**3)
        for i, fid in enumerate(file_ids):
            fid, result = _worker_fn(fid)
            annotated += 1
            if result is not None:
                with write_store.env.begin(db=write_store.main_db,
                                           write=True) as txn:
                    write_store.put_sec(fid, result, txn=txn)
                    sec_count += len(result.get('section_attrs', []))
            if (i + 1) % 10000 == 0:
                logger.info(f"  [{i+1}/{total}] {100*(i+1)/total:.0f}%")
        write_store.close()

    elapsed = time.time() - t0
    logger.info(f"完成: {annotated} 文件, {sec_count} 段落, "
               f"耗时 {elapsed/60:.1f}min")


def cmd_check(args):
    from chopinote_dataset.lmdb_store import LMDBStore
    import msgpack

    store = LMDBStore.open(args.lmdb_path, readonly=True,
                           map_size=400 * 1024**3)

    with open(args.file_list) as f:
        file_ids = [os.path.splitext(os.path.basename(l.strip()))[0]
                    for l in f if l.strip()]

    bars_per_sec = []
    secs_per_file = []
    has_sec = 0
    total = len(file_ids)

    for fid in file_ids:
        data = store.get_sec(fid)
        if data and data.get('section_attrs'):
            has_sec += 1
            attrs = data['section_attrs']
            secs_per_file.append(len(attrs))
            for a in attrs:
                bars_per_sec.append(a.get('bars', 0))

    store.close()

    arr_sec = np.array(secs_per_file) if secs_per_file else np.array([0])
    arr_bar = np.array(bars_per_sec) if bars_per_sec else np.array([0])
    logger.info(f"文件: {total}, 有段落: {has_sec} ({100*has_sec/total:.1f}%)")
    logger.info(f"Sections/file: mean={arr_sec.mean():.1f} median={np.median(arr_sec):.0f}")
    logger.info(f"Bars/section: mean={arr_bar.mean():.1f} median={np.median(arr_bar):.0f} "
               f"P10={np.percentile(arr_bar,10):.0f} P90={np.percentile(arr_bar,90):.0f}")


def main():
    parser = argparse.ArgumentParser(description='段落重标注 v2')
    sub = parser.add_subparsers(dest='command', required=True)

    pa = sub.add_parser('annotate', help='执行标注')
    pa.add_argument('--lmdb-path', required=True, help='主 LMDB (读写, 含 cadence)')
    pa.add_argument('--file-list', required=True)
    pa.add_argument('--num-workers', type=int, default=8)

    pc = sub.add_parser('check', help='检查统计')
    pc.add_argument('--lmdb-path', required=True)
    pc.add_argument('--file-list', required=True)

    args = parser.parse_args()
    if args.command == 'annotate':
        cmd_annotate(args)
    elif args.command == 'check':
        cmd_check(args)


if __name__ == '__main__':
    main()

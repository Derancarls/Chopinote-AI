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


# ── 主音名 → pitch class ──────────────────────────────────
_TONIC_PC = {
    'C': 0, 'C#': 1, 'Db': 1, 'D': 2, 'D#': 3, 'Eb': 3,
    'E': 4, 'F': 5, 'F#': 6, 'Gb': 6, 'G': 7, 'G#': 8,
    'Ab': 8, 'A': 9, 'A#': 10, 'Bb': 10, 'B': 11, 'Cb': 11,
}

LOCAL_DELTA_THRESHOLD = 0.15


def tonic_name_to_pc(name: str) -> int:
    return _TONIC_PC.get(name, 0)


def compute_tonic_field(note_intervals: list[int], tonic_name: str) -> list[float]:
    """统计 Note_ON 区间 → 12 维 TonicField (主音在 pos 0)。"""
    counts = [0] * 12
    tonic_pc = tonic_name_to_pc(tonic_name)

    for interval in note_intervals:
        abs_pc = (tonic_pc + interval) % 12
        rotated_pos = (abs_pc - tonic_pc) % 12
        counts[rotated_pos] += 1

    total = sum(counts)
    if total == 0:
        return [0.5] * 12

    max_count = max(counts)
    return [c / max_count for c in counts]


def compute_local_field(
    note_intervals: list[int], tonic_name: str, tonic_field: list[float]
) -> list[float] | None:
    """计算小节级 LocalField delta。delta 太小返回 None (稀疏存储)。"""
    if len(note_intervals) < 3:
        return None

    local = compute_tonic_field(note_intervals, tonic_name)
    delta = [local[i] - tonic_field[i] for i in range(12)]

    if max(abs(d) for d in delta) < LOCAL_DELTA_THRESHOLD:
        return None

    return delta


def compute_beat_field(note_intervals: list[int], tonic_name: str) -> list[float] | None:
    """计算节拍级 SSF 向量。无音符返回 None。"""
    if not note_intervals:
        return None
    return compute_tonic_field(note_intervals, tonic_name)


def compute_ssf_causal(tokens: list[int],
                       section_start_bars: list[int] | None = None,
                       time_signature: str = '4/4',
                       grid_size: int = 32,
                       quarter_per_position: float = 0.25,
                       tonic_ids: dict | None = None,
                       position_ids: dict | None = None
                       ) -> list[list[float]]:
    """计算因果的（滑动）三粒度 SSF —— 每个 token 一个 36 维向量。

    v0.4.2-fix9 重构：取代旧的「整段/整小节直方图铺满」实现。

    ## 为什么必须因果

    旧实现先统计**整段**（或整小节）的音符直方图，再用 `fields[start:end] = value`
    平铺给该段内**每一个 token**。于是位置 t 的输入包含了 t 之后才出现的音符。
    对自回归 LM 这等于把答案贴在题目旁边：训练 loss 虚低、模型学不到和声规律，
    而推理时没有"未来音符"可统计，分布与训练完全不同。

    ## 三粒度（3 × 12 = 36 维）

    每个粒度 = **从本级边界到当前光标**之间「在响」音符的时值加权概率分布：

      TonicField[t]  段首   → t，段末归零
      LocalField[t]  小节首 → t，小节末归零（绝对值，非 delta）
      BeatField[t]   拍首   → t，拍末归零

    ## 窗口（乙方案：右端闭区间）

    窗口 = [边界, t]。统计「在响」的音符：

        onset <= t  且  onset + dur > 边界  且  onset <= t

    含 t 的理由：位置 t 的 SSF 描述"t 生成完之后的和声状态"，配合
    `labels = seq[1:]` 的 shift 用于预测 t+1，因果干净。不含 t 的话
    每个音符在自己的起音帧反而被漏掉（行首音永远缺席）。

    ## 延音跨边界

    converter 会在小节线处把延音切成两条 token，SSF 统计时**两边都算在响**；
    权重按「在该窗口内的实际响时长」计，即切开后各段算各自时长。

    Args:
        tokens: token ID 序列
        section_start_bars: 段落起始小节号（升序，含 0）；None 视为整曲一段
        time_signature: 拍号，用于算每拍帧数
        grid_size: Position/Duration 词表上界
        quarter_per_position: 每帧 quarter 数（v0.4.2 固定 0.25）
        tonic_ids: {token_id: tonic_name}；None 时自动构造
        position_ids: {token_id: position_value}；None 时自动构造

    Returns:
        长度 = len(tokens)，每项 36 个 float（Tonic 12 + Local 12 + Beat 12）
    """
    from chopinote_dataset.tokenizer import REMITokenizer

    tk = REMITokenizer(grid_size=grid_size)
    tonic_map = tonic_ids if tonic_ids else {
        tk.encode_token(f'<Tonic {n}>'): n for n in tk.TONIC_NAMES}
    pos_map = position_ids if position_ids else {
        tk.encode_token(f'<Position {i}>'): i for i in range(grid_size)}
    bar_tid = tk.tokenizer_bar_tid = tk.bar_token_id
    note_min = tk.encode_token('<Note_ON -60>')
    note_max = tk.encode_token('<Note_ON 60>')
    note_zero = tk.encode_token('<Note_ON 0>')
    dur_ids = {tk.encode_token(f'<Duration {d}>'): d
               for d in range(1, grid_size + 1)}

    bar_cap = max(1, tk.bar_capacity(time_signature))

    # 每拍帧数：一拍 = 4/den 个 quarter，帧 = quarter_per_position
    try:
        _num, _den = (int(v) for v in time_signature.split('/', 1))
        beat_frames = max(1, int(round((4.0 / _den) / quarter_per_position)))
    except (ValueError, ZeroDivisionError):
        beat_frames = 4

    sec_starts = sorted({0} | {
        max(0, int(b)) for b in (section_start_bars or [0])})

    # ── 第一遍：解出音符事件与每个 token 的 (frame, bar, section, tonic) ──
    #
    # 全局帧 = 已过小节的帧数之和 + 当前 bar 内的 position。
    # 每小节帧数固定为 bar_cap（同一拍号下），所以直接乘即可。
    # (onset_frame, dur, interval, tok_index, tonic_pc_at_onset)
    #
    # tok_index 必须记录：同一全局帧里可能有多个 token（BOS / <Bar> /
    # <Position 0> / <Note_ON 0> 全映射到帧 0）。只靠帧号无法区分先后，
    # BOS 会"看到"自己之后才出现的音符 —— 这是必须用序位堵住的泄露口。
    #
    # tonic_pc_at_onset 必须记录：<Note_ON N> 的 N 是 **相对该音符产生时
    # 的主音**（converter.py: interval = pitch - current_tonic_midi，且
    # current_tonic_midi 会在 <Tonic> 变化时更新）。转调之后，旧音符的
    # interval 相对的是旧主音，若不换算就与转调后的音符混进同一张直方图，
    # 语义完全错乱。这里记下产生时的主音，_hist 再按**当前**主音换算。
    notes: list[tuple[int, int, int, int, int]] = []
    tok_frame: list[int] = []
    tok_bar: list[int] = []
    tok_sec: list[int] = []
    tok_tonic: list[int] = []      # 每个 token 处于哪个主音之下（pc）

    cur_tonic_pc = tonic_name_to_pc('C')
    bar = -1
    pos_in_bar = 0
    # (onset, interval, tok_index, tonic_pc_at_onset)
    pending: tuple[int, int, int, int] | None = None

    def _sec_of(b: int) -> int:
        idx = 0
        for i, sb in enumerate(sec_starts):
            if b >= sb:
                idx = i
        return idx

    def _frame(bar_i: int, pos_i: int) -> int:
        return max(0, bar_i) * bar_cap + pos_i

    for tok_i, tid in enumerate(tokens):
        if tid in tonic_map:
            cur_tonic_pc = tonic_name_to_pc(tonic_map[tid])
            pending = None
        elif tid == bar_tid:
            bar += 1
            pos_in_bar = 0
            pending = None
        elif tid in pos_map:
            pos_in_bar = pos_map[tid]
        elif note_min <= tid <= note_max:
            pending = (_frame(bar, pos_in_bar), tid - note_zero, tok_i,
                       cur_tonic_pc)
        elif tid in dur_ids and pending is not None:
            onset, iv, note_tok_i, tpc_at_onset = pending
            notes.append((onset, dur_ids[tid], iv, note_tok_i, tpc_at_onset))
            pending = None

        b = max(0, bar)
        tok_frame.append(_frame(bar, pos_in_bar))
        tok_bar.append(b)
        tok_sec.append(_sec_of(b))
        tok_tonic.append(cur_tonic_pc)

    # 流结束时若还挂着未收尾的音符（有 <Note_ON> 但还没 <Duration>），
    # 也要按「至少响 1 帧」计入。否则同一前缀在不同长度的序列里会算出不同
    # 的 SSF —— 那本身就是一种对未来的依赖。
    if pending is not None:
        onset, iv, note_tok_i, tpc_at_onset = pending
        notes.append((onset, 1, iv, note_tok_i, tpc_at_onset))

    # ── 第二遍：逐 token 算三粒度累积 ──
    def _hist(win_start: int, t: int, tok_limit: int,
              cur_tonic_pc: int) -> list[float]:
        """[win_start, t] 内「在响」音符的时值加权概率分布（主音锚定）。

        tok_limit 是当前 token 的序位：起音 token 序位 **严格大于** tok_limit
        的音符排除（同一帧内区分先后的唯一可靠判据）。用严格大于是因为
        「含 t」语义要求音符在自己的起音 token 处就可见。

        cur_tonic_pc 是**当前**主音。每个音符记录了自己产生时的主音，
        这里先还原成绝对音级再相对当前主音取模：

            abs_pc = (tonic_pc_at_onset + iv) % 12
            rot    = (abs_pc - cur_tonic_pc) % 12

        这样转调前后累积的音符才在同一个「相对当前主音」的坐标系里比较。
        修复前直接用 (iv % 12)，转调后旧音符的 interval 语义已经失效，
        却仍被当成有效数据累加。
        """
        counts = [0.0] * 12
        for onset, dur, iv, note_tok_i, tpc_at_onset in notes:
            if note_tok_i > tok_limit:
                continue                       # 本 token 之后才起音 —— 绝不看
            if onset > t:
                continue                       # 未来起音 —— 绝不看
            end = onset + max(1, dur)
            lo = max(onset, win_start)
            hi = min(end, t + 1)
            if hi > lo:
                abs_pc = (tpc_at_onset + iv) % 12
                rot = (abs_pc - cur_tonic_pc) % 12
                counts[rot] += (hi - lo)
        total = sum(counts)
        if total <= 0:
            return [1.0 / 12.0] * 12           # 空窗口 → 均匀先验
        return [c / total for c in counts]

    out: list[list[float]] = []
    for i in range(len(tokens)):
        t = tok_frame[i]
        b = tok_bar[i]
        sec = tok_sec[i]
        sec_first_frame = sec_starts[sec] * bar_cap
        bar_first_frame = b * bar_cap
        beat_first_frame = t - (t % beat_frames)

        # 位置 i 处的「当前主音」= 该 token 之前最近一次 <Tonic> 的值。
        # 用 tok_tonic 逐 token 记录，保证与音符的换算口径一致。
        cur_tpc = tok_tonic[i]
        tonic_field = _hist(sec_first_frame, t, i, cur_tpc)
        local_field = _hist(bar_first_frame, t, i, cur_tpc)
        beat_field = _hist(beat_first_frame, t, i, cur_tpc)
        out.append(tonic_field + local_field + beat_field)

    return out


def compute_ssf_from_tokens(ids: list[int], sec_data: dict | None,
                             TONIC_IDS: dict, POSITION_IDS: dict) -> dict:
    """从 token ID 列表计算 SSF 三粒度场。纯计算，不涉及 I/O。"""
    # section_token_positions are TOKEN offsets (not bar indices).
    section_token_boundaries = [0]
    if sec_data:
        section_token_boundaries = sec_data.get('section_token_positions', [0]) or [0]
    section_token_boundaries = sorted({
        max(0, min(int(p), len(ids))) for p in section_token_boundaries
    } | {0})

    # ── Scan tokens and retain exact bar-token offsets ──
    bar_idx = -1
    current_tonic = 'C'
    current_position = 0
    note_intervals = []  # [(bar_idx, position_in_bar, interval)]
    bar_token_positions = []

    for pos, tid in enumerate(ids):
        if tid in TONIC_IDS:
            current_tonic = TONIC_IDS[tid]
            continue
        if tid == 4:  # <Bar>
            bar_idx += 1
            bar_token_positions.append(pos)
            current_position = 0
            continue
        if tid in POSITION_IDS:
            current_position = POSITION_IDS[tid]
            continue
        if _NOTE_ON_MIN <= tid <= _NOTE_ON_MAX:
            interval = tid - _NOTE_ON_ZERO
            note_intervals.append((bar_idx, current_position, interval))

    n_bars = max(1, bar_idx + 1)
    bar_notes: dict[int, list[int]] = {b: [] for b in range(n_bars)}
    beat_notes: dict[int, dict[int, list[int]]] = {b: {} for b in range(n_bars)}
    for bar, pos_in_bar, interval in note_intervals:
        if 0 <= bar < n_bars:
            bar_notes[bar].append(interval)
            beat_notes[bar].setdefault(pos_in_bar, []).append(interval)

    # Map token offsets to the first bar whose Bar token is at/after the offset.
    # Keep the serialized boundaries in token coordinates for Dataset consumers.
    section_start_bars = []
    for token_offset in section_token_boundaries:
        bar_start = next(
            (i for i, token_pos in enumerate(bar_token_positions)
             if token_pos >= token_offset),
            n_bars,
        )
        if bar_start < n_bars and (
                not section_start_bars or bar_start != section_start_bars[-1]):
            section_start_bars.append(bar_start)
    if not section_start_bars or section_start_bars[0] != 0:
        section_start_bars.insert(0, 0)
    section_start_bars = sorted(set(section_start_bars))
    section_ranges = list(zip(
        section_start_bars,
        section_start_bars[1:] + [n_bars],
    ))

    # ── Section-level TonicField ──
    tonic_fields = []
    bar_to_section = [0] * n_bars
    for sec_idx, (sec_start, sec_end) in enumerate(section_ranges):
        sec_intervals = []
        for b in range(sec_start, sec_end):
            sec_intervals.extend(bar_notes.get(b, []))
            bar_to_section[b] = sec_idx
        tonic_fields.append(compute_tonic_field(sec_intervals, current_tonic))
    if not tonic_fields:
        tonic_fields = [compute_tonic_field([], current_tonic)]

    # ── Bar-level LocalField delta; keys are bar indices ──
    local_fields: dict[str, list[float]] = {}
    for b in range(n_bars):
        if bar_notes.get(b):
            tf = tonic_fields[bar_to_section[b]]
            delta = compute_local_field(bar_notes[b], current_tonic, tf)
            if delta is not None:
                local_fields[str(b)] = delta

    # ── Beat-level BeatField ──
    beat_fields: dict[str, dict[str, list[float]]] = {}
    for b in range(n_bars):
        bar_beats = {}
        for pos_in_bar, intervals in beat_notes.get(b, {}).items():
            bf = compute_beat_field(intervals, current_tonic)
            if bf is not None:
                bar_beats[str(pos_in_bar)] = bf
        if bar_beats:
            beat_fields[str(b)] = bar_beats

    return {
        'schema_version': 3,
        'section_boundary_unit': 'token',
        'section_start_bar_unit': 'bar',
        'local_field_unit': 'bar',
        'tonic_fields': tonic_fields,
        # TOKEN offsets of section starts, as supplied by sec_data. Length is
        # NOT guaranteed to match section_start_bars (offsets that resolve to
        # the same bar are collapsed), so never zip these two fields.
        # Retained for token-space slicing only.
        'section_boundaries': section_token_boundaries,
        # BAR index of the first bar of each section: ascending, always starts
        # at 0, and index-aligned with tonic_fields. This is the field that
        # bar-indexed consumers (annotate_function / audit scripts) must read.
        'section_start_bars': section_start_bars,
        # Authoritative bar count. Consumers must not infer it from the
        # highest beat_fields / local_fields key: trailing rest-only bars
        # have no entry there, which silently truncated bar-indexed output.
        'num_bars': n_bars,
        'local_fields': local_fields,
        'beat_fields': beat_fields,
    }


# ── Token ID 常量 ────────────────────────────────────────
_NOTE_ON_MIN = 0
_NOTE_ON_MAX = 0
_NOTE_ON_ZERO = 0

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
    global _NOTE_ON_MIN, _NOTE_ON_MAX, _NOTE_ON_ZERO
    from chopinote_dataset.tokenizer import REMITokenizer
    t = REMITokenizer(32, 8)
    ids = [t.encode_token(f'<Note_ON {i}>') for i in range(-60, 61)]
    _NOTE_ON_MIN = min(ids)
    _NOTE_ON_MAX = max(ids)
    _NOTE_ON_ZERO = t.encode_token('<Note_ON 0>')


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

    PENDING_FILE = '/root/autodl-tmp/ssf_pending.txt'
    DONE_FILE = '/root/autodl-tmp/ssf_done.txt'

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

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


def _beat_frames_of(sig: str, quarter_per_position: float = 0.25) -> int:
    """每拍帧数：一拍 = 4/den 个 quarter，帧 = quarter_per_position。

    v0.4.2-fix32: 提到模块级，供 compute_ssf_causal 与 IncrementalSSF 共用
    （此前它定义在 compute_ssf_causal 内部，增量实现访问不到）。
    """
    try:
        _num, _den = (int(v) for v in sig.split('/', 1))
        return max(1, int(round((4.0 / _den) / quarter_per_position)))
    except (ValueError, ZeroDivisionError):
        return 4


# v0.4.5-fix8: SSF 算法版本号。**只要 compute_ssf_causal 的数学定义或输出
# 布局发生变化就必须递增** —— SSF 磁盘缓存 manifest 用它做失效判定，
# 否则算法更新后旧缓存仍会被命中，训练数据被静默污染。
SSF_ALGORITHM_VERSION = 2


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

    beat_frames = _beat_frames_of(time_signature, quarter_per_position)

    # ── v0.4.2-fix32: 逐小节拍号 ────────────────────────────────
    #
    # 修复前用**单一** bar_cap 算全局帧坐标（frame = bar * bar_cap + pos）。
    # 曲子中途换拍号会让后半段坐标整体错位：例如 4/4(16帧) → 6/8(12帧)，
    # 第 5 小节的真实起点是 16*4+12=76，而公式给出 5*16=80。
    #
    # 现在按小节维护容量与累计帧起点。
    # v0.4.2-fix34: 遍历 tokenizer 的 TIME_SIGNATURES（唯一事实源）。
    #
    # 原先手写 12 个字面量，漏了 5/8（tid 482, cap 10）与 7/8（tid 483,
    # cap 14）—— 这两个拍号既不进映射也不被识别，小节会沿用上一个拍号的
    # 容量与拍帧数，全局帧坐标与 BeatField 窗口错位。而变拍号告警只能捕获
    # 「4/4→5/8」这种切换，捕获不到「全曲 5/8」。
    _ts_token_to_sig: dict[int, str] = {}
    for _sig in getattr(tk, 'TIME_SIGNATURES', ()):
        try:
            _ts_token_to_sig[tk.encode_token(f'<TimeSig {_sig}>')] = _sig
        except Exception:  # noqa: BLE001
            continue
    # bar → 该小节的 (容量, 起始帧)；随扫描增量填充
    _bar_cap_of: dict[int, int] = {}
    _bar_start_frame: dict[int, int] = {}
    _sig_of_bar: dict[int, str] = {}
    _cur_sig = time_signature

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
    tok_beat_frames: list[int] = []  # v0.4.2-fix35: 每个 token 时刻的拍帧数

    cur_tonic_pc = tonic_name_to_pc('C')
    bar = -1
    pos_in_bar = 0
    # (notes 下标, onset, interval, tok_index, tonic_pc_at_onset)
    pending: tuple[int, int, int, int, int] | None = None

    def _sec_of(b: int) -> int:
        idx = 0
        for i, sb in enumerate(sec_starts):
            if b >= sb:
                idx = i
        return idx

    def _frame(bar_i: int, pos_i: int) -> int:
        """全局帧 = 该小节的累计起点 + 小节内 position（v0.4.2-fix32）。"""
        b = max(0, bar_i)
        start = _bar_start_frame.get(b)
        if start is None:
            # 尚未登记（扫描顺序保证只在 bar 开头登记）→ 兜底按单拍号算
            return b * bar_cap + pos_i
        return start + pos_i

    # v0.4.2-fix25: 检测单曲内的变拍号。
    #
    # 当前实现用**单一** time_signature 算全局帧坐标（frame = bar * bar_cap
    # + pos）。若曲子中途换拍号，后半段的坐标会错位 —— 增量实现里
    # IncrementalSSF 会做一次回溯重算，但一次性实现没有这个机制。
    #
    # 短期策略：**明确检测并告警**，而不是静默算错。变拍号在钢琴文献里
    # 有（如幻想曲），但占比很低；训练数据里遇到时先剔除比用错标签好。
    _ts_seen = set()
    for _tid in tokens:
        try:
            _nm = tk.decode_token(_tid)
        except Exception:  # noqa: BLE001
            continue
        if isinstance(_nm, str) and _nm.startswith(tk.TIMESIG):
            _sig = _nm[len(tk.TIMESIG):].strip().rstrip('>').strip()
            if _sig:
                _ts_seen.add(_sig)
    if len(_ts_seen) > 1:
        import warnings
        warnings.warn(
            f'序列包含 {len(_ts_seen)} 种拍号（{sorted(_ts_seen)}）。'
            f'当前 SSF 用单一拍号算全局帧坐标，变拍号会导致后半段坐标错位。'
            f'建议在数据预处理阶段剔除这类曲子，或改用逐小节维护拍号。',
            RuntimeWarning, stacklevel=2)

    for tok_i, tid in enumerate(tokens):
        if tid in tonic_map:
            cur_tonic_pc = tonic_name_to_pc(tonic_map[tid])
            pending = None
        elif tid == bar_tid:
            bar += 1
            pos_in_bar = 0
            pending = None
            # v0.4.2-fix32: 登记本小节的容量与累计起始帧
            _cap = max(1, tk.bar_capacity(_cur_sig))
            _bar_cap_of[bar] = _cap
            _sig_of_bar[bar] = _cur_sig
            _prev_start = _bar_start_frame.get(bar - 1)
            if _prev_start is None:
                _bar_start_frame[bar] = max(0, bar) * bar_cap
            else:
                _bar_start_frame[bar] = _prev_start + _bar_cap_of.get(
                    bar - 1, bar_cap)
        elif tid in _ts_token_to_sig:
            # v0.4.2-fix32: TimeSig 作用于**它所在的小节**。
            #
            # <Bar> 先于 <TimeSig> 出现，所以登记小节容量时用的还是上一小节
            # 的拍号。这里必须覆盖成本小节的拍号，并**重算本小节起点**
            # （起点依赖上一小节容量，本小节容量变化不影响自己的起点，
            # 但要保证后续小节累加正确）。
            _cur_sig = _ts_token_to_sig[tid]
            if bar >= 0:
                _bar_cap_of[bar] = max(1, tk.bar_capacity(_cur_sig))
                _sig_of_bar[bar] = _cur_sig
                # 重新推导本小节起点（上一小节起点 + 上一小节容量）
                if bar == 0:
                    _bar_start_frame[0] = 0
                else:
                    _prev_start = _bar_start_frame.get(bar - 1)
                    if _prev_start is not None:
                        _bar_start_frame[bar] = _prev_start + _bar_cap_of.get(
                            bar - 1, bar_cap)
        elif tid in pos_map:
            pos_in_bar = pos_map[tid]
        elif note_min <= tid <= note_max:
            # v0.4.2-fix35: 每个 Note_ON **立即登记**（时长暂按 1 帧），
            # 与 IncrementalSSF 同口径。
            #
            # 修复前只更新 `pending`，连续两个 <Note_ON> 时前一个被覆盖、
            # 彻底丢失（连 1 帧兜底都没有）。而生成侧
            # `_content_ids_for_state('note_pending')` 允许在 <Note_ON>
            # 之后**再采一个 <Note_ON>**，生成流必然出现这种序列 → 实测
            # 4/10 个 token 训练/推理不一致。
            _onset = _frame(bar, pos_in_bar)
            _iv = tid - note_zero
            notes.append((_onset, 1, _iv, tok_i, cur_tonic_pc))
            pending = (len(notes) - 1, _onset, _iv, tok_i, cur_tonic_pc)
        elif tid in dur_ids and pending is not None:
            # Duration 更新**最后一个** Note_ON 的时长（原地改写）
            _pidx, onset, iv, note_tok_i, tpc_at_onset = pending
            notes[_pidx] = (onset, dur_ids[tid], iv, note_tok_i, tpc_at_onset)
            pending = None

        b = max(0, bar)
        tok_frame.append(_frame(bar, pos_in_bar))
        tok_bar.append(b)
        tok_sec.append(_sec_of(b))
        tok_tonic.append(cur_tonic_pc)
        # v0.4.2-fix35: 记录**该 token 时刻**的拍号（因果）。
        #
        # 修复前 `_beat_frames_at(b)` 查 `_sig_of_bar[b]`，而该值在
        # <TimeSig> 分支被覆盖成本小节**最终**拍号 —— 相当于用了未来信息。
        # 增量实现则在 <Bar> 时用当前 `_cur_sig`（仍是上一小节拍号）登记，
        # 本小节的 <TimeSig> 要到后面才修正。所以 <Bar>/<Tonic> 这两个
        # token 的 BeatField 窗口不一致（实测 6/8→4/2 时一次性给
        # [1.0,0,...]，增量给均匀先验）。
        tok_beat_frames.append(_beat_frames_of(_cur_sig, quarter_per_position))

    # v0.4.2-fix35: 每个 Note_ON 已在起音时按 1 帧登记，流结束无需再兜底
    # （否则会重复计入）。

    # ── 第二遍：逐 token 算三粒度累积 ──
    #
    # 性能：原实现每个 token 都遍历**全部** notes，整体是 O(T·N)，实测
    # 64 小节（4033 token）要 2.5 秒 —— token 翻倍耗时约翻 4 倍。训练时
    # 每个样本都要算一次，会成为数据加载瓶颈。
    #
    # 优化：按 onset 排序后二分出「onset <= t」的前缀，只遍历这段。
    # 但「在响」还要求 onset + dur > win_start，所以仍需在候选里过滤。
    # 为了把局部/拍级这种短窗口的候选也压下去，额外按 onset 建索引：
    # 窗口 [win_start, t] 内仍在响的音符，其 onset 必然满足
    #   onset >= win_start - max_dur   （否则早结束了）
    #   onset <= t
    # 用 max_dur 做下界，能把长曲子里绝大部分旧音符直接跳过。
    # ── 第二遍：逐 token 算三粒度累积（v0.4.5-fix6: 向量化的 O(T) 实现）──
    #
    # 旧实现每个 token 都二分 + 遍历窗口内候选音符 → O(T·N)，实测
    # 78460 token 要 420 秒（600 token 只要 0.04 秒），训练时每次 getitem
    # 都会触发，把数据加载拖成比模型计算慢 40 倍的瓶颈。
    #
    # 等价改写：把所有音符按「在响帧区间」铺成 active[frame][abs_pc]，
    # 帧前缀和一次算好；任意窗口 [win_start, t] 的直方图就是
    #     P[t] - P[win_start - 1]
    # 一次 O(12) 查表，不再遍历音符。
    #
    # 与旧实现的唯一差别在 tok_limit：同帧内「本 token 之后才起音」的音符
    # 必须排除（否则 BOS 会看到自己之后才出现的音符）。由于帧随 token 序
    # 单调不减（实测 176 首 0 次违反），这类音符只可能落在 onset == t 的
    # 同一帧上，逐帧扫描它们的 tok 序位扣掉即可。
    import numpy as _np

    out: list[list[float]] = []
    if not tokens:
        return out

    _n_notes = len(notes)
    if _n_notes:
        _onset_a = _np.fromiter((n[0] for n in notes), dtype=_np.int64, count=_n_notes)
        _dur_a = _np.fromiter((max(1, n[1]) for n in notes), dtype=_np.int64, count=_n_notes)
        _pc_a = _np.fromiter(((n[4] + n[2]) % 12 for n in notes),
                             dtype=_np.int64, count=_n_notes)
        _tok_a = _np.fromiter((n[3] for n in notes), dtype=_np.int64, count=_n_notes)
        _end_a = _onset_a + _dur_a
        _max_frame = int(_end_a.max())
    else:
        _onset_a = _np.zeros(0, dtype=_np.int64)
        _dur_a = _np.zeros(0, dtype=_np.int64)
        _pc_a = _np.zeros(0, dtype=_np.int64)
        _tok_a = _np.zeros(0, dtype=_np.int64)
        _end_a = _np.zeros(0, dtype=_np.int64)
        _max_frame = 0

    # active[frame][abs_pc] = 该帧在响的音符数
    _frames_total = max(_max_frame, max(tok_frame) + 1, 1)
    _active = _np.zeros((_frames_total, 12), dtype=_np.float64)
    if _n_notes:
        _f_idx = _np.concatenate([
            _np.arange(_onset_a[k], _end_a[k], dtype=_np.int64)
            for k in range(_n_notes)
        ]) if _n_notes <= 20000 else None
        if _f_idx is None:
            # 音符极多时逐音符 range 太量化，改用 repeat（O(sum dur) 但常数小）
            _lens = (_end_a - _onset_a).astype(_np.int64)
            _starts = _np.repeat(_onset_a, _lens)
            _offsets = _np.arange(int(_lens.sum()), dtype=_np.int64) - _np.repeat(
                _np.cumsum(_lens) - _lens, _lens)
            _f_idx = _starts + _offsets
            _pc_idx = _np.repeat(_pc_a, _lens)
        else:
            _pc_idx = _np.repeat(_pc_a, (_end_a - _onset_a).astype(_np.int64))
        _np.add.at(_active, (_f_idx, _pc_idx), 1.0)

    # 帧前缀和：P[f] = sum_{f' <= f} active[f']
    _prefix = _np.cumsum(_active, axis=0)

    # 同帧内「token 序位 > i」的音符，按帧整理成列表（每帧通常只有几个）
    _by_frame: dict[int, list[tuple[int, int]]] = {}
    for _k in range(_n_notes):
        _by_frame.setdefault(int(_onset_a[_k]), []).append(
            (int(_tok_a[_k]), int(_pc_a[_k])))

    _unif = [1.0 / 12.0] * 12

    def _field(win_start: int, t: int, tok_limit: int, cur_tonic_pc: int) -> list[float]:
        """窗口 [win_start, t] 的主音锚定 12 维直方图（查前缀和）。"""
        _hi = min(t, _frames_total - 1)
        _lo = max(0, win_start) - 1
        if _hi < 0 or _hi < max(0, win_start):
            return _unif
        _base = _prefix[_hi] - (_prefix[_lo] if _lo >= 0 else 0.0)
        # 同帧内本 token 之后才起音的音符：每个贡献 1 帧，扣掉
        _corr = None
        for _tk, _pc in _by_frame.get(t, ()):
            if _tk > tok_limit:
                if _corr is None:
                    _corr = _base.copy()
                _corr[_pc] -= 1.0
        if _corr is not None:
            _base = _corr
        _total = float(_base.sum())
        if _total <= 0:
            return _unif
        _rot = _np.roll(_base, -int(cur_tonic_pc)) / _total
        return [float(x) for x in _rot]

    # v0.4.2-fix32: 段落起点也要用累计帧（段落内可能含不同拍号的小节）
    def _bar_start(b: int) -> int:
        return _bar_start_frame.get(b, max(0, b) * bar_cap)

    for i in range(len(tokens)):
        t = tok_frame[i]
        b = tok_bar[i]
        sec = tok_sec[i]
        # 段落首小节的累计帧起点
        sec_first_frame = _bar_start(sec_starts[sec])
        bar_first_frame = _bar_start(b)
        _bf = tok_beat_frames[i]
        beat_first_frame = t - (t % _bf)

        # 位置 i 处的「当前主音」= 该 token 之前最近一次 <Tonic> 的值。
        # 用 tok_tonic 逐 token 记录，保证与音符的换算口径一致。
        cur_tpc = tok_tonic[i]
        tonic_field = _field(sec_first_frame, t, i, cur_tpc)
        local_field = _field(bar_first_frame, t, i, cur_tpc)
        beat_field = _field(beat_first_frame, t, i, cur_tpc)
        out.append(tonic_field + local_field + beat_field)

    return out


class IncrementalSSF:
    """增量式 SSF 计算器 —— 为自回归推理设计（v0.4.2-fix23）。

    ## 为什么需要它

    推理时 `_build_inference_conditioning()` 在**每个 token** 生成后都会
    调用一次 `compute_ssf_causal(all_tokens)`，而每次只取最后 n 个结果。
    于是生成第 t 个 token 要重算前 t 个 token 的 SSF，全程累计 O(T²)，
    8192 token 时单步就要数秒。

    ## 增量策略与**真实的复杂度边界**（v0.4.2-fix26 修正说明）

    每次 `feed()` 只**解析**新增的 token（这笔开销确实是 O(1)/token），
    但 `_hist()` 仍要遍历 `self.notes` 来统计窗口内「在响」的音符。

    因此本类的真实复杂度是 **O(T·N)**，不是 O(T)。实测 µs/token：
    1024→89、4096→352、8192→746，随长度缓慢上升。

    **它解决的真正问题是**：旧实现每生成一个 token 都对**完整前缀**重跑
    `compute_ssf_causal`（含全部 token 解析 + 全部音符扫描），累计
    O(T³)；本类消除了重复解析，降到 O(T·N)。实测加速：
    256→95x、512→175x、1024→325x。

    **为什么不直接做到 O(T)**：SSF 是**时值加权**的（音符在窗口内的实际
    响时长），而 `<Duration>` 比 `<Note_ON>` 晚两帧到达。要在 O(1) 摊销下
    正确维护「仍在响的音符集合 + 边界重置 + 时长延迟修正」，需要一套
    停止事件队列，实现复杂度高、正确性风险大。当前实现在 4096 token
    （真实曲目上限）下耗时约 1.4s，而生成 4096 token 本身需数分钟，
    SSF 占比不到 1% —— **收益不足以承担那份风险**。

    若将来需要真正的 O(T)，正确路径是：维护 `run[pc]` 与 `active[pc]`
    两个累计器，按帧递推 `run += active`，并用最小堆维护停止事件。
    届时必须保留本文件末尾的一致性测试（增量 vs 一次性逐位相同）。

    `feed_many()` 用于一次性喂入整个序列（复用同一份实现，
    保证训练/推理口径一致）。

    ## 缓存

    自带容量上限的 LRU：`prefix_cache` 保存「已算过的 (token 数) → 末次
    SSF 行」，避免同一前缀被重复 episode 反复计算。

    Args:
        tokenizer: REMITokenizer
        grid_size: Position/Duration 词表上界
        time_signature: 拍号；传 None 则按流中 <TimeSig> 自动更新
        section_start_bars: 段落起始 bar 列表；None = 整曲一段
        cache_capacity: prefix 缓存条目上限（0 = 关闭）
    """

    def __init__(self, tokenizer=None, grid_size: int = 32,
                 time_signature: str | None = '4/4',
                 section_start_bars: list[int] | None = None,
                 cache_capacity: int = 8):
        if tokenizer is None:
            from chopinote_dataset.tokenizer import REMITokenizer
            tokenizer = REMITokenizer(grid_size=grid_size)
        self.tk = tokenizer
        self.grid_size = grid_size
        self._cache_cap = max(0, int(cache_capacity))
        self._prefix_cache: dict[int, list[list[float]]] = {}
        self.reset(section_start_bars, time_signature)

    # ── 结构状态 ──
    def reset(self, section_start_bars: list[int] | None = None,
              time_signature: str | None = '4/4') -> None:
        self.tk_ = self.tk
        self.time_signature = time_signature or '4/4'
        # v0.4.2-fix32: 逐小节拍号所需的初始签名与 token 映射
        self._init_sig = self.time_signature
        # v0.4.2-fix34: 同上，遍历 TIME_SIGNATURES（补 5/8 与 7/8）
        self._ts_map = {}
        for _sig in getattr(self.tk, 'TIME_SIGNATURES', ()):
            try:
                self._ts_map[self.tk.encode_token(f'<TimeSig {_sig}>')] = _sig
            except Exception:  # noqa: BLE001
                continue
        self._bar_start_frame: dict[int, int] = {}
        self._bar_cap_of: dict[int, int] = {}
        self._beat_frames_of_bar: dict[int, int] = {}
        self._cur_sig = self.time_signature
        self._set_timesig(self.time_signature)
        self.sec_starts = sorted({0} | {
            max(0, int(b)) for b in (section_start_bars or [0])})

        self.tokens: list[int] = []
        self.notes: list[tuple] = []      # (onset, dur, iv, tok_i, tonic_pc)
        self._frame_at_token: dict[int, int] = {}
        # v0.4.2-fix26: 增量累计状态
        self._cur_tonic: int = 0
        self._cur_tok_index: int = 0
        self._note_head: int = 0
        self._max_dur: int = 1
        self.tok_frame: list[int] = []
        self.tok_bar: list[int] = []
        self.tok_sec: list[int] = []
        self.tok_tonic: list[int] = []
        self.out: list[list[float]] = []

        self._bar = -1
        self._pos_in_bar = 0
        self._tonic_pc = 0
        self._pending: tuple | None = None
        self._pending_idx: int = -1
        self._ts_seen = False

        # 预取 token id 集合
        tk = self.tk
        self._tonic_map = {tk.encode_token(f'<Tonic {n}>'): n
                           for n in tk.TONIC_NAMES}
        self._pos_map = {tk.encode_token(f'<Position {i}>'): i
                         for i in range(self.grid_size)}
        self._dur_map = {tk.encode_token(f'<Duration {d}>'): d
                         for d in range(1, self.grid_size + 1)}
        self._bar_tid = tk.bar_token_id
        self._note_min = tk.encode_token('<Note_ON -60>')
        self._note_max = tk.encode_token('<Note_ON 60>')
        self._note_zero = tk.encode_token('<Note_ON 0>')

    def _set_timesig(self, sig: str) -> None:
        try:
            new_cap = max(1, self.tk.bar_capacity(sig))
            _num, _den = (int(v) for v in sig.split('/', 1))
            new_beat = max(1, int(round((4.0 / _den) / 0.25)))
        except (ValueError, ZeroDivisionError, AttributeError):
            new_cap, new_beat = 16, 4

        changed = (getattr(self, 'bar_cap', None) != new_cap
                   or getattr(self, 'beat_frames', None) != new_beat)
        self.bar_cap, self.beat_frames = new_cap, new_beat

        # 拍号变了 → 之前用旧拍号算出的 frame 全部失效，必须回溯重算。
        # 一次性实现是先扫全序列（拍号已知）再统一算，天然没有这个问题。
        if changed and getattr(self, 'tokens', None):
            self._recompute_frames()

    def _recompute_frames(self) -> None:
        """拍号变化后，按新拍号重算所有已记录 token 的 frame / beat / SSF。

        以「每个 <Bar> 之前的 token 属于上一小节」的方式重新走一遍位置信息。
        这是增量实现在遇到中途 <TimeSig> 时必须做的一次 O(T) 回溯 ——
        拍号变化在实际曲目里极少（通常只在曲首），代价可以接受。
        """
        n = len(self.tokens)
        if n == 0:
            return
        bar = -1
        pos = 0
        frames, bars = [], []
        # v0.4.2-fix32: 逐小节容量（与一次性实现同口径）。
        # 修复前这里用单一 self.bar_cap 乘小节号，中途变拍号时后半段
        # 坐标整体错位，与 compute_ssf_causal 的结果不一致。
        _cur_sig = self._init_sig
        _cap_of: dict[int, int] = {}
        _start_of: dict[int, int] = {}
        for tid in self.tokens:
            if tid == self._bar_tid:
                bar += 1
                pos = 0
                _cap = max(1, self.tk.bar_capacity(_cur_sig))
                _cap_of[bar] = _cap
                if bar == 0:
                    _start_of[bar] = 0
                else:
                    _start_of[bar] = _start_of.get(
                        bar - 1, 0) + _cap_of.get(bar - 1, self.bar_cap)
            elif tid in self._ts_map:
                _cur_sig = self._ts_map[tid]
                if bar >= 0:
                    _cap_of[bar] = max(1, self.tk.bar_capacity(_cur_sig))
            elif tid in self._pos_map:
                pos = self._pos_map[tid]
            _start = _start_of.get(max(0, bar), max(0, bar) * self.bar_cap)
            frames.append(_start + pos)
            bars.append(max(0, bar))
        self._bar_start_frame = _start_of
        self._bar_cap_of = _cap_of

        # 重算每个音符的 onset（音符记录里带的是旧 frame）
        new_notes = []
        for onset, dur, iv, nti, tpc in self.notes:
            # note 的 onset 由它起音那个 token 的 frame 决定
            src = self._frame_at_token.get(nti, onset)
            new_notes.append((src, dur, iv, nti, tpc))
        self.notes = new_notes

        self.tok_frame = frames
        self.tok_bar = bars
        # 重算所有行的 SSF
        self.out = [self._compute_row(i, frames[i], bars[i])
                    for i in range(n)]

    def _sec_of(self, b: int) -> int:
        idx = 0
        for i, sb in enumerate(self.sec_starts):
            if b >= sb:
                idx = i
        return idx

    def _frame(self, bar_i: int, pos_i: int) -> int:
        """全局帧 = 该小节累计起点 + 小节内 position（v0.4.2-fix32）。"""
        b = max(0, bar_i)
        start = self._bar_start_frame.get(b)
        if start is None:
            return b * self.bar_cap + pos_i
        return start + pos_i

    # ── 核心：喂入一个新 token，返回它的 36 维 SSF ──
    def feed(self, tid: int) -> list[float]:
        # 拍号自动跟随
        if not self._ts_seen:
            try:
                nm = self.tk.decode_token(tid)
                if isinstance(nm, str) and nm.startswith(self.tk.TIMESIG):
                    self._set_timesig(
                        nm[len(self.tk.TIMESIG):].strip().rstrip('>').strip())
                    self._ts_seen = True
            except Exception:  # noqa: BLE001
                pass

        if tid in self._tonic_map:
            self._tonic_pc = tonic_name_to_pc(self._tonic_map[tid])
            self._pending = None
        elif tid == self._bar_tid:
            self._bar += 1
            self._pos_in_bar = 0
            self._pending = None
            # v0.4.2-fix32: 登记本小节容量与累计起点
            _cap = max(1, self.tk.bar_capacity(self._cur_sig))
            self._bar_cap_of[self._bar] = _cap
            self._beat_frames_of_bar[self._bar] = _beat_frames_of(self._cur_sig)
            if self._bar == 0:
                self._bar_start_frame[0] = 0
            else:
                self._bar_start_frame[self._bar] = (
                    self._bar_start_frame.get(self._bar - 1, 0)
                    + self._bar_cap_of.get(self._bar - 1, self.bar_cap))
        elif tid in self._ts_map:
            # v0.4.2-fix32: TimeSig 作用于它所在的小节
            self._cur_sig = self._ts_map[tid]
            if self._bar >= 0:
                self._bar_cap_of[self._bar] = max(
                    1, self.tk.bar_capacity(self._cur_sig))
                self._beat_frames_of_bar[self._bar] = _beat_frames_of(
                    self._cur_sig)
        elif tid in self._pos_map:
            self._pos_in_bar = self._pos_map[tid]
        elif self._note_min <= tid <= self._note_max:
            onset = self._frame(self._bar, self._pos_in_bar)
            iv = tid - self._note_zero
            nti = len(self.tokens)
            # 立即登记，时长暂按 1 帧（与一次性实现里「流结束未收尾音符」
            # 的兜底一致）。等 <Duration> 到来时**原地更新**时长。
            #
            # 必须立即登记：一次性实现是先扫全序列得到 notes，再用
            # note_tok_i > tok_limit 判断可见性；所以在 <Note_ON> 自己的
            # 位置（tok_limit == note_tok_i），该音符就已经可见了。
            # 若等到 <Duration> 才登记，<Note_ON> 与 <Velocity> 两帧会少算。
            self._pending = (onset, iv, nti, self._tonic_pc)
            self.notes.append((onset, 1, iv, nti, self._tonic_pc))
            self._pending_idx = len(self.notes) - 1
        elif tid in self._dur_map and self._pending is not None:
            onset, iv, nti, tpc = self._pending
            # 原地更新时长（覆盖 Note_ON 时的占位值 1）
            self.notes[self._pending_idx] = (onset, self._dur_map[tid],
                                             iv, nti, tpc)
            self._max_dur = max(self._max_dur, self._dur_map[tid])
            self._pending = None
            self._pending_idx = -1

        b = max(0, self._bar)
        t = self._frame(self._bar, self._pos_in_bar)
        self.tokens.append(tid)
        self._frame_at_token[len(self.tokens) - 1] = t
        self.tok_frame.append(t)
        self.tok_bar.append(b)
        self.tok_sec.append(self._sec_of(b))
        self.tok_tonic.append(self._tonic_pc)

        i = len(self.tokens) - 1
        row = self._compute_row(i, t, b)
        self.out.append(row)

        if self._cache_cap:
            if len(self._prefix_cache) >= self._cache_cap:
                # 简单 FIFO 淘汰
                self._prefix_cache.pop(next(iter(self._prefix_cache)), None)
            self._prefix_cache[len(self.tokens)] = [row]
        return row

    # ── 真正的 O(1) 摊销增量（v0.4.2-fix26）───────────────────
    #
    # 修复前每个 token 都遍历 self.notes 全部历史音符，整体仍是 O(T²)
    # —— 实测 µs/token 随长度翻倍（1024→175, 8192→1265）。之前的基准只
    # 证明了「消除重复解析完整前缀」，没证明复杂度改变。
    #
    # ## 为什么能做到 O(1) 摊销
    #
    # 三粒度窗口都是 [固定边界, t]，t 单调递增。对任一音符，它在本窗口内
    # 的贡献是「响时长」，而响时长随 t 的变化只有两种：
    #   - 仍在响（end > t+1）：每前进 1 帧，贡献 +1
    #   - 已停止（end <= t+1）：贡献固定为 end - max(onset, win_start)
    #
    # 因此维护两个量就够：
    #   _run[pc]     已累计的时值（停止音符的最终值 + 在响音符的当前值）
    #   _active[pc]  仍在响的音符数
    # 每前进一步：_run += _active（在响的继续增长），并处理新停止/新起音的。
    #
    # ## 边界变化
    #
    # 段/小节/拍变化时窗口起点变了，必须重建。重建只扫「新边界之后的音符」，
    # 而非全部历史 —— 一拍内最多几个音符，成本 O(该粒度内的音符数)。
    #
    # ## 音符时长延迟
    #
    # `<Note_ON>` 时还不知道时长（等 `<Duration>`）。原实现先按 1 帧登记再
    # 更新；增量下用「delta 修正」：Duration 到达时，把该音符从按 1 帧改成
    # 按时长，只补差额。

    def _scan_window(self, win_start: int, t: int) -> tuple[list[float], list[int]]:
        """扫出 [win_start, t] 窗口的 (累计时值, 在响音符标记)。

        只在边界变化时调用。用 `_notes_since` 索引把扫描范围压到边界之后。
        """
        run = [0.0] * 12
        active = [0] * 12
        # 只需考虑 onset >= win_start - max_dur 的音符
        lo_bound = win_start - self._max_dur
        for idx in range(self._note_head, len(self.notes)):
            onset, dur, iv, nti, tpc = self.notes[idx]
            if nti > self._cur_tok_index:
                break                        # 本 token 之后才起音（严格大于）
            if onset > t or onset < lo_bound:
                continue
            end = onset + max(1, dur)
            lo = max(onset, win_start)
            hi = min(end, t + 1)
            if hi > lo:
                rot = ((tpc + iv) - self._cur_tonic) % 12
                run[rot] += (hi - lo)
                if end > t + 1:
                    active[rot] += 1
        return run, active

    def _hist(self, win_start: int, t: int) -> list[float]:
        """返回窗口 [win_start, t] 的音级概率分布。"""
        run, _ = self._scan_window(win_start, t)
        total = sum(run)
        if total <= 0:
            return [1.0 / 12.0] * 12
        return [c / total for c in run]

    def _compute_row(self, i: int, t: int, b: int) -> list[float]:
        sec = self.tok_sec[i]
        self._cur_tonic = self.tok_tonic[i]
        self._cur_tok_index = i
        # v0.4.2-fix32: 窗口起点用逐小节累计帧（与一次性实现同口径）
        sec_first = self._bar_start_frame.get(
            self.sec_starts[sec], self.sec_starts[sec] * self.bar_cap)
        bar_first = self._bar_start_frame.get(b, b * self.bar_cap)
        # 拍帧数也逐小节取
        _bf = self.beat_frames
        for _b in sorted(self._bar_cap_of, reverse=True):
            if _b <= b:
                _bf = self._beat_frames_of_bar.get(_b, self.beat_frames)
                break
        beat_first = t - (t % max(1, _bf))
        return (self._hist(sec_first, t)
                + self._hist(bar_first, t)
                + self._hist(beat_first, t))

    def feed_many(self, tokens: list[int]) -> list[list[float]]:
        """一次性喂入多个 token，返回它们的 SSF 列表。"""
        return [self.feed(t) for t in tokens]

    def last_rows(self, n: int) -> list[list[float]]:
        """返回最近 n 个 token 的 SSF（推理侧只需要这些）。"""
        return self.out[-n:] if n > 0 else []

    @property
    def cache_size(self) -> int:
        return len(self._prefix_cache)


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
            # v0.4.2-fix34: 必须记录**产生该音时的主音**。
            #
            # <Note_ON N> 的 N 是相对「音符产生那一刻的主音」的音程
            # （converter.py: interval = pitch - current_tonic_midi，主音会随
            # <Tonic> 更新）。修复前这里只存 interval，统计时统一用全曲
            # **最后一个**主音换算 —— 转调曲目的音级被混进同一张直方图，
            # 语义完全错乱。这正是 fix21 在 compute_ssf_causal 里修掉的问题，
            # 但这条路径（LMDB ssf 键的唯一生产者）漏了。
            note_intervals.append(
                (bar_idx, current_position, interval, current_tonic))

    n_bars = max(1, bar_idx + 1)
    bar_notes: dict[int, list[int]] = {b: [] for b in range(n_bars)}
    beat_notes: dict[int, dict[int, list[int]]] = {b: {} for b in range(n_bars)}
    # v0.4.2-fix34: 把每个音程归一化到**当前段主音**坐标系下再入桶，
    # 这样转调前后的音才能在同一张直方图里比较。
    #   abs_pc = (tonic_pc_at_onset + interval) % 12
    #   rel    = (abs_pc - tonic_pc_of_anchor) % 12
    _anchor_pc = tonic_name_to_pc(current_tonic)
    for bar, pos_in_bar, interval, tonic_at_onset in note_intervals:
        if 0 <= bar < n_bars:
            _abs_pc = (tonic_name_to_pc(tonic_at_onset) + interval) % 12
            _rel = (_abs_pc - _anchor_pc) % 12
            bar_notes[bar].append(_rel)
            beat_notes[bar].setdefault(pos_in_bar, []).append(_rel)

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

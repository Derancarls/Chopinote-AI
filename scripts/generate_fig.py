#!/usr/bin/env python3
"""
Figuration 标注脚本 — v0.3.3 LMDB 版。
从 LMDB 读 token 数据，按 Voice 拆分 4-bar 窗口分类织体模式，
写回 LMDB (fig 数据类型)。

织体类型 (11 种):
  0=none, 1=block, 2=alberti, 3=arpeggio, 4=stride,
  5=octave_tremolo, 6=walking_bass, 7=countermelody, 8=pedal,
  9=waltz, 10=broken_octave, 11=tremolo

输出格式 (LMDB key: v6:<file_id>:fig):
  {
    "version": 1,
    "bar_figs": {"<bar>": {"<voice>": <fig_type>, ...}, ...}
  }

用法:
  python scripts/generate_fig.py annotate \
      --lmdb-path /root/autodl-tmp/data/processed/lmdb/chopinote_v0.3.4.lmdb \
      --num-workers 16
"""
import gc, os, sys, json, argparse, time, multiprocessing as mp
from collections import Counter
from pathlib import Path

# scripts/ 不是包；从仓库根或任意 CWD 直接运行脚本时，仓库根必须可 import。
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

FIG_NONE = 0
FIG_BLOCK = 1
FIG_ALBERTI = 2
FIG_ARPEGGIO = 3
FIG_STRIDE = 4
FIG_OCTAVE_TREMOLO = 5
FIG_WALKING_BASS = 6
FIG_COUNTERMELODY = 7
FIG_PEDAL = 8
FIG_WALTZ = 9
FIG_BROKEN_OCTAVE = 10
FIG_TREMOLO = 11

FIG_IDX_TO_NAME = {
    1: 'block', 2: 'alberti', 3: 'arpeggio', 4: 'stride',
    5: 'octave_tremolo', 6: 'walking_bass', 7: 'countermelody', 8: 'pedal',
    9: 'waltz', 10: 'broken_octave', 11: 'tremolo',
}

WINDOW_BARS = 4

# 全局常量，fork 前初始化
_VOICE_IDS = None
_BAR_ID = 4
_POS_MIN = _POS_MAX = -1
_NOTE_ON_MIN = _NOTE_ON_MAX = _NOTE_ON_ZERO = 0
# v0.4.2-fix38: 拍号 token → 拍号字符串，供强拍判定用
_TIMESIG_IDS: dict[int, str] = {}


def _init_constants():
    global _VOICE_IDS, _BAR_ID, _POS_MIN, _POS_MAX
    global _NOTE_ON_MIN, _NOTE_ON_MAX, _NOTE_ON_ZERO
    global _TIMESIG_IDS
    from chopinote_dataset.tokenizer import REMITokenizer
    t = REMITokenizer(32, 8)
    _VOICE_IDS = {t.encode_token(f'<Voice {v}>'): v for v in range(len(t.VOICE_NAMES))}
    _BAR_ID = t.bar_token_id
    note_ids = [t.encode_token(f'<Note_ON {i}>') for i in range(-60, 61)]
    _NOTE_ON_MIN = min(note_ids)
    _NOTE_ON_MAX = max(note_ids)
    _NOTE_ON_ZERO = t.encode_token('<Note_ON 0>')
    pos_ids = [t.encode_token(f'<Position {i}>') for i in range(t.grid_size)]
    _POS_MIN = min(pos_ids)
    _POS_MAX = max(pos_ids)
    _TIMESIG_IDS = {}
    for sig in getattr(t, 'TIME_SIGNATURES', ()):
        try:
            _TIMESIG_IDS[t.encode_token(f'<TimeSig {sig}>')] = sig
        except Exception:  # noqa: BLE001
            continue


def beat_frames_of(timesig: str) -> int:
    """每拍占多少个 position 帧（v0.4.2-fix38）。

    grid 是固定十六分音符：一个 quarter = 4 帧，所以每拍 = 16/den 帧。

        4/4 → 4 帧（拍位置 0,4,8,12）
        3/4 → 4 帧（拍位置 0,4,8）
        6/8 → 2 帧（拍位置 0,2,4,6,8,10）
        4/2 → 8 帧（拍位置 0,8,16,24）

    原先硬编码 `pos % 4 == 0` 判强拍，只在四分音符拍（4/4、3/4、2/4、
    5/4、6/4）下正确。6/8 的拍位置是 0,2,4,6,8,10，`%4` 会把 pos 4、8
    误当强拍 —— 实测 clara_opus17_mv3（6/8）的低音在 pos 0/4/8 间跳
    19 半音，被误判为 stride，实际是 6/8 的「低音-和弦-和弦」伴奏型。
    """
    try:
        den = int(str(timesig).split('/')[1])
    except (IndexError, ValueError):
        return 4
    return max(1, 16 // den) if den else 4


def classify_window(bar_notes_list: list[list[tuple[int, int]]],
                    beat_frames: int = 4) -> int:
    """分类一个窗口内的织体类型。

    Args:
        bar_notes_list: 每个 bar 的 notes 列表, [[(interval, pos), ...], ...]
        beat_frames: 每拍占多少 position 帧（4/4=4, 6/8=2, 4/2=8）。
            v0.4.2-fix38: 强拍判定用它，而不是硬编码 `% 4 == 0`。
    """
    # 扁平化用于全局特征计算
    notes = [n for bar_notes in bar_notes_list for n in bar_notes]
    if len(notes) < 4:
        return FIG_NONE

    pitches = [n[0] for n in notes]
    intervals = [pitches[i+1] - pitches[i] for i in range(len(pitches) - 1)]

    # 1. Block: 柱式和弦 —— 同一 position 上 >=3 个音，且**占比够高**。
    #
    # v0.4.2-fix38: 原判据是「窗口内任意一小节有 >=3 音同 position 就判
    # block」。合并所有 voice 后这个条件太容易命中 —— BWV846 全曲 34 小节
    # 里只有 bar31-33（终止段）有柱式和弦，却让整个 4 小节窗口都被标成
    # block（实测 78% stride + 22% block，实际是 100% arpeggio）。
    #
    # 改为按比例：和弦 position 占全部 position 的比例 >= 50% 才判 block。
    _chord_pos = 0
    _total_pos = 0
    for bar_notes in bar_notes_list:
        bar_pos_counts = Counter(n[1] for n in bar_notes)
        _total_pos += len(bar_pos_counts)
        _chord_pos += sum(1 for c in bar_pos_counts.values() if c >= 3)
    if _total_pos and _chord_pos / _total_pos >= 0.5:
        return FIG_BLOCK

    # 2. 八度交替 → Octave Tremolo
    if len(intervals) >= 4 and all(abs(i) in (0, 12) for i in intervals):
        if any(abs(i) == 12 for i in intervals):
            return FIG_OCTAVE_TREMOLO

    # 3. 同音/近距离快速重复 → Tremolo
    if len(intervals) >= 4 and sum(1 for i in intervals if abs(i) <= 1) >= len(intervals) * 0.7:
        return FIG_TREMOLO

    # 4. Alberti: 3-4 音周期 + 锯齿交替 + 极值音重复
    if _is_alberti(pitches):
        return FIG_ALBERTI

    # 5. Broken octave
    if all(abs(i) in (0, 12) for i in intervals):
        return FIG_BROKEN_OCTAVE

    # 6. Stride: 强拍单音 + 弱拍多音, 低音跳跃大
    if _is_stride(bar_notes_list, beat_frames):
        return FIG_STRIDE

    # 7. Waltz: 低音-和弦-和弦
    if _is_waltz(bar_notes_list):
        return FIG_WALTZ

    # 8. Walking bass: 级进
    if len(intervals) >= 4 and all(abs(i) <= 2 for i in intervals):
        return FIG_WALKING_BASS

    # 9. Pedal: 音高几乎不变
    if len(set(pitches)) <= 2:
        return FIG_PEDAL

    # 10. 默认 → 琶音
    #
    # v0.4.2-fix38: 移除 `countermelody` 判据（音高方差 > 30）。
    #
    # 该判据在 per-voice 分类时还能工作（单声部音高方差小，旋律线明显），
    # 但合并所有 voice 后，多声部音乐的音域跨度必然很大 —— 实测 BWV846
    # 78% 被判 countermelody，实际是 arpeggio。
    #
    # 而且「对位旋律」本质上需要区分声部（哪条是旋律、哪条是对位），
    # 合并后的音高方差无法表达这个语义。留在 per-voice 时代是合理的，
    # 全小节视角下不成立。
    return FIG_ARPEGGIO


def _is_alberti(pitches: list[int]) -> bool:
    """Alberti bass 判据（v0.4.2-fix37）。

    ## 为什么原判据不够

    原实现只看「周期 3/4 的重复音型」：

        for period in (3, 4):
            ... abs(intervals[i] - intervals[i+period]) > 1 ...

    但 BWV846 的分解和弦（G-C-E 循环）周期也是 3，**于是所有分解和弦都被
    判成 alberti**。实测 bach_bwv846 有 94% 的小节被判 alberti，而它
    实际上是最典型的 arpeggio。

    ## Alberti 的本质特征

    Alberti bass 是「低-高-中-高」锯齿形伴奏型（1-5-3-5），与分解和弦
    （1-3-5 单向上行）的区别有两点：

    1. **上下行均衡**：锯齿形交替上下行；分解和弦以上行为主。
    2. **最高/最低音重复出现**：伴奏型会反复回到同一个最高音
       （如 C-G-E-G 的 G），分解和弦的极值音只出现一次。

    实测特征值：

        类型                      上/下行均衡  最高音出现
        真 Alberti (C-G-E-G)         0.75          4
        真 Alberti (C-E-G-E)         0.75          2
        BWV846 分解 (G-C-E)          0.40          2
        折返分解 (F3-A3-C4-F4)       0.75          1

    三个条件同时满足才判 alberti：周期性 + 均衡 >= 0.6 + 极值音重复 >= 2。
    """
    n = len(pitches)
    if n < 6:
        return False

    # 1. 周期性（3 或 4 音一组重复）
    periodic = False
    best_period = 0
    for period in (3, 4):
        for offset in range(period):
            errors = 0
            cnt = 0
            for i in range(offset, n - period, period):
                cnt += 1
                if abs(pitches[i] - pitches[i + period]) > 1:
                    errors += 1
            if cnt and errors <= cnt // 3:
                periodic = True
                best_period = period
                break
        if periodic:
            break
    if not periodic:
        return False

    # 2. 周期内必须含 >= 3 个不同音高（Alberti 是三和弦的三个音轮流）
    #
    # BWV846 voice3 的 `0,4,4` 循环周期内只有 2 个音高 —— 那是左手伴奏的
    # 重复音型，不是 Alberti。
    if len(set(pitches[:best_period])) < 3:
        return False

    # 3. 上下行均衡（锯齿形交替），阈值 0.7
    #
    # 真 Alberti 均衡约 0.75；BWV846 voice0 的 `-5,0,5` 分解和弦是 0.63，
    # 阈值取 0.6 时会误判，故提到 0.7。
    dirs = [1 if pitches[i + 1] > pitches[i]
            else (-1 if pitches[i + 1] < pitches[i] else 0)
            for i in range(n - 1)]
    up = sum(1 for d in dirs if d > 0)
    down = sum(1 for d in dirs if d < 0)
    if max(up, down) == 0:
        return False
    if min(up, down) / max(up, down) < 0.7:
        return False

    # 4. 极值音重复出现（伴奏型反复回到同一最高/最低音）
    hi = max(pitches)
    lo = min(pitches)
    hi_cnt = sum(1 for x in pitches if x == hi)
    lo_cnt = sum(1 for x in pitches if x == lo)
    return hi_cnt >= 2 or lo_cnt >= 2


def _is_stride(bar_notes_list: list[list[tuple[int, int]]],
               beat_frames: int = 4) -> bool:
    """Stride（跨步低音）判据（v0.4.2-fix37）。

    ## 为什么原判据会误报

    原实现接收**扁平化**后的 notes（`classify_window` 把 4 个小节的音符
    拼成一条），把窗口内所有强拍（`pos % 4 == 0`）串成序列找 >12 半音
    的跳变。但**跨小节边界的跳变本质是和声进行**：

        BWV846 bar31 强拍 -7 → bar32 强拍 14，跳 21 半音
        实际是 C7 → F 的和声运动，不是 stride 伴奏型

    实测 bach_bwv846 有 4 个小节被误判为 stride（真实织体是 arpeggio）。

    ## 修正

    只统计**同一小节内**的强拍跳变，并要求强拍落在该小节的低音区
    （stride 的强拍是低音根音，弱拍才是和弦）。
    """
    for bar_notes in bar_notes_list:
        if len(bar_notes) < 4:
            continue
        # v0.4.2-fix38: 拍号感知的强拍（原先硬编码 % 4）
        # v0.4.2-fix38: 每个强拍位置只取**最低音**。
        #
        # 合并所有 voice 后，同一强拍位置会有多个声部的音（如 BWV846
        # bar0 的 pos 4 同时有 interval 16 和 4）。按位置排序后相邻比较，
        # 同一位置内的两个音会被当成一次「跳变」—— 实测 BWV846 因此
        # 100% 被判 stride，实际是 arpeggio。
        #
        # 真 stride 的强拍是**单个低音根音**，所以取该位置的最低音。
        _low_at_strong: dict[int, int] = {}
        for iv, p in bar_notes:
            if p % beat_frames == 0:
                if p not in _low_at_strong or iv < _low_at_strong[p]:
                    _low_at_strong[p] = iv
        if len(_low_at_strong) < 2:
            continue
        positions = sorted(_low_at_strong)
        strong_pitches = [_low_at_strong[p] for p in positions]
        jumps = [abs(strong_pitches[i + 1] - strong_pitches[i])
                 for i in range(len(strong_pitches) - 1)]
        if not any(j > 12 for j in jumps):
            continue
        # 强拍应是该小节的低音区（stride 的低音根音）
        lo = min(x[0] for x in bar_notes)
        if any(sp <= lo + 12 for sp in strong_pitches):
            return True
    return False


def _is_waltz(bar_notes_list: list[list[tuple[int, int]]]) -> bool:
    """Waltz（华尔兹伴奏）判据（v0.4.2-fix37）。

    ## 为什么原判据会误报

    原实现只看「某个 position 上有 >= 2 个音」：

        return max(len(v) for v in pos_groups.values()) >= 2

    而它接收的是**扁平化**的 notes（`classify_window` 把 4 个小节拼成一条），
    于是**不同小节的同一个 position** 会被合并统计 —— 任何分解和弦都满足
    「某 position ≥2 音」。实测 bach_bwv846 修复后 100% 被判成 waltz。

    ## 修正

    真 waltz 是「首拍单低音 + 后续拍位和弦」，且首拍低音是小节最低音。
    必须按小节判断，且不能只看 position 重复。
    """
    # v0.4.2-fix43: 阈值 50% **缺乏统计依据**，样本量极小。
    #
    # 在 111 首 music21 抽样语料（13269 小节）上实测：
    #     通过前置条件（首拍单低音 + 是最低音）的小节只有 158 个（1.2%）
    #     其中和弦位占比分布：p10=0.00  p25=0.00  p50=0.20  p75=0.50
    #     阈值 0.5 → 全语料只产出 52 个 waltz 小节（0.4%）
    #
    # 也就是说这个判据在语料上几乎不触发，阈值取 0.3 还是 0.7 只影响
    # 几十个小节。保留它是因为 waltz 是合法的织体类型，但阈值应该在
    # 有足够样本时重新校准。
    #
    # 语义依据（不依赖语料）：真 waltz 的「低音-和弦-和弦」结构里，
    # 和弦 position 占一半以上。
    for bar_notes in bar_notes_list:
        if len(bar_notes) < 4:
            continue
        posc = Counter(p for _, p in bar_notes)
        positions = sorted(posc)
        if len(positions) < 2:
            continue
        # 最早的 position 必须是单音（低音根音）
        if posc[positions[0]] != 1:
            continue
        # v0.4.2-fix38: 和弦 position 必须占**多数**。
        #
        # 原判据只要求「后续有 >=2 音同 position」。合并所有 voice 后，
        # 分解和弦里不同声部的音会偶然落在同一 position —— BWV846
        # bar0 的 pos 4/12 有 2 个音（v0 的 16 和 v3 的 4），于是 78% 被
        # 误判 waltz，实际是 arpeggio。
        n_chord_pos = sum(1 for p in positions[1:] if posc[p] >= 2)
        if n_chord_pos * 2 < len(positions) - 1:
            continue
        # 该单音应是小节最低音
        first_pitch = [iv for iv, p in bar_notes if p == positions[0]][0]
        if first_pitch != min(iv for iv, _ in bar_notes):
            continue
        return True
    return False


def _pitch_variance(pitches: list[int]) -> float:
    mean = sum(pitches) / len(pitches)
    return sum((p - mean) ** 2 for p in pitches) / len(pitches)


def classify_tokens(ids: list[int]) -> dict:
    """从 token ID 列表分类织体 (per-bar per-voice)。

    Returns:
        {"bar_figs": {"<bar>": {"<voice>": <fig_type>, ...}, ...}}
    """
    # ── 第一遍: 按 bar 和 voice 收集 Note_ON 事件 + 拍号 ──
    per_bar_voice: dict[int, dict[int, list]] = {}
    bar_timesig: dict[int, str] = {}
    bar_idx = -1
    current_voice = 0
    current_pos = 0
    current_sig = '4/4'

    for tid in ids:
        if tid == _BAR_ID:
            bar_idx += 1
            per_bar_voice.setdefault(bar_idx, {})
            bar_timesig[bar_idx] = current_sig
            continue
        if tid in _VOICE_IDS:
            current_voice = _VOICE_IDS[tid]
            continue
        if tid in _TIMESIG_IDS:
            # v0.4.2-fix38: 拍号作用于它所在的小节
            current_sig = _TIMESIG_IDS[tid]
            if bar_idx >= 0:
                bar_timesig[bar_idx] = current_sig
            continue
        if _POS_MIN <= tid <= _POS_MAX:
            current_pos = tid - _POS_MIN
            continue
        if _NOTE_ON_MIN <= tid <= _NOTE_ON_MAX:
            interval = tid - _NOTE_ON_ZERO
            per_bar_voice.setdefault(bar_idx, {}).setdefault(current_voice, []).append(
                (interval, current_pos))

    if bar_idx < 0:
        return {'bar_figs': {}}

    # ── 第二遍: 全小节分类 (合并所有 voice) ──
    #
    # v0.4.2-fix38: 从 per-voice 改为 per-bar。
    #
    # ## 为什么必须改
    #
    # `_is_stride` / `_is_waltz` 这类「低音 + 和弦」判据需要看到**同一
    # position 上的多个音**（和弦）。但按 voice 分别分类时，单 voice 视角
    # 下每个 position 只有 1 个音（和弦被分配到别的 voice）—— 实测
    # clara_opus17_mv3 的 v3：`单音位=[0,2,4,6,8,10] 和弦位=[]`。
    #
    # 于是这类判据永远判不出来，只能靠音高跳变猜测，stride 误报 33%。
    # 而且「织体」本身是**小节级**的音乐属性（这一小节是分解和弦还是
    # 柱式和弦），不是声部属性。
    #
    # ## 输出结构保持不变
    #
    # `bar_figs` 仍是 `{bar: {voice: type}}`，但所有 voice 填同一个值 ——
    # 下游 `_compute_fig_ids` 无需改动，语义变为「这一小节的织体」。
    bar_figs: dict[int, dict[int, int]] = {}

    # 每小节合并所有 voice 的音符
    merged_bars: dict[int, list] = {}
    for b in range(bar_idx + 1):
        merged = []
        for _v, notes in sorted(per_bar_voice.get(b, {}).items()):
            merged.extend(notes)
        if merged:
            merged_bars[b] = merged

    sorted_bars = sorted(merged_bars.keys())
    if len(sorted_bars) >= WINDOW_BARS:
        for i in range(0, len(sorted_bars) - WINDOW_BARS + 1,
                       max(1, WINDOW_BARS // 2)):
            window_bars = sorted_bars[i:i + WINDOW_BARS]
            bar_notes_list = [merged_bars[b] for b in window_bars]

            if sum(len(bn) for bn in bar_notes_list) < 4:
                continue

            # 窗口内拍号（取窗口首小节；变拍号时以首小节为准）
            _bf = beat_frames_of(bar_timesig.get(window_bars[0], '4/4'))
            fig = classify_window(bar_notes_list, _bf)
            if fig == FIG_NONE:
                continue

            for b in window_bars:
                # 所有 voice 填同一值（下游按 voice 读，值相同）
                for v in per_bar_voice.get(b, {}):
                    bar_figs.setdefault(b, {})[v] = fig

    # 转换为字符串键 (JSON 兼容)
    str_bar_figs = {}
    for b, vf in bar_figs.items():
        str_bar_figs[str(b)] = {str(v): f for v, f in vf.items()}

    return {
        'version': 1,
        'bar_figs': str_bar_figs,
    }


# ── Worker ───────────────────────────────────────────────

_worker_store = None


def _worker_init(lmdb_path: str):
    """Pool initializer: 每个 worker 进程打开一次只读 LMDB。"""
    global _worker_store
    from chopinote_dataset.lmdb_store import LMDBStore
    _worker_store = LMDBStore.open(lmdb_path, readonly=True, map_size=250 * 1024**3)


def _process_one(file_id: str) -> dict:
    """Worker: 从 LMDB 读 token → 分类织体。"""
    global _worker_store
    store = _worker_store
    if store is None:
        return {'status': 'error', 'file_id': file_id, 'reason': 'store not initialized'}

    try:
        tokens = store.get_tokens(file_id)
    except Exception as e:
        return {'status': 'error', 'file_id': file_id, 'reason': str(e)}

    if not isinstance(tokens, list) or len(tokens) < 10:
        return {'status': 'skip', 'file_id': file_id, 'reason': 'too_short'}

    try:
        data = classify_tokens(tokens)
    except Exception as e:
        return {'status': 'error', 'file_id': file_id, 'reason': str(e)}

    # 跳过无织体标注的文件
    if not data.get('bar_figs'):
        return {'status': 'skip', 'file_id': file_id, 'reason': 'no_figuration'}

    return {'status': 'ok', 'file_id': file_id, 'data': data}


# ── CLI ────────────────────────────────────────────────────

def _progress_dir(lmdb_path: str) -> str:
    """进度文件目录（与 generate_ssf.py 同规则）。

    优先 CHOPINOTE_PROGRESS_DIR；否则 LMDB 同级的 `.progress/`；创建失败
    退回 `/tmp/chopinote_progress`。原先硬编码 `/root/autodl-tmp/`，在
    非 AutoDL 环境不存在且无权创建。
    """
    prog_dir = os.environ.get('CHOPINOTE_PROGRESS_DIR') or os.path.join(
        os.path.dirname(os.path.abspath(lmdb_path)), '.progress')
    try:
        os.makedirs(prog_dir, exist_ok=True)
    except OSError:
        prog_dir = os.path.join('/tmp', 'chopinote_progress')
        os.makedirs(prog_dir, exist_ok=True)
    return prog_dir


def main():
    ap = argparse.ArgumentParser(description='Figuration annotation (LMDB)')
    ap.add_argument('command', choices=['annotate'])
    ap.add_argument('--lmdb-path', required=True, help='LMDB 路径 (读写)')
    ap.add_argument('--num-workers', type=int, default=16)
    args = ap.parse_args()

    _init_constants()

    from chopinote_dataset.lmdb_store import LMDBStore

    _prog_dir = _progress_dir(args.lmdb_path)
    PENDING_FILE = os.path.join(_prog_dir, 'fig_pending.txt')
    DONE_FILE = os.path.join(_prog_dir, 'fig_done.txt')

    # ── Phase 1: 获取待处理列表 ──
    print("[Phase 1] 获取待处理列表...", flush=True)
    t0 = time.time()

    done_ids = set()
    if os.path.exists(DONE_FILE):
        with open(DONE_FILE) as f:
            for line in f:
                line = line.strip()
                if line:
                    done_ids.add(line)
        print(f"  已完成 (from file): {len(done_ids)}", flush=True)

    if os.path.exists(PENDING_FILE):
        # 快速路径: 从进度文件恢复
        print("  从进度文件恢复...", flush=True)
        pending_ids = []
        with open(PENDING_FILE) as f:
            for line in f:
                line = line.strip()
                if line and line not in done_ids:
                    pending_ids.append(line)
        print(f"  待标注: {len(pending_ids)} ({time.time() - t0:.1f}s)", flush=True)
    else:
        # 首次: 全量 LMDB 扫描
        print("  首次运行, 扫描 LMDB (仅此一次)...", flush=True)
        ro_store = LMDBStore.open(args.lmdb_path, readonly=True, map_size=250 * 1024**3)
        try:
            already_fig = set()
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
                            if dtype == 'fig':
                                already_fig.add(fid)
                            elif dtype == 'tokens' and fid not in seen:
                                seen.add(fid)
                                if fid not in already_fig:
                                    tokens_fids.append(fid)
                    cursor.close()
        finally:
            ro_store.close()

        pending_ids = [f for f in tokens_fids if f not in already_fig]
        if done_ids:
            pending_ids = [f for f in pending_ids if f not in done_ids]

        print(f"  已有 Fig: {len(already_fig)}")
        print(f"  总 tokens: {len(seen)}")
        print(f"  待标注: {len(pending_ids)}")
        print(f"  扫描耗时: {time.time() - t0:.1f}s", flush=True)

        with open(PENDING_FILE, 'w') as f:
            for fid in pending_ids:
                f.write(fid + '\n')
        print(f"  进度文件已保存: {PENDING_FILE}", flush=True)

    if not pending_ids:
        print("无需标注，全部完成。")
        return

    # ── Phase 2: 并行标注 ──
    print(f"\n[Phase 2] 启动 {args.num_workers} workers...", flush=True)
    stats = Counter()
    start = time.time()
    completed = 0
    error_samples = []
    skip_reasons = Counter()
    total_pending = len(pending_ids)
    BATCH_SIZE = 2000
    WRITE_CHUNK = 100000

    done_fh = open(DONE_FILE, 'a')
    pool = mp.Pool(args.num_workers, initializer=_worker_init,
                   initargs=(args.lmdb_path,))
    write_store = LMDBStore.open(args.lmdb_path, readonly=False, map_size=250 * 1024**3)

    try:
        for chunk_start in range(0, len(pending_ids), WRITE_CHUNK):
            chunk = pending_ids[chunk_start:chunk_start + WRITE_CHUNK]
            batch = []

            for result in pool.imap_unordered(_process_one, chunk, chunksize=20):
                completed += 1
                status = result['status']
                stats[status] += 1

                if status == 'ok':
                    fid = result['file_id']
                    batch.append((fid, 'fig', result['data']))
                    del result['data']
                elif status == 'error' and len(error_samples) < 5:
                    error_samples.append(f"{result['file_id']}: {result.get('reason', '?')}")
                elif status == 'skip':
                    skip_reasons[result.get('reason', '?')] += 1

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
                    if skip_reasons:
                        print(f"  跳过原因: {dict(skip_reasons.most_common(3))}", flush=True)
                    gc.collect()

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
    if not batch:
        return
    with store.env.begin(db=store.main_db, write=True) as txn:
        for fid, dtype, data in batch:
            if dtype == 'fig':
                store.put_fig(fid, data, txn=txn)
            else:
                store._txn_put(txn, fid, dtype, data)


if __name__ == '__main__':
    main()

"""A3 统计后端 — 45+ token 级音乐指标。

ABC Engine A3 层的计算核心 — 每个指标是纯函数: (tokens, tokenizer, **kwargs) -> float，返回 0~1 分数（1=最好）。

ABC Engine 层归属标识（实际调用由各层自行调度）:
    A3 = 生成前 seed 评估 + 生成中统计分析
    B1 = 硬约束监测（密度、同度、休止链）
    B2 = 趋势检测（窗口 vs seed 基线漂移）
    C  = 生成后全量评价 + 进化触发
"""

from __future__ import annotations

import math
from typing import Callable


# ═══════════════════════════════════════════════════════════════
#  辅助函数
# ═══════════════════════════════════════════════════════════════

def _tokens_by_bar(tokens: list[int], bar_id: int) -> list[list[int]]:
    """将 token 序列按 BAR token 分节。"""
    bars = [[]]
    for tid in tokens:
        if tid == bar_id:
            bars.append([])
        else:
            bars[-1].append(tid)
    return [b for b in bars if b]


def _note_on_intervals(tokens: list[int], tokenizer) -> list[int]:
    """提取 NOTE_ON 的 interval 值列表。"""
    intervals = []
    for t in tokens:
        s = tokenizer.decode_token(t)
        if s.startswith("<Note_ON"):
            val = int(s[len("<Note_ON") + 1:-1])
            intervals.append(val)
    return intervals


def _pitch_class_dist(tokens: list[int], tokenizer,
                      tonic_midi: int = 60) -> list[float]:
    """从 token 序列计算 12 音级分布。"""
    counts = [0.0] * 12
    total = 0.0
    for t in tokens:
        s = tokenizer.decode_token(t)
        if s.startswith("<Note_ON"):
            interval = int(s[len("<Note_ON") + 1:-1])
            pc = (tonic_midi + interval) % 12
            counts[pc] += 1.0
            total += 1.0
    if total == 0:
        return [1.0 / 12] * 12
    return [c / total for c in counts]


def _velocity_list(tokens: list[int], tokenizer) -> list[int]:
    """提取 Velocity token 的值列表。"""
    vals = []
    for t in tokens:
        s = tokenizer.decode_token(t)
        if s.startswith("<Velocity"):
            vals.append(int(s[len("<Velocity") + 1:-1]))
    return vals


def _count_token_type(tokens: list[int], tokenizer, prefix: str) -> int:
    """统计以 prefix 开头的 token 数量。"""
    return sum(1 for t in tokens if tokenizer.decode_token(t).startswith(prefix))


def _kl_divergence(p: list[float], q: list[float], eps: float = 1e-10) -> float:
    """KL 散度。"""
    kl = 0.0
    for pi, qi in zip(p, q):
        if pi > 0:
            kl += pi * math.log(max(pi, eps) / max(qi, eps))
    return kl


# ═══════════════════════════════════════════════════════════════
#  统计/分布指标 (B1 / B2 / C)
# ═══════════════════════════════════════════════════════════════

def density_z_score(tokens: list[int], tokenizer,
                    reference_density: float = 0.0) -> float:
    """音符密度 Z-score。0=密度偏离过大, 1=正常。"""
    bar_id = tokenizer.bar_token_id
    bars = _tokens_by_bar(tokens, bar_id)
    if len(bars) < 2:
        return 1.0
    densities = []
    for bar_tokens in bars:
        n_notes = _count_token_type(bar_tokens, tokenizer, "<Note_ON")
        densities.append(n_notes)
    mean_d = sum(densities) / len(densities)
    if reference_density > 0:
        z = (mean_d - reference_density) / max(reference_density, 0.1)
    else:
        if len(densities) < 3:
            return 1.0
        recent = densities[-min(4, len(densities)):]
        prev = densities[-min(8, len(densities)):-min(4, len(densities))]
        if not prev:
            return 1.0
        prev_mean = sum(prev) / len(prev)
        if prev_mean == 0:
            return 1.0
        z = (sum(recent) / len(recent) - prev_mean) / prev_mean
    return 1.0 / (1.0 + abs(z) * 3)


def pitch_class_kl(tokens: list[int], tokenizer,
                   reference: list[float] | None = None) -> float:
    """音级分布 KL 散度。1=与参考一致, 0=完全不同。"""
    dist = _pitch_class_dist(tokens, tokenizer)
    if reference:
        ref = reference
    else:
        ref = [1.0 / 12] * 12
    kl = _kl_divergence(dist, ref)
    return math.exp(-kl * 5)


def interval_kl(tokens: list[int], tokenizer,
                reference: list[float] | None = None) -> float:
    """音程分布 KL 散度。"""
    intervals = _note_on_intervals(tokens, tokenizer)
    if not intervals:
        return 0.5
    counts = [0] * 25
    for iv in intervals:
        counts[min(abs(iv), 24)] += 1
    total = sum(counts)
    dist = [c / total for c in counts]
    if reference:
        ref = reference
    else:
        ref = [0.04] * 25
        ref[2] = 0.12
        ref[0] = 0.03
        ref[1] = 0.08
        ref[12] = 0.04
        ref_t = sum(ref)
        ref = [r / ref_t for r in ref]
    kl = _kl_divergence(dist, ref)
    return math.exp(-kl * 3)


def rest_ratio_score(tokens: list[int], tokenizer,
                     reference: float | None = None) -> float:
    """休止比例分数。"""
    rest_count = _count_token_type(tokens, tokenizer, "<Rest")
    total_events = _count_token_type(tokens, tokenizer, "<Note_ON") + rest_count
    if total_events == 0:
        return 0.5
    ratio = rest_count / total_events
    if reference is not None:
        delta = abs(ratio - reference)
        return 1.0 / (1.0 + delta * 5)
    if 0.03 <= ratio <= 0.25:
        return 1.0
    if ratio < 0.03:
        return 0.7
    return max(0.0, 1.0 - (ratio - 0.25) * 3.0)


def velocity_consistency(tokens: list[int], tokenizer,
                         reference_mean: float | None = None) -> float:
    """力度一致性。"""
    vals = _velocity_list(tokens, tokenizer)
    if len(vals) < 3:
        return 1.0
    mean_v = sum(vals) / len(vals)
    if reference_mean is not None:
        return 1.0 - min(abs(mean_v - reference_mean) / 40.0, 1.0)
    var_v = sum((v - mean_v) ** 2 for v in vals) / len(vals)
    cv = math.sqrt(var_v) / max(mean_v, 1)
    if 0.08 <= cv <= 0.40:
        return 1.0
    if cv < 0.08:
        return max(0.1, cv / 0.08)
    return max(0.0, 1.0 - (cv - 0.40) * 2.0)


def dissonance_ratio(tokens: list[int], tokenizer) -> float:
    """协和度 — 不协和音程比例。"""
    intervals = _note_on_intervals(tokens, tokenizer)
    if len(intervals) < 3:
        return 0.5
    dissonant = {1, 6, 11}
    count = sum(1 for iv in intervals if abs(iv) % 12 in dissonant)
    ratio = count / len(intervals)
    if 0.02 <= ratio <= 0.15:
        return 1.0
    if ratio < 0.02:
        return 0.7
    return max(0.0, 1.0 - (ratio - 0.15) * 6.0)


def _beat_frames_from_tokens(tokens: list[int], tokenizer) -> int:
    """从 token 序列推导每拍帧数（v0.4.2-fix39）。

    grid 是固定十六分音符（1 quarter = 4 帧），所以每拍 = 16/den 帧。
    取序列里**第一个** `<TimeSig>`；没有则按 4/4。
    """
    for t in tokens[:256]:
        s = tokenizer.decode_token(t)
        if s.startswith('<TimeSig'):
            try:
                den = int(s[len('<TimeSig'):].strip().rstrip('>').split('/')[1])
                return max(1, 16 // den) if den else 4
            except (IndexError, ValueError):
                return 4
    return 4


def syncopation_ratio(tokens: list[int], tokenizer,
                      beat_frames: int | None = None) -> float:
    """切分音比例 —— 统计**有音符起音**的 position 落在弱拍的比例。

    v0.4.2-fix39: 修两处错误。

    1. **统计对象错了**。原实现统计所有 `<Position>` token，但 A1 框架
       每小节会发出**全部** position（0..capacity-1），所以弱拍占比恒为
       (capacity-1)/capacity ≈ 0.75，永远 > 0.35 → 恒返回 0.0。
       实测 6 首曲目 syncopation_ratio 全是 0.0 或接近 0。
       真正的切分音是「**有音符起音**的 position 落在弱拍」。

    2. **硬编码 `% 4`** 判强拍。grid 是固定十六分音符，每拍 = 16/den 帧
       （4/4=4, 6/8=2, 4/2=8），6/8 下 `%4` 会把 pos 4、8 误当强拍。

    Args:
        beat_frames: 每拍占多少 position 帧。None 时从序列的 <TimeSig> 推导。
    """
    if beat_frames is None:
        beat_frames = _beat_frames_from_tokens(tokens, tokenizer)
    note_positions = []
    cur_pos = -1
    for t in tokens:
        s = tokenizer.decode_token(t)
        if s.startswith("<Position"):
            try:
                cur_pos = int(s[len("<Position") + 1:-1])
            except ValueError:
                continue
        elif s.startswith("<Note_ON") and cur_pos >= 0:
            note_positions.append(cur_pos)
    if not note_positions:
        return 0.5
    # v0.4.2-fix39: 用「偏离强拍的**距离**」而非「是否弱拍」。
    #
    # 简单统计弱拍占比对十六分音符音型没有区分度 —— 实测 4/4 曲目的
    # 弱拍起音占比在 0.52~0.66 之间（分解和弦天然跨弱拍），而 6/8 只有
    # 0.137。按拍号调阈值也只是把一个任意数字换成另一个任意数字。
    #
    # 改用「音符起音位置在拍内的偏移」分布：正常节奏型集中在拍首附近，
    # 切分音则大量落在拍尾（提前起音并延续过强拍）。用平均偏移量衡量，
    # 偏移越大切分越重。
    if beat_frames <= 1:
        return 1.0
    offsets = [p % beat_frames for p in note_positions]
    # 归一化到 [0,1)：0=拍首, 1=拍尾
    mean_offset = sum(offsets) / len(offsets) / beat_frames
    # 期望约 0.5（均匀分布）；显著偏离说明节奏型偏斜
    #   < 0.35: 集中在拍首（规整）
    #   0.35~0.65: 正常
    #   > 0.65: 大量拍尾起音（切分）
    if 0.35 <= mean_offset <= 0.65:
        return 1.0
    if mean_offset < 0.35:
        return max(0.6, 1.0 - (0.35 - mean_offset) * 2)
    return max(0.0, 1.0 - (mean_offset - 0.65) * 3)


def duration_entropy(tokens: list[int], tokenizer) -> float:
    """节奏多样性 — 时值分布熵。"""
    durs = []
    for t in tokens:
        s = tokenizer.decode_token(t)
        if s.startswith("<Duration"):
            durs.append(int(s[len("<Duration") + 1:-1]))
    if len(durs) < 3:
        return 0.3
    counts = {}
    for d in durs:
        counts[d] = counts.get(d, 0) + 1
    total = len(durs)
    entropy = -sum((c / total) * math.log2(c / total) for c in counts.values())
    max_ent = math.log2(len(counts)) if len(counts) > 1 else 1
    normalized = entropy / max_ent if max_ent > 0 else 0
    if 0.3 <= normalized <= 0.6:
        return 1.0
    if normalized < 0.3:
        return 0.3 + normalized * 2.33
    return max(0.0, 1.0 - (normalized - 0.6) * 2.5)


def register_span(tokens: list[int], tokenizer,
                  reference_span: float | None = None) -> float:
    """音域跨度分数。"""
    intervals = _note_on_intervals(tokens, tokenizer)
    if len(intervals) < 3:
        return 0.3
    span = max(intervals) - min(intervals)
    if reference_span is not None and reference_span > 0:
        ratio = span / max(reference_span, 1)
        return 1.0 / (1.0 + abs(ratio - 1.0) * 2)
    ratio = span / 87.0
    if 0.25 <= ratio <= 0.75:
        return 1.0
    if ratio < 0.25:
        return max(0.1, ratio / 0.25)
    return max(0.2, 1.0 - (ratio - 0.75) * 2.0)


def melodic_direction(tokens: list[int], tokenizer) -> float:
    """旋律方向变化率。"""
    intervals = _note_on_intervals(tokens, tokenizer)
    if len(intervals) < 4:
        return 0.5
    directions = []
    for i in range(len(intervals) - 1):
        diff = intervals[i + 1] - intervals[i]
        if diff > 0:
            directions.append(1)
        elif diff < 0:
            directions.append(-1)
        else:
            directions.append(0)
    if len(directions) < 3:
        return 0.5
    changes = sum(1 for i in range(1, len(directions))
                  if directions[i] != 0 and directions[i] != directions[i - 1])
    ratio = changes / max(len(directions) - 1, 1)
    if 0.25 <= ratio <= 0.65:
        return 1.0
    if ratio < 0.25:
        return max(0.1, ratio / 0.25)
    return max(0.0, 1.0 - (ratio - 0.65) * 3.0)


def interval_step_ratio(tokens: list[int], tokenizer) -> float:
    """级进/大跳比例（级进 <=2 半音）。"""
    intervals = _note_on_intervals(tokens, tokenizer)
    if not intervals:
        return 0.5
    steps = sum(1 for iv in intervals if abs(iv) <= 2)
    return steps / len(intervals)


def key_consistency(tokens: list[int], tokenizer) -> float:
    """调性稳定性（Tonic/legacy Key token 变化检测）。"""
    keys = set()
    for t in tokens:
        s = tokenizer.decode_token(t)
        if s.startswith(tokenizer.TONIC):
            keys.add(s[len(tokenizer.TONIC) + 1:-1])
        elif s.startswith("<Key"):
            name = s[len("<Key") + 1:-1]
            keys.add(name[:-1] if name.endswith("m") else name)
    if len(keys) <= 1:
        return 1.0
    return max(0.0, 1.0 - (len(keys) - 1) * 0.5)


# ═══════════════════════════════════════════════════════════════
#  合法性指标 (A / B2 / C)
# ═══════════════════════════════════════════════════════════════

def pitch_range_check(tokens: list[int], tokenizer,
                      tonic_midi: int = 60) -> float:
    """音域 21-108 检查。0=越界, 1=合规。

    W4.7: 主音不再硬编码 60（C4）。`<Note_ON N>` 的 N 是相对**产生该音时
    主音**的音程（converter 在主音变化时更新），所以必须逐音跟踪流里的
    `<Tonic X>`；否则转调曲目的音高会被按 C4 换算而误判越界（或漏判）。
    `tonic_midi` 仅作为流里没有 `<Tonic>` 时的初始值。
    """
    from chopinote_dataset.tokenizer import key_name_to_tonic_midi

    cur_tonic = tonic_midi
    for t in tokens:
        s = tokenizer.decode_token(t)
        if s.startswith(tokenizer.TONIC) and s.endswith('>'):
            name = s[len(tokenizer.TONIC) + 1:-1]
            try:
                cur_tonic = int(key_name_to_tonic_midi(name))
            except Exception:  # noqa: BLE001
                pass
            continue
        if s.startswith("<Note_ON"):
            interval = int(s[len("<Note_ON") + 1:-1])
            abs_pitch = cur_tonic + interval
            if abs_pitch < 21 or abs_pitch > 108:
                return 0.0
    return 1.0


def empty_measure_check(tokens: list[int], tokenizer) -> float:
    """空小节检查：连续 2+ 空小节即警告，3+ 严重扣分。"""
    bar_id = tokenizer.bar_token_id
    bars = _tokens_by_bar(tokens, bar_id)
    empty_streak = 0
    max_streak = 0
    for bar_tokens in bars:
        has_note = any(
            tokenizer.decode_token(t).startswith("<Note_ON")
            for t in bar_tokens
        )
        if has_note:
            empty_streak = 0
        else:
            empty_streak += 1
            max_streak = max(max_streak, empty_streak)
    if max_streak < 2:
        return 1.0
    return max(0.0, 1.0 - (max_streak - 1) * 0.3)


# ═══════════════════════════════════════════════════════════════
#  B1 硬约束指标（密度/同度/休止链/单节奏/极密度）
# ═══════════════════════════════════════════════════════════════

def unison_chain_check(tokens: list[int], tokenizer) -> float:
    """检测连续 8+ 个同音（interval=0）。"""
    intervals = _note_on_intervals(tokens, tokenizer)
    if len(intervals) < 4:
        return 1.0
    max_chain = 0
    current_chain = 0
    for iv in intervals:
        if iv == 0:
            current_chain += 1
            max_chain = max(max_chain, current_chain)
        else:
            current_chain = 0
    if max_chain >= 8:
        return max(0.0, 1.0 - (max_chain - 7) * 0.15)
    return 1.0


def rest_streak_check(tokens: list[int], tokenizer) -> float:
    """检测同一 position 连续 4+ 个 Rest token。"""
    rest_count = 0
    max_streak = 0
    for t in tokens:
        s = tokenizer.decode_token(t)
        if s == '<Rest>':
            rest_count += 1
            max_streak = max(max_streak, rest_count)
        elif s.startswith('<Note_ON') or s.startswith('<Position'):
            rest_count = 0
    if max_streak >= 4:
        return max(0.0, 1.0 - (max_streak - 3) * 0.25)
    return 1.0


def mono_rhythm_check(tokens: list[int], tokenizer) -> float:
    """检测连续 4 小节全部使用同一时值类型。"""
    bar_id = tokenizer.bar_token_id
    bars = _tokens_by_bar(tokens, bar_id)
    if len(bars) < 4:
        return 1.0
    recent_bars = bars[-min(8, len(bars)):]
    bar_dur_sets = []
    for bar_tokens in recent_bars:
        durs = set()
        for t in bar_tokens:
            s = tokenizer.decode_token(t)
            if s.startswith('<Duration'):
                durs.add(int(s[len('<Duration') + 1:-1]))
        bar_dur_sets.append(durs)
    if len(bar_dur_sets) < 4:
        return 1.0
    mono_streak = 0
    max_mono = 0
    for i in range(1, len(bar_dur_sets)):
        if bar_dur_sets[i] == bar_dur_sets[i - 1] and len(bar_dur_sets[i]) <= 2:
            mono_streak += 1
            max_mono = max(max_mono, mono_streak)
        else:
            mono_streak = 0
    if max_mono >= 4:
        return max(0.0, 1.0 - (max_mono - 3) * 0.2)
    return 1.0


def extreme_density_check(tokens: list[int], tokenizer) -> float:
    """检测单小节 >40 notes 或 <1 note。"""
    bar_id = tokenizer.bar_token_id
    bars = _tokens_by_bar(tokens, bar_id)
    if len(bars) < 2:
        return 1.0
    recent_bars = bars[-min(4, len(bars)):]
    for bar_tokens in recent_bars:
        nn = _count_token_type(bar_tokens, tokenizer, '<Note_ON')
        if nn > 40:
            return 0.1
        if nn < 1:
            return 0.2
    return 1.0


def max_polyphony_check(tokens: list[int], tokenizer,
                        max_per_hand: int = 6) -> float:
    """检测同位置单声部最大同时发音数 — 超过人手生理极限则扣分。"""
    current_pos = None
    pos_counts: list[int] = []
    current_count = 0

    for t in tokens:
        s = tokenizer.decode_token(t)
        if s.startswith('<Position'):
            if current_pos is not None:
                pos_counts.append(current_count)
            current_count = 0
            current_pos = True  # mark position tracking active
        elif s.startswith('<Note_ON'):
            current_count += 1
        elif s.startswith('<Bar'):
            if current_pos is not None:
                pos_counts.append(current_count)
            current_count = 0
            current_pos = None

    if current_count > 0:
        pos_counts.append(current_count)

    if not pos_counts:
        return 1.0

    max_notes = max(pos_counts)
    if max_notes <= max_per_hand:
        return 1.0
    return max(0.0, 1.0 - (max_notes - max_per_hand) * 0.15)


# ═══════════════════════════════════════════════════════════════
#  B1/B2 旋律/和声指标
# ═══════════════════════════════════════════════════════════════

def bar_boundary_melody(tokens: list[int], tokenizer,
                        tonic_midi: int = 60) -> float:
    """检查小节边界的旋律衔接流畅度。"""
    bar_id = tokenizer.bar_token_id
    bars = _tokens_by_bar(tokens, bar_id)
    if len(bars) < 2:
        return 0.8
    boundary_intervals = []
    prev_last_note = None
    for bar_tokens in bars:
        notes = [t for t in bar_tokens
                 if tokenizer.decode_token(t).startswith('<Note_ON')]
        if not notes:
            continue
        first_val = int(tokenizer.decode_token(notes[0]).split(' ')[1].rstrip('>'))
        if prev_last_note is not None:
            boundary_intervals.append(first_val - prev_last_note)
        prev_last_note = int(tokenizer.decode_token(notes[-1]).split(' ')[1].rstrip('>'))
    if len(boundary_intervals) < 2:
        return 0.8
    big_jumps = sum(1 for iv in boundary_intervals if abs(iv) > 12)
    reversals = 0
    for i in range(1, len(boundary_intervals)):
        if (boundary_intervals[i] * boundary_intervals[i - 1] < 0
            and abs(boundary_intervals[i]) > 8
            and abs(boundary_intervals[i - 1]) > 8):
            reversals += 1
    score = 1.0
    score -= big_jumps / max(len(boundary_intervals), 1) * 0.5
    score -= reversals / max(len(boundary_intervals), 1) * 0.8
    return max(0.0, score)


def parallel_fifths_check(tokens: list[int], tokenizer,
                          tonic_midi: int = 60) -> float:
    """平行五度/八度检测 —— 事件级、逐声部（W4.7）。

    旧实现把每个 `<Position>` 的 Note_ON 当成一个和弦（`sorted(chord)`），
    完全忽略 `<Voice>` —— 但 v0.4.5 起声部槽由 `<Voice N>` 承载，同一 position
    的音分属不同声部；把它按音高排序当「和弦」，再拿相邻 position 比较
    「音程是否同为五/八度」，既不是声部进行也不是平行判定（同一 position
    内的两个音本来就会一起移动）。

    现在与 bench 的 `chopinote_bench/theory_rules.py::check_parallel_fifths_score`
    同判据：两个**不同声部**在两个相邻共同发声音符事件之间，都移动、方向
    一致（同向），且前后音程都是纯五度（mod 12 == 7）或纯八度/同度（0）。
    持续音、斜向、反向、音程改变都不计入。
    """
    # ── 逐声部收集 (bar, position) → 音高（interval 相对主音）─────
    voices: dict[int, list[tuple[int, int, int]]] = {}
    cur_voice: int = 0
    cur_bar: int = 0
    cur_pos: int = 0
    for tid in tokens:
        ts = tokenizer.decode_token(tid)
        if ts == tokenizer.BAR:
            cur_bar += 1
            cur_pos = 0
        elif ts.startswith(tokenizer.VOICE):
            try:
                cur_voice = int(ts[len(tokenizer.VOICE) + 1:-1])
            except ValueError:
                cur_voice = 0
        elif ts.startswith(tokenizer.POSITION):
            try:
                cur_pos = int(ts[len(tokenizer.POSITION) + 1:-1])
            except ValueError:
                cur_pos = 0
        elif ts.startswith(tokenizer.NOTE_ON):
            try:
                iv = int(ts[len(tokenizer.NOTE_ON) + 1:-1])
            except ValueError:
                continue
            voices.setdefault(cur_voice, []).append((cur_bar, cur_pos, iv))

    if len(voices) < 2:
        return 1.0

    # ── 每个声部按 (bar, pos) 排序，取该事件的首音 ─────────────────
    series: dict[int, dict[tuple[int, int], int]] = {}
    for v, evs in voices.items():
        by_time: dict[tuple[int, int], int] = {}
        for bar, pos, iv in sorted(evs):
            by_time.setdefault((bar, pos), iv)
        series[v] = by_time

    # ── 公共时间点（两声部都发声音）───────────────────────────────
    voice_ids = sorted(series)
    times: set[tuple[int, int]] = set()
    for v in voice_ids:
        times |= set(series[v])
    times_sorted = sorted(times)

    parallel_count = 0
    checks = 0
    for i in range(len(voice_ids)):
        for j in range(i + 1, len(voice_ids)):
            va, vb = voice_ids[i], voice_ids[j]
            prev: tuple[int, int] | None = None
            for t in times_sorted:
                pa = series[va].get(t)
                pb = series[vb].get(t)
                if pa is None or pb is None:
                    prev = None
                    continue
                if prev is None:
                    prev = (pa, pb)
                    continue
                pa0, pb0 = prev
                move_a = pa - pa0
                move_b = pb - pb0
                iv_before = abs(pa0 - pb0) % 12
                iv_after = abs(pa - pb) % 12
                prev = (pa, pb)
                # 只统计「都在移动、同向」的事件对
                if move_a == 0 or move_b == 0:
                    continue
                if (move_a > 0) != (move_b > 0):
                    continue
                checks += 1
                if iv_before == iv_after and iv_before in (0, 7):
                    parallel_count += 1

    if checks < 2:
        return 0.9
    ratio = parallel_count / checks
    if ratio > 0.3:
        return max(0.0, 1.0 - ratio * 1.5)
    return 1.0


def token_type_kl(tokens: list[int], tokenizer,
                  reference: list[float] | None = None) -> float:
    """Token 类型分布 KL 散度。"""
    _TT_PREFIXES = [
        '<Note_ON', '<Duration', '<Position', '<Rest', '<Velocity',
        '<Bar', '<Tonic', '<Key', '<TimeSig', '<Tempo', '<Program',
        '<Chord ', '<Pedal', '<Slur', '<Hairpin', '<Dynamic',
        '<Artic', '<Ornament', '<GraceNote', '<Tuplet',
        '<Octave', '<Arpeggio', '<Tie',
    ]
    counts = [0] * len(_TT_PREFIXES)
    for t in tokens:
        s = tokenizer.decode_token(t)
        for i, prefix in enumerate(_TT_PREFIXES):
            if s.startswith(prefix):
                counts[i] += 1
                break
    total = sum(counts)
    if total == 0:
        return 0.5
    dist = [c / total for c in counts]
    if reference is not None:
        ref = reference
    else:
        ref = [1.0 / len(_TT_PREFIXES)] * len(_TT_PREFIXES)
    kl = _kl_divergence(dist, ref)
    return math.exp(-kl * 4)


def melodic_contour_match(tokens: list[int], tokenizer,
                          seed_contour: list[float] | None = None) -> float:
    """旋律轮廓匹配 — 对比生成段与 seed 的整体旋律形状。"""
    bar_id = tokenizer.bar_token_id
    bars = _tokens_by_bar(tokens, bar_id)
    if len(bars) < 2:
        return 0.7
    envelope = []
    for bar_tokens in bars:
        notes = [int(tokenizer.decode_token(t).split(' ')[1].rstrip('>'))
                 for t in bar_tokens
                 if tokenizer.decode_token(t).startswith('<Note_ON')]
        if notes:
            envelope.append((min(notes), max(notes)))
        else:
            envelope.append((0, 0))
    contour = []
    for i in range(len(envelope)):
        window = envelope[max(0, i - 1):min(len(envelope), i + 2)]
        valid = [w for w in window if w != (0, 0)]
        if valid:
            contour.append(sum(w[1] for w in valid) / len(valid))
        else:
            contour.append(0.0)
    if seed_contour is None or len(seed_contour) < 2:
        return 0.7
    if len(contour) < 2:
        return 0.7
    # v0.4.2-fix39: 用**一阶差分**比对走势，而非绝对值。
    #
    # 原实现把两边各自除以自己的 max 归一化后逐点比绝对值。但 seed 通常
    # 只有几个小节、全曲有几十个，两边的归一化基准完全不同 —— 实测
    # BWV846：seed(4 小节) 归一化后范围 0.94~1.0，全曲(35 小节) 是
    # 0.13~1.0，平均差异 0.44 → 1-0.44*3 = 负数 → 得分恒为 0。
    # 这不是「轮廓不匹配」，而是长度差异造成的伪差异。
    #
    # 轮廓（contour）关心的是**走势**（上行/下行/平稳），所以改比对
    # 归一化后的一阶差分序列。
    def _norm_diffs(seq: list[float]) -> list[float]:
        if len(seq) < 2:
            return []
        lo, hi = min(seq), max(seq)
        span = (hi - lo) or 1.0
        nrm = [(x - lo) / span for x in seq]
        return [nrm[i + 1] - nrm[i] for i in range(len(nrm) - 1)]

    d_c = _norm_diffs(contour)
    d_s = _norm_diffs(seed_contour)
    if len(d_c) < 2 or len(d_s) < 2:
        return 0.7
    n = max(len(d_c), len(d_s))
    step_c = len(d_c) / n
    step_s = len(d_s) / n
    diffs = []
    for i in range(n):
        ci = d_c[min(int(i * step_c), len(d_c) - 1)]
        si = d_s[min(int(i * step_s), len(d_s) - 1)]
        diffs.append(abs(ci - si))
    avg_diff = sum(diffs) / len(diffs)
    # 一阶差分范围 [-1, 1]，平均差异 0.33 时得分 0
    return max(0.0, 1.0 - avg_diff * 3)


# ═══════════════════════════════════════════════════════════════
#  和弦评价指标 (B1 / B2 / C)
# ═══════════════════════════════════════════════════════════════

_CHORD_TONES: dict[str, list[int]] = {
    'I': [0, 4, 7],       'i': [0, 3, 7],
    'ii': [2, 5, 9],      'ii°': [2, 5, 8],
    'iii': [4, 7, 11],    'III': [4, 8, 11],
    'IV': [5, 9, 12],     'iv': [5, 8, 12],
    'V': [7, 11, 14],     'vi': [9, 12, 16],
    'VI': [8, 12, 15],    'vii°': [11, 14, 17],
    'N': [1, 5, 8],       'It6': [8, 12, 18],
    'Fr6': [8, 12, 14, 18], 'Ger6': [8, 12, 15, 18],
}


def _extract_chord_sequence(tokens: list[int], tokenizer) -> list[str]:
    """从 token 序列中提取和弦功能序列。"""
    chords = []
    for t in tokens:
        s = tokenizer.decode_token(t)
        if s.startswith('<Chord ') and not s.startswith('<Chord 7>'):
            func = s[len('<Chord '):-1]
            chords.append(func)
    return chords


def _progression_score(prev_func: str, curr_func: str) -> float:
    """基于功能和声规则评估相邻和弦的进行合理性。"""
    strong = {
        ('V', 'I'), ('V', 'i'), ('V', 'vi'), ('IV', 'I'), ('IV', 'i'),
        ('ii', 'V'), ('ii°', 'V'), ('vii°', 'I'), ('vii°', 'i'),
        ('I', 'IV'), ('i', 'iv'), ('I', 'V'), ('i', 'V'),
    }
    if (prev_func, curr_func) in strong:
        return 1.0
    weak = {('I', 'ii'), ('I', 'vi'), ('i', 'VI'), ('VI', 'V')}
    if (prev_func, curr_func) in weak:
        return 0.5
    if prev_func == curr_func:
        return 0.8
    return 0.3


def chord_melody_alignment(tokens: list[int], tokenizer,
                           tonic_midi: int = 60) -> float:
    """和弦-旋律一致性 — 检查旋律音是否落在当前和弦音内。"""
    chords = _extract_chord_sequence(tokens, tokenizer)
    if len(chords) < 2:
        return 0.5

    melody_intervals = []
    for t in tokens:
        s = tokenizer.decode_token(t)
        if s.startswith('<Note_ON'):
            melody_intervals.append(int(s[len('<Note_ON') + 1:-1]))

    if len(melody_intervals) < 3:
        return 0.5

    notes_per_chord = max(1, len(melody_intervals) // len(chords))
    aligned = 0
    total = 0
    for i, chord_func in enumerate(chords):
        chord_tones = _CHORD_TONES.get(chord_func)
        if chord_tones is None:
            continue
        start = i * notes_per_chord
        end = start + notes_per_chord if i < len(chords) - 1 else len(melody_intervals)
        for j in range(start, min(end, len(melody_intervals))):
            interval = melody_intervals[j]
            pc = (tonic_midi + interval) % 12
            if pc in {t % 12 for t in chord_tones}:
                aligned += 1
            total += 1

    if total == 0:
        return 0.5
    return aligned / total


def progression_validity(tokens: list[int], tokenizer) -> float:
    """和声进行合理性 — 相邻和弦进行是否符合功能和声规则。"""
    chords = _extract_chord_sequence(tokens, tokenizer)
    if len(chords) < 2:
        return 0.5

    scores = []
    for i in range(len(chords) - 1):
        scores.append(_progression_score(chords[i], chords[i + 1]))

    return sum(scores) / len(scores)


def cadence_quality(tokens: list[int], tokenizer) -> float:
    """终止式质量 —— 从**音符**检测结尾终止式（W4.5）。

    旧实现第一段直接读 `<Cad X>` token 打分。那些 token 是 A1 规划器注入
    的侧信道标注（框架预插），不是模型生成的音乐内容 —— 指标测的是规划器
    而不是音乐：模型写什么都不影响得分。

    现在只从真实音符推断：按小节收集 sonority，用三和弦模板（含转位）估
    根音，用流里最后一个 `<Tonic X>` 定主音，把末两个和弦换算成级数后套用
    终止式判据（V→I 完全终止、IV→I 变格、停在 V 半终止、V→vi 假终止）。
    `<Cad>` token 一律不作为证据。
    """
    from chopinote_dataset.tokenizer import key_name_to_tonic_midi

    # ── 1) 主音：取流里最后一个 <Tonic X> ──────────────────────────
    tonic_pc: int | None = None
    for tid in reversed(tokens):
        ts = tokenizer.decode_token(tid)
        if ts.startswith(tokenizer.TONIC) and ts.endswith('>'):
            name = ts[len(tokenizer.TONIC) + 1:-1]
            try:
                tonic_pc = int(key_name_to_tonic_midi(name)) % 12
            except Exception:  # noqa: BLE001
                tonic_pc = None
            break

    # ── 2) 小节级 sonority：每小节一组音级集合 ────────────────────
    bars: list[set[int]] = []
    cur: set[int] = set()
    for tid in tokens:
        ts = tokenizer.decode_token(tid)
        if ts == tokenizer.BAR:
            if cur:
                bars.append(cur)
            cur = set()
        elif ts.startswith(tokenizer.NOTE_ON):
            try:
                cur.add(int(ts[len(tokenizer.NOTE_ON) + 1:-1]) % 12)
            except ValueError:
                continue
    if cur:
        bars.append(cur)

    if len(bars) < 2:
        return 0.5

    def _root_of(pitches: set[int]) -> int | None:
        if not pitches:
            return None
        best_root, best_hit = None, -1
        for root in range(12):
            major = {root % 12, (root + 4) % 12, (root + 7) % 12}
            minor = {root % 12, (root + 3) % 12, (root + 7) % 12}
            hit = max(len(pitches & major), len(pitches & minor))
            if hit > best_hit:
                best_hit, best_root = hit, root
        return best_root

    prev_root = _root_of(bars[-2])
    last_root = _root_of(bars[-1])
    if prev_root is None or last_root is None:
        return 0.5

    if tonic_pc is None:
        # 没有调性标注 → 以末和弦根音为主音锚点，只判根音进行
        tonic_pc = last_root

    prev_deg = (prev_root - tonic_pc) % 12
    last_deg = (last_root - tonic_pc) % 12

    if prev_deg == 7 and last_deg == 0:
        return 1.0      # V → I 完全终止
    if prev_deg == 5 and last_deg == 0:
        return 0.8      # IV → I 变格终止
    if prev_deg == 7 and last_deg == 9:
        return 0.5      # V → vi 假终止
    if last_deg == 7:
        return 0.6      # 停在 V 半终止
    return 0.1


def harmonic_rhythm_score(tokens: list[int], tokenizer,
                          reference_density: float | None = None) -> float:
    """和声节奏 — 检查和弦变化频率是否合理。"""
    chords = _extract_chord_sequence(tokens, tokenizer)
    if len(chords) < 2:
        return 0.5

    changes = sum(1 for i in range(1, len(chords)) if chords[i] != chords[i - 1])
    total = len(tokens)
    if total == 0:
        return 0.5

    if reference_density is not None and reference_density > 0:
        window_density = changes / total
        ratio = min(window_density, reference_density) / max(window_density, reference_density, 1e-8)
        return ratio
    else:
        change_rate = total / max(1, changes + 1)
        if 8 <= change_rate <= 32:
            return 1.0
        elif change_rate < 4:
            return max(0.0, change_rate / 4.0)
        elif change_rate > 64:
            return max(0.0, 1.0 - (change_rate - 64) / 64.0)
        else:
            return 0.7


# ═══════════════════════════════════════════════════════════════
#  指标注册表 — 简化版（去掉 Phase/Flag/MetricDef 编排层，
#  仅保留名称→函数的映射，供 A3/B/C 按需调用）
# ═══════════════════════════════════════════════════════════════

METRIC_FUNCTIONS: dict[str, Callable] = {
    # 统计/分布
    'density_z': density_z_score,
    'pitch_class_kl': pitch_class_kl,
    'interval_kl': interval_kl,
    'rest_ratio': rest_ratio_score,
    'velocity_consistency': velocity_consistency,
    'dissonance_ratio': dissonance_ratio,
    'syncopation_ratio': syncopation_ratio,
    'duration_entropy': duration_entropy,
    'register_span': register_span,
    'melodic_direction': melodic_direction,
    'interval_step_ratio': interval_step_ratio,
    'key_consistency': key_consistency,
    # 合法性
    'pitch_range': pitch_range_check,
    'empty_measure': empty_measure_check,
    # B1 硬约束
    'unison_chain': unison_chain_check,
    'rest_streak': rest_streak_check,
    'mono_rhythm': mono_rhythm_check,
    'extreme_density': extreme_density_check,
    'max_polyphony': max_polyphony_check,
    # 旋律/和声
    'bar_boundary_melody': bar_boundary_melody,
    'parallel_fifths': parallel_fifths_check,
    'token_type_kl': token_type_kl,
    'melodic_contour': melodic_contour_match,
    # 和弦
    'chord_melody_alignment': chord_melody_alignment,
    'progression_validity': progression_validity,
    'cadence_quality': cadence_quality,
    'harmonic_rhythm': harmonic_rhythm_score,
}


def compute_metric(name: str, tokens: list[int], tokenizer, **kwargs) -> float | None:
    """按名称调用指标。"""
    fn = METRIC_FUNCTIONS.get(name)
    if fn is None:
        return None
    return fn(tokens, tokenizer, **kwargs)


def _contour_envelope(tokens: list[int], tokenizer) -> list[float]:
    """提取旋律轮廓包络（每小节的音高上界滑动平均）。"""
    bar_id = tokenizer.bar_token_id
    bars = _tokens_by_bar(tokens, bar_id)
    envelope = []
    for bar_tokens in bars:
        notes = [int(tokenizer.decode_token(t).split(' ')[1].rstrip('>'))
                 for t in bar_tokens
                 if tokenizer.decode_token(t).startswith('<Note_ON')]
        envelope.append((min(notes), max(notes)) if notes else (0, 0))
    contour = []
    for i in range(len(envelope)):
        window = envelope[max(0, i - 1):min(len(envelope), i + 2)]
        valid = [w for w in window if w != (0, 0)]
        contour.append(sum(w[1] for w in valid) / len(valid) if valid else 0.0)
    return contour


def compute_all_metrics(tokens: list[int], tokenizer,
                        seed_tokens: list[int] | None = None,
                        **kwargs) -> dict[str, float]:
    """计算所有已注册指标，跳过无返回的。

    v0.4.2-fix39:
      - `seed_tokens` 传给 `melodic_contour_match`（它需要与 seed 的轮廓
        对比才有意义；原先 C 层不传 → 恒返回 0.7）。
      - 不适用当前 token 格式的指标**不返回**（原先填 0.0 或 0.5 伪装成
        有效分数，被等权计入 token_mean，稀释真实信号）。
    """
    results = {}
    if seed_tokens is not None:
        kwargs['seed_contour'] = _contour_envelope(seed_tokens, tokenizer)

    for name, fn in METRIC_FUNCTIONS.items():
        # 不可用的指标诚实跳过，不伪装成有效分数（见 _DISABLED_METRICS）
        if name in _DISABLED_METRICS:
            continue
        try:
            val = fn(tokens, tokenizer, **kwargs)
            if val is not None:
                results[name] = val
        except TypeError:
            try:
                val = fn(tokens, tokenizer)
                if val is not None:
                    results[name] = val
            except Exception:
                continue          # 失败不填 0.0 伪装
        except Exception:
            continue
    return results


# v0.4.2-fix39: 不可用的指标，诚实跳过（不伪装成有效分数）。
#
# ## 依赖已删除的 `<Chord>` token
#
# v0.3.0 已把 Chord token 从词表删除（当时代词表里 0 个 <Chord>），
# 这三个指标必然走空序列早退 → 恒返回 0.5，被 `evaluate_generation` 的
# token_mean 等权计入，稀释真实信号。重新实现需要「和弦识别」（从音级
# 集合推断根音与功能），是独立的工作量。
#
# ## `melodic_contour` 判别力不足
#
# 它的前提是「生成段应延续 seed 的旋律轮廓」，但续写本来就该发展变化。
# 实测判别力：
#     同曲相邻两段:      0.594
#     巴赫 vs Joplin:   0.529   ← 差距仅 0.065
# 几乎无区分能力，却让 token_mean 系统性偏低 0.02~0.03。
# 且原实现把两边各自除以自己的 max 归一化，seed 短、全曲长时归一化基准
# 不同，造成伪差异（实测平均差异 0.44 → 得分恒为 0）。
# 已改用一阶差分比对走势，但仍无判别力，故跳过。
_DISABLED_METRICS = frozenset({
    'chord_melody_alignment',
    'progression_validity',
    'harmonic_rhythm',
    'melodic_contour',
})

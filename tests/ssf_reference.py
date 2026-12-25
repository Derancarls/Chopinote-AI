"""SSF 独立 Reference Implementation（v0.4.5-fix8 P2-04）。

## 为什么需要

`test_ssf_vectorized_matches_reference` 原先直接拿 `compute_ssf_causal`
跟"自己"比：既没有独立参照，也只检查 shape / 概率和 —— 这类检查无法
证明向量化实现与原算法的数学语义一致。

本文件用**朴素、逐步**的写法重新实现一遍 SSF 的定义：

  * 窗口 = `[边界, t]`（闭区间），统计窗口内「在响」的音符；
  * 音符在响 = `onset <= t` 且 `onset + max(1, dur) > 边界`；
  * 权重 = 音符在窗口内的实际响时长 `min(end, t+1) - max(onset, w)`
    （逐帧累加，不做前缀和、不做 numpy 向量化）；
  * 主音锚定：`rot = ((tpc_at_onset + interval) - cur_tonic_pc) % 12`；
  * 空窗口 → 均匀先验 `1/12`。

## 独立性约定（重要）

本模块**不 import** `scripts.generate_ssf` 的任何内部实现，只借用
`REMITokenizer` 做 token 解码/词表查询。这样 vectorized 实现里的 bug
不会同时出现在参照实现中（否则"两边一起错"就测不出来）。

为了让参照实现保持朴素，O(T·N) 是可以接受的 —— 它只在测试里跑
（短序列），不参与生产路径。
"""

from __future__ import annotations

from chopinote_dataset.tokenizer import REMITokenizer


def _beat_frames_of(sig: str, quarter_per_position: float = 0.25) -> int:
    try:
        _num, _den = (int(v) for v in sig.split('/', 1))
        return max(1, int(round((4.0 / _den) / quarter_per_position)))
    except (ValueError, ZeroDivisionError):
        return 4


def _tonic_pc(name: str) -> int:
    table = {
        'C': 0, 'C#': 1, 'Db': 1, 'D': 2, 'D#': 3, 'Eb': 3,
        'E': 4, 'F': 5, 'F#': 6, 'Gb': 6, 'G': 7, 'G#': 8,
        'Ab': 8, 'A': 9, 'A#': 10, 'Bb': 10, 'B': 11, 'Cb': 11,
    }
    return table.get(name, 0)


def ssf_reference(tokens, section_start_bars=None, time_signature='4/4',
                  grid_size=32, quarter_per_position=0.25):
    """朴素逐步实现，返回与 `compute_ssf_causal` 同格式的 list[list[float]]。

    不共享任何 prefix-sum / 向量化逻辑 —— 每个 token 都重新遍历全部音符。
    """
    tk = REMITokenizer(grid_size=grid_size)

    tonic_name_by_id = {}
    for name in tk.TONIC_NAMES:
        tonic_name_by_id[tk.encode_token(f'<Tonic {name}>')] = name
    pos_by_id = {tk.encode_token(f'<Position {i}>'): i for i in range(grid_size)}
    dur_by_id = {tk.encode_token(f'<Duration {d}>'): d
                 for d in range(1, grid_size + 1)}
    ts_by_id = {}
    for sig in tk.TIME_SIGNATURES:
        ts_by_id[tk.encode_token(f'<TimeSig {sig}>')] = sig
    bar_tid = tk.bar_token_id
    note_min = tk.encode_token('<Note_ON -60>')
    note_max = tk.encode_token('<Note_ON 60>')
    note_zero = tk.encode_token('<Note_ON 0>')

    sec_starts = sorted({0} | {int(b) for b in (section_start_bars or [0])})

    # ── 第一遍：把 token 流解成音符事件 ─────────────────────────
    #
    # 帧坐标：每小节的容量取决于该小节拍号；小节起点 = 之前各小节容量之和。
    cur_sig = time_signature
    bar = -1
    pos_in_bar = 0
    cur_tonic = _tonic_pc('C')

    bar_cap = {}
    bar_start = {}

    notes = []          # (onset, dur, interval, tok_index, tonic_pc_at_onset)
    tok_frame = []
    tok_bar = []
    tok_sec = []
    tok_tonic = []
    tok_beat_frames = []

    pending = None      # 最近一个 Note_ON 的 notes 下标

    def sec_of(b):
        idx = 0
        for i, sb in enumerate(sec_starts):
            if b >= sb:
                idx = i
        return idx

    def frame_of(bi, pi):
        bi = max(0, bi)
        start = bar_start.get(bi)
        if start is None:
            return bi * max(1, tk.bar_capacity(time_signature)) + pi
        return start + pi

    for tok_i, tid in enumerate(tokens):
        if tid in tonic_name_by_id:
            cur_tonic = _tonic_pc(tonic_name_by_id[tid])
            pending = None
        elif tid == bar_tid:
            bar += 1
            pos_in_bar = 0
            pending = None
            bar_cap[bar] = max(1, tk.bar_capacity(cur_sig))
            if bar == 0:
                bar_start[0] = 0
            else:
                prev_start = bar_start.get(bar - 1)
                if prev_start is None:
                    bar_start[bar] = max(0, bar) * max(
                        1, tk.bar_capacity(time_signature))
                else:
                    bar_start[bar] = prev_start + bar_cap.get(
                        bar - 1, max(1, tk.bar_capacity(time_signature)))
        elif tid in ts_by_id:
            cur_sig = ts_by_id[tid]
            if bar >= 0:
                bar_cap[bar] = max(1, tk.bar_capacity(cur_sig))
                if bar == 0:
                    bar_start[0] = 0
                else:
                    prev_start = bar_start.get(bar - 1)
                    if prev_start is not None:
                        bar_start[bar] = prev_start + bar_cap.get(
                            bar - 1, max(1, tk.bar_capacity(time_signature)))
        elif tid in pos_by_id:
            pos_in_bar = pos_by_id[tid]
        elif note_min <= tid <= note_max:
            onset = frame_of(bar, pos_in_bar)
            interval = tid - note_zero
            notes.append([onset, 1, interval, tok_i, cur_tonic])
            pending = len(notes) - 1
        elif tid in dur_by_id and pending is not None:
            notes[pending][1] = dur_by_id[tid]
            pending = None

        b = max(0, bar)
        tok_frame.append(frame_of(bar, pos_in_bar))
        tok_bar.append(b)
        tok_sec.append(sec_of(b))
        tok_tonic.append(cur_tonic)
        tok_beat_frames.append(_beat_frames_of(cur_sig, quarter_per_position))

    # ── 第二遍：逐个 token 逐步扫描所有音符 ─────────────────────
    out = []
    uniform = [1.0 / 12.0] * 12

    def hist(win_start, t, tok_limit, cur_tonic_pc):
        counts = [0.0] * 12
        for onset, dur, interval, note_tok_i, tpc_at_onset in notes:
            if note_tok_i > tok_limit:
                continue
            if onset > t:
                continue
            end = onset + max(1, dur)
            lo = max(onset, win_start)
            hi = min(end, t + 1)
            if hi > lo:
                abs_pc = (tpc_at_onset + interval) % 12
                rot = (abs_pc - cur_tonic_pc) % 12
                counts[rot] += (hi - lo)
        total = sum(counts)
        if total <= 0:
            return list(uniform)
        return [c / total for c in counts]

    for i in range(len(tokens)):
        t = tok_frame[i]
        b = tok_bar[i]
        sec = tok_sec[i]
        sec_first = bar_start.get(sec_starts[sec], max(0, sec_starts[sec]) *
                                  max(1, tk.bar_capacity(time_signature)))
        bar_first = bar_start.get(b, max(0, b) *
                                  max(1, tk.bar_capacity(time_signature)))
        bf = tok_beat_frames[i]
        beat_first = t - (t % bf)

        cur_tonic_pc = tok_tonic[i]
        row = (hist(sec_first, t, i, cur_tonic_pc)
               + hist(bar_first, t, i, cur_tonic_pc)
               + hist(beat_first, t, i, cur_tonic_pc))
        out.append(row)

    return out

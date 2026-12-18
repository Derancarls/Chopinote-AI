"""拍网格（和为声/调性/动机三块共用的底层）。

按拍号推导拍长与强拍位置，**不写死 4/4**：

| 拍号 | 拍长（四分音符） | 拍数 | 强拍位置（拍序，0 基） |
|------|------------------|------|------------------------|
| 4/4  | 1.0              | 4    | 0, 2                   |
| 3/4  | 1.0              | 3    | 0                      |
| 2/4  | 1.0              | 2    | 0                      |
| 6/8  | 1.5（附点四分）  | 2    | 0, 1（两拍都强）       |

其他拍号：``den == 8`` 且 ``num % 3 == 0`` 按复合拍处理（拍长 1.5，强拍 0 与
中点）；否则拍长 ``4 / den``（等于 1 拍 = 一个分母音符），强拍只有第 1 拍。
所有窗口长度为**四分音符单位**，与 `Score` IR 的 ``onset``/``duration`` 一致。
"""

from __future__ import annotations

_EPS = 1e-6


def measure_length_quarters(ts: tuple[int, int] | None) -> float:
    """小节长度（四分音符数） = ``num * 4 / den``。"""
    if not ts:
        return 4.0
    try:
        num, den = int(ts[0]), int(ts[1])
        return float(num) * 4.0 / float(den)
    except (TypeError, ValueError, ZeroDivisionError):
        return 4.0


def measure_beats(ts: tuple[int, int] | None) -> list[tuple[float, float, bool]]:
    """拍列表：``[(start_quarters, length_quarters, is_strong), ...]``。"""
    if not ts:
        ts = (4, 4)
    num, den = int(ts[0]), int(ts[1])
    if den <= 0:
        den = 4

    if den == 4:
        beat_len = 1.0
        n_beats = max(1, num)
        strong = {0}
        if num == 4:
            strong = {0, 2}    # 4/4 强拍在第 1、3 拍（零基 0、2）
        elif num == 3:
            strong = {0}
        elif num == 2:
            strong = {0}
        elif num > 4:
            strong = {0, num // 2}
        return [(i * beat_len, beat_len, i in strong) for i in range(n_beats)]

    if den == 8:
        if num % 3 == 0:
            # 复合拍（6/8、9/8、12/8）：拍长 = 附点四分 = 1.5
            beat_len = 1.5
            n_beats = max(1, num // 3)
            return [(i * beat_len, beat_len, True) for i in range(n_beats)]
        # 3/8、2/8、1/8 等：按八分拍
        beat_len = 0.5
        return [(i * beat_len, beat_len, i == 0) for i in range(max(1, num))]

    # 其他分母：一拍 = 一个分母音符（4/den 四分音符）
    beat_len = 4.0 / den
    n_beats = max(1, num)
    return [(i * beat_len, beat_len, i in (0, n_beats // 2)
             if num > 3 and num % 2 == 0 else (i == 0))
            for i in range(n_beats)]


def iter_beat_windows(score):
    """逐小节逐拍产出 ``(measure, window_index, start, length_quarters, is_strong)``。

    ``start``/``length_quarters`` 以**小节内**四分音符为单位（与 note.onset 同坐标系）。
    """
    measures = list(getattr(score, "measures", []) or [])
    for m in measures:
        beats = measure_beats(getattr(m, "time_signature", (4, 4)))
        for idx, (start, length, strong) in enumerate(beats):
            yield m, idx, start, length, strong


def notes_in_window(measure, start: float, length: float):
    """返回与窗口 ``[start, start+length)`` 有重叠的非休止音符及重叠时值。

    返回 ``[(note, overlap_quarters), ...]``。
    """
    end = start + length
    out = []
    for n in getattr(measure, "notes", []) or []:
        if n.is_rest or n.pitch is None:
            continue
        ns = float(n.onset)
        ne = ns + float(n.duration)
        overlap = min(ne, end) - max(ns, start)
        if overlap > _EPS:
            out.append((n, overlap))
    return out


def measure_position(measure_idx: int, onset: float,
                     measure_length: float) -> float:
    """把 (小节顺序号, 小节内 onset) 映射成连续的小节位置（0 基）。

    用于动机复现的「间距离（小节）」计算；变拍号时也保持连续。
    """
    if measure_length <= 0:
        measure_length = 4.0
    return float(measure_idx) + float(onset) / measure_length

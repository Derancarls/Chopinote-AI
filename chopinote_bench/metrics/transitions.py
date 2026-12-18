"""音级 / 时值转移矩阵（12×12）—— L2 用（参考 mgeval 的转移矩阵特征）。

- **音级转移矩阵**：同声部按 ``(measure_index, onset, pitch)`` 相邻音符的
  ``(prev_pc → next_pc)`` 计数，12×12 按全矩阵总转移数归一化
- **时值转移矩阵**：音符时值先映射到 12 个标准类（最近邻，见
  ``DURATION_CLASSES``），再统计相邻转移，12×12 归一化

矩阵只用于 L2 的 JS 对比，**不进** AUC 的 36 维特征向量（避免小样本高维
过拟合；也保持 v1.0 的 AUC 维度稳定）。
"""

from __future__ import annotations

# 12 个标准时值类（四分音符单位），从大到小；并列时取靠前者
DURATION_CLASSES = (
    4.0, 2.0, 1.0, 0.5, 0.25,
    3.0, 1.5, 0.75, 0.375,
    4.0 / 3.0, 2.0 / 3.0, 1.0 / 3.0,
)
N_TC = len(DURATION_CLASSES)
N_PC = 12


def _voice_sequences(score) -> list[list[int]]:
    """同声部按时间排序的音高序列列表。"""
    measures = list(getattr(score, "measures", []) or [])
    seqs: dict[tuple[int, int], list[tuple[float, float, int]]] = {}
    for mi, m in enumerate(measures):
        for n in m.notes:
            if n.is_rest or n.pitch is None:
                continue
            vkey = (int(getattr(n, "staff", 1) or 1),
                    int(getattr(n, "voice", 1) or 1))
            seqs.setdefault(vkey, []).append(
                (float(mi), float(n.onset), int(n.pitch)))
    out = []
    for vkey in sorted(seqs):
        items = sorted(seqs[vkey], key=lambda t: (t[0], t[1], t[2]))
        out.append([p for _, _, p in items])
    return out


def _voice_duration_sequences(score):
    """同声部按时间排序的 (pitch, duration) 序列列表。"""
    measures = list(getattr(score, "measures", []) or [])
    seqs: dict[tuple[int, int], list[tuple[float, float, int, float]]] = {}
    for mi, m in enumerate(measures):
        for n in m.notes:
            if n.is_rest or n.pitch is None:
                continue
            vkey = (int(getattr(n, "staff", 1) or 1),
                    int(getattr(n, "voice", 1) or 1))
            seqs.setdefault(vkey, []).append(
                (float(mi), float(n.onset), int(n.pitch), float(n.duration)))
    out = []
    for vkey in sorted(seqs):
        items = sorted(seqs[vkey], key=lambda t: (t[0], t[1], t[2]))
        out.append([(p, d) for _, _, p, d in items])
    return out


def _duration_class(d: float) -> int:
    """时值 → 12 类之一（最近邻，并列取索引小者）。"""
    best_i, best_d = 0, float("inf")
    for i, c in enumerate(DURATION_CLASSES):
        diff = abs(d - c)
        if diff < best_d - 1e-12:
            best_d, best_i = diff, i
    return best_i


def _normalize_matrix(mat: list[list[float]]) -> list[list[float]]:
    total = sum(sum(row) for row in mat)
    if total <= 0:
        return [[0.0] * len(mat) for _ in mat]
    return [[v / total for v in row] for row in mat]


def pitch_class_transition_matrix(score) -> list[list[float]]:
    """12×12 音级转移矩阵（行=前音级，列=后音级，整体归一化）。"""
    mat = [[0.0] * N_PC for _ in range(N_PC)]
    for seq in _voice_sequences(score):
        for i in range(len(seq) - 1):
            a, b = seq[i] % 12, seq[i + 1] % 12
            mat[a][b] += 1.0
    return _normalize_matrix(mat)


def duration_transition_matrix(score) -> list[list[float]]:
    """12×12 时值转移矩阵（整体归一化）。"""
    mat = [[0.0] * N_TC for _ in range(N_TC)]
    for seq in _voice_duration_sequences(score):
        classes = [_duration_class(d) for _, d in seq]
        for i in range(len(classes) - 1):
            mat[classes[i]][classes[i + 1]] += 1.0
    return _normalize_matrix(mat)


def aggregate_matrix(matrices: list[list[list[float]]]) -> list[list[float]]:
    """多曲矩阵逐元素取均值；空输入 → 全 0 矩阵（12×12）。"""
    if not matrices:
        return [[0.0] * N_PC for _ in range(N_PC)]
    n = len(matrices)
    rows = len(matrices[0])
    cols = len(matrices[0][0]) if rows else 0
    out = [[0.0] * cols for _ in range(rows)]
    for mat in matrices:
        for i in range(rows):
            for j in range(cols):
                out[i][j] += float(mat[i][j])
    for i in range(rows):
        for j in range(cols):
            out[i][j] /= n
    return out


def flatten_matrix(mat: list[list[float]]) -> list[float]:
    return [float(v) for row in mat for v in row]

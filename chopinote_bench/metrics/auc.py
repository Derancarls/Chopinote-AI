"""判别性 AUC —— 纯 Python/numpy 实现，**不依赖 sklearn/scipy**。

用途：区分「真实续写」与「模型续写」。AUC 越接近 0.5 越难区分（模型输出
在统计上越像真实）。这是一个**模型无关、无法靠调参作弊**的分布指标。

实现：
- ``roc_auc``：秩和法（Mann-Whitney U），纯 Python
- ``fit_logistic``：L2 逻辑回归，梯度下降
- ``cross_validated_auc``：按哈希分折（确定性），返回 mean ± std

numpy 在函数内部延迟 import —— 模块本身可在裸 Python 环境导入。
"""

from __future__ import annotations

import hashlib
import math
import random


def roc_auc(scores: list[float], labels: list[int]) -> float | None:
    """ROC AUC（秩和法）。labels: 1=正类（生成），0=负类（真实）。

    同分取平均秩。任一类为空时返回 None。
    """
    pairs = [(float(s), int(y)) for s, y in zip(scores, labels)]
    n_pos = sum(1 for _, y in pairs if y == 1)
    n_neg = sum(1 for _, y in pairs if y == 0)
    if n_pos == 0 or n_neg == 0:
        return None
    # 排序 + 平均秩
    pairs.sort(key=lambda t: t[0])
    ranks = [0.0] * len(pairs)
    i = 0
    while i < len(pairs):
        j = i
        while j + 1 < len(pairs) and abs(pairs[j + 1][0] - pairs[i][0]) < 1e-12:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[k] = avg_rank
        i = j + 1
    rank_sum_pos = sum(ranks[k] for k in range(len(pairs)) if pairs[k][1] == 1)
    u = rank_sum_pos - n_pos * (n_pos + 1) / 2.0
    return u / (n_pos * n_neg)


def fit_logistic(X: list[list[float]], y: list[int],
                 l2: float = 1.0, iters: int = 500, lr: float = 0.1,
                 seed: int = 20260101) -> dict:
    """L2 逻辑回归（梯度下降）。返回 ``{"w": [...], "b": float}``。

    X 先按列标准化（防止直方图与标量量纲差异主导）。
    """
    import numpy as np

    Xa = np.asarray(X, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    n, d = Xa.shape
    mean = Xa.mean(axis=0)
    std = Xa.std(axis=0)
    std[std < 1e-8] = 1.0
    Z = (Xa - mean) / std

    rng = np.random.default_rng(seed)
    w = rng.normal(0.0, 0.01, size=d)
    b = 0.0
    for _ in range(iters):
        logits = Z @ w + b
        # 数值稳定的 sigmoid
        p = 1.0 / (1.0 + np.exp(-np.clip(logits, -30, 30)))
        grad_w = (Z.T @ (p - ya)) / n + l2 * w / n
        grad_b = float(np.mean(p - ya))
        w -= lr * grad_w
        b -= lr * grad_b
    return {"w": w.tolist(), "b": float(b), "mean": mean.tolist(),
            "std": std.tolist()}


def _predict(params: dict, X: list[list[float]]) -> list[float]:
    import numpy as np

    Xa = np.asarray(X, dtype=np.float64)
    mean = np.asarray(params["mean"], dtype=np.float64)
    std = np.asarray(params["std"], dtype=np.float64)
    Z = (Xa - mean) / std
    w = np.asarray(params["w"], dtype=np.float64)
    logits = Z @ w + params["b"]
    return (1.0 / (1.0 + np.exp(-np.clip(logits, -30, 30)))).tolist()


def _fold_of(index: int, seed: str) -> int:
    """确定性分折（按 index 的哈希）。"""
    h = hashlib.sha256(f"{seed}|{index}".encode("utf-8")).hexdigest()
    return int(h[:8], 16)


def cross_validated_auc(X: list[list[float]], y: list[int],
                        n_folds: int = 5, seed: str = "v1.0",
                        l2: float = 1.0, iters: int = 400) -> dict:
    """K 折交叉验证 AUC（分层抽样分折，确定性）。

    返回::

        {"mean": float|None, "std": float|None, "folds": [...],
         "n_pos": int, "n_neg": int, "reason": str|None}
    """
    if len(X) != len(y):
        raise ValueError("X 与 y 长度不一致")
    n = len(y)
    n_pos = sum(1 for v in y if v == 1)
    n_neg = n - n_pos
    if n_pos < 2 or n_neg < 2 or n < 8:
        return {"mean": None, "std": None, "folds": [], "n_pos": n_pos,
                "n_neg": n_neg,
                "reason": f"样本不足（n_pos={n_pos}, n_neg={n_neg}, n={n}）"}

    # 分层：正负样本各自按哈希排序后轮转分到各折
    pos_idx = [i for i, v in enumerate(y) if v == 1]
    neg_idx = [i for i, v in enumerate(y) if v == 0]
    for idx in (pos_idx, neg_idx):
        idx.sort(key=lambda i: _fold_of(i, seed))
    fold_of = [0] * n
    for k, i in enumerate(pos_idx):
        fold_of[i] = k % n_folds
    for k, i in enumerate(neg_idx):
        fold_of[i] = k % n_folds

    fold_aucs = []
    for f in range(n_folds):
        train = [i for i in range(n) if fold_of[i] != f]
        test = [i for i in range(n) if fold_of[i] == f]
        if not train or not test:
            continue
        y_train = [y[i] for i in train]
        if sum(y_train) == 0 or sum(y_train) == len(y_train):
            continue
        params = fit_logistic([X[i] for i in train], y_train,
                              l2=l2, iters=iters)
        scores = _predict(params, [X[i] for i in test])
        auc = roc_auc(scores, [y[i] for i in test])
        if auc is not None:
            fold_aucs.append(auc)

    if not fold_aucs:
        return {"mean": None, "std": None, "folds": [], "n_pos": n_pos,
                "n_neg": n_neg, "reason": "所有折都无法计算 AUC"}

    mean = sum(fold_aucs) / len(fold_aucs)
    if len(fold_aucs) > 1:
        var = sum((a - mean) ** 2 for a in fold_aucs) / (len(fold_aucs) - 1)
        std = math.sqrt(var)
    else:
        std = 0.0
    return {"mean": round(mean, 6), "std": round(std, 6),
            "folds": [round(a, 6) for a in fold_aucs],
            "n_pos": n_pos, "n_neg": n_neg, "reason": None}


def indistinguishability(auc: float | None) -> float | None:
    """由 AUC 折算「不可区分度」：0.5 → 1.0（无法区分），0/1 → 0.0。"""
    if auc is None:
        return None
    return round(max(0.0, 1.0 - 2.0 * abs(auc - 0.5)), 6)

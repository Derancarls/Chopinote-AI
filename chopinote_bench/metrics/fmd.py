"""Frechet Music Distance（FMD）—— 可插拔的可选分布距离指标。

FMD 是符号音乐版的「FID」：用嵌入模型把曲目映射到向量空间，再算两组
嵌入（高斯假设）的 Frechet 距离。**默认不可用**，需要调用方显式提供
``embedding_provider``（例如 CLaMP 嵌入），bench 本身**不引入 torch**。

用法::

    def my_embedder(scores):  # scores: list[Score] -> list[list[float]]
        ...
    result = evaluate_fmd(gen_scores, ref_scores, embedding_provider=my_embedder)

没有 provider → ``{"available": false, "reason": "no_embedding_provider"}``；
缺 numpy → ``numpy_unavailable``；任一类样本 <2 → ``insufficient_samples``；
嵌入维度不一致 → ``dimension_mismatch``。
"""

from __future__ import annotations

MIN_SAMPLES_PER_SIDE = 2


def _numerical_cov(vectors: list[list[float]]) -> tuple[list[float], list[list[float]]]:
    """样本均值与样本协方差（ddof=1），不依赖 numpy。"""
    n = len(vectors)
    d = len(vectors[0])
    mean = [sum(v[i] for v in vectors) / n for i in range(d)]
    cov = [[0.0] * d for _ in range(d)]
    for v in vectors:
        diff = [v[i] - mean[i] for i in range(d)]
        for i in range(d):
            for j in range(d):
                cov[i][j] += diff[i] * diff[j]
    denom = max(1, n - 1)
    for i in range(d):
        for j in range(d):
            cov[i][j] /= denom
    return mean, cov


def frechet_distance_numpy(mean1, cov1, mean2, cov2) -> float:
    """Frechet 距离（需要 numpy）：``||m1-m2||² + tr(C1+C2-2(C1C2)^½)``。"""
    import numpy as np

    m1 = np.asarray(mean1, dtype=float)
    m2 = np.asarray(mean2, dtype=float)
    c1 = np.asarray(cov1, dtype=float)
    c2 = np.asarray(cov2, dtype=float)

    diff = m1 - m2
    mean_term = float(diff @ diff)

    # 对称矩阵乘积 C1C2 的实特征值开方（可能为负 → 数值截断）
    prod = c1 @ c2
    eigvals = np.linalg.eigvals(prod)
    eigvals = np.real(eigvals)
    eigvals = np.clip(eigvals, 0.0, None)
    cov_term = float(np.trace(c1) + np.trace(c2) - 2.0 * np.sum(np.sqrt(eigvals)))
    return max(0.0, mean_term + cov_term)


def evaluate_fmd(generated_scores: list,
                 reference_scores: list | None,
                 embedding_provider=None,
                 embedding_kwargs: dict | None = None) -> dict:
    """计算 FMD（可插拔）。

    Args:
        generated_scores: 生成乐谱列表
        reference_scores: 参考乐谱列表
        embedding_provider: callable(scores, **kwargs) -> list[list[float]]；
            或带 ``embed`` 方法的对象；``None`` → 不可用
        embedding_kwargs: 传给 provider 的额外参数（可选）

    Returns:
        含 ``available``、``fmd``、样本数、或 ``reason`` 的 dict。
    """
    if not generated_scores or not reference_scores:
        return {"available": False, "reason": "no_samples",
                "fmd": None, "n_generated": len(generated_scores or []),
                "n_reference": len(reference_scores or [])}
    if embedding_provider is None:
        return {"available": False, "reason": "no_embedding_provider",
                "fmd": None,
                "n_generated": len(generated_scores),
                "n_reference": len(reference_scores)}
    if len(generated_scores) < MIN_SAMPLES_PER_SIDE or \
            len(reference_scores) < MIN_SAMPLES_PER_SIDE:
        return {"available": False, "reason": "insufficient_samples",
                "fmd": None,
                "n_generated": len(generated_scores),
                "n_reference": len(reference_scores)}

    kwargs = dict(embedding_kwargs or {})
    try:
        if hasattr(embedding_provider, "embed"):
            gen_vecs = embedding_provider.embed(generated_scores, **kwargs)
            ref_vecs = embedding_provider.embed(reference_scores, **kwargs)
        else:
            gen_vecs = embedding_provider(generated_scores, **kwargs)
            ref_vecs = embedding_provider(reference_scores, **kwargs)
    except Exception as e:  # noqa: BLE001
        return {"available": False, "reason": f"embedding_error: {e}",
                "fmd": None,
                "n_generated": len(generated_scores),
                "n_reference": len(reference_scores)}

    gen_vecs = [list(map(float, v)) for v in gen_vecs]
    ref_vecs = [list(map(float, v)) for v in ref_vecs]
    if not gen_vecs or not ref_vecs:
        return {"available": False, "reason": "empty_embeddings",
                "fmd": None,
                "n_generated": len(gen_vecs), "n_reference": len(ref_vecs)}
    if len(gen_vecs[0]) != len(ref_vecs[0]):
        return {"available": False, "reason": "dimension_mismatch",
                "fmd": None,
                "n_generated": len(gen_vecs), "n_reference": len(ref_vecs)}

    try:
        import numpy as _np  # noqa: F401
    except ImportError:
        return {"available": False, "reason": "numpy_unavailable",
                "fmd": None,
                "n_generated": len(gen_vecs), "n_reference": len(ref_vecs)}

    m1, c1 = _numerical_cov(gen_vecs)
    m2, c2 = _numerical_cov(ref_vecs)
    try:
        fmd = frechet_distance_numpy(m1, c1, m2, c2)
    except Exception as e:  # noqa: BLE001
        return {"available": False, "reason": f"fmd_error: {e}",
                "fmd": None,
                "n_generated": len(gen_vecs), "n_reference": len(ref_vecs)}

    return {
        "available": True,
        "fmd": round(float(fmd), 6),
        "n_generated": len(gen_vecs),
        "n_reference": len(ref_vecs),
        "embedding_dim": len(gen_vecs[0]),
    }

"""L2 分布保真度：生成集特征 vs 真实参考集特征。

两条互补信号：
1. **feature_js / mean_js** —— 逐直方图的 JS 散度（越小越像）
2. **判别性 AUC** —— 用简单分类器区分「真实 vs 生成」；越接近 0.5 越难分。
   模型无关、无法靠调参作弊。基线：真实 vs 真实应 ≈ 0.5。

参考集来源（优先级）：
    reference_manifest（隐藏参考续写）→ reference_corpus（背景真实语料目录）
    → 都没有 → ``available: false, reason: "no_reference_corpus"``（不伪造分数）。
"""

from __future__ import annotations

from ..features import (
    aggregate_features,
    extract_piece_features,
    feature_js,
    feature_matrix,
    histogram_overlap,
    js_divergence,
)
from . import auc as AUC
from . import fmd as FMD
from . import transitions as TRANS

MIN_PER_CLASS = 10      # 每类最少样本数（少于则 AUC 标 null + reason）
MIN_TOTAL = 40          # 总样本下限


def build_reference_features(scores: list) -> list[dict]:
    return [extract_piece_features(s) for s in scores]


def evaluate_distribution(generated_scores: list,
                          reference_scores: list | None,
                          embedding_provider=None) -> dict:
    """计算 L2。

    Args:
        generated_scores: 通过 L1 的续写乐谱列表
        reference_scores: 真实参考乐谱列表（None = 无参考）
        embedding_provider: 可选 FMD 嵌入提供者（None → FMD 不可用）
    """
    if not generated_scores:
        return {"available": False, "reason": "no_generated_samples"}
    if not reference_scores:
        return {"available": False, "reason": "no_reference_corpus"}

    gen_feats = build_reference_features(generated_scores)
    ref_feats = build_reference_features(reference_scores)

    gen_agg = aggregate_features(gen_feats)
    ref_agg = aggregate_features(ref_feats)
    js = feature_js(gen_agg, ref_agg)

    histogram_keys = ("pitch_class_hist", "interval_hist", "duration_hist")
    mean_js = (sum(js[k] for k in histogram_keys) / len(histogram_keys))

    # 判别性 AUC：1=生成，0=真实
    X = feature_matrix(gen_feats) + feature_matrix(ref_feats)
    y = [1] * len(gen_feats) + [0] * len(ref_feats)

    n_pos = len(gen_feats)
    n_neg = len(ref_feats)
    auc_result: dict = {"mean": None, "std": None, "folds": [],
                        "reason": None}
    auc_reason = None
    if n_pos < MIN_PER_CLASS or n_neg < MIN_PER_CLASS or (n_pos + n_neg) < MIN_TOTAL:
        auc_reason = (f"样本不足（生成={n_pos}, 参考={n_neg}；要求每类≥{MIN_PER_CLASS} "
                      f"且总数≥{MIN_TOTAL}）")
    else:
        try:
            auc_result = AUC.cross_validated_auc(X, y)
            if auc_result.get("mean") is None:
                auc_reason = auc_result.get("reason") or "AUC 无法计算"
        except ImportError as e:  # 缺 numpy
            auc_reason = f"numpy 不可用: {e}"

    auc_value = auc_result.get("mean")
    baseline_auc = None
    if n_neg >= MIN_PER_CLASS * 2:
        half = n_neg // 2
        rng = _seeded_indices(n_neg)
        first = [ref_feats[i] for i in rng[:half]]
        second = [ref_feats[i] for i in rng[half:2 * half]]
        try:
            b = AUC.cross_validated_auc(
                feature_matrix(first) + feature_matrix(second),
                [1] * len(first) + [0] * len(second))
            baseline_auc = b.get("mean")
        except ImportError:
            baseline_auc = None

    # ── W3.2: 判别力门槛 ───────────────────────────────────────
    #
    # AUC 只有在「特征对这组样本**确实有判别力**」时才有意义。两种情况下
    # 它没有：参考集「真实 vs 真实」自己就能被分开（基线 AUC 远离 0.5，
    # 说明特征在拟合采样噪声/批次差异，生成 vs 真实的 AUC 不可解释），
    # 或者 AUC 落在 0.5 的退化区间（本就分不开，谈不上「模型像真实」）。
    # 这两种情况必须报「不可判别」，而不是给出一个看起来很好的 0.5。
    discriminable = True
    discriminability_reason = None
    if auc_value is None:
        discriminable = False
        discriminability_reason = auc_reason or "AUC 无法计算"
    else:
        if baseline_auc is not None and abs(baseline_auc - 0.5) > 0.15:
            discriminable = False
            discriminability_reason = (
                f"参考集基线 AUC={baseline_auc:.3f} 远离 0.5（真实 vs 真实都能"
                f"被分开）—— 特征在拟合噪声，本轮 AUC 不可解释")
        elif abs(auc_value - 0.5) < 0.05 and (
                baseline_auc is None or abs(baseline_auc - 0.5) <= 0.15):
            discriminable = False
            discriminability_reason = (
                f"AUC={auc_value:.3f} 与 0.5 几乎无差 —— 特征分不开生成与"
                f"真实，此处的「接近 0.5」不代表模型像真实")

    # ── 转移矩阵 JS（12×12 音级 / 时值）──
    gen_pc_mats = [TRANS.pitch_class_transition_matrix(s)
                   for s in generated_scores]
    ref_pc_mats = [TRANS.pitch_class_transition_matrix(s)
                   for s in reference_scores]
    gen_dur_mats = [TRANS.duration_transition_matrix(s)
                    for s in generated_scores]
    ref_dur_mats = [TRANS.duration_transition_matrix(s)
                    for s in reference_scores]
    pc_transition_js = round(js_divergence(
        TRANS.flatten_matrix(TRANS.aggregate_matrix(gen_pc_mats)),
        TRANS.flatten_matrix(TRANS.aggregate_matrix(ref_pc_mats))), 6)
    duration_transition_js = round(js_divergence(
        TRANS.flatten_matrix(TRANS.aggregate_matrix(gen_dur_mats)),
        TRANS.flatten_matrix(TRANS.aggregate_matrix(ref_dur_mats))), 6)

    # ── PD/DD 分布重叠面积（与 JS 互补，[0,1] 可读作相似度）──
    pitch_distribution_overlap = round(histogram_overlap(
        gen_agg.get("pitch_class_hist") or [],
        ref_agg.get("pitch_class_hist") or []), 6)
    duration_distribution_overlap = round(histogram_overlap(
        gen_agg.get("duration_hist") or [],
        ref_agg.get("duration_hist") or []), 6)

    # ── 可选 FMD（无 embedding provider → available:false）──
    fmd_result = FMD.evaluate_fmd(generated_scores, reference_scores,
                                  embedding_provider=embedding_provider)

    return {
        "available": True,
        "feature_js": js,
        "mean_js": round(mean_js, 6),
        "feature_js_histograms": histogram_keys,
        "auc": auc_value,
        "auc_std": auc_result.get("std"),
        "auc_reason": auc_reason,
        "indistinguishability": AUC.indistinguishability(auc_value),
        "auc_baseline_real_vs_real": baseline_auc,
        "auc_discriminable": discriminable,
        "auc_discriminability_reason": discriminability_reason,
        "pc_transition_js": pc_transition_js,
        "duration_transition_js": duration_transition_js,
        "pitch_distribution_overlap": pitch_distribution_overlap,
        "duration_distribution_overlap": duration_distribution_overlap,
        "fmd": fmd_result,
        "n_generated": n_pos,
        "n_reference": n_neg,
        "generated_profile": _profile(gen_agg),
        "reference_profile": _profile(ref_agg),
    }


def _profile(agg: dict) -> dict:
    """画像摘要（可读，且不含直方图全量以免 report 膨胀）。"""
    return {
        "density": round(float(agg.get("density", 0.0)), 4),
        "polyphony_max": round(float(agg.get("polyphony_max", 0.0)), 4),
        "polyphony_mean": round(float(agg.get("polyphony_mean", 0.0)), 4),
        "top_pitch_classes": _top_positions(agg.get("pitch_class_hist") or [], 3),
    }


def _top_positions(vec: list[float], k: int = 3) -> list[dict]:
    ranked = sorted(range(len(vec)), key=lambda i: -vec[i])[:k]
    return [{"pc": int(i), "mass": round(float(vec[i]), 4)} for i in ranked]


def _seeded_indices(n: int) -> list[int]:
    """确定性的 0..n-1 排列（真实 vs 真实基线用）。"""
    return sorted(range(n), key=lambda i: _hash_key(i))


def _hash_key(i: int) -> str:
    import hashlib
    return hashlib.sha256(f"baseline|{i}".encode("utf-8")).hexdigest()

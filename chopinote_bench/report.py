"""报告聚合与渲染 —— 纯 Python，无 numpy 依赖。

原则
----
- **多维**：L1~L5 各自独立成节，**不计算总分**。一个大总分掩盖差异在哪。
- **诚实**：样本不足 → ``available: false`` + reason；失败样本单独统计失败率，
  不静默变成 0 分拉低均值。
- **可复算**：bootstrap CI 用固定 seed，同输入同输出。
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

from .version import REPORT_JSON_FILENAME, REPORT_MD_FILENAME

DEFAULT_BOOTSTRAP_RESAMPLES = 2000
DEFAULT_BOOTSTRAP_SEED = 20260101


# ── 基础统计 ─────────────────────────────────────────────────


def mean_std(values: list[float]) -> dict:
    """返回 ``{mean, std, n}``；空列表返回 n=0 且 mean/std 为 None。"""
    vals = [float(v) for v in values if v is not None and not (
        isinstance(v, float) and math.isnan(v))]
    n = len(vals)
    if n == 0:
        return {"mean": None, "std": None, "n": 0}
    mean = sum(vals) / n
    if n == 1:
        return {"mean": round(mean, 6), "std": 0.0, "n": 1}
    var = sum((x - mean) ** 2 for x in vals) / (n - 1)
    return {"mean": round(mean, 6), "std": round(math.sqrt(var), 6), "n": n}


def bootstrap_ci(values: list[float],
                 n_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
                 seed: int = DEFAULT_BOOTSTRAP_SEED,
                 alpha: float = 0.05) -> dict:
    """bootstrap 置信区间（percentile 法，纯 Python 固定 seed 可复算）。

    返回 ``{low, high, mean, n, confidence}``；样本 < 2 时返回 None 区间。
    """
    vals = [float(v) for v in values if v is not None]
    n = len(vals)
    if n < 2:
        return {"low": None, "high": None,
                "mean": round(vals[0], 6) if n else None,
                "n": n, "confidence": 1.0 - alpha,
                "reason": "样本不足（<2），无法计算置信区间"}
    rng = random.Random(seed)
    means = []
    for _ in range(n_resamples):
        s = 0.0
        for _ in range(n):
            s += vals[rng.randrange(n)]
        means.append(s / n)
    means.sort()
    lo_idx = int(n_resamples * (alpha / 2))
    hi_idx = min(n_resamples - 1, int(n_resamples * (1 - alpha / 2)))
    return {
        "low": round(means[lo_idx], 6),
        "high": round(means[hi_idx], 6),
        "mean": round(sum(vals) / n, 6),
        "n": n,
        "confidence": 1.0 - alpha,
    }


def rate(flags: list[bool]) -> dict:
    """布尔列表的比例 + 计数。"""
    n = len(flags)
    if n == 0:
        return {"rate": None, "n": 0, "count": 0}
    c = sum(1 for f in flags if f)
    return {"rate": round(c / n, 6), "n": n, "count": c}


# ── 报告构造 ─────────────────────────────────────────────────


def make_report(*, meta: dict,
                counts: dict,
                L1: dict,
                L2: dict,
                L3: dict,
                L4: dict,
                L5: dict,
                per_stratum: dict | None = None,
                internal: dict | None = None) -> dict:
    """组装 report dict。各维度结构由调用方（runner）给出。"""
    return {
        "meta": meta,
        "counts": counts,
        "L1_legality": L1,
        "L2_distribution": L2,
        "L3_theory": L3,
        "L4_continuation": L4,
        "L5_judge": L5,
        "per_stratum": per_stratum or {},
        "internal": internal,
    }


def write_report(report: dict, out_dir: str | Path) -> dict:
    """写 report.json + report.md，返回两个路径。"""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    json_path = out / REPORT_JSON_FILENAME
    md_path = out / REPORT_MD_FILENAME
    json_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(render_markdown(report), encoding="utf-8")
    return {"json": str(json_path), "markdown": str(md_path)}


# ── Markdown 渲染（多维，无总分）────────────────────────────────


def _fmt(v, digits: int = 4) -> str:
    if v is None:
        return "—"
    if isinstance(v, bool):
        return "是" if v else "否"
    if isinstance(v, float):
        return f"{v:.{digits}f}"
    return str(v)


def _fmt_ms(stat: dict | None, digits: int = 3) -> str:
    if not stat or stat.get("mean") is None:
        return "—"
    return f"{stat['mean']:.{digits}f} ± {stat['std']:.{digits}f} (n={stat['n']})"


def _fmt_ci(ci: dict | None, digits: int = 3) -> str:
    if not ci or ci.get("low") is None:
        return "—"
    return f"[{ci['low']:.{digits}f}, {ci['high']:.{digits}f}]"


def render_markdown(report: dict) -> str:
    """渲染多维 Markdown 报告。

    刻意**不产出任何总分**：只看一个数无法知道差异在哪，也容易被针对性优化。
    """
    meta = report.get("meta", {})
    counts = report.get("counts", {})
    lines: list[str] = []

    lines.append("# Chopinote Bench 报告")
    lines.append("")
    lines.append(f"- benchmark_version: `{meta.get('benchmark_version', '—')}`")
    lines.append(f"- metrics_version: `{meta.get('metrics_version', '—')}`")
    lines.append(f"- seeds_snapshot: `{meta.get('seeds_snapshot', '—')}`")
    lines.append(f"- selection_salt: `{meta.get('selection_salt', '—')}`")
    sub = meta.get("submission") or {}
    if sub:
        lines.append(f"- model: `{sub.get('model', '—')}`")
        if sub.get("checkpoint"):
            lines.append(f"- checkpoint: `{sub.get('checkpoint')}`")
        if sub.get("code_commit"):
            lines.append(f"- code_commit: `{sub.get('code_commit')}`")
    lines.append("")

    # ── 样本计数与失败率 ──
    lines.append("## 样本计数与失败率")
    lines.append("")
    lines.append("| 指标 | 值 |")
    lines.append("|---|---|")
    for key, label in (
        ("n_seeds", "seed 数"),
        ("k", "每 seed 样本数"),
        ("n_expected", "应收样本数"),
        ("n_received", "实收样本数"),
        ("n_parsed", "成功解析"),
        ("n_legal", "通过 L1 合法性"),
        ("n_failed", "失败样本数"),
        ("failure_rate", "失败率"),
    ):
        if key in counts:
            lines.append(f"| {label} | {_fmt(counts.get(key))} |")
    lines.append("")

    failures = counts.get("failures") or []
    if failures:
        lines.append("### 失败样本明细（前 20）")
        lines.append("")
        lines.append("| seed_id | k | 原因 |")
        lines.append("|---|---|---|")
        for f in failures[:20]:
            lines.append(f"| {f.get('seed_id', '—')} | {f.get('k', '—')} | "
                         f"{f.get('reason', '—')} |")
        if len(failures) > 20:
            lines.append(f"\n（共 {len(failures)} 条，仅列前 20）")
        lines.append("")

    # ── L1 ──
    l1 = report.get("L1_legality") or {}
    lines.append("## L1 合法性与完整性（硬门槛）")
    lines.append("")
    if l1.get("available", True) is False:
        lines.append(f"不可用: {l1.get('reason', '—')}")
    else:
        lines.append(f"- 通过率: {_fmt(l1.get('pass_rate'))}")
        crit = l1.get("criteria") or {}
        if crit:
            lines.append("")
            lines.append("| 判据 | 通过 | 总数 | 通过率 |")
            lines.append("|---|---|---|---|")
            for name, stat in crit.items():
                lines.append(f"| {name} | {stat.get('count', '—')} | "
                             f"{stat.get('n', '—')} | {_fmt(stat.get('rate'))} |")
        reasons = l1.get("failure_reasons") or {}
        if reasons:
            lines.append("")
            lines.append("失败原因分布: " + ", ".join(
                f"{k}×{v}" for k, v in sorted(reasons.items(), key=lambda x: -x[1])))
    lines.append("")

    # ── L2 ──
    l2 = report.get("L2_distribution") or {}
    lines.append("## L2 分布保真度")
    lines.append("")
    if l2.get("available") is False:
        lines.append(f"不可用: {l2.get('reason', '—')}")
    else:
        lines.append(f"- 平均 JS 散度: {_fmt(l2.get('mean_js'))}")
        fj = l2.get("feature_js") or {}
        if fj:
            lines.append("")
            lines.append("| 特征 | JS 散度 |")
            lines.append("|---|---|")
            for name, v in fj.items():
                lines.append(f"| {name} | {_fmt(v)} |")
        auc = l2.get("auc")
        lines.append("")
        lines.append(f"- 判别性 AUC: {_fmt(auc)}（越接近 0.5 越难区分，模型无关）")
        lines.append(f"- 不可区分度 indistinguishability: "
                     f"{_fmt(l2.get('indistinguishability'))}")
        lines.append(f"- 参考集基线 AUC（真实 vs 真实，期望≈0.5）: "
                     f"{_fmt(l2.get('auc_baseline_real_vs_real'))}")
        if l2.get("auc_discriminable") is False:
            lines.append(f"- **不可判别**: {l2.get('auc_discriminability_reason')}")
        lines.append(f"- 样本: generated={l2.get('n_generated', '—')}, "
                     f"reference={l2.get('n_reference', '—')}")
        if l2.get("auc_reason"):
            lines.append(f"- AUC 备注: {l2['auc_reason']}")
        if "pc_transition_js" in l2:
            lines.append("")
            lines.append("| 补充指标 | 值 |")
            lines.append("|---|---|")
            lines.append(f"| 音级转移矩阵 JS | "
                         f"{_fmt(l2.get('pc_transition_js'))} |")
            lines.append(f"| 时值转移矩阵 JS | "
                         f"{_fmt(l2.get('duration_transition_js'))} |")
            lines.append(f"| 音级分布重叠（PD） | "
                         f"{_fmt(l2.get('pitch_distribution_overlap'))} |")
            lines.append(f"| 时值分布重叠（DD） | "
                         f"{_fmt(l2.get('duration_distribution_overlap'))} |")
        fmd = l2.get("fmd") or {}
        if fmd:
            if fmd.get("available"):
                lines.append(f"- FMD: {_fmt(fmd.get('fmd'))} "
                             f"（embedding_dim={fmd.get('embedding_dim')}）")
            else:
                lines.append(f"- FMD: 不可用（{fmd.get('reason', '—')}）")
    lines.append("")

    # ── L3 ──
    l3 = report.get("L3_theory") or {}
    lines.append("## L3 音乐质量（乐理规则）")
    lines.append("")
    if l3.get("available") is False:
        lines.append(f"不可用: {l3.get('reason', '—')}")
    else:
        integrity = l3.get("rule_integrity")
        if l3.get("status") == "incomplete":
            failed = (integrity or {}).get("failed_rules") or []
            lines.append("**⚠ L3 数据不完整：部分乐理规则执行失败，"
                         "失败规则的计数为 null（不是零违规）。**")
            lines.append("")
            if failed:
                lines.append("失败规则: " + ", ".join(str(x) for x in failed))
                lines.append("")
        if isinstance(integrity, dict):
            lines.append(f"- 规则完整性: {l3.get('status', '—')} "
                         f"（成功 {integrity.get('rules_ok', '—')}/"
                         f"{integrity.get('rules_total', '—')}，"
                         f"覆盖率 {_fmt(integrity.get('rule_coverage'))}）")
            if integrity.get("failed_rules"):
                lines.append("- 失败规则: " + ", ".join(
                    str(x) for x in integrity["failed_rules"]))
            lines.append("")
        rows = [(k, v) for k, v in l3.items()
                if isinstance(v, dict) and "per_100_bars" in v]
        if rows:
            lines.append("| 规则 | 状态 | 计数 | 每 100 小节 |")
            lines.append("|---|---|---|---|")
            for name, stat in rows:
                lines.append(f"| {name} | {stat.get('status', '—')} | "
                             f"{_fmt(stat.get('count'))} | "
                             f"{_fmt(stat.get('per_100_bars'))} |")
        for name, stat in l3.items():
            if not isinstance(stat, dict):
                continue
            for err in stat.get("errors") or []:
                lines.append(f"- {name} 错误: {err.get('error_type', '—')}: "
                             f"{err.get('error', '—')}"
                             f"（{err.get('samples', '—')} 个样本）")
        ec = l3.get("ending_cadence")
        if isinstance(ec, dict):
            lines.append("")
            lines.append("### 结尾终止式")
            lines.append("")
            lines.append(f"- 正格终止率（PAC/IAC）: {_fmt(ec.get('authentic_rate'))}")
            types = ec.get("types") or {}
            if types:
                lines.append("- 类型分布: " + ", ".join(
                    f"{k}={v}" for k, v in sorted(types.items(),
                                                  key=lambda x: -x[1])))
        if l3.get("voice_count"):
            lines.append(f"- 声部数分布: {l3['voice_count']}")
        _render_theory_subblocks(lines, l3)
    lines.append("")

    # ── L4 ──
    l4 = report.get("L4_continuation") or {}
    lines.append("## L4 与 seed 的关系（续写）")
    lines.append("")
    if l4.get("available") is False:
        lines.append(f"不可用: {l4.get('reason', '—')}")
    else:
        lines.append(f"- 对样本数 n: {_fmt(l4.get('n_pairs'))}")
        lines.append(f"- 调性一致率: {_fmt(l4.get('key_match_rate'))}")
        lines.append(f"- 拍号一致率: {_fmt(l4.get('time_sig_match_rate'))}")
        lines.append(f"- seed vs 续写 JS（均值）: {_fmt(l4.get('seed_vs_cont_js'))}")
        lines.append(f"- 密度比（均值）: {_fmt_ms(l4.get('density_ratio'))}")
        lines.append(f"- 动机 3-gram 复现率: {_fmt(l4.get('motif_recurrence_rate'))}")
        lines.append(f"- 轮廓 3-gram 复现率: {_fmt(l4.get('contour_recurrence_rate'))}")
        lines.append(f"- seed_vs_cont_js 的 bootstrap CI: "
                     f"{_fmt_ci(l4.get('seed_vs_cont_js_ci'))}")
        if "perceived_key_match_rate" in l4:
            pkm = l4.get("perceived_key_match_rate")
            lines.append(f"- K-S 感知调性一致率: {_fmt(pkm)}")
            if pkm is None and l4.get("perceived_key_match_reason"):
                lines.append(f"  - 备注: {l4['perceived_key_match_reason']}")
    lines.append("")

    # ── L5 ──
    l5 = report.get("L5_judge") or {}
    lines.append("## L5 LLM 裁判")
    lines.append("")
    if l5.get("available") is False:
        lines.append(f"不可用: {l5.get('reason', '—')}")
    else:
        lines.append(f"- providers: {l5.get('providers')}")
        lines.append(f"- 裁判调用数: {_fmt(l5.get('n_calls'))}")
        abs_ = l5.get("absolute") or {}
        if abs_:
            lines.append("")
            lines.append("| 维度 | 均值 ± 标准差 |")
            lines.append("|---|---|")
            for name, stat in abs_.items():
                lines.append(f"| {name} | {_fmt_ms(stat)} |")
        pw = l5.get("pairwise")
        if isinstance(pw, dict):
            lines.append("")
            lines.append(f"- 成对比较（vs 真实参考）: win={pw.get('win', '—')} "
                         f"tie={pw.get('tie', '—')} loss={pw.get('loss', '—')} "
                         f"n={pw.get('n', '—')}")
            lines.append(f"- 胜率 win_rate: {_fmt(pw.get('win_rate'))}")
        rp = l5.get("reference_pairing")
        if isinstance(rp, dict):
            mode = rp.get("mode")
            mode_label = {"paired": "严格配对（按 seed_id）",
                          "unpaired": "非配对（参考无 seed 信息）"}.get(
                              mode, mode or "—")
            lines.append("")
            lines.append(f"- 参考配对模式: {mode_label}")
            lines.append(f"- 参考配对: 匹配 {rp.get('n_matched', '—')} / "
                         f"总 {rp.get('n_total', '—')}；"
                         f"未匹配 {rp.get('n_unmatched', '—')}"
                         f"（缺参考 seed: {len(rp.get('unmatched_seed_ids') or [])}）")
            if rp.get("mode") == "unpaired":
                lines.append("  - ⚠ 非配对比较：参考语料不含 seed 信息，"
                             "成对结果**不构成**严格配对评估")
            if rp.get("unmatched_seed_ids"):
                lines.append("  - 缺少参考的 seed: "
                             + ", ".join(rp["unmatched_seed_ids"][:20])
                             + (" …" if len(rp["unmatched_seed_ids"]) > 20 else ""))
        val = l5.get("validity")
        if isinstance(val, dict):
            lines.append("")
            lines.append("### 裁判效度检验")
            lines.append("")
            for name, v in val.items():
                if isinstance(v, dict):
                    lines.append(f"- {name}: {v}")
                else:
                    lines.append(f"- {name}: {_fmt(v)}")
            if val.get("threshold_passed") is not None:
                lines.append(f"- 阈值通过: {_fmt(val.get('threshold_passed'))}")
    lines.append("")

    # ── 分层 ──
    per_stratum = report.get("per_stratum") or {}
    if per_stratum:
        lines.append("## 分组（分层）结果")
        lines.append("")
        lines.append("| 分层 | n | L1 通过率 | L2 平均 JS | L3 平行五度/100小节 | "
                     "L4 调性一致率 | L5 绝对分均值 |")
        lines.append("|---|---|---|---|---|---|---|")
        for key, val in sorted(per_stratum.items()):
            # 分层键里的 `|` 会破坏 Markdown 表格 —— 转义成 `\|`
            safe_key = str(key).replace("|", "\\|")
            lines.append(
                f"| {safe_key} | {val.get('n', '—')} | "
                f"{_fmt(val.get('L1_pass_rate'))} | "
                f"{_fmt(val.get('L2_mean_js'))} | "
                f"{_fmt(val.get('L3_parallel_fifths_per_100_bars'))} | "
                f"{_fmt(val.get('L4_key_match_rate'))} | "
                f"{_fmt(val.get('L5_absolute_mean'))} |")
        lines.append("")

    # ── 内部诊断 ──
    internal = report.get("internal")
    if internal:
        lines.append("## 内部诊断（token 层指标，不参与公开比较）")
        lines.append("")
        lines.append(f"- {internal}")
        lines.append("")

    lines.append("---")
    lines.append("")
    lines.append("> 本报告**不提供单一总分**：L1–L5 各自独立。")
    lines.append("> 一切版本、快照哈希与采样参数见 `report.json` 的 `meta` 节。")
    return "\n".join(lines) + "\n"


# ── L3 子块渲染（v1.1）──────────────────────────────────────

_THEORY_SUBBLOCKS = (
    ("harmony_stability", "和声稳定性"),
    ("tonal_stability", "调性稳定性"),
    ("motif_diversity", "动机多样性"),
)

_SUBBLOCK_NON_METRIC = {
    "available", "reason", "n_valid_windows", "n_notes", "n_samples",
    "detected_key", "chord_sequence", "window_key_reason", "note",
    "sample_motif_js",
}


def _render_theory_subblocks(lines: list[str], l3: dict) -> None:
    """渲染 L3 的三个乐理子块（和声/调性/动机），不可用时显示 reason。"""
    for key, label in _THEORY_SUBBLOCKS:
        block = l3.get(key)
        if not isinstance(block, dict):
            continue
        lines.append("")
        lines.append(f"### {label}")
        lines.append("")
        if block.get("available") is False:
            lines.append(f"不可用: {block.get('reason', '—')}")
            continue
        rows = []
        for name, stat in block.items():
            if name in _SUBBLOCK_NON_METRIC:
                continue
            if isinstance(stat, dict) and "mean" in stat:
                rows.append((name, _fmt_ms(stat)))
            elif isinstance(stat, dict) and "rate" in stat:
                rows.append((name, f"{_fmt(stat.get('rate'))} "
                                    f"({stat.get('count', '—')}/{stat.get('n', '—')})"))
        if rows:
            lines.append("| 指标 | 值 |")
            lines.append("|---|---|")
            for name, val in rows:
                lines.append(f"| {name} | {val} |")
        dk = block.get("detected_key")
        if isinstance(dk, dict) and dk.get("key"):
            lines.append("")
            lines.append(f"- 估计调性: `{dk['key']}`（r={_fmt(dk.get('r'), 3)}，"
                         f"margin={_fmt(dk.get('margin'), 3)}）")
        if key == "motif_diversity":
            # 跨样本多样性（sample_motif_js）单独一行
            smj = block.get("sample_motif_js") or {}
            if smj:
                if smj.get("available"):
                    lines.append(f"- 跨样本动机 JS（模式塌缩检测）: "
                                 f"{_fmt(smj.get('mean_js'))} "
                                 f"（n_seeds={smj.get('n_seeds', '—')}）")
                else:
                    lines.append(f"- 跨样本动机 JS: 不可用"
                                 f"（{smj.get('reason', '—')}）")

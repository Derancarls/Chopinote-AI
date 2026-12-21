"""评测编排 —— 从提交包到多维报告。

流程
----
1. 载入快照 / 提交包，协议校验（结构性）；不合法直接抛 ``ValidationError``
2. 逐 seed×k：解析 → L1 合法性；失败记入 ``failures``，**不进入 L2–L4 均值**
3. 对合法样本：特征（L2 用）、L3 乐理规则、L4 与 seed 的关系
4. L2：生成特征 vs 参考特征（隐藏参考 manifest / 背景语料）；无参考 → unavailable
5. L5（可选）：LLM 裁判（绝对打分 + 与真实参考的成对比较）；无 key → unavailable
6. 聚合（mean/std、bootstrap CI、失败率、分层）→ 写 report.json / report.md
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from .features import aggregate_features, extract_piece_features, feature_js
from .metrics import distribution as L2_DIST
from .metrics import legality as L1_LEGAL
from .metrics import theory as L3_THEORY
from .metrics import continuation as L4_CONT
from .protocol import (
    SubmissionValidationError,
    ValidatedSubmission,
    load_validated_submission,
)
from .report import write_report
from .seeds import load_manifest, load_snapshot, validate_snapshot
from .version import (
    BENCHMARK_VERSION,
    METRICS_VERSION,
    REPORT_SCHEMA_VERSION,
)


class ValidationError(Exception):
    """提交包 / 快照 / manifest 结构校验失败。"""

    def __init__(self, errors: list[str]):
        self.errors = errors
        super().__init__(f"{len(errors)} validation error(s)")


class JudgeUnavailableError(Exception):
    """请求了 LLM 裁判但不可用（缺 API key / 无配置）。"""


# ── 输入解析 ─────────────────────────────────────────────────


def _load_snapshot_and_submission(submission_dir: str | Path,
                                  snapshot_path: str | Path,
                                  k_samples: int | None = None
                                  ) -> tuple[dict, ValidatedSubmission]:
    """载入并校验快照与提交包。

    返回的 ``ValidatedSubmission`` 是唯一可信的输出清单：每条 ``(seed_id, k)``
    唯一、文件与之严格对应、路径已确认位于 ``outputs/`` 内。后续评分只迭代它，
    不再重新读取未经验证的 ``submission.json``。
    """
    snap = load_snapshot(snapshot_path)
    snap_errs = validate_snapshot(snap)
    if snap_errs:
        raise ValidationError(snap_errs)
    try:
        validated = load_validated_submission(submission_dir, snap,
                                              k_samples=k_samples)
    except SubmissionValidationError as e:
        raise ValidationError(e.errors) from e
    return snap, validated


def _seed_scores(snapshot: dict, root: str | Path) -> dict:
    """载入 seed 乐谱（按 seed_id）。"""
    from .score import ScoreParseError, load_score

    out = {}
    for s in snapshot.get("selected") or []:
        path = Path(root) / s["file"]
        try:
            out[s["seed_id"]] = load_score(path)
        except ScoreParseError as e:
            print(f"warning: seed {s['seed_id']} 载入失败: {e}", file=sys.stderr)
    return out


def _load_reference_scores(reference_manifest: str | Path | None,
                           reference_corpus: str | Path | None) -> dict:
    """载入参考续写，返回 ``{"scores": [...], "by_seed": {...}, "mode": ...}``。

    - reference_manifest：每条带 ``seed_id`` + ``reference_file``，按 seed_id 建立
      配对映射（**严格配对模式**，``mode="paired"``）；同一 seed_id 重复出现以首条为准。
    - reference_corpus：目录内乐谱没有 seed 信息，只能做分布对比
      （**非配对模式**，``mode="unpaired"``，``by_seed`` 为空）。

    L2（分布）用 ``scores``；L5 成对比较必须用 ``by_seed`` 按 seed_id 取参考，
    禁止按列表顺序取模配对。
    """
    from .score import ScoreParseError, load_score

    scores: list = []
    by_seed: dict[str, object] = {}
    mode = None
    if reference_manifest:
        mode = "paired"
        entries = load_manifest(reference_manifest)
        base = Path(reference_manifest).parent
        for e in entries:
            ref = e.get("reference_file")
            if not ref:
                continue
            p = base / ref if not Path(ref).is_absolute() else Path(ref)
            try:
                sc = load_score(p)
            except ScoreParseError:
                continue
            scores.append(sc)
            sid = e.get("seed_id")
            if sid is not None and sid not in by_seed:
                by_seed[sid] = sc
    elif reference_corpus:
        mode = "unpaired"
        root = Path(reference_corpus)
        for p in sorted(root.glob("**/*.musicxml")):
            try:
                scores.append(load_score(p))
            except ScoreParseError:
                continue
    return {"scores": scores, "by_seed": by_seed,
            "mode": mode if scores else None}


# ── 主评测 ───────────────────────────────────────────────────


def evaluate_submission(submission_dir: str | Path,
                        snapshot_path: str | Path,
                        *,
                        seed_root: str | Path | None = None,
                        reference_manifest: str | Path | None = None,
                        reference_corpus: str | Path | None = None,
                        judge_config: str | Path | None = None,
                        use_judge: bool = True,
                        judge_k: int = 1,
                        max_judge_calls: int = 0,
                        out_dir: str | Path | None = None,
                        internal: bool = False,
                        k_samples: int | None = None,
                        embedding_provider=None,
                        judge_mode: str = "single") -> dict:
    """跑完整评测并写报告。返回 report dict。"""
    from .score import ScoreParseError, load_score

    submission_dir = Path(submission_dir)
    snap, validated = _load_snapshot_and_submission(submission_dir,
                                                    snapshot_path, k_samples)
    meta = validated.meta

    # seed 根目录：默认从 snapshot 的 file 相对路径推断（manifest 所在目录）
    if seed_root is None:
        seed_root = Path(snapshot_path).parent
    seed_scores = _seed_scores(snap, seed_root)

    k = validated.k_samples

    # ── 逐样本解析 + L1 ──
    parsed: list[dict] = []       # 合法样本
    failures: list[dict] = []
    legality_results: list[dict] = []
    l4_pairs: list[dict] = []
    strata_of: dict[str, dict] = {}

    for s in snap.get("selected") or []:
        sid = s["seed_id"]
        strata_of[sid] = _strata_from_seed(seed_scores.get(sid))

    for declared in validated.outputs:
        sid = declared.seed_id
        kk = declared.k
        try:
            score = load_score(declared.path)
        except ScoreParseError as e:
            failures.append({"seed_id": sid, "k": kk,
                             "reason": f"parse_error: {e}"})
            continue
        legal = L1_LEGAL.evaluate_legality(score,
                                           expected_bars=32)
        legality_results.append(legal)
        if not legal["passed"]:
            failures.append({"seed_id": sid, "k": kk,
                             "reason": "legality: " +
                                       "; ".join(legal["errors"])})
            continue
        parsed.append({"seed_id": sid, "k": kk, "score": score,
                       "_strata": strata_of.get(sid) or {}})

    # ── L2 ──
    references = _load_reference_scores(reference_manifest, reference_corpus)
    reference_scores = references["scores"]
    gen_scores = [p["score"] for p in parsed]
    l2 = L2_DIST.evaluate_distribution(gen_scores, reference_scores,
                                       embedding_provider=embedding_provider)

    # ── L3 ──
    theory_results = [L3_THEORY.evaluate_theory_rules(p["score"])
                      for p in parsed]
    total_bars = L3_THEORY.count_bars(gen_scores)
    # v1.1: 跨样本动机多样性（同一 seed 的多个样本之间）
    try:
        from .metrics import motif_metrics as MOTIF
        by_seed_scores: dict[str, list] = {}
        for p in parsed:
            by_seed_scores.setdefault(p["seed_id"], []).append(p["score"])
        sample_motif_js = MOTIF.sample_motif_js(by_seed_scores)
    except Exception:  # noqa: BLE001
        sample_motif_js = {"available": False, "reason": "sample_motif_js_error"}
    l3 = L3_THEORY.aggregate_theory(theory_results, total_bars,
                                    sample_motif_js=sample_motif_js)

    # ── L4 ──
    for p in parsed:
        seed_score = seed_scores.get(p["seed_id"])
        if seed_score is None:
            continue
        pair = L4_CONT.evaluate_pair(seed_score, p["score"])
        pair["seed_id"] = p["seed_id"]          # 分层聚合需要
        l4_pairs.append(pair)
    l4 = L4_CONT.aggregate_continuation(l4_pairs)

    # ── L5 ──
    l5 = _evaluate_judge(parsed, seed_scores, references, meta,
                         judge_config, use_judge, judge_k, max_judge_calls,
                         k, judge_mode=judge_mode)

    # ── 分层聚合 ──
    per_stratum = _per_stratum(parsed, legality_results, l4_pairs, l3,
                              reference_scores=reference_scores)

    # ── 内部诊断 ──
    internal_block = None
    if internal:
        internal_block = {"note": "token 层指标仅作内部诊断，不参与公开比较"}

    n_expected = len(snap.get("selected") or []) * k
    counts = {
        "n_seeds": len(snap.get("selected") or []),
        "k": k,
        "n_expected": n_expected,
        "n_received": len(validated.outputs),
        "n_parsed": len(parsed) + sum(
            1 for f in failures if not f["reason"].startswith("parse_error")),
        "n_legal": len(parsed),
        "n_failed": len(failures),
        "failure_rate": (round(len(failures) / n_expected, 6)
                         if n_expected else None),
        "failures": failures,
    }

    report = {
        "meta": {
            "benchmark_version": BENCHMARK_VERSION,
            "metrics_version": METRICS_VERSION,
            "report_schema_version": REPORT_SCHEMA_VERSION,
            "seeds_snapshot": snap.get("snapshot_sha256"),
            "selection_salt": snap.get("selection_salt"),
            "submission": {
                "model": meta.get("model"),
                "checkpoint": meta.get("checkpoint"),
                "code_commit": meta.get("code_commit"),
                "sample_config": meta.get("sample_config"),
            },
            "reference": {
                "manifest": str(reference_manifest) if reference_manifest else None,
                "corpus": str(reference_corpus) if reference_corpus else None,
                "n_scores": len(reference_scores),
                "pairing_mode": references["mode"],
                "n_seeds_with_reference": len(references["by_seed"]),
            },
            "generated_at": datetime.now(timezone.utc).isoformat(),
        },
        "counts": counts,
        "L1_legality": L1_LEGAL.aggregate_legality(legality_results),
        "L2_distribution": l2,
        "L3_theory": l3,
        "L4_continuation": l4,
        "L5_judge": l5,
        "per_stratum": per_stratum,
        "internal": internal_block,
    }

    if out_dir is not None:
        write_report(report, out_dir)
    return report


def _strata_from_seed(seed_score) -> dict:
    """从 seed 乐谱抽取分层键。seed 未载入时返回空。"""
    if seed_score is None:
        return {}
    from .metrics.theory import _is_minor_key, _tonic_pc_of
    names = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
    measures = getattr(seed_score, "measures", []) or []
    key, mode, ts = None, None, None
    for m in measures:
        ks = getattr(m, "key_signature", None)
        if ks and key is None:
            key = names[_tonic_pc_of(ks)]
            mode = "minor" if _is_minor_key(ks, getattr(m, "mode", None)) else "major"
        if ts is None and getattr(m, "time_signature", None):
            ts = tuple(getattr(m, "time_signature"))
    if key is None:
        return {}
    return {"key": key, "mode": mode,
            "time_signature": f"{ts[0]}/{ts[1]}" if ts else None}


def _per_stratum(parsed, legality_results, l4_pairs, l3,
                 reference_scores=None) -> dict:
    """按 seed 的调性/拍号/织体分层聚合。

    每条样本的 strata 在 evaluate_submission 里从 seed 乐谱抽取（见
    ``_strata_from_seed``）。无 strata 的样本归到 ``all`` 组。
    分层 L4 用组内配对（``l4_pairs`` 带 ``seed_id``）；分层 L2 是组内聚合
    特征 vs 参考集的 JS —— 无参考时保持 ``None``（不伪造）。
    """
    from .features import aggregate_features, extract_piece_features, feature_js
    from .metrics.theory import count_bars, evaluate_theory_rules

    groups: dict[str, list[dict]] = {}
    for p in parsed:
        strata = p.get("_strata") or {}
        key = "|".join(f"{k}={v}" for k, v in sorted(strata.items())) or "all"
        groups.setdefault(key, []).append(p)

    pair_by_seed: dict[str, list[dict]] = {}
    for pair in l4_pairs or []:
        sid = pair.get("seed_id")
        if sid is not None:
            pair_by_seed.setdefault(sid, []).append(pair)

    ref_agg = None
    if reference_scores:
        ref_feats = [extract_piece_features(s) for s in reference_scores]
        if ref_feats:
            ref_agg = aggregate_features(ref_feats)

    out: dict[str, dict] = {}
    for key, items in sorted(groups.items()):
        n = len(items)
        if n == 0:
            continue
        scores = [it["score"] for it in items]

        # L3：组内平行五度密度（规则失败 → None，不当作零违规）
        pf = 0
        bars = 0
        pf_rule_ok = True
        for sc in scores:
            res = evaluate_theory_rules(sc)
            rs = (res.get("rule_status") or {}).get("parallel_fifths")
            if not isinstance(rs, dict) or rs.get("status") != "ok":
                pf_rule_ok = False
                break
            pf += int(rs["violations"])
            bars += count_bars([sc])
        pf_100 = round(pf * 100.0 / bars, 4) if (pf_rule_ok and bars) else None

        # L2：组内分布 vs 参考分布（无参考 → None）
        l2_js = None
        if ref_agg is not None:
            gen_feats = [extract_piece_features(sc) for sc in scores]
            gen_agg = aggregate_features(gen_feats)
            js = feature_js(gen_agg, ref_agg)
            keys = ("pitch_class_hist", "interval_hist", "duration_hist")
            l2_js = round(sum(js[k] for k in keys) / len(keys), 6)

        # L4：组内 key_match 率（用 seed_id 配对；无配对 → None）
        group_pairs = [pr for it in items
                       for pr in pair_by_seed.get(it["seed_id"], [])]
        l4_key = None
        if group_pairs:
            l4_key = round(
                sum(1 for x in group_pairs if x.get("key_match"))
                / len(group_pairs), 6)

        out[key] = {
            "n": n,
            "L1_pass_rate": 1.0,     # 进入 parsed 的样本都通过了 L1
            "L2_mean_js": l2_js,
            "L3_parallel_fifths_per_100_bars": pf_100,
            "L4_key_match_rate": l4_key,
            "L5_absolute_mean": None,
        }
    return out


def _evaluate_judge(parsed, seed_scores, references, meta,
                    judge_config, use_judge, judge_k, max_judge_calls,
                    k_samples, judge_mode: str = "single") -> dict:
    """L5：LLM 裁判。无 key / 未配置 → available:false（不伪造分数）。

    ``references`` 为 ``_load_reference_scores`` 的返回（``scores`` / ``by_seed`` /
    ``mode``）；成对比较只按 ``seed_id`` 取参考，缺失的样本记为 unmatched。
    """
    if not use_judge:
        return {"available": False, "reason": "judge_disabled"}
    try:
        from .judge import runner as judge_runner
    except Exception as e:  # noqa: BLE001
        return {"available": False, "reason": f"judge_module_unavailable: {e}"}
    return judge_runner.evaluate_with_judge(
        parsed, seed_scores, references, judge_config,
        judge_k=judge_k, max_calls=max_judge_calls,
        debate=(judge_mode == "debate"))


# ── demo ─────────────────────────────────────────────────────


def run_demo(out_dir: str | Path, n_seeds: int = 8, seed: str = "demo",
             use_judge: bool = False) -> dict:
    """离线端到端 demo：合成 seed → 基线 → 评测 → 报告（不调 LLM）。"""
    from . import baselines as BL
    from . import synthetic as SYN
    from .protocol import build_submission
    from .seeds import load_manifest, sample_seeds

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # 1) 合成 seed 库
    entries = SYN.build_synthetic_library(out / "seeds", n=n_seeds,
                                          seed=seed)
    manifest_path = out / "seeds" / "manifest.jsonl"

    # 2) 快照（确定性抽样）
    snap = sample_seeds(entries, BENCHMARK_VERSION, seed, n=n_seeds)
    snap_path = out / "snapshot.json"
    from .seeds import write_snapshot
    write_snapshot(snap, snap_path)

    # 3) 载入 seed 乐谱
    from .score import load_score
    seed_scores = {}
    for s in snap["selected"]:
        seed_scores[s["seed_id"]] = load_score(out / "seeds" / s["file"])

    # 4) 用基线生成提交包（每 seed k=1 个样本，demo 用）
    outputs = []
    for sid, sc in seed_scores.items():
        cont = BL.ngram_continuation(sc, 0)
        p = out / "work" / f"{sid}__k0.musicxml"
        from .synthetic import write_musicxml
        write_musicxml(cont, p)
        outputs.append((sid, 0, str(p)))

    k_samples = 1
    bundle = build_submission(
        outputs, snap,
        {"model": f"baseline-ngram (demo seed={seed})",
         "checkpoint": "n/a", "code_commit": "n/a",
         "sample_config": {"temperature": 0.0, "top_k": 0,
                           "k_samples": k_samples}},
        out / "submission", k_samples=k_samples)

    # 5) 用作参考的真实续写：合成参考（demo 用）
    ref_dir = out / "reference"
    ref_dir.mkdir(parents=True, exist_ok=True)
    ref_entries = []
    from .synthetic import SeedSpec
    for sid, sc in seed_scores.items():
        spec = SeedSpec()
        # 直接复用 seed 的乐谱作参考（demo 简化）：真实场景是隐藏参考续写
        p = ref_dir / f"{sid}.musicxml"
        write_musicxml(sc, p)
        ref_entries.append({
            "seed_id": sid, "source": "synthetic",
            "file": f"{sid}.musicxml", "bars": 4,
            "strata": {"key": "C", "mode": "major",
                       "time_signature": "4/4",
                       "texture": "arpeggio", "density": "medium"},
            "license": "CC0", "attribution": "demo",
            "sha256": "", "reference_file": f"{sid}.musicxml",
        })
    ref_manifest = ref_dir / "reference_manifest.jsonl"
    with open(ref_manifest, "w", encoding="utf-8") as f:
        for e in ref_entries:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")

    # 6) 评测
    return evaluate_submission(
        bundle, snap_path,
        seed_root=out / "seeds",
        reference_manifest=ref_manifest,
        use_judge=use_judge,
        out_dir=out / "report",
        k_samples=k_samples)

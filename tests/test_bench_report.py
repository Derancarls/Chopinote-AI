"""Chopinote Bench — 报告聚合与渲染（纯 Python）。"""

import json

import pytest

from chopinote_bench import report as R


def test_mean_std_basic():
    s = R.mean_std([1.0, 2.0, 3.0])
    assert s["n"] == 3
    assert s["mean"] == pytest.approx(2.0)
    assert s["std"] == pytest.approx(1.0)   # 样本标准差


def test_mean_std_empty_and_single():
    assert R.mean_std([]) == {"mean": None, "std": None, "n": 0}
    s = R.mean_std([5.0])
    assert s["n"] == 1 and s["mean"] == 5.0 and s["std"] == 0.0


def test_mean_std_ignores_none_and_nan():
    s = R.mean_std([1.0, None, float("nan"), 3.0])
    assert s["n"] == 2
    assert s["mean"] == pytest.approx(2.0)


def test_bootstrap_ci_deterministic():
    vals = [0.1 * i for i in range(20)]
    a = R.bootstrap_ci(vals, n_resamples=500, seed=7)
    b = R.bootstrap_ci(vals, n_resamples=500, seed=7)
    assert a == b
    assert a["low"] <= a["mean"] <= a["high"]
    assert a["n"] == 20


def test_bootstrap_ci_small_sample():
    ci = R.bootstrap_ci([1.0])
    assert ci["low"] is None and ci["high"] is None
    assert "样本不足" in ci["reason"]


def test_rate():
    r = R.rate([True, True, False, True])
    assert r["count"] == 3 and r["n"] == 4
    assert r["rate"] == pytest.approx(0.75)
    assert R.rate([]) == {"rate": None, "n": 0, "count": 0}


def _report():
    return R.make_report(
        meta={"benchmark_version": "v1.0", "metrics_version": "1",
              "seeds_snapshot": "abc", "selection_salt": "s",
              "submission": {"model": "m", "checkpoint": "c.pt",
                             "code_commit": "deadbeef"}},
        counts={"n_seeds": 2, "k": 4, "n_expected": 8, "n_received": 8,
                "n_parsed": 8, "n_legal": 7, "n_failed": 1,
                "failure_rate": 0.125,
                "failures": [{"seed_id": "s1", "k": 0,
                              "reason": "parse_error: boom"}]},
        L1={"pass_rate": 0.875,
            "criteria": {"bars_exact": {"count": 7, "n": 8, "rate": 0.875},
                         "pitch_range": {"count": 8, "n": 8, "rate": 1.0}},
            "failure_reasons": {"bars_exact": 1}},
        L2={"available": True, "mean_js": 0.11,
            "feature_js": {"pitch_class": 0.1, "interval": 0.12},
            "auc": 0.58, "indistinguishability": 0.84,
            "auc_baseline_real_vs_real": 0.5,
            "n_generated": 7, "n_reference": 120},
        L3={"parallel_fifths": {"count": 2, "per_100_bars": 0.3},
            "parallel_octaves": {"count": 0, "per_100_bars": 0.0},
            "ending_cadence": {"types": {"PAC": 3, "IAC": 1},
                               "authentic_rate": 0.5},
            "voice_count": {"1": 2, "2": 4}},
        L4={"available": True, "n_pairs": 7,
            "key_match_rate": 0.8, "time_sig_match_rate": 1.0,
            "seed_vs_cont_js": 0.2,
            "density_ratio": {"mean": 1.1, "std": 0.2, "n": 7},
            "motif_recurrence_rate": 0.15,
            "contour_recurrence_rate": 0.25,
            "seed_vs_cont_js_ci": {"low": 0.15, "high": 0.25}},
        L5={"available": True, "providers": ["deepseek"], "n_calls": 14,
            "absolute": {"harmonic_coherence": {"mean": 3.2, "std": 0.5,
                                                "n": 7}},
            "pairwise": {"win": 2, "tie": 1, "loss": 2, "n": 5,
                         "win_rate": 0.4},
            "validity": {"control_accuracy": 0.85,
                         "swap_consistency": 0.9,
                         "threshold_passed": True}},
        per_stratum={"key=C|mode=major": {"n": 4, "L1_pass_rate": 1.0,
                                          "L2_mean_js": 0.1,
                                          "L3_parallel_fifths_per_100_bars": 0.0,
                                          "L4_key_match_rate": 1.0,
                                          "L5_absolute_mean": 3.2}},
        internal={"token_mean": 0.75},
    )


def test_render_markdown_has_all_dimensions():
    md = R.render_markdown(_report())
    for token in ("L1", "L2", "L3", "L4", "L5", "失败率", "判别性 AUC",
                  "平行五度", "结尾终止式", "LLM 裁判", "分层", "内部诊断"):
        assert token in md, f"Markdown 缺少 {token}"


def test_render_markdown_has_no_total_score():
    """报告刻意不产出单一总分 —— 不能被一个数概括。"""
    rep = _report()
    md = R.render_markdown(rep)

    # 结构层面：report dict 里不应有 total_score / overall_score 这类字段
    def _keys(d):
        out = set()
        if isinstance(d, dict):
            for k, v in d.items():
                out.add(k)
                out |= _keys(v)
        elif isinstance(d, list):
            for v in d:
                out |= _keys(v)
        return out

    keys = _keys(rep)
    for forbidden in ("total_score", "overall_score", "composite_score"):
        assert forbidden not in keys, f"报告不应有 {forbidden}"

    # 渲染层面：不应出现作为指标行的「总分 / 综合得分」表格行
    assert "| 总分" not in md
    assert "| 综合得分" not in md


def test_render_markdown_unavailable_dimensions():
    rep = _report()
    rep["L2_distribution"] = {"available": False, "reason": "no_reference_corpus"}
    rep["L5_judge"] = {"available": False, "reason": "missing_api_key"}
    md = R.render_markdown(rep)
    assert "no_reference_corpus" in md
    assert "missing_api_key" in md


def test_write_report(tmp_path):
    rep = _report()
    out = tmp_path / "out"
    paths = R.write_report(rep, out)
    assert (out / "report.json").exists()
    assert (out / "report.md").exists()
    # JSON 必须可被再解析，且字段齐全
    loaded = json.loads((out / "report.json").read_text(encoding="utf-8"))
    for key in ("meta", "counts", "L1_legality", "L2_distribution",
                "L3_theory", "L4_continuation", "L5_judge", "per_stratum",
                "internal"):
        assert key in loaded
    assert loaded["meta"]["benchmark_version"] == "v1.0"

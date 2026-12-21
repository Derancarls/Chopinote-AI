"""Chopinote Bench — 离线端到端（合成 seed → 基线 → 报告）。"""

import json
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("music21")


def test_demo_end_to_end(tmp_path):
    """``chopinote-bench demo --no-judge`` 全流程跑通并写出 report.json/md。"""
    out = tmp_path / "demo"
    proc = subprocess.run(
        [sys.executable, "-m", "chopinote_bench", "demo",
         "--out", str(out), "--n-seeds", "4", "--no-judge"],
        capture_output=True, text=True, timeout=300,
        cwd=str(Path(__file__).resolve().parent.parent),
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert (out / "report" / "report.json").exists()
    assert (out / "report" / "report.md").exists()

    rep = json.loads((out / "report" / "report.json").read_text(encoding="utf-8"))
    # 所有维度节都在
    for key in ("meta", "counts", "L1_legality", "L2_distribution",
                "L3_theory", "L4_continuation", "L5_judge", "per_stratum"):
        assert key in rep, f"报告缺 {key}"

    # 版本/快照信息
    assert rep["meta"]["benchmark_version"] == "v1.1"
    assert rep["meta"]["seeds_snapshot"]
    assert rep["meta"]["selection_salt"] == "demo"

    # 样本计数
    assert rep["counts"]["n_seeds"] == 4
    assert rep["counts"]["n_legal"] == 4

    # L5 在 --no-judge 下必须 unavailable（不是伪造 0 分）
    assert rep["L5_judge"]["available"] is False
    assert rep["L5_judge"]["reason"] == "judge_disabled"

    # 报告不提供总分
    assert "total_score" not in json.dumps(rep)


def test_demo_report_l1_l4_have_content(tmp_path):
    """demo 的 L1–L4 必须有真实内容（不是全 —）。"""
    from chopinote_bench import runner

    rep = runner.run_demo(tmp_path / "demo2", n_seeds=4, seed="demo2",
                          use_judge=False)
    l1 = rep["L1_legality"]
    assert l1["available"] is True
    assert l1["pass_rate"] is not None
    assert "has_notes" in l1["criteria"]

    l2 = rep["L2_distribution"]
    # demo 有参考集 → available；JS 有数值
    assert l2["available"] is True
    assert l2["mean_js"] is not None

    l3 = rep["L3_theory"]
    assert l3["available"] is True
    assert "parallel_fifths" in l3
    assert "ending_cadence" in l3
    # v1.1 乐理层三子块
    for block in ("harmony_stability", "tonal_stability", "motif_diversity"):
        assert block in l3, f"L3 缺子块 {block}"
    h = l3["harmony_stability"]
    assert h["available"] is True
    assert "chord_explainability" in h
    assert "functional_validity" in h
    t = l3["tonal_stability"]
    assert t["available"] is True
    assert "key_confidence" in t
    assert "out_of_key_step_rate" in t
    m = l3["motif_diversity"]
    assert m["available"] is True
    assert "motif_ttr" in m
    assert "sample_motif_js" in m

    l4 = rep["L4_continuation"]
    assert l4["available"] is True
    assert l4["n_pairs"] == 4
    assert l4["key_match_rate"] is not None
    assert "perceived_key_match_rate" in l4

    # v1.1 L2 新信号
    assert "pc_transition_js" in l2
    assert "duration_transition_js" in l2
    assert "pitch_distribution_overlap" in l2
    assert "duration_distribution_overlap" in l2
    assert l2["fmd"]["available"] is False
    assert l2["fmd"]["reason"] == "no_embedding_provider"


def test_bad_file_counts_as_failure_not_zero(tmp_path):
    """故意放一个坏文件：必须计入 failures，且合法样本的均值不含它。"""
    from chopinote_bench import runner

    out = tmp_path / "demo3"
    rep = runner.run_demo(out, n_seeds=3, seed="demo3", use_judge=False)

    # 先拿一份正常结果
    n_legal_expected = rep["counts"]["n_legal"]
    assert n_legal_expected == 3

    # 再手工把一个输出文件弄坏，重新评测
    sub = out / "submission"
    outputs = sorted((sub / "outputs").glob("*.musicxml"))
    assert outputs
    outputs[0].write_text("not a musicxml at all", encoding="utf-8")

    rep2 = runner.evaluate_submission(
        sub, out / "snapshot.json",
        seed_root=out / "seeds",
        reference_manifest=out / "reference" / "reference_manifest.jsonl",
        use_judge=False, out_dir=None, k_samples=1)
    assert rep2["counts"]["n_failed"] == 1
    assert rep2["counts"]["n_legal"] == 2
    assert rep2["counts"]["failure_rate"] == pytest.approx(1 / 3, abs=1e-3)
    failures = rep2["counts"]["failures"]
    assert failures and "parse_error" in failures[0]["reason"]


def test_l3_rule_failure_propagates_to_report(tmp_path, monkeypatch):
    """单条乐理规则抛异常 → 最终 report 标记 L3 incomplete，失败规则计数为 null。"""
    from chopinote_bench import runner
    from chopinote_bench import theory_rules as TR

    def boom(_score):
        raise RuntimeError("mock rule failure")

    boom.__name__ = "check_parallel_fifths_score"
    rules = [boom] + [r for r in TR.SCORE_RULES
                      if r.__name__ != "check_parallel_fifths_score"]
    monkeypatch.setattr(TR, "SCORE_RULES", rules)

    out = tmp_path / "broken_l3"
    rep = runner.run_demo(out, n_seeds=2, seed="broken", use_judge=False)

    l3 = rep["L3_theory"]
    assert l3["status"] == "incomplete"
    assert l3["complete"] is False
    assert l3["rule_integrity"]["rules_failed"] == 1
    assert l3["rule_integrity"]["failed_rules"] == ["parallel_fifths"]
    assert l3["rule_integrity"]["rule_coverage"] == pytest.approx(4 / 5)

    pf = l3["parallel_fifths"]
    assert pf["status"] == "error"
    assert pf["count"] is None
    assert pf["per_100_bars"] is None
    assert any(e["error_type"] == "RuntimeError" for e in pf["errors"])

    # 其余规则照常执行并有真实计数
    po = l3["parallel_octaves"]
    assert po["status"] == "ok"
    assert isinstance(po["count"], int)

    # 分层聚合的平行五度在规则失败时为 null（不是 0）
    for stratum in rep["per_stratum"].values():
        assert stratum["L3_parallel_fifths_per_100_bars"] is None

    md = (out / "report" / "report.md").read_text(encoding="utf-8")
    assert "L3 数据不完整" in md
    assert "parallel_fifths" in md
    assert "mock rule failure" in md

    loaded = json.loads(
        (out / "report" / "report.json").read_text(encoding="utf-8"))
    assert loaded["L3_theory"]["status"] == "incomplete"


def test_validation_error_on_broken_submission(tmp_path):
    """提交包缺文件 → ValidationError（不是静默低分）。"""
    from chopinote_bench import runner
    from chopinote_bench import synthetic as SYN
    from chopinote_bench.seeds import sample_seeds, write_snapshot
    from chopinote_bench.protocol import build_submission

    out = tmp_path / "bad"
    entries = SYN.build_synthetic_library(out / "seeds", n=2, seed="bad")
    snap = sample_seeds(entries, "v1.1", "bad", n=2)
    write_snapshot(snap, out / "snapshot.json")
    src = out / "x.musicxml"
    SYN.write_musicxml(SYN.generate_continuation("syn_0000", SYN.SeedSpec()), src)

    # 缺 seed（只给 1 个 seed 的样本，但快照要 2 个）
    bundle = build_submission([("syn_0000", 0, str(src))], snap,
                              {"model": "m", "sample_config": {
                                  "temperature": 0.9, "top_k": 50,
                                  "k_samples": 1}},
                              out / "sub", k_samples=1)
    with pytest.raises(runner.ValidationError):
        runner.evaluate_submission(bundle, out / "snapshot.json",
                                   seed_root=out / "seeds",
                                   use_judge=False, out_dir=None,
                                   k_samples=1)


def test_cli_seeds_generate_and_sample(tmp_path):
    """CLI: seeds generate-synthetic → seeds validate → seeds sample。"""
    out = tmp_path / "cli"
    base = [sys.executable, "-m", "chopinote_bench"]
    cwd = str(Path(__file__).resolve().parent.parent)

    p = subprocess.run(base + ["seeds", "generate-synthetic",
                               "--out", str(out / "seeds"), "--n", "6"],
                       capture_output=True, text=True, timeout=180, cwd=cwd)
    assert p.returncode == 0, p.stderr[-1500:]

    p = subprocess.run(base + ["seeds", "validate", "--manifest",
                               str(out / "seeds" / "manifest.jsonl"),
                               "--root", str(out / "seeds")],
                       capture_output=True, text=True, timeout=60, cwd=cwd)
    assert p.returncode == 0, p.stderr[-1500:]

    p = subprocess.run(base + ["seeds", "sample",
                               "--manifest", str(out / "seeds" / "manifest.jsonl"),
                               "--root", str(out / "seeds"),
                               "--salt", "cli-salt", "--n", "3",
                               "--out", str(out / "snap.json"),
                               "--no-files"],
                       capture_output=True, text=True, timeout=60, cwd=cwd)
    assert p.returncode == 0, p.stderr[-1500:]
    snap = json.loads((out / "snap.json").read_text(encoding="utf-8"))
    assert snap["n"] == 3
    assert snap["snapshot_sha256"]


def test_cli_bad_manifest_exit_code_2(tmp_path):
    """非法 manifest → 退出码 2。"""
    bad = tmp_path / "bad.jsonl"
    bad.write_text(json.dumps({
        "seed_id": "x", "source": "bogus", "file": "x.musicxml",
        "bars": 8, "strata": {"key": "H", "mode": "major",
                              "time_signature": "4/4",
                              "texture": "arpeggio", "density": "medium"},
        "license": "MIT", "attribution": "", "sha256": "", "reference_file": None,
    }) + "\n", encoding="utf-8")
    p = subprocess.run(
        [sys.executable, "-m", "chopinote_bench", "seeds", "validate",
         "--manifest", str(bad), "--no-files"],
        capture_output=True, text=True, timeout=60,
        cwd=str(Path(__file__).resolve().parent.parent))
    assert p.returncode == 2

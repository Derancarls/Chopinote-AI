"""Chopinote Bench — 提交包协议校验（纯 Python）。"""

import json

import pytest

from chopinote_bench import protocol as P
from chopinote_bench import seeds as S
from chopinote_bench.version import SAMPLES_PER_SEED


def _make_snapshot(seed_ids, salt="s", version="v1.1"):
    entries = []
    for sid in seed_ids:
        entries.append({
            "seed_id": sid, "source": "synthetic",
            "file": f"{sid}.musicxml", "bars": 4,
            "strata": {"key": "C", "mode": "major",
                       "time_signature": "4/4",
                       "texture": "arpeggio", "density": "medium"},
            "license": "CC0", "attribution": "t",
            "sha256": "a" * 64, "reference_file": None,
        })
    return S.sample_seeds(entries, version, salt, n=len(entries))


def _make_submission(tmp_path, snap, seed_ids, k=SAMPLES_PER_SEED,
                     extra=None):
    """写出一个合法提交包。"""
    out = tmp_path / "sub"
    (out / "outputs").mkdir(parents=True)
    declared = []
    for sid in seed_ids:
        for i in range(k):
            name = P.expected_output_name(sid, i)
            (out / "outputs" / name).write_text("<score/>")
            declared.append({"seed_id": sid, "k": i,
                             "file": f"outputs/{name}"})
    meta = {
        "benchmark_version": snap["benchmark_version"],
        "seeds_snapshot": snap["snapshot_sha256"],
        "selection_salt": snap["selection_salt"],
        "model": "test-model",
        "checkpoint": "step_1.pt",
        "code_commit": "abc1234",
        "sample_config": {"temperature": 0.9, "top_k": 50,
                          "k_samples": k},
        "outputs": declared,
    }
    if extra:
        meta.update(extra)
    (out / "submission.json").write_text(
        json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    return out


def test_valid_submission_passes(tmp_path):
    snap = _make_snapshot(["s1", "s2"])
    sub = _make_submission(tmp_path, snap, ["s1", "s2"])
    assert P.validate_submission(sub, snap) == []


def test_missing_submission_json(tmp_path):
    errs = P.validate_submission(tmp_path, None)
    assert errs and "submission.json" in errs[0]


def test_missing_required_field(tmp_path):
    snap = _make_snapshot(["s1"])
    sub = _make_submission(tmp_path, snap, ["s1"])
    meta = json.loads((sub / "submission.json").read_text())
    del meta["model"]
    (sub / "submission.json").write_text(json.dumps(meta))
    errs = P.validate_submission(sub, snap)
    assert any("缺少必填字段 model" in e for e in errs)


def test_snapshot_hash_mismatch_reported(tmp_path):
    snap = _make_snapshot(["s1"])
    sub = _make_submission(tmp_path, snap, ["s1"],
                           extra={"seeds_snapshot": "0" * 64})
    errs = P.validate_submission(sub, snap)
    assert any("seeds_snapshot" in e for e in errs)


def test_missing_output_file(tmp_path):
    snap = _make_snapshot(["s1"])
    sub = _make_submission(tmp_path, snap, ["s1"])
    (sub / "outputs" / P.expected_output_name("s1", 0)).unlink()
    errs = P.validate_submission(sub, snap)
    # 声明里有这个文件（名字齐全），但磁盘上缺失 → 报「文件不存在」
    assert any("文件不存在" in e for e in errs)


def test_extra_output_file(tmp_path):
    snap = _make_snapshot(["s1"])
    sub = _make_submission(tmp_path, snap, ["s1"])
    (sub / "outputs" / "bogus__k9.musicxml").write_text("<x/>")
    errs = P.validate_submission(sub, snap)
    assert any("多余样本" in e or "未在 submission.json 声明" in e for e in errs)


def test_missing_seed_outputs(tmp_path):
    snap = _make_snapshot(["s1", "s2"])
    sub = _make_submission(tmp_path, snap, ["s1"])
    errs = P.validate_submission(sub, snap)
    assert any("缺少 seed 的输出" in e for e in errs)


def test_extra_seed_not_in_snapshot(tmp_path):
    snap = _make_snapshot(["s1"])
    sub = _make_submission(tmp_path, snap, ["s1", "s99"])
    errs = P.validate_submission(sub, snap)
    assert any("快照外的 seed" in e for e in errs)


def test_bad_extension_rejected(tmp_path):
    snap = _make_snapshot(["s1"])
    sub = _make_submission(tmp_path, snap, ["s1"], k=1)
    name = P.expected_output_name("s1", 0)
    (sub / "outputs" / name).rename(sub / "outputs" / "x.xml")
    errs = P.validate_submission(sub, snap)
    assert any(".musicxml" in e or "缺少" in e for e in errs)


def test_benchmark_version_mismatch(tmp_path):
    snap = _make_snapshot(["s1"])
    sub = _make_submission(tmp_path, snap, ["s1"],
                           extra={"benchmark_version": "v0.9"})
    errs = P.validate_submission(sub, snap)
    assert any("benchmark_version" in e for e in errs)


def test_sample_config_requires_temperature_and_topk(tmp_path):
    snap = _make_snapshot(["s1"])
    sub = _make_submission(tmp_path, snap, ["s1"],
                           extra={"sample_config": {"k_samples": 4}})
    errs = P.validate_submission(sub, snap)
    assert any("temperature" in e for e in errs)
    assert any("top_k" in e for e in errs)


def test_build_submission_roundtrip(tmp_path):
    snap = _make_snapshot(["s1"])
    src = tmp_path / "src.musicxml"
    src.write_text("<score/>")
    out = tmp_path / "bundle"
    P.build_submission([("s1", 0, src)], snap,
                       {"model": "m", "sample_config": {
                           "temperature": 0.9, "top_k": 50, "k_samples": 1}},
                       out, k_samples=1)
    assert (out / "submission.json").exists()
    assert (out / "outputs" / P.expected_output_name("s1", 0)).exists()
    # k_samples=1，所以用 k_samples=1 校验应通过
    errs = P.validate_submission(out, snap, k_samples=1)
    assert errs == [], errs


def test_expected_outputs_naming():
    names = P.expected_outputs(["a", "b"], k_samples=2)
    assert names == ["a__k0.musicxml", "a__k1.musicxml",
                     "b__k0.musicxml", "b__k1.musicxml"]

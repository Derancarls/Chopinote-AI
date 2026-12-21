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


# ── 完整性与路径安全（协议必须自己拒绝，不靠 runner 后续报错）──


def _read_meta(sub):
    return json.loads((sub / "submission.json").read_text(encoding="utf-8"))


def _write_meta(sub, meta):
    (sub / "submission.json").write_text(
        json.dumps(meta, ensure_ascii=False), encoding="utf-8")


def _mutate_outputs(sub, fn):
    """改写 outputs 声明后重新落盘。"""
    meta = _read_meta(sub)
    fn(meta["outputs"])
    _write_meta(sub, meta)
    return sub


def _reject(sub, snap, needle, k_samples=None):
    errs = P.validate_submission(sub, snap, k_samples=k_samples)
    assert errs, "非法提交被放行"
    assert any(needle in e for e in errs), errs
    return errs


def test_duplicate_seed_k_rejected(tmp_path):
    snap = _make_snapshot(["s1"])
    sub = _make_submission(tmp_path, snap, ["s1"], k=2)
    _mutate_outputs(sub, lambda o: o.append(dict(o[0])))
    _reject(sub, snap, "重复声明 (seed_id='s1', k=0)")


def test_duplicate_file_rejected(tmp_path):
    """同一文件被两个不同的 (seed_id, k) 声明 —— 集合去重会掩盖它。"""
    snap = _make_snapshot(["s1"])
    sub = _make_submission(tmp_path, snap, ["s1"], k=2)
    dup = "outputs/" + P.expected_output_name("s1", 0)
    _mutate_outputs(sub, lambda o: o.__setitem__(
        1, {"seed_id": "s1", "k": 1, "file": dup}))
    _reject(sub, snap, "重复声明输出文件")


def _swap_k(outputs):
    """交换前两条声明的 k：文件名集合与 (seed, k) 集合各自都齐全，只有绑定错。"""
    outputs[0]["k"], outputs[1]["k"] = outputs[1]["k"], outputs[0]["k"]


def test_valid_name_with_wrong_k_rejected(tmp_path):
    """文件名合法（是某个 k 的规范名），但与声明的 k 不是同一个。"""
    snap = _make_snapshot(["s1"])
    sub = _make_submission(tmp_path, snap, ["s1"], k=2)
    _mutate_outputs(sub, _swap_k)
    errs = _reject(sub, snap, "不匹配")
    assert sum(1 for e in errs if "不匹配" in e) == 2, errs


def test_valid_seed_with_wrong_file_rejected(tmp_path):
    """seed 与 k 合法，但文件不是它的输出（文件真实存在）。"""
    snap = _make_snapshot(["s1"])
    sub = _make_submission(tmp_path, snap, ["s1"], k=1)
    (sub / "outputs" / "other.musicxml").write_text("<score/>")
    _mutate_outputs(sub, lambda o: o.__setitem__(0, {
        "seed_id": "s1", "k": 0, "file": "outputs/other.musicxml"}))
    _reject(sub, snap, "不匹配")


def test_swapped_files_between_seeds_rejected(tmp_path):
    """两个 seed 的文件互换：seed 集合与文件名集合各自都齐全，仍必须拒绝。"""
    snap = _make_snapshot(["s1", "s2"])
    sub = _make_submission(tmp_path, snap, ["s1", "s2"], k=1)
    meta = _read_meta(sub)
    by_seed = {e["seed_id"]: e for e in meta["outputs"]}
    by_seed["s1"]["file"], by_seed["s2"]["file"] = (
        by_seed["s2"]["file"], by_seed["s1"]["file"])
    _write_meta(sub, meta)

    errs = _reject(sub, snap, "不匹配")
    assert sum(1 for e in errs if "不匹配" in e) == 2, errs


def test_missing_k_rejected(tmp_path):
    snap = _make_snapshot(["s1"])
    sub = _make_submission(tmp_path, snap, ["s1"], k=1)
    _mutate_outputs(sub, lambda o: o[0].pop("k"))
    _reject(sub, snap, "条目缺 k")


@pytest.mark.parametrize("bad_k", [True, False])
def test_k_bool_rejected(tmp_path, bad_k):
    snap = _make_snapshot(["s1"])
    sub = _make_submission(tmp_path, snap, ["s1"], k=1)
    _mutate_outputs(sub, lambda o: o[0].__setitem__("k", bad_k))
    _reject(sub, snap, "必须是整数")


@pytest.mark.parametrize("bad_k", ["0", "k0", 0.0, 1.5, None, [0]])
def test_k_non_integer_rejected(tmp_path, bad_k):
    snap = _make_snapshot(["s1"])
    sub = _make_submission(tmp_path, snap, ["s1"], k=1)
    _mutate_outputs(sub, lambda o: o[0].__setitem__("k", bad_k))
    _reject(sub, snap, "必须是整数")


@pytest.mark.parametrize("bad_k", [-1, SAMPLES_PER_SEED, SAMPLES_PER_SEED + 5])
def test_k_out_of_range_rejected(tmp_path, bad_k):
    snap = _make_snapshot(["s1"])
    sub = _make_submission(tmp_path, snap, ["s1"])
    _mutate_outputs(sub, lambda o: o[0].__setitem__("k", bad_k))
    _reject(sub, snap, "超出范围")


def test_k_samples_conflict_rejected(tmp_path):
    """sample_config.k_samples 与显式 k_samples 不一致 → 拒绝，不静默取其一。"""
    snap = _make_snapshot(["s1"])
    sub = _make_submission(tmp_path, snap, ["s1"], k=2)
    _reject(sub, snap, "不一致", k_samples=4)


def test_filename_not_matching_naming_rule_rejected(tmp_path):
    snap = _make_snapshot(["s1"])
    sub = _make_submission(tmp_path, snap, ["s1"], k=1)
    (sub / "outputs" / "s1-k0.musicxml").write_text("<score/>")
    _mutate_outputs(sub, lambda o: o.__setitem__(0, {
        "seed_id": "s1", "k": 0, "file": "outputs/s1-k0.musicxml"}))
    _reject(sub, snap, "不匹配")


@pytest.mark.parametrize("bad_file", [
    "../secret.musicxml",
    "outputs/../../secret.musicxml",
    "./outputs/../secret.musicxml",
])
def test_path_traversal_rejected(tmp_path, bad_file):
    snap = _make_snapshot(["s1"])
    sub = _make_submission(tmp_path, snap, ["s1"], k=1)
    # 越界目标真实存在，证明拒绝不是因为文件缺失
    (tmp_path / "secret.musicxml").write_text("<score/>")
    _mutate_outputs(sub, lambda o: o[0].__setitem__("file", bad_file))
    _reject(sub, snap, "路径穿越")


def test_absolute_path_rejected(tmp_path):
    snap = _make_snapshot(["s1"])
    sub = _make_submission(tmp_path, snap, ["s1"], k=1)
    outside = tmp_path / "secret.musicxml"
    outside.write_text("<score/>")
    _mutate_outputs(sub, lambda o: o[0].__setitem__("file", str(outside)))
    _reject(sub, snap, "绝对路径")


def test_symlink_escape_rejected(tmp_path):
    """outputs/ 里的符号链接指向提交包之外 → 拒绝。"""
    snap = _make_snapshot(["s1"])
    sub = _make_submission(tmp_path, snap, ["s1"], k=1)
    outside = tmp_path / "secret.musicxml"
    outside.write_text("<score/>")
    target = sub / "outputs" / P.expected_output_name("s1", 0)
    target.unlink()
    target.symlink_to(outside)
    _reject(sub, snap, "符号链接逃逸")


def test_symlink_alias_inside_outputs_rejected(tmp_path):
    """符号链接指向 outputs/ 内另一个文件：同一内容被当作两个 (seed, k) 评分。"""
    snap = _make_snapshot(["s1"])
    sub = _make_submission(tmp_path, snap, ["s1"], k=2)
    alias = sub / "outputs" / P.expected_output_name("s1", 1)
    alias.unlink()
    alias.symlink_to(sub / "outputs" / P.expected_output_name("s1", 0))
    _reject(sub, snap, "符号链接别名")


def test_hardlink_alias_rejected(tmp_path):
    """硬链接别名：resolve() 看不出的同一 inode，同样内容被当作两个 (seed, k)。"""
    import os

    snap = _make_snapshot(["s1"])
    sub = _make_submission(tmp_path, snap, ["s1"], k=2)
    alias = sub / "outputs" / P.expected_output_name("s1", 1)
    alias.unlink()
    os.link(sub / "outputs" / P.expected_output_name("s1", 0), alias)
    _reject(sub, snap, "硬链接")


def test_hardlink_to_outside_file_rejected(tmp_path):
    """硬链接指向提交包外的文件（同一 inode，内容可被包外替换）。"""
    import os

    snap = _make_snapshot(["s1"])
    sub = _make_submission(tmp_path, snap, ["s1"], k=1)
    outside = tmp_path / "secret.musicxml"
    outside.write_text("<score/>")
    target = sub / "outputs" / P.expected_output_name("s1", 0)
    target.unlink()
    os.link(outside, target)
    _reject(sub, snap, "硬链接")


def test_outputs_dir_symlinked_outside_rejected(tmp_path):
    """outputs/ 目录本身是符号链接，指向提交包之外 → 拒绝。"""
    snap = _make_snapshot(["s1"])
    sub = _make_submission(tmp_path, snap, ["s1"], k=1)
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    for p in (sub / "outputs").iterdir():
        p.rename(outside / p.name)
    (sub / "outputs").rmdir()
    (sub / "outputs").symlink_to(outside)
    _reject(sub, snap, "符号链接逃逸")


def test_directory_in_place_of_output_rejected(tmp_path):
    snap = _make_snapshot(["s1"])
    sub = _make_submission(tmp_path, snap, ["s1"], k=1)
    target = sub / "outputs" / P.expected_output_name("s1", 0)
    target.unlink()
    target.mkdir()
    errs = P.validate_submission(sub, snap)
    assert errs, "目录冒充输出文件被放行"


# ── 不可信内容必须「干净拒绝」而不是崩溃 ──


def test_non_utf8_submission_json_rejected(tmp_path):
    snap = _make_snapshot(["s1"])
    sub = _make_submission(tmp_path, snap, ["s1"], k=1)
    (sub / "submission.json").write_bytes(b'{"model": "\xff\xfe"}')
    errs = P.validate_submission(sub, snap)
    assert errs and "UTF-8" in errs[0]


def test_deeply_nested_json_rejected(tmp_path):
    snap = _make_snapshot(["s1"])
    sub = _make_submission(tmp_path, snap, ["s1"], k=1)
    text = (sub / "submission.json").read_text(encoding="utf-8").rstrip()
    assert text.endswith("}")
    raw = text[:-1] + ', "extra": ' + "[" * 100_000 + "]" * 100_000 + "}"
    (sub / "submission.json").write_text(raw, encoding="utf-8")
    errs = P.validate_submission(sub, snap)
    assert errs and "嵌套过深" in errs[0]


def test_seed_id_with_nul_byte_rejected(tmp_path):
    snap = _make_snapshot(["s1"])
    sub = _make_submission(tmp_path, snap, ["s1"], k=1)
    _mutate_outputs(sub, lambda o: o[0].__setitem__("seed_id", "s1\x00evil"))
    errs = P.validate_submission(sub, snap)
    assert errs, "含 NUL 的 seed_id 被放行"


def test_overlong_seed_id_rejected(tmp_path):
    snap = _make_snapshot(["s1"])
    sub = _make_submission(tmp_path, snap, ["s1"], k=1)
    _mutate_outputs(sub, lambda o: o[0].__setitem__("seed_id", "x" * 5000))
    errs = P.validate_submission(sub, snap)
    assert errs, "超长 seed_id 被放行"


def test_symlink_loop_rejected(tmp_path):
    """自指符号链接：resolve() 会抛 RuntimeError，必须转成校验错误。"""
    snap = _make_snapshot(["s1"])
    sub = _make_submission(tmp_path, snap, ["s1"], k=1)
    target = sub / "outputs" / P.expected_output_name("s1", 0)
    target.unlink()
    target.symlink_to(target)
    errs = P.validate_submission(sub, snap)
    assert errs, "符号链接环被放行"


def test_outputs_symlink_loop_rejected(tmp_path):
    snap = _make_snapshot(["s1"])
    sub = _make_submission(tmp_path, snap, ["s1"], k=1)
    outputs = sub / "outputs"
    for p in outputs.iterdir():
        p.unlink()
    outputs.rmdir()
    outputs.symlink_to(outputs)
    errs = P.validate_submission(sub, snap)
    assert errs, "outputs/ 符号链接环被放行"


def test_k_completeness_enforced_without_snapshot(tmp_path):
    """没有快照时，k=0..K-1 齐全性同样要校验（未声明 k_samples → 协议默认 K）。"""
    snap = _make_snapshot(["s1"])
    sub = _make_submission(tmp_path, snap, ["s1"], k=1)
    meta = _read_meta(sub)
    del meta["sample_config"]["k_samples"]
    _write_meta(sub, meta)
    errs = P.validate_submission(sub, None)
    assert any("缺 k=" in e for e in errs), errs


def test_binding_enforced_without_snapshot(tmp_path):
    """没有快照可核对时，三者绑定同样必须成立（不静默放行）。"""
    snap = _make_snapshot(["s1"])
    sub = _make_submission(tmp_path, snap, ["s1"], k=2)
    _mutate_outputs(sub, _swap_k)
    errs = P.validate_submission(sub, None)
    assert any("不匹配" in e for e in errs), errs


def test_validated_outputs_are_uniquely_bound(tmp_path):
    """通过校验的规范化结果：每个 (seed_id, k) 唯一、文件与路径一一对应。"""
    snap = _make_snapshot(["s1", "s2"])
    sub = _make_submission(tmp_path, snap, ["s1", "s2"], k=2)
    validated = P.load_validated_submission(sub, snap)

    assert validated.k_samples == 2
    out_root = (sub / "outputs").resolve()
    pairs = [(o.seed_id, o.k) for o in validated.outputs]
    assert len(pairs) == len(set(pairs)) == 4
    for o in validated.outputs:
        assert o.file == P.expected_output_path(o.seed_id, o.k)
        assert o.path == out_root / P.expected_output_name(o.seed_id, o.k)
        assert o.path.is_relative_to(out_root)
        assert o.path.is_file()


def test_load_validated_submission_raises_on_invalid(tmp_path):
    snap = _make_snapshot(["s1"])
    sub = _make_submission(tmp_path, snap, ["s1"], k=1)
    _mutate_outputs(sub, lambda o: o[0].__setitem__("k", True))
    with pytest.raises(P.SubmissionValidationError) as exc:
        P.load_validated_submission(sub, snap)
    assert any("必须是整数" in e for e in exc.value.errors)


def test_duplicate_outputs_never_reach_runner(tmp_path):
    """重复声明必须在评分前被拒：runner 不消费未经验证的原始 outputs。"""
    from chopinote_bench import runner
    from chopinote_bench.seeds import write_snapshot

    snap = _make_snapshot(["s1"])
    sub = _make_submission(tmp_path, snap, ["s1"], k=2)
    snap_path = tmp_path / "snapshot.json"
    write_snapshot(snap, snap_path)

    _mutate_outputs(sub, lambda o: o.append(dict(o[0])))

    with pytest.raises(runner.ValidationError) as exc:
        runner.evaluate_submission(sub, snap_path, use_judge=False,
                                   out_dir=None, k_samples=2)
    assert any("重复声明" in e for e in exc.value.errors)


def test_runner_consumes_validated_outputs(tmp_path):
    """合法提交：runner 拿到的是规范化清单，条数与协议期望一致。"""
    from chopinote_bench import runner
    from chopinote_bench.seeds import write_snapshot

    snap = _make_snapshot(["s1", "s2"])
    sub = _make_submission(tmp_path, snap, ["s1", "s2"], k=2)
    snap_path = tmp_path / "snapshot.json"
    write_snapshot(snap, snap_path)

    _, validated = runner._load_snapshot_and_submission(sub, snap_path)
    assert validated.k_samples == 2
    assert len(validated.outputs) == 4
    assert {(o.seed_id, o.k) for o in validated.outputs} == {
        (sid, k) for sid in ("s1", "s2") for k in (0, 1)}

"""``outputs/`` 内符号链接目录的完整性检查回归测试。

修复前：递归扫描用 ``entry.is_dir(follow_symlinks=False)``，它对 symlink 目录
返回 False，于是既不进入也不报错 —— 目录里的 ``.musicxml`` 对「未声明输出」
检查完全隐身（scan 不跟随，但 audit 的 glob 可能跟随）。

这里验证 Protocol **明确拒绝**符号链接目录，而不是仅仅「没扫描到里面的文件」，
并确认普通嵌套目录的行为不受影响。
"""

import os

import pytest

from chopinote_bench import protocol as P
from chopinote_bench import seeds as S
from chopinote_bench.version import SAMPLES_PER_SEED


# ── fixture ───────────────────────────────────────────────────


def _make_snapshot(seed_ids, salt="s", version="v1.1"):
    entries = [{
        "seed_id": sid, "source": "synthetic",
        "file": f"{sid}.musicxml", "bars": 4,
        "strata": {"key": "C", "mode": "major", "time_signature": "4/4",
                   "texture": "arpeggio", "density": "medium"},
        "license": "CC0", "attribution": "t",
        "sha256": "a" * 64, "reference_file": None,
    } for sid in seed_ids]
    return S.sample_seeds(entries, version, salt, n=len(entries))


def _make_submission(tmp_path, snap, seed_ids, k=1):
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
        "model": "test-model", "checkpoint": "step_1.pt",
        "code_commit": "abc1234",
        "sample_config": {"temperature": 0.9, "top_k": 50, "k_samples": k},
        "outputs": declared,
    }
    import json
    (out / "submission.json").write_text(
        json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    return out


def _symlink_supported(tmp_path):
    """平台不支持创建符号链接时返回 False（测试应 skip，而不是随机失败）。"""
    probe = tmp_path / "_symlink_probe"
    try:
        probe.symlink_to(tmp_path)
    except (OSError, NotImplementedError, AttributeError):
        return False
    try:
        probe.unlink()
    except OSError:
        pass
    return True


@pytest.fixture
def symlink_ok(tmp_path):
    if not _symlink_supported(tmp_path):
        pytest.skip("当前平台不支持创建符号链接")
    return True


def _outside_dir(tmp_path, name="outside"):
    d = tmp_path / name
    d.mkdir()
    (d / "hidden.musicxml").write_text("<undeclared/>")
    return d


SYMLINK_DIR_NEEDLE = "不允许符号链接目录"


# ── 明确拒绝符号链接目录 ─────────────────────────────────────


def test_symlink_dir_at_outputs_root_rejected(tmp_path, symlink_ok):
    """outputs/ 根目录下存在符号链接目录 → 明确拒绝。"""
    snap = _make_snapshot(["s1"])
    sub = _make_submission(tmp_path, snap, ["s1"])
    (sub / "outputs" / "linkdir").symlink_to(
        _outside_dir(tmp_path), target_is_directory=True)

    errs = P.validate_submission(sub, snap)
    assert errs, "符号链接目录被放行"
    assert any(SYMLINK_DIR_NEEDLE in e for e in errs), errs
    # 错误信息必须指出具体违规路径
    assert any("linkdir" in e for e in errs), errs


def test_symlink_dir_in_nested_dir_rejected(tmp_path, symlink_ok):
    """普通嵌套目录里的符号链接目录 → 同样明确拒绝。"""
    snap = _make_snapshot(["s1"])
    sub = _make_submission(tmp_path, snap, ["s1"])
    nested = sub / "outputs" / "nested"
    nested.mkdir()
    (nested / "deep").symlink_to(_outside_dir(tmp_path, "outside2"),
                                 target_is_directory=True)

    errs = P.validate_submission(sub, snap)
    assert errs, "嵌套的符号链接目录被放行"
    assert any(SYMLINK_DIR_NEEDLE in e for e in errs), errs
    assert any("nested/deep" in e.replace("\\", "/") for e in errs), errs


def test_symlink_dir_pointing_outside_outputs_rejected(tmp_path, symlink_ok):
    """指向 outputs/ 之外（提交包外）的符号链接目录 → 拒绝。"""
    snap = _make_snapshot(["s1"])
    sub = _make_submission(tmp_path, snap, ["s1"])
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    (outside / "leak.musicxml").write_text("<undeclared/>")
    (sub / "outputs" / "escape").symlink_to(outside, target_is_directory=True)

    errs = P.validate_submission(sub, snap)
    assert any(SYMLINK_DIR_NEEDLE in e for e in errs), errs
    assert any("escape" in e for e in errs), errs


def test_symlink_dir_with_undeclared_musicxml_rejected(tmp_path, symlink_ok):
    """符号链接目录里藏着未声明 .musicxml → 必须拒绝，而不是静默漏报。"""
    snap = _make_snapshot(["s1"])
    sub = _make_submission(tmp_path, snap, ["s1"])
    hidden = _outside_dir(tmp_path, "hidden_dir")
    assert (hidden / "hidden.musicxml").exists()
    (sub / "outputs" / "sneaky").symlink_to(hidden, target_is_directory=True)

    errs = P.validate_submission(sub, snap)
    assert any(SYMLINK_DIR_NEEDLE in e for e in errs), errs
    assert any("sneaky" in e for e in errs), errs


def test_symlink_dir_pointing_inside_outputs_also_rejected(tmp_path, symlink_ok):
    """指向 outputs/ 内部的符号链接目录同样拒绝（不做跟随递归）。"""
    snap = _make_snapshot(["s1"])
    sub = _make_submission(tmp_path, snap, ["s1"])
    real = sub / "outputs" / "real"
    real.mkdir()
    (real / "inner.musicxml").write_text("<undeclared/>")
    (sub / "outputs" / "alias").symlink_to(real, target_is_directory=True)

    errs = P.validate_submission(sub, snap)
    assert any(SYMLINK_DIR_NEEDLE in e for e in errs), errs
    assert any("alias" in e for e in errs), errs


def test_dangling_symlink_dir_rejected(tmp_path, symlink_ok):
    """悬空符号链接目录（目标不存在）也必须拒绝。"""
    snap = _make_snapshot(["s1"])
    sub = _make_submission(tmp_path, snap, ["s1"])
    (sub / "outputs" / "dangling").symlink_to(
        tmp_path / "does_not_exist", target_is_directory=True)

    errs = P.validate_submission(sub, snap)
    assert any(SYMLINK_DIR_NEEDLE in e for e in errs), errs
    assert any("dangling" in e for e in errs), errs


def test_symlink_dir_loop_rejected(tmp_path, symlink_ok):
    """自指符号链接目录 → 拒绝，且不因跟随而无限递归。"""
    snap = _make_snapshot(["s1"])
    sub = _make_submission(tmp_path, snap, ["s1"])
    loop = sub / "outputs" / "loop"
    loop.symlink_to(loop, target_is_directory=True)

    errs = P.validate_submission(sub, snap)
    assert any(SYMLINK_DIR_NEEDLE in e for e in errs), errs


def test_deeply_nested_symlink_dir_rejected(tmp_path, symlink_ok):
    """多层普通目录深处的符号链接目录同样被拒（深度上限内）。"""
    snap = _make_snapshot(["s1"])
    sub = _make_submission(tmp_path, snap, ["s1"])
    deep = sub / "outputs" / "a" / "b" / "c"
    deep.mkdir(parents=True)
    (deep / "deep_link").symlink_to(_outside_dir(tmp_path, "out3"),
                                    target_is_directory=True)

    errs = P.validate_submission(sub, snap)
    assert any(SYMLINK_DIR_NEEDLE in e for e in errs), errs
    assert any("deep_link" in e for e in errs), errs


def test_load_validated_submission_rejects_symlink_dir(tmp_path, symlink_ok):
    """规范化入口同样拒绝：runner 拿不到含 symlink 目录的清单。"""
    snap = _make_snapshot(["s1"])
    sub = _make_submission(tmp_path, snap, ["s1"])
    (sub / "outputs" / "linkdir").symlink_to(
        _outside_dir(tmp_path), target_is_directory=True)

    with pytest.raises(P.SubmissionValidationError) as exc:
        P.load_validated_submission(sub, snap)
    assert any(SYMLINK_DIR_NEEDLE in e for e in exc.value.errors)


# ── 普通目录 / 合法文件行为不变 ──────────────────────────────


def test_plain_nested_directory_still_scanned(tmp_path):
    """普通嵌套目录照常递归扫描：其中的未声明 .musicxml 仍被报出。"""
    snap = _make_snapshot(["s1"])
    sub = _make_submission(tmp_path, snap, ["s1"])
    nested = sub / "outputs" / "nested"
    nested.mkdir()
    (nested / "extra.musicxml").write_text("<undeclared/>")

    errs = P.validate_submission(sub, snap)
    assert any("未在 submission.json 声明" in e for e in errs), errs
    assert any("nested/extra.musicxml" in e.replace("\\", "/")
               for e in errs), errs
    assert not any(SYMLINK_DIR_NEEDLE in e for e in errs), errs


def test_plain_nested_directory_without_violation_passes(tmp_path):
    """普通嵌套目录里只有非 .musicxml 文件 → 合法提交照常通过。"""
    snap = _make_snapshot(["s1"])
    sub = _make_submission(tmp_path, snap, ["s1"])
    nested = sub / "outputs" / "nested"
    nested.mkdir()
    (nested / "notes.txt").write_text("x")

    assert P.validate_submission(sub, snap) == []


def test_deeply_nested_plain_dirs_still_scanned(tmp_path):
    snap = _make_snapshot(["s1"])
    sub = _make_submission(tmp_path, snap, ["s1"])
    deep = sub / "outputs" / "a" / "b" / "c"
    deep.mkdir(parents=True)
    (deep / "hidden.musicxml").write_text("<undeclared/>")

    errs = P.validate_submission(sub, snap)
    assert any("未在 submission.json 声明" in e for e in errs), errs
    assert not any(SYMLINK_DIR_NEEDLE in e for e in errs), errs


def test_valid_submission_unaffected(tmp_path):
    """完全合法的提交包行为不变。"""
    snap = _make_snapshot(["s1", "s2"])
    sub = _make_submission(tmp_path, snap, ["s1", "s2"], k=SAMPLES_PER_SEED)
    assert P.validate_submission(sub, snap) == []


def test_symlink_file_checks_still_apply(tmp_path, symlink_ok):
    """符号链接文件的既有检查不受影响（逃逸 / 别名仍被拒）。"""
    snap = _make_snapshot(["s1"])
    sub = _make_submission(tmp_path, snap, ["s1"], k=1)
    outside = tmp_path / "secret.musicxml"
    outside.write_text("<score/>")
    target = sub / "outputs" / P.expected_output_name("s1", 0)
    target.unlink()
    target.symlink_to(outside)

    errs = P.validate_submission(sub, snap)
    assert any("符号链接逃逸" in e for e in errs), errs


def test_undeclared_symlink_file_still_reported(tmp_path, symlink_ok):
    """未声明的符号链接 .musicxml 仍按未声明报出。"""
    snap = _make_snapshot(["s1"])
    sub = _make_submission(tmp_path, snap, ["s1"], k=1)
    outside = tmp_path / "rogue.musicxml"
    outside.write_text("<x/>")
    (sub / "outputs" / "rogue.musicxml").symlink_to(outside)

    errs = P.validate_submission(sub, snap)
    assert any("未在 submission.json 声明" in e for e in errs), errs
    assert not any(SYMLINK_DIR_NEEDLE in e for e in errs), errs


def test_hardlink_checks_still_apply(tmp_path):
    """硬链接检查不受影响。"""
    snap = _make_snapshot(["s1"])
    sub = _make_submission(tmp_path, snap, ["s1"], k=2)
    alias = sub / "outputs" / P.expected_output_name("s1", 1)
    alias.unlink()
    os.link(sub / "outputs" / P.expected_output_name("s1", 0), alias)

    errs = P.validate_submission(sub, snap)
    assert any("硬链接" in e for e in errs), errs


def test_canonical_path_validation_unaffected(tmp_path):
    """声明路径的 canonical 校验不受影响（文件名与 (seed, k) 必须匹配）。"""
    import json
    snap = _make_snapshot(["s1"])
    sub = _make_submission(tmp_path, snap, ["s1"], k=2)
    meta = json.loads((sub / "submission.json").read_text(encoding="utf-8"))
    meta["outputs"][0]["k"], meta["outputs"][1]["k"] = (
        meta["outputs"][1]["k"], meta["outputs"][0]["k"])
    (sub / "submission.json").write_text(
        json.dumps(meta, ensure_ascii=False), encoding="utf-8")

    errs = P.validate_submission(sub, snap)
    assert any("不匹配" in e for e in errs), errs


# ── 平台不支持 symlink 时 skip ───────────────────────────────


def test_symlink_probe_helper_reports_support(tmp_path):
    """探测函数本身必须返回布尔值，不抛异常。"""
    assert isinstance(_symlink_supported(tmp_path), bool)

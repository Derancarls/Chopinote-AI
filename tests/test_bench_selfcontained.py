"""Chopinote Bench 自包含守卫（纯 Python，可在 contracts job 运行）。

Benchmark 是**公开评测标准**：必须能脱离主体仓库独立安装/运行，主体代码
（``chopinote_abc`` / ``chopinote_model`` / ``chopinote_dataset``）一旦改动
不得改变 bench 的分数。这些测试把这条原则变成 CI 强制约束：

1. ``chopinote_bench`` 的任何模块**不得 import** 本仓库其他包
2. 不得读取仓库内数据路径（``data/``、``experiments/``、``checkpoints/``）
3. bench 自有 IR / 乐理规则必须可用（不依赖主体）
4. 不依赖 numpy 的纯 Python 逻辑仍可用（AUC 才需要 numpy，且可选）
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import pytest

BENCH_DIR = Path(__file__).resolve().parent.parent / "chopinote_bench"

FORBIDDEN_PACKAGES = (
    "chopinote_abc",
    "chopinote_model",
    "chopinote_dataset",
    "chopinote_cli",
    "chopinote_evaluator",
)


def _iter_py_files():
    return sorted(BENCH_DIR.rglob("*.py"))


def _imported_names(tree: ast.AST):
    """AST 里所有 import 的模块名（含 ``from X import Y`` 的 X）。"""
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                names.add(a.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            if node.module and node.level == 0:
                names.add(node.module.split(".")[0])
            elif node.module and node.level > 0:
                # 相对 import 到 bench 自身：当 level 大于 1 时可能越界
                pass
    return names


def test_bench_does_not_import_repo_packages():
    """bench 任何模块不得 import 本仓库其他包（自包含的核心约束）。"""
    violations = []
    for f in _iter_py_files():
        tree = ast.parse(f.read_text(encoding="utf-8"))
        names = _imported_names(tree)
        bad = sorted(names & set(FORBIDDEN_PACKAGES))
        if bad:
            violations.append(f"{f.relative_to(BENCH_DIR.parent)}: {bad}")
    assert not violations, (
        "chopinote_bench 出现了对主体包的 import（破坏自包含）:\n"
        + "\n".join(violations))


def test_bench_relative_imports_do_not_escape_package():
    """相对 import 的 level 不得越出 chopinote_bench（``level > 1`` 会到仓库根）。"""
    violations = []
    for f in _iter_py_files():
        tree = ast.parse(f.read_text(encoding="utf-8"))
        depth = len(f.relative_to(BENCH_DIR.parent).parts) - 1  # 包内层数
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.level > 0:
                if node.level > depth:
                    violations.append(
                        f"{f.relative_to(BENCH_DIR.parent)}: level={node.level} "
                        f"超过包深度 {depth}")
    assert not violations, "\n".join(violations)


def test_bench_has_no_repo_data_path_references():
    """bench 代码里不得出现对仓库数据的硬编码路径引用。

    docstring 里提到路径是允许的（说明为什么不能读），只看**字符串常量**。
    """
    offending_tokens = ("data/", "experiments/", "checkpoints/", "tokens_v4")
    violations = []
    for f in _iter_py_files():
        tree = ast.parse(f.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                v = node.value
                if any(tok in v for tok in offending_tokens):
                    # 允许 docstring / 说明性字符串
                    violations.append(
                        f"{f.relative_to(BENCH_DIR.parent)}: {v[:80]!r}")
    assert not violations, (
        "chopinote_bench 出现仓库数据路径引用（应通过显式参数传入）:\n"
        + "\n".join(violations))


def test_bench_theory_rules_import_without_repo_packages():
    """bench 的乐理规则模块必须可独立导入（不依赖主体包，也不依赖 music21）。"""
    from chopinote_bench import theory_rules

    assert len(theory_rules.SCORE_RULES) == 5
    assert hasattr(theory_rules, "Violation")
    assert hasattr(theory_rules, "separate_voices")
    # 规则表里的都是 bench 自己的函数（不是从 chopinote_abc 来的）
    for rule in theory_rules.SCORE_RULES:
        assert rule.__module__ == "chopinote_bench.theory_rules", (
            f"{rule.__name__} 来自 {rule.__module__}（应自包含）")


@pytest.mark.music21
def test_bench_ir_import_without_repo_packages():
    """bench 的 IR 模块可独立导入（只依赖 music21，不依赖主体包）。"""
    from chopinote_bench import ir

    assert hasattr(ir, "Score") and hasattr(ir, "Measure") and hasattr(ir, "Note")
    assert hasattr(ir, "parse_musicxml") and hasattr(ir, "parse_musicxml_string")
    # dataclass 字段齐全（与主体 parser 同名同义）
    note = ir.Note(pitch=60, onset=0.0, duration=1.0, duration_ticks=480,
                   velocity=64, voice=1, staff=1, is_rest=False,
                   is_tie_start=False, is_tie_stop=False)
    assert note.pitch == 60 and note.is_rest is False


def test_bench_score_uses_local_ir():
    """``score.load_score`` 应通过 bench 自己的 ``ir`` 解析，不 import 主体。"""
    import inspect

    from chopinote_bench import score as bench_score

    src = inspect.getsource(bench_score)
    assert "from .ir import" in src or "from chopinote_bench.ir import" in src
    assert "chopinote_abc" not in src


def test_bench_theory_uses_local_rules():
    """L3 应调用 bench 自己的规则表，不 import ``chopinote_abc.constraints``。"""
    import inspect

    from chopinote_bench.metrics import theory

    src = inspect.getsource(theory)
    assert "theory_rules" in src
    assert "from chopinote_abc" not in src


def test_bench_no_numpy_required_for_pure_modules():
    """纯 Python 模块（含 v1.1 乐理层）不得在顶层 import numpy。

    只有 AUC（metrics/auc.py）与 FMD（metrics/fmd.py）可以在函数内延迟
    import numpy。
    """
    pure = (
        "features.py", "report.py", "protocol.py", "seeds.py",
        "metrics/beatgrid.py", "metrics/chords.py", "metrics/tonality.py",
        "metrics/motif_metrics.py", "metrics/transitions.py",
        "metrics/legality.py", "metrics/theory.py",
        "metrics/continuation.py", "metrics/distribution.py",
    )
    for name in pure:
        f = BENCH_DIR / name
        tree = ast.parse(f.read_text(encoding="utf-8"))
        top_imports = set()
        for node in tree.body:
            if isinstance(node, ast.Import):
                top_imports |= {a.name.split(".")[0] for a in node.names}
            elif isinstance(node, ast.ImportFrom) and node.module:
                top_imports.add(node.module.split(".")[0])
        assert "numpy" not in top_imports, f"{name} 顶层不应 import numpy"


def test_bench_package_is_standalone_copyable(tmp_path):
    """把 chopinote_bench/ 单独拷出去，仍能 import 核心纯 Python 模块。

    模拟「第三方只拿到 bench 包」的最坏情况：不提供主体仓库的其他包。
    """
    import shutil
    import subprocess

    dst = tmp_path / "chopinote_bench"
    shutil.copytree(BENCH_DIR, dst)
    # 去掉缓存
    for pycache in dst.rglob("__pycache__"):
        shutil.rmtree(pycache, ignore_errors=True)

    env = {"PYTHONPATH": str(tmp_path), "PATH": "/usr/bin:/bin"}
    code = (
        "import chopinote_bench as B;"
        "from chopinote_bench import seeds, protocol, report, features;"
        "from chopinote_bench.metrics import auc, legality, theory, continuation;"
        "print(B.BENCHMARK_VERSION)"
    )
    proc = subprocess.run([sys.executable, "-c", code], env=env,
                          capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, (
        f"独立拷贝的 bench 无法 import:\n{proc.stderr[-2000:]}")
    assert "v1.1" in proc.stdout

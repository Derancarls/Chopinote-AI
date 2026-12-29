"""``chopinote-bench`` 命令行入口。

退出码:
  0  成功
  2  校验错误（manifest / snapshot / submission）
  3  需要 LLM 裁判但不可用（缺 API key 等）
"""

from __future__ import annotations

import argparse
import json
import sys
from .version import BENCHMARK_VERSION


def _print_errors(errors: list[str], header: str) -> int:
    print(f"✗ {header}（{len(errors)} 个问题）:", file=sys.stderr)
    for e in errors[:40]:
        print(f"  - {e}", file=sys.stderr)
    if len(errors) > 40:
        print(f"  … 共 {len(errors)} 条", file=sys.stderr)
    return 2


# ── seeds ────────────────────────────────────────────────────


def _load_callable(spec: str):
    """加载 ``module:function`` 形式的可调用对象（用于 --embedding-provider）。"""
    if ":" not in spec:
        raise ValueError("格式应为 module:function")
    mod_name, func_name = spec.rsplit(":", 1)
    import importlib
    mod = importlib.import_module(mod_name)
    fn = getattr(mod, func_name)
    if not callable(fn):
        raise ValueError(f"{spec} 不是可调用对象")
    return fn


def _cmd_seeds_validate(args) -> int:
    from . import seeds as S

    entries = S.load_manifest(args.manifest)
    errs = S.validate_manifest(
        entries, root=args.root, require_files=not args.no_files,
        allow_reference=args.allow_reference)
    if errs:
        return _print_errors(errs, "manifest 校验失败")
    print(f"✓ manifest 校验通过: {len(entries)} 条")
    return 0


def _cmd_seeds_sample(args) -> int:
    from . import seeds as S

    entries = S.load_manifest(args.manifest)
    errs = S.validate_manifest(
        entries, root=args.root, require_files=not args.no_files,
        allow_reference=args.allow_reference)
    if errs:
        return _print_errors(errs, "manifest 校验失败（不抽样）")
    quotas = {}
    for item in (args.quota or []):
        if "=" not in item:
            print(f"✗ --quota 格式应为 key=quota: {item}", file=sys.stderr)
            return 2
        k, v = item.rsplit("=", 1)
        quotas[k] = int(v)
    snap = S.sample_seeds(entries, args.bench_version, args.salt, n=args.n,
                          quotas=quotas or None)
    S.write_snapshot(snap, args.out)
    print(f"✓ 抽样完成: n={snap['n']} / 候选 {len(entries)}")
    print(f"  snapshot_sha256: {snap['snapshot_sha256']}")
    print(f"  已写出: {args.out}")
    return 0


def _cmd_seeds_generate_synthetic(args) -> int:
    try:
        from . import synthetic as SYN
    except ImportError as e:
        print(f"✗ 合成 seed 需要 music21: {e}", file=sys.stderr)
        return 2
    manifest = SYN.build_synthetic_library(args.out, args.n,
                                           seed=args.seed)
    print(f"✓ 生成合成 seed: {len(manifest)} 条 → {args.out}/manifest.jsonl")
    return 0


def _cmd_seeds_import_pd(args) -> int:
    try:
        from . import seeds_pd as PD
    except ImportError as e:
        print(f"✗ 导入 PD 乐谱需要 music21: {e}", file=sys.stderr)
        return 2
    entries, errs = PD.import_pd_folder(
        args.dir, out_dir=args.out, license=args.license,
        attribution=args.attribution, prefix=args.prefix)
    if errs:
        return _print_errors(errs, "导入失败")
    print(f"✓ 导入 {len(entries)} 条 → {args.out}/manifest.jsonl")
    return 0


# ── submission ───────────────────────────────────────────────


def _cmd_submission_validate(args) -> int:
    from . import protocol as P
    from . import seeds as S

    snap = S.load_snapshot(args.snapshot) if args.snapshot else None
    errs = P.validate_submission(args.dir, snap,
                                 k_samples=args.k_samples)
    if errs:
        return _print_errors(errs, "提交包校验失败")
    print("✓ 提交包校验通过")
    return 0


# ── evaluate / demo / judge / audit ───────────────────────────


def _cmd_evaluate(args) -> int:
    from . import runner

    embedding_provider = None
    if getattr(args, "embedding_provider", None):
        try:
            embedding_provider = _load_callable(args.embedding_provider)
        except Exception as e:  # noqa: BLE001
            print(f"✗ 无法加载 embedding provider: {e}", file=sys.stderr)
            return 2

    try:
        report = runner.evaluate_submission(
            args.submission,
            args.snapshot,
            reference_manifest=args.reference_manifest,
            reference_corpus=args.reference_corpus,
            judge_config=args.judge_config,
            use_judge=not args.no_judge,
            judge_k=args.judge_k,
            max_judge_calls=args.max_judge_calls,
            out_dir=args.out,
            internal=args.internal,
            embedding_provider=embedding_provider,
            judge_mode=getattr(args, "judge_mode", "single"),
        )
    except runner.ValidationError as e:
        return _print_errors(list(e.errors), "提交包校验失败")
    except runner.JudgeUnavailableError as e:
        print(f"✗ 需要 LLM 裁判但不可用: {e}", file=sys.stderr)
        return 3
    print(f"✓ 评测完成 → {args.out}/report.json, report.md")
    counts = report.get("counts", {})
    print(f"  样本: {counts.get('n_legal')}/{counts.get('n_expected')} 合法, "
          f"失败率 {counts.get('failure_rate')}")
    return 0


def _cmd_baselines(args) -> int:
    """W3.3: 用 `make_baseline_outputs` 生成基线提交包。

    此前 `chopinote_bench/baselines.py::make_baseline_outputs` **没有任何
    调用方** —— 基线续写代码在仓库里存在，但既没有 CLI 也没有评测入口，
    于是「模型 vs 随机/动机/n-gram 基线」的对照从未真正跑过（L2 只有
    「真实 vs 真实」的基线 AUC，没有「生成 vs 基线」的对照）。

    这个命令把基线写成**标准提交包** → 直接可被 `evaluate` 评测，与模型
    的提交包走同一条流水线，结果可比。
    """
    from pathlib import Path

    from . import baselines as BL
    from . import protocol as proto
    from . import seeds as S

    snap = S.load_snapshot(args.snapshot)
    # seed 路径相对 `--seed-root`（默认 snapshot 所在目录；demo 的 seed 在
    # `<out>/seeds/` 下，需要显式传）
    root = Path(args.seed_root) if getattr(args, "seed_root", None) \
        else Path(args.snapshot).parent
    seed_scores = {}
    for entry in snap.get("selected") or []:
        p = root / entry["file"]
        try:
            from .score import load_score
            seed_scores[entry["seed_id"]] = load_score(p)
        except Exception as e:  # noqa: BLE001
            print(f"warning: seed {entry['seed_id']} 载入失败: {e}",
                  file=sys.stderr)
    if not seed_scores:
        print("✗ 没有可用的 seed 乐谱", file=sys.stderr)
        return 2

    out_root = Path(args.out)
    made = 0
    for name in (args.baselines or ["random", "motif", "ngram"]):
        raw_dir = out_root / name / "raw"
        outputs = BL.make_baseline_outputs(
            seed_scores, name, str(raw_dir),
            k_samples=args.k_samples)
        metadata = {
            "model": f"baseline:{name}",
            "checkpoint": "n/a",
            "code_commit": None,
            "sample_config": {"k_samples": args.k_samples},
        }
        proto.build_submission(outputs, snap, metadata,
                               out_root / name / "submission",
                               k_samples=args.k_samples)
        made += 1
        print(f"✓ 基线 {name}: {len(outputs)} 个续写 → "
              f"{out_root / name / 'submission'}")
    print(f"完成 {made} 个基线提交包；用 `bench evaluate --submission <dir>` "
          f"逐个评测即可对照")
    return 0


def _cmd_demo(args) -> int:
    from . import runner

    report = runner.run_demo(args.out, n_seeds=args.n_seeds,
                             seed=args.seed, use_judge=not args.no_judge)
    print(f"✓ demo 完成 → {args.out}/report.json, report.md")
    counts = report.get("counts", {})
    print(f"  seed: {counts.get('n_seeds')}, 样本: {counts.get('n_legal')}/"
          f"{counts.get('n_expected')} 合法")
    return 0


def _cmd_judge_validate(args) -> int:
    from . import judge

    try:
        result = judge.validate_judge_from_config(
            args.config, args.reference_manifest, args.out,
            sample_size=args.sample_size,
            max_calls=args.max_calls)
    except judge.JudgeUnavailable as e:
        print(f"✗ LLM 裁判不可用: {e}", file=sys.stderr)
        return 3
    print(f"✓ 裁判效度检验完成 → {args.out}/judge_validity.json")
    print(f"  {json.dumps(result.get('summary', {}), ensure_ascii=False)}")
    return 0


def _cmd_audit_overlap(args) -> int:
    from . import audit

    result = audit.ngram_overlap(args.submission, args.corpus,
                                 n=args.n, max_files=args.max_files)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


def _cmd_audit_originality(args) -> int:
    from . import audit

    result = audit.originality_report(
        args.submission, args.corpus,
        window_notes=args.window_notes,
        max_files=args.max_files,
        threshold=args.threshold)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


# ── parser ───────────────────────────────────────────────────


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="chopinote-bench",
        description="Chopinote Bench — 符号音乐续写公开评测",
    )
    # 顶层 --version 用独立 dest（show_version），避免和子命令的版本参数
    # 共享 dest：argparse 会把子命令的参数值写进同一个 dest，导致
    # `main()` 误判为 `--version` 被显式传入而提前退出（不执行子命令）。
    ap.add_argument("--version", dest="show_version", action="store_true",
                    help="打印 benchmark 版本并退出")
    sub = ap.add_subparsers(dest="command")

    # seeds
    sp = sub.add_parser("seeds", help="seed 库：校验/抽样/生成/导入")
    ssub = sp.add_subparsers(dest="seeds_command")

    p = ssub.add_parser("validate", help="校验 manifest")
    p.add_argument("--manifest", required=True)
    p.add_argument("--root", default=None)
    p.add_argument("--no-files", action="store_true",
                   help="不检查文件存在与 sha256")
    p.add_argument("--allow-reference", action="store_true",
                   help="允许 reference_file（隐藏 manifest 用）")
    p.set_defaults(func=_cmd_seeds_validate)

    p = ssub.add_parser("sample", help="确定性分层抽样并写出快照")
    p.add_argument("--manifest", required=True)
    p.add_argument("--root", default=None)
    # 顶层用独立 dest（show_version），这里可以放心用 `--benchmark-version`
    p.add_argument("--benchmark-version", dest="bench_version",
                   default=BENCHMARK_VERSION)
    p.add_argument("--salt", required=True)
    p.add_argument("--n", type=int, default=50)
    p.add_argument("--quota", action="append",
                   help="分层配额，形如 'key=C|mode=major=4'（可多次）")
    p.add_argument("--out", required=True)
    p.add_argument("--no-files", action="store_true")
    p.add_argument("--allow-reference", action="store_true")
    p.set_defaults(func=_cmd_seeds_sample)

    p = ssub.add_parser("generate-synthetic", help="生成规则合成 seed 库")
    p.add_argument("--out", required=True)
    p.add_argument("--n", type=int, default=16)
    p.add_argument("--seed", default=BENCHMARK_VERSION)
    p.set_defaults(func=_cmd_seeds_generate_synthetic)

    p = ssub.add_parser("import-pd", help="导入公开领域 MusicXML 为 seed")
    p.add_argument("--dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--license", default="PD")
    p.add_argument("--attribution", default="public domain")
    p.add_argument("--prefix", default="pd")
    p.set_defaults(func=_cmd_seeds_import_pd)

    # submission
    sp = sub.add_parser("submission", help="提交包")
    ssub = sp.add_subparsers(dest="submission_command")
    p = ssub.add_parser("validate", help="校验提交包")
    p.add_argument("--dir", required=True)
    p.add_argument("--snapshot", default=None)
    p.add_argument("--k-samples", type=int, default=None)
    p.set_defaults(func=_cmd_submission_validate)

    # evaluate
    p = sub.add_parser("evaluate", help="评测一个提交包")
    p.add_argument("--submission", required=True)
    p.add_argument("--snapshot", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--reference-manifest", default=None,
                   help="隐藏参考续写 manifest（L2/L5 用）")
    p.add_argument("--reference-corpus", default=None,
                   help="背景真实语料目录（仅 L2 用）")
    p.add_argument("--judge-config", default=None)
    p.add_argument("--no-judge", action="store_true")
    p.add_argument("--judge-k", type=int, default=1)
    p.add_argument("--max-judge-calls", type=int, default=0,
                   help="裁判调用上限（0 = 不限制）")
    p.add_argument("--internal", action="store_true",
                   help="额外计算 token 层内部诊断（需要 tokenizer）")
    p.add_argument("--embedding-provider", default=None,
                   help="FMD 嵌入提供者，形如 module:function（可选）")
    p.add_argument("--judge-mode", choices=("single", "debate"),
                   default="single",
                   help="L5 裁判模式：single（默认）或 debate（多角色/辩论）")
    p.set_defaults(func=_cmd_evaluate)

    # demo
    p = sub.add_parser("demo", help="离线端到端 demo（合成 seed + 基线）")
    p.add_argument("--out", required=True)
    p.add_argument("--n-seeds", type=int, default=8)
    p.add_argument("--seed", default="demo")
    p.add_argument("--no-judge", action="store_true", default=True)
    p.set_defaults(func=_cmd_demo)

    # baselines（W3.3）
    p = sub.add_parser("baselines",
                       help="用内置基线（random/motif/ngram）生成标准提交包")
    p.add_argument("--snapshot", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--seed-root", default=None,
                   help="seed 乐谱根目录（默认 snapshot 所在目录）")
    p.add_argument("--baselines", nargs="*", default=None,
                   help="要生成哪些基线（默认全部：random motif ngram）")
    p.add_argument("--k-samples", type=int, default=1)
    p.set_defaults(func=_cmd_baselines)

    # judge
    sp = sub.add_parser("judge", help="LLM 裁判")
    ssub = sp.add_subparsers(dest="judge_command")
    p = ssub.add_parser("validate", help="裁判效度检验（真实调用 API）")
    p.add_argument("--config", required=True)
    p.add_argument("--reference-manifest", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--sample-size", type=int, default=8)
    p.add_argument("--max-calls", type=int, default=0)
    p.set_defaults(func=_cmd_judge_validate)

    # audit
    sp = sub.add_parser("audit", help="可选审计")
    ssub = sp.add_subparsers(dest="audit_command")
    p = ssub.add_parser("overlap", help="n-gram 记忆/重复检测")
    p.add_argument("--submission", required=True)
    p.add_argument("--corpus", required=True)
    p.add_argument("--n", type=int, default=8)
    p.add_argument("--max-files", type=int, default=2000)
    p.set_defaults(func=_cmd_audit_overlap)

    p = ssub.add_parser("originality", help="symbolic fingerprinting 原创性报告")
    p.add_argument("--submission", required=True)
    p.add_argument("--corpus", required=True)
    p.add_argument("--window-notes", type=int, default=5)
    p.add_argument("--max-files", type=int, default=2000)
    p.add_argument("--threshold", type=float, default=0.5)
    p.set_defaults(func=_cmd_audit_originality)

    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    if getattr(args, "show_version", False):
        from .version import BENCHMARK_VERSION, METRICS_VERSION
        print(f"chopinote-bench {BENCHMARK_VERSION} (metrics v{METRICS_VERSION})")
        return 0
    func = getattr(args, "func", None)
    if func is None:
        ap.print_help()
        return 0
    return int(func(args) or 0)


if __name__ == "__main__":
    sys.exit(main())

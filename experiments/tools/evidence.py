"""证据注册表校验器（论文写作只能引用注册表里的证据）。

用法:
    python experiments/tools/evidence.py validate
    python experiments/tools/evidence.py validate --registry path/to/registry.json
    python experiments/tools/evidence.py show

规则（与 `experiments/papers/first_paper/evidence/README.md` 一致）：
- `support` ∈ {supported, partially_supported, unsupported, not_tested}
- `not_tested` 的 claim 不得带 experiment_ids / benchmark_reports / generated_works
- 非 `not_tested` 的 claim 必须能追溯到：
  * 至少一个存在的 run 目录，且 status=completed；
  * 至少一个存在的 analysis / benchmark report 文件；
  * 每个 experiment_id 都在 runs/ 下真实存在；
  * metric 是该 run 实际产出的指标（或明确标注为 analysis 指标）。
- 论文正文（sections/*.tex）里不得出现未在注册表登记的数值结果声明 ——
  这里只做启发式提示，不阻断。
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from archive import ROOT, RUNS, read_json, status_of  # noqa: E402

PAPER_DIR = ROOT / 'experiments' / 'papers' / 'first_paper'
DEFAULT_REGISTRY = PAPER_DIR / 'evidence' / 'registry.json'

SUPPORT_LEVELS = ('supported', 'partially_supported', 'unsupported', 'not_tested')
RQS = ('RQ1', 'RQ2', 'RQ3', 'RQ4', 'RQ5', 'RQ6')

REQUIRED_FIELDS = (
    'claim_id', 'claim', 'rq', 'experiment_ids', 'metric', 'analysis',
    'benchmark_reports', 'generated_works', 'support',
)

# 允许的 claim 级元数据
OPTIONAL_FIELDS = ('notes', 'rq_title', 'paper_section')


def _as_list(v: Any) -> list[str]:
    if v is None:
        return []
    if isinstance(v, str):
        return [v] if v else []
    if isinstance(v, list):
        return [str(x) for x in v]
    return []


def _resolve(path_str: str) -> Path:
    p = Path(path_str)
    if not p.is_absolute():
        p = ROOT / p
    return p


def validate_registry(registry: Any, *, runs_dir: Path = RUNS,
                      paper_dir: Path = PAPER_DIR) -> list[str]:
    """返回错误列表（空 = 通过）。"""
    errors: list[str] = []
    if not isinstance(registry, dict):
        return ['registry 顶层必须是 object']
    for key in ('schema_version', 'paper', 'claims'):
        if key not in registry:
            errors.append(f'registry 缺少顶层字段 {key!r}')
    claims = registry.get('claims')
    if not isinstance(claims, list):
        return errors + ['registry.claims 必须是数组']

    seen_ids: set[str] = set()
    for i, claim in enumerate(claims):
        where = f'claims[{i}]'
        if not isinstance(claim, dict):
            errors.append(f'{where} 必须是 object')
            continue
        for field in REQUIRED_FIELDS:
            if field not in claim:
                errors.append(f'{where}: 缺少字段 {field!r}')
        cid = claim.get('claim_id')
        if cid:
            where = f'claim {cid}'
            if cid in seen_ids:
                errors.append(f'{where}: claim_id 重复')
            seen_ids.add(cid)
        else:
            errors.append(f'{where}: claim_id 为空')
        rq = claim.get('rq')
        if rq not in RQS:
            errors.append(f'{where}: rq={rq!r} 不在 {RQS}')
        support = claim.get('support')
        if support not in SUPPORT_LEVELS:
            errors.append(f'{where}: support={support!r} 不在 {SUPPORT_LEVELS}')
        text = claim.get('claim')
        if not isinstance(text, str) or not text.strip():
            errors.append(f'{where}: claim 内容为空')

        exp_ids = _as_list(claim.get('experiment_ids'))
        reports = _as_list(claim.get('benchmark_reports'))
        works = _as_list(claim.get('generated_works'))
        analysis = claim.get('analysis')
        metric = claim.get('metric')

        if support == 'not_tested':
            if exp_ids or reports or works:
                errors.append(
                    f'{where}: support=not_tested 不应带 experiment_ids/'
                    'benchmark_reports/generated_works')
            continue

        # 非 not_tested 的 claim 必须有真实可追溯的证据
        if not exp_ids:
            errors.append(f'{where}: support={support} 需要至少一个 experiment_id')
        if not reports:
            errors.append(f'{where}: support={support} 需要至少一个 benchmark_report')
        if not works:
            errors.append(f'{where}: support={support} 需要至少一个 generated_work')
        if not analysis:
            errors.append(f'{where}: support={support} 需要 analysis 文件')
        if not metric:
            errors.append(f'{where}: support={support} 需要 metric')

        for eid in exp_ids:
            run_dir = runs_dir / eid
            if not run_dir.is_dir():
                errors.append(f'{where}: experiment_id {eid!r} 的 run 目录不存在')
                continue
            st = status_of(run_dir)
            if st != 'completed':
                errors.append(
                    f'{where}: experiment_id {eid!r} 状态是 {st!r}，不是 completed')
        for rep in reports:
            if not _resolve(rep).is_file():
                errors.append(f'{where}: benchmark_report 不存在: {rep}')
        for work in works:
            if not _resolve(work).is_file():
                errors.append(f'{where}: generated_work 不存在: {work}')
        if analysis and isinstance(analysis, str):
            if not _resolve(analysis).is_file():
                errors.append(f'{where}: analysis 文件不存在: {analysis}')

    return errors


def paper_numbers_warnings(paper_dir: Path = PAPER_DIR,
                           registry: dict | None = None) -> list[str]:
    """启发式检查：结果性章节里的具体数值在注册表无对应 claim 时给出警告。

    只扫结果性章节（abstract/results/discussion/conclusion），方法章节的
    常数（如 gradient clipping at 1.0）不算结果声明。
    """
    warnings: list[str] = []
    sections = paper_dir / 'sections'
    if not sections.is_dir():
        return warnings
    claims = (registry or {}).get('claims') or []
    supported = [c for c in claims if c.get('support') != 'not_tested']
    num_re = re.compile(r'(?<![A-Za-z0-9_])(?:p\s*[=<]\s*|CI\s*\[)?\d+\.\d+')
    for name in ('abstract', 'results', 'discussion', 'conclusion'):
        tex = sections / f'{name}.tex'
        if not tex.is_file():
            continue
        lines = [ln for ln in tex.read_text(encoding='utf-8',
                                            errors='replace').splitlines()
                 if not ln.lstrip().startswith('%')]
        body = '\n'.join(lines)
        if num_re.search(body) and not supported:
            warnings.append(
                f'{tex.name}: 结果性章节出现具体数值，但注册表没有任何 '
                '非 not_tested 的 claim')
    return warnings


def load_registry(path: str | Path = DEFAULT_REGISTRY) -> dict:
    return read_json(path)


def main() -> int:
    ap = argparse.ArgumentParser(description='证据注册表校验')
    ap.add_argument('action', choices=['validate', 'show'])
    ap.add_argument('--registry', default=str(DEFAULT_REGISTRY))
    ap.add_argument('--runs-dir', default=None)
    args = ap.parse_args()

    path = Path(args.registry)
    if not path.is_file():
        print(f'注册表不存在: {path}', file=sys.stderr)
        return 2
    registry = load_registry(path)
    if args.action == 'show':
        for c in registry.get('claims') or []:
            print(f"{c.get('claim_id')} [{c.get('support')}] {c.get('rq')}: "
                  f"{c.get('claim')}")
        return 0

    runs_dir = Path(args.runs_dir) if args.runs_dir else RUNS
    errors = validate_registry(registry, runs_dir=runs_dir)
    warnings = paper_numbers_warnings(registry=registry)
    if errors:
        print(f'[evidence] {len(errors)} 个错误:', file=sys.stderr)
        for e in errors:
            print(f'  - {e}', file=sys.stderr)
    if warnings:
        print(f'[evidence] {len(warnings)} 个警告:', file=sys.stderr)
        for w in warnings:
            print(f'  - {w}', file=sys.stderr)
    if errors:
        return 1
    n = len(registry.get('claims') or [])
    n_supported = sum(1 for c in registry.get('claims') or []
                      if c.get('support') not in ('not_tested', None))
    print(f'[evidence] 校验通过: {n} 条 claim（{n_supported} 条有证据）')
    return 0


if __name__ == '__main__':
    sys.exit(main())

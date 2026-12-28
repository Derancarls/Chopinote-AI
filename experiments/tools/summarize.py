"""汇总 experiments/runs/ 生成统计对比表。

用法:
    python experiments/tools/summarize.py                      # 全部 suite
    python experiments/tools/summarize.py --suite arch         # 单个
    python experiments/tools/summarize.py --csv                # 输出 CSV
    python experiments/tools/summarize.py --json --out stats.json

统计口径（写入输出 JSON 的 `statistics` 字段，可审计）：
- **统计单元 = 一次独立训练/评估运行（一个 seed 一个 run）**。同一次运行里生成的
  多个样本不独立，先按 run 取均值，再以 run 为单位做统计。
- **配对设计**：baseline 与 trial 使用同一组 repeat seeds，因此按 seed 配对：
  逐 seed 求 Δ = trial - baseline，对 seed 做配对 bootstrap CI 与 sign-flip
  符号翻转检验。seed 不重叠时退化为独立样本（unpaired）分析。
- 失败/中断/非 completed 的 run 不计入均值，绝不当 0 分；缺失指标单独计数；
  同 seed 的重复 run 不静默择一，整组重复 seed 排除并记录在 `duplicate_seeds`。
- 均值、样本标准差（ddof=1）、相对 baseline 的 Δ、bootstrap 95% CI、
  Hedges' g（组间）/ Cohen's dz + Hedges' gz（配对）效应量、p 值 +
  Holm 多重比较校正。
- 样本量不足标记 `exploratory=true`；配对样本数 < `MIN_PAIRS_FOR_POWER` 标记
  `low_power=true`。`significance_claim` 恒为 'none' —— 本工具不宣称统计显著，
  只报告效应量、CI 与样本量限制。
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import random
import sys
from pathlib import Path
from typing import Any

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from archive import (  # noqa: E402
    ROOT,
    RUNS,
    read_json,
    read_jsonl,
    status_of,
    manifest_summary,
)

EXPERIMENTS = ROOT / 'experiments'
RECORDS = EXPERIMENTS / 'records'
SUITES = EXPERIMENTS / 'suites'

STATS_VERSION = 'chopinote-exp-stats/1.1'
BOOTSTRAP_ITERS = 5000
PERMUTATION_ITERS = 5000
RNG_SEED = 20261225
MIN_RUNS_FOR_INFERENCE = 2
MIN_PAIRS_FOR_INFERENCE = 2
MIN_PAIRS_FOR_CONFIRMATORY = 3   # 配对样本 >= 3 才不算 exploratory
MIN_PAIRS_FOR_POWER = 5          # 配对样本 < 5 标记 low_power（统计功效不足）
# 只有这些状态视为有效实验结果；failed/interrupted/incomplete/created/...
# 一律排除出均值并计入 n_failed / excluded_by_status，绝不当 0 分。
VALID_STATUSES = ('completed',)
# 部分成功（带 warning）的 run 默认同样视作无效；只有显式 --accept-partial
# 时才纳入均值（并在输出里标 includes_partial / partial_runs，不得当作正式结果）。
PARTIAL_STATUSES = ('completed_with_warnings',)
# 非正式运行模式：synthetic / development / smoke 结果不能作为论文证据，
# 但仍参与开发期统计（由 run_mode 字段标记）。
RESEARCH_RUN_MODE = 'research'
NON_RESEARCH_NOTE = ('run_mode 非 research（development/smoke/synthetic）的 run '
                     '不能作为论文正式证据')

STATUS_ICON = {'completed': '✅', 'done': '✅', 'failed': '❌', 'pending': '⏸',
               'running': '⏳', 'created': '🆕', 'interrupted': '⚠️',
               'cancelled': '🚫', 'dry-run': '🔍',
               'incomplete': '🟠', 'completed_with_warnings': '🟡'}

# 表里优先展示的指标（顺序固定）；其余数值指标也会被聚合，但排在后面
HEADLINE_METRICS = [
    'train_loss',
    'validation_loss',
    'token_loss',
    'eval_score_mean',
    'eval_score_min',
    'bench_l1_pass_rate',
    'bench_l2_mean_js',
    'bench_l4_key_match_rate',
    'bench_l4_time_sig_match_rate',
    'bench_l4_motif_recurrence_rate',
    'bench_l3_parallel_fifths_per_100_bars',
    'bench_l3_parallel_octaves_per_100_bars',
    'bench_l3_voice_distance_per_100_bars',
    'bench_failure_rate',
    'analysis_voice_independence_mean',
    'analysis_theory_mean',
    'throughput_tokens_per_sec',
    'step_time_sec',
]

NUMERIC_METRIC_KEYS = frozenset(HEADLINE_METRICS)


# ── 逐 run 指标提取 ────────────────────────────────────────────


def _num(v: Any) -> float | None:
    if isinstance(v, bool) or v is None:
        return None
    if isinstance(v, (int, float)):
        return float(v) if math.isfinite(float(v)) else None
    return None


def extract_run_metrics(run_dir: Path) -> dict[str, Any]:
    """从一个 run 目录提取指标；缺文件/缺指标返回 None（不填 0）。"""
    metrics: dict[str, float] = {}
    sources: dict[str, str] = {}

    # 1) train_metrics.jsonl
    tm_path = run_dir / 'train_metrics.jsonl'
    if tm_path.is_file():
        rows = [r for r in read_jsonl(tm_path) if '_bad_lines' not in r]
        train_rows = [r for r in rows if r.get('record_type') == 'train'
                      and isinstance(r.get('metrics'), dict)]
        val_rows = [r for r in rows if r.get('record_type') == 'validation'
                    and isinstance(r.get('metrics'), dict)]
        if train_rows:
            last = train_rows[-1]['metrics']
            for k in ('train_loss', 'token_loss', 'learning_rate', 'grad_norm',
                      'throughput_tokens_per_sec', 'step_time_sec',
                      'gpu_memory_allocated_mb', 'gpu_memory_reserved_mb'):
                v = _num(last.get(k))
                if v is not None:
                    metrics[k] = v
                    sources[k] = 'train_metrics.jsonl:last_train'
            metrics['train_steps_logged'] = float(len(train_rows))
            sources['train_steps_logged'] = 'train_metrics.jsonl'
        if val_rows:
            v = _num(val_rows[-1]['metrics'].get('validation_loss'))
            if v is not None:
                metrics['validation_loss'] = v
                sources['validation_loss'] = 'train_metrics.jsonl:last_validation'
            vals = [x for x in (_num(r['metrics'].get('validation_loss'))
                                for r in val_rows) if x is not None]
            if vals:
                metrics['validation_loss_min'] = min(vals)
                sources['validation_loss_min'] = 'train_metrics.jsonl'

    # 2) eval_metrics.jsonl
    em_path = run_dir / 'eval_metrics.jsonl'
    if em_path.is_file():
        rows = [r for r in read_jsonl(em_path) if '_bad_lines' not in r]
        ok = [r for r in rows if not r.get('error')]
        if rows:
            metrics['eval_samples'] = float(len(rows))
            metrics['eval_success'] = float(len(ok))
            sources['eval_samples'] = 'eval_metrics.jsonl'
        if ok:
            scores = [x for x in (_num(r.get('score')) for r in ok)
                      if x is not None]
            if scores:
                metrics['eval_score_mean'] = sum(scores) / len(scores)
                metrics['eval_score_min'] = min(scores)
                metrics['eval_score_max'] = max(scores)
                sources['eval_score_mean'] = 'eval_metrics.jsonl'
            for key, field in (('eval_novelty_mean', 'novelty'),
                               ('eval_diversity_mean', 'diversity')):
                vals = [x for x in (_num(r.get(field)) for r in ok)
                        if x is not None]
                if vals:
                    metrics[key] = sum(vals) / len(vals)
                    sources[key] = 'eval_metrics.jsonl'

    # 3) benchmark_report.json
    bm_path = run_dir / 'benchmark_report.json'
    if bm_path.is_file():
        try:
            rep = read_json(bm_path)
        except Exception:  # noqa: BLE001
            rep = None
        if isinstance(rep, dict):
            counts = rep.get('counts') or {}
            for key, field in (('bench_failure_rate', 'failure_rate'),
                               ('bench_n_expected', 'n_expected'),
                               ('bench_n_legal', 'n_legal')):
                v = _num(counts.get(field))
                if v is not None:
                    metrics[key] = v
                    sources[key] = 'benchmark_report.json'
            l1 = rep.get('L1_legality') or {}
            v = _num(l1.get('pass_rate'))
            if v is not None:
                metrics['bench_l1_pass_rate'] = v
                sources['bench_l1_pass_rate'] = 'benchmark_report.json:L1_legality'
            l2 = rep.get('L2_distribution') or {}
            v = _num(l2.get('mean_js'))
            if v is not None:
                metrics['bench_l2_mean_js'] = v
                sources['bench_l2_mean_js'] = 'benchmark_report.json:L2_distribution'
            l3 = rep.get('L3_theory') or {}
            for key, sub in (
                    ('bench_l3_parallel_fifths_per_100_bars', 'parallel_fifths'),
                    ('bench_l3_parallel_octaves_per_100_bars', 'parallel_octaves'),
                    ('bench_l3_voice_distance_per_100_bars', 'voice_distance'),
                    ('bench_l3_voice_crossing_per_100_bars', 'voice_crossing'),
                    ('bench_l3_leading_tone_per_100_bars', 'leading_tone')):
                block = l3.get(sub)
                if isinstance(block, dict):
                    v = _num(block.get('per_100_bars'))
                    if v is not None:
                        metrics[key] = v
                        sources[key] = f'benchmark_report.json:L3_theory.{sub}'
            l4 = rep.get('L4_continuation') or {}
            for key, field in (
                    ('bench_l4_key_match_rate', 'key_match_rate'),
                    ('bench_l4_time_sig_match_rate', 'time_sig_match_rate'),
                    ('bench_l4_motif_recurrence_rate', 'motif_recurrence_rate'),
                    ('bench_l4_contour_recurrence_rate', 'contour_recurrence_rate')):
                v = _num(l4.get(field))
                if v is not None:
                    metrics[key] = v
                    sources[key] = f'benchmark_report.json:L4_continuation.{field}'
            l5 = rep.get('L5_judge') or {}
            v = _num(l5.get('absolute_mean'))
            if v is not None:
                metrics['bench_l5_absolute_mean'] = v
                sources['bench_l5_absolute_mean'] = 'benchmark_report.json:L5_judge'

    # 4) analysis/analysis.json
    an_path = run_dir / 'analysis' / 'analysis.json'
    if an_path.is_file():
        try:
            an = read_json(an_path)
        except Exception:  # noqa: BLE001
            an = None
        if isinstance(an, dict):
            vi = an.get('voice_independence') or {}
            if vi.get('available'):
                means = [float(v) for v in (vi.get('mean_by_voice') or {}).values()]
                if means:
                    metrics['analysis_voice_independence_mean'] = sum(means) / len(means)
                    sources['analysis_voice_independence_mean'] = 'analysis/analysis.json'
            th = an.get('theory') or {}
            v = _num(th.get('mean_score'))
            if v is not None:
                metrics['analysis_theory_mean'] = v
                sources['analysis_theory_mean'] = 'analysis/analysis.json'

    return {'metrics': metrics, 'sources': sources}


def collect_runs(runs_dir: Path, suite_filter: str | None = None,
                 accept_partial: bool = False) -> list[dict[str, Any]]:
    """扫描 runs/，每个 run 一条记录。

    ``accept_partial`` 仅为 API 一致性保留：是否采纳部分成功 run 由
    ``aggregate(..., accept_partial=...)`` 决定，这里始终记录原始 status 与
    ``is_partial`` 标记。
    """
    runs: list[dict[str, Any]] = []
    if not runs_dir.is_dir():
        return runs
    for run_dir in sorted(runs_dir.iterdir()):
        if not run_dir.is_dir():
            continue
        manifest = manifest_summary(run_dir)
        status = status_of(run_dir)
        # status_of 把未知状态归一化为 'unknown'；为了区分 incomplete /
        # completed_with_warnings 等新状态，这里读原始字符串（仅当可读）。
        if status == 'unknown' and (run_dir / 'status.json').is_file():
            try:
                raw_status = read_json(run_dir / 'status.json').get('status')
                if isinstance(raw_status, str) and raw_status:
                    status = raw_status
            except Exception:  # noqa: BLE001
                pass
        suite = manifest.get('suite')
        if not suite:
            cfg_path = run_dir / 'config.json'
            if cfg_path.is_file():
                try:
                    cfg = read_json(cfg_path)
                    suite = cfg.get('suite')
                except Exception:  # noqa: BLE001
                    pass
        if suite_filter and suite != suite_filter:
            continue
        extracted = extract_run_metrics(run_dir)
        runs.append({
            'experiment_id': manifest.get('experiment_id') or run_dir.name,
            'run_dir': str(run_dir),
            'suite': suite or 'unknown',
            'trial': manifest.get('trial') or 'baseline',
            'tier': manifest.get('tier'),
            'seed': manifest.get('random_seed'),
            'status': status,
            'is_partial': status in PARTIAL_STATUSES,
            'run_mode': manifest.get('run_mode'),
            'metrics': extracted['metrics'],
            'metric_sources': extracted['sources'],
        })
    return runs


# ── 统计函数 ───────────────────────────────────────────────────


def _is_valid_status(status: Any, accept_partial: bool = False) -> bool:
    if status in VALID_STATUSES:
        return True
    return bool(accept_partial) and status in PARTIAL_STATUSES


def _is_partial_status(status: Any) -> bool:
    return status in PARTIAL_STATUSES


def _seed_sort_key(seed: Any) -> tuple[int, Any]:
    """整数 seed 按数值排序，其余按字符串排序，保证可复现且顺序自然。"""
    if isinstance(seed, bool) or seed is None:
        return (2, str(seed))
    if isinstance(seed, int):
        return (0, seed)
    try:
        return (0, int(seed))
    except (TypeError, ValueError):
        return (1, str(seed))


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs)


def _std(xs: list[float]) -> float | None:
    if len(xs) < 2:
        return None
    m = _mean(xs)
    var = sum((x - m) ** 2 for x in xs) / (len(xs) - 1)
    return math.sqrt(var)


def _paired_deltas(pairs: list[tuple[Any, float, float]]) -> list[dict[str, Any]]:
    """[(seed, baseline, trial)] → 逐 seed delta 记录。"""
    out = []
    for seed, b, t in pairs:
        out.append({'seed': seed, 'baseline': b, 'trial': t,
                    'delta': t - b})
    return out


def _sign_flip_p(deltas: list[float], *,
                 iters: int = PERMUTATION_ITERS,
                 seed: int = RNG_SEED) -> float | None:
    """配对 sign-flip 符号翻转检验 p 值（双侧）。

    零假设：配对差值的符号对称（中位数为 0）。每次随机翻转每个 Δ 的符号，
    统计 |mean(perm)| >= |mean(observed)| 的比例。样本量 < 2 返回 None。
    """
    n = len(deltas)
    if n < 2:
        return None
    mean_abs = abs(_mean(deltas))
    if mean_abs < 1e-15:
        return 1.0
    rng = random.Random(seed)
    hits = 0
    for _ in range(iters):
        signed = [d if rng.random() < 0.5 else -d for d in deltas]
        if abs(_mean(signed)) >= mean_abs - 1e-12:
            hits += 1
    return (hits + 1) / (iters + 1)


def _paired_bootstrap_ci(deltas: list[float], *,
                         iters: int = BOOTSTRAP_ITERS,
                         seed: int = RNG_SEED) -> dict[str, Any] | None:
    """配对 bootstrap CI：按 seed（配对）重采样，求 mean(delta) 的 95% 分位区间。"""
    n = len(deltas)
    if n < 2:
        return None
    rng = random.Random(seed)
    means = []
    for _ in range(iters):
        sample = [deltas[rng.randrange(n)] for _ in range(n)]
        means.append(_mean(sample))
    means.sort()
    lo = means[int(0.025 * (iters - 1))]
    hi = means[int(0.975 * (iters - 1))]
    return {'low': lo, 'high': hi, 'iters': iters,
            'confidence': 0.95, 'rng_seed': seed,
            'method': 'paired_bootstrap_seed', 'n_pairs': n}


def _hedges_g(base: list[float], trial: list[float]) -> float | None:
    """组间 Hedges' g（独立样本口径，仅用于非配对 / 补充报告）。"""
    n1, n2 = len(base), len(trial)
    if n1 < 2 or n2 < 2:
        return None
    s1 = _std(base)
    s2 = _std(trial)
    if s1 is None or s2 is None:
        return None
    pooled = math.sqrt(((n1 - 1) * s1 * s1 + (n2 - 1) * s2 * s2) / (n1 + n2 - 2))
    if pooled == 0:
        return None
    d = (_mean(trial) - _mean(base)) / pooled
    j = 1 - 3 / (4 * (n1 + n2) - 9)
    return d * j


def _paired_effect_size(deltas: list[float]) -> dict[str, Any]:
    """配对效应量：Cohen's dz = mean(delta) / sd(delta)，并做小样本 Hedges 校正。"""
    n = len(deltas)
    if n < 2:
        return {'cohens_dz': None, 'hedges_gz': None}
    sd = _std(deltas)
    if sd is None or sd == 0:
        return {'cohens_dz': None, 'hedges_gz': None}
    dz = _mean(deltas) / sd
    j = 1 - 3 / (4 * n - 5) if n > 1 else 1.0
    return {'cohens_dz': dz, 'hedges_gz': dz * j}


def _bootstrap_ci_delta(base: list[float], trial: list[float], *,
                        iters: int = BOOTSTRAP_ITERS,
                        seed: int = RNG_SEED) -> dict[str, float] | None:
    """非配对 bootstrap CI（两组独立重采样）；seed 不重叠时使用。"""
    if not base or not trial:
        return None
    rng = random.Random(seed)
    deltas = []
    for _ in range(iters):
        b = [base[rng.randrange(len(base))] for _ in base]
        t = [trial[rng.randrange(len(trial))] for _ in trial]
        deltas.append(_mean(t) - _mean(b))
    deltas.sort()
    lo = deltas[int(0.025 * (iters - 1))]
    hi = deltas[int(0.975 * (iters - 1))]
    return {'low': lo, 'high': hi, 'iters': iters,
            'confidence': 0.95, 'rng_seed': seed,
            'method': 'unpaired_bootstrap_independent'}


def _permutation_p(base: list[float], trial: list[float], *,
                   iters: int = PERMUTATION_ITERS,
                   seed: int = RNG_SEED) -> float | None:
    """非配对双侧置换检验 p 值（两组独立）；seed 不重叠时使用。"""
    if len(base) < 2 or len(trial) < 2:
        return None
    observed = abs(_mean(trial) - _mean(base))
    pooled = base + trial
    n_base = len(base)
    rng = random.Random(seed + 1)
    hits = 0
    for _ in range(iters):
        rng.shuffle(pooled)
        b = pooled[:n_base]
        t = pooled[n_base:]
        if abs(_mean(t) - _mean(b)) >= observed - 1e-12:
            hits += 1
    return (hits + 1) / (iters + 1)


def _holm(pvals: dict[str, float | None]) -> dict[str, float | None]:
    """Holm-Bonferroni 校正；None 不参与。"""
    valid = {k: v for k, v in pvals.items() if v is not None}
    out: dict[str, float | None] = {k: None for k in pvals}
    m = len(valid)
    if m == 0:
        return out
    ordered = sorted(valid.items(), key=lambda kv: kv[1])
    running = 0.0
    for i, (k, p) in enumerate(ordered):
        adj = min(1.0, p * (m - i))
        running = max(running, adj)
        out[k] = min(1.0, running)
    return out


def _metric_names(runs: list[dict[str, Any]]) -> list[str]:
    found: set[str] = set()
    for r in runs:
        found.update(r['metrics'].keys())
    ordered = [m for m in HEADLINE_METRICS if m in found]
    extra = sorted(found - set(ordered))
    return ordered + extra


def _seed_map(completed: list[dict[str, Any]]) -> tuple[dict[Any, dict], dict[Any, list[str]]]:
    """按 seed 建索引；同 seed 多个完成 run → 记录为重复，不静默择一。"""
    by_seed: dict[Any, dict] = {}
    dup: dict[Any, list[str]] = {}
    for r in completed:
        seed = r.get('seed')
        if seed in by_seed:
            dup.setdefault(seed, [by_seed[seed]['experiment_id']]).append(
                r['experiment_id'])
        else:
            by_seed[seed] = r
    return by_seed, dup


def aggregate(runs: list[dict[str, Any]], accept_partial: bool = False) -> dict[str, Any]:
    """按 (suite, trial, metric) 聚合，并做 trial vs baseline 配对统计。

    ``accept_partial=True`` 额外把 ``completed_with_warnings`` 的 run 纳入均值，
    并在组级 / 指标级输出 ``partial_runs`` / ``includes_partial`` 标记。
    非 research 模式（run_mode != 'research'）的 run 仍参与统计，但组级输出
    ``formal_research=False`` 与说明 —— synthetic/development 结果不能当论文证据。
    """
    by_group: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for r in runs:
        by_group.setdefault((r['suite'], r['trial']), []).append(r)

    suites = sorted({r['suite'] for r in runs})
    out_suites: dict[str, Any] = {}
    for suite in suites:
        suite_groups = {k[1]: v for k, v in by_group.items() if k[0] == suite}
        baseline_runs = suite_groups.get('baseline', [])
        baseline_completed = [r for r in baseline_runs
                              if _is_valid_status(r['status'], accept_partial)]
        baseline_partial = [r for r in baseline_completed
                            if _is_partial_status(r['status'])]
        baseline_by_seed, baseline_dups = _seed_map(baseline_completed)
        baseline_dup_seeds = set(baseline_dups)
        baseline_unique = {s: r for s, r in baseline_by_seed.items()
                           if s not in baseline_dup_seeds}
        metric_names = _metric_names([r for rs in suite_groups.values() for r in rs])

        trial_stats: dict[str, Any] = {}
        pvals: dict[str, dict[str, float]] = {m: {} for m in metric_names}
        for trial_id in sorted(suite_groups):
            group = suite_groups[trial_id]
            completed = [r for r in group
                         if _is_valid_status(r['status'], accept_partial)]
            excluded_by_status = [r for r in group
                                  if not _is_valid_status(r['status'], accept_partial)]
            partial_included = [r for r in completed
                                if _is_partial_status(r['status'])]
            incomplete_excluded = [r for r in group
                                   if r['status'] in ('incomplete', 'interrupted',
                                                      'cancelled')]
            trial_by_seed, trial_dups = _seed_map(completed)
            trial_dup_seeds = set(trial_dups)
            trial_unique = {s: r for s, r in trial_by_seed.items()
                            if s not in trial_dup_seeds}
            run_modes = sorted({str(r.get('run_mode') or 'unknown')
                                for r in group})
            per_metric: dict[str, Any] = {}
            for metric in metric_names:
                bvals = [r['metrics'][metric] for r in baseline_completed
                         if metric in r['metrics']]
                tvals = [r['metrics'][metric] for r in completed
                         if metric in r['metrics']]
                n_failed = len(excluded_by_status)
                n_missing = len(group) - len(tvals) - n_failed
                includes_partial = bool(partial_included) or bool(baseline_partial)
                if not tvals:
                    per_metric[metric] = {
                        'n': 0, 'mean': None, 'std': None,
                        'delta_vs_baseline': None, 'ci': None,
                        'hedges_g': None, 'p_value': None,
                        'p_value_holm': None,
                        'n_failed': n_failed, 'n_missing': n_missing,
                        'n_not_completed': len(excluded_by_status),
                        'n_incomplete': len(incomplete_excluded),
                        'partial_runs': len(partial_included),
                        'includes_partial': includes_partial,
                        'available': False,
                        'reason': ('all_failed' if group and len(excluded_by_status) == len(group)
                                   else 'no_data'),
                        'paired': {'n_pairs': 0, 'per_seed': [],
                                   'unpaired_baseline_seeds': [],
                                   'unpaired_trial_seeds': [],
                                   'duplicate_seeds': sorted(
                                       trial_dup_seeds | baseline_dup_seeds,
                                       key=_seed_sort_key)},
                    }
                    continue
                entry: dict[str, Any] = {
                    'n': len(tvals),
                    'mean': _mean(tvals),
                    'std': _std(tvals),
                    'min': min(tvals),
                    'max': max(tvals),
                    'values': tvals,
                    'n_failed': n_failed,
                    'n_missing': n_missing,
                    'n_not_completed': len(excluded_by_status),
                    'n_incomplete': len(incomplete_excluded),
                    'partial_runs': len(partial_included),
                    'includes_partial': includes_partial,
                    'available': True,
                }
                if trial_id != 'baseline' and (bvals or baseline_completed):
                    entry['baseline_n'] = len(bvals)
                    entry['baseline_mean'] = _mean(bvals) if bvals else None
                    entry['baseline_std'] = _std(bvals) if bvals else None
                    # 配对本次用到的 seed（trial 里指标存在的 unique seed）
                    pair_seeds = sorted(
                        (s for s in trial_unique
                         if metric in trial_unique[s]['metrics']),
                        key=_seed_sort_key)
                    pairs: list[tuple[Any, float, float]] = []
                    unpaired_trial = []
                    for s in pair_seeds:
                        if s in baseline_unique and metric in baseline_unique[s]['metrics']:
                            pairs.append((s, baseline_unique[s]['metrics'][metric],
                                          trial_unique[s]['metrics'][metric]))
                        else:
                            unpaired_trial.append(s)
                    unpaired_base = sorted(
                        (s for s in baseline_unique
                         if metric in baseline_unique[s]['metrics']
                         and s not in {p[0] for p in pairs}),
                        key=_seed_sort_key)
                    deltas = [t - b for _s, b, t in pairs]
                    per_seed = _paired_deltas(pairs)
                    if deltas:
                        paired_mean_delta = _mean(deltas)
                        paired_std_delta = _std(deltas)
                    else:
                        paired_mean_delta = None
                        paired_std_delta = None
                    paired_block = {
                        'mode': 'paired' if len(deltas) >= MIN_PAIRS_FOR_INFERENCE
                                else 'unpaired',
                        'n_pairs': len(deltas),
                        'per_seed': per_seed,
                        'unpaired_baseline_seeds': unpaired_base,
                        'unpaired_trial_seeds': unpaired_trial,
                        'duplicate_seeds': sorted(
                            trial_dup_seeds | baseline_dup_seeds,
                            key=_seed_sort_key),
                        'paired_mean_delta': paired_mean_delta,
                        'paired_std_delta': paired_std_delta,
                    }
                    entry['paired'] = paired_block
                    group_delta = _mean(tvals) - _mean(bvals) if bvals else None
                    entry['group_mean_delta'] = group_delta
                    # 配对模式下 Δ 用逐 seed 配对的均值差；否则退回组均值差。
                    if len(deltas) >= MIN_PAIRS_FOR_INFERENCE:
                        delta = paired_mean_delta
                    else:
                        delta = group_delta
                    entry['delta_vs_baseline'] = delta
                    if len(deltas) >= MIN_PAIRS_FOR_INFERENCE:
                        entry['ci'] = _paired_bootstrap_ci(deltas)
                        entry['hedges_g'] = _hedges_g(bvals, tvals) if bvals else None
                        entry['paired_effect_size'] = _paired_effect_size(deltas)
                        p = _sign_flip_p(deltas)
                        entry['p_value'] = p
                        entry['p_value_method'] = 'sign_flip_paired'
                    else:
                        entry['ci'] = _bootstrap_ci_delta(bvals, tvals)
                        entry['hedges_g'] = _hedges_g(bvals, tvals)
                        entry['paired_effect_size'] = _paired_effect_size(deltas)
                        p = _permutation_p(bvals, tvals)
                        entry['p_value'] = p
                        entry['p_value_method'] = 'permutation_unpaired'
                    if p is not None:
                        pvals[metric][trial_id] = p
                    bstd = entry.get('baseline_std')
                    entry['within_baseline_fluctuation'] = (
                        None if bstd is None or delta is None
                        else abs(delta) <= bstd)
                per_metric[metric] = entry
            trial_stats[trial_id] = {
                'n_runs': len(group),
                'n_completed': len(completed),
                'n_partial_included': len(partial_included),
                'n_failed': len(excluded_by_status),
                'n_excluded_by_status': len(excluded_by_status),
                'n_not_completed': len(excluded_by_status),
                'n_incomplete': len(incomplete_excluded),
                'partial_runs': len(partial_included),
                'includes_partial': bool(partial_included),
                'excluded_statuses': sorted({r['status'] for r in excluded_by_status}),
                'run_modes': run_modes,
                'formal_research': bool(run_modes)
                                  and all(m == RESEARCH_RUN_MODE for m in run_modes)
                                  and not bool(partial_included),
                'seeds': sorted({r['seed'] for r in completed
                                 if r['seed'] is not None}, key=_seed_sort_key),
                'duplicate_seeds': sorted(trial_dup_seeds, key=_seed_sort_key),
                'duplicate_details': {str(k): v for k, v in trial_dups.items()},
                'tier': group[0]['tier'] if group else None,
                'statuses': {s: sum(1 for r in group if r['status'] == s)
                             for s in sorted({r['status'] for r in group})},
                'metrics': per_metric,
            }

        # Holm 校正（每个 metric 内跨 trial）
        for metric, pv in pvals.items():
            adj = _holm(pv)
            for trial_id, a in adj.items():
                if a is not None:
                    trial_stats[trial_id]['metrics'][metric]['p_value_holm'] = a

        # 探索性 / 统计功效标记与解释
        baseline_n = len(baseline_completed)
        for trial_id, ts in trial_stats.items():
            for metric, m in ts['metrics'].items():
                if not m.get('available'):
                    m['exploratory'] = True
                    m['low_power'] = True
                    m['significance_claim'] = 'none'
                    m['interpretation'] = (
                        'no_valid_runs' if m.get('reason') == 'all_failed'
                        else 'no_data')
                    continue
                n = m['n']
                bn = m.get('baseline_n', 0)
                paired = m.get('paired') or {}
                n_pairs = paired.get('n_pairs', 0)
                analysis_mode = 'paired' if paired.get('mode') == 'paired' else 'unpaired'
                if trial_id == 'baseline':
                    exploratory = n < MIN_RUNS_FOR_INFERENCE
                    low_power = True
                elif analysis_mode == 'paired':
                    exploratory = n_pairs < MIN_PAIRS_FOR_CONFIRMATORY
                    low_power = n_pairs < MIN_PAIRS_FOR_POWER
                else:
                    exploratory = (n < MIN_RUNS_FOR_INFERENCE
                                   or bn < MIN_RUNS_FOR_INFERENCE)
                    low_power = max(n, bn) < MIN_PAIRS_FOR_POWER
                m['exploratory'] = exploratory
                m['low_power'] = low_power
                m['analysis_mode'] = analysis_mode
                stats_notes = [f'n_pairs={n_pairs}' if analysis_mode == 'paired'
                               else f'n={n}/baseline_n={bn}']
                if exploratory:
                    stats_notes.append('样本量不足，仅探索性')
                if low_power:
                    stats_notes.append(f'low_power (n<{MIN_PAIRS_FOR_POWER})')
                m['statistical_limitations'] = '; '.join(stats_notes)
                if trial_id == 'baseline':
                    m['interpretation'] = 'baseline'
                elif m.get('delta_vs_baseline') is None:
                    m['interpretation'] = 'no_baseline'
                elif exploratory:
                    m['interpretation'] = 'exploratory (n 不足，只看方向)'
                elif m.get('within_baseline_fluctuation') is True:
                    m['interpretation'] = 'delta_within_baseline_fluctuation'
                elif m.get('p_value_holm') is not None and m['p_value_holm'] < 0.05 and not low_power:
                    m['interpretation'] = 'suggestive_difference'
                elif m.get('p_value_holm') is not None and m['p_value_holm'] < 0.05 and low_power:
                    m['interpretation'] = 'suggestive_but_low_power (不得宣称显著)'
                else:
                    m['interpretation'] = 'inconclusive'
                m['significance_claim'] = 'none'

        out_suites[suite] = {
            'baseline_n_completed': baseline_n,
            'baseline_n_runs': len(baseline_runs),
            'baseline_partial_runs': len(baseline_partial),
            'baseline_seeds': sorted({r['seed'] for r in baseline_completed
                                      if r['seed'] is not None},
                                     key=_seed_sort_key),
            'baseline_duplicate_seeds': sorted(baseline_dup_seeds,
                                               key=_seed_sort_key),
            'baseline_duplicate_details': {str(k): v for k, v in baseline_dups.items()},
            'trials': trial_stats,
        }

    return {
        'statistics': {
            'version': STATS_VERSION,
            'statistical_unit': 'training_run (one seed per run)',
            'design': 'paired_by_seed (baseline vs trial share repeat seeds; '
                      'unpaired fallback when seed sets do not overlap)',
            'bootstrap': {'iters': BOOTSTRAP_ITERS, 'rng_seed': RNG_SEED,
                          'confidence': 0.95, 'method': 'percentile',
                          'paired_method': 'paired_bootstrap_seed'},
            'permutation_test': {'iters': PERMUTATION_ITERS,
                                 'rng_seed': RNG_SEED, 'two_sided': True,
                                 'paired_method': 'sign_flip_paired'},
            'effect_size': 'hedges_g (between-group) + cohens_dz/hedges_gz (paired)',
            'multiple_comparison': 'holm_bonferroni (within metric across trials)',
            'min_runs_for_inference': MIN_RUNS_FOR_INFERENCE,
            'min_pairs_for_inference': MIN_PAIRS_FOR_INFERENCE,
            'min_pairs_for_confirmatory': MIN_PAIRS_FOR_CONFIRMATORY,
            'min_pairs_for_power': MIN_PAIRS_FOR_POWER,
            'valid_statuses': list(VALID_STATUSES),
            'accept_partial': bool(accept_partial),
            'partial_statuses': list(PARTIAL_STATUSES),
            'research_run_mode': RESEARCH_RUN_MODE,
            'non_research_note': NON_RESEARCH_NOTE,
            'significance_claims_allowed': False,
            'failed_runs_are_not_zero': True,
            'multi_sample_note': '同一次运行的多个生成样本先取均值，统计单元是 run/seed',
            'duplicate_seed_policy': 'exclude_from_pairing_and_report',
            'small_n_note': 'n_pairs < 5 时标记 low_power；任何 p 值不得解读为'
                            '统计功效充分的显著性结论；significance_claim 恒为 none',
        },
        'n_runs': len(runs),
        'suites': out_suites,
    }


# ── 输出 ──────────────────────────────────────────────────────


def _fmt(v: Any, nd: int = 4) -> str:
    if v is None:
        return '—'
    if isinstance(v, float):
        if not math.isfinite(v):
            return '—'
        return f'{v:.{nd}g}'
    return str(v)


def render_markdown(agg: dict[str, Any], accept_partial: bool = False) -> str:
    st = agg['statistics']
    lines = ['# 实验汇总', '',
             f'- 统计方法版本: `{agg["statistics"]["version"]}`',
             f'- 统计单元: {agg["statistics"]["statistical_unit"]}',
             f'- 设计: {agg["statistics"]["design"]}',
             f'- bootstrap: {agg["statistics"]["bootstrap"]["iters"]} 次 '
             f'(seed={agg["statistics"]["bootstrap"]["rng_seed"]})',
             f'- 多重比较校正: {agg["statistics"]["multiple_comparison"]}',
             f'- 最小探索阈值: 配对 {st["min_pairs_for_confirmatory"]} 对 / '
             f'统计功效阈值: {st["min_pairs_for_power"]} 对',
             '- 失败/中断的 run 不计入均值，绝不当 0 分；样本量不足标 exploratory；',
             '  小样本 (n_pairs < 5) 标记 low_power，不宣称统计显著。',
             f'- 部分成功 run (completed_with_warnings) 默认排除；'
             f'accept_partial={bool(accept_partial)}',
             f'- 非 research 模式（development/smoke/synthetic）的 run 不能作为论文证据。',
             '']
    if not agg['suites']:
        lines.append('（暂无已完成实验）')
        return '\n'.join(lines) + '\n'
    for suite, sdata in agg['suites'].items():
        lines += [f'## suite: {suite}', '',
                  f'- baseline 完成 run 数: {sdata["baseline_n_completed"]} / '
                  f'{sdata["baseline_n_runs"]}  seeds={sdata.get("baseline_seeds", [])}',
                  f'- baseline 重复 seed: {sdata.get("baseline_duplicate_seeds", [])}',
                  '']
        for trial_id, ts in sdata['trials'].items():
            lines.append(f'### {trial_id} ({ts["tier"] or "?"})')
            lines.append(f'- runs={ts["n_runs"]} completed={ts["n_completed"]} '
                         f'failed={ts["n_failed"]} seeds={ts["seeds"]}')
            if ts.get('duplicate_seeds'):
                lines.append(f'- 重复 seed（已排除，不静默择一）: '
                             f'{ts["duplicate_seeds"]}')
            if ts.get('partial_runs') or ts.get('n_incomplete'):
                lines.append(f'- partial_runs={ts.get("partial_runs", 0)} '
                             f'n_incomplete={ts.get("n_incomplete", 0)} '
                             f'includes_partial={ts.get("includes_partial", False)}')
            if ts.get('formal_research') is False:
                lines.append(f'- ⚠️ 非 formal research：run_modes={ts.get("run_modes")}；'
                             'synthetic/development/smoke 结果不能作为论文正式证据。')
            lines.append('')
            lines.append('| 指标 | n | mean | std | Δ vs baseline | 95% CI | g | p(holm) | 说明 |')
            lines.append('|---|---|---|---|---|---|---|---|---|')
            for metric, m in ts['metrics'].items():
                if not m.get('available'):
                    if m.get('reason') == 'all_failed':
                        lines.append(f'| {metric} | 0 | — | — | — | — | — | — | 全部失败，未计入 |')
                    continue
                delta = m.get('delta_vs_baseline')
                ci = m.get('ci') or {}
                ci_str = ('—' if not ci else
                          f'[{_fmt(ci.get("low"))}, {_fmt(ci.get("high"))}]')
                note = m.get('interpretation', '')
                if m.get('analysis_mode') == 'paired':
                    note += f'；配对 n_pairs={(m.get("paired") or {}).get("n_pairs", 0)}'
                if m.get('low_power'):
                    note += '；low_power'
                if m.get('includes_partial'):
                    note += '；includes_partial'
                if m.get('n_failed'):
                    note += f'；failed={m["n_failed"]}'
                if m.get('n_missing'):
                    note += f'；missing={m["n_missing"]}'
                lines.append(
                    f'| {metric} | {m["n"]} | {_fmt(m.get("mean"))} | '
                    f'{_fmt(m.get("std"))} | {_fmt(delta)} | {ci_str} | '
                    f'{_fmt(m.get("hedges_g"))} | {_fmt(m.get("p_value_holm"))} | '
                    f'{note} |')
            lines.append('')
            # 配对逐 seed delta 明细（仅当存在配对且非 baseline）
            if trial_id != 'baseline':
                for metric, m in ts['metrics'].items():
                    paired = m.get('paired') or {}
                    per_seed = paired.get('per_seed') or []
                    if not per_seed:
                        continue
                    lines.append(f'**配对逐 seed delta — {metric}** '
                                 f'(n_pairs={paired.get("n_pairs", 0)}, '
                                 f'seed 配对)')
                    lines.append('')
                    lines.append('| seed | baseline | trial | delta |')
                    lines.append('|---|---|---|---|')
                    for row in per_seed:
                        lines.append(f'| {row["seed"]} | {_fmt(row["baseline"])} | '
                                     f'{_fmt(row["trial"])} | {_fmt(row["delta"])} |')
                    lines.append('')
                    unpaired_t = paired.get('unpaired_trial_seeds') or []
                    unpaired_b = paired.get('unpaired_baseline_seeds') or []
                    if unpaired_t or unpaired_b:
                        lines.append(f'- 未配对 seed: trial={unpaired_t}, '
                                     f'baseline={unpaired_b}')
                    lines.append('')
    return '\n'.join(lines) + '\n'


def render_csv(agg: dict[str, Any], accept_partial: bool = False) -> str:
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(['suite', 'trial', 'tier', 'metric', 'n', 'mean', 'std',
                'delta_vs_baseline', 'ci_low', 'ci_high', 'hedges_g',
                'p_value', 'p_value_holm', 'n_failed', 'n_missing',
                'exploratory', 'interpretation',
                'n_pairs', 'analysis_mode', 'low_power', 'p_value_method',
                'paired_effect_size', 'includes_partial', 'formal_research'])
    for suite, sdata in agg['suites'].items():
        for trial_id, ts in sdata['trials'].items():
            for metric, m in ts['metrics'].items():
                ci = m.get('ci') or {}
                paired = m.get('paired') or {}
                pe = m.get('paired_effect_size') or {}
                w.writerow([
                    suite, trial_id, ts.get('tier') or '', metric,
                    m.get('n', 0), _csv_num(m.get('mean')),
                    _csv_num(m.get('std')),
                    _csv_num(m.get('delta_vs_baseline')),
                    _csv_num(ci.get('low')), _csv_num(ci.get('high')),
                    _csv_num(m.get('hedges_g')), _csv_num(m.get('p_value')),
                    _csv_num(m.get('p_value_holm')),
                    m.get('n_failed', 0), m.get('n_missing', 0),
                    m.get('exploratory', True), m.get('interpretation', ''),
                    paired.get('n_pairs', 0), m.get('analysis_mode', ''),
                    m.get('low_power', True), m.get('p_value_method', ''),
                    _csv_num(pe.get('hedges_gz')),
                    m.get('includes_partial', False),
                    ts.get('formal_research', False),
                ])
    return buf.getvalue()


def _csv_num(v: Any) -> str:
    if v is None:
        return ''
    if isinstance(v, float):
        return repr(v)
    return str(v)


def main() -> int:
    ap = argparse.ArgumentParser(description='汇总实验统计')
    ap.add_argument('--suite', default=None)
    ap.add_argument('--runs-dir', default=None)
    ap.add_argument('--csv', action='store_true')
    ap.add_argument('--json', action='store_true')
    ap.add_argument('--out', default=None)
    ap.add_argument('--accept-partial', action='store_true', default=False,
                    help='额外采纳 completed_with_warnings 的 run（标记为部分结果，'
                         '不得当作正式结果）')
    args = ap.parse_args()

    runs_dir = Path(args.runs_dir) if args.runs_dir else RUNS
    runs = collect_runs(runs_dir, args.suite)
    if not runs:
        print(f'没有找到 run（目录: {runs_dir}）', file=sys.stderr)
        return 1
    agg = aggregate(runs, accept_partial=args.accept_partial)
    if args.json:
        text = json.dumps(agg, ensure_ascii=False, indent=2, default=str) + '\n'
    elif args.csv:
        text = render_csv(agg, accept_partial=args.accept_partial)
    else:
        text = render_markdown(agg, accept_partial=args.accept_partial)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding='utf-8')
        print(f'已写入 {out}')
    else:
        sys.stdout.write(text)
    return 0


if __name__ == '__main__':
    sys.exit(main())

"""汇总 experiments/runs/ 生成统计对比表。

用法:
    python experiments/tools/summarize.py                      # 全部 suite
    python experiments/tools/summarize.py --suite arch         # 单个
    python experiments/tools/summarize.py --csv                # 输出 CSV
    python experiments/tools/summarize.py --json --out stats.json

统计口径（写入输出 JSON 的 `statistics` 字段，可审计）：
- **统计单元 = 一次独立训练/评估运行（一个 seed 一个 run）**。同一次运行里生成的
  多个样本不独立，先按 run 取均值，再以 run 为单位做统计。
- 失败/中断的 run 不计入均值，绝不当 0 分；缺失指标单独计数。
- 均值、样本标准差（ddof=1）、相对 baseline 的 Δ、bootstrap 95% CI、
  Hedges' g 效应量、置换检验 p 值 + Holm 多重比较校正。
- 样本量不足（baseline < 2 个 run 或 trial < 2 个 run）标记 `exploratory=true`，
  只给方向，不宣称统计显著。
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import random
import re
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

STATS_VERSION = 'chopinote-exp-stats/1.0'
BOOTSTRAP_ITERS = 5000
PERMUTATION_ITERS = 5000
RNG_SEED = 20261225
MIN_RUNS_FOR_INFERENCE = 2

STATUS_ICON = {'completed': '✅', 'done': '✅', 'failed': '❌', 'pending': '⏸',
               'running': '⏳', 'created': '🆕', 'interrupted': '⚠️',
               'cancelled': '🚫', 'dry-run': '🔍'}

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


def collect_runs(runs_dir: Path, suite_filter: str | None = None) -> list[dict[str, Any]]:
    """扫描 runs/，每个 run 一条记录。"""
    runs: list[dict[str, Any]] = []
    if not runs_dir.is_dir():
        return runs
    for run_dir in sorted(runs_dir.iterdir()):
        if not run_dir.is_dir():
            continue
        manifest = manifest_summary(run_dir)
        status = status_of(run_dir)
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
            'metrics': extracted['metrics'],
            'metric_sources': extracted['sources'],
        })
    return runs


# ── 统计函数 ───────────────────────────────────────────────────


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs)


def _std(xs: list[float]) -> float | None:
    if len(xs) < 2:
        return None
    m = _mean(xs)
    var = sum((x - m) ** 2 for x in xs) / (len(xs) - 1)
    return math.sqrt(var)


def _bootstrap_ci_delta(base: list[float], trial: list[float], *,
                        iters: int = BOOTSTRAP_ITERS,
                        seed: int = RNG_SEED) -> dict[str, float] | None:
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
            'confidence': 0.95, 'rng_seed': seed}


def _hedges_g(base: list[float], trial: list[float]) -> float | None:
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


def _permutation_p(base: list[float], trial: list[float], *,
                   iters: int = PERMUTATION_ITERS,
                   seed: int = RNG_SEED) -> float | None:
    """双侧置换检验 p 值。样本量不足时返回 None。"""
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


def aggregate(runs: list[dict[str, Any]]) -> dict[str, Any]:
    """按 (suite, trial, metric) 聚合，并做 trial vs baseline 统计。"""
    by_group: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for r in runs:
        by_group.setdefault((r['suite'], r['trial']), []).append(r)

    suites = sorted({r['suite'] for r in runs})
    out_suites: dict[str, Any] = {}
    for suite in suites:
        suite_groups = {k[1]: v for k, v in by_group.items() if k[0] == suite}
        baseline_runs = suite_groups.get('baseline', [])
        baseline_completed = [r for r in baseline_runs if r['status'] == 'completed']
        metric_names = _metric_names([r for rs in suite_groups.values() for r in rs])

        # 每个 trial 的原始统计
        trial_stats: dict[str, Any] = {}
        pvals: dict[str, dict[str, float]] = {m: {} for m in metric_names}
        for trial_id in sorted(suite_groups):
            group = suite_groups[trial_id]
            completed = [r for r in group if r['status'] == 'completed']
            failed = [r for r in group if r['status'] != 'completed']
            per_metric: dict[str, Any] = {}
            for metric in metric_names:
                bvals = [r['metrics'][metric] for r in baseline_completed
                         if metric in r['metrics']]
                tvals = [r['metrics'][metric] for r in completed
                         if metric in r['metrics']]
                n_failed = len(failed)
                n_missing = len(group) - len(tvals) - n_failed
                if not tvals:
                    per_metric[metric] = {
                        'n': 0, 'mean': None, 'std': None,
                        'delta_vs_baseline': None, 'ci': None,
                        'hedges_g': None, 'p_value': None,
                        'n_failed': n_failed, 'n_missing': n_missing,
                        'available': False,
                        'reason': ('all_failed' if group and len(failed) == len(group)
                                   else 'no_data'),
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
                    'available': True,
                }
                if trial_id != 'baseline' and bvals:
                    entry['baseline_n'] = len(bvals)
                    entry['baseline_mean'] = _mean(bvals)
                    entry['baseline_std'] = _std(bvals)
                    delta = _mean(tvals) - _mean(bvals)
                    entry['delta_vs_baseline'] = delta
                    entry['ci'] = _bootstrap_ci_delta(bvals, tvals)
                    entry['hedges_g'] = _hedges_g(bvals, tvals)
                    p = _permutation_p(bvals, tvals)
                    entry['p_value'] = p
                    if p is not None:
                        pvals[metric][trial_id] = p
                    bstd = entry.get('baseline_std')
                    entry['within_baseline_fluctuation'] = (
                        None if bstd is None else abs(delta) <= bstd)
                per_metric[metric] = entry
            trial_stats[trial_id] = {
                'n_runs': len(group),
                'n_completed': len(completed),
                'n_failed': len(failed),
                'seeds': sorted({r['seed'] for r in group if r['seed'] is not None}),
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

        # 探索性标记与解释
        baseline_n = len(baseline_completed)
        for trial_id, ts in trial_stats.items():
            for metric, m in ts['metrics'].items():
                if not m.get('available'):
                    m['exploratory'] = True
                    m['interpretation'] = (
                        'no_valid_runs' if m.get('reason') == 'all_failed'
                        else 'no_data')
                    continue
                n = m['n']
                bn = m.get('baseline_n', 0)
                if trial_id == 'baseline':
                    exploratory = n < MIN_RUNS_FOR_INFERENCE
                else:
                    exploratory = (n < MIN_RUNS_FOR_INFERENCE
                                   or bn < MIN_RUNS_FOR_INFERENCE)
                m['exploratory'] = exploratory
                if trial_id == 'baseline':
                    m['interpretation'] = 'baseline'
                elif m.get('delta_vs_baseline') is None:
                    m['interpretation'] = 'no_baseline'
                elif exploratory:
                    m['interpretation'] = 'exploratory (n 不足，只看方向)'
                elif m.get('within_baseline_fluctuation') is True:
                    m['interpretation'] = 'delta_within_baseline_fluctuation'
                elif m.get('p_value_holm') is not None and m['p_value_holm'] < 0.05:
                    m['interpretation'] = 'suggestive_difference (exploratory, 非显著性声明)'
                else:
                    m['interpretation'] = 'inconclusive'
                m['significance_claim'] = 'none'

        out_suites[suite] = {
            'baseline_n_completed': baseline_n,
            'baseline_n_runs': len(baseline_runs),
            'trials': trial_stats,
        }

    return {
        'statistics': {
            'version': STATS_VERSION,
            'statistical_unit': 'training_run (one seed per run)',
            'bootstrap': {'iters': BOOTSTRAP_ITERS, 'rng_seed': RNG_SEED,
                          'confidence': 0.95, 'method': 'percentile'},
            'permutation_test': {'iters': PERMUTATION_ITERS,
                                 'rng_seed': RNG_SEED + 1, 'two_sided': True},
            'effect_size': 'hedges_g',
            'multiple_comparison': 'holm_bonferroni (within metric across trials)',
            'min_runs_for_inference': MIN_RUNS_FOR_INFERENCE,
            'failed_runs_are_not_zero': True,
            'multi_sample_note': '同一次运行的多个生成样本先取均值，统计单元是 run/seed',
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


def render_markdown(agg: dict[str, Any]) -> str:
    lines = ['# 实验汇总', '',
             f'- 统计方法版本: `{agg["statistics"]["version"]}`',
             f'- 统计单元: {agg["statistics"]["statistical_unit"]}',
             f'- bootstrap: {agg["statistics"]["bootstrap"]["iters"]} 次 '
             f'(seed={agg["statistics"]["bootstrap"]["rng_seed"]})',
             f'- 多重比较校正: {agg["statistics"]["multiple_comparison"]}',
             '- 失败/中断的 run 不计入均值，绝不当 0 分；样本量不足标 exploratory。',
             '']
    if not agg['suites']:
        lines.append('（暂无已完成实验）')
        return '\n'.join(lines) + '\n'
    for suite, sdata in agg['suites'].items():
        lines += [f'## suite: {suite}', '',
                  f'- baseline 完成 run 数: {sdata["baseline_n_completed"]} / '
                  f'{sdata["baseline_n_runs"]}', '']
        for trial_id, ts in sdata['trials'].items():
            lines.append(f'### {trial_id} ({ts["tier"] or "?"})')
            lines.append(f'- runs={ts["n_runs"]} completed={ts["n_completed"]} '
                         f'failed={ts["n_failed"]} seeds={ts["seeds"]}')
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
    return '\n'.join(lines) + '\n'


def render_csv(agg: dict[str, Any]) -> str:
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(['suite', 'trial', 'tier', 'metric', 'n', 'mean', 'std',
                'delta_vs_baseline', 'ci_low', 'ci_high', 'hedges_g',
                'p_value', 'p_value_holm', 'n_failed', 'n_missing',
                'exploratory', 'interpretation'])
    for suite, sdata in agg['suites'].items():
        for trial_id, ts in sdata['trials'].items():
            for metric, m in ts['metrics'].items():
                ci = m.get('ci') or {}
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
    args = ap.parse_args()

    runs_dir = Path(args.runs_dir) if args.runs_dir else RUNS
    runs = collect_runs(runs_dir, args.suite)
    if not runs:
        print(f'没有找到 run（目录: {runs_dir}）', file=sys.stderr)
        return 1
    agg = aggregate(runs)
    if args.json:
        text = json.dumps(agg, ensure_ascii=False, indent=2, default=str) + '\n'
    elif args.csv:
        text = render_csv(agg)
    else:
        text = render_markdown(agg)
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

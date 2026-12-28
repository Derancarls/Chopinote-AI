"""从真实实验 JSON 数据生成论文图表（PDF / SVG / PNG / CSV）。

用法:
    python experiments/tools/paper_figures.py --out experiments/papers/first_paper/figures
    python experiments/tools/paper_figures.py --suite arch --out /tmp/figs
    python experiments/tools/paper_figures.py --list

八张图：
  1. training_loss_curves     训练 loss 曲线（每 run 一条，来自 train_metrics.jsonl）
  2. validation_loss_curves   验证 loss 曲线（来自 train_metrics.jsonl 的 validation 记录）
  3. ablation_comparison      消融对比（trial 均值 ± 标准差 / 各 seed 点）
  4. harmony_quality          和声质量（theory 分数 / L3 和声指标）
  5. voice_independence       声部独立性（analysis/analysis.json 的 mean_by_voice）
  6. musical_structure        音乐结构指标（benchmark L4 结构/动机指标）
  7. model_size_vs_quality    模型规模 vs 质量（按 tier 的参数量 / 质量）
  8. training_cost_vs_quality 训练成本 vs 质量（step_time / 训练步数 vs 质量）

硬约束：每个数据点都来自真实 run 目录。没有数据时该图标记 `unavailable`
（写进 `figures_manifest.json`），不生成虚构曲线/柱状图。matplotlib 缺失时
仍输出 CSV（PNG/SVG/PDF 标记 unavailable）。
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from archive import ROOT, RUNS, read_json, read_jsonl, manifest_summary, status_of  # noqa: E402
from summarize import collect_runs, extract_run_metrics  # noqa: E402

FIGURES_DIR_DEFAULT = ROOT / 'experiments' / 'papers' / 'first_paper' / 'figures'

# tier → (d_model, n_layers, n_heads, d_ff) 用于估算参数量（proxy 档）
TIER_MODEL_CFG = {
    'cpu-tiny': (64, 2, 4, 128),
    'proxy-s': (256, 4, 4, 1024),
    'proxy-l': (512, 6, 8, 2048),
    'full': (2048, 24, 32, 8192),
    'infer': None,
}


def _mpl():
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        return plt
    except Exception:  # noqa: BLE001
        return None


def _approx_params(tier: str) -> float | None:
    cfg = TIER_MODEL_CFG.get(tier)
    if not cfg:
        return None
    d, L, h, ff = cfg
    # 粗略 transformer decoder 参数量：attention 4*d^2 + FFN 2*d*ff + 层归一化
    per_layer = 4 * d * d + 2 * d * ff + 4 * d
    return float(L * per_layer + 654 * d)


def _write_csv(path: Path, header: list[str], rows: list[list[Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(header)
        for r in rows:
            w.writerow(r)


def _save_figure(fig, out_dir: Path, name: str, provenance: dict,
                 plt) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    outputs = {}
    for ext in ('png', 'svg', 'pdf'):
        p = out_dir / f'{name}.{ext}'
        fig.savefig(p, dpi=150, bbox_inches='tight')
        outputs[ext] = str(p)
    plt.close(fig)
    return outputs


def _meta() -> dict[str, Any]:
    """benchmark/metrics 版本（缺 chopinote_bench 时显式为 None，不伪造）。"""
    root_str = str(ROOT)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    try:
        from chopinote_bench import version as v
        return {'benchmark_version': v.BENCHMARK_VERSION,
                'metrics_version': v.METRICS_VERSION}
    except Exception:  # noqa: BLE001
        return {'benchmark_version': None, 'metrics_version': None}


def _runs_with_metrics(runs_dir: Path, suite: str | None) -> list[dict[str, Any]]:
    runs = collect_runs(runs_dir, suite)
    return [r for r in runs if r['status'] == 'completed']


def _manifest_entry(name: str, title: str, status: str, *, sources: list[str],
                    experiment_ids: list[str], data_rows: int,
                    outputs: dict | None = None, reason: str | None = None,
                    metric: str | None = None, x_label: str | None = None,
                    y_label: str | None = None) -> dict[str, Any]:
    entry = {
        'figure': name,
        'title': title,
        'status': status,
        'data_sources': sources,
        'experiment_ids': sorted(set(experiment_ids)),
        'data_rows': data_rows,
        'outputs': outputs or {},
        'metric': metric,
        'x_label': x_label,
        'y_label': y_label,
        'generated_at': None,
    }
    if reason:
        entry['reason'] = reason
    return entry


# ── 逐图实现 ───────────────────────────────────────────────────


def fig_training_loss(runs_dir: Path, out_dir: Path, suite: str | None,
                      manifest: list[dict]) -> None:
    name = 'training_loss_curves'
    plt = _mpl()
    series = []
    exp_ids = []
    sources = []
    rows = []
    for run in _runs_with_metrics(runs_dir, suite):
        tm = Path(run['run_dir']) / 'train_metrics.jsonl'
        if not tm.is_file():
            continue
        recs = [r for r in read_jsonl(tm)
                if '_bad_lines' not in r and r.get('record_type') == 'train']
        pts = []
        for r in recs:
            m = r.get('metrics') or {}
            v = m.get('train_loss')
            if isinstance(v, (int, float)) and math.isfinite(float(v)):
                pts.append((r.get('global_step'), float(v)))
        if not pts:
            continue
        series.append((_trial_label(run, suite), run['seed'], pts))
        exp_ids.append(run['experiment_id'])
        sources.append(str(tm))
        for step, loss in pts:
            rows.append([run['experiment_id'], _trial_label(run, suite),
                         run['seed'], step, loss])
    if not series:
        manifest.append(_manifest_entry(
            name, 'Training Loss Curves', 'unavailable', sources=sources,
            experiment_ids=exp_ids, data_rows=0,
            reason='no train_metrics.jsonl with train_loss'))
        return
    _write_csv(out_dir / f'{name}.csv',
               ['experiment_id', 'trial', 'seed', 'global_step', 'train_loss'],
               rows)
    outputs = {'csv': str(out_dir / f'{name}.csv')}
    if plt is None:
        manifest.append(_manifest_entry(
            name, 'Training Loss Curves', 'partial', sources=sources,
            experiment_ids=exp_ids, data_rows=len(rows), outputs=outputs,
            reason='matplotlib unavailable; only CSV written'))
        return
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for trial, seed, pts in series:
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        ax.plot(xs, ys, label=f'{trial} (seed {seed})', linewidth=1.5)
    ax.set_xlabel('global step')
    ax.set_ylabel('train loss')
    ax.set_title('Training Loss Curves')
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    outputs.update(_save_figure(fig, out_dir, name,
                                {'experiment_ids': exp_ids}, plt))
    manifest.append(_manifest_entry(
        name, 'Training Loss Curves', 'ok', sources=sources,
        experiment_ids=exp_ids, data_rows=len(rows), outputs=outputs,
        metric='train_loss', x_label='global_step', y_label='train_loss'))


def fig_validation_loss(runs_dir: Path, out_dir: Path, suite: str | None,
                        manifest: list[dict]) -> None:
    name = 'validation_loss_curves'
    plt = _mpl()
    series = []
    exp_ids = []
    sources = []
    rows = []
    for run in _runs_with_metrics(runs_dir, suite):
        tm = Path(run['run_dir']) / 'train_metrics.jsonl'
        if not tm.is_file():
            continue
        recs = [r for r in read_jsonl(tm)
                if '_bad_lines' not in r and r.get('record_type') == 'validation']
        pts = []
        for r in recs:
            m = r.get('metrics') or {}
            v = m.get('validation_loss')
            if isinstance(v, (int, float)) and math.isfinite(float(v)):
                pts.append((r.get('global_step'), float(v)))
        if not pts:
            continue
        series.append((_trial_label(run, suite), run['seed'], pts))
        exp_ids.append(run['experiment_id'])
        sources.append(str(tm))
        for step, loss in pts:
            rows.append([run['experiment_id'], _trial_label(run, suite),
                         run['seed'], step, loss])
    if not series:
        manifest.append(_manifest_entry(
            name, 'Validation Loss Curves', 'unavailable', sources=sources,
            experiment_ids=exp_ids, data_rows=0,
            reason='no validation records in train_metrics.jsonl'))
        return
    _write_csv(out_dir / f'{name}.csv',
               ['experiment_id', 'trial', 'seed', 'global_step', 'validation_loss'],
               rows)
    outputs = {'csv': str(out_dir / f'{name}.csv')}
    if plt is None:
        manifest.append(_manifest_entry(
            name, 'Validation Loss Curves', 'partial', sources=sources,
            experiment_ids=exp_ids, data_rows=len(rows), outputs=outputs,
            reason='matplotlib unavailable; only CSV written'))
        return
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for trial, seed, pts in series:
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        ax.plot(xs, ys, marker='o', markersize=3,
                label=f'{trial} (seed {seed})', linewidth=1.5)
    ax.set_xlabel('global step')
    ax.set_ylabel('validation loss')
    ax.set_title('Validation Loss Curves')
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    outputs.update(_save_figure(fig, out_dir, name,
                                {'experiment_ids': exp_ids}, plt))
    manifest.append(_manifest_entry(
        name, 'Validation Loss Curves', 'ok', sources=sources,
        experiment_ids=exp_ids, data_rows=len(rows), outputs=outputs,
        metric='validation_loss', x_label='global_step', y_label='validation_loss'))


def _trial_label(run: dict[str, Any], suite: str | None) -> str:
    """未指定 suite 时用 `suite:trial` 防止不同 suite 的同名 trial 混在一起。"""
    return run['trial'] if suite else f"{run['suite']}:{run['trial']}"


def _trial_metric(runs_dir: Path, suite: str | None, metric: str
                  ) -> dict[str, dict[str, Any]]:
    """{trial_label: {seeds, values, mean, std, experiment_ids}}"""
    out: dict[str, dict[str, Any]] = {}
    for run in _runs_with_metrics(runs_dir, suite):
        if metric not in run['metrics']:
            continue
        d = out.setdefault(_trial_label(run, suite), {
            'values': [], 'seeds': [], 'experiment_ids': []})
        d['values'].append(float(run['metrics'][metric]))
        d['seeds'].append(run['seed'])
        d['experiment_ids'].append(run['experiment_id'])
    for d in out.values():
        vals = d['values']
        d['mean'] = sum(vals) / len(vals)
        if len(vals) > 1:
            m = d['mean']
            d['std'] = math.sqrt(sum((x - m) ** 2 for x in vals) / (len(vals) - 1))
        else:
            d['std'] = None
    return out


def fig_ablation_comparison(runs_dir: Path, out_dir: Path, suite: str | None,
                            manifest: list[dict]) -> None:
    name = 'ablation_comparison'
    plt = _mpl()
    data = _trial_metric(runs_dir, suite, 'eval_score_mean')
    if not data:
        data = _trial_metric(runs_dir, suite, 'train_loss')
        metric = 'train_loss'
    else:
        metric = 'eval_score_mean'
    if not data:
        manifest.append(_manifest_entry(
            name, 'Ablation Comparison', 'unavailable', sources=[],
            experiment_ids=[], data_rows=0,
            reason='no trial has eval_score_mean or train_loss'))
        return
    rows = []
    exp_ids = []
    sources = []
    trials = sorted(data)
    for t in trials:
        d = data[t]
        rows.append([t, metric, len(d['values']), d['mean'], d['std']]
                    + d['values'])
        exp_ids.extend(d['experiment_ids'])
        for eid in d['experiment_ids']:
            sources.append(str(Path(runs_dir) / eid))
    _write_csv(out_dir / f'{name}.csv',
               ['trial', 'metric', 'n', 'mean', 'std', 'values'], rows)
    outputs = {'csv': str(out_dir / f'{name}.csv')}
    if plt is None:
        manifest.append(_manifest_entry(
            name, 'Ablation Comparison', 'partial', sources=sources,
            experiment_ids=exp_ids, data_rows=len(rows), outputs=outputs,
            reason='matplotlib unavailable; only CSV written'))
        return
    fig, ax = plt.subplots(figsize=(8, 4.5))
    means = [data[t]['mean'] for t in trials]
    errs = [data[t]['std'] or 0 for t in trials]
    ax.bar(range(len(trials)), means, yerr=errs, capsize=3, alpha=0.8)
    for i, t in enumerate(trials):
        for v in data[t]['values']:
            ax.plot(i, v, 'o', color='black', markersize=3, alpha=0.6)
    ax.set_xticks(range(len(trials)))
    ax.set_xticklabels(trials, rotation=45, ha='right', fontsize=7)
    ax.set_ylabel(metric)
    ax.set_title(f'Ablation Comparison ({metric})')
    ax.grid(alpha=0.3, axis='y')
    outputs.update(_save_figure(fig, out_dir, name,
                                {'experiment_ids': exp_ids}, plt))
    manifest.append(_manifest_entry(
        name, 'Ablation Comparison', 'ok', sources=sources,
        experiment_ids=exp_ids, data_rows=len(rows), outputs=outputs,
        metric=metric, x_label='trial', y_label=metric))


def fig_harmony_quality(runs_dir: Path, out_dir: Path, suite: str | None,
                        manifest: list[dict]) -> None:
    name = 'harmony_quality_comparison'
    plt = _mpl()
    metrics = ['bench_l3_parallel_fifths_per_100_bars',
               'bench_l3_parallel_octaves_per_100_bars',
               'bench_l3_leading_tone_per_100_bars',
               'analysis_theory_mean']
    data = {m: _trial_metric(runs_dir, suite, m) for m in metrics}
    present = [m for m in metrics if data[m]]
    if not present:
        manifest.append(_manifest_entry(
            name, 'Harmony Quality Comparison', 'unavailable', sources=[],
            experiment_ids=[], data_rows=0,
            reason='no harmony-related metrics (bench L3 or analysis theory)'))
        return
    rows = []
    exp_ids = []
    sources = []
    trials = sorted({t for m in present for t in data[m]})
    for t in trials:
        for m in present:
            d = data[m].get(t)
            if not d:
                continue
            rows.append([t, m, len(d['values']), d['mean'], d['std']]
                        + d['values'])
            exp_ids.extend(d['experiment_ids'])
            for eid in d['experiment_ids']:
                sources.append(str(Path(runs_dir) / eid))
    _write_csv(out_dir / f'{name}.csv',
               ['trial', 'metric', 'n', 'mean', 'std', 'values'], rows)
    outputs = {'csv': str(out_dir / f'{name}.csv')}
    if plt is None:
        manifest.append(_manifest_entry(
            name, 'Harmony Quality Comparison', 'partial', sources=sources,
            experiment_ids=exp_ids, data_rows=len(rows), outputs=outputs,
            reason='matplotlib unavailable; only CSV written'))
        return
    fig, ax = plt.subplots(figsize=(8, 4.5))
    width = 0.8 / len(present)
    for i, m in enumerate(present):
        xs = [j + i * width for j in range(len(trials))]
        ys = [(data[m].get(t, {}).get('mean') or 0) for t in trials]
        ax.bar(xs, ys, width=width, label=m)
    ax.set_xticks([j + width * (len(present) - 1) / 2
                   for j in range(len(trials))])
    ax.set_xticklabels(trials, rotation=45, ha='right', fontsize=7)
    ax.set_ylabel('score / violations per 100 bars')
    ax.set_title('Harmony Quality Comparison')
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3, axis='y')
    outputs.update(_save_figure(fig, out_dir, name,
                                {'experiment_ids': exp_ids}, plt))
    manifest.append(_manifest_entry(
        name, 'Harmony Quality Comparison', 'ok', sources=sources,
        experiment_ids=exp_ids, data_rows=len(rows), outputs=outputs,
        metric=','.join(present), x_label='trial', y_label='metric'))


def fig_voice_independence(runs_dir: Path, out_dir: Path, suite: str | None,
                           manifest: list[dict]) -> None:
    name = 'voice_independence_comparison'
    plt = _mpl()
    rows = []
    exp_ids = []
    sources = []
    per_trial: dict[str, dict[str, list[float]]] = {}
    for run in _runs_with_metrics(runs_dir, suite):
        an_path = Path(run['run_dir']) / 'analysis' / 'analysis.json'
        if not an_path.is_file():
            continue
        try:
            an = read_json(an_path)
        except Exception:  # noqa: BLE001
            continue
        vi = an.get('voice_independence') or {}
        if not vi.get('available'):
            continue
        for voice, val in (vi.get('mean_by_voice') or {}).items():
            if isinstance(val, (int, float)):
                per_trial.setdefault(_trial_label(run, suite), {}).setdefault(
                    str(voice), []).append(float(val))
                rows.append([run['experiment_id'], _trial_label(run, suite),
                             run['seed'], voice, val])
        exp_ids.append(run['experiment_id'])
        sources.append(str(an_path))
    if not rows:
        manifest.append(_manifest_entry(
            name, 'Voice Independence Comparison', 'unavailable',
            sources=sources, experiment_ids=exp_ids, data_rows=0,
            reason='no analysis.json with voice_independence'))
        return
    _write_csv(out_dir / f'{name}.csv',
               ['experiment_id', 'trial', 'seed', 'voice', 'independence'],
               rows)
    outputs = {'csv': str(out_dir / f'{name}.csv')}
    if plt is None:
        manifest.append(_manifest_entry(
            name, 'Voice Independence Comparison', 'partial', sources=sources,
            experiment_ids=exp_ids, data_rows=len(rows), outputs=outputs,
            reason='matplotlib unavailable; only CSV written'))
        return
    fig, ax = plt.subplots(figsize=(7, 4.5))
    voices = sorted({v for t in per_trial.values() for v in t})
    trials = sorted(per_trial)
    width = 0.8 / max(1, len(voices))
    for i, v in enumerate(voices):
        xs = [j + i * width for j in range(len(trials))]
        ys = []
        for t in trials:
            vals = per_trial[t].get(v) or [0.0]
            ys.append(sum(vals) / len(vals))
        ax.bar(xs, ys, width=width, label=f'voice {v}')
    ax.set_xticks([j + width * (len(voices) - 1) / 2
                   for j in range(len(trials))])
    ax.set_xticklabels(trials, rotation=45, ha='right', fontsize=7)
    ax.set_ylabel('voice independence')
    ax.set_title('Voice Independence Comparison')
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3, axis='y')
    outputs.update(_save_figure(fig, out_dir, name,
                                {'experiment_ids': exp_ids}, plt))
    manifest.append(_manifest_entry(
        name, 'Voice Independence Comparison', 'ok', sources=sources,
        experiment_ids=exp_ids, data_rows=len(rows), outputs=outputs,
        metric='voice_independence', x_label='trial', y_label='independence'))


def fig_musical_structure(runs_dir: Path, out_dir: Path, suite: str | None,
                          manifest: list[dict]) -> None:
    name = 'musical_structure_metrics'
    plt = _mpl()
    metrics = ['bench_l4_key_match_rate', 'bench_l4_time_sig_match_rate',
               'bench_l4_motif_recurrence_rate',
               'bench_l4_contour_recurrence_rate']
    data = {m: _trial_metric(runs_dir, suite, m) for m in metrics}
    present = [m for m in metrics if data[m]]
    if not present:
        manifest.append(_manifest_entry(
            name, 'Musical Structure Metrics', 'unavailable', sources=[],
            experiment_ids=[], data_rows=0,
            reason='no benchmark L4 structural metrics'))
        return
    rows = []
    exp_ids = []
    sources = []
    trials = sorted({t for m in present for t in data[m]})
    for t in trials:
        for m in present:
            d = data[m].get(t)
            if not d:
                continue
            rows.append([t, m, len(d['values']), d['mean'], d['std']]
                        + d['values'])
            exp_ids.extend(d['experiment_ids'])
            for eid in d['experiment_ids']:
                sources.append(str(Path(runs_dir) / eid))
    _write_csv(out_dir / f'{name}.csv',
               ['trial', 'metric', 'n', 'mean', 'std', 'values'], rows)
    outputs = {'csv': str(out_dir / f'{name}.csv')}
    if plt is None:
        manifest.append(_manifest_entry(
            name, 'Musical Structure Metrics', 'partial', sources=sources,
            experiment_ids=exp_ids, data_rows=len(rows), outputs=outputs,
            reason='matplotlib unavailable; only CSV written'))
        return
    fig, ax = plt.subplots(figsize=(8, 4.5))
    width = 0.8 / len(present)
    for i, m in enumerate(present):
        xs = [j + i * width for j in range(len(trials))]
        ys = [(data[m].get(t, {}).get('mean') or 0) for t in trials]
        ax.bar(xs, ys, width=width, label=m.replace('bench_l4_', ''))
    ax.set_xticks([j + width * (len(present) - 1) / 2
                   for j in range(len(trials))])
    ax.set_xticklabels(trials, rotation=45, ha='right', fontsize=7)
    ax.set_ylabel('rate')
    ax.set_title('Musical Structure Metrics')
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3, axis='y')
    outputs.update(_save_figure(fig, out_dir, name,
                                {'experiment_ids': exp_ids}, plt))
    manifest.append(_manifest_entry(
        name, 'Musical Structure Metrics', 'ok', sources=sources,
        experiment_ids=exp_ids, data_rows=len(rows), outputs=outputs,
        metric=','.join(present), x_label='trial', y_label='rate'))


def fig_model_size_vs_quality(runs_dir: Path, out_dir: Path, suite: str | None,
                              manifest: list[dict]) -> None:
    name = 'model_size_vs_quality'
    plt = _mpl()
    rows = []
    exp_ids = []
    sources = []
    for run in _runs_with_metrics(runs_dir, suite):
        tier = run.get('tier')
        params = _approx_params(tier)
        if params is None:
            continue
        metric = None
        for m in ('eval_score_mean', 'bench_l1_pass_rate', 'train_loss'):
            if m in run['metrics']:
                metric = m
                break
        if metric is None:
            continue
        rows.append([run['experiment_id'], _trial_label(run, suite),
                     run['seed'], tier, params, metric,
                     run['metrics'][metric]])
        exp_ids.append(run['experiment_id'])
        sources.append(str(Path(run['run_dir'])))
    if not rows:
        manifest.append(_manifest_entry(
            name, 'Model Size vs Quality', 'unavailable', sources=sources,
            experiment_ids=exp_ids, data_rows=0,
            reason='no completed run with tier and a quality metric'))
        return
    _write_csv(out_dir / f'{name}.csv',
               ['experiment_id', 'trial', 'seed', 'tier', 'approx_params',
                'metric', 'value'], rows)
    outputs = {'csv': str(out_dir / f'{name}.csv')}
    if plt is None:
        manifest.append(_manifest_entry(
            name, 'Model Size vs Quality', 'partial', sources=sources,
            experiment_ids=exp_ids, data_rows=len(rows), outputs=outputs,
            reason='matplotlib unavailable; only CSV written'))
        return
    fig, ax = plt.subplots(figsize=(7, 4.5))
    metric = rows[0][5]
    for r in rows:
        ax.plot(r[4], r[6], 'o')
        ax.annotate(r[1], (r[4], r[6]), fontsize=6,
                    xytext=(3, 3), textcoords='offset points')
    ax.set_xscale('log')
    ax.set_xlabel('approx params (log)')
    ax.set_ylabel(metric)
    ax.set_title('Model Size vs Quality')
    ax.grid(alpha=0.3)
    outputs.update(_save_figure(fig, out_dir, name,
                                {'experiment_ids': exp_ids}, plt))
    manifest.append(_manifest_entry(
        name, 'Model Size vs Quality', 'ok', sources=sources,
        experiment_ids=exp_ids, data_rows=len(rows), outputs=outputs,
        metric=metric, x_label='approx_params', y_label=metric))


def fig_training_cost_vs_quality(runs_dir: Path, out_dir: Path, suite: str | None,
                                 manifest: list[dict]) -> None:
    name = 'training_cost_vs_quality'
    plt = _mpl()
    rows = []
    exp_ids = []
    sources = []
    for run in _runs_with_metrics(runs_dir, suite):
        tm = Path(run['run_dir']) / 'train_metrics.jsonl'
        if not tm.is_file():
            continue
        recs = [r for r in read_jsonl(tm)
                if '_bad_lines' not in r and r.get('record_type') == 'train']
        if not recs:
            continue
        steps = len(recs)
        step_time = None
        for r in recs:
            v = (r.get('metrics') or {}).get('step_time_sec')
            if isinstance(v, (int, float)):
                step_time = float(v)
        if step_time is None:
            continue
        cost = steps * step_time
        metric = None
        for m in ('eval_score_mean', 'bench_l1_pass_rate', 'train_loss'):
            if m in run['metrics']:
                metric = m
                break
        if metric is None:
            continue
        rows.append([run['experiment_id'], _trial_label(run, suite),
                     run['seed'], steps, step_time, cost, metric,
                     run['metrics'][metric]])
        exp_ids.append(run['experiment_id'])
        sources.append(str(tm))
    if not rows:
        manifest.append(_manifest_entry(
            name, 'Training Cost vs Quality', 'unavailable', sources=sources,
            experiment_ids=exp_ids, data_rows=0,
            reason='no run with train step_time and quality metric'))
        return
    _write_csv(out_dir / f'{name}.csv',
               ['experiment_id', 'trial', 'seed', 'steps', 'step_time_sec',
                'approx_train_sec', 'metric', 'value'], rows)
    outputs = {'csv': str(out_dir / f'{name}.csv')}
    if plt is None:
        manifest.append(_manifest_entry(
            name, 'Training Cost vs Quality', 'partial', sources=sources,
            experiment_ids=exp_ids, data_rows=len(rows), outputs=outputs,
            reason='matplotlib unavailable; only CSV written'))
        return
    fig, ax = plt.subplots(figsize=(7, 4.5))
    metric = rows[0][6]
    for r in rows:
        ax.plot(r[5], r[7], 'o')
        ax.annotate(r[1], (r[5], r[7]), fontsize=6,
                    xytext=(3, 3), textcoords='offset points')
    ax.set_xlabel('approx training seconds (steps x step_time)')
    ax.set_ylabel(metric)
    ax.set_title('Training Cost vs Quality')
    ax.grid(alpha=0.3)
    outputs.update(_save_figure(fig, out_dir, name,
                                {'experiment_ids': exp_ids}, plt))
    manifest.append(_manifest_entry(
        name, 'Training Cost vs Quality', 'ok', sources=sources,
        experiment_ids=exp_ids, data_rows=len(rows), outputs=outputs,
        metric=metric, x_label='approx_train_sec', y_label=metric))


FIGURES = [
    ('training_loss_curves', fig_training_loss),
    ('validation_loss_curves', fig_validation_loss),
    ('ablation_comparison', fig_ablation_comparison),
    ('harmony_quality_comparison', fig_harmony_quality),
    ('voice_independence_comparison', fig_voice_independence),
    ('musical_structure_metrics', fig_musical_structure),
    ('model_size_vs_quality', fig_model_size_vs_quality),
    ('training_cost_vs_quality', fig_training_cost_vs_quality),
]


def main() -> int:
    ap = argparse.ArgumentParser(description='生成论文图表（真实数据）')
    ap.add_argument('--runs-dir', default=None)
    ap.add_argument('--out', default=str(FIGURES_DIR_DEFAULT))
    ap.add_argument('--suite', default=None)
    ap.add_argument('--list', action='store_true', help='列出图名后退出')
    args = ap.parse_args()
    if args.list:
        for name, _ in FIGURES:
            print(name)
        return 0
    runs_dir = Path(args.runs_dir) if args.runs_dir else RUNS
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest: list[dict[str, Any]] = []
    for _name, fn in FIGURES:
        try:
            fn(runs_dir, out_dir, args.suite, manifest)
        except Exception as e:  # noqa: BLE001
            manifest.append({
                'figure': _name, 'status': 'failed',
                'reason': f'{type(e).__name__}: {e}',
                'data_sources': [], 'experiment_ids': [], 'data_rows': 0,
                'outputs': {},
            })
    from datetime import datetime, timezone
    now = datetime.now(timezone.utc).isoformat(timespec='seconds')
    for e in manifest:
        e['generated_at'] = now
    meta = _meta()
    payload = {
        'generated_at': now,
        'runs_dir': str(runs_dir),
        'suite_filter': args.suite,
        'versions': meta,
        'figures': manifest,
    }
    (out_dir / 'figures_manifest.json').write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8')
    ok = sum(1 for e in manifest if e['status'] == 'ok')
    unavail = sum(1 for e in manifest if e['status'] == 'unavailable')
    print(f'figures: ok={ok} unavailable={unavail} total={len(manifest)} '
          f'→ {out_dir}')
    for e in manifest:
        print(f"  {e['status']:12s} {e['figure']}"
              + (f"  ({e.get('reason')})" if e.get('reason') else ''))
    return 0


if __name__ == '__main__':
    sys.exit(main())

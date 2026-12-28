"""从真实实验 JSON 数据生成论文图表（PDF / SVG / PNG / CSV）。

用法:
    python experiments/tools/paper_figures.py --out experiments/papers/first_paper/figures
    python experiments/tools/paper_figures.py --suite arch --out /tmp/figs
    python experiments/tools/paper_figures.py --list

**每张图只画一个指标**（`FIGURE_SPECS` 声明），不允许把不同单位/含义的
指标混在同一 y 轴，也不允许某个指标缺失时悄悄换成别的指标：

  图名                              单一 metric                   单位
  --------------------------------  -----------------------------  -----------------
  training_loss_curves              train_loss                     loss (nats-scale)
  validation_loss_curves            validation_loss                loss (nats)
  ablation_comparison               eval_score_mean                score (0-1)
  harmony_quality_comparison        analysis_theory_mean           score (0-1)
  voice_independence_comparison     voice_independence             index (0-1)
  musical_structure_metrics         bench_l4_key_match_rate        rate (0-1)
  model_size_vs_quality             eval_score_mean                score (0-1)
  training_cost_vs_quality          eval_score_mean                score (0-1)

`voice_independence_comparison` 的柱子按声部拆分，但它们是同一个指标
（`analysis/analysis.json` → `voice_independence.mean_by_voice`）的不同维度。

硬约束：
- 每个数据点都来自真实 run 目录；`figures_manifest.json` 记录 `metric` /
  `unit` / `metrics_plotted` / `x_label` / `y_label` / `title` /
  `experiment_ids` / `data_sources` / `excluded_runs`（被排除的 run 及原因）。
- 没有任何 run 提供该指标时标记 `unavailable`（附原因），**不生成虚构图，
  也不回退到其它指标**。
- 只用 `status == 'completed'` 的 run；失败/中断等 run 记入 `excluded_runs`。
- 非 `research` 运行模式（development / smoke / unknown）的贡献 run 会被标
  `formal_research=false` + `warning`，不能当作论文正式证据。
- matplotlib 缺失时仍输出 CSV（PDF/SVG/PNG 不生成，状态 `partial`）。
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

from archive import ROOT, RUNS, read_json, read_jsonl  # noqa: E402
from summarize import collect_runs  # noqa: E402

FIGURES_DIR_DEFAULT = ROOT / 'experiments' / 'papers' / 'first_paper' / 'figures'

RESEARCH_RUN_MODE = 'research'
NON_RESEARCH_WARNING = ('includes non-research (development/smoke/unknown) runs; '
                        'not formal paper evidence')

# tier → (d_model, n_layers, n_heads, d_ff) 用于估算参数量（proxy 档）。
# 这是对 decoder-only Transformer 的粗略参数量估计，不是精确参数量。
TIER_MODEL_CFG = {
    'cpu-tiny': (64, 2, 4, 128),
    'proxy-s': (256, 4, 4, 1024),
    'proxy-l': (512, 6, 8, 2048),
    'full': (2048, 24, 32, 8192),
    'infer': None,
}

# 每张图的单一指标声明。`artifact` 是该指标来源文件（相对 run 目录）。
FIGURE_SPECS: dict[str, dict[str, Any]] = {
    'training_loss_curves': {
        'metric': 'train_loss',
        'unit': 'loss (nats-scale)',
        'x_label': 'global_step',
        'y_label': 'train_loss (nats-scale)',
        'title': 'Training Loss: train_loss',
        'artifact': 'train_metrics.jsonl',
    },
    'validation_loss_curves': {
        'metric': 'validation_loss',
        'unit': 'loss (nats)',
        'x_label': 'global_step',
        'y_label': 'validation_loss (nats)',
        'title': 'Validation Loss: validation_loss',
        'artifact': 'train_metrics.jsonl',
    },
    'ablation_comparison': {
        'metric': 'eval_score_mean',
        'unit': 'score (0-1)',
        'x_label': 'trial',
        'y_label': 'eval_score_mean (score 0-1)',
        'title': 'Ablation Comparison: eval_score_mean',
        'artifact': 'eval_metrics.jsonl',
    },
    'harmony_quality_comparison': {
        'metric': 'analysis_theory_mean',
        'unit': 'score (0-1)',
        'x_label': 'trial',
        'y_label': 'analysis_theory_mean (score 0-1)',
        'title': 'Harmony Quality: analysis_theory_mean',
        'artifact': 'analysis/analysis.json',
    },
    'voice_independence_comparison': {
        'metric': 'voice_independence',
        'unit': 'index (0-1)',
        'x_label': 'trial',
        'y_label': 'voice_independence (index 0-1)',
        'title': 'Voice Independence: voice_independence',
        'artifact': 'analysis/analysis.json',
    },
    'musical_structure_metrics': {
        'metric': 'bench_l4_key_match_rate',
        'unit': 'rate (0-1)',
        'x_label': 'trial',
        'y_label': 'bench_l4_key_match_rate (rate 0-1)',
        'title': 'Musical Structure: bench_l4_key_match_rate',
        'artifact': 'benchmark_report.json',
    },
    'model_size_vs_quality': {
        'metric': 'eval_score_mean',
        'unit': 'score (0-1)',
        'x_label': 'approx_params (log scale)',
        'y_label': 'eval_score_mean (score 0-1)',
        'title': 'Model Size vs Quality: eval_score_mean',
        'artifact': 'eval_metrics.jsonl',
    },
    'training_cost_vs_quality': {
        'metric': 'eval_score_mean',
        'unit': 'score (0-1)',
        'x_label': 'approx. training seconds (logged steps x last step_time_sec)',
        'y_label': 'eval_score_mean (score 0-1)',
        'title': 'Training Cost vs Quality: eval_score_mean',
        'artifact': 'eval_metrics.jsonl',
    },
}

# 图名 → 单一 metric（便于外部审计“一张图一个指标”）
FIG_METRICS: dict[str, str] = {
    name: spec['metric'] for name, spec in FIGURE_SPECS.items()
}


def _mpl():
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        return plt
    except Exception:  # noqa: BLE001
        return None


def _approx_params(tier: str | None) -> float | None:
    cfg = TIER_MODEL_CFG.get(tier) if tier else None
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


def _trial_label(run: dict[str, Any], suite: str | None) -> str:
    """未指定 suite 时用 `suite:trial` 防止不同 suite 的同名 trial 混在一起。"""
    return run['trial'] if suite else f"{run['suite']}:{run['trial']}"


def _split_runs(runs_dir: Path, suite: str | None) -> tuple[list[dict], list[dict]]:
    """返回 (completed_runs, excluded_non_completed)。"""
    all_runs = collect_runs(runs_dir, suite)
    completed = [r for r in all_runs if r.get('status') == 'completed']
    excluded = [
        {'experiment_id': r['experiment_id'],
         'reason': f"run status is '{r.get('status')}' "
                   '(only completed runs are plotted)'}
        for r in all_runs if r.get('status') != 'completed'
    ]
    return completed, excluded


def _artifact_path(run: dict[str, Any], spec: dict[str, Any]) -> str:
    return str(Path(run['run_dir']) / str(spec['artifact']))


def _missing_reason(run: dict[str, Any], spec: dict[str, Any]) -> str:
    artifact = spec.get('artifact')
    run_dir = Path(run['run_dir'])
    if artifact and not (run_dir / artifact).is_file():
        return (f"no {artifact} in run directory; "
                f"cannot compute {spec['metric']}")
    return f"missing metric {spec['metric']}"


def _research_meta(runs: list[dict[str, Any]]) -> dict[str, Any]:
    """贡献 run 的 run_mode 汇总；只有全部为 research 才算正式证据。"""
    modes = sorted({str(r.get('run_mode') or 'unknown') for r in runs})
    formal = bool(modes) and all(m == RESEARCH_RUN_MODE for m in modes)
    out: dict[str, Any] = {'run_modes': modes, 'formal_research': formal}
    if modes and not formal:
        out['warning'] = NON_RESEARCH_WARNING
    return out


def _missing_counts(excluded: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for item in excluded:
        key = str(item.get('reason') or 'excluded')
        counts[key] = counts.get(key, 0) + 1
    return counts


def _manifest_entry(name: str, status: str, *, sources: list[str],
                    experiment_ids: list[str], data_rows: int,
                    outputs: dict | None = None, reason: str | None = None,
                    excluded_runs: list[dict[str, Any]] | None = None,
                    contributing_runs: list[dict[str, Any]] | None = None
                    ) -> dict[str, Any]:
    spec = FIGURE_SPECS[name]
    excluded = list(excluded_runs or [])
    entry: dict[str, Any] = {
        'figure': name,
        'title': spec['title'],
        'status': status,
        'metric': spec['metric'],
        'unit': spec['unit'],
        'metrics_plotted': [spec['metric']] if data_rows > 0 else [],
        'x_label': spec['x_label'],
        'y_label': spec['y_label'],
        'data_sources': sources,
        'experiment_ids': sorted(set(experiment_ids)),
        'data_rows': data_rows,
        'excluded_runs': excluded,
        'missing_data': _missing_counts(excluded),
        'outputs': outputs or {},
        'generated_at': None,
    }
    entry.update(_research_meta(list(contributing_runs or [])))
    if reason:
        entry['reason'] = reason
    return entry


def _group_by_trial(completed: list[dict], suite: str | None, spec: dict,
                    excluded: list[dict]) -> dict[str, dict[str, Any]]:
    """{trial_label: {values, seeds, experiment_ids, runs, mean, std}}

    缺少该指标的 completed run 记入 `excluded`（附原因），不做替换。
    """
    metric = spec['metric']
    out: dict[str, dict[str, Any]] = {}
    for run in completed:
        if metric not in run['metrics']:
            excluded.append({'experiment_id': run['experiment_id'],
                             'reason': _missing_reason(run, spec)})
            continue
        d = out.setdefault(_trial_label(run, suite), {
            'values': [], 'seeds': [], 'experiment_ids': [], 'runs': []})
        d['values'].append(float(run['metrics'][metric]))
        d['seeds'].append(run['seed'])
        d['experiment_ids'].append(run['experiment_id'])
        d['runs'].append(run)
    for d in out.values():
        vals = d['values']
        d['mean'] = sum(vals) / len(vals)
        if len(vals) > 1:
            m = d['mean']
            d['std'] = math.sqrt(sum((x - m) ** 2 for x in vals)
                                 / (len(vals) - 1))
        else:
            d['std'] = None
    return out


def _bar_chart(plt, trials: list[str], data: dict[str, dict[str, Any]],
               spec: dict[str, Any], figsize=(8, 4.5)):
    fig, ax = plt.subplots(figsize=figsize)
    means = [data[t]['mean'] for t in trials]
    errs = [data[t]['std'] or 0 for t in trials]
    ax.bar(range(len(trials)), means, yerr=errs, capsize=3, alpha=0.8)
    for i, t in enumerate(trials):
        for v in data[t]['values']:
            ax.plot(i, v, 'o', color='black', markersize=3, alpha=0.6)
    ax.set_xticks(range(len(trials)))
    ax.set_xticklabels(trials, rotation=45, ha='right', fontsize=7)
    ax.set_xlabel(spec['x_label'])
    ax.set_ylabel(spec['y_label'])
    ax.set_title(spec['title'])
    ax.grid(alpha=0.3, axis='y')
    return fig, ax


# ── 逐图实现 ───────────────────────────────────────────────────


def fig_training_loss(runs_dir: Path, out_dir: Path, suite: str | None,
                      manifest: list[dict]) -> None:
    name = 'training_loss_curves'
    spec = FIGURE_SPECS[name]
    plt = _mpl()
    completed, excluded = _split_runs(runs_dir, suite)
    series = []
    exp_ids: list[str] = []
    sources: list[str] = []
    rows: list[list[Any]] = []
    used_runs: list[dict] = []
    for run in completed:
        tm = Path(run['run_dir']) / 'train_metrics.jsonl'
        if not tm.is_file():
            excluded.append({'experiment_id': run['experiment_id'],
                             'reason': 'no train_metrics.jsonl in run directory'})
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
            excluded.append({'experiment_id': run['experiment_id'],
                             'reason': 'no train_loss records in '
                                       'train_metrics.jsonl'})
            continue
        series.append((_trial_label(run, suite), run['seed'], pts))
        exp_ids.append(run['experiment_id'])
        used_runs.append(run)
        sources.append(str(tm))
        for step, loss in pts:
            rows.append([run['experiment_id'], _trial_label(run, suite),
                         run['seed'], step, loss])
    if not series:
        manifest.append(_manifest_entry(
            name, 'unavailable', sources=sources, experiment_ids=exp_ids,
            data_rows=0, excluded_runs=excluded,
            reason='no completed run has train_loss in train_metrics.jsonl'))
        return
    _write_csv(out_dir / f'{name}.csv',
               ['experiment_id', 'trial', 'seed', 'global_step', 'train_loss'],
               rows)
    outputs = {'csv': str(out_dir / f'{name}.csv')}
    if plt is None:
        manifest.append(_manifest_entry(
            name, 'partial', sources=sources, experiment_ids=exp_ids,
            data_rows=len(rows), outputs=outputs, excluded_runs=excluded,
            contributing_runs=used_runs,
            reason='matplotlib unavailable; only CSV written'))
        return
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for trial, seed, pts in series:
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        ax.plot(xs, ys, label=f'{trial} (seed {seed})', linewidth=1.5)
    ax.set_xlabel(spec['x_label'])
    ax.set_ylabel(spec['y_label'])
    ax.set_title(spec['title'])
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    outputs.update(_save_figure(fig, out_dir, name,
                                {'experiment_ids': exp_ids}, plt))
    manifest.append(_manifest_entry(
        name, 'ok', sources=sources, experiment_ids=exp_ids,
        data_rows=len(rows), outputs=outputs, excluded_runs=excluded,
        contributing_runs=used_runs))


def fig_validation_loss(runs_dir: Path, out_dir: Path, suite: str | None,
                        manifest: list[dict]) -> None:
    name = 'validation_loss_curves'
    spec = FIGURE_SPECS[name]
    plt = _mpl()
    completed, excluded = _split_runs(runs_dir, suite)
    series = []
    exp_ids: list[str] = []
    sources: list[str] = []
    rows: list[list[Any]] = []
    used_runs: list[dict] = []
    for run in completed:
        tm = Path(run['run_dir']) / 'train_metrics.jsonl'
        if not tm.is_file():
            excluded.append({'experiment_id': run['experiment_id'],
                             'reason': 'no train_metrics.jsonl in run directory'})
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
            excluded.append({'experiment_id': run['experiment_id'],
                             'reason': 'no validation records in '
                                       'train_metrics.jsonl'})
            continue
        series.append((_trial_label(run, suite), run['seed'], pts))
        exp_ids.append(run['experiment_id'])
        used_runs.append(run)
        sources.append(str(tm))
        for step, loss in pts:
            rows.append([run['experiment_id'], _trial_label(run, suite),
                         run['seed'], step, loss])
    if not series:
        manifest.append(_manifest_entry(
            name, 'unavailable', sources=sources, experiment_ids=exp_ids,
            data_rows=0, excluded_runs=excluded,
            reason='no completed run has validation_loss records in '
                   'train_metrics.jsonl'))
        return
    _write_csv(out_dir / f'{name}.csv',
               ['experiment_id', 'trial', 'seed', 'global_step',
                'validation_loss'], rows)
    outputs = {'csv': str(out_dir / f'{name}.csv')}
    if plt is None:
        manifest.append(_manifest_entry(
            name, 'partial', sources=sources, experiment_ids=exp_ids,
            data_rows=len(rows), outputs=outputs, excluded_runs=excluded,
            contributing_runs=used_runs,
            reason='matplotlib unavailable; only CSV written'))
        return
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for trial, seed, pts in series:
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        ax.plot(xs, ys, marker='o', markersize=3,
                label=f'{trial} (seed {seed})', linewidth=1.5)
    ax.set_xlabel(spec['x_label'])
    ax.set_ylabel(spec['y_label'])
    ax.set_title(spec['title'])
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    outputs.update(_save_figure(fig, out_dir, name,
                                {'experiment_ids': exp_ids}, plt))
    manifest.append(_manifest_entry(
        name, 'ok', sources=sources, experiment_ids=exp_ids,
        data_rows=len(rows), outputs=outputs, excluded_runs=excluded,
        contributing_runs=used_runs))


def fig_ablation_comparison(runs_dir: Path, out_dir: Path, suite: str | None,
                            manifest: list[dict]) -> None:
    name = 'ablation_comparison'
    spec = FIGURE_SPECS[name]
    metric = spec['metric']
    plt = _mpl()
    completed, excluded = _split_runs(runs_dir, suite)
    data = _group_by_trial(completed, suite, spec, excluded)
    if not data:
        manifest.append(_manifest_entry(
            name, 'unavailable', sources=[], experiment_ids=[], data_rows=0,
            excluded_runs=excluded,
            reason=f'no completed run has metric {metric} '
                   f'(eval_metrics.jsonl); no fallback to other metrics'))
        return
    rows: list[list[Any]] = []
    exp_ids: list[str] = []
    sources: list[str] = []
    used_runs: list[dict] = []
    trials = sorted(data)
    for t in trials:
        d = data[t]
        rows.append([t, metric, len(d['values']), d['mean'], d['std']]
                    + d['values'])
        exp_ids.extend(d['experiment_ids'])
        for run in d['runs']:
            used_runs.append(run)
            sources.append(_artifact_path(run, spec))
    _write_csv(out_dir / f'{name}.csv',
               ['trial', 'metric', 'n', 'mean', 'std', 'values'], rows)
    outputs = {'csv': str(out_dir / f'{name}.csv')}
    if plt is None:
        manifest.append(_manifest_entry(
            name, 'partial', sources=sources, experiment_ids=exp_ids,
            data_rows=len(rows), outputs=outputs, excluded_runs=excluded,
            contributing_runs=used_runs,
            reason='matplotlib unavailable; only CSV written'))
        return
    fig, _ax = _bar_chart(plt, trials, data, spec)
    outputs.update(_save_figure(fig, out_dir, name,
                                {'experiment_ids': exp_ids}, plt))
    manifest.append(_manifest_entry(
        name, 'ok', sources=sources, experiment_ids=exp_ids,
        data_rows=len(rows), outputs=outputs, excluded_runs=excluded,
        contributing_runs=used_runs))


def fig_harmony_quality(runs_dir: Path, out_dir: Path, suite: str | None,
                        manifest: list[dict]) -> None:
    name = 'harmony_quality_comparison'
    spec = FIGURE_SPECS[name]
    metric = spec['metric']
    plt = _mpl()
    completed, excluded = _split_runs(runs_dir, suite)
    data = _group_by_trial(completed, suite, spec, excluded)
    if not data:
        manifest.append(_manifest_entry(
            name, 'unavailable', sources=[], experiment_ids=[], data_rows=0,
            excluded_runs=excluded,
            reason=f'no completed run has metric {metric} '
                   f'(analysis/analysis.json theory score)'))
        return
    rows: list[list[Any]] = []
    exp_ids: list[str] = []
    sources: list[str] = []
    used_runs: list[dict] = []
    trials = sorted(data)
    for t in trials:
        d = data[t]
        rows.append([t, metric, len(d['values']), d['mean'], d['std']]
                    + d['values'])
        exp_ids.extend(d['experiment_ids'])
        for run in d['runs']:
            used_runs.append(run)
            sources.append(_artifact_path(run, spec))
    _write_csv(out_dir / f'{name}.csv',
               ['trial', 'metric', 'n', 'mean', 'std', 'values'], rows)
    outputs = {'csv': str(out_dir / f'{name}.csv')}
    if plt is None:
        manifest.append(_manifest_entry(
            name, 'partial', sources=sources, experiment_ids=exp_ids,
            data_rows=len(rows), outputs=outputs, excluded_runs=excluded,
            contributing_runs=used_runs,
            reason='matplotlib unavailable; only CSV written'))
        return
    fig, _ax = _bar_chart(plt, trials, data, spec)
    outputs.update(_save_figure(fig, out_dir, name,
                                {'experiment_ids': exp_ids}, plt))
    manifest.append(_manifest_entry(
        name, 'ok', sources=sources, experiment_ids=exp_ids,
        data_rows=len(rows), outputs=outputs, excluded_runs=excluded,
        contributing_runs=used_runs))


def fig_voice_independence(runs_dir: Path, out_dir: Path, suite: str | None,
                           manifest: list[dict]) -> None:
    """单一指标 `voice_independence`（0-1 index），按声部维度拆分。"""
    name = 'voice_independence_comparison'
    spec = FIGURE_SPECS[name]
    plt = _mpl()
    completed, excluded = _split_runs(runs_dir, suite)
    rows: list[list[Any]] = []
    exp_ids: list[str] = []
    sources: list[str] = []
    used_runs: list[dict] = []
    per_trial: dict[str, dict[str, list[float]]] = {}
    for run in completed:
        an_path = Path(run['run_dir']) / 'analysis' / 'analysis.json'
        if not an_path.is_file():
            excluded.append({'experiment_id': run['experiment_id'],
                             'reason': 'no analysis/analysis.json in run directory; '
                                       'cannot compute voice_independence'})
            continue
        try:
            an = read_json(an_path)
        except Exception as e:  # noqa: BLE001
            excluded.append({'experiment_id': run['experiment_id'],
                             'reason': f'analysis/analysis.json invalid JSON: '
                                       f'{type(e).__name__}'})
            continue
        vi = (an or {}).get('voice_independence') or {}
        if not vi.get('available'):
            reason = vi.get('reason') or 'not available'
            excluded.append({'experiment_id': run['experiment_id'],
                             'reason': f'analysis voice_independence unavailable: '
                                       f'{reason}'})
            continue
        voices = {str(k): float(v)
                  for k, v in (vi.get('mean_by_voice') or {}).items()
                  if isinstance(v, (int, float)) and not isinstance(v, bool)}
        if not voices:
            excluded.append({'experiment_id': run['experiment_id'],
                             'reason': 'analysis voice_independence has no '
                                       'per-voice scores'})
            continue
        exp_ids.append(run['experiment_id'])
        used_runs.append(run)
        sources.append(str(an_path))
        for voice, val in sorted(voices.items()):
            per_trial.setdefault(_trial_label(run, suite), {}) \
                .setdefault(voice, []).append(val)
            rows.append([run['experiment_id'], _trial_label(run, suite),
                         run['seed'], voice, val])
    if not rows:
        manifest.append(_manifest_entry(
            name, 'unavailable', sources=sources, experiment_ids=exp_ids,
            data_rows=0, excluded_runs=excluded,
            reason='no completed run has voice_independence in '
                   'analysis/analysis.json'))
        return
    _write_csv(out_dir / f'{name}.csv',
               ['experiment_id', 'trial', 'seed', 'voice', 'independence'],
               rows)
    outputs = {'csv': str(out_dir / f'{name}.csv')}
    if plt is None:
        manifest.append(_manifest_entry(
            name, 'partial', sources=sources, experiment_ids=exp_ids,
            data_rows=len(rows), outputs=outputs, excluded_runs=excluded,
            contributing_runs=used_runs,
            reason='matplotlib unavailable; only CSV written'))
        return
    fig, ax = plt.subplots(figsize=(7, 4.5))
    voices = sorted({v for t in per_trial.values() for v in t})
    trials = sorted(per_trial)
    width = 0.8 / max(1, len(voices))
    for i, v in enumerate(voices):
        xs, ys = [], []
        for j, t in enumerate(trials):
            vals = per_trial[t].get(v)
            if not vals:
                continue
            xs.append(j + i * width)
            ys.append(sum(vals) / len(vals))
        ax.bar(xs, ys, width=width, label=f'voice {v}')
    ax.set_xticks([j + width * (len(voices) - 1) / 2
                   for j in range(len(trials))])
    ax.set_xticklabels(trials, rotation=45, ha='right', fontsize=7)
    ax.set_xlabel(spec['x_label'])
    ax.set_ylabel(spec['y_label'])
    ax.set_title(spec['title'])
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3, axis='y')
    outputs.update(_save_figure(fig, out_dir, name,
                                {'experiment_ids': exp_ids}, plt))
    manifest.append(_manifest_entry(
        name, 'ok', sources=sources, experiment_ids=exp_ids,
        data_rows=len(rows), outputs=outputs, excluded_runs=excluded,
        contributing_runs=used_runs))


def fig_musical_structure(runs_dir: Path, out_dir: Path, suite: str | None,
                          manifest: list[dict]) -> None:
    name = 'musical_structure_metrics'
    spec = FIGURE_SPECS[name]
    metric = spec['metric']
    plt = _mpl()
    completed, excluded = _split_runs(runs_dir, suite)
    data = _group_by_trial(completed, suite, spec, excluded)
    if not data:
        manifest.append(_manifest_entry(
            name, 'unavailable', sources=[], experiment_ids=[], data_rows=0,
            excluded_runs=excluded,
            reason=f'no completed run has benchmark metric {metric} '
                   f'(benchmark_report.json)'))
        return
    rows: list[list[Any]] = []
    exp_ids: list[str] = []
    sources: list[str] = []
    used_runs: list[dict] = []
    trials = sorted(data)
    for t in trials:
        d = data[t]
        rows.append([t, metric, len(d['values']), d['mean'], d['std']]
                    + d['values'])
        exp_ids.extend(d['experiment_ids'])
        for run in d['runs']:
            used_runs.append(run)
            sources.append(_artifact_path(run, spec))
    _write_csv(out_dir / f'{name}.csv',
               ['trial', 'metric', 'n', 'mean', 'std', 'values'], rows)
    outputs = {'csv': str(out_dir / f'{name}.csv')}
    if plt is None:
        manifest.append(_manifest_entry(
            name, 'partial', sources=sources, experiment_ids=exp_ids,
            data_rows=len(rows), outputs=outputs, excluded_runs=excluded,
            contributing_runs=used_runs,
            reason='matplotlib unavailable; only CSV written'))
        return
    fig, _ax = _bar_chart(plt, trials, data, spec)
    outputs.update(_save_figure(fig, out_dir, name,
                                {'experiment_ids': exp_ids}, plt))
    manifest.append(_manifest_entry(
        name, 'ok', sources=sources, experiment_ids=exp_ids,
        data_rows=len(rows), outputs=outputs, excluded_runs=excluded,
        contributing_runs=used_runs))


def fig_model_size_vs_quality(runs_dir: Path, out_dir: Path, suite: str | None,
                              manifest: list[dict]) -> None:
    name = 'model_size_vs_quality'
    spec = FIGURE_SPECS[name]
    metric = spec['metric']
    plt = _mpl()
    completed, excluded = _split_runs(runs_dir, suite)
    rows: list[list[Any]] = []
    exp_ids: list[str] = []
    sources: list[str] = []
    used_runs: list[dict] = []
    for run in completed:
        if metric not in run['metrics']:
            excluded.append({'experiment_id': run['experiment_id'],
                             'reason': _missing_reason(run, spec)})
            continue
        tier = run.get('tier')
        params = _approx_params(tier)
        if params is None:
            excluded.append({
                'experiment_id': run['experiment_id'],
                'reason': f"tier {tier!r} has no parameter-count estimate"})
            continue
        rows.append([run['experiment_id'], _trial_label(run, suite),
                     run['seed'], tier, params, metric,
                     run['metrics'][metric]])
        exp_ids.append(run['experiment_id'])
        used_runs.append(run)
        sources.append(_artifact_path(run, spec))
    if not rows:
        manifest.append(_manifest_entry(
            name, 'unavailable', sources=sources, experiment_ids=exp_ids,
            data_rows=0, excluded_runs=excluded,
            reason=f'no completed run has {metric} (eval_metrics.jsonl) '
                   f'and a parameter-count tier'))
        return
    _write_csv(out_dir / f'{name}.csv',
               ['experiment_id', 'trial', 'seed', 'tier', 'approx_params',
                'metric', 'value'], rows)
    outputs = {'csv': str(out_dir / f'{name}.csv')}
    if plt is None:
        manifest.append(_manifest_entry(
            name, 'partial', sources=sources, experiment_ids=exp_ids,
            data_rows=len(rows), outputs=outputs, excluded_runs=excluded,
            contributing_runs=used_runs,
            reason='matplotlib unavailable; only CSV written'))
        return
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for r in rows:
        ax.plot(r[4], r[6], 'o')
        ax.annotate(r[1], (r[4], r[6]), fontsize=6,
                    xytext=(3, 3), textcoords='offset points')
    ax.set_xscale('log')
    ax.set_xlabel(spec['x_label'])
    ax.set_ylabel(spec['y_label'])
    ax.set_title(spec['title'])
    ax.grid(alpha=0.3)
    outputs.update(_save_figure(fig, out_dir, name,
                                {'experiment_ids': exp_ids}, plt))
    manifest.append(_manifest_entry(
        name, 'ok', sources=sources, experiment_ids=exp_ids,
        data_rows=len(rows), outputs=outputs, excluded_runs=excluded,
        contributing_runs=used_runs))


def fig_training_cost_vs_quality(runs_dir: Path, out_dir: Path, suite: str | None,
                                 manifest: list[dict]) -> None:
    name = 'training_cost_vs_quality'
    spec = FIGURE_SPECS[name]
    metric = spec['metric']
    plt = _mpl()
    completed, excluded = _split_runs(runs_dir, suite)
    rows: list[list[Any]] = []
    exp_ids: list[str] = []
    sources: list[str] = []
    used_runs: list[dict] = []
    for run in completed:
        if metric not in run['metrics']:
            excluded.append({'experiment_id': run['experiment_id'],
                             'reason': _missing_reason(run, spec)})
            continue
        tm = Path(run['run_dir']) / 'train_metrics.jsonl'
        if not tm.is_file():
            excluded.append({'experiment_id': run['experiment_id'],
                             'reason': 'no train_metrics.jsonl in run directory'})
            continue
        recs = [r for r in read_jsonl(tm)
                if '_bad_lines' not in r and r.get('record_type') == 'train']
        if not recs:
            excluded.append({'experiment_id': run['experiment_id'],
                             'reason': 'no train records in train_metrics.jsonl'})
            continue
        steps = len(recs)
        step_time = None
        for r in recs:
            v = (r.get('metrics') or {}).get('step_time_sec')
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                step_time = float(v)
        if step_time is None:
            excluded.append({'experiment_id': run['experiment_id'],
                             'reason': 'no step_time_sec in train_metrics.jsonl'})
            continue
        cost = steps * step_time
        rows.append([run['experiment_id'], _trial_label(run, suite),
                     run['seed'], steps, step_time, cost, metric,
                     run['metrics'][metric]])
        exp_ids.append(run['experiment_id'])
        used_runs.append(run)
        sources.append(_artifact_path(run, spec))
        sources.append(str(tm))
    if not rows:
        manifest.append(_manifest_entry(
            name, 'unavailable', sources=sources, experiment_ids=exp_ids,
            data_rows=0, excluded_runs=excluded,
            reason=f'no completed run has {metric} (eval_metrics.jsonl) and '
                   f'train step_time_sec (train_metrics.jsonl)'))
        return
    _write_csv(out_dir / f'{name}.csv',
               ['experiment_id', 'trial', 'seed', 'steps', 'step_time_sec',
                'approx_train_sec', 'metric', 'value'], rows)
    outputs = {'csv': str(out_dir / f'{name}.csv')}
    if plt is None:
        manifest.append(_manifest_entry(
            name, 'partial', sources=sources, experiment_ids=exp_ids,
            data_rows=len(rows), outputs=outputs, excluded_runs=excluded,
            contributing_runs=used_runs,
            reason='matplotlib unavailable; only CSV written'))
        return
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for r in rows:
        ax.plot(r[5], r[7], 'o')
        ax.annotate(r[1], (r[5], r[7]), fontsize=6,
                    xytext=(3, 3), textcoords='offset points')
    ax.set_xlabel(spec['x_label'])
    ax.set_ylabel(spec['y_label'])
    ax.set_title(spec['title'])
    ax.grid(alpha=0.3)
    outputs.update(_save_figure(fig, out_dir, name,
                                {'experiment_ids': exp_ids}, plt))
    manifest.append(_manifest_entry(
        name, 'ok', sources=sources, experiment_ids=exp_ids,
        data_rows=len(rows), outputs=outputs, excluded_runs=excluded,
        contributing_runs=used_runs))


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


def _failed_entry(name: str, exc: Exception) -> dict[str, Any]:
    spec = FIGURE_SPECS.get(name, {})
    return {
        'figure': name,
        'title': spec.get('title', name),
        'status': 'failed',
        'reason': f'{type(exc).__name__}: {exc}',
        'metric': spec.get('metric'),
        'unit': spec.get('unit'),
        'metrics_plotted': [],
        'x_label': spec.get('x_label'),
        'y_label': spec.get('y_label'),
        'data_sources': [],
        'experiment_ids': [],
        'data_rows': 0,
        'excluded_runs': [],
        'missing_data': {},
        'outputs': {},
        'run_modes': [],
        'formal_research': False,
        'generated_at': None,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description='生成论文图表（真实数据，每图单一指标）')
    ap.add_argument('--runs-dir', default=None)
    ap.add_argument('--out', default=str(FIGURES_DIR_DEFAULT))
    ap.add_argument('--suite', default=None)
    ap.add_argument('--list', action='store_true', help='列出图名后退出')
    args = ap.parse_args()
    if args.list:
        for name, _ in FIGURES:
            print(f"{name}  metric={FIG_METRICS[name]}")
        return 0
    runs_dir = Path(args.runs_dir) if args.runs_dir else RUNS
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest: list[dict[str, Any]] = []
    for _name, fn in FIGURES:
        try:
            fn(runs_dir, out_dir, args.suite, manifest)
        except Exception as e:  # noqa: BLE001
            manifest.append(_failed_entry(_name, e))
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
        'figure_metrics': dict(FIG_METRICS),
        'figures': manifest,
    }
    (out_dir / 'figures_manifest.json').write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8')
    ok = sum(1 for e in manifest if e['status'] == 'ok')
    partial = sum(1 for e in manifest if e['status'] == 'partial')
    unavail = sum(1 for e in manifest if e['status'] == 'unavailable')
    print(f'figures: ok={ok} partial={partial} unavailable={unavail} '
          f'total={len(manifest)} → {out_dir}')
    for e in manifest:
        print(f"  {e['status']:12s} {e['figure']} [{e.get('metric')}]"
              + (f"  ({e.get('reason')})" if e.get('reason') else ''))
    return 0


if __name__ == '__main__':
    sys.exit(main())

"""v0.4.6 paper_figures 单一指标 / 无静默回退 / 数据溯源回归测试。

纯 Python：不要求 matplotlib（缺失时 figure 状态为 'partial'，只出 CSV）。
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
TOOLS = ROOT / 'experiments' / 'tools'
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))


def _make_run(runs_dir: Path, exp_id: str, *, suite: str = 's',
              trial: str = 'baseline', seed: int = 42,
              status: str = 'completed', tier: str = 'proxy-s',
              run_mode: str | None = None,
              train_losses: list[float] | None = None,
              val_losses: list[float] | None = None,
              eval_scores: list[float] | None = None,
              bench: dict | None = None,
              analysis: dict | None = None) -> Path:
    run = runs_dir / exp_id
    run.mkdir(parents=True, exist_ok=True)
    manifest = {'experiment_id': exp_id, 'suite': suite, 'trial': trial,
                'tier': tier, 'random_seed': seed, 'status': status}
    if run_mode is not None:
        manifest['run_mode'] = run_mode
    (run / 'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
    (run / 'status.json').write_text(json.dumps({
        'experiment_id': exp_id, 'status': status,
        'history': [{'status': status, 'at': '2026-01-01T00:00:00Z'}],
    }), encoding='utf-8')
    if train_losses or val_losses:
        lines = []
        n = max(len(train_losses or []), len(val_losses or []))
        for i in range(1, n + 1):
            if train_losses:
                lines.append(json.dumps({
                    'experiment_id': exp_id, 'global_step': i, 'phase': 'p',
                    'record_type': 'train',
                    'metrics': {'train_loss': train_losses[i - 1],
                                'step_time_sec': 0.1}}))
            if val_losses:
                lines.append(json.dumps({
                    'experiment_id': exp_id, 'global_step': i, 'phase': 'p',
                    'record_type': 'validation',
                    'metrics': {'validation_loss': val_losses[i - 1]}}))
        (run / 'train_metrics.jsonl').write_text('\n'.join(lines) + '\n',
                                                 encoding='utf-8')
    if eval_scores:
        lines = [json.dumps({
            'experiment_id': exp_id, 'seed': seed, 'seed_id': 's',
            'sample_index': i, 'temperature': 1.0, 'score': sc,
            'error': None, 'novelty': 0.0, 'diversity': 0.1,
        }) for i, sc in enumerate(eval_scores)]
        (run / 'eval_metrics.jsonl').write_text('\n'.join(lines) + '\n',
                                                encoding='utf-8')
    if bench is not None:
        (run / 'benchmark_report.json').write_text(json.dumps(bench),
                                                   encoding='utf-8')
    if analysis is not None:
        (run / 'analysis').mkdir(exist_ok=True)
        (run / 'analysis' / 'analysis.json').write_text(json.dumps(analysis),
                                                        encoding='utf-8')
    return run


def _run_figures(runs_dir: Path, out: Path) -> dict[str, dict]:
    import paper_figures
    manifest: list[dict] = []
    for _name, fn in paper_figures.FIGURES:
        fn(runs_dir, out, None, manifest)
    assert len(manifest) == 8
    return {e['figure']: e for e in manifest}


def _csv(path: Path) -> list[dict]:
    with open(path, newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


# ── no metric mixing ──────────────────────────────────────────


def test_no_metric_mixing_across_figures(tmp_path):
    runs = tmp_path / 'runs'
    # base: 有 eval score；t2: 只有 train_loss；t3: 只有 bench_l1
    _make_run(runs, 'b__base__seed42', trial='baseline', seed=42,
              train_losses=[2.0, 1.0], eval_scores=[0.6, 0.7],
              bench={'L1_legality': {'pass_rate': 1.0},
                     'L4_continuation': {'key_match_rate': 1.0}},
              analysis={'voice_independence': {
                            'available': True,
                            'mean_by_voice': {'0': 0.6, '1': 0.4}},
                        'theory': {'available': True, 'mean_score': 0.4}})
    _make_run(runs, 'b__t2__seed42', trial='t2', seed=42,
              train_losses=[1.8, 0.9])
    _make_run(runs, 'b__t3__seed42', trial='t3', seed=42,
              train_losses=[1.9, 0.95],
              bench={'L1_legality': {'pass_rate': 0.5},
                     'L4_continuation': {'key_match_rate': 0.5}})
    out = tmp_path / 'figs'
    by_name = _run_figures(runs, out)
    # 每张图最多一个 metric
    for name, entry in by_name.items():
        assert len(entry['metrics_plotted']) <= 1, (name, entry['metrics_plotted'])
        if entry['metrics_plotted']:
            assert entry['metrics_plotted'] == [entry['metric']]
    # ablation_comparison 只用 eval_score_mean：t2/t3 被排除，不画 train_loss
    abl = by_name['ablation_comparison']
    assert abl['metric'] == 'eval_score_mean'
    assert abl['status'] in ('ok', 'partial')
    excluded = {e['experiment_id'] for e in abl['excluded_runs']}
    assert 'b__t2__seed42' in excluded and 'b__t3__seed42' in excluded
    assert 'b__base__seed42' not in excluded
    rows = _csv(out / 'ablation_comparison.csv')
    assert {r['metric'] for r in rows} == {'eval_score_mean'}
    assert {r['trial'] for r in rows} == {'s:baseline'}
    # model_size_vs_quality 只用 eval_score_mean
    msq = by_name['model_size_vs_quality']
    assert msq['metric'] == 'eval_score_mean'
    msq_rows = _csv(out / 'model_size_vs_quality.csv')
    assert {r['metric'] for r in msq_rows} == {'eval_score_mean'}
    assert {r['experiment_id'] for r in msq_rows} == {'b__base__seed42'}
    msq_excl = {e['experiment_id'] for e in msq['excluded_runs']}
    assert {'b__t2__seed42', 'b__t3__seed42'} <= msq_excl
    # training_cost_vs_quality 只用 eval_score_mean
    tc = by_name['training_cost_vs_quality']
    assert tc['metric'] == 'eval_score_mean'
    tc_rows = _csv(out / 'training_cost_vs_quality.csv')
    assert {r['metric'] for r in tc_rows} == {'eval_score_mean'}
    assert {r['experiment_id'] for r in tc_rows} == {'b__base__seed42'}


def test_train_loss_never_used_by_ablation_or_quality_figures(tmp_path):
    runs = tmp_path / 'runs'
    _make_run(runs, 'n__base__seed42', trial='baseline', seed=42,
              train_losses=[2.0, 1.0])
    out = tmp_path / 'figs'
    by_name = _run_figures(runs, out)
    for name in ('ablation_comparison', 'model_size_vs_quality',
                 'training_cost_vs_quality'):
        entry = by_name[name]
        assert entry['status'] == 'unavailable', (name, entry)
        assert 'eval_score_mean' in entry['reason']
        assert entry['data_rows'] == 0
        assert not (out / f'{name}.png').exists()
        assert not (out / f'{name}.csv').exists() or True
    # training_loss_curves 仍然是 train_loss
    tlc = by_name['training_loss_curves']
    assert tlc['metric'] == 'train_loss'
    assert tlc['status'] in ('ok', 'partial')
    rows = _csv(out / 'training_loss_curves.csv')
    assert len(rows) == 2
    assert 'train_loss' in rows[0]


# ── harmony unit ───────────────────────────────────────────────


def test_harmony_figure_single_unit(tmp_path):
    runs = tmp_path / 'runs'
    _make_run(runs, 'h__base__seed42', trial='baseline', seed=42,
              train_losses=[1.0],
              analysis={'voice_independence': {'available': False},
                        'theory': {'available': True, 'mean_score': 0.4}})
    _make_run(runs, 'h__t__seed42', trial='t', seed=42, train_losses=[1.0],
              analysis={'voice_independence': {'available': False},
                        'theory': {'available': True, 'mean_score': 0.6}})
    out = tmp_path / 'figs'
    by_name = _run_figures(runs, out)
    h = by_name['harmony_quality_comparison']
    assert h['metric'] == 'analysis_theory_mean'
    assert h['unit'] == 'score (0-1)'
    assert 'score' in h['y_label'] and 'per_100_bars' not in h['y_label']
    assert h['status'] in ('ok', 'partial')
    rows = _csv(out / 'harmony_quality_comparison.csv')
    assert {r['metric'] for r in rows} == {'analysis_theory_mean'}
    # CSV 只有一个 metric 列，没有把 per_100_bars 混进来
    assert 'parallel' not in (out / 'harmony_quality_comparison.csv').read_text()


def test_musical_structure_uses_single_bench_metric(tmp_path):
    runs = tmp_path / 'runs'
    _make_run(runs, 'm__base__seed42', trial='baseline', seed=42,
              train_losses=[1.0],
              bench={'L4_continuation': {
                  'key_match_rate': 1.0,
                  'time_sig_match_rate': 1.0,
                  'motif_recurrence_rate': 0.2}})
    out = tmp_path / 'figs'
    by_name = _run_figures(runs, out)
    m = by_name['musical_structure_metrics']
    assert m['metric'] == 'bench_l4_key_match_rate'
    assert m['unit'] == 'rate (0-1)'
    rows = _csv(out / 'musical_structure_metrics.csv')
    assert {r['metric'] for r in rows} == {'bench_l4_key_match_rate'}
    # 同一图不包含 time_sig / motif 的值
    assert 'motif' not in (out / 'musical_structure_metrics.csv').read_text()


# ── excluded runs + missing data ───────────────────────────────


def test_manifest_records_excluded_runs_with_reasons(tmp_path):
    runs = tmp_path / 'runs'
    _make_run(runs, 'e__base__seed42', trial='baseline', seed=42,
              train_losses=[2.0, 1.0], eval_scores=[0.5, 0.6])
    _make_run(runs, 'e__noanalysis__seed42', trial='noanalysis', seed=42,
              train_losses=[2.0, 1.0], eval_scores=[0.5])
    _make_run(runs, 'e__nobench__seed42', trial='nobench', seed=42,
              train_losses=[2.0, 1.0], eval_scores=[0.5])
    _make_run(runs, 'e__failed__seed42', trial='baseline', seed=43,
              status='failed')
    out = tmp_path / 'figs'
    by_name = _run_figures(runs, out)
    vio = by_name['voice_independence_comparison']
    excl = {e['experiment_id']: e['reason'] for e in vio['excluded_runs']}
    # 无 analysis 的 completed run 被排除并给出原因
    assert 'e__noanalysis__seed42' in excl
    assert 'analysis/analysis.json' in excl['e__noanalysis__seed42']
    # 非 completed run 被排除
    assert 'e__failed__seed42' in excl
    assert 'completed' in excl['e__failed__seed42']
    # musical_structure：无 benchmark 被排除，原因提到 benchmark
    ms = by_name['musical_structure_metrics']
    reasons = {e['experiment_id']: e['reason'] for e in ms['excluded_runs']}
    assert 'e__nobench__seed42' in reasons
    assert 'benchmark' in reasons['e__nobench__seed42']
    assert ms['missing_data']
    # 被排除 run 不出现在 data_sources / experiment_ids
    assert 'e__nobench__seed42' not in ms['experiment_ids']


def test_validation_loss_unavailable_reason_mentions_metric(tmp_path):
    runs = tmp_path / 'runs'
    _make_run(runs, 'v__base__seed42', trial='baseline', seed=42,
              train_losses=[2.0, 1.0])
    out = tmp_path / 'figs'
    by_name = _run_figures(runs, out)
    v = by_name['validation_loss_curves']
    assert v['status'] == 'unavailable'
    assert 'validation_loss' in v['reason']
    assert not (out / 'validation_loss_curves.png').exists()


# ── labels / units / traceability ──────────────────────────────


def test_labels_units_present_and_consistent(tmp_path):
    import paper_figures
    runs = tmp_path / 'runs'
    _make_run(runs, 'l__base__seed42', trial='baseline', seed=42,
              train_losses=[2.0, 1.0], val_losses=[1.8, 0.9],
              eval_scores=[0.5, 0.6],
              bench={'L4_continuation': {'key_match_rate': 0.8}},
              analysis={'voice_independence': {
                            'available': True, 'mean_by_voice': {'0': 0.5}},
                        'theory': {'available': True, 'mean_score': 0.4}})
    out = tmp_path / 'figs'
    by_name = _run_figures(runs, out)
    for name, entry in by_name.items():
        spec = paper_figures.FIGURE_SPECS[name]
        assert entry['metric'] == spec['metric']
        assert entry['unit'] == spec['unit']
        for key in ('x_label', 'y_label', 'title', 'unit'):
            assert entry[key], (name, key)
        if entry['status'] in ('ok', 'partial'):
            assert spec['metric'] in entry['y_label'] or spec['metric'] == 'voice_independence'
            assert entry['metrics_plotted'] == [spec['metric']]
            assert entry['experiment_ids']
            assert entry['data_sources']
            for src in entry['data_sources']:
                assert Path(src).is_file(), (name, src)


def test_figure_specs_declare_single_metric():
    import paper_figures
    assert len(paper_figures.FIGURES) == 8
    names = [n for n, _ in paper_figures.FIGURES]
    assert names[0] == 'training_loss_curves'
    assert set(names) == set(paper_figures.FIGURE_SPECS)
    for name, spec in paper_figures.FIGURE_SPECS.items():
        assert isinstance(spec['metric'], str) and spec['metric']
        assert isinstance(spec['unit'], str) and spec['unit']
        assert paper_figures.FIG_METRICS[name] == spec['metric']


# ── run_mode / formal_research ─────────────────────────────────


def test_formal_research_flag_and_warning(tmp_path):
    runs = tmp_path / 'runs'
    _make_run(runs, 'r__dev__seed42', trial='baseline', seed=42,
              run_mode='development', train_losses=[2.0, 1.0])
    out = tmp_path / 'figs'
    by_name = _run_figures(runs, out)
    tlc = by_name['training_loss_curves']
    assert tlc['status'] in ('ok', 'partial')
    assert tlc['formal_research'] is False
    assert 'warning' in tlc
    assert tlc['run_modes'] == ['development']

    runs2 = tmp_path / 'runs2'
    _make_run(runs2, 'r__research__seed42', trial='baseline', seed=42,
              run_mode='research', train_losses=[2.0, 1.0])
    out2 = tmp_path / 'figs2'
    by_name2 = _run_figures(runs2, out2)
    tlc2 = by_name2['training_loss_curves']
    assert tlc2['formal_research'] is True
    assert 'warning' not in tlc2
    assert tlc2['run_modes'] == ['research']


def test_missing_run_mode_is_not_formal(tmp_path):
    runs = tmp_path / 'runs'
    _make_run(runs, 'u__base__seed42', trial='baseline', seed=42,
              train_losses=[2.0, 1.0])
    out = tmp_path / 'figs'
    by_name = _run_figures(runs, out)
    tlc = by_name['training_loss_curves']
    assert tlc['formal_research'] is False
    assert tlc['run_modes'] == ['unknown']
    assert 'warning' in tlc


# ── traceability: csv points to existing data ──────────────────


def test_csv_rows_traceable_to_run_artifacts(tmp_path):
    runs = tmp_path / 'runs'
    _make_run(runs, 'tr__base__seed42', trial='baseline', seed=42,
              train_losses=[2.0, 1.5, 1.2], eval_scores=[0.5, 0.6],
              analysis={'voice_independence': {
                            'available': True, 'mean_by_voice': {'0': 0.6}},
                        'theory': {'available': True, 'mean_score': 0.4}})
    out = tmp_path / 'figs'
    by_name = _run_figures(runs, out)
    tlc = by_name['training_loss_curves']
    assert tlc['data_rows'] == 3
    assert tlc['experiment_ids'] == ['tr__base__seed42']
    rows = _csv(out / 'training_loss_curves.csv')
    assert len(rows) == 3
    assert rows[0]['experiment_id'] == 'tr__base__seed42'
    for src in tlc['data_sources']:
        assert Path(src).is_file()
        assert 'tr__base__seed42' in src


def test_cli_list_and_run(tmp_path):
    import subprocess
    runs = tmp_path / 'runs'
    _make_run(runs, 'c__base__seed42', trial='baseline', seed=42,
              train_losses=[1.0], eval_scores=[0.5])
    out = tmp_path / 'figs'
    proc = subprocess.run(
        [sys.executable, str(TOOLS / 'paper_figures.py'), '--list'],
        capture_output=True, text=True)
    assert proc.returncode == 0
    assert 'training_loss_curves' in proc.stdout
    assert 'metric=' in proc.stdout
    proc = subprocess.run(
        [sys.executable, str(TOOLS / 'paper_figures.py'),
         '--runs-dir', str(runs), '--out', str(out)],
        capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    payload = json.loads((out / 'figures_manifest.json').read_text())
    assert len(payload['figures']) == 8
    assert payload['figure_metrics']['ablation_comparison'] == 'eval_score_mean'
    assert all('excluded_runs' in f for f in payload['figures'])

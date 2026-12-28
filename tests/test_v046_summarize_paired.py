"""v0.4.6 配对统计回归测试（纯 Python，无 torch/music21/lmdb）。

覆盖 paired-by-seed 统计：
- 完全配对：逐 seed delta、配对 bootstrap CI、sign-flip p、配对效应量
- 部分 seed 缺失：只用配对 seed，未配对 seed 单独列出
- 重复 seed：整组排除并记录，不静默择一
- trial 缺 benchmark 指标：available=False（不是 0）
- baseline run 失败：不计入均值，计入 n_failed
- 多组实验：各 suite 独立处理
- 全零 delta：p=1.0，无显著声明
- 明显差异：delta 与效应量方向正确
- 小样本（n_pairs=2）：exploratory=True，significance_claim 恒为 none
- 非 completed 状态（incomplete/failed）：排除并计数
- run 顺序随机：仍按 seed 配对
- 确定性：同 RNG 下结果可复现
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
TOOLS = ROOT / 'experiments' / 'tools'
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))


# ── 测试用 run 目录构造 ─────────────────────────────────────────


def _make_run(runs_dir: Path, exp_id: str, *, suite: str, trial: str, seed: int,
              status: str = 'completed',
              train_loss: float | None = None,
              eval_score: float | None = None,
              bench: dict | None = None) -> Path:
    run = runs_dir / exp_id
    run.mkdir(parents=True, exist_ok=True)
    (run / 'manifest.json').write_text(json.dumps({
        'experiment_id': exp_id, 'suite': suite, 'trial': trial,
        'tier': 'proxy-s', 'random_seed': seed, 'status': status,
    }), encoding='utf-8')
    (run / 'status.json').write_text(json.dumps({
        'experiment_id': exp_id, 'status': status,
        'history': [{'status': status, 'at': '2026-01-01T00:00:00Z'}],
    }), encoding='utf-8')
    if train_loss is not None:
        (run / 'train_metrics.jsonl').write_text(json.dumps({
            'experiment_id': exp_id, 'global_step': 1, 'phase': 'p',
            'record_type': 'train',
            'metrics': {'train_loss': train_loss, 'token_loss': train_loss,
                        'step_time_sec': 0.1,
                        'throughput_tokens_per_sec': 1000.0},
        }) + '\n', encoding='utf-8')
    if eval_score is not None:
        (run / 'eval_metrics.jsonl').write_text(json.dumps({
            'experiment_id': exp_id, 'seed': seed, 'seed_id': 's',
            'sample_index': 0, 'temperature': 1.0, 'score': eval_score,
            'error': None, 'novelty': 0.0, 'diversity': 0.1,
        }) + '\n', encoding='utf-8')
    if bench is not None:
        (run / 'benchmark_report.json').write_text(
            json.dumps(bench), encoding='utf-8')
    return run


def _bench_report(pass_rate: float = 1.0) -> dict:
    return {
        'counts': {'failure_rate': 0.0, 'n_expected': 1, 'n_legal': 1},
        'L1_legality': {'pass_rate': pass_rate},
        'L2_distribution': {'mean_js': 0.1},
        'L3_theory': {'parallel_fifths': {'per_100_bars': 0.0}},
        'L4_continuation': {'key_match_rate': 1.0},
        'L5_judge': {},
    }


def _agg(runs_dir: Path):
    import summarize
    return summarize.aggregate(summarize.collect_runs(runs_dir))


# ── 完全配对 ───────────────────────────────────────────────────


def test_fully_paired_deltas_and_ci(tmp_path):
    runs = tmp_path / 'runs'
    for seed, b, t in ((42, 1.00, 0.60), (7, 1.10, 0.65), (11, 0.90, 0.55)):
        _make_run(runs, f'p__base__seed{seed}', suite='p', trial='baseline',
                  seed=seed, train_loss=b)
        _make_run(runs, f'p__t__seed{seed}', suite='p', trial='t',
                  seed=seed, train_loss=t)
    agg = _agg(runs)
    m = agg['suites']['p']['trials']['t']['metrics']['train_loss']
    paired = m['paired']
    assert paired['mode'] == 'paired'
    assert paired['n_pairs'] == 3
    per_seed = {row['seed']: row for row in paired['per_seed']}
    assert per_seed[42]['baseline'] == pytest.approx(1.00)
    assert per_seed[42]['trial'] == pytest.approx(0.60)
    assert per_seed[42]['delta'] == pytest.approx(-0.40)
    assert per_seed[7]['delta'] == pytest.approx(-0.45)
    assert per_seed[11]['delta'] == pytest.approx(-0.35)
    assert paired['paired_mean_delta'] == pytest.approx(-0.40)
    # 配对模式下 delta_vs_baseline 等于配对均值差
    assert m['delta_vs_baseline'] == pytest.approx(-0.40)
    ci = m['ci']
    assert ci['method'] == 'paired_bootstrap_seed'
    assert ci['n_pairs'] == 3
    assert ci['low'] <= ci['high']
    assert ci['iters'] == agg['statistics']['bootstrap']['iters']
    # sign-flip 检验
    assert m['p_value_method'] == 'sign_flip_paired'
    assert 0.0 < m['p_value'] <= 1.0
    # 配对效应量存在且方向与 delta 一致（负）
    pe = m['paired_effect_size']
    assert pe['cohens_dz'] is not None and pe['cohens_dz'] < 0
    assert pe['hedges_gz'] is not None
    assert m['significance_claim'] == 'none'
    assert 'p_value_holm' in m


def test_two_pairs_is_exploratory_and_low_power(tmp_path):
    runs = tmp_path / 'runs'
    for seed, b, t in ((42, 1.0, 0.5), (7, 1.0, 0.6)):
        _make_run(runs, f'q__base__seed{seed}', suite='q', trial='baseline',
                  seed=seed, train_loss=b)
        _make_run(runs, f'q__t__seed{seed}', suite='q', trial='t',
                  seed=seed, train_loss=t)
    agg = _agg(runs)
    m = agg['suites']['q']['trials']['t']['metrics']['train_loss']
    assert m['paired']['n_pairs'] == 2
    assert m['analysis_mode'] == 'paired'
    assert m['exploratory'] is True
    assert m['low_power'] is True
    assert m['significance_claim'] == 'none'
    # 3 对不再 exploratory，但仍 low_power
    runs2 = tmp_path / 'runs2'
    for seed, b, t in ((42, 1.0, 0.5), (7, 1.0, 0.6), (11, 1.0, 0.7)):
        _make_run(runs2, f'q__base__seed{seed}', suite='q', trial='baseline',
                  seed=seed, train_loss=b)
        _make_run(runs2, f'q__t__seed{seed}', suite='q', trial='t',
                  seed=seed, train_loss=t)
    agg2 = _agg(runs2)
    m2 = agg2['suites']['q']['trials']['t']['metrics']['train_loss']
    assert m2['exploratory'] is False
    assert m2['low_power'] is True
    assert m2['significance_claim'] == 'none'


# ── 部分 seed 缺失 ─────────────────────────────────────────────


def test_partial_missing_seed_excluded_from_pairing(tmp_path):
    runs = tmp_path / 'runs'
    for seed in (42, 7, 13):
        _make_run(runs, f'r__base__seed{seed}', suite='r', trial='baseline',
                  seed=seed, train_loss=1.0)
    for seed in (42, 7):
        _make_run(runs, f'r__t__seed{seed}', suite='r', trial='t',
                  seed=seed, train_loss=0.5)
    _make_run(runs, 'r__t__seed99', suite='r', trial='t', seed=99,
              train_loss=0.4)
    agg = _agg(runs)
    m = agg['suites']['r']['trials']['t']['metrics']['train_loss']
    paired = m['paired']
    assert paired['n_pairs'] == 2
    assert [row['seed'] for row in paired['per_seed']] == [7, 42]
    assert 13 in paired['unpaired_baseline_seeds']
    assert 99 in paired['unpaired_trial_seeds']
    assert m['delta_vs_baseline'] == pytest.approx(-0.5)


# ── 重复 seed ──────────────────────────────────────────────────


def test_duplicate_seed_excluded_and_reported(tmp_path):
    runs = tmp_path / 'runs'
    for seed in (42, 7):
        _make_run(runs, f'd__base__seed{seed}', suite='d', trial='baseline',
                  seed=seed, train_loss=1.0)
        _make_run(runs, f'd__t__seed{seed}', suite='d', trial='t',
                  seed=seed, train_loss=0.5)
    # 同一 seed 42 再完成一次（重跑/重复归档）
    _make_run(runs, 'd__t__seed42_dup', suite='d', trial='t', seed=42,
              train_loss=0.45)
    agg = _agg(runs)
    ts = agg['suites']['d']['trials']['t']
    assert 42 in ts['duplicate_seeds']
    assert '42' in ts['duplicate_details']
    assert len(ts['duplicate_details']['42']) == 2
    m = ts['metrics']['train_loss']
    paired = m['paired']
    # 重复 seed 42 被整组排除，只剩 seed 7（n_pairs=1 → unpaired 回退）
    assert 42 not in [row['seed'] for row in paired['per_seed']]
    assert paired['n_pairs'] == 1
    assert m['analysis_mode'] == 'unpaired'


# ── 失败 / 非 completed 状态 ──────────────────────────────────


def test_baseline_failed_excluded(tmp_path):
    runs = tmp_path / 'runs'
    _make_run(runs, 'f__base__seed42', suite='f', trial='baseline', seed=42,
              train_loss=1.0)
    _make_run(runs, 'f__base__seed7', suite='f', trial='baseline', seed=7,
              train_loss=1.0)
    _make_run(runs, 'f__base__seed13', suite='f', trial='baseline', seed=13,
              status='failed')
    _make_run(runs, 'f__t__seed42', suite='f', trial='t', seed=42,
              train_loss=0.5)
    _make_run(runs, 'f__t__seed7', suite='f', trial='t', seed=7,
              train_loss=0.6)
    agg = _agg(runs)
    base = agg['suites']['f']['trials']['baseline']
    assert base['n_failed'] == 1
    assert base['n_completed'] == 2
    m = agg['suites']['f']['trials']['t']['metrics']['train_loss']
    assert m['paired']['n_pairs'] == 2
    # failed baseline seed13 没有被当成 0，也没有被配对
    assert 13 not in [row['seed'] for row in m['paired']['per_seed']]


def test_non_completed_statuses_are_excluded(tmp_path):
    runs = tmp_path / 'runs'
    _make_run(runs, 'i__base__seed42', suite='i', trial='baseline', seed=42,
              train_loss=1.0)
    _make_run(runs, 'i__base__seed7', suite='i', trial='baseline', seed=7,
              train_loss=1.0)
    _make_run(runs, 'i__t__seed42', suite='i', trial='t', seed=42,
              train_loss=0.5)
    _make_run(runs, 'i__t__seed7', suite='i', trial='t', seed=7,
              status='incomplete')
    agg = _agg(runs)
    ts = agg['suites']['i']['trials']['t']
    assert ts['n_failed'] == 1
    assert ts['n_excluded_by_status'] == 1
    assert 'incomplete' in ts['excluded_statuses']
    m = ts['metrics']['train_loss']
    # incomplete run 的 train_loss 不值 0，也不参与配对
    assert m['paired']['n_pairs'] == 1
    assert m['mean'] == pytest.approx(0.5)


def test_incomplete_status_is_not_valid_result(tmp_path):
    import summarize
    assert 'incomplete' not in summarize.VALID_STATUSES
    assert 'completed_with_warnings' not in summarize.VALID_STATUSES
    assert summarize.VALID_STATUSES == ('completed',)


# ── trial 缺 benchmark 指标 ───────────────────────────────────


def test_trial_missing_benchmark_metric_unavailable_not_zero(tmp_path):
    runs = tmp_path / 'runs'
    for seed in (42, 7):
        _make_run(runs, f'b__base__seed{seed}', suite='b', trial='baseline',
                  seed=seed, train_loss=1.0, bench=_bench_report(1.0))
        _make_run(runs, f'b__t__seed{seed}', suite='b', trial='t',
                  seed=seed, train_loss=0.5)  # 无 benchmark_report.json
    agg = _agg(runs)
    m = agg['suites']['b']['trials']['t']['metrics']['bench_l1_pass_rate']
    assert m['available'] is False
    assert m['mean'] is None
    assert m.get('n') == 0
    assert m.get('n_missing', 0) >= 2
    assert m['significance_claim'] == 'none'


# ── 全零 delta / 明显差异 ─────────────────────────────────────


def test_all_zero_deltas(tmp_path):
    runs = tmp_path / 'runs'
    for seed in (42, 7, 11):
        _make_run(runs, f'z__base__seed{seed}', suite='z', trial='baseline',
                  seed=seed, train_loss=1.0)
        _make_run(runs, f'z__t__seed{seed}', suite='z', trial='t',
                  seed=seed, train_loss=1.0)
    agg = _agg(runs)
    m = agg['suites']['z']['trials']['t']['metrics']['train_loss']
    assert m['delta_vs_baseline'] == pytest.approx(0.0)
    assert m['p_value'] == pytest.approx(1.0)
    ci = m['ci']
    assert ci['low'] == pytest.approx(0.0)
    assert ci['high'] == pytest.approx(0.0)
    assert m['paired_effect_size']['cohens_dz'] is None
    assert m['significance_claim'] == 'none'


def test_clear_difference_paired(tmp_path):
    runs = tmp_path / 'runs'
    # delta 略有变化（-1.35 ~ -1.65），避免零方差使 cohens_dz 不可定义
    pairs = ((42, 2.00, 0.65), (7, 2.10, 0.55), (11, 1.90, 0.55),
             (13, 2.05, 0.60), (17, 1.95, 0.50))
    for seed, b, t in pairs:
        _make_run(runs, f'c__base__seed{seed}', suite='c', trial='baseline',
                  seed=seed, train_loss=b)
        _make_run(runs, f'c__t__seed{seed}', suite='c', trial='t',
                  seed=seed, train_loss=t)
    agg = _agg(runs)
    m = agg['suites']['c']['trials']['t']['metrics']['train_loss']
    assert m['paired']['n_pairs'] == 5
    assert m['delta_vs_baseline'] < -1.0
    # 双侧 sign-flip 在 n=5 且所有 delta 同号时，最小精确 p = 2/2^5 = 0.0625
    # （> 0.05）。因此 n=5 的“完全同号差异”也达不到 0.05 —— 这正是小样本
    # 功效不足的体现，工具应如实报告而不是宣称显著。
    assert m['p_value'] == pytest.approx(2 / 2 ** 5, abs=0.01)
    assert m['p_value_holm'] is not None
    assert m['low_power'] is False  # n=5 达到统计功效阈值
    assert m['paired_effect_size']['cohens_dz'] is not None
    assert m['paired_effect_size']['cohens_dz'] < 0
    # 即使 p 很小，significance_claim 也恒为 none（不宣称显著）
    assert m['significance_claim'] == 'none'


def test_clear_difference_paired_n6_reaches_p_below_005(tmp_path):
    runs = tmp_path / 'runs'
    pairs = ((42, 2.00, 0.65), (7, 2.10, 0.55), (11, 1.90, 0.55),
             (13, 2.05, 0.60), (17, 1.95, 0.50), (23, 2.02, 0.58))
    for seed, b, t in pairs:
        _make_run(runs, f'c6__base__seed{seed}', suite='c6', trial='baseline',
                  seed=seed, train_loss=b)
        _make_run(runs, f'c6__t__seed{seed}', suite='c6', trial='t',
                  seed=seed, train_loss=t)
    agg = _agg(runs)
    m = agg['suites']['c6']['trials']['t']['metrics']['train_loss']
    assert m['paired']['n_pairs'] == 6
    # n=6 且所有 delta 同号时，最小精确双侧 p = 2/2^6 = 0.03125 < 0.05
    assert m['p_value'] == pytest.approx(2 / 2 ** 6, abs=0.01)
    assert m['low_power'] is False
    assert m['significance_claim'] == 'none'


# ── 多组实验 ───────────────────────────────────────────────────


def test_multiple_groups_independent(tmp_path):
    runs = tmp_path / 'runs'
    for seed in (42, 7):
        _make_run(runs, f'm1__base__seed{seed}', suite='m1', trial='baseline',
                  seed=seed, train_loss=1.0)
        _make_run(runs, f'm1__t__seed{seed}', suite='m1', trial='t',
                  seed=seed, train_loss=0.5)
        _make_run(runs, f'm2__base__seed{seed}', suite='m2', trial='baseline',
                  seed=seed, train_loss=2.0)
        _make_run(runs, f'm2__t__seed{seed}', suite='m2', trial='t',
                  seed=seed, train_loss=2.0)
    agg = _agg(runs)
    assert set(agg['suites']) == {'m1', 'm2'}
    d1 = agg['suites']['m1']['trials']['t']['metrics']['train_loss']['delta_vs_baseline']
    d2 = agg['suites']['m2']['trials']['t']['metrics']['train_loss']['delta_vs_baseline']
    assert d1 == pytest.approx(-0.5)
    assert d2 == pytest.approx(0.0)
    # 两个 suite 各只有 1 个 trial，p 值仅在 suite 内校正
    assert agg['suites']['m1']['trials']['t']['metrics']['train_loss']['p_value_holm'] is not None


# ── 顺序 / 确定性 ─────────────────────────────────────────────


def test_order_independent_pairing(tmp_path):
    runs = tmp_path / 'runs'
    for seed, b, t in ((42, 1.0, 0.5), (7, 1.2, 0.6), (11, 0.9, 0.55)):
        _make_run(runs, f'o__base__seed{seed}', suite='o', trial='baseline',
                  seed=seed, train_loss=b)
        _make_run(runs, f'o__t__seed{seed}', suite='o', trial='t',
                  seed=seed, train_loss=t)
    import summarize
    runs_list = summarize.collect_runs(runs)
    agg_fwd = summarize.aggregate(runs_list)
    agg_rev = summarize.aggregate(list(reversed(runs_list)))
    m1 = agg_fwd['suites']['o']['trials']['t']['metrics']['train_loss']
    m2 = agg_rev['suites']['o']['trials']['t']['metrics']['train_loss']
    assert m1['paired']['n_pairs'] == m2['paired']['n_pairs'] == 3
    assert m1['delta_vs_baseline'] == pytest.approx(m2['delta_vs_baseline'])
    assert m1['p_value'] == pytest.approx(m2['p_value'])
    assert m1['paired']['per_seed'] == m2['paired']['per_seed']


def test_deterministic_rng(tmp_path):
    runs = tmp_path / 'runs'
    for seed, b, t in ((42, 1.0, 0.5), (7, 1.2, 0.6), (11, 0.9, 0.55)):
        _make_run(runs, f'det__base__seed{seed}', suite='det', trial='baseline',
                  seed=seed, train_loss=b)
        _make_run(runs, f'det__t__seed{seed}', suite='det', trial='t',
                  seed=seed, train_loss=t)
    import summarize
    runs_list = summarize.collect_runs(runs)
    a = summarize.aggregate(runs_list)
    b = summarize.aggregate(runs_list)
    m1 = a['suites']['det']['trials']['t']['metrics']['train_loss']
    m2 = b['suites']['det']['trials']['t']['metrics']['train_loss']
    assert m1['p_value'] == m2['p_value']
    assert m1['ci'] == m2['ci']


# ── 口径一致性与审计字段 ──────────────────────────────────────


def test_statistics_block_documents_paired_design(tmp_path):
    runs = tmp_path / 'runs'
    _make_run(runs, 's__base__seed42', suite='s', trial='baseline', seed=42,
              train_loss=1.0)
    agg = _agg(runs)
    st = agg['statistics']
    assert st['version'].startswith('chopinote-exp-stats/')
    assert 'paired' in st['design']
    assert st['permutation_test']['paired_method'] == 'sign_flip_paired'
    assert st['bootstrap']['paired_method'] == 'paired_bootstrap_seed'
    assert st['min_pairs_for_power'] >= 3
    assert st['significance_claims_allowed'] is False
    assert st['valid_statuses'] == ['completed']
    assert 'duplicate_seed_policy' in st


def test_markdown_shows_paired_table_and_limitations(tmp_path):
    runs = tmp_path / 'runs'
    for seed, b, t in ((42, 1.0, 0.5), (7, 1.2, 0.6)):
        _make_run(runs, f'doc__base__seed{seed}', suite='doc', trial='baseline',
                  seed=seed, train_loss=b)
        _make_run(runs, f'doc__t__seed{seed}', suite='doc', trial='t',
                  seed=seed, train_loss=t)
    import summarize
    agg = summarize.aggregate(summarize.collect_runs(runs))
    md = summarize.render_markdown(agg)
    assert '配对逐 seed delta' in md
    assert 'low_power' in md
    assert '| seed | baseline | trial | delta |' in md
    # CSV 尾部新增列存在
    csv_text = summarize.render_csv(agg)
    header = csv_text.splitlines()[0]
    assert 'n_pairs' in header and 'low_power' in header and 'analysis_mode' in header


def test_unpaired_fallback_when_no_seed_overlap(tmp_path):
    runs = tmp_path / 'runs'
    for seed in (42, 7):
        _make_run(runs, f'u__base__seed{seed}', suite='u', trial='baseline',
                  seed=seed, train_loss=1.0)
    for seed in (100, 200):
        _make_run(runs, f'u__t__seed{seed}', suite='u', trial='t',
                  seed=seed, train_loss=0.5)
    agg = _agg(runs)
    m = agg['suites']['u']['trials']['t']['metrics']['train_loss']
    paired = m['paired']
    assert paired['n_pairs'] == 0
    assert m['analysis_mode'] == 'unpaired'
    assert paired['unpaired_baseline_seeds'] == [7, 42]
    assert paired['unpaired_trial_seeds'] == [100, 200]
    assert m['delta_vs_baseline'] == pytest.approx(-0.5)
    assert m['ci']['method'] == 'unpaired_bootstrap_independent'
    assert m['p_value_method'] == 'permutation_unpaired'


# ── v0.4.6: accept_partial 与 run_mode ────────────────────────


def _make_run_mode(runs_dir: Path, exp_id: str, *, suite: str, trial: str,
                   seed: int, status: str = 'completed',
                   train_loss: float | None = None,
                   run_mode: str | None = None) -> Path:
    run = runs_dir / exp_id
    run.mkdir(parents=True, exist_ok=True)
    manifest = {'experiment_id': exp_id, 'suite': suite, 'trial': trial,
                'tier': 'proxy-s', 'random_seed': seed, 'status': status}
    if run_mode is not None:
        manifest['run_mode'] = run_mode
    (run / 'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
    (run / 'status.json').write_text(json.dumps({
        'experiment_id': exp_id, 'status': status,
        'history': [{'status': status, 'at': '2026-01-01T00:00:00Z'}],
    }), encoding='utf-8')
    if train_loss is not None:
        (run / 'train_metrics.jsonl').write_text(json.dumps({
            'experiment_id': exp_id, 'global_step': 1, 'phase': 'p',
            'record_type': 'train',
            'metrics': {'train_loss': train_loss, 'token_loss': train_loss,
                        'step_time_sec': 0.1,
                        'throughput_tokens_per_sec': 1000.0},
        }) + '\n', encoding='utf-8')
    return run


def test_completed_with_warnings_excluded_by_default(tmp_path):
    runs = tmp_path / 'runs'
    for seed, b, t in ((42, 1.0, 0.5), (7, 1.0, 0.6)):
        _make_run(runs, f'cw__base__seed{seed}', suite='cw', trial='baseline',
                  seed=seed, train_loss=b)
    _make_run(runs, 'cw__t__seed42', suite='cw', trial='t', seed=42,
              train_loss=0.5)
    _make_run(runs, 'cw__t__seed7', suite='cw', trial='t', seed=7,
              status='completed_with_warnings', train_loss=0.6)
    agg = _agg(runs)
    ts = agg['suites']['cw']['trials']['t']
    assert ts['n_failed'] == 1
    assert ts['n_excluded_by_status'] == 1
    assert ts['partial_runs'] == 0
    assert ts['includes_partial'] is False
    m = ts['metrics']['train_loss']
    assert m['paired']['n_pairs'] == 1
    assert m['mean'] == pytest.approx(0.5)
    assert m['includes_partial'] is False


def test_accept_partial_admits_completed_with_warnings_flagged(tmp_path):
    runs = tmp_path / 'runs'
    for seed, b, t in ((42, 1.0, 0.5), (7, 1.0, 0.6)):
        _make_run(runs, f'cw__base__seed{seed}', suite='cw', trial='baseline',
                  seed=seed, train_loss=b)
    _make_run(runs, 'cw__t__seed42', suite='cw', trial='t', seed=42,
              train_loss=0.5)
    _make_run(runs, 'cw__t__seed7', suite='cw', trial='t', seed=7,
              status='completed_with_warnings', train_loss=0.6)
    import summarize
    agg = summarize.aggregate(summarize.collect_runs(runs),
                              accept_partial=True)
    ts = agg['suites']['cw']['trials']['t']
    assert ts['n_failed'] == 0
    assert ts['partial_runs'] == 1
    assert ts['includes_partial'] is True
    m = ts['metrics']['train_loss']
    assert m['paired']['n_pairs'] == 2
    assert m['includes_partial'] is True
    assert m['mean'] == pytest.approx(0.55)
    md = summarize.render_markdown(agg, accept_partial=True)
    assert 'includes_partial' in md
    assert 'accept_partial=True' in md


def test_run_mode_formal_research_flag(tmp_path):
    runs = tmp_path / 'runs'
    for seed in (42, 7):
        _make_run_mode(runs, f'dev__base__seed{seed}', suite='dev',
                       trial='baseline', seed=seed, train_loss=1.0,
                       run_mode='development')
        _make_run_mode(runs, f'dev__t__seed{seed}', suite='dev', trial='t',
                       seed=seed, train_loss=0.5, run_mode='development')
        _make_run_mode(runs, f'res__base__seed{seed}', suite='res',
                       trial='baseline', seed=seed, train_loss=1.0,
                       run_mode='research')
        _make_run_mode(runs, f'res__t__seed{seed}', suite='res', trial='t',
                       seed=seed, train_loss=0.5, run_mode='research')
    import summarize
    agg = summarize.aggregate(summarize.collect_runs(runs))
    dev = agg['suites']['dev']['trials']['baseline']
    res = agg['suites']['res']['trials']['baseline']
    assert dev['formal_research'] is False
    assert dev['run_modes'] == ['development']
    assert res['formal_research'] is True
    assert res['run_modes'] == ['research']
    # 非 research 的 run 仍参与统计（仅标记，不排除）
    assert agg['suites']['dev']['baseline_n_completed'] == 2
    assert agg['suites']['dev']['trials']['baseline']['metrics']['train_loss']['available'] is True
    md = summarize.render_markdown(agg)
    assert '非 formal research' in md
    assert '不能作为论文' in md


def test_run_mode_mixed_group_not_formal(tmp_path):
    runs = tmp_path / 'runs'
    _make_run_mode(runs, 'mix__base__seed42', suite='mix', trial='baseline',
                   seed=42, train_loss=1.0, run_mode='research')
    _make_run_mode(runs, 'mix__base__seed7', suite='mix', trial='baseline',
                   seed=7, train_loss=1.0, run_mode='development')
    import summarize
    agg = summarize.aggregate(summarize.collect_runs(runs))
    ts = agg['suites']['mix']['trials']['baseline']
    assert ts['formal_research'] is False
    assert ts['run_modes'] == ['development', 'research']


def test_missing_run_mode_is_not_formal(tmp_path):
    runs = tmp_path / 'runs'
    _make_run_mode(runs, 'nomode__base__seed42', suite='nomode',
                   trial='baseline', seed=42, train_loss=1.0, run_mode=None)
    import summarize
    agg = summarize.aggregate(summarize.collect_runs(runs))
    ts = agg['suites']['nomode']['trials']['baseline']
    assert ts['formal_research'] is False
    assert ts['run_modes'] == ['unknown']


def test_accept_partial_does_not_admit_failed_or_incomplete(tmp_path):
    runs = tmp_path / 'runs'
    for seed in (42, 7):
        _make_run(runs, f'f2__base__seed{seed}', suite='f2', trial='baseline',
                  seed=seed, train_loss=1.0)
        _make_run(runs, f'f2__t__seed{seed}', suite='f2', trial='t',
                  seed=seed, train_loss=0.5)
    _make_run(runs, 'f2__t__seed11', suite='f2', trial='t', seed=11,
              status='failed', train_loss=0.1)
    _make_run(runs, 'f2__t__seed13', suite='f2', trial='t', seed=13,
              status='incomplete', train_loss=0.1)
    import summarize
    agg = summarize.aggregate(summarize.collect_runs(runs),
                              accept_partial=True)
    ts = agg['suites']['f2']['trials']['t']
    assert ts['n_completed'] == 2
    assert ts['partial_runs'] == 0
    assert ts['n_failed'] == 2
    assert 'failed' in ts['excluded_statuses']
    assert 'incomplete' in ts['excluded_statuses']
    m = ts['metrics']['train_loss']
    assert m['paired']['n_pairs'] == 2
    # failed/incomplete 的 0.1 不能拉低均值
    assert m['mean'] == pytest.approx(0.5)

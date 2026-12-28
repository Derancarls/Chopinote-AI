"""实验归档系统回归测试（纯 Python，无 torch/music21 依赖）。

覆盖：
- schema 校验（字段分类、repeat_seeds、benchmark 配置）
- 实验 ID / 目录隔离
- 状态机（每次迁移原子写盘、终态、history）
- manifest 必填字段与 config 生效值
- 命令组装（训练必需参数、infer 的 --checkpoint、输出隔离）
- summarize 统计（失败不当 0、多 seed、bootstrap CI、效应量、Holm 校正、
  exploratory 标记）
- paper_figures（真实 JSON → CSV/PNG，无数据时 unavailable，不虚构）
- evidence 注册表校验（not_tested 规则、缺证据报错）
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
TOOLS = ROOT / 'experiments' / 'tools'
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

pytestmark = []


# ── fixtures ──────────────────────────────────────────────────


def _write_yaml(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding='utf-8')
    return path


MIN_TRAIN_YAML = """
suite: mini
baseline:
  tier: cpu-tiny
  train:
    total_steps: 4
    warmup_steps: 1
    lr: 1.0e-4
    batch_size: 2
    grad_accum_steps: 1
    phase_mode: single
  repeat_seeds: [42, 7]
data:
  eval_after_train: false
  benchmark_mode: 'off'
trials:
  - id: base
    tier: cpu-tiny
  - id: no_ssf
    tier: cpu-tiny
    model: {use_ssf: false}
    train: {total_steps: 4, phase_mode: single}
"""

MIN_INFER_YAML = """
suite: mini_infer
baseline:
  tier: infer
  checkpoint: checkpoints_cpu/best.pt
  gen:
    temperature: 1.0
    top_k: 20
    max_bars: 4
    max_retries: 0
    form: free
  repeat_seeds: [42, 7]
data:
  eval_after_train: false
  benchmark_mode: 'off'
trials:
  - id: base_gen
    tier: infer
    gen: {top_k: 10}
"""


@pytest.fixture(scope='module')
def schema_mod():
    import schema
    return schema


@pytest.fixture(scope='module')
def expcfg():
    import experiment_config
    return experiment_config


@pytest.fixture(scope='module')
def archive():
    import archive
    return archive


@pytest.fixture(scope='module')
def runmod():
    import run as run_mod
    return run_mod


# ── schema ────────────────────────────────────────────────────


def test_schema_loads_minimal_suite(tmp_path, schema_mod):
    path = _write_yaml(tmp_path / 'mini.yaml', MIN_TRAIN_YAML)
    suite = schema_mod.load_suite(path)
    assert suite.suite == 'mini'
    assert suite.baseline_tier() == 'cpu-tiny'
    assert suite.repeat_seeds() == [42, 7]
    assert [t.id for t in suite.trials] == ['base', 'no_ssf']
    assert suite.options == {}  # 未声明可选字段时为空，不伪造默认


def test_schema_rejects_unknown_fields(tmp_path, schema_mod):
    path = _write_yaml(tmp_path / 'bad.yaml', """
suite: bad
baseline:
  tier: cpu-tiny
  train: {total_steps: 4, phase_mode: single, not_a_field: 1}
  repeat_seeds: [42, 7]
trials:
  - id: t
    tier: cpu-tiny
""")
    with pytest.raises(schema_mod.SchemaError, match='未知字段'):
        schema_mod.load_suite(path)


def test_schema_requires_two_distinct_seeds(tmp_path, schema_mod):
    path = _write_yaml(tmp_path / 'bad.yaml', """
suite: bad
baseline:
  tier: cpu-tiny
  train: {total_steps: 4, phase_mode: single}
  repeat_seeds: [42]
trials:
  - id: t
    tier: cpu-tiny
""")
    with pytest.raises(schema_mod.SchemaError, match='至少 2 个'):
        schema_mod.load_suite(path)


def test_schema_rejects_duplicate_seeds(tmp_path, schema_mod):
    path = _write_yaml(tmp_path / 'bad.yaml', """
suite: bad
baseline:
  tier: cpu-tiny
  train: {total_steps: 4, phase_mode: single}
  repeat_seeds: [42, 42]
trials:
  - id: t
    tier: cpu-tiny
""")
    with pytest.raises(schema_mod.SchemaError, match='重复'):
        schema_mod.load_suite(path)


def test_schema_rejects_arch_flag_off_at_infer(tmp_path, schema_mod):
    path = _write_yaml(tmp_path / 'bad.yaml', """
suite: bad
baseline:
  tier: infer
  repeat_seeds: [42, 7]
trials:
  - id: t
    tier: infer
    model: {use_ssf: false}
""")
    with pytest.raises(schema_mod.SchemaError, match='需要重训'):
        schema_mod.load_suite(path)


def test_schema_classifies_sequence_packing_as_train(tmp_path, schema_mod):
    """use_sequence_packing 是 TrainingConfig 字段，不能写在 model: 下。"""
    assert 'use_sequence_packing' in schema_mod.TRAIN_FIELDS
    assert 'use_sequence_packing' not in schema_mod.ARCHITECTURE_FLAGS
    assert 'use_sequence_packing' not in schema_mod.BEHAVIOR_FLAGS
    path = _write_yaml(tmp_path / 'bad.yaml', """
suite: bad
baseline:
  tier: cpu-tiny
  train: {total_steps: 4, phase_mode: single}
  repeat_seeds: [42, 7]
trials:
  - id: t
    tier: cpu-tiny
    model: {use_sequence_packing: true}
""")
    with pytest.raises(schema_mod.SchemaError, match='未知字段'):
        schema_mod.load_suite(path)


def test_schema_benchmark_mode_validation(tmp_path, schema_mod):
    path = _write_yaml(tmp_path / 'bad.yaml', """
suite: bad
baseline:
  tier: cpu-tiny
  train: {total_steps: 4, phase_mode: single}
  repeat_seeds: [42, 7]
data:
  benchmark_mode: snapshot
trials:
  - id: t
    tier: cpu-tiny
""")
    with pytest.raises(schema_mod.SchemaError, match='benchmark_snapshot'):
        schema_mod.load_suite(path)


def test_existing_suites_validate(schema_mod):
    suites = schema_mod.validate_dir(ROOT / 'experiments' / 'suites')
    assert {s.suite for s in suites} == {'abc', 'arch', 'data', 'loss'}
    for s in suites:
        assert len(s.repeat_seeds()) >= 2


# ── experiment_config ─────────────────────────────────────────


def test_resolve_experiment_merges_baseline_trial_and_scale(tmp_path, schema_mod, expcfg):
    path = _write_yaml(tmp_path / 'mini.yaml', MIN_TRAIN_YAML)
    suite = schema_mod.load_suite(path)
    trial = next(t for t in suite.trials if t.id == 'no_ssf')
    cfg = expcfg.resolve_experiment(suite, trial)
    assert cfg['tier'] == 'cpu-tiny'
    assert cfg['model_scale'] == 'cpu-tiny'
    # trial 覆盖 baseline 与档位默认
    assert cfg['model']['override']['use_ssf'] is False
    # 生效值不是仅 CLI 参数：默认值来自真实 ModelConfig
    eff = cfg['model']['effective']
    assert eff['use_ssf'] is False
    assert eff['vocab_size'] == 654
    assert eff['n_layers'] == 2
    # budget：single 模式 phase2 = 0
    assert cfg['train']['budget']['phase_mode'] == 'single'
    assert cfg['train']['budget']['phase2_steps'] == 0
    assert cfg['train']['effective']['lr'] == pytest.approx(1.0e-4)


def test_resolve_experiment_curriculum_splits_total_budget(tmp_path, schema_mod, expcfg):
    path = _write_yaml(tmp_path / 'mini.yaml', """
suite: mini
baseline:
  tier: proxy-s
  train:
    total_steps: 20000
    warmup_steps: 1000
    lr: 3.0e-4
    batch_size: 8
    grad_accum_steps: 2
  repeat_seeds: [42, 7]
trials:
  - id: t
    tier: proxy-s
""")
    suite = schema_mod.load_suite(path)
    cfg = expcfg.resolve_experiment(suite, suite.trials[0])
    b = cfg['train']['budget']
    assert b['phase_mode'] == 'curriculum'
    assert b['phase1_steps'] == 10000
    assert b['phase2_steps'] == 10000
    assert b['phase1_steps'] + b['phase2_steps'] == 20000
    assert cfg['train']['effective']['batch_size'] == 8
    assert cfg['train']['effective']['grad_accum_steps'] == 2
    # lr/warmup 由 CLI 传，不进 --train-override
    assert 'lr' not in cfg['train']['override']
    assert 'total_steps' not in cfg['train']['override']


def test_resolve_experiment_single_phase_uses_total(tmp_path, schema_mod, expcfg):
    path = _write_yaml(tmp_path / 'mini.yaml', """
suite: mini
baseline:
  tier: proxy-s
  train:
    total_steps: 40000
    warmup_steps: 1000
    lr: 3.0e-4
    batch_size: 8
    grad_accum_steps: 2
    phase_mode: single
  repeat_seeds: [42, 7]
trials:
  - id: t
    tier: proxy-s
""")
    suite = schema_mod.load_suite(path)
    cfg = expcfg.resolve_experiment(suite, suite.trials[0])
    assert cfg['train']['budget']['phase1_steps'] == 40000
    assert cfg['train']['budget']['phase2_steps'] == 0


def test_train_command_has_required_args_and_isolated_dirs(tmp_path, schema_mod, expcfg):
    path = _write_yaml(tmp_path / 'mini.yaml', MIN_TRAIN_YAML)
    suite = schema_mod.load_suite(path)
    cfg = expcfg.resolve_experiment(suite, suite.trials[1])
    run_dir = tmp_path / 'run'
    cmd = expcfg.build_train_command(cfg, seed=42, run_dir=run_dir,
                                     effective_config_out=run_dir / 'effective_config.json')
    joined = ' '.join(cmd)
    assert '--midi-train-list' in cmd
    assert '--musicxml-train-list' in cmd
    assert '--model-scale' in cmd
    assert '--phase-mode' in cmd
    assert '--seed' in cmd and '42' in cmd
    assert '--output-dir' in cmd and str(run_dir / 'checkpoints') in cmd
    assert '--log-dir' in cmd and str(run_dir / 'logs') in cmd
    assert '--metrics-jsonl-path' in cmd
    assert str(run_dir / 'train_metrics.jsonl') in cmd
    assert '--experiment-id' in cmd
    # dpo_reward_dir 也隔离到 run 目录
    assert str(run_dir / 'generated_scores') in joined
    assert '/root/autodl-tmp' not in joined


def test_eval_command_passes_checkpoint_and_isolated_output(tmp_path, schema_mod, expcfg):
    path = _write_yaml(tmp_path / 'mini.yaml', MIN_INFER_YAML)
    suite = schema_mod.load_suite(path)
    cfg = expcfg.resolve_experiment(suite, suite.trials[0],
                                    checkpoint='checkpoints_cpu/best.pt')
    run_dir = tmp_path / 'run'
    cmd = expcfg.build_eval_command(cfg, seed=42,
                                    checkpoint='checkpoints_cpu/best.pt',
                                    run_dir=run_dir)
    assert '--checkpoint' in cmd
    assert cmd[cmd.index('--checkpoint') + 1] == 'checkpoints_cpu/best.pt'
    assert '--seeds' in cmd
    assert '--output-dir' in cmd
    assert str(run_dir / 'generated_scores') in cmd
    assert '--reward-log' in cmd
    assert '--seed' in cmd
    assert '--gen-override' in cmd
    gen = json.loads(cmd[cmd.index('--gen-override') + 1])
    assert gen['top_k'] == 10


def test_eval_command_includes_baseline_gen_fields(tmp_path, schema_mod, expcfg):
    """baseline 的 gen 字段必须进入 --gen-override（此前被丢弃）。"""
    path = _write_yaml(tmp_path / 'mini.yaml', MIN_INFER_YAML)
    suite = schema_mod.load_suite(path)
    cfg = expcfg.resolve_experiment(suite, suite.trials[0],
                                    checkpoint='checkpoints_cpu/best.pt')
    cmd = expcfg.build_eval_command(cfg, seed=42,
                                    checkpoint='checkpoints_cpu/best.pt',
                                    run_dir=tmp_path / 'r')
    gen = json.loads(cmd[cmd.index('--gen-override') + 1])
    assert gen['form'] == 'free'
    assert gen['max_retries'] == 0
    assert gen['top_k'] == 10  # trial 覆盖 baseline
    assert '--temperatures' in cmd
    assert cmd[cmd.index('--temperatures') + 1] == '1.0'


def test_entry_script_env_override(tmp_path, schema_mod, expcfg, monkeypatch):
    path = _write_yaml(tmp_path / 'mini.yaml', MIN_TRAIN_YAML)
    suite = schema_mod.load_suite(path)
    cfg = expcfg.resolve_experiment(suite, suite.trials[0])
    monkeypatch.setenv('CHOPINOTE_EXPERIMENT_TRAIN_SCRIPT',
                       str(TOOLS / 'mock_train.py'))
    cmd = expcfg.build_train_command(cfg, seed=1, run_dir=tmp_path / 'r')
    assert cmd[1].endswith('mock_train.py')


# ── archive ───────────────────────────────────────────────────


def test_experiment_id_unique_and_stamped(tmp_path, archive):
    a = archive.make_experiment_id('arch', 'no_ssf', 42, runs_dir=tmp_path)
    (tmp_path / a).mkdir()
    b = archive.make_experiment_id('arch', 'no_ssf', 42, runs_dir=tmp_path)
    assert a != b
    assert b.endswith('-2')
    assert a.startswith('arch__no_ssf__seed42__')


def test_status_machine_writes_every_transition(tmp_path, archive):
    p = tmp_path / 'status.json'
    st = archive.StatusStore(p, 'exp-1')
    st.transition('pending', note='created dir')
    st.transition('running')
    assert p.is_file()
    data = json.loads(p.read_text())
    assert data['status'] == 'running'
    assert data['started_at'] is not None
    st.transition('failed', note='exit 1', failure_reason='exit 1')
    data = json.loads(p.read_text())
    assert data['status'] == 'failed'
    assert data['ended_at'] is not None
    assert data['failure_reason'] == 'exit 1'
    assert [h['status'] for h in data['history']] == [
        'created', 'pending', 'running', 'failed']


def test_status_rejects_unknown(tmp_path, archive):
    st = archive.StatusStore(tmp_path / 's.json', 'e')
    with pytest.raises(ValueError):
        st.transition('done')


def test_status_of_missing_is_unknown_not_completed(tmp_path, archive):
    assert archive.status_of(tmp_path) == 'unknown'


def test_manifest_contains_all_required_fields(tmp_path, schema_mod, expcfg, archive):
    path = _write_yaml(tmp_path / 'mini.yaml', MIN_TRAIN_YAML)
    suite = schema_mod.load_suite(path)
    cfg = expcfg.resolve_experiment(suite, suite.trials[0])
    m = archive.build_manifest(
        experiment_id='mini__base__seed42__x', suite='mini', trial='base',
        tier='cpu-tiny', model_scale='cpu-tiny', random_seed=42,
        repeat_seeds=[42, 7], config=cfg)
    required = [
        'experiment_id', 'suite', 'trial', 'model_scale', 'random_seed',
        'git', 'model_config', 'training_config', 'dataset_manifest_hash',
        'tokenizer_fingerprint', 'benchmark_version', 'metrics_version',
        'seed_snapshot_hash', 'start_time', 'end_time', 'gpu_model',
        'cuda_version', 'pytorch_version', 'python_version',
    ]
    for k in required:
        assert k in m, f'manifest 缺字段 {k}'
    assert m['git']['commit'] is not None
    assert 'dirty' in m['git']
    assert m['dataset_manifest_hash']
    # 生效值，不是 CLI 参数
    assert m['model_config']['d_model'] == 64
    assert m['training_config']['batch_size'] == 2
    # 无 GPU 时显式为 None，不是伪造字符串
    assert m['gpu_model'] is None
    assert m['cuda_version'] is None


def test_runtime_fingerprint_never_fakes_gpu(archive):
    rt = archive.runtime_fingerprint()
    assert 'python_version' in rt
    assert rt['cuda_available'] in (True, False)
    if not rt['cuda_available']:
        assert rt['gpu_model'] is None


def test_dataset_fingerprint_detects_content_change(tmp_path, archive):
    list_file = tmp_path / 'train.txt'
    list_file.write_text('a\nb\n')
    f1 = archive.dataset_fingerprint({'midi_train_list': str(list_file)})
    list_file.write_text('a\nb\nc\n')
    f2 = archive.dataset_fingerprint({'midi_train_list': str(list_file)})
    assert f1['hash'] != f2['hash']


def test_dataset_fingerprint_reports_missing(tmp_path, archive):
    f = archive.dataset_fingerprint({'midi_train_list': str(tmp_path / 'nope.txt')})
    assert f['missing']
    assert f['hash']


def test_snapshot_fingerprint_unavailable_when_missing(archive):
    fp = archive.snapshot_fingerprint('benchmarks/seeds/v1.1/snapshot.json')
    assert fp['available'] is False
    assert fp['snapshot_sha256'] is None
    assert fp['reason'] == 'snapshot_missing'


def test_read_jsonl_reports_bad_lines(tmp_path, archive):
    p = tmp_path / 'x.jsonl'
    p.write_text('{"a": 1}\nnot json\n{"a": 2}\n')
    rows = archive.read_jsonl(p)
    assert [r for r in rows if '_bad_lines' not in r] == [{'a': 1}, {'a': 2}]
    assert rows[-1] == {'_bad_lines': 1}


def test_atomic_write_leaves_no_partial(tmp_path, archive):
    p = tmp_path / 'x.json'
    archive.atomic_write_json(p, {'a': 1})
    assert json.loads(p.read_text()) == {'a': 1}
    leftovers = [f for f in tmp_path.iterdir() if f.name.startswith('.x.json.')]
    assert not leftovers


# ── summarize 统计 ─────────────────────────────────────────────


def _make_run(runs_dir: Path, exp_id: str, *, suite: str, trial: str, seed: int,
              status: str, train_losses: list[float] | None = None,
              eval_scores: list[float] | None = None,
              extra_metrics: dict | None = None) -> Path:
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
    if train_losses:
        lines = []
        for i, loss in enumerate(train_losses, 1):
            lines.append(json.dumps({
                'experiment_id': exp_id, 'global_step': i, 'phase': 'p',
                'record_type': 'train',
                'metrics': {'train_loss': loss, 'token_loss': loss,
                            'step_time_sec': 0.1,
                            'throughput_tokens_per_sec': 1000.0},
            }))
        (run / 'train_metrics.jsonl').write_text('\n'.join(lines) + '\n',
                                                 encoding='utf-8')
    if eval_scores:
        lines = []
        for i, sc in enumerate(eval_scores):
            lines.append(json.dumps({
                'experiment_id': exp_id, 'seed': seed, 'seed_id': 's',
                'sample_index': i, 'temperature': 1.0, 'score': sc,
                'error': None, 'novelty': 0.0, 'diversity': 0.1,
            }))
        (run / 'eval_metrics.jsonl').write_text('\n'.join(lines) + '\n',
                                                encoding='utf-8')
    if extra_metrics:
        (run / 'analysis').mkdir(exist_ok=True)
        (run / 'analysis' / 'analysis.json').write_text(json.dumps({
            'voice_independence': {'available': True,
                                   'mean_by_voice': {'0': extra_metrics.get('vi', 0.5)}},
            'theory': {'available': True, 'mean_score': extra_metrics.get('theory', 0.4)},
        }), encoding='utf-8')
    return run


def test_summarize_failed_runs_not_zero(tmp_path):
    import summarize
    runs = tmp_path / 'runs'
    _make_run(runs, 'a__base__seed42', suite='s', trial='baseline', seed=42,
              status='completed', train_losses=[2.0, 1.0], eval_scores=[0.6, 0.7])
    _make_run(runs, 'a__base__seed7', suite='s', trial='baseline', seed=7,
              status='completed', train_losses=[2.2, 1.2], eval_scores=[0.5, 0.6])
    _make_run(runs, 'a__base__seed99', suite='s', trial='baseline', seed=99,
              status='failed')
    _make_run(runs, 'a__t1__seed42', suite='s', trial='t1', seed=42,
              status='completed', train_losses=[1.5, 0.8], eval_scores=[0.75])
    _make_run(runs, 'a__t1__seed7', suite='s', trial='t1', seed=7,
              status='failed')

    collected = summarize.collect_runs(runs)
    agg = summarize.aggregate(collected)
    base = agg['suites']['s']['trials']['baseline']
    assert base['n_runs'] == 3
    assert base['n_completed'] == 2
    assert base['n_failed'] == 1
    m = base['metrics']['eval_score_mean']
    # 失败 run 不计入均值：均值来自 (0.65, 0.55)
    assert m['mean'] == pytest.approx((0.65 + 0.55) / 2)
    assert m['n_failed'] == 1
    assert m['n'] == 2

    t1 = agg['suites']['s']['trials']['t1']
    tm = t1['metrics']['eval_score_mean']
    # t1 只有 1 个完成 run（n=1）→ exploratory，且失败 run 不算 0
    assert tm['n'] == 1
    assert tm['mean'] == pytest.approx(0.75)
    assert tm['n_failed'] == 1
    assert tm['exploratory'] is True
    assert tm['significance_claim'] == 'none'


def test_summarize_has_bootstrap_ci_effect_size_and_holm(tmp_path):
    import summarize
    runs = tmp_path / 'runs'
    for seed, loss in ((42, 1.00), (7, 1.10), (11, 0.90)):
        _make_run(runs, f'x__base__seed{seed}', suite='x', trial='baseline',
                  seed=seed, status='completed', train_losses=[loss])
    for seed, loss in ((42, 0.60), (7, 0.65), (11, 0.55)):
        _make_run(runs, f'x__t__seed{seed}', suite='x', trial='t',
                  seed=seed, status='completed', train_losses=[loss])
    agg = summarize.aggregate(summarize.collect_runs(runs))
    m = agg['suites']['x']['trials']['t']['metrics']['train_loss']
    assert m['n'] == 3
    assert m['baseline_n'] == 3
    assert m['delta_vs_baseline'] == pytest.approx(-0.4)
    ci = m['ci']
    assert ci['low'] < ci['high']
    assert ci['iters'] == summarize.BOOTSTRAP_ITERS
    assert ci['rng_seed'] == summarize.RNG_SEED
    assert m['hedges_g'] is not None and m['hedges_g'] < 0
    assert 'p_value_holm' in m
    assert m['exploratory'] is False
    st = agg['statistics']
    assert st['statistical_unit'].startswith('training_run')
    assert st['multiple_comparison'].startswith('holm')


def test_summarize_multi_sample_not_independent(tmp_path):
    """同一次 run 的多个样本先取均值，统计单元是 run 而非样本。"""
    import summarize
    runs = tmp_path / 'runs'
    _make_run(runs, 'y__base__seed42', suite='y', trial='baseline', seed=42,
              status='completed', eval_scores=[0.4, 0.5, 0.6])
    _make_run(runs, 'y__base__seed7', suite='y', trial='baseline', seed=7,
              status='completed', eval_scores=[0.4, 0.5, 0.6])
    agg = summarize.aggregate(summarize.collect_runs(runs))
    m = agg['suites']['y']['trials']['baseline']['metrics']['eval_score_mean']
    assert m['n'] == 2  # 2 个 run，不是 6 个样本
    assert m['mean'] == pytest.approx(0.5)


def test_summarize_missing_metric_is_not_zero(tmp_path):
    import summarize
    runs = tmp_path / 'runs'
    _make_run(runs, 'z__base__seed42', suite='z', trial='baseline', seed=42,
              status='completed', train_losses=[1.0])
    _make_run(runs, 'z__t__seed42', suite='z', trial='t', seed=42,
              status='completed', train_losses=[1.0])
    agg = summarize.aggregate(summarize.collect_runs(runs))
    tm = agg['suites']['z']['trials']['t']['metrics']
    # eval_score_mean 不存在于任何 run → 不出现，或被标 unavailable，绝不 0
    assert 'eval_score_mean' not in tm or tm['eval_score_mean']['mean'] is None


def test_summarize_all_failed_trial_is_unavailable(tmp_path):
    import summarize
    runs = tmp_path / 'runs'
    _make_run(runs, 'w__base__seed42', suite='w', trial='baseline', seed=42,
              status='completed', train_losses=[1.0])
    _make_run(runs, 'w__t__seed42', suite='w', trial='t', seed=42,
              status='failed')
    agg = summarize.aggregate(summarize.collect_runs(runs))
    tm = agg['suites']['w']['trials']['t']['metrics']['train_loss']
    assert tm['available'] is False
    assert tm['reason'] == 'all_failed'
    assert tm['mean'] is None


def test_summarize_csv_and_markdown_rendering(tmp_path):
    import summarize
    runs = tmp_path / 'runs'
    _make_run(runs, 'v__base__seed42', suite='v', trial='baseline', seed=42,
              status='completed', train_losses=[1.0])
    agg = summarize.aggregate(summarize.collect_runs(runs))
    md = summarize.render_markdown(agg)
    assert '## suite: v' in md
    assert '失败/中断的 run 不计入均值' in md
    csv_text = summarize.render_csv(agg)
    assert csv_text.splitlines()[0].startswith('suite,trial,tier,metric')
    assert 'p_value_holm' in csv_text


def test_summarize_cli_runs_on_empty(tmp_path):
    empty = tmp_path / 'runs'
    empty.mkdir()
    proc = subprocess.run(
        [sys.executable, str(TOOLS / 'summarize.py'), '--runs-dir', str(empty)],
        capture_output=True, text=True)
    assert proc.returncode == 1
    assert '没有找到 run' in proc.stderr


# ── paper_figures ─────────────────────────────────────────────


def test_figures_no_data_marks_unavailable(tmp_path):
    import paper_figures
    runs = tmp_path / 'runs'
    runs.mkdir()
    out = tmp_path / 'figs'
    rc = paper_figures.main.__wrapped__(runs, out) if hasattr(
        paper_figures.main, '__wrapped__') else None
    # 直接调用各图函数，验证无数据时全部 unavailable 且不产生假图
    manifest: list[dict] = []
    for _name, fn in paper_figures.FIGURES:
        fn(runs, out, None, manifest)
    assert len(manifest) == 8
    assert all(e['status'] == 'unavailable' for e in manifest)
    assert all(e['data_rows'] == 0 for e in manifest)
    pngs = list(out.glob('*.png'))
    assert pngs == []


def test_figures_from_real_json(tmp_path):
    import paper_figures
    runs = tmp_path / 'runs'
    _make_run(runs, 'f__base__seed42', suite='f', trial='baseline', seed=42,
              status='completed', train_losses=[2.0, 1.5, 1.2],
              eval_scores=[0.5, 0.6], extra_metrics={'vi': 0.6, 'theory': 0.4})
    _make_run(runs, 'f__t__seed42', suite='f', trial='t', seed=42,
              status='completed', train_losses=[2.0, 1.4, 1.1],
              eval_scores=[0.55, 0.65], extra_metrics={'vi': 0.7, 'theory': 0.5})
    out = tmp_path / 'figs'
    manifest: list[dict] = []
    for _name, fn in paper_figures.FIGURES:
        fn(runs, out, None, manifest)
    by_name = {e['figure']: e for e in manifest}
    assert by_name['training_loss_curves']['status'] in ('ok', 'partial')
    assert by_name['training_loss_curves']['data_rows'] == 6
    assert by_name['ablation_comparison']['data_rows'] >= 1
    assert by_name['voice_independence_comparison']['status'] in ('ok', 'partial')
    # 数据来自真实 run：experiment_ids 非空
    assert by_name['training_loss_curves']['experiment_ids']
    csv_rows = (out / 'training_loss_curves.csv').read_text().splitlines()
    assert len(csv_rows) == 7
    assert 'f__base__seed42' in csv_rows[1]


def test_figures_unavailable_for_structure_without_bench(tmp_path):
    import paper_figures
    runs = tmp_path / 'runs'
    _make_run(runs, 'g__base__seed42', suite='g', trial='baseline', seed=42,
              status='completed', train_losses=[1.0])
    manifest: list[dict] = []
    out = tmp_path / 'figs'
    paper_figures.fig_musical_structure(runs, out, None, manifest)
    assert manifest[0]['status'] == 'unavailable'
    assert 'benchmark' in manifest[0]['reason']


# ── evidence registry ─────────────────────────────────────────


def _reg(claims):
    return {'schema_version': '1.0', 'paper': {'title': 't'}, 'claims': claims}


def test_evidence_not_tested_valid():
    import evidence
    reg = _reg([{
        'claim_id': 'RQ1-C1', 'claim': 'c', 'rq': 'RQ1',
        'experiment_ids': [], 'metric': 'm', 'analysis': None,
        'benchmark_reports': [], 'generated_works': [],
        'support': 'not_tested',
    }])
    assert evidence.validate_registry(reg, runs_dir=Path('/nonexistent')) == []


def test_evidence_not_tested_with_evidence_is_error():
    import evidence
    reg = _reg([{
        'claim_id': 'RQ1-C1', 'claim': 'c', 'rq': 'RQ1',
        'experiment_ids': ['x'], 'metric': 'm', 'analysis': None,
        'benchmark_reports': [], 'generated_works': [],
        'support': 'not_tested',
    }])
    errs = evidence.validate_registry(reg, runs_dir=Path('/nonexistent'))
    assert any('not_tested' in e for e in errs)


def test_evidence_supported_requires_real_artifacts(tmp_path):
    import evidence
    runs = tmp_path / 'runs'
    _make_run(runs, 'exp1', suite='s', trial='t', seed=42, status='completed')
    reg = _reg([{
        'claim_id': 'RQ1-C1', 'claim': 'c', 'rq': 'RQ1',
        'experiment_ids': ['exp1'], 'metric': 'eval_score_mean',
        'analysis': None,
        'benchmark_reports': ['missing.json'],
        'generated_works': ['missing.musicxml'],
        'support': 'supported',
    }])
    errs = evidence.validate_registry(reg, runs_dir=runs)
    assert any('benchmark_report 不存在' in e for e in errs)
    assert any('generated_work 不存在' in e for e in errs)
    assert any('analysis' in e for e in errs)


def _write_evidence_artifacts(run_dir: Path, exp_id: str,
                              *, metric: str = 'eval_score_mean',
                              score: float | None = 0.61) -> dict:
    """在 run 目录内写入真实的证据链产物（v0.4.6 严格校验用）。

    返回 claim 中应引用的路径（相对 run 目录名或绝对路径均可）。
    """
    (run_dir / 'checkpoints').mkdir(parents=True, exist_ok=True)
    (run_dir / 'checkpoints' / 'best.pt').write_text('{"step": 1, "x": 1}',
                                                     encoding='utf-8')
    # evidence validator 要求 research 模式 + formal_research
    mp = run_dir / 'manifest.json'
    if mp.is_file():
        m = json.loads(mp.read_text(encoding='utf-8'))
        m['run_mode'] = 'research'
        m['formal_research'] = True
        m['checkpoint'] = 'checkpoints/best.pt'
        m['benchmark_version'] = 'v1.1'
        m['metrics_version'] = '6'
        mp.write_text(json.dumps(m), encoding='utf-8')
    # 真实 eval_metrics.jsonl（metric 的原始来源）
    lines = [json.dumps({
        'experiment_id': exp_id, 'seed': 42, 'seed_id': 's',
        'sample_index': i, 'temperature': 1.0,
        'score': score if score is not None else None,
        'error': None, 'novelty': 0.1, 'diversity': 0.2,
    }) for i in range(2)]
    (run_dir / 'eval_metrics.jsonl').write_text('\n'.join(lines) + '\n',
                                                encoding='utf-8')
    # 有效 benchmark report（归属该实验）
    report = {
        'meta': {
            'benchmark_version': 'v1.1',
            'metrics_version': '6',
            'seeds_snapshot': 'abc',
            'selection_salt': f'{exp_id}-seed42',
            'submission': {'model': f'chopinote proxy-s {exp_id}',
                           'checkpoint': 'checkpoints/best.pt',
                           'code_commit': None, 'sample_config': {}},
        },
        'counts': {'n_expected': 4, 'n_legal': 4, 'failure_rate': 0.0},
        'L1_legality': {'available': True, 'pass_rate': 1.0},
        'L2_distribution': {}, 'L3_theory': {}, 'L4_continuation': {},
        'L5_judge': {},
    }
    rep_path = run_dir / 'benchmark_report.json'
    rep_path.write_text(json.dumps(report, ensure_ascii=False), encoding='utf-8')
    # 有效 MusicXML（score-partwise + part + measure + note）
    xml = ('<?xml version="1.0"?><score-partwise version="4.0">'
           '<part id="P1"><measure number="1">'
           '<note><pitch><step>C</step><octave>4</octave></pitch>'
           '<duration>4</duration></note>'
           '<note><pitch><step>D</step><octave>4</octave></pitch>'
           '<duration>4</duration></note></measure></part></score-partwise>')
    (run_dir / 'generated_scores').mkdir(parents=True, exist_ok=True)
    work_path = run_dir / 'generated_scores' / 's0.musicxml'
    work_path.write_text(xml, encoding='utf-8')
    an_path = run_dir / 'analysis' / 'analysis.json'
    an_path.parent.mkdir(parents=True, exist_ok=True)
    an_path.write_text(json.dumps({
        'experiment_id': exp_id,
        'voice_independence': {'available': True,
                               'mean_by_voice': {'0': 0.5}},
        'theory': {'available': True, 'mean_score': 0.4},
    }), encoding='utf-8')
    return {'report': rep_path, 'work': work_path, 'analysis': an_path}


def _supported_claim(exp_id: str, artifacts: dict, *,
                     metric: str = 'eval_score_mean',
                     exp_ids: list[str] | None = None,
                     reports: list[str] | None = None,
                     works: list[str] | None = None,
                     analysis: str | None = None,
                     support: str = 'supported',
                     hashes: dict | None = None) -> dict:
    claim = {
        'claim_id': 'RQ1-C1', 'claim': 'c', 'rq': 'RQ1',
        'experiment_ids': exp_ids if exp_ids is not None else [exp_id],
        'metric': metric,
        'analysis': analysis if analysis is not None else str(artifacts['analysis']),
        'benchmark_reports': (reports if reports is not None
                              else [str(artifacts['report'])]),
        'generated_works': (works if works is not None
                            else [str(artifacts['work'])]),
        'support': support,
    }
    if hashes:
        claim['evidence_hashes'] = hashes
    return claim


def test_evidence_supported_with_completed_run_and_files(tmp_path):
    import evidence
    runs = tmp_path / 'runs'
    run = _make_run(runs, 'exp1', suite='s', trial='t', seed=42,
                    status='completed', eval_scores=[0.61, 0.62])
    art = _write_evidence_artifacts(run, 'exp1')
    claim = _supported_claim('exp1', art)
    assert evidence.validate_registry(_reg([claim]), runs_dir=runs) == []


def test_evidence_failed_run_cannot_support_claim(tmp_path):
    import evidence
    runs = tmp_path / 'runs'
    run = _make_run(runs, 'exp1', suite='s', trial='t', seed=42,
                    status='failed', eval_scores=[0.61, 0.62])
    art = _write_evidence_artifacts(run, 'exp1')
    claim = _supported_claim('exp1', art)
    errs = evidence.validate_registry(_reg([claim]), runs_dir=runs)
    assert any('不是 completed' in e for e in errs)


def test_evidence_invalid_support_and_rq():
    import evidence
    reg = _reg([{
        'claim_id': 'X', 'claim': 'c', 'rq': 'RQ9',
        'experiment_ids': [], 'metric': 'm', 'analysis': None,
        'benchmark_reports': [], 'generated_works': [],
        'support': 'proven',
    }])
    errs = evidence.validate_registry(reg)
    assert any('rq=' in e for e in errs)
    assert any('support=' in e for e in errs)


def test_repo_registry_is_valid():
    import evidence
    reg = evidence.load_registry()
    assert evidence.validate_registry(reg) == []
    assert all(c['support'] == 'not_tested' for c in reg['claims'])
    assert {c['rq'] for c in reg['claims']} == {
        'RQ1', 'RQ2', 'RQ3', 'RQ4', 'RQ5', 'RQ6'}


def test_paper_has_no_fabricated_results():
    """结果性章节在没有 supported claim 时不得出现具体数值。"""
    import evidence
    reg = evidence.load_registry()
    warnings = evidence.paper_numbers_warnings(registry=reg)
    assert warnings == []


# ── benchmark 接线：续写切片（纯 XML，无需 music21）──────────────


def _make_generated_xml(path: Path, total_measures: int = 36) -> None:
    """写一个最小的 score-partwise：seed 4 小节 + 续写 32 小节。"""
    measures = []
    for i in range(1, total_measures + 1):
        attrs = ''
        if i == 1:
            attrs = ('<attributes><divisions>4</divisions>'
                     '<key><fifths>0</fifths></key>'
                     '<time><beats>4</beats><beat-type>4</beat-type></time>'
                     '<clef><sign>G</sign><line>2</line></clef></attributes>')
        measures.append(
            f'<measure number="{i}">{attrs}<note><pitch><step>C</step>'
            '<octave>4</octave></pitch><duration>4</duration>'
            '<type>whole</type></note></measure>')
    xml = ('<?xml version="1.0" encoding="utf-8"?>'
           '<score-partwise version="4.0"><part-list><score-part id="P1">'
           '<part-name>Piano</part-name></score-part></part-list>'
           '<part id="P1">' + ''.join(measures) + '</part></score-partwise>')
    path.write_text(xml, encoding='utf-8')


def test_continuation_slicing_drops_seed_bars_and_renumbers(tmp_path):
    import benchmark_runner
    import xml.etree.ElementTree as ET
    src = tmp_path / 'gen.musicxml'
    _make_generated_xml(src, total_measures=36)
    dest = tmp_path / 'cont.musicxml'
    res = benchmark_runner.build_continuation_musicxml(src, dest, 4, 32)
    assert res['ok'] is True
    assert res['measures_per_part'] == [32]
    root = ET.parse(dest).getroot()
    measures = root.find('part').findall('measure')
    assert len(measures) == 32
    assert [m.get('number') for m in measures[:3]] == ['1', '2', '3']
    # 首小节保留 divisions/key/time/clef
    attrs = measures[0].find('attributes')
    assert attrs is not None
    assert attrs.find('divisions') is not None
    assert attrs.find('time') is not None
    assert attrs.find('key') is not None


def test_continuation_slicing_reports_empty(tmp_path):
    import benchmark_runner
    src = tmp_path / 'gen.musicxml'
    _make_generated_xml(src, total_measures=4)
    res = benchmark_runner.build_continuation_musicxml(src, tmp_path / 'c.musicxml', 4, 32)
    assert res['ok'] is False
    assert '没有可切出的小节' in res['reason']


def test_benchmark_prepare_seeds_modes(tmp_path):
    import benchmark_runner
    off = benchmark_runner.prepare_seeds(tmp_path, {'benchmark_mode': 'off'}, 'e', 42)
    assert off['ok'] is False and off['mode'] == 'off'
    missing = benchmark_runner.prepare_seeds(
        tmp_path, {'benchmark_mode': 'snapshot',
                   'benchmark_snapshot': 'benchmarks/seeds/v1.1/snapshot.json'},
        'e', 42)
    assert missing['ok'] is False
    assert '不存在' in missing['reason'] or '校验' in missing['reason']
    no_n = benchmark_runner.prepare_seeds(
        tmp_path, {'benchmark_mode': 'synthetic', 'benchmark_synthetic_seeds': 0},
        'e', 42)
    assert no_n['ok'] is False
    assert 'benchmark_synthetic_seeds' in no_n['reason']

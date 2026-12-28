"""v0.4.6 — 配置解析 → 训练入口 → 实际执行 → 记录 的 phase 来源追踪。

纯 Python（mock 训练入口），不依赖 torch / music21。

覆盖：
- loss.yaml 的 single_phase 必须显式 phase_mode: single，总预算与 baseline 可比
- curriculum 与 single 的预算解析互不混淆（single 不会被拆成两阶段）
- mock 实际执行：single 只跑 finetune（不跑 phase 2），curriculum 先 pretrain 后 finetune
- run.py 归档中记录实际执行 phase 与步数，并对比声明值
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip('yaml')

ROOT = Path(__file__).resolve().parent.parent
TOOLS = ROOT / 'experiments' / 'tools'
sys.path.insert(0, str(TOOLS))


def test_loss_yaml_single_phase_is_explicit_single_mode():
    from schema import load_suite
    from experiment_config import resolve_experiment

    suite = load_suite(ROOT / 'experiments' / 'suites' / 'loss.yaml')
    baseline = resolve_experiment(suite, None)
    assert baseline['train']['budget']['phase_mode'] == 'curriculum'
    b_budget = baseline['train']['budget']

    single = next(t for t in suite.trials if t.id == 'single_phase')
    cfg = resolve_experiment(suite, single)
    budget = cfg['train']['budget']
    assert budget['phase_mode'] == 'single', (
        'single_phase 必须显式声明 phase_mode: single，否则会继承 curriculum '
        '默认值而被拆成两阶段')
    assert budget['phase2_steps'] == 0, 'single 模式不得有 phase 2'
    assert budget['phase1_steps'] == b_budget['total_steps'], (
        'single_phase 总预算必须与 baseline 可比（20000 步）')
    assert budget['total_steps'] == b_budget['total_steps']


def test_single_phase_train_command_has_single_mode_and_zero_phase2(tmp_path):
    from schema import load_suite
    from experiment_config import resolve_experiment, build_train_command

    suite = load_suite(ROOT / 'experiments' / 'suites' / 'loss.yaml')
    single = next(t for t in suite.trials if t.id == 'single_phase')
    cfg = resolve_experiment(suite, single)
    cfg['experiment_id'] = 'exp-test'
    cmd = build_train_command(cfg, seed=42, run_dir=tmp_path / 'run')
    assert '--phase-mode' in cmd
    i = cmd.index('--phase-mode')
    assert cmd[i + 1] == 'single'
    j = cmd.index('--phase1-steps')
    k = cmd.index('--phase2-steps')
    assert int(cmd[j + 1]) == 20000
    assert int(cmd[k + 1]) == 0


def test_single_phase_mock_execution_never_runs_phase2(tmp_path):
    """从训练入口实际执行：single 只出现 finetune，不出现 pretrain/phase 2。"""
    metrics = tmp_path / 'train_metrics.jsonl'
    cmd = [sys.executable, str(TOOLS / 'mock_train.py'),
           '--seed', '7', '--experiment-id', 'exp-single',
           '--metrics-jsonl-path', str(metrics),
           '--output-dir', str(tmp_path / 'ckpt'),
           '--effective-config-out', str(tmp_path / 'effective.json'),
           '--phase-mode', 'single', '--phase1-steps', '3',
           '--phase2-steps', '5']
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr
    rows = [json.loads(l) for l in metrics.read_text().splitlines() if l.strip()]
    phases = {r['phase'] for r in rows}
    assert phases == {'finetune'}, f'single_phase 实际执行了 {phases}'
    steps = {r['global_step'] for r in rows if r['record_type'] == 'train'}
    assert steps == {1, 2, 3}, 'single_phase 不得执行 phase 2 的步数'
    eff = json.loads((tmp_path / 'effective.json').read_text())
    assert eff['executed_phases'] == ['finetune']
    assert eff['phase_steps_executed'] == {'finetune': 3}


def test_curriculum_mock_execution_runs_pretrain_then_finetune(tmp_path):
    metrics = tmp_path / 'train_metrics.jsonl'
    cmd = [sys.executable, str(TOOLS / 'mock_train.py'),
           '--seed', '7', '--experiment-id', 'exp-curr',
           '--metrics-jsonl-path', str(metrics),
           '--output-dir', str(tmp_path / 'ckpt'),
           '--effective-config-out', str(tmp_path / 'effective.json'),
           '--phase-mode', 'curriculum', '--phase1-steps', '2',
           '--phase2-steps', '3']
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr
    rows = [json.loads(l) for l in metrics.read_text().splitlines() if l.strip()]
    train = [r for r in rows if r['record_type'] == 'train']
    assert [r['phase'] for r in train] == ['pretrain', 'pretrain',
                                          'finetune', 'finetune', 'finetune']
    assert [r['global_step'] for r in train] == [1, 2, 3, 4, 5]
    # phase_local_step 按阶段单独计数
    assert [r['phase_local_step'] for r in train] == [1, 2, 1, 2, 3]
    eff = json.loads((tmp_path / 'effective.json').read_text())
    assert eff['executed_phases'] == ['pretrain', 'finetune']
    assert eff['phase_steps_executed'] == {'pretrain': 2, 'finetune': 3}


def test_run_py_records_executed_phases_in_manifest(tmp_path):
    """通过 run.py 真实执行 mock 训练，manifest/record 记录实际 phase。"""
    runs = tmp_path / 'runs'
    records = tmp_path / 'records'
    seeds = tmp_path / 'seeds.txt'
    seeds.write_text('data/test_seeds/lucy_seed_C_major_4bar.musicxml\n',
                     encoding='utf-8')
    yaml_path = tmp_path / 'single.yaml'
    yaml_path.write_text(f"""
suite: phases_single
baseline:
  tier: cpu-tiny
  train:
    total_steps: 3
    warmup_steps: 1
    lr: 1.0e-4
    batch_size: 2
    grad_accum_steps: 1
    phase_mode: single
  repeat_seeds: [42, 7]
data:
  eval_seed_list: {seeds}
  eval_after_train: false
  benchmark_mode: 'off'
trials:
  - id: base
    tier: cpu-tiny
""", encoding='utf-8')
    env = dict(os.environ)
    env['PYTHONPATH'] = (str(ROOT) + os.pathsep + env.get('PYTHONPATH', '')) \
        if env.get('PYTHONPATH') else str(ROOT)
    env['CHOPINOTE_EXPERIMENT_TRAIN_SCRIPT'] = str(TOOLS / 'mock_train.py')
    env['CHOPINOTE_EXPERIMENT_EVAL_SCRIPT'] = str(TOOLS / 'mock_eval.py')
    proc = subprocess.run(
        [sys.executable, str(TOOLS / 'run.py'), str(yaml_path),
         '--seed', '42', '--runs-dir', str(runs),
         '--records-dir', str(records)],
        capture_output=True, text=True, env=env, timeout=120)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    run_dir = next(runs.iterdir())
    manifest = json.loads((run_dir / 'manifest.json').read_text())
    assert manifest['executed_phases'] == ['finetune']
    assert manifest['phase_mode_declared'] == 'single'
    assert manifest['phases_declared'] == [
        {'name': 'finetune', 'total_steps': 3, 'data_split_file': None,
         'lr': None, 'warmup_steps': None}] or \
        manifest['phases_declared'][0]['name'] == 'finetune'
    assert manifest['phase_steps_executed'] == {'finetune': 3}
    # 训练记录里也不能出现 phase 2
    rows = [json.loads(l) for l in
            (run_dir / 'train_metrics.jsonl').read_text().splitlines()
            if l.strip()]
    assert {r['phase'] for r in rows} == {'finetune'}
    # checkpoint 也记录实际执行 phase
    ckpt = json.loads((run_dir / 'checkpoints' / 'final.pt').read_text())
    assert ckpt['executed_phases'] == ['finetune']
    assert ckpt['phase_steps_executed'] == {'finetune': 3}


def test_parse_train_metrics_reports_phase_mismatch(tmp_path):
    """声明两阶段但实际只跑一阶段时，_parse_train_metrics 必须暴露不一致。"""
    import run as run_mod
    run_dir = tmp_path / 'r'
    run_dir.mkdir()
    rows = [
        {'experiment_id': 'e', 'global_step': i, 'phase': 'finetune',
         'record_type': 'train', 'phase_local_step': i,
         'metrics': {'train_loss': 2.0 - 0.1 * i}}
        for i in range(1, 4)
    ]
    (run_dir / 'train_metrics.jsonl').write_text(
        '\n'.join(json.dumps(r) for r in rows) + '\n', encoding='utf-8')
    (run_dir / 'effective_config.json').write_text(json.dumps({
        'claimed_phase_mode': 'curriculum',
        'phases': [{'name': 'pretrain', 'total_steps': 2},
                   {'name': 'finetune', 'total_steps': 3}],
    }), encoding='utf-8')
    parsed = run_mod._parse_train_metrics(run_dir)
    assert parsed['train_phases_executed'] == ['finetune']
    assert parsed['train_phase_steps'] == {'finetune': 3}
    mismatch = parsed['train_phase_mismatch']
    assert mismatch['skipped_phases'] == ['pretrain']
    assert mismatch['unexpected_phases'] == []

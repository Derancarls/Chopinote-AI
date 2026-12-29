"""run.py 执行链路回归测试（纯 Python + mock 子进程，CPU-only）。

覆盖：
- 真实启动子进程（不是只打印命令）
- 成功路径：status=completed、checkpoint 校验、eval 归档、metrics
- 异常退出：status=failed、failure_reason、exit_code
- 中断（SIGINT）：status=interrupted
- resume：从最近 checkpoint 继续，attempt 递增
- 缺少 checkpoint（infer 档）：失败并记录原因
- benchmark 失败：明确记录 failed，不伪造报告
- 多 seed：每个 seed 独立实验目录，互不覆盖
- 输出目录隔离：两个 run 的 checkpoints/logs/generated_scores 互不共享
- 缺失指标：summarize 不把失败/缺失当 0
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
TOOLS = ROOT / 'experiments' / 'tools'
RUN_PY = TOOLS / 'run.py'
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

TRAIN_YAML = """
suite: mocktrain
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
  eval_after_train: true
  benchmark_mode: 'off'
trials:
  - id: base
    tier: cpu-tiny
    train: {{total_steps: 3, phase_mode: single}}
  - id: short
    tier: cpu-tiny
    train: {{total_steps: 2, phase_mode: single}}
"""

INFER_YAML = """
suite: mockinfer
baseline:
  tier: infer
  checkpoint: {ckpt}
  gen:
    temperature: 1.0
    top_k: 20
    max_bars: 4
    max_retries: 0
    form: free
    samples_per_seed: 1
  repeat_seeds: [42, 7]
data:
  eval_seed_list: {seeds}
  eval_after_train: false
  benchmark_mode: 'off'
trials:
  - id: base_gen
    tier: infer
    gen: {{top_k: 20}}
"""


def _env(extra: dict | None = None) -> dict:
    env = dict(os.environ)
    # 继承当前进程的 PYTHONPATH（pytest 的 pyyaml 来源），只补仓库根；
    # mock 入口是纯 Python，不依赖 torch/music21。
    existing = env.get('PYTHONPATH', '')
    env['PYTHONPATH'] = (str(ROOT) + os.pathsep + existing) if existing else str(ROOT)
    env.setdefault('MPLCONFIGDIR', '/tmp/mpl')
    env['CHOPINOTE_EXPERIMENT_TRAIN_SCRIPT'] = str(TOOLS / 'mock_train.py')
    env['CHOPINOTE_EXPERIMENT_EVAL_SCRIPT'] = str(TOOLS / 'mock_eval.py')
    if extra:
        env.update(extra)
    return env


@pytest.fixture()
def workspace(tmp_path):
    seeds = tmp_path / 'seeds.txt'
    seeds.write_text('data/test_seeds/lucy_seed_C_major_4bar.musicxml\n',
                     encoding='utf-8')
    runs = tmp_path / 'runs'
    records = tmp_path / 'records'
    return {'tmp': tmp_path, 'seeds': seeds, 'runs': runs,
            'records': records}


def _write(tmp_path: Path, name: str, text: str) -> Path:
    p = tmp_path / name
    p.write_text(text, encoding='utf-8')
    return p


def _run(yaml_path: Path, ws: dict, extra_args: list[str] | None = None,
         env_extra: dict | None = None) -> subprocess.CompletedProcess:
    cmd = [sys.executable, str(RUN_PY), str(yaml_path),
           '--runs-dir', str(ws['runs']),
           '--records-dir', str(ws['records'])]
    cmd += extra_args or []
    return subprocess.run(cmd, capture_output=True, text=True,
                          env=_env(env_extra), timeout=180)


def _only_run(ws: dict) -> Path:
    dirs = sorted(p for p in ws['runs'].iterdir() if p.is_dir())
    assert len(dirs) == 1, dirs
    return dirs[0]


def _status(run_dir: Path) -> dict:
    return json.loads((run_dir / 'status.json').read_text(encoding='utf-8'))


def _manifest(run_dir: Path) -> dict:
    return json.loads((run_dir / 'manifest.json').read_text(encoding='utf-8'))


# ── 启动 / 成功 ────────────────────────────────────────────────


def test_launch_really_executes_and_completes(workspace):
    ws = workspace
    yaml_path = _write(ws['tmp'], 'train.yaml',
                       TRAIN_YAML.format(seeds=ws['seeds']))
    proc = _run(yaml_path, ws, ['--seed', '42'])
    assert proc.returncode == 0, proc.stderr
    run_dir = _only_run(ws)
    st = _status(run_dir)
    assert st['status'] == 'completed'
    assert st['exit_code'] is None or st['exit_code'] == 0
    # 真的跑了子进程：stdout.log 有 mock 输出
    log = (run_dir / 'stdout.log').read_text(encoding='utf-8')
    assert '[mock_train]' in log
    assert 'mock_train.py' in log
    # 产物齐全
    for name in ('config.json', 'manifest.json', 'status.json',
                 'environment.json', 'train_metrics.jsonl',
                 'effective_config.json', 'stdout.log'):
        assert (run_dir / name).is_file(), name
    ckpts = run_dir / 'checkpoints'
    assert (ckpts / 'best.pt').is_file()
    assert (ckpts / 'final.pt').is_file()
    assert list(ckpts.glob('step_*.pt'))
    # train_metrics.jsonl 有实验 ID / 步数 / 指标
    recs = [json.loads(l) for l in
            (run_dir / 'train_metrics.jsonl').read_text().splitlines() if l.strip()]
    assert recs and all(r['experiment_id'] == run_dir.name for r in recs)
    assert any(r['record_type'] == 'train' for r in recs)
    assert any(r['record_type'] == 'validation' for r in recs)
    assert all('timestamp' in r and 'phase' in r for r in recs)
    # 生成评测自动跑 + eval_metrics 落盘
    assert (run_dir / 'eval_metrics.jsonl').is_file()
    ev = [json.loads(l) for l in
          (run_dir / 'eval_metrics.jsonl').read_text().splitlines() if l.strip()]
    assert ev and ev[0]['experiment_id'] == run_dir.name
    assert ev[0]['sample_index'] == 0
    assert ev[0]['checkpoint']
    assert ev[0]['gen_config']['temperature'] == 1.0
    # status 各阶段有记录
    assert st['stages']['checkpoints']['verify']['ok'] is True
    assert st['stages']['eval']['exit_code'] == 0
    assert st['stages']['benchmark']['status'] == 'skipped'


def test_manifest_records_effective_config_and_fingerprints(workspace):
    ws = workspace
    yaml_path = _write(ws['tmp'], 'train.yaml',
                       TRAIN_YAML.format(seeds=ws['seeds']))
    assert _run(yaml_path, ws, ['--seed', '42']).returncode == 0
    run_dir = _only_run(ws)
    m = _manifest(run_dir)
    assert m['experiment_id'] == run_dir.name
    assert m['suite'] == 'mocktrain'
    assert m['trial'] == 'baseline'
    assert m['random_seed'] == 42
    assert m['repeat_seeds'] == [42, 7]
    assert m['git']['commit']
    assert m['dataset_manifest_hash']
    assert m['tokenizer_fingerprint']['vocab_size'] == 654
    from chopinote_bench.version import METRICS_VERSION
    assert m['benchmark_version'] == 'v1.1'
    assert m['metrics_version'] == METRICS_VERSION
    assert m['end_time'] is not None
    # 实际生效配置（来自 mock 子进程回写）
    assert m['effective_config']['train']['total_steps'] == 3
    assert m['training_config']['total_steps'] == 3
    assert m['checkpoints']['latest'].endswith('final.pt')


# ── 异常退出 ──────────────────────────────────────────────────


def test_abnormal_exit_records_failed_not_completed(workspace):
    ws = workspace
    yaml_path = _write(ws['tmp'], 'train.yaml',
                       TRAIN_YAML.format(seeds=ws['seeds']))
    proc = _run(yaml_path, ws, ['--seed', '42'],
                env_extra={'CHOPINOTE_MOCK_EXIT': '3',
                           'CHOPINOTE_MOCK_FAIL_AFTER': '2'})
    assert proc.returncode == 1
    run_dir = _only_run(ws)
    st = _status(run_dir)
    assert st['status'] == 'failed'
    assert st['failure_reason'] == '训练进程退出码 3'
    assert st['stages']['train']['exit_code'] == 3
    # 失败绝不被写成 completed
    assert 'completed' not in [h['status'] for h in st['history']]
    # 没有 checkpoint 时不得假装成功
    assert not (run_dir / 'checkpoints' / 'final.pt').exists()


def test_training_exit_zero_without_checkpoint_is_failed(workspace):
    """子进程退出 0 但没产出 checkpoint → 不能算成功。"""
    ws = workspace
    yaml_path = _write(ws['tmp'], 'train.yaml',
                       TRAIN_YAML.format(seeds=ws['seeds']))
    # mock_train 总是写 checkpoint；用一个只 exit 0 的脚本模拟
    fake = ws['tmp'] / 'fake_train.py'
    fake.write_text('import sys\nprint("noop")\nsys.exit(0)\n',
                    encoding='utf-8')
    proc = _run(yaml_path, ws, ['--seed', '42'],
                env_extra={'CHOPINOTE_EXPERIMENT_TRAIN_SCRIPT': str(fake)})
    assert proc.returncode == 1
    run_dir = _only_run(ws)
    st = _status(run_dir)
    # v0.4.6 状态语义: 训练进程退出 0 但没有产物 → incomplete（既不是成功，
    # 也不是训练崩溃的 failed）；failure_reason 保留具体原因。
    assert st['status'] == 'incomplete'
    assert '未产出 checkpoint' in st['failure_reason']


# ── 中断 / resume ─────────────────────────────────────────────


def test_interrupt_marks_interrupted(workspace):
    ws = workspace
    yaml_path = _write(ws['tmp'], 'train.yaml',
                       TRAIN_YAML.format(seeds=ws['seeds']))
    env = _env({'CHOPINOTE_MOCK_SLEEP': '1.0'})
    cmd = [sys.executable, str(RUN_PY), str(yaml_path), '--seed', '42',
           '--runs-dir', str(ws['runs']), '--records-dir', str(ws['records'])]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, env=env)
    # 等 run 目录出现并进入 running
    run_dir = None
    for _ in range(100):
        time.sleep(0.1)
        dirs = [p for p in ws['runs'].iterdir() if p.is_dir()] \
            if ws['runs'].is_dir() else []
        if dirs:
            run_dir = dirs[0]
            if not (run_dir / 'status.json').is_file():
                continue
            try:
                st = _status(run_dir)
            except Exception:  # noqa: BLE001
                continue
            if st['status'] == 'running':
                break
    assert run_dir is not None
    proc.send_signal(signal.SIGINT)
    proc.wait(timeout=30)
    st = _status(run_dir)
    assert st['status'] == 'interrupted'
    assert 'completed' not in [h['status'] for h in st['history']]


def test_resume_continues_from_checkpoint(workspace):
    ws = workspace
    yaml_path = _write(ws['tmp'], 'train.yaml',
                       TRAIN_YAML.format(seeds=ws['seeds']))
    assert _run(yaml_path, ws, ['--seed', '42']).returncode == 0
    run_dir = _only_run(ws)
    before = _status(run_dir)
    assert before['status'] == 'completed'
    proc = _run(yaml_path, ws, ['--resume', str(run_dir), '--no-benchmark'])
    assert proc.returncode == 0, proc.stderr
    after = _status(run_dir)
    assert after['status'] == 'completed'
    assert after['attempt'] == before['attempt'] + 1
    assert [h['status'] for h in after['history']][-3:] == [
        'pending', 'running', 'completed']
    # resume 命令里带 --resume <checkpoint>
    log = (run_dir / 'stdout.log').read_text(encoding='utf-8')
    assert '--resume' in log
    assert 'resume_from=' in log


def test_resume_without_checkpoint_fails(workspace):
    ws = workspace
    yaml_path = _write(ws['tmp'], 'train.yaml',
                       TRAIN_YAML.format(seeds=ws['seeds']))
    assert _run(yaml_path, ws, ['--seed', '42']).returncode == 0
    run_dir = _only_run(ws)
    for p in (run_dir / 'checkpoints').glob('*'):
        if p.is_file():
            p.unlink()
    proc = _run(yaml_path, ws, ['--resume', str(run_dir)])
    assert proc.returncode == 2
    assert '没有可用 checkpoint' in proc.stderr


# ── infer 档 / checkpoint ──────────────────────────────────────


def test_infer_missing_checkpoint_fails_with_reason(workspace):
    ws = workspace
    yaml_path = _write(ws['tmp'], 'infer.yaml',
                       INFER_YAML.format(ckpt='/nonexistent/ckpt.pt',
                                         seeds=ws['seeds']))
    proc = _run(yaml_path, ws, ['--seed', '42'])
    assert proc.returncode == 1
    run_dir = _only_run(ws)
    st = _status(run_dir)
    assert st['status'] == 'failed'
    assert 'checkpoint 不存在' in st['failure_reason']


def test_infer_runs_eval_with_checkpoint(workspace):
    ws = workspace
    ckpt = ws['tmp'] / 'ckpt.pt'
    ckpt.write_text(json.dumps({'step': 1, 'model_state_dict': {},
                                'config': {}}), encoding='utf-8')
    yaml_path = _write(ws['tmp'], 'infer.yaml',
                       INFER_YAML.format(ckpt=str(ckpt), seeds=ws['seeds']))
    proc = _run(yaml_path, ws, ['--seed', '42'])
    assert proc.returncode == 0, proc.stderr
    run_dir = _only_run(ws)
    st = _status(run_dir)
    assert st['status'] == 'completed'
    log = (run_dir / 'stdout.log').read_text(encoding='utf-8')
    assert '--checkpoint' in log
    assert str(ckpt) in log
    assert (run_dir / 'generated_scores' / 'eval_summary.json').is_file()
    ev = [json.loads(l) for l in
          (run_dir / 'eval_metrics.jsonl').read_text().splitlines() if l.strip()]
    assert ev and ev[0]['score'] is not None


def test_infer_without_checkpoint_config_is_error(workspace):
    ws = workspace
    yaml = """
suite: infer_nockpt
baseline:
  tier: infer
  gen: {temperature: 1.0, top_k: 20, max_bars: 4, max_retries: 0, form: free}
  repeat_seeds: [42, 7]
data:
  eval_after_train: false
  benchmark_mode: 'off'
trials:
  - id: t
    tier: infer
"""
    yaml_path = _write(ws['tmp'], 'infer.yaml', yaml)
    proc = _run(yaml_path, ws, ['--seed', '42'])
    assert proc.returncode == 1
    run_dir = _only_run(ws)
    st = _status(run_dir)
    assert st['status'] == 'failed'
    assert 'infer 档需要 checkpoint' in st['failure_reason']


# ── 多 seed ───────────────────────────────────────────────────


def test_multi_seed_each_seed_gets_own_experiment_dir(workspace):
    ws = workspace
    yaml_path = _write(ws['tmp'], 'train.yaml',
                       TRAIN_YAML.format(seeds=ws['seeds']))
    proc = _run(yaml_path, ws)
    assert proc.returncode == 0, proc.stderr
    dirs = sorted(p for p in ws['runs'].iterdir() if p.is_dir())
    assert len(dirs) == 2
    seeds = sorted(_manifest(d)['random_seed'] for d in dirs)
    assert seeds == [7, 42]
    ids = [d.name for d in dirs]
    assert len(set(ids)) == 2
    for d in dirs:
        st = _status(d)
        assert st['status'] == 'completed'
        assert st['experiment_id'] == d.name
        assert (d / 'train_metrics.jsonl').is_file()
        # 每个 run 的 metrics 里的 experiment_id 都是自己的
        recs = [json.loads(l) for l in
                (d / 'train_metrics.jsonl').read_text().splitlines() if l.strip()]
        assert all(r['experiment_id'] == d.name for r in recs)
    # 日志/checkpoint 各自独立，互不覆盖
    logs = {str(d / 'checkpoints') for d in dirs}
    assert len(logs) == 2
    for d in dirs:
        assert (d / 'checkpoints' / 'best.pt').is_file()


def test_single_seed_flag_runs_only_one(workspace):
    ws = workspace
    yaml_path = _write(ws['tmp'], 'train.yaml',
                       TRAIN_YAML.format(seeds=ws['seeds']))
    proc = _run(yaml_path, ws, ['--seed', '7'])
    assert proc.returncode == 0
    dirs = sorted(p for p in ws['runs'].iterdir() if p.is_dir())
    assert len(dirs) == 1
    assert _manifest(dirs[0])['random_seed'] == 7


# ── 输出隔离 ──────────────────────────────────────────────────


def test_output_dirs_are_isolated_between_runs(workspace):
    ws = workspace
    yaml_path = _write(ws['tmp'], 'train.yaml',
                       TRAIN_YAML.format(seeds=ws['seeds']))
    assert _run(yaml_path, ws, ['--seed', '42']).returncode == 0
    assert _run(yaml_path, ws, ['--seed', '42']).returncode == 0
    dirs = sorted(p for p in ws['runs'].iterdir() if p.is_dir())
    assert len(dirs) == 2
    ids = {d.name for d in dirs}
    assert len(ids) == 2
    for d in dirs:
        cfg = json.loads((d / 'config.json').read_text())
        assert cfg['experiment_id'] == d.name
        log = (d / 'stdout.log').read_text(encoding='utf-8')
        # 命令里的 output-dir / log-dir / metrics 路径都指向自己的 run 目录
        assert str(d / 'checkpoints') in log
        assert str(d / 'logs') in log
        assert str(d / 'train_metrics.jsonl') in log
        for other in dirs:
            if other == d:
                continue
            # 加分隔符避免 `...Z` 命中 `...Z-2` 的前缀
            assert str(other) + os.sep not in log
    # generated_scores 不共享
    for d in dirs:
        ev = [json.loads(l) for l in
              (d / 'eval_metrics.jsonl').read_text().splitlines() if l.strip()]
        for r in ev:
            assert str(d) in r['musicxml']


def test_dry_run_does_not_execute(workspace):
    ws = workspace
    yaml_path = _write(ws['tmp'], 'train.yaml',
                       TRAIN_YAML.format(seeds=ws['seeds']))
    proc = _run(yaml_path, ws, ['--seed', '42', '--dry-run'])
    assert proc.returncode == 0
    run_dir = _only_run(ws)
    st = _status(run_dir)
    assert st['status'] == 'created'
    assert '将执行' in proc.stdout or '命令:' in proc.stdout
    # dry-run 不应启动训练子进程
    log = run_dir / 'stdout.log'
    assert not log.exists() or '[mock_train]' not in log.read_text()
    assert not (run_dir / 'train_metrics.jsonl').exists()
    assert (run_dir / 'manifest.json').is_file()
    assert (ws['records'] / 'mocktrain' / f'{run_dir.name}.md').is_file()


# ── benchmark 失败 ─────────────────────────────────────────────


def test_benchmark_failure_recorded_honestly(workspace):
    ws = workspace
    yaml_path = _write(ws['tmp'], 'train.yaml', """
suite: mockbench
baseline:
  tier: cpu-tiny
  train:
    total_steps: 2
    warmup_steps: 1
    lr: 1.0e-4
    batch_size: 2
    grad_accum_steps: 1
    phase_mode: single
  repeat_seeds: [42, 7]
data:
  eval_seed_list: {seeds}
  eval_after_train: true
  benchmark_mode: snapshot
  benchmark_snapshot: benchmarks/seeds/v1.1/snapshot.json
trials:
  - id: base
    tier: cpu-tiny
""".format(seeds=ws['seeds']))
    # v0.4.6: benchmark 阶段 unavailable 不再是「完全成功」。默认 run.py
    # 返回 1（overall=completed_with_warnings）；用户显式 --accept-partial
    # 才返回 0，但状态仍如实记为 completed_with_warnings。
    proc = _run(yaml_path, ws, ['--seed', '42'])
    assert proc.returncode == 1, proc.stdout + proc.stderr
    run_dir = _only_run(ws)
    st = _status(run_dir)
    # 训练本身成功，但 benchmark 缺快照 → 带警告的部分成功
    assert st['status'] == 'completed_with_warnings'
    assert 'benchmark' in (st.get('failure_reason') or '')
    # benchmark 缺快照 → 明确 unavailable + 原因，不伪造报告
    bs = json.loads((run_dir / 'benchmark_status.json').read_text())
    assert bs['status'] == 'unavailable'
    assert 'benchmark_snapshot' in bs['reason'] or '不存在' in bs['reason']
    assert not (run_dir / 'benchmark_report.json').exists()
    assert not (run_dir / 'benchmark_report.md').exists()
    # 阶段级原因保留
    assert st['stages']['train']['exit_code'] == 0
    assert st['stages']['benchmark']['status'] == 'unavailable'
    # 显式 --accept-partial 才接受为 0 退出码（状态不变）
    ws['runs'].rename(ws['tmp'] / 'runs_old')
    ws['runs'].mkdir()
    proc2 = _run(yaml_path, ws, ['--seed', '42', '--accept-partial'])
    assert proc2.returncode == 0, proc2.stdout + proc2.stderr
    st2 = _status(_only_run(ws))
    assert st2['status'] == 'completed_with_warnings'


def test_benchmark_synthetic_failure_without_music21_is_honest(workspace):
    """benchmark synthetic 模式下若生成失败，记录 failed，不编造报告。"""
    ws = workspace
    yaml_path = _write(ws['tmp'], 'train.yaml', """
suite: mockbench2
baseline:
  tier: cpu-tiny
  train:
    total_steps: 2
    warmup_steps: 1
    lr: 1.0e-4
    batch_size: 2
    grad_accum_steps: 1
    phase_mode: single
  repeat_seeds: [42, 7]
data:
  eval_seed_list: {seeds}
  eval_after_train: false
  benchmark_mode: synthetic
  benchmark_synthetic_seeds: 1
  benchmark_seed: mock
trials:
  - id: base
    tier: cpu-tiny
""".format(seeds=ws['seeds']))
    # v0.4.6: benchmark 失败/不可用会让 overall 变成 completed_with_warnings
    # （默认退出码 1）；若 benchmark 真的完成则为 completed（退出码 0）。
    proc = _run(yaml_path, ws, ['--seed', '42'])
    run_dir = _only_run(ws)
    bs = json.loads((run_dir / 'benchmark_status.json').read_text())
    st = _status(run_dir)
    if bs['status'] != 'completed':
        assert proc.returncode == 1, proc.stdout + proc.stderr
        assert st['status'] == 'completed_with_warnings'
        assert not (run_dir / 'benchmark_report.json').exists()
        assert bs.get('reason')
    else:
        assert proc.returncode == 0, proc.stderr
        assert st['status'] == 'completed'
        assert (run_dir / 'benchmark_report.json').is_file()


# ── 记录 / summarize 集成 ─────────────────────────────────────


def test_records_written_per_experiment_not_overwritten(workspace):
    ws = workspace
    yaml_path = _write(ws['tmp'], 'train.yaml',
                       TRAIN_YAML.format(seeds=ws['seeds']))
    assert _run(yaml_path, ws, ['--seed', '42']).returncode == 0
    assert _run(yaml_path, ws, ['--seed', '42']).returncode == 0
    rec_dir = ws['records'] / 'mocktrain'
    files = sorted(rec_dir.glob('*.md'))
    assert len(files) == 2
    for f in files:
        text = f.read_text(encoding='utf-8')
        assert '状态: ✅ completed' in text
        assert 'experiment_id:' in text


def test_failed_run_visible_in_summarize_not_zero(workspace):
    ws = workspace
    yaml_path = _write(ws['tmp'], 'train.yaml',
                       TRAIN_YAML.format(seeds=ws['seeds']))
    assert _run(yaml_path, ws, ['--seed', '42']).returncode == 0
    assert _run(yaml_path, ws, ['--seed', '7'],
                env_extra={'CHOPINOTE_MOCK_EXIT': '2',
                           'CHOPINOTE_MOCK_FAIL_AFTER': '1'}).returncode == 1
    import summarize
    runs = summarize.collect_runs(ws['runs'])
    agg = summarize.aggregate(runs)
    base = agg['suites']['mocktrain']['trials']['baseline']
    assert base['n_runs'] == 2
    assert base['n_completed'] == 1
    assert base['n_failed'] == 1
    m = base['metrics']['eval_score_mean']
    assert m['n'] == 1
    assert m['n_failed'] == 1
    assert m['mean'] is not None
    # 失败 run 没有 eval 分数，但绝不能作为 0 拉低均值
    assert m['mean'] != 0


def test_summarize_marks_single_seed_exploratory(workspace):
    ws = workspace
    yaml_path = _write(ws['tmp'], 'train.yaml',
                       TRAIN_YAML.format(seeds=ws['seeds']))
    assert _run(yaml_path, ws, ['--seed', '42']).returncode == 0
    import summarize
    agg = summarize.aggregate(summarize.collect_runs(ws['runs']))
    m = agg['suites']['mocktrain']['trials']['baseline']['metrics']['train_loss']
    assert m['exploratory'] is True
    assert m['significance_claim'] == 'none'


def test_rerun_creates_new_experiment_dir(workspace):
    """--rerun 复用旧配置，但必须新建实验目录（不覆盖原 run）。"""
    ws = workspace
    yaml_path = _write(ws['tmp'], 'train.yaml',
                       TRAIN_YAML.format(seeds=ws['seeds']))
    assert _run(yaml_path, ws, ['--seed', '42']).returncode == 0
    old = _only_run(ws)
    proc = _run(yaml_path, ws, ['--rerun', str(old), '--no-benchmark'])
    assert proc.returncode == 0, proc.stderr
    dirs = sorted(p for p in ws['runs'].iterdir() if p.is_dir())
    assert len(dirs) == 2
    assert old in dirs
    new = [d for d in dirs if d != old][0]
    assert new.name != old.name
    assert _status(new)['status'] == 'completed'
    assert _manifest(new)['random_seed'] == _manifest(old)['random_seed']
    # 旧 run 的产物保持不变
    assert _status(old)['status'] == 'completed'


def test_resume_rewrites_record(workspace):
    ws = workspace
    yaml_path = _write(ws['tmp'], 'train.yaml',
                       TRAIN_YAML.format(seeds=ws['seeds']))
    assert _run(yaml_path, ws, ['--seed', '42']).returncode == 0
    run_dir = _only_run(ws)
    rec = ws['records'] / 'mocktrain' / f'{run_dir.name}.md'
    before = rec.read_text(encoding='utf-8')
    assert '状态: ✅ completed' in before
    assert _run(yaml_path, ws, ['--resume', str(run_dir),
                                '--no-benchmark']).returncode == 0
    after = rec.read_text(encoding='utf-8')
    assert '状态: ✅ completed' in after
    assert 'eval_score_mean' in after

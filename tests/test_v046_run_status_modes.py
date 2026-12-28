"""v0.4.6 — 运行状态语义与 run_mode（development / smoke / research）测试。

纯 Python（mock 训练/评估入口），不依赖 torch / music21。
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
RUN_PY = TOOLS / 'run.py'
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))


def _env(extra: dict | None = None) -> dict:
    env = dict(os.environ)
    existing = env.get('PYTHONPATH', '')
    env['PYTHONPATH'] = (str(ROOT) + os.pathsep + existing) if existing else str(ROOT)
    env.setdefault('MPLCONFIGDIR', '/tmp/mpl')
    env['CHOPINOTE_EXPERIMENT_TRAIN_SCRIPT'] = str(TOOLS / 'mock_train.py')
    env['CHOPINOTE_EXPERIMENT_EVAL_SCRIPT'] = str(TOOLS / 'mock_eval.py')
    if extra:
        env.update(extra)
    return env


@pytest.fixture()
def ws(tmp_path):
    seeds = tmp_path / 'seeds.txt'
    seeds.write_text('data/test_seeds/lucy_seed_C_major_4bar.musicxml\n',
                     encoding='utf-8')
    return {'tmp': tmp_path, 'seeds': seeds,
            'runs': tmp_path / 'runs', 'records': tmp_path / 'records'}


def _run(yaml_path: Path, ws: dict, extra: list[str] | None = None,
         env_extra: dict | None = None) -> subprocess.CompletedProcess:
    cmd = [sys.executable, str(RUN_PY), str(yaml_path),
           '--runs-dir', str(ws['runs']),
           '--records-dir', str(ws['records'])] + (extra or [])
    return subprocess.run(cmd, capture_output=True, text=True,
                          env=_env(env_extra), timeout=180)


def _only_run(ws: dict) -> Path:
    dirs = sorted(p for p in ws['runs'].iterdir() if p.is_dir())
    assert len(dirs) == 1, dirs
    return dirs[0]


def _status(run_dir: Path) -> dict:
    return json.loads((run_dir / 'status.json').read_text(encoding='utf-8'))


TRAIN_YAML = """
suite: st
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
  eval_after_train: {eval_after}
  benchmark_mode: 'off'
trials:
  - id: base
    tier: cpu-tiny
"""


# ── 状态语义 ────────────────────────────────────────────────────

def test_statuses_defined_in_archive():
    import archive
    for s in ('completed', 'failed', 'incomplete',
              'completed_with_warnings', 'cancelled', 'interrupted'):
        assert s in archive.STATUSES, s
        assert s in archive.TERMINAL_STATUSES, s
    # StatusStore 拒绝未知状态
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        st = archive.StatusStore(Path(d) / 'status.json', 'exp')
        with pytest.raises(ValueError):
            st.transition('done')
        st.transition('completed')
        assert st.status == 'completed'
        # completed_with_warnings / incomplete 是合法终态
        st2 = archive.StatusStore(Path(d) / 'status2.json', 'exp2')
        st2.transition('completed_with_warnings', note='benchmark failed')
        assert st2.status == 'completed_with_warnings'
        st3 = archive.StatusStore(Path(d) / 'status3.json', 'exp3')
        st3.transition('incomplete', note='no checkpoint')
        assert st3.status == 'incomplete'


def test_eval_failure_marks_completed_with_warnings(ws):
    """训练成功但 eval 子进程失败 → completed_with_warnings，保留阶段原因。"""
    bad_eval = ws['tmp'] / 'bad_eval.py'
    bad_eval.write_text('import sys\nprint("eval boom")\nsys.exit(3)\n',
                        encoding='utf-8')
    yaml_path = ws['tmp'] / 'train.yaml'
    yaml_path.write_text(TRAIN_YAML.format(seeds=ws['seeds'],
                                           eval_after='true'), encoding='utf-8')
    proc = _run(yaml_path, ws, ['--seed', '42'],
                env_extra={'CHOPINOTE_EXPERIMENT_EVAL_SCRIPT': str(bad_eval)})
    assert proc.returncode == 1, proc.stdout + proc.stderr
    run_dir = _only_run(ws)
    st = _status(run_dir)
    assert st['status'] == 'completed_with_warnings'
    assert st['stages']['train']['exit_code'] == 0
    assert st['stages']['eval']['status'] == 'failed'
    assert '3' in (st['stages']['eval'].get('reason') or '')
    assert 'eval' in (st.get('failure_reason') or '')
    # 不是完全成功：历史里不能出现 completed
    assert 'completed' not in [h['status'] for h in st['history']]


def test_cancelled_status_supported_in_status_store(tmp_path):
    import archive
    st = archive.StatusStore(tmp_path / 'status.json', 'exp')
    st.transition('running')
    st.transition('cancelled', note='user cancel')
    assert st.status == 'cancelled'
    assert archive.TERMINAL_STATUSES and st.data['ended_at']


# ── run_mode ────────────────────────────────────────────────────

def test_default_run_mode_is_development():
    from experiment_config import resolve_data, DEFAULT_DATA
    assert DEFAULT_DATA['run_mode'] == 'development'


def test_run_mode_invalid_rejected_by_schema(tmp_path):
    from schema import load_suite, SchemaError
    p = tmp_path / 'bad.yaml'
    p.write_text("""
suite: badmode
baseline:
  tier: cpu-tiny
  repeat_seeds: [1, 2]
data:
  run_mode: production
trials: []
""", encoding='utf-8')
    with pytest.raises(SchemaError, match='run_mode'):
        load_suite(p)


def test_research_mode_rejects_synthetic_benchmark(tmp_path):
    from schema import load_suite, SchemaError
    p = tmp_path / 'res_syn.yaml'
    p.write_text("""
suite: res
baseline:
  tier: cpu-tiny
  repeat_seeds: [1, 2]
data:
  run_mode: research
  benchmark_mode: synthetic
  benchmark_synthetic_seeds: 2
trials: []
""", encoding='utf-8')
    with pytest.raises(SchemaError):
        load_suite(p)


def test_research_mode_requires_reference_corpus(tmp_path):
    from schema import load_suite, SchemaError
    p = tmp_path / 'res_noref.yaml'
    p.write_text("""
suite: res
baseline:
  tier: cpu-tiny
  repeat_seeds: [1, 2]
data:
  run_mode: research
  benchmark_mode: snapshot
  benchmark_snapshot: benchmarks/seeds/v1.1/snapshot.json
trials: []
""", encoding='utf-8')
    with pytest.raises(SchemaError, match='参考语料'):
        load_suite(p)


def test_research_mode_refuses_when_snapshot_missing(ws):
    """research 模式缺快照 → run.py 在执行前拒绝（退出码 2），不产生运行结果。"""
    ref = ws['tmp'] / 'ref_corpus.json'
    ref.write_text('{"seeds": []}', encoding='utf-8')
    yaml_path = ws['tmp'] / 'res.yaml'
    yaml_path.write_text(f"""
suite: res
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
  eval_seed_list: {ws['seeds']}
  eval_after_train: false
  run_mode: research
  benchmark_mode: snapshot
  benchmark_snapshot: {ws['tmp'] / 'missing_snapshot.json'}
  benchmark_reference_corpus: {ref}
trials:
  - id: base
    tier: cpu-tiny
""", encoding='utf-8')
    proc = _run(yaml_path, ws, ['--seed', '42'])
    assert proc.returncode == 2, proc.stdout + proc.stderr
    assert 'research' in proc.stderr
    assert not ws['runs'].exists() or not list(ws['runs'].iterdir())


def test_development_synthetic_run_manifest_not_formal_research(ws):
    yaml_path = ws['tmp'] / 'dev.yaml'
    yaml_path.write_text(f"""
suite: dev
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
  eval_seed_list: {ws['seeds']}
  eval_after_train: false
  benchmark_mode: synthetic
  benchmark_synthetic_seeds: 1
  benchmark_seed: mock
  run_mode: smoke
trials:
  - id: base
    tier: cpu-tiny
""", encoding='utf-8')
    proc = _run(yaml_path, ws, ['--seed', '42', '--accept-partial'])
    assert proc.returncode in (0, 1), proc.stdout + proc.stderr
    run_dir = _only_run(ws)
    m = json.loads((run_dir / 'manifest.json').read_text())
    assert m['run_mode'] == 'smoke'
    assert m['formal_research'] is False
    assert m['benchmark_dataset_is_synthetic'] is True
    bd = m['benchmark_dataset']
    assert bd['distribution_similarity_supported'] is False
    assert bd['research_ready'] is False
    # 合成 benchmark 不会被包装成正式研究证据
    assert bd['note']


def test_manifest_records_run_mode_default_development(ws):
    yaml_path = ws['tmp'] / 'train.yaml'
    yaml_path.write_text(TRAIN_YAML.format(seeds=ws['seeds'],
                                           eval_after='true'), encoding='utf-8')
    proc = _run(yaml_path, ws, ['--seed', '42'])
    assert proc.returncode == 0, proc.stdout + proc.stderr
    m = json.loads((_only_run(ws) / 'manifest.json').read_text())
    assert m['run_mode'] == 'development'
    assert m['formal_research'] is False

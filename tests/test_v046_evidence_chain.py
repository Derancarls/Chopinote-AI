"""v0.4.6 — 证据链严格校验测试（claim → experiment → manifest → checkpoint →
metric 来源 → benchmark report → MusicXML）。

纯 Python（不依赖 torch/music21），可在 CI contracts job 运行。
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
TOOLS = ROOT / 'experiments' / 'tools'
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))


def _make_run(runs_dir: Path, exp_id: str, *, status: str = 'completed',
              suite: str = 's', trial: str = 't', seed: int = 42,
              manifest_status: str | None = None,
              manifest_experiment_id: str | None = None) -> Path:
    run = runs_dir / exp_id
    (run / 'checkpoints').mkdir(parents=True, exist_ok=True)
    (run / 'checkpoints' / 'best.pt').write_text('{"step": 1}', encoding='utf-8')
    (run / 'manifest.json').write_text(json.dumps({
        'experiment_id': manifest_experiment_id or exp_id,
        'suite': suite, 'trial': trial, 'tier': 'proxy-s', 'random_seed': seed,
        'status': manifest_status or status,
        'benchmark_version': 'v1.1', 'metrics_version': '6',
        'run_mode': 'research', 'formal_research': True,
        'benchmark': {'snapshot': {'snapshot_sha256': 'snap-sha'}},
        'benchmark_status': {'status': 'completed'},
    }), encoding='utf-8')
    (run / 'status.json').write_text(json.dumps({
        'experiment_id': exp_id, 'status': status,
        'history': [{'status': status, 'at': '2026-01-01T00:00:00Z'}],
    }), encoding='utf-8')
    lines = [json.dumps({
        'experiment_id': exp_id, 'seed': seed, 'seed_id': 's',
        'sample_index': i, 'temperature': 1.0, 'score': 0.6,
        'error': None, 'novelty': 0.1, 'diversity': 0.2,
    }) for i in range(2)]
    (run / 'eval_metrics.jsonl').write_text('\n'.join(lines) + '\n',
                                            encoding='utf-8')
    return run


def _report(run: Path, exp_id: str, *, benchmark_version: str = 'v1.1',
            metrics_version: str = '6', seed_snapshot: str = 'snap-sha',
            salt: str | None = None, model: str | None = None,
            l1_pass_rate: float = 1.0) -> Path:
    rep = {
        'meta': {
            'benchmark_version': benchmark_version,
            'metrics_version': metrics_version,
            'seeds_snapshot': seed_snapshot,
            'selection_salt': salt or f'{exp_id}-seed42',
            'submission': {'model': model or f'chopinote proxy-s {exp_id}',
                           'checkpoint': 'checkpoints/best.pt',
                           'code_commit': None, 'sample_config': {}},
        },
        'counts': {'n_expected': 4, 'n_legal': 4, 'failure_rate': 0.0},
        'L1_legality': {'available': True, 'pass_rate': l1_pass_rate},
        'L2_distribution': {}, 'L3_theory': {}, 'L4_continuation': {},
        'L5_judge': {},
    }
    p = run / 'benchmark_report.json'
    p.write_text(json.dumps(rep, ensure_ascii=False), encoding='utf-8')
    return p


_XML = ('<?xml version="1.0"?><score-partwise version="4.0">'
        '<part id="P1"><measure number="1">'
        '<note><pitch><step>C</step><octave>4</octave></pitch>'
        '<duration>4</duration></note>'
        '<note><pitch><step>E</step><octave>4</octave></pitch>'
        '<duration>4</duration></note></measure></part></score-partwise>')


def _work(run: Path, xml_text: str = _XML) -> Path:
    (run / 'generated_scores').mkdir(parents=True, exist_ok=True)
    p = run / 'generated_scores' / 's0.musicxml'
    p.write_text(xml_text, encoding='utf-8')
    return p


def _analysis(run: Path, exp_id: str) -> Path:
    p = run / 'analysis' / 'analysis.json'
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({
        'experiment_id': exp_id,
        'voice_independence': {'available': True, 'mean_by_voice': {'0': 0.5}},
        'theory': {'available': True, 'mean_score': 0.4},
    }), encoding='utf-8')
    return p


def _claim(exp_id: str, run: Path, **over):
    c = {
        'claim_id': 'RQ1-C1', 'claim': 'c', 'rq': 'RQ1',
        'experiment_ids': [exp_id],
        'metric': 'eval_score_mean',
        'analysis': str(run / 'analysis' / 'analysis.json'),
        'benchmark_reports': [str(run / 'benchmark_report.json')],
        'generated_works': [str(run / 'generated_scores' / 's0.musicxml')],
        'support': 'supported',
    }
    c.update(over)
    return c


def _reg(claims):
    return {'schema_version': '2.0', 'paper': {'title': 't'}, 'claims': claims}


@pytest.fixture()
def setup(tmp_path):
    runs = tmp_path / 'runs'
    run = _make_run(runs, 'exp1')
    _report(run, 'exp1')
    _work(run)
    _analysis(run, 'exp1')
    return runs, run


def _errs(reg, runs):
    import evidence
    return evidence.validate_registry(reg, runs_dir=runs)


def test_valid_chain_passes(setup):
    runs, run = setup
    assert _errs(_reg([_claim('exp1', run)]), runs) == []


def test_forged_empty_report_rejected(setup):
    runs, run = setup
    (run / 'benchmark_report.json').write_text('{}', encoding='utf-8')
    errs = _errs(_reg([_claim('exp1', run)]), runs)
    assert any('benchmark_report 无效' in e for e in errs), errs


def test_garbage_xml_rejected(setup):
    runs, run = setup
    (run / 'generated_scores' / 's0.musicxml').write_text('<not-music/>',
                                                           encoding='utf-8')
    errs = _errs(_reg([_claim('exp1', run)]), runs)
    assert any('generated_work 无效' in e for e in errs), errs
    # 只有 root 元素、没有音符的 MusicXML 也不是有效生成音乐
    (run / 'generated_scores' / 's0.musicxml').write_text(
        '<score-partwise><part><measure/></part></score-partwise>',
        encoding='utf-8')
    errs = _errs(_reg([_claim('exp1', run)]), runs)
    assert any('generated_work 无效' in e for e in errs), errs


def test_wrong_experiment_id_rejected(setup):
    runs, run = setup
    errs = _errs(_reg([_claim('exp1', run, experiment_ids=['exp404'])]), runs)
    assert any('不存在' in e for e in errs), errs
    # 路径分隔符/逃逸
    errs = _errs(_reg([_claim('exp1', run, experiment_ids=['../exp1'])]), runs)
    assert any('非法' in e for e in errs), errs


def test_wrong_metric_rejected(setup):
    runs, run = setup
    errs = _errs(_reg([_claim('exp1', run, metric='bench_made_up_metric')]),
                 runs)
    assert any('不存在于任何原始产物' in e for e in errs), errs
    # 有效 metric 但类型来自 analysis / benchmark 的交叉来源检查
    errs = _errs(_reg([_claim('exp1', run, metric='analysis_theory_mean')]),
                 runs)
    assert errs == []


def test_external_path_rejected(setup, tmp_path):
    runs, run = setup
    outside = tmp_path / 'outside'
    outside.mkdir()
    (outside / 'benchmark_report.json').write_text(
        (run / 'benchmark_report.json').read_text(encoding='utf-8'),
        encoding='utf-8')
    (outside / 's0.musicxml').write_text(_XML, encoding='utf-8')
    claim = _claim('exp1', run)
    claim['benchmark_reports'] = [str(outside / 'benchmark_report.json')]
    errs = _errs(_reg([claim]), runs)
    assert any('不在所列 experiment 的 run 目录内' in e for e in errs), errs
    claim = _claim('exp1', run)
    claim['generated_works'] = [str(outside / 's0.musicxml')]
    errs = _errs(_reg([claim]), runs)
    assert any('不在所列 experiment 的 run 目录内' in e for e in errs), errs


def test_symlink_escape_rejected(setup, tmp_path):
    runs, run = setup
    outside = tmp_path / 'outside.xml'
    outside.write_text(_XML, encoding='utf-8')
    link = run / 'generated_scores' / 'link.musicxml'
    try:
        link.symlink_to(outside)
    except OSError:
        pytest.skip('symlink unsupported')
    claim = _claim('exp1', run)
    claim['generated_works'] = [str(link)]
    errs = _errs(_reg([claim]), runs)
    assert any('不在所列 experiment' in e or '符号链接' in e for e in errs), errs


def test_report_belongs_to_other_experiment_rejected(setup):
    runs, run = setup
    _report(run, 'exp1', salt='other-exp-seed7',
            model='chopinote proxy-s other-exp')
    errs = _errs(_reg([_claim('exp1', run)]), runs)
    assert any('不属于 experiment' in e for e in errs), errs


def test_report_version_mismatch_with_manifest_rejected(setup):
    runs, run = setup
    _report(run, 'exp1', benchmark_version='v1.0', metrics_version='5')
    errs = _errs(_reg([_claim('exp1', run)]), runs)
    assert any('benchmark_version' in e for e in errs), errs
    assert any('metrics_version' in e for e in errs), errs


def test_report_snapshot_mismatch_rejected(setup):
    runs, run = setup
    _report(run, 'exp1', seed_snapshot='different-sha')
    errs = _errs(_reg([_claim('exp1', run)]), runs)
    assert any('seeds_snapshot' in e for e in errs), errs


def test_modified_file_hash_mismatch_rejected(setup):
    runs, run = setup
    import evidence
    reg = _reg([_claim('exp1', run)])
    hashes = evidence.collect_evidence_hashes(reg, runs_dir=runs)
    claim = _claim('exp1', run, evidence_hashes=hashes['RQ1-C1'])
    assert _errs(_reg([claim]), runs) == []
    # 修改证据文件 → 哈希不一致 → 报错
    (run / 'generated_scores' / 's0.musicxml').write_text(
        _XML + '\n<!-- modified -->', encoding='utf-8')
    errs = _errs(_reg([claim]), runs)
    assert any('哈希不一致' in e for e in errs), errs


def test_missing_manifest_or_checkpoint_rejected(setup, tmp_path):
    runs, run = setup
    (run / 'manifest.json').unlink()
    errs = _errs(_reg([_claim('exp1', run)]), runs)
    assert any('缺少 manifest.json' in e for e in errs), errs

    runs2 = tmp_path / 'runs2'
    run2 = _make_run(runs2, 'exp2')
    _report(run2, 'exp2')
    _work(run2)
    _analysis(run2, 'exp2')
    for f in (run2 / 'checkpoints').glob('*.pt'):
        f.unlink()
    (run2 / 'checkpoints').rmdir()
    errs = _errs(_reg([_claim('exp2', run2)]), runs2)
    assert any('checkpoint' in e for e in errs), errs


def test_incomplete_or_partial_status_rejected_for_claim(tmp_path):
    for status in ('incomplete', 'completed_with_warnings', 'running'):
        runs = tmp_path / f'runs_{status}'
        run = _make_run(runs, 'exp1', status=status)
        _report(run, 'exp1')
        _work(run)
        _analysis(run, 'exp1')
        errs = _errs(_reg([_claim('exp1', run)]), runs)
        assert any('不是 completed' in e for e in errs), (status, errs)


def test_manifest_status_not_completed_rejected(tmp_path):
    runs = tmp_path / 'runs'
    run = _make_run(runs, 'exp1', status='completed',
                    manifest_status='failed')
    _report(run, 'exp1')
    _work(run)
    _analysis(run, 'exp1')
    errs = _errs(_reg([_claim('exp1', run)]), runs)
    assert any('manifest.status' in e for e in errs), errs


def test_analysis_wrong_experiment_id_rejected(tmp_path):
    runs = tmp_path / 'runs'
    run = _make_run(runs, 'exp1')
    _report(run, 'exp1')
    _work(run)
    _analysis(run, 'other-exp')
    errs = _errs(_reg([_claim('exp1', run)]), runs)
    assert any('analysis.experiment_id' in e for e in errs), errs


def test_empty_analysis_rejected(tmp_path):
    runs = tmp_path / 'runs'
    run = _make_run(runs, 'exp1')
    _report(run, 'exp1')
    _work(run)
    (run / 'analysis').mkdir(parents=True, exist_ok=True)
    (run / 'analysis' / 'analysis.json').write_text('{}', encoding='utf-8')
    errs = _errs(_reg([_claim('exp1', run)]), runs)
    assert any('voice_independence/theory' in e for e in errs), errs


def test_collect_evidence_hashes_records_sha256(setup):
    runs, run = setup
    import evidence
    reg = _reg([_claim('exp1', run)])
    hashes = evidence.collect_evidence_hashes(reg, runs_dir=runs)
    entry = hashes['RQ1-C1']
    assert entry
    assert all(len(v) == 64 for v in entry.values())
    assert any(h == hashlib.sha256(
        (run / 'generated_scores' / 's0.musicxml').read_bytes()).hexdigest()
        for h in entry.values())


def test_non_research_run_mode_rejected(tmp_path):
    runs = tmp_path / 'runs'
    run = _make_run(runs, 'exp1')
    _report(run, 'exp1')
    _work(run)
    _analysis(run, 'exp1')
    m = json.loads((run / 'manifest.json').read_text())
    m['run_mode'] = 'development'
    m['formal_research'] = False
    (run / 'manifest.json').write_text(json.dumps(m), encoding='utf-8')
    errs = _errs(_reg([_claim('exp1', run)]), runs)
    assert any('不是 research' in e for e in errs), errs

    m['run_mode'] = 'research'
    m['formal_research'] = False
    (run / 'manifest.json').write_text(json.dumps(m), encoding='utf-8')
    errs = _errs(_reg([_claim('exp1', run)]), runs)
    assert any('formal_research' in e for e in errs), errs

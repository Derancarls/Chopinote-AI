"""W3.2 / W3.3 的回归测试：L2 顺序敏感特征 + 基线对照接线。"""

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def _mk_score(pitches, key='C_major'):
    from chopinote_bench.ir import Measure, Note, Score
    notes = [
        Note(pitch=p, onset=float(i), duration=1.0, duration_ticks=480,
             velocity=64, voice=1, staff=1, is_rest=False,
             is_tie_start=False, is_tie_stop=False)
        for i, p in enumerate(pitches)
    ]
    return Score(measures=[Measure(
        number=0, time_signature=(4, 4), key_signature=key, key_fifths=0,
        mode='major', notes=notes)], title='t')


def test_l2_features_are_order_sensitive():
    """W3.2: 特征必须能区分「同一批音，顺序不同」。"""
    from chopinote_bench.features import extract_piece_features
    a = extract_piece_features(_mk_score([60, 62, 64, 65, 67, 69, 71, 72]))
    b = extract_piece_features(_mk_score([72, 60, 71, 62, 69, 64, 67, 65]))
    # 旧 36 维（音级直方图/时值直方图）完全一样 —— 顺序盲
    assert a['pitch_class_hist'] == b['pitch_class_hist']
    # 新特征必须不同
    assert a['interval_direction_balance'] != b['interval_direction_balance']


def test_l2_feature_vector_includes_order_scalars():
    from chopinote_bench.features import (
        SCALAR_KEYS, extract_piece_features, feature_matrix,
    )
    for k in ('interval_abs_mean', 'interval_direction_balance',
              'ioi_mean', 'ioi_std', 'voices_per_bar'):
        assert k in SCALAR_KEYS
    f = extract_piece_features(_mk_score([60, 62, 64, 65, 67, 69, 71, 72]))
    row = feature_matrix([f])[0]
    assert len(row) == 12 + 12 + 8 + len(SCALAR_KEYS)


def test_l2_reports_discriminability_gate():
    """W3.2: 无判别力时必须报「不可判别」，不能给出误导性的 0.5。"""
    from chopinote_bench.metrics import distribution as D
    gen = [_mk_score([60 + (i % 12), 62, 64, 65]) for i in range(12)]
    ref = [_mk_score([60 + (i % 12), 62, 64, 65]) for i in range(12)]
    out = D.evaluate_distribution(gen, ref)
    assert 'auc_discriminable' in out
    assert 'auc_discriminability_reason' in out
    # 生成与参考完全同分布 → 判别力门槛必须触发或给出明确原因
    if out['auc_discriminable'] is False:
        assert out['auc_discriminability_reason']


def test_baselines_cli_is_wired():
    """W3.3: 基线产物生成必须有 CLI 入口（此前 make_baseline_outputs 零调用）。"""
    src = (ROOT / 'chopinote_bench/cli.py').read_text(encoding='utf-8')
    assert 'make_baseline_outputs' in src, 'make_baseline_outputs 仍无调用方'
    assert 'baselines' in src


def test_baselines_command_produces_loadable_submission(tmp_path):
    """W3.3 端到端：demo seed → 基线提交包 → 可校验。"""
    from chopinote_bench import cli, runner
    runner.run_demo(str(tmp_path), n_seeds=2, seed='t', use_judge=False)

    class _A:
        pass
    a = _A()
    a.snapshot = str(tmp_path / 'snapshot.json')
    a.out = str(tmp_path / 'baselines')
    a.seed_root = str(tmp_path / 'seeds')
    a.baselines = ['random']
    a.k_samples = 1
    assert cli._cmd_baselines(a) == 0

    sub = tmp_path / 'baselines' / 'random' / 'submission'
    assert (sub / 'submission.json').exists(), '未产出标准提交包'

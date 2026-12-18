"""Chopinote Bench — L1/L2/L3/L4 指标与特征（纯 Python；AUC 用 numpy）。"""

import pytest

from chopinote_abc.parser import Measure, Note, Score
from chopinote_bench.metrics import auc as AUC
from chopinote_bench.metrics import legality as L
from chopinote_bench.metrics import theory as T
from chopinote_bench.metrics import continuation as C
from chopinote_bench.features import (
    extract_piece_features, aggregate_features, feature_matrix,
    js_divergence, N_DURATION_BUCKETS,
)


def _note(pitch, onset=0.0, duration=1.0, voice=1, staff=1, rest=False):
    return Note(pitch=None if rest else pitch, onset=onset, duration=duration,
                duration_ticks=int(duration * 480), velocity=64,
                voice=voice, staff=staff, is_rest=rest,
                is_tie_start=False, is_tie_stop=False)


def _measure(number, notes, ts=(4, 4), key="C_major", mode="major"):
    m = Measure(number=number, time_signature=ts, key_signature=key,
                key_fifths=0, mode=mode)
    m.notes = notes
    return m


def _score(*measures):
    return Score(measures=list(measures))


def _four_bar_c_major():
    """最简单的 4 小节 C 大调 i–IV–V–I（单声部）。"""
    ms = []
    for i, chord in enumerate(([60, 64, 67], [65, 69, 72], [67, 71, 74], [60, 64, 67])):
        notes = [_note(p, onset=j * 1.0, duration=1.0) for j, p in enumerate(chord)]
        ms.append(_measure(i + 1, notes))
    return _score(*ms)


# ── L1 legality ─────────────────────────────────────────────


def test_legality_passes_valid():
    s = _four_bar_c_major()
    r = L.evaluate_legality(s, expected_bars=4)
    assert r["passed"] is True
    assert r["errors"] == []


def test_legality_detects_bar_count():
    s = _four_bar_c_major()
    r = L.evaluate_legality(s, expected_bars=32)
    assert r["passed"] is False
    assert any("bars_exact" in e for e in r["errors"])


def test_legality_detects_pitch_range():
    m = _measure(1, [_note(10), _note(120)])
    r = L.evaluate_legality(_score(m), expected_bars=1)
    assert r["passed"] is False
    assert any("pitch_range" in e for e in r["errors"])


def test_legality_detects_too_many_voices():
    notes = [_note(60, voice=1, staff=1), _note(62, voice=2, staff=1),
             _note(64, voice=1, staff=2), _note(65, voice=2, staff=2),
             _note(67, voice=3, staff=1)]
    r = L.evaluate_legality(_score(_measure(1, notes)), expected_bars=1)
    assert r["passed"] is False
    assert any("voice_count" in e for e in r["errors"])


def test_legality_detects_time_overflow():
    m = _measure(1, [_note(60, onset=3.5, duration=2.0)])
    r = L.evaluate_legality(_score(m), expected_bars=1)
    assert r["passed"] is False
    assert any("time_capacity" in e for e in r["errors"])


def test_legality_empty_score():
    r = L.evaluate_legality(_score(), expected_bars=None)
    assert r["passed"] is False
    assert any("has_notes" in e for e in r["errors"])


def test_legality_warns_consecutive_empty_measures():
    ms = [_measure(i, []) for i in range(3)]
    r = L.evaluate_legality(_score(*ms), expected_bars=3)
    assert any("empty_measures" in w for w in r["warnings"])


def test_aggregate_legality():
    good = {"passed": True, "errors": [], "criteria": {"has_notes": True}}
    bad = {"passed": False, "errors": ["pitch_range: x"],
           "criteria": {"has_notes": True}}
    out = L.aggregate_legality([good, bad])
    assert out["available"] is True
    assert out["pass_rate"] == pytest.approx(0.5)
    assert out["criteria"]["has_notes"]["rate"] == 1.0
    assert out["failure_reasons"]["pitch_range"] == 1


# ── features / JS ───────────────────────────────────────────


def test_features_histograms_normalized():
    f = extract_piece_features(_four_bar_c_major())
    assert len(f["pitch_class_hist"]) == 12
    assert len(f["interval_hist"]) == 12
    assert len(f["duration_hist"]) == N_DURATION_BUCKETS
    assert sum(f["pitch_class_hist"]) == pytest.approx(1.0)
    assert f["density"] == pytest.approx(3.0)   # 每小节 3 个音


def test_js_divergence_bounds():
    a = [1, 0, 0, 0]
    b = [1, 0, 0, 0]
    assert js_divergence(a, b) == pytest.approx(0.0, abs=1e-9)
    assert js_divergence([1, 0], [0, 1]) == pytest.approx(1.0, abs=1e-6)
    mid = js_divergence([1, 1], [1, 0])
    assert 0.0 < mid < 1.0


def test_feature_matrix_shape():
    feats = [extract_piece_features(_four_bar_c_major()) for _ in range(3)]
    mat = feature_matrix(feats)
    assert len(mat) == 3
    assert all(len(row) == 12 + 12 + N_DURATION_BUCKETS + 3 for row in mat)


def test_aggregate_features_mean():
    f1 = extract_piece_features(_four_bar_c_major())
    f2 = extract_piece_features(_four_bar_c_major())
    agg = aggregate_features([f1, f2])
    assert agg["n"] == 2
    assert agg["density"] == pytest.approx(f1["density"])


# ── L3 theory ───────────────────────────────────────────────


def test_ending_cadence_pac():
    """属 → 主（三音齐全且最高音是主音）应判 PAC。"""
    # C 大调：G 大三和弦 → C 大三和弦（顶声部落 C）
    last2 = [
        _measure(1, [_note(43), _note(47), _note(55)], ts=(4, 4)),   # G2 B2 G3
        _measure(2, [_note(48), _note(52), _note(60)], ts=(4, 4)),   # C3 E3 C4
    ]
    # 每小节两个 sonority：先给一个属，再给主（同小节内）
    m1 = _measure(1, [_note(43, onset=0.0, duration=1.0),
                      _note(47, onset=0.0, duration=1.0),
                      _note(55, onset=0.0, duration=1.0)])
    m2 = _measure(2, [_note(48, onset=0.0, duration=1.0),
                      _note(52, onset=0.0, duration=1.0),
                      _note(60, onset=0.0, duration=1.0)])
    assert T.ending_cadence(_score(m1, m2)) in ("PAC", "IAC")


def test_ending_cadence_half_cadence():
    """结尾停在属和弦 → HC。"""
    m1 = _measure(1, [_note(48, onset=0.0, duration=1.0),
                      _note(52, onset=0.0, duration=1.0),
                      _note(55, onset=0.0, duration=1.0)])   # C 大三和弦
    m2 = _measure(2, [_note(43, onset=0.0, duration=1.0),
                      _note(47, onset=0.0, duration=1.0),
                      _note(55, onset=0.0, duration=1.0)])   # G 大三和弦
    assert T.ending_cadence(_score(m1, m2)) == "HC"


def test_theory_rules_structure():
    out = T.evaluate_theory_rules(_four_bar_c_major())
    assert "per_rule" in out
    for label in ("parallel_fifths", "parallel_octaves", "voice_distance",
                  "voice_crossing", "leading_tone"):
        assert label in out["per_rule"]
    assert "ending_cadence" in out


def test_aggregate_theory():
    results = [
        {"per_rule": {"parallel_fifths": 2}, "ending_cadence": "PAC"},
        {"per_rule": {"parallel_fifths": 0}, "ending_cadence": "None"},
    ]
    out = T.aggregate_theory(results, total_bars=64)
    assert out["parallel_fifths"]["count"] == 2
    assert out["parallel_fifths"]["per_100_bars"] == pytest.approx(2 * 100 / 64, abs=1e-3)
    assert out["ending_cadence"]["authentic_rate"] == pytest.approx(0.5)


# ── L4 continuation ─────────────────────────────────────────


def test_continuation_pair_matches_key_and_time_sig():
    seed = _four_bar_c_major()
    cont = _four_bar_c_major()
    out = C.evaluate_pair(seed, cont)
    assert out["key_match"] is True
    assert out["time_sig_match"] is True
    assert out["seed_vs_cont_js"] == pytest.approx(0.0, abs=1e-9)
    assert out["density_ratio"] == pytest.approx(1.0)


def test_continuation_key_mismatch_detected():
    seed = _four_bar_c_major()
    ms = []
    for i, chord in enumerate(([62, 66, 69], [67, 71, 74], [69, 73, 76], [62, 66, 69])):
        notes = [_note(p, onset=j * 1.0, duration=1.0) for j, p in enumerate(chord)]
        ms.append(_measure(i + 1, notes, key="D_major"))
    cont = _score(*ms)
    out = C.evaluate_pair(seed, cont)
    assert out["key_match"] is False


def test_continuation_motif_recurrence():
    """完全重复 seed 的续写：动机复现率应为 1。"""
    seed = _score(
        _measure(1, [_note(60), _note(62), _note(64), _note(65)]))
    ms = []
    for i, chord in enumerate([60, 62, 64, 65]):
        ms.append(_measure(i + 1, [_note(chord)]))
    cont = _score(*ms)
    out = C.evaluate_pair(seed, cont)
    assert out["motif_recurrence"] == pytest.approx(1.0)


def test_aggregate_continuation():
    pairs = [
        {"key_match": True, "time_sig_match": True, "seed_vs_cont_js": 0.1,
         "density_ratio": 1.0, "motif_recurrence": 0.2, "contour_recurrence": 0.3},
        {"key_match": False, "time_sig_match": False, "seed_vs_cont_js": 0.3,
         "density_ratio": None, "motif_recurrence": 0.0, "contour_recurrence": 0.1},
    ]
    out = C.aggregate_continuation(pairs)
    assert out["available"] is True
    assert out["n_pairs"] == 2
    assert out["key_match_rate"] == pytest.approx(0.5)
    assert out["seed_vs_cont_js"] == pytest.approx(0.2)
    assert out["seed_vs_cont_js_ci"]["n"] == 2
    assert out["density_ratio"]["n"] == 1


# ── AUC (numpy) ─────────────────────────────────────────────


def test_roc_auc_perfect_and_random():
    assert AUC.roc_auc([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1]) == pytest.approx(1.0)
    assert AUC.roc_auc([0.1, 0.9], [1, 0]) == pytest.approx(0.0)
    # 同分 → 0.5
    assert AUC.roc_auc([0.5, 0.5], [0, 1]) == pytest.approx(0.5)


def test_roc_auc_empty_class():
    assert AUC.roc_auc([0.1, 0.2], [1, 1]) is None


def test_cross_validated_auc_separable():
    """可分数据（生成一条线、真实另一条线）→ AUC 接近 1。"""
    pytest.importorskip("numpy")
    X = [[0.0, 0.0], [0.1, 0.1], [0.2, 0.0], [0.0, 0.2],
         [0.05, 0.05], [0.1, 0.0],
         [1.0, 1.0], [1.1, 1.1], [1.2, 1.0], [1.0, 1.2],
         [1.05, 1.05], [1.1, 1.0]]
    y = [0] * 6 + [1] * 6
    out = AUC.cross_validated_auc(X, y, n_folds=3)
    assert out["mean"] is not None
    assert out["mean"] > 0.8


def test_cross_validated_auc_small_sample():
    out = AUC.cross_validated_auc([[0.0], [1.0]], [0, 1])
    assert out["mean"] is None
    assert "样本不足" in out["reason"]


def test_indistinguishability():
    assert AUC.indistinguishability(0.5) == pytest.approx(1.0)
    assert AUC.indistinguishability(1.0) == pytest.approx(0.0)
    assert AUC.indistinguishability(0.0) == pytest.approx(0.0)
    assert AUC.indistinguishability(None) is None


# ── L2 distribution ─────────────────────────────────────────


def test_distribution_no_reference_is_unavailable():
    from chopinote_bench.metrics.distribution import evaluate_distribution

    out = evaluate_distribution([_four_bar_c_major()], None)
    assert out["available"] is False
    assert out["reason"] == "no_reference_corpus"


def test_distribution_identical_scores_low_js():
    from chopinote_bench.metrics.distribution import evaluate_distribution

    gen = [_four_bar_c_major() for _ in range(3)]
    ref = [_four_bar_c_major() for _ in range(3)]
    out = evaluate_distribution(gen, ref)
    assert out["available"] is True
    assert out["mean_js"] == pytest.approx(0.0, abs=1e-9)
    # 样本不足 → AUC 标 null 而不是伪造
    assert out["auc"] is None
    assert out["auc_reason"] and "样本不足" in out["auc_reason"]


def test_distribution_differs_high_js():
    from chopinote_bench.metrics.distribution import evaluate_distribution

    gen = [_four_bar_c_major() for _ in range(3)]
    ms = []
    for i in range(4):
        ms.append(_measure(i + 1, [_note(70, onset=0.0, duration=1.0),
                                   _note(71, onset=1.0, duration=1.0)]))
    ref = [_score(*ms) for _ in range(3)]
    out = evaluate_distribution(gen, ref)
    assert out["mean_js"] > 0.1

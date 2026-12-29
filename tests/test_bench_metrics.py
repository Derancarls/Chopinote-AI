"""Chopinote Bench — L1/L2/L3/L4 指标与特征（纯 Python；AUC 用 numpy）。"""

import pytest

from chopinote_bench.ir import Measure, Note, Score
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
    """v0.4.5: 声部上限 4→8，需要 9 条 (staff, voice) 线才越界。

    旧门槛 4：从 `converter` 的固定四声部 SATB 来。现在声部槽按源谱
    声部线分配（最多 8 条），bench 的 L1 判据同步放宽。
    """
    notes = [_note(60, voice=v, staff=s)
             for s in (1, 2, 3)
             for v in (1, 2, 3)]
    assert len(notes) == 9
    r = L.evaluate_legality(_score(_measure(1, notes)), expected_bars=1)
    assert r["passed"] is False
    assert any("voice_count" in e for e in r["errors"])


def test_legality_allows_eight_voices():
    """8 条声部线恰好在上限内（不越界）。"""
    notes = [_note(60, voice=v, staff=s)
             for s in (1, 2)
             for v in (1, 2, 3, 4)]
    r = L.evaluate_legality(_score(_measure(1, notes)), expected_bars=1)
    assert not any("voice_count" in e for e in r["errors"])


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
    """W3.2: 特征向量追加了 5 个顺序敏感标量（3 → 8 个标量）。"""
    from chopinote_bench.features import SCALAR_KEYS
    feats = [extract_piece_features(_four_bar_c_major()) for _ in range(3)]
    mat = feature_matrix(feats)
    assert len(mat) == 3
    assert all(len(row) == 12 + 12 + N_DURATION_BUCKETS + len(SCALAR_KEYS)
               for row in mat)
    # 顺序敏感特征必须真实存在且非退化
    from chopinote_bench.features import extract_piece_features as epf
    f = epf(_four_bar_c_major())
    for k in ('interval_abs_mean', 'interval_direction_balance',
              'ioi_mean', 'ioi_std', 'voices_per_bar'):
        assert k in f, f'缺顺序敏感特征 {k}'
    assert f['interval_abs_mean'] > 0, '音程均值应 > 0（有相邻音符）'
    assert 0.0 <= f['interval_direction_balance'] <= 1.0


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


def _rule_status(label, status, violations):
    return {"rule": T.RULE_FUNCTIONS[label], "status": status,
            "violations": violations}


def test_aggregate_theory():
    def _result(pf):
        return {
            "per_rule": {"parallel_fifths": pf},
            "rule_status": {"parallel_fifths": _rule_status(
                "parallel_fifths", "ok", pf)},
            "ending_cadence": "PAC" if pf else "None",
        }

    results = [_result(2), _result(0)]
    out = T.aggregate_theory(results, total_bars=64)
    assert out["parallel_fifths"]["count"] == 2
    assert out["parallel_fifths"]["per_100_bars"] == pytest.approx(2 * 100 / 64, abs=1e-3)
    assert out["ending_cadence"]["authentic_rate"] == pytest.approx(0.5)


def test_aggregate_theory_missing_rule_status_is_not_zero():
    """没有 rule_status 的结果不能被当作零违规：计数为 None、状态 incomplete。"""
    results = [
        {"per_rule": {"parallel_fifths": 2}, "ending_cadence": "PAC"},
        {"per_rule": {"parallel_fifths": 0}, "ending_cadence": "None"},
    ]
    out = T.aggregate_theory(results, total_bars=64)
    assert out["parallel_fifths"]["count"] is None
    assert out["status"] == "incomplete"
    assert "parallel_fifths" in out["rule_integrity"]["failed_rules"]


# ── L3 rule isolation / integrity (mock rules) ──────────────


def _fake_rule(name, result):
    """构造一个名为 ``name`` 的 mock 规则；``result`` 为异常实例则抛出。"""
    if isinstance(result, BaseException):
        def rule(_score):
            raise result
    else:
        def rule(_score):
            return list(result)
    rule.__name__ = name
    return rule


def _patch_score_rules(monkeypatch, rules):
    from chopinote_bench import theory_rules

    monkeypatch.setattr(theory_rules, "SCORE_RULES", rules)


def _v(rule_name):
    from chopinote_bench.theory_rules import Violation

    return Violation(rule_name, 1, 1, "warning", "mock")


def test_theory_rules_all_ok_complete():
    out = T.evaluate_theory_rules(_four_bar_c_major())
    assert out["status"] == "complete"
    assert out["complete"] is True
    integrity = out["rule_integrity"]
    assert integrity["rules_total"] == 5
    assert integrity["rules_ok"] == 5
    assert integrity["rules_failed"] == 0
    assert integrity["rule_coverage"] == 1.0
    assert integrity["failed_rules"] == []
    for label, rs in out["rule_status"].items():
        assert rs["status"] == "ok", label
        assert isinstance(rs["violations"], int)


def test_theory_rules_single_rule_exception_isolated(monkeypatch):
    """单条规则抛异常：标记该规则失败，其余规则照常执行并保留结果。"""
    from chopinote_bench import theory_rules as TR

    calls = []

    def ok_rule(score):
        calls.append("ok")
        return [_v("voice_crossing")]

    ok_rule.__name__ = "check_voice_crossing_score"

    rules = [
        _fake_rule("check_parallel_fifths_score", RuntimeError("boom")),
        _fake_rule("check_parallel_octaves_score", [_v("parallel_octave")]),
        ok_rule,
    ]
    _patch_score_rules(monkeypatch, rules)

    out = T.evaluate_theory_rules(_four_bar_c_major())

    assert calls == ["ok"], "其他规则必须继续执行"
    assert out["rule_status"]["parallel_fifths"]["status"] == "error"
    assert out["rule_status"]["parallel_fifths"]["error_type"] == "RuntimeError"
    assert "boom" in out["rule_status"]["parallel_fifths"]["error"]
    assert out["rule_status"]["parallel_fifths"]["violations"] is None
    assert out["per_rule"]["parallel_fifths"] is None

    # 成功计算的规则结果保留
    assert out["per_rule"]["parallel_octaves"] == 1
    assert out["rule_status"]["parallel_octaves"]["status"] == "ok"
    assert out["per_rule"]["voice_crossing"] == 1

    # 未出现在 SCORE_RULES 里的期望规则 = 未执行（不是零违规）
    assert out["rule_status"]["voice_distance"]["status"] == "unavailable"
    assert out["rule_status"]["leading_tone"]["status"] == "unavailable"
    assert out["per_rule"]["voice_distance"] is None
    assert out["per_rule"]["leading_tone"] is None


def test_theory_rules_partial_failures_aggregate_coverage(monkeypatch):
    """多条规则中部分失败：覆盖率 = 成功规则数 / 总规则数。"""
    rules = [
        _fake_rule("check_parallel_fifths_score", RuntimeError("boom")),
        _fake_rule("check_parallel_octaves_score", ValueError("bad")),
        _fake_rule("check_voice_distance_score", []),
        _fake_rule("check_voice_crossing_score", [_v("voice_crossing")]),
        _fake_rule("check_leading_tone_score", []),
    ]
    _patch_score_rules(monkeypatch, rules)

    r1 = T.evaluate_theory_rules(_four_bar_c_major())
    r2 = T.evaluate_theory_rules(_four_bar_c_major())
    out = T.aggregate_theory([r1, r2], total_bars=32)

    assert out["status"] == "incomplete"
    assert out["complete"] is False
    integrity = out["rule_integrity"]
    assert integrity["rules_total"] == 5
    assert integrity["rules_ok"] == 3
    assert integrity["rules_failed"] == 2
    assert integrity["rule_coverage"] == pytest.approx(3 / 5)
    assert set(integrity["failed_rules"]) == {"parallel_fifths", "parallel_octaves"}

    # 失败规则不能报成 0 违规
    assert out["parallel_fifths"]["count"] is None
    assert out["parallel_fifths"]["per_100_bars"] is None
    assert out["parallel_fifths"]["status"] == "error"
    assert out["parallel_fifths"]["samples_failed"] == 2
    assert out["parallel_octaves"]["count"] is None
    # 错误类型/摘要保留
    errs = out["parallel_fifths"]["errors"]
    assert errs and errs[0]["error_type"] == "RuntimeError"

    # 成功规则照常计数
    assert out["voice_crossing"]["status"] == "ok"
    assert out["voice_crossing"]["count"] == 2
    assert out["voice_crossing"]["per_100_bars"] == pytest.approx(2 * 100 / 32)


def test_theory_rules_missing_rule_counts_as_not_run(monkeypatch):
    """SCORE_RULES 缺了某条规则 → 该规则 unavailable，不是零违规。"""
    rules = [
        _fake_rule("check_parallel_fifths_score", []),
        _fake_rule("check_parallel_octaves_score", []),
        _fake_rule("check_voice_distance_score", []),
        _fake_rule("check_voice_crossing_score", []),
    ]
    _patch_score_rules(monkeypatch, rules)

    out = T.evaluate_theory_rules(_four_bar_c_major())
    assert out["rule_status"]["leading_tone"]["status"] == "unavailable"
    assert out["per_rule"]["leading_tone"] is None
    assert out["status"] == "incomplete"
    assert out["rule_integrity"]["rules_ok"] == 4
    assert out["rule_integrity"]["failed_rules"] == ["leading_tone"]


def test_theory_rules_one_sample_failure_makes_rule_partial(monkeypatch):
    """同一规则在部分样本上失败：状态 partial，计数为 None（不混入部分计数）。"""
    def flaky(_score):
        raise RuntimeError("boom")

    flaky.__name__ = "check_parallel_fifths_score"
    rules = [
        flaky,
        _fake_rule("check_parallel_octaves_score", []),
        _fake_rule("check_voice_distance_score", []),
        _fake_rule("check_voice_crossing_score", []),
        _fake_rule("check_leading_tone_score", []),
    ]
    _patch_score_rules(monkeypatch, rules)

    r_err = T.evaluate_theory_rules(_four_bar_c_major())
    # 另一条样本上该规则成功（与真实结构一致），与失败样本一起聚合
    r_ok = dict(r_err)
    r_ok["rule_status"] = dict(r_err["rule_status"])
    r_ok["rule_status"]["parallel_fifths"] = {
        "rule": "check_parallel_fifths_score", "status": "ok",
        "violations": 3,
    }

    out = T.aggregate_theory([r_err, r_ok], total_bars=16)
    entry = out["parallel_fifths"]
    assert entry["status"] == "partial"
    assert entry["count"] is None
    assert entry["violations_observed"] == 3
    assert entry["samples_evaluated"] == 1
    assert entry["samples_failed"] == 1
    assert out["status"] == "incomplete"
    assert "parallel_fifths" in out["rule_integrity"]["failed_rules"]


def test_theory_rule_failure_marks_l3_incomplete_in_report():
    """L3 不完整状态进入 report dict 与 Markdown 渲染。"""
    from chopinote_bench import report as R

    results = [
        {
            "per_rule": {"parallel_fifths": None},
            "rule_status": {
                "parallel_fifths": {
                    "rule": "check_parallel_fifths_score",
                    "status": "error",
                    "error_type": "RuntimeError",
                    "error": "boom",
                    "violations": None,
                },
                "parallel_octaves": {
                    "rule": "check_parallel_octaves_score",
                    "status": "ok", "violations": 0},
                "voice_distance": {
                    "rule": "check_voice_distance_score",
                    "status": "ok", "violations": 0},
                "voice_crossing": {
                    "rule": "check_voice_crossing_score",
                    "status": "ok", "violations": 0},
                "leading_tone": {
                    "rule": "check_leading_tone_score",
                    "status": "ok", "violations": 0},
            },
            "ending_cadence": "PAC",
        },
    ]
    l3 = T.aggregate_theory(results, total_bars=4)
    assert l3["status"] == "incomplete"
    assert l3["rule_integrity"]["rules_ok"] == 4
    assert l3["rule_integrity"]["rule_coverage"] == pytest.approx(4 / 5)

    rep = R.make_report(meta={}, counts={}, L1={}, L2={}, L3=l3,
                        L4={}, L5={})
    md = R.render_markdown(rep)
    assert "L3 数据不完整" in md
    assert "parallel_fifths" in md
    assert "RuntimeError" in md
    assert "| parallel_fifths | error |" in md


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

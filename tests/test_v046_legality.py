"""v0.4.6 — L1 legality 内容完整性判据测试（纯 Python）。

覆盖新增的三类独立判据：
- ``note_density``（有效音符密度，阈值 MIN_NOTE_DENSITY）
- ``valid_bar_ratio``（有效小节比例，阈值 MIN_VALID_BAR_RATIO）
- ``empty_span``（异常长空白区间，warning >= 2，硬失败 >= MAX_EMPTY_SPAN_BARS）

同时回归：
- 旧 ``has_notes`` 仅检查「是否有任何音符」，与内容完整性判据互相独立；
- 空作品 / 单音符长作品 / 极低密度 / 大量空小节 会被拦截；
- 正常稀疏音乐（大量休止）与正常高密度音乐 必须通过；
- aggregate_legality 汇总新判据与失败原因。
"""

from __future__ import annotations

import pytest

from chopinote_bench.ir import Measure, Note, Score
from chopinote_bench.metrics import legality as L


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


def _full_bar(number, pitches=(60,), ts=(4, 4)):
    """一个小节，每拍一个音（或和弦）。"""
    notes = []
    for beat in range(4):
        for p in pitches:
            notes.append(_note(p, onset=beat * 1.0, duration=1.0))
    return _measure(number, notes, ts=ts)


# ── 阈值常量存在且可被引用 ───────────────────────────────────


def test_threshold_constants_exposed():
    assert 0 < L.MIN_NOTE_DENSITY < 1
    assert 0 < L.MIN_VALID_BAR_RATIO < 1
    assert L.MAX_EMPTY_SPAN_WARN_BARS >= 2
    assert L.MAX_EMPTY_SPAN_BARS > L.MAX_EMPTY_SPAN_WARN_BARS


# ── 空作品 / 单音符 / 极低密度 / 大量空小节 ──────────────────


def test_empty_score_fails_has_notes_and_content():
    r = L.evaluate_legality(_score(*[_measure(i, []) for i in range(1, 5)]),
                            expected_bars=4)
    assert r["passed"] is False
    assert r["criteria"]["has_notes"] is False
    assert r["criteria"]["valid_bar_ratio"] is False
    assert r["criteria"]["note_density"] is False
    assert any("has_notes" in e for e in r["errors"])
    assert any("note_density" in e for e in r["errors"])
    assert any("valid_bar_ratio" in e for e in r["errors"])


def test_single_note_in_long_score_fails_content_criteria():
    """32 小节作品只有 1 个音符：has_notes 仍为 True（存在性），但内容完整性失败。"""
    measures = [_full_bar(i) for i in range(1, 33)]
    measures[0] = _measure(1, [_note(60, onset=0.0, duration=1.0)])
    for i in range(1, 32):
        measures[i] = _measure(i + 1, [])
    r = L.evaluate_legality(_score(*measures), expected_bars=32)
    assert r["criteria"]["has_notes"] is True, "has_notes 只检查存在性"
    assert r["criteria"]["note_density"] is False
    assert r["criteria"]["valid_bar_ratio"] is False
    assert r["passed"] is False
    assert r["n_notes"] == 1
    assert r["valid_bars"] == 1
    assert r["valid_bar_ratio"] == pytest.approx(1 / 32, abs=1e-6)
    assert any("note_density" in e for e in r["errors"])
    assert any("valid_bar_ratio" in e for e in r["errors"])


def test_extremely_low_density_fails_density():
    """每 2 小节只有 1 个 4 拍长音：密度 4 音符 / 32 拍 = 0.125 < 0.15。

    单小节一个 4 拍长音的 4 小节作品密度是 0.25（每小节 1 个音 / 4 拍），
    高于阈值 → 属于「合理的稀疏」，不应被密度判据拒绝。
    """
    measures = []
    for i in range(1, 9):
        measures.append(_measure(i, []))
        if i % 2 == 1:
            measures[-1] = _measure(i, [_note(60, onset=0.0, duration=4.0)])
    r = L.evaluate_legality(_score(*measures), expected_bars=8)
    assert r["criteria"]["has_notes"] is True
    assert r["criteria"]["valid_bar_ratio"] is True  # 4/8 = 0.5
    assert r["criteria"]["note_density"] is False
    assert r["note_density"] == pytest.approx(0.125)
    assert r["passed"] is False
    assert any("note_density" in e for e in r["errors"])


def test_one_note_per_bar_whole_note_passes_density():
    """每小节 1 个 4 拍长音 → 密度 0.25 ≥ 0.15，属于可接受的稀疏。"""
    measures = [_measure(i, [_note(60, onset=0.0, duration=4.0)])
                for i in range(1, 5)]
    r = L.evaluate_legality(_score(*measures), expected_bars=4)
    assert r["criteria"]["note_density"] is True
    assert r["passed"] is True, r["errors"]


def test_many_empty_bars_hard_fail_span():
    """连续 16 个空小节 → empty_span 硬失败（同时 valid_bar_ratio / density 失败）。"""
    measures = [_full_bar(1)]
    measures += [_measure(i, []) for i in range(2, 2 + L.MAX_EMPTY_SPAN_BARS)]
    r = L.evaluate_legality(_score(*measures),
                            expected_bars=1 + L.MAX_EMPTY_SPAN_BARS)
    assert r["criteria"]["empty_span"] is False
    assert any("empty_span" in e for e in r["errors"])
    assert r["passed"] is False


def test_short_empty_gap_only_warns_not_fails():
    """连续 3 个空小节（< 16）只是 warning，不单独导致失败。"""
    measures = ([_full_bar(i) for i in range(1, 9)]
                + [_measure(i, []) for i in range(9, 12)]
                + [_full_bar(i) for i in range(12, 25)])
    r = L.evaluate_legality(_score(*measures), expected_bars=24)
    assert r["criteria"]["empty_span"] is True
    assert not any("empty_span" in e for e in r["errors"])
    assert any("empty_measures" in w for w in r["warnings"])
    # 21/24 = 0.875 >= 0.25；密度 84 / 96 = 0.875
    assert r["valid_bar_ratio"] == pytest.approx(21 / 24)
    assert r["note_density"] == pytest.approx(84 / 96)
    assert r["passed"] is True, r["errors"]


# ── 合理音乐必须通过 ──────────────────────────────────────────


def test_normal_sparse_music_with_many_rests_passes():
    """6/8 慢板：12 小节里 5 小节完全空白（42% 空），有音符小节每小节 2 个音。
    有效小节比例 7/12 ≈ 0.58 ≥ 0.25；密度 14 / (12*3) ≈ 0.39 ≥ 0.15 → 通过。
    """
    measures = []
    for i in range(1, 13):
        if i in (3, 5, 7, 9, 11):
            measures.append(_measure(i, [], ts=(6, 8)))
        else:
            measures.append(_measure(
                i, [_note(60, 0.0, 1.5), _note(64, 1.5, 1.5)], ts=(6, 8)))
    r = L.evaluate_legality(_score(*measures), expected_bars=12)
    assert r["passed"] is True, r["errors"]
    assert r["criteria"]["has_notes"] is True
    assert r["criteria"]["note_density"] is True
    assert r["criteria"]["valid_bar_ratio"] is True
    # 空小节 < 2 连续？这里有 4 处单小节空 → 无 empty_measures warning
    assert r["n_notes"] == 14


def test_normal_high_density_music_passes():
    measures = [_full_bar(i, pitches=(60, 64, 67)) for i in range(1, 5)]
    r = L.evaluate_legality(_score(*measures), expected_bars=4)
    assert r["passed"] is True, r["errors"]
    assert r["note_density"] == pytest.approx(3.0)
    assert r["valid_bar_ratio"] == pytest.approx(1.0)
    assert r["criteria"]["empty_span"] is True


def test_has_notes_independent_from_content_completeness():
    """有音符但内容不完整 → has_notes True，内容判据 False；反之亦然。"""
    # 有 1 个音符但内容严重不足
    sparse = _score(*([_measure(1, [_note(60)])]
                      + [_measure(i, []) for i in range(2, 9)]))
    r = L.evaluate_legality(sparse, expected_bars=8)
    assert r["criteria"]["has_notes"] is True
    assert r["criteria"]["valid_bar_ratio"] is False
    assert r["criteria"]["note_density"] is False
    # 没有音符时内容判据也必须 False
    empty = L.evaluate_legality(_score(_measure(1, [])), expected_bars=1)
    assert empty["criteria"]["has_notes"] is False
    assert empty["criteria"]["note_density"] is False
    assert empty["criteria"]["valid_bar_ratio"] is False


def test_all_criteria_evaluated_without_short_circuit():
    """多个问题同时存在时，所有错误都报告（不短路）。"""
    measures = [_measure(1, [_note(10, onset=0.0, duration=1.0)])]  # 超音域
    measures += [_measure(i, []) for i in range(2, 33)]
    r = L.evaluate_legality(_score(*measures), expected_bars=32)
    names = {e.split(":", 1)[0] for e in r["errors"]}
    assert "bars_exact" not in names
    assert "pitch_range" in names
    assert "valid_bar_ratio" in names
    assert "note_density" in names
    assert "empty_span" in names


def test_empty_span_boundary_exactly_threshold_fails():
    measures = ([_full_bar(i) for i in range(1, 9)]
                + [_measure(i, [])
                   for i in range(9, 9 + L.MAX_EMPTY_SPAN_BARS)]
                + [_full_bar(i) for i in range(
                    9 + L.MAX_EMPTY_SPAN_BARS,
                    9 + L.MAX_EMPTY_SPAN_BARS + 8)])
    r = L.evaluate_legality(_score(*measures))
    assert r["criteria"]["empty_span"] is False
    # 少一个空小节则不为硬失败
    measures2 = ([_full_bar(i) for i in range(1, 9)]
                 + [_measure(i, [])
                    for i in range(9, 9 + L.MAX_EMPTY_SPAN_BARS - 1)]
                 + [_full_bar(i) for i in range(
                     9 + L.MAX_EMPTY_SPAN_BARS - 1,
                     9 + L.MAX_EMPTY_SPAN_BARS + 7)])
    r2 = L.evaluate_legality(_score(*measures2))
    assert r2["criteria"]["empty_span"] is True


# ── aggregate_legality ───────────────────────────────────────


def test_aggregate_legality_includes_new_criteria():
    good = L.evaluate_legality(
        _score(*[_full_bar(i) for i in range(1, 5)]), expected_bars=4)
    bad = L.evaluate_legality(
        _score(*([_measure(1, [_note(60)])]
                 + [_measure(i, []) for i in range(2, 5)])),
        expected_bars=4)
    out = L.aggregate_legality([good, bad])
    assert out["available"] is True
    for name in ("has_notes", "note_density", "valid_bar_ratio", "empty_span"):
        assert name in out["criteria"], name
    assert out["criteria"]["note_density"]["count"] == 1
    # bad: 1/4 小节有音 = 0.25 ≥ 0.25 → 恰好在阈值上，通过；good 也通过
    assert out["criteria"]["valid_bar_ratio"]["count"] == 2
    assert out["criteria"]["has_notes"]["count"] == 2
    assert out["failure_reasons"]["note_density"] == 1
    assert "valid_bar_ratio" not in out["failure_reasons"]
    # 逐样本观测均值（不是总分）
    assert out["mean_note_density"] > 0
    assert out["mean_valid_bar_ratio"] > 0
    assert out["note_density_threshold"] == L.MIN_NOTE_DENSITY

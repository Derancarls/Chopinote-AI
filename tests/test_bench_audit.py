"""Chopinote Bench — 审计：符号指纹原创性报告（v1.1）。"""

import pytest

from chopinote_bench.audit import (
    _longest_match_chain,
    score_fingerprints,
)
from chopinote_bench.ir import Measure, Note, Score
from chopinote_bench.metrics.motif_metrics import voice_sequences  # noqa: F401


def _note(p, o=0.0, d=1.0):
    return Note(pitch=p, onset=o, duration=d, duration_ticks=int(d * 480),
                velocity=64, voice=1, staff=1, is_rest=False,
                is_tie_start=False, is_tie_stop=False)


def _bar(n, pitches):
    return Measure(number=n, time_signature=(4, 4), key_signature="C_major",
                   key_fifths=0, mode="major",
                   notes=[_note(p, i * 1.0) for i, p in enumerate(pitches)])


def _score(*measures):
    return Score(measures=list(measures))


def test_score_fingerprints_identical_scores_match():
    a = _score(_bar(1, [60, 62, 64, 65, 67]))
    b = _score(_bar(1, [60, 62, 64, 65, 67]))
    fa = score_fingerprints(a, window_notes=5)
    fb = score_fingerprints(b, window_notes=5)
    assert set(fa) == set(fb)
    assert len(fa) >= 1


def test_score_fingerprints_transposed_scores_match():
    """移调后 fingerprint 相同（signed intervals 移调不变）。"""
    a = _score(_bar(1, [60, 62, 64, 65, 67]))
    b = _score(_bar(1, [72, 74, 76, 77, 79]))   # +12
    fa = set(score_fingerprints(a, window_notes=5))
    fb = set(score_fingerprints(b, window_notes=5))
    assert fa == fb


def test_score_fingerprints_different_melodies_mostly_differ():
    a = _score(_bar(1, [60, 62, 64, 65, 67]))
    b = _score(_bar(1, [60, 61, 63, 66, 70]))
    fa = set(score_fingerprints(a, window_notes=5))
    fb = set(score_fingerprints(b, window_notes=5))
    assert fa != fb


def test_longest_match_chain_identical():
    """与语料完全相同的 5 音旋律 → 最长匹配 = 5 音。"""
    a = _score(_bar(1, [60, 62, 64, 65, 67]))
    fps = set(score_fingerprints(a, window_notes=5))
    # 单窗口 5 音 → 最长链 = 5
    longest = _longest_match_chain(a, fps, window_notes=5)
    assert longest == 5


def test_longest_match_chain_no_match():
    a = _score(_bar(1, [60, 62, 64, 65, 67]))
    b = _score(_bar(1, [60, 61, 63, 66, 70]))
    fps = set(score_fingerprints(b, window_notes=5))
    longest = _longest_match_chain(a, fps, window_notes=5)
    assert longest is None


def test_longest_match_chain_longer_melody():
    """8 音旋律全与语料相同 → 连续匹配窗口链 → 覆盖 8 音。"""
    m = _score(_bar(1, [60, 62, 64, 65]),
               _bar(2, [67, 69, 71, 72]))
    # 构造相同语料指纹
    fps = set(score_fingerprints(m, window_notes=5))
    longest = _longest_match_chain(m, fps, window_notes=5)
    assert longest == 8   # 8 音连续

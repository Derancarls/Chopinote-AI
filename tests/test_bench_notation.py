"""Chopinote Bench — ABC 记谱输出（给 LLM 裁判的输入）。"""

import pytest

from chopinote_abc.parser import Measure, Note, Score
from chopinote_bench.notation import (
    midi_to_abc_pitch,
    score_to_abc,
    score_to_summary,
)


def _note(pitch, onset=0.0, duration=1.0, voice=1, staff=1):
    return Note(pitch=pitch, onset=onset, duration=duration,
                duration_ticks=int(duration * 480), velocity=64,
                voice=voice, staff=staff, is_rest=False,
                is_tie_start=False, is_tie_stop=False)


def _measure(number, notes, ts=(4, 4), key="C_major", mode="major"):
    m = Measure(number=number, time_signature=ts, key_signature=key,
                key_fifths=0, mode=mode)
    m.notes = notes
    return m


def _score(*measures):
    return Score(measures=list(measures))


# ── 八度映射 ─────────────────────────────────────────────────


def test_midi_to_abc_pitch_octaves():
    # C4 = C（大写无后缀）; C5 = c; C3 = C,; C6 = c'
    assert midi_to_abc_pitch(60) == "C"
    assert midi_to_abc_pitch(72) == "c"
    assert midi_to_abc_pitch(48) == "C,"
    assert midi_to_abc_pitch(84) == "c'"


def test_midi_to_abc_pitch_accidentals():
    assert midi_to_abc_pitch(61) == "^C"      # C#4
    assert midi_to_abc_pitch(63) == "_E"      # Eb4
    assert midi_to_abc_pitch(66) == "^F"      # F#4
    assert midi_to_abc_pitch(70) == "_B"      # Bb4


def test_midi_to_abc_pitch_low_octaves():
    assert midi_to_abc_pitch(36) == "C,,"     # C2
    assert midi_to_abc_pitch(24) == "C,,,"    # C1


# ── ABC 文档结构 ─────────────────────────────────────────────


def test_score_to_abc_headers():
    s = _score(_measure(1, [_note(60), _note(64), _note(67)]))
    abc = score_to_abc(s)
    assert abc.startswith("X:1")
    assert "T:" in abc
    assert "M:4/4" in abc
    assert "K:C" in abc
    assert "L:1/16" in abc
    assert abc.rstrip().endswith("|]")


def test_score_to_abc_minor_key():
    s = _score(_measure(1, [_note(69)], key="A_minor", mode="minor"))
    abc = score_to_abc(s)
    assert "K:Am" in abc


def test_score_to_abc_bar_lines():
    s = _score(
        _measure(1, [_note(60), _note(62)]),
        _measure(2, [_note(64), _note(65)]),
    )
    abc = score_to_abc(s)
    assert abc.count("|") >= 2
    assert "C" in abc and "D" in abc


def test_score_to_abc_rests_for_gaps():
    # onset 0 与 onset 2（中间空 2 个 quarter = 8 个十六分）
    s = _score(_measure(1, [_note(60, 0.0, 1.0), _note(64, 2.0, 1.0)]))
    abc = score_to_abc(s)
    assert "z" in abc


def test_score_to_abc_quantizes_durations():
    # duration 0.25 → 1 个十六分单位（不写数字）
    s = _score(_measure(1, [_note(60, 0.0, 0.25), _note(62, 0.25, 0.25)]))
    abc = score_to_abc(s)
    assert "C D" in abc or "CD" in abc.replace(" ", "")


def test_score_to_abc_multi_voice():
    m = _measure(1, [_note(60, 0.0, 1.0, voice=1, staff=1),
                     _note(48, 0.0, 1.0, voice=1, staff=2)])
    abc = score_to_abc(_score(m))
    assert "V:1" in abc and "V:2" in abc


def test_score_to_abc_empty_measure_is_whole_rest():
    s = _score(_measure(1, []))
    abc = score_to_abc(s)
    assert "Z" in abc or "z" in abc


def test_score_to_abc_max_bars():
    s = _score(*[_measure(i + 1, [_note(60 + i)]) for i in range(8)])
    abc = score_to_abc(s, max_bars=2)
    assert abc.count("|") <= 4


def test_score_to_abc_empty_score():
    abc = score_to_abc(_score())
    assert abc.startswith("X:1")


# ── summary 兜底 ─────────────────────────────────────────────


def test_score_to_summary_contains_facts():
    s = _score(_measure(1, [_note(60), _note(64), _note(67)]))
    txt = score_to_summary(s)
    assert "bars=" in txt and "key=" in txt and "notes=" in txt
    assert "pitch_range=" in txt


def test_score_to_summary_empty():
    assert score_to_summary(_score()) == "empty score"

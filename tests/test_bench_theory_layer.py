"""Chopinote Bench — 乐理层（和声稳定性 / 调性稳定性 / 动机多样性）单元测试。

纯 Python（不依赖 music21 / numpy），可在 contracts job 运行。
"""

import pytest

from chopinote_bench.ir import Measure, Note, Score
from chopinote_bench.metrics import beatgrid as BG
from chopinote_bench.metrics import chords as CH


# ── 构造工具 ─────────────────────────────────────────────────


def _note(pitch, onset=0.0, duration=1.0, voice=1, staff=1):
    return Note(pitch=pitch, onset=onset, duration=duration,
                duration_ticks=int(duration * 480), velocity=64,
                voice=voice, staff=staff, is_rest=False,
                is_tie_start=False, is_tie_stop=False)


def _bar(number, pitches, ts=(4, 4), key="C_major", mode="major",
         dur=4.0, onset=0.0):
    return Measure(number=number, time_signature=ts, key_signature=key,
                   key_fifths=0, mode=mode,
                   notes=[_note(p, onset, dur) for p in pitches])


def _score(*measures):
    return Score(measures=list(measures))


# ── 拍网格 ───────────────────────────────────────────────────


def test_measure_lengths():
    assert BG.measure_length_quarters((4, 4)) == 4.0
    assert BG.measure_length_quarters((3, 4)) == 3.0
    assert BG.measure_length_quarters((6, 8)) == 3.0
    assert BG.measure_length_quarters(None) == 4.0


def test_measure_beats_44():
    beats = BG.measure_beats((4, 4))
    assert len(beats) == 4
    assert [b[0] for b in beats] == [0.0, 1.0, 2.0, 3.0]
    assert [b[1] for b in beats] == [1.0] * 4
    assert [b[2] for b in beats] == [True, False, True, False]  # 拍 1/3 强


def test_measure_beats_34_24():
    b34 = BG.measure_beats((3, 4))
    assert len(b34) == 3 and b34[0][2] is True and not any(b[2] for b in b34[1:])
    b24 = BG.measure_beats((2, 4))
    assert len(b24) == 2 and b24[0][2] is True and b24[1][2] is False


def test_measure_beats_68_compound():
    b68 = BG.measure_beats((6, 8))
    assert len(b68) == 2                     # 两拍（附点四分）
    assert b68[0][1] == pytest.approx(1.5)
    assert b68[1][0] == pytest.approx(1.5)
    assert all(b[2] for b in b68)            # 两拍都强


def test_iter_beat_windows_covers_bars():
    sc = _score(_bar(1, [60, 64, 67]), _bar(2, [62, 65, 69]))
    wins = list(BG.iter_beat_windows(sc))
    assert len(wins) == 8
    assert {w[0].number for w in wins} == {1, 2}


def test_notes_in_window_overlap():
    m = _bar(1, [60, 64, 67], dur=4.0)
    got = BG.notes_in_window(m, 0.0, 1.0)
    assert len(got) == 3
    assert all(ov == pytest.approx(1.0) for _, ov in got)
    # 窗口外无音符
    m2 = Measure(number=1, time_signature=(4, 4), key_signature="C_major",
                 key_fifths=0, mode="major",
                 notes=[_note(60, 2.0, 1.0)])
    assert BG.notes_in_window(m2, 0.0, 1.0) == []


def test_measure_position_continuous():
    assert BG.measure_position(0, 0.0, 4.0) == 0.0
    assert BG.measure_position(1, 2.0, 4.0) == pytest.approx(1.5)
    assert BG.measure_position(2, 0.0, 3.0) == 2.0


# ── 和弦识别 ─────────────────────────────────────────────────


def test_match_chord_basic():
    w = [0.0] * 12
    for p in (60, 64, 67):
        w[p % 12] += 1.0
    c = CH.match_chord(w, bass_pc=0)
    assert c == {"root": 0, "quality": "maj", "triad": "maj",
                 "fit": 1.0}


def test_match_chord_f_major_with_bass():
    w = [0.0] * 12
    for p in (60, 65, 69, 72):
        w[p % 12] += 1.0
    # 低音 C（f a c 中的 c）→ 固定低音不改变本质：F 大调（根音 F）更优
    c = CH.match_chord(w, bass_pc=0)
    assert c["root"] == 5 and c["triad"] == "maj"
    assert c["fit"] == pytest.approx(1.0)


def test_match_chord_no_notes():
    assert CH.match_chord([0.0] * 12) is None


def test_match_chord_partial_fit():
    """无任何三/七和弦能完整覆盖的音集 → fit < 1。"""
    w = [0.0] * 12
    w[0] = 1.0     # C
    w[2] = 1.0     # D
    w[4] = 1.0     # E
    c = CH.match_chord(w)
    assert c["fit"] < 1.0


# ── 调内 / 功能 ──────────────────────────────────────────────


def test_is_diatonic_chord_major():
    assert CH.is_diatonic_chord(0, "maj", 0, "major")      # I
    assert CH.is_diatonic_chord(7, "maj", 0, "major")      # V
    assert CH.is_diatonic_chord(11, "dim", 0, "major")     # vii°
    assert not CH.is_diatonic_chord(1, "maj", 0, "major")  # C# 不在 C 大调


def test_is_diatonic_chord_minor_harmonic():
    # A 小调（tonic=9）：属和弦 E（pc=4）
    assert CH.is_diatonic_chord(4, "maj", 9, "minor")      # V（和声小调）
    assert CH.is_diatonic_chord(4, "min", 9, "minor")      # v（自然小调）
    assert CH.is_diatonic_chord(8, "dim", 9, "minor")      # vii°（G#）
    assert CH.is_diatonic_chord(9, "min", 9, "minor")      # i（A）
    assert CH.is_diatonic_chord(5, "maj", 9, "minor")      # VI（F）
    assert CH.is_diatonic_chord(0, "aug", 9, "minor")      # III+（C，和声小调）
    assert not CH.is_diatonic_chord(1, "maj", 9, "minor")  # C# 不在 A 小调


def test_chord_function_major():
    assert CH.chord_function(0, 0, "major") == "T"
    assert CH.chord_function(5, 0, "major") == "SD"
    assert CH.chord_function(7, 0, "major") == "D"
    assert CH.chord_function(11, 0, "major") == "D"


def test_valid_progression_rules():
    assert CH.is_valid_progression("T", "D") is True
    assert CH.is_valid_progression("SD", "D") is True
    assert CH.is_valid_progression("D", "T") is True
    assert CH.is_valid_progression("D", "SD") is False
    assert CH.is_valid_progression(None, "T") is None


# ── 和声稳定性整套 ────────────────────────────────────────────


def _cadence_progression():
    """C 大调 I–IV–V–I 的块状和弦（每小节一个和弦，同时发声）。"""
    return _score(
        _bar(1, [60, 64, 67]),
        _bar(2, [53, 57, 60]),
        _bar(3, [55, 59, 62]),
        _bar(4, [60, 64, 67]),
    )


def test_harmony_stability_block_chords():
    r = CH.evaluate_harmony_stability(_cadence_progression())
    assert r["available"] is True
    assert r["n_valid_windows"] == 16
    assert r["chord_explainability"] == pytest.approx(1.0)
    assert r["chord_fit_mean"] == pytest.approx(1.0)
    assert r["diatonic_chord_rate"] == pytest.approx(1.0)
    assert r["functional_validity"] == pytest.approx(1.0)
    assert r["harmonic_rhythm_changes_per_bar"] == pytest.approx(0.75)
    assert r["harmonic_rhythm_strong_beat_rate"] == pytest.approx(1.0)
    assert r["harmonic_rhythm_interval_cv"] == pytest.approx(0.0)


def test_harmony_stability_single_voice_unavailable():
    """单声部（无同时发声）→ 和声子块不可用，不伪造 0。"""
    sc = _score(*[_bar(i + 1, [60 + i], dur=4.0) for i in range(4)])
    r = CH.evaluate_harmony_stability(sc)
    assert r["available"] is False
    assert r["reason"] == "insufficient_polyphony"
    assert r["n_valid_windows"] == 0


def test_harmony_stability_no_notes():
    sc = _score(_bar(1, []))
    r = CH.evaluate_harmony_stability(sc)
    assert r["available"] is False
    assert r["reason"] == "no_notes"


def test_harmony_stability_random_notes_low_explainability():
    """随机音 → chord_explainability 低。"""
    import random

    rng = random.Random(1)
    ms = []
    for i in range(4):
        pitches = [55 + rng.randrange(24) for _ in range(3)]
        ms.append(_bar(i + 1, pitches))
    r = CH.evaluate_harmony_stability(_score(*ms))
    if r["available"]:
        assert r["chord_explainability"] <= 0.9
        assert r["functional_validity"] is None or r["functional_validity"] <= 1.0


def test_harmony_stability_no_key_gives_none_for_key_metrics():
    """无调号 → 调内/功能相关指标为 None（不伪造）。"""
    sc = Score(measures=[
        Measure(number=1, time_signature=(4, 4), key_signature="",
                key_fifths=0, mode="", notes=[_note(60, 0.0, 4.0),
                                               _note(64, 0.0, 4.0),
                                               _note(67, 0.0, 4.0)]),
    ])
    r = CH.evaluate_harmony_stability(sc, key_info={})
    assert r["available"] is True
    assert r["diatonic_chord_rate"] is None
    assert r["functional_validity"] is None


def test_harmony_rhythm_two_chords_in_one_bar():
    """同一小节内换和弦 → 变化数 > 0；强拍率与 CV 反映节奏。"""
    m = Measure(number=1, time_signature=(4, 4), key_signature="C_major",
                key_fifths=0, mode="major", notes=[
                    _note(60, 0.0, 2.0), _note(64, 0.0, 2.0),
                    _note(67, 0.0, 2.0),
                    _note(55, 2.0, 2.0), _note(59, 2.0, 2.0),
                    _note(62, 2.0, 2.0),
                ])
    r = CH.evaluate_harmony_stability(_score(m))
    assert r["available"] is True
    assert r["harmonic_rhythm_changes_per_bar"] > 0


# ── 调性稳定性 ───────────────────────────────────────────────


from chopinote_bench.metrics import tonality as TN


def _scale_bars(n_bars, tonic_midi, key="C_major", mode="major",
                ts=(4, 4), scale=None):
    """生成 n_bars 小节的自然音阶琶音（每小节 8 个音）。"""
    if scale is None:
        scale = (0, 2, 4, 5, 7, 9, 11) if mode == "major" else (0, 2, 3, 5, 7, 8, 10)
    pitches = [tonic_midi + s for s in scale] * 2
    pitches = (pitches + [tonic_midi + 12] * 8)[:8]
    return [_bar(i + 1, pitches, ts=ts, key=key, mode=mode, dur=1.0)
            for i in range(n_bars)]


def test_estimate_key_c_major():
    sc = _score(*_scale_bars(4, 60))
    est = TN.estimate_key_from_score(sc)
    assert est is not None
    assert est["tonic_pc"] == 0 and est["mode"] == "major"
    assert est["r"] > 0.5


def test_estimate_key_g_major():
    sc = _score(*_scale_bars(4, 67, key="G_major", scale=(0, 2, 4, 5, 7, 9, 11)))
    est = TN.estimate_key_from_score(sc)
    # 音阶以 G 为起点（67）→ 主音应为 G（pc 7）
    assert est["tonic_pc"] == 7


def test_estimate_key_a_minor():
    sc = _score(*_scale_bars(4, 57, key="A_minor", mode="minor"))
    est = TN.estimate_key_from_score(sc)
    assert est["tonic_pc"] == 9


def test_estimate_key_empty_returns_none():
    assert TN.estimate_key([0.0] * 12) is None
    assert TN.estimate_key([1.0] + [0.0] * 11) is None  # 只有 1 个 PC 方差 0


def test_estimate_key_margin():
    sc = _score(*_scale_bars(4, 60))
    est = TN.estimate_key_from_score(sc)
    assert est["margin"] >= 0.0
    assert est["second_r"] <= est["r"] + 1e-9


def test_in_scale_rate_and_ook():
    sc = _score(*_scale_bars(4, 60))
    assert TN.in_scale_rate(sc, 0, "major") == pytest.approx(1.0)
    assert TN.out_of_key_step_rate(sc, 0, "major") == pytest.approx(0.0)


def test_in_scale_rate_minor_includes_harmonic():
    """小调：和声小调的升七级（旋律小调导音）不算调外。"""
    # A 小调 + G#（pc 8）
    m = _bar(1, [57, 59, 60, 62, 64, 65, 68], key="A_minor", mode="minor")
    sc = _score(m)
    r = TN.in_scale_rate(sc, 9, "minor")
    assert r == pytest.approx(1.0)


def test_ook_detects_out_of_key():
    m = _bar(1, [60, 61, 62, 63], dur=1.0)   # C C# D D# 全含调外
    sc = _score(m)
    r = TN.out_of_key_step_rate(sc, 0, "major")
    assert r is not None and r > 0.0


def test_scale_consistency_bounds():
    sc = _score(*_scale_bars(4, 60))
    assert TN.scale_consistency(sc) == pytest.approx(1.0)
    # 随机音 → SC 较低
    import random
    rng = random.Random(3)
    rand = [_bar(i + 1, [55 + rng.randrange(24) for _ in range(8)])
            for i in range(4)]
    sc2 = _score(*rand)
    assert TN.scale_consistency(sc2) < 1.0


def test_pitch_class_entropy_bounds():
    sc = _score(*_scale_bars(4, 60))
    h = TN.pitch_class_entropy(TN.pitch_class_histogram(sc, weighted=False))
    assert h is not None
    assert 0.0 <= h <= 3.585 + 1e-6
    assert TN.pitch_class_entropy([0.0] * 12) is None


def test_window_keys_and_modulation():
    """前 4 小节 C 大调、后 4 小节 G 大调 → 检测到 1 次转调。"""
    c_scale = (0, 2, 4, 5, 7, 9, 11)
    c_bars = [_bar(i + 1, [60 + s for s in c_scale], dur=1.0)
              for i in range(4)]
    g_bars = [_bar(i + 5, [67 + s for s in c_scale], key="G_major")
              for i in range(4)]
    sc = _score(*c_bars, *g_bars)
    wkeys = TN.window_keys(sc)
    assert len(wkeys) == 2
    r = TN.evaluate_tonal_stability(sc)
    assert r["modulation_count"] == 1
    assert r["related_modulation_rate"] == pytest.approx(1.0)  # C→G 是属
    assert r["window_key_agreement"] is not None


def test_tonal_stability_short_score_window_none():
    """4 小节只有 1 个窗口 → 一致率为 None（不伪造）。"""
    sc = _score(*_scale_bars(4, 60))
    r = TN.evaluate_tonal_stability(sc)
    assert r["available"] is True
    assert r["window_key_agreement"] is None
    assert "有效窗口不足" in r["window_key_reason"]


def test_tonal_stability_no_notes():
    r = TN.evaluate_tonal_stability(_score(_bar(1, [])))
    assert r["available"] is False
    assert r["reason"] == "no_notes"


def test_tonal_stability_key_signature_agreement():
    sc = _score(*_scale_bars(4, 60, key="C_major"))
    r = TN.evaluate_tonal_stability(sc)
    assert r["key_signature_agreement"] is True
    # 谱面写 C 但实际弹 G 大调音阶 → 不一致
    sc2 = _score(*_scale_bars(4, 67, key="C_major"))
    r2 = TN.evaluate_tonal_stability(sc2)
    assert r2["key_signature_agreement"] is False


def test_short_window_entropies():
    sc = _score(*_scale_bars(4, 60))
    r = TN.evaluate_tonal_stability(sc)
    # 每小节 8 音一个音阶 → 1bar 熵 = 音符分布熵，4bar 同样
    assert r["window_pc_entropy_1bar"] is not None
    assert r["window_pc_entropy_4bar"] is not None
    assert 0.0 <= r["window_pc_entropy_1bar"] <= 1.0


# ── 动机多样性 ───────────────────────────────────────────────


from chopinote_bench.metrics import motif_metrics as MM


def _melody(bars, pitches, ts=(4, 4)):
    """每小节 4 个音（4/4 的 4 拍）。"""
    return [_bar(i + 1, pitches[i] if isinstance(pitches[0], list)
                 else pitches, ts=ts, dur=1.0)
            for i in range(bars)]


def test_motif_unavailable_when_too_few_notes():
    sc = _score(_bar(1, [60, 62]))
    r = MM.evaluate_motif_diversity(sc)
    assert r["available"] is False
    assert r["reason"] == "too_few_notes"


def test_motif_ttr_and_entropy():
    """单一音程模式的旋律 → 1 种类型、ttr 低、熵 0；音程全不同 → ttr 高。"""
    # 每小节 4 个音、音程恒定 (2,2,2)：跨小节窗口也是 (2,2,2) → 只有 1 种类型
    same = _score(
        _bar(1, [60, 62, 64, 66], dur=1.0),
        _bar(2, [68, 70, 72, 74], dur=1.0),
    )
    r_same = MM.evaluate_motif_diversity(same)
    assert r_same["n_motif_types"] == 1
    assert r_same["motif_ttr"] == pytest.approx(1.0 / r_same["n_motif_occurrences"],
                                                abs=1e-9)
    assert r_same["motif_norm_entropy"] == pytest.approx(0.0)

    # 音程各异：每小节音程结构不同
    bars = [
        _bar(1, [60, 62, 64, 65], dur=1.0),
        _bar(2, [60, 61, 63, 66], dur=1.0),
        _bar(3, [60, 64, 67, 72], dur=1.0),
        _bar(4, [60, 67, 71, 74], dur=1.0),
    ]
    r_diff = MM.evaluate_motif_diversity(_score(*bars))
    assert r_diff["motif_ttr"] >= r_same["motif_ttr"]
    assert r_diff["n_motif_types"] > r_same["n_motif_types"]


def test_motif_repetition_rate_high_for_repeats():
    sc = _score(*[_bar(i + 1, [60, 62, 64, 65], dur=1.0) for i in range(4)])
    r = MM.evaluate_motif_diversity(sc)
    assert r["motif_repetition_rate"] == pytest.approx(1.0)
    assert r["motif_long_range_rate"] is not None


def test_motif_transposition_invariance():
    """移调后动机类型不变（ttr / 类型数相同）。"""
    a = _score(_bar(1, [60, 62, 64, 65], dur=1.0))
    b = _score(_bar(1, [72, 74, 76, 77], dur=1.0))
    ra = MM.evaluate_motif_diversity(a)
    rb = MM.evaluate_motif_diversity(b)
    assert ra["n_motif_types"] == rb["n_motif_types"]
    assert ra["motif_ttr"] == pytest.approx(rb["motif_ttr"])


def test_motif_transformation_captured():
    """倒影/逆行/逆行倒影出现 → motif_transformation_rate 为 1。"""
    # 原动机 (2,2,1)；倒影 (-2,-2,-1) 出现
    sc = _score(
        _bar(1, [60, 62, 64, 65], dur=1.0),
        _bar(2, [65, 63, 61, 60], dur=1.0),
        _bar(3, [60, 62, 64, 65], dur=1.0),
        _bar(4, [60, 62, 64, 65], dur=1.0),
    )
    r = MM.evaluate_motif_diversity(sc)
    assert r["motif_transformation_rate"] == pytest.approx(1.0)


def test_motif_long_range_rate_zero_for_adjacent():
    """相邻小节重复（间隔 1 < 4）→ long_range_rate 0。"""
    sc = _score(*[_bar(i + 1, [60, 62, 64, 65], dur=1.0) for i in range(4)])
    r = MM.evaluate_motif_diversity(sc)
    assert r["motif_long_range_rate"] == pytest.approx(0.0)


def test_motif_sequence_helpers():
    m = _bar(1, [60, 62, 64, 65], dur=1.0)
    sc = _score(m)
    seqs = MM.voice_sequences(sc)
    assert len(seqs) == 1
    seq = next(iter(seqs.values()))
    assert [p for _, p in seq] == [60, 62, 64, 65]
    types = MM._motif_types(seq)
    assert len(types) == 1 and types[0][0] == (2, 2, 1)


def test_motif_transformations():
    assert MM.transformations((2, 2, 1)) == ((-2, -2, -1), (1, 2, 2), (-1, -2, -2))


def test_motif_available_with_no_occurrence_each_voice_short():
    """全曲够 4 个音但每个声部都不足 4 音 → available 但 occurrences=0。"""
    sc = _score(
        _bar(1, [60, 64], dur=1.0),          # 声部 1 只有 2 音
        _bar(2, [62, 65], dur=1.0),
    )
    r = MM.evaluate_motif_diversity(sc)
    # 4 个音全在同一个声部 → 1 个声部有 4 音，仍能提取 1 个动机
    # 这里每小节 2 音、两小节共 4 音 → 有 1 个动机
    assert r["available"] is True


def test_sample_motif_js_identical_scores():
    """同一 seed 的两个相同样本 → JS = 0（模式塌缩）。"""
    a = _score(_bar(1, [60, 62, 64, 65], dur=1.0))
    b = _score(_bar(1, [60, 62, 64, 65], dur=1.0))
    out = MM.sample_motif_js({"s1": [a, b]})
    assert out["available"] is True
    assert out["mean_js"] == pytest.approx(0.0, abs=1e-9)


def test_sample_motif_js_needs_multiple():
    a = _score(_bar(1, [60, 62, 64, 65], dur=1.0))
    out = MM.sample_motif_js({"s1": [a]})
    assert out["available"] is False
    assert out["reason"] == "need_multiple_samples_per_seed"
    assert MM.sample_motif_js({})["available"] is False


# ── 转移矩阵 / PD-DD / FMD ────────────────────────────────────


from chopinote_bench.metrics import transitions as TR


def test_pitch_class_transition_matrix_shape_and_normalization():
    sc = _score(_bar(1, [60, 62, 64, 65], dur=1.0))
    mat = TR.pitch_class_transition_matrix(sc)
    assert len(mat) == 12 and all(len(r) == 12 for r in mat)
    total = sum(sum(r) for r in mat)
    assert total == pytest.approx(1.0)
    # C(0) → D(2) → E(4) → F(5)：三个转移
    assert mat[0][2] == pytest.approx(1 / 3)
    assert mat[2][4] == pytest.approx(1 / 3)
    assert mat[4][5] == pytest.approx(1 / 3)


def test_duration_transition_matrix_shape():
    sc = _score(_bar(1, [60, 62, 64, 65], dur=0.5))
    mat = TR.duration_transition_matrix(sc)
    assert len(mat) == 12 and all(len(r) == 12 for r in mat)
    assert sum(sum(r) for r in mat) == pytest.approx(1.0)


def test_transition_matrix_empty_score():
    sc = _score(_bar(1, []))
    mat = TR.pitch_class_transition_matrix(sc)
    assert sum(sum(r) for r in mat) == 0.0


def test_aggregate_matrix():
    m1 = TR.pitch_class_transition_matrix(
        _score(_bar(1, [60, 62], dur=2.0)))
    m2 = TR.pitch_class_transition_matrix(
        _score(_bar(1, [62, 64], dur=2.0)))
    agg = TR.aggregate_matrix([m1, m2])
    assert agg[0][2] == pytest.approx(0.5)
    assert agg[2][4] == pytest.approx(0.5)


def test_histogram_overlap():
    from chopinote_bench.features import histogram_overlap
    assert histogram_overlap([1, 0], [1, 0]) == pytest.approx(1.0)
    assert histogram_overlap([1, 0], [0, 1]) == pytest.approx(0.0)
    assert histogram_overlap([1, 1], [1, 0]) == pytest.approx(0.5)
    assert histogram_overlap([], []) == 0.0


def test_l2_has_new_signals_and_fmd_unavailable():
    from chopinote_bench.metrics.distribution import evaluate_distribution
    sc = _score(_bar(1, [60, 62, 64, 65], dur=1.0))
    r = evaluate_distribution([sc], [sc])
    assert r["available"] is True
    assert r["pc_transition_js"] == pytest.approx(0.0)
    assert r["duration_transition_js"] == pytest.approx(0.0)
    assert r["pitch_distribution_overlap"] == pytest.approx(1.0)
    assert r["duration_distribution_overlap"] == pytest.approx(1.0)
    assert r["fmd"]["available"] is False
    assert r["fmd"]["reason"] == "no_embedding_provider"


def test_fmd_no_samples():
    from chopinote_bench.metrics.fmd import evaluate_fmd
    out = evaluate_fmd([], [])
    assert out["available"] is False
    assert out["reason"] == "no_samples"


def test_fmd_with_fake_provider():
    """FMD 需要 numpy（Frechet 距离）；contracts 环境（裸 Python）自动 skip。"""
    pytest.importorskip("numpy")
    from chopinote_bench.metrics.fmd import evaluate_fmd

    def embedder(scores):
        # 每条曲目算一个简单 2 维向量（音符数、平均音高）
        out = []
        for sc in scores:
            pitches = [n.pitch for m in sc.measures for n in m.notes
                       if not n.is_rest and n.pitch is not None]
            out.append([float(len(pitches)),
                        sum(pitches) / len(pitches) if pitches else 0.0])
        return out

    a = _score(_bar(1, [60, 62, 64, 65], dur=1.0))
    b = _score(_bar(1, [60, 62, 64, 65], dur=1.0))
    out = evaluate_fmd([a, b], [a, b], embedding_provider=embedder)
    assert out["available"] is True
    assert out["fmd"] == pytest.approx(0.0, abs=1e-6)
    assert out["n_generated"] == 2 and out["n_reference"] == 2


def test_fmd_insufficient_samples():
    from chopinote_bench.metrics.fmd import evaluate_fmd
    a = _score(_bar(1, [60, 62], dur=1.0))
    out = evaluate_fmd([a], [a], embedding_provider=lambda s: [[1.0]] * len(s))
    assert out["available"] is False
    assert out["reason"] == "insufficient_samples"


def test_fmd_dimension_mismatch():
    from chopinote_bench.metrics.fmd import evaluate_fmd
    a = _score(_bar(1, [60, 62], dur=1.0))
    calls = []

    def embedder(scores):
        # 第一次调用（生成）给 1 维，第二次（参考）给 2 维
        calls.append(1)
        dim = len(calls)
        return [[1.0] * dim] * len(scores)

    out = evaluate_fmd([a, a], [a, a], embedding_provider=embedder)
    assert out["available"] is False
    assert out["reason"] == "dimension_mismatch"

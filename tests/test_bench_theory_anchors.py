"""Chopinote Bench — 乐理层指标的区分度锚点（v1.1）。

ROADMAP 要求：每个新指标必须在「真实类锚点 vs 随机合法 vs 动机重复」三组上
**能拉开差距且方向符合预期**，否则不上线。

本文件用合成数据构造三组锚点（不依赖真实 seed 库）：
1. **类真实**：C 大调 I–IV–V–I 块状和弦 + 音阶旋律（同时发声，有结构和动机）
2. **随机合法**：随机音高（合法音域、拍容量内）
3. **动机重复**：重复同一动机 + 相邻小节

描述性指标（`harmonic_rhythm_*`、`modulation_count`）不做方向断言。
"""

import random

import pytest

from chopinote_bench.ir import Measure, Note, Score
from chopinote_bench.metrics import chords as CH
from chopinote_bench.metrics import motif_metrics as MM
from chopinote_bench.metrics import tonality as TN


def _note(p, o=0.0, d=4.0):
    return Note(pitch=p, onset=o, duration=d, duration_ticks=int(d * 480),
                velocity=64, voice=1, staff=1, is_rest=False,
                is_tie_start=False, is_tie_stop=False)


def _chord_bar(n, pitches, key="C_major", mode="major"):
    return Measure(number=n, time_signature=(4, 4), key_signature=key,
                   key_fifths=0, mode=mode,
                   notes=[_note(p, 0.0, 4.0) for p in pitches])


def _melody_bar(n, pitches, key="C_major", mode="major", d=1.0):
    return Measure(number=n, time_signature=(4, 4), key_signature=key,
                   key_fifths=0, mode=mode,
                   notes=[_note(p, i * d, d) for i, p in enumerate(pitches)])


# ── 锚点构造 ─────────────────────────────────────────────────


def realistic_anchor():
    """类真实：C 大调 I–IV–V–I 块状和弦（同时发声、调内、有功能进行）。"""
    prog = [[60, 64, 67], [53, 57, 60], [55, 59, 62], [60, 64, 67]]
    return Score(measures=[_chord_bar(i + 1, p) for i, p in enumerate(prog)])


def random_anchor(seed=7, bars=4):
    """随机合法：音高随机（合法音域、拍容量内），4 小节块状 3 音。"""
    rng = random.Random(seed)
    ms = []
    for i in range(bars):
        pitches = [55 + rng.randrange(24) for _ in range(3)]
        ms.append(_chord_bar(i + 1, pitches))
    return Score(measures=ms)


def motif_repeat_anchor():
    """动机重复：同一动机在相邻小节反复出现。"""
    motif = [60, 62, 64, 65]
    ms = [_melody_bar(i + 1, motif) for i in range(4)]
    return Score(measures=ms)


# ── 和声稳定性：真实 vs 随机 ──────────────────────────────────


def test_anchor_chord_explainability_real_beats_random():
    r = CH.evaluate_harmony_stability(realistic_anchor())
    rnd = CH.evaluate_harmony_stability(random_anchor())
    assert r["available"] is True
    assert rnd["available"] is True
    assert r["chord_explainability"] > rnd["chord_explainability"]


def test_anchor_functional_validity_real_beats_random():
    """功能进行：调内合法进行（I–IV–V–I）应为 1.0；调内**乱序**（V→IV）应 < 1。"""
    r = CH.evaluate_harmony_stability(realistic_anchor())
    assert r["functional_validity"] == pytest.approx(1.0)

    # 调内但功能非法：V → IV（D→SD 不合法）反复
    prog = [[55, 59, 62], [53, 57, 60], [55, 59, 62], [53, 57, 60]]
    bad = Score(measures=[_chord_bar(i + 1, p) for i, p in enumerate(prog)])
    rb = CH.evaluate_harmony_stability(bad)
    assert rb["available"] is True
    assert rb["functional_validity"] is not None
    assert rb["functional_validity"] < 1.0


def test_anchor_diatonic_chord_rate_real_beats_random():
    r = CH.evaluate_harmony_stability(realistic_anchor())
    rnd = CH.evaluate_harmony_stability(random_anchor())
    assert r["diatonic_chord_rate"] == pytest.approx(1.0)
    assert rnd["diatonic_chord_rate"] < 1.0


# ── 调性稳定性：真实 vs 随机 ──────────────────────────────────


def test_anchor_key_confidence_real_beats_random():
    real = TN.evaluate_tonal_stability(realistic_anchor())
    rnd = TN.evaluate_tonal_stability(random_anchor())
    assert real["key_confidence"] > rnd["key_confidence"]


def test_anchor_in_key_rate_real_beats_random():
    real = TN.evaluate_tonal_stability(realistic_anchor())
    rnd = TN.evaluate_tonal_stability(random_anchor())
    assert real["in_key_note_rate"] == pytest.approx(1.0)
    assert rnd["in_key_note_rate"] < 1.0


def test_anchor_ook_real_lower_than_random():
    real = TN.evaluate_tonal_stability(realistic_anchor())
    rnd = TN.evaluate_tonal_stability(random_anchor())
    assert real["out_of_key_step_rate"] == pytest.approx(0.0)
    assert rnd["out_of_key_step_rate"] > 0.0


def test_anchor_scale_consistency_real_high():
    real = TN.evaluate_tonal_stability(realistic_anchor())
    assert real["scale_consistency"] == pytest.approx(1.0)


# ── 动机多样性：重复 vs 随机 ─────────────────────────────────


def test_anchor_motif_repetition_high_for_repeat():
    rep = MM.evaluate_motif_diversity(motif_repeat_anchor())
    assert rep["motif_repetition_rate"] == pytest.approx(1.0)


def test_anchor_motif_ttr_repeat_lower_than_random():
    rep = MM.evaluate_motif_diversity(motif_repeat_anchor())
    rng = random.Random(11)
    bars = []
    for i in range(4):
        pitches = [55 + rng.randrange(24) for _ in range(4)]
        bars.append(_melody_bar(i + 1, pitches))
    rnd = MM.evaluate_motif_diversity(Score(measures=bars))
    assert rep["motif_ttr"] < rnd["motif_ttr"]


def test_anchor_motif_transformation_repeat_low():
    rep = MM.evaluate_motif_diversity(motif_repeat_anchor())
    # 全是严格重复（无倒影/逆行）→ 变形率 0
    assert rep["motif_transformation_rate"] == pytest.approx(0.0)

"""``corrupt_parallel_fifths`` 负样本构造的回归测试。

修复前：实现对**全部**非休止音符统一 +7 半音，所有声部一起移动，音程关系被
完整保留 —— 实测构造出的 Score 违规数为 0，负样本是无效的，Judge Validity 的
「正负对照」根本没法区分合法样本与含平行五度的样本。

这里用 bench 自己的 ``check_parallel_fifths_score`` / ``separate_voices`` 验证
构造结果，而不是只看函数返回值。
"""

import pytest

from chopinote_bench.judge import validate as V
from chopinote_bench.theory_rules import (
    check_parallel_fifths_score,
    separate_voices,
)

pytestmark = pytest.mark.music21

LOW, HIGH = 21, 108


# ── fixture ───────────────────────────────────────────────────


def _note(pitch, voice, onset=0.0, staff=1):
    from chopinote_bench.ir import Note
    return Note(pitch=pitch, onset=onset, duration=1.0, duration_ticks=480,
                velocity=64, voice=voice, staff=staff, is_rest=False,
                is_tie_start=False, is_tie_stop=False)


def _rest(voice, onset=0.0, staff=1):
    from chopinote_bench.ir import Note
    return Note(pitch=None, onset=onset, duration=1.0, duration_ticks=480,
                velocity=64, voice=voice, staff=staff, is_rest=True,
                is_tie_start=False, is_tie_stop=False)


def _score(measures_spec):
    """``measures_spec``: [(小节号, [(pitch, voice), ...]), ...]"""
    from chopinote_bench.ir import Measure, Score
    measures = []
    for num, notes in measures_spec:
        m = Measure(number=num, time_signature=(4, 4),
                    key_signature="C_major", key_fifths=0, mode="major")
        for pitch, voice in notes:
            m.notes.append(_note(pitch, voice))
        measures.append(m)
    return Score(measures=measures)


def _two_voice(base=60, n_bars=12):
    """两声部 × n_bars 小节：相邻小节同向上行，但音程都不是纯五度。

    默认 12 小节：``_split_abc`` 需要多于 4 小节才有有效 continuation。
    """
    pairs = ((0, 4), (2, 5), (4, 7), (5, 9))   # 音程 4/3/3/4，均非 7
    return _score([(i, [(base + pairs[(i - 1) % 4][0], 1),
                        (base + pairs[(i - 1) % 4][1], 2)])
                   for i in range(1, n_bars + 1)])


def _all_pitches(score):
    return [n.pitch for m in score.measures for n in m.notes]


def _fifths_between(score, m1, m2):
    """用检测器口径取 (m1, m2) 两小节的两个声部最低音。"""
    voices = separate_voices(score)
    vids = sorted(voices)
    assert len(vids) >= 2
    lo, hi = vids[-2], vids[-1]
    def _min(vid, mn):
        ps = [n[0] for n in voices[vid] if n[3] == mn and n[0] is not None]
        return min(ps) if ps else None
    return {mn: (_min(lo, mn), _min(hi, mn)) for mn in (m1, m2)}


# ── 构造结果必须真的违规 ─────────────────────────────────────


def test_original_has_no_parallel_fifth():
    s = _two_voice()
    assert check_parallel_fifths_score(s) == [], (
        'fixture 本身必须没有平行五度，否则测试无法区分')


def test_corrupted_score_has_parallel_fifth():
    bad = V.corrupt_parallel_fifths(_two_voice())
    violations = check_parallel_fifths_score(bad)
    assert violations, '构造结果必须被 bench 的平行五度规则判为违规'
    assert all(v.rule == "parallel_fifth" for v in violations)


def test_two_voices_form_perfect_fifth_in_consecutive_measures():
    """连续两个和声位置上的音程都必须是纯五度（mod 12 == 7）。"""
    bad = V.corrupt_parallel_fifths(_two_voice())
    violations = check_parallel_fifths_score(bad)
    assert violations
    # 违规所在小节与它的前一小节构成连续纯五度
    m2 = violations[0].measure
    pairs = _fifths_between(bad, m2 - 1, m2)
    for mn, (lo, hi) in pairs.items():
        assert lo is not None and hi is not None, f'小节 {mn} 缺少声部音符'
        assert abs(lo - hi) % 12 == 7, (
            f'小节 {mn} 音程 {abs(lo - hi)} 不是纯五度')


def test_both_voices_move_in_same_direction():
    """两个声部在连续位置上的移动方向必须一致（同向平行）。"""
    bad = V.corrupt_parallel_fifths(_two_voice())
    violations = check_parallel_fifths_score(bad)
    assert violations
    m2 = violations[0].measure
    pairs = _fifths_between(bad, m2 - 1, m2)
    (lo1, hi1), (lo2, hi2) = pairs[m2 - 1], pairs[m2]
    d_lo = lo2 - lo1
    d_hi = hi2 - hi1
    assert d_lo != 0 and d_hi != 0, '两声部都必须移动（静止不构成平行）'
    assert (d_lo > 0) == (d_hi > 0), (
        f'移动方向不一致: 低音 {d_lo}, 高音 {d_hi}')


def test_only_target_notes_changed():
    """只有被选中的两个音符改变，其余音符原样保留。"""
    orig = _two_voice()
    before = _all_pitches(orig)
    bad = V.corrupt_parallel_fifths(orig)
    after = _all_pitches(bad)

    assert len(before) == len(after)
    changed = [i for i, (a, b) in enumerate(zip(before, after)) if a != b]
    assert changed, '至少要改动一个音符'
    assert len(changed) <= 2, (
        f'只应改动最多 2 个音符（连续两小节各一个），实际 {len(changed)}')

    # 未改动的音符必须逐一相等
    for i, (a, b) in enumerate(zip(before, after)):
        if i not in changed:
            assert a == b


def test_input_score_not_mutated():
    orig = _two_voice()
    before = _all_pitches(orig)
    V.corrupt_parallel_fifths(orig)
    assert _all_pitches(orig) == before, '不得修改传入的 Score'


def test_pitches_stay_in_range():
    bad = V.corrupt_parallel_fifths(_two_voice())
    for p in _all_pitches(bad):
        assert LOW <= p <= HIGH, f'音高 {p} 超出 [{LOW}, {HIGH}]'


def test_rests_and_missing_pitches_untouched():
    """含休止符 / pitch=None 的小节不能被当成可改造的位置。

    fixture：第 1、2 小节两声部都发声（可构造），第 3 小节上声部是休止。
    """
    from chopinote_bench.ir import Measure, Score

    measures = []
    for i, (lo, hi) in enumerate(((0, 4), (2, 5), (4, 7)), start=1):
        m = Measure(number=i, time_signature=(4, 4),
                    key_signature="C_major", key_fifths=0, mode="major")
        m.notes.append(_note(60 + lo, 1))
        if i == 3:
            m.notes.append(_rest(2))          # 休止符
        else:
            m.notes.append(_note(60 + hi, 2))
        measures.append(m)
    s = Score(measures=measures)

    bad = V.corrupt_parallel_fifths(s)
    assert check_parallel_fifths_score(bad)
    for m_bad, m_orig in zip(bad.measures, s.measures):
        for n_bad, n_orig in zip(m_bad.notes, m_orig.notes):
            if n_orig.is_rest or n_orig.pitch is None:
                assert n_bad.pitch == n_orig.pitch
                assert n_bad.is_rest == n_orig.is_rest


def test_extreme_register_still_constructs():
    """低/高音区边界：构造结果仍须落在合法音域内且真的违规。"""
    bad = V.corrupt_parallel_fifths(_two_voice(base=21))
    assert check_parallel_fifths_score(bad)
    for p in _all_pitches(bad):
        assert LOW <= p <= HIGH


# ── 无法构造时必须明确失败 ───────────────────────────────────


def test_single_voice_raises():
    """单声部：检测器按 voice 分组，只有一个声部 → 必须明确失败。

    注意 ``voice`` 必须显式 > 1，否则检测器会按中位数把单声部拆成两条伪声部。
    """
    s = _score([(1, [(60, 2), (62, 2)]), (2, [(64, 2), (65, 2)])])
    with pytest.raises(V.CorruptionError) as e:
        V.corrupt_parallel_fifths(s)
    assert '声部' in str(e.value)


def test_empty_score_raises():
    from chopinote_bench.ir import Score
    with pytest.raises(V.CorruptionError):
        V.corrupt_parallel_fifths(Score(measures=[]))


def test_only_rests_raises():
    from chopinote_bench.ir import Measure, Score
    m = Measure(number=1, time_signature=(4, 4), key_signature="C_major",
                key_fifths=0, mode="major")
    m.notes = [_rest(1), _rest(2)]
    with pytest.raises(V.CorruptionError):
        V.corrupt_parallel_fifths(Score(measures=[m]))


def test_single_measure_raises():
    """只有一个和声位置 → 无法构成「连续两个位置」的平行五度。"""
    s = _score([(1, [(60, 1), (64, 2)])])
    with pytest.raises(V.CorruptionError):
        V.corrupt_parallel_fifths(s)


def test_voices_in_only_one_measure_raises():
    """两声部不在同一对相邻小节都发声 → 无法构造。"""
    s = _score([(1, [(60, 1)]), (2, [(64, 2)])])
    with pytest.raises(V.CorruptionError):
        V.corrupt_parallel_fifths(s)


def test_static_voices_raise():
    """两个声部在各小节完全不动 → 无同向位移，构造必须失败。"""
    s = _score([(i, [(60, 1), (64, 2)]) for i in range(1, 5)])
    with pytest.raises(V.CorruptionError):
        V.corrupt_parallel_fifths(s)


def test_failure_does_not_return_invalid_score():
    """构造失败时必须抛异常，绝不能返回一个看似成功的 Score。"""
    s = _score([(1, [(60, 2), (62, 2)]), (2, [(64, 2), (65, 2)])])
    try:
        out = V.corrupt_parallel_fifths(s)
    except V.CorruptionError:
        return
    pytest.fail(f'构造失败却返回了 Score: {_all_pitches(out)}')


# ── Judge Validity 必须能区分合法 / 非法样本 ────────────────


def test_judge_validity_distinguishes_legal_and_illegal():
    """正负对照的负样本必须真的违规，否则效度检验失去意义。"""
    legal = _two_voice()
    illegal = V.corrupt_parallel_fifths(legal)

    assert check_parallel_fifths_score(legal) == []
    assert check_parallel_fifths_score(illegal)


def test_validate_judge_skips_unconstructible_and_reports():
    """构造失败的破坏器记入 skipped，不拿无效样本去问裁判。"""
    from chopinote_bench.judge import client as C

    class _Fake:
        name = "fake"
        model = "m"
        cfg = {"temperature": 0.0}

        def __init__(self):
            self.calls = 0

        def available(self):
            return True

        def chat(self, messages):
            self.calls += 1
            return C.ChatResult(text='{"winner":"A","confidence":0.9}',
                                provider="fake", model="m")

    fake = _Fake()
    pool = C.JudgePool(
        {"providers": [{"name": "fake", "base_url": "x", "model": "m",
                        "api_key_env": "X"}]},
        client_factory=lambda _p: fake)
    # 单声部、>4 小节：切分有效，但无法构造平行五度
    single = _score([(i, [(60 + (i % 5), 2)]) for i in range(1, 13)])
    out = V.validate_judge(pool, [single, single], sample_size=2,
                           thresholds={"control_accuracy": 0.0,
                                       "swap_consistency": 0.0})
    assert out["available"] is True
    assert out["n_control_pairs"] == 4      # 2 refs × 2 可构造的破坏器
    skipped = out["skipped_corruptions"]
    assert len(skipped) == 2
    assert {s["corruption"] for s in skipped} == {"parallel_fifths"}
    assert {s["seed_index"] for s in skipped} == {0, 1}
    assert all("平行五度" in s["reason"] for s in skipped)


def test_validate_judge_uses_valid_negatives_for_two_voice():
    """两声部参考：三种破坏器都能构造 → 不应有 skipped。"""
    from chopinote_bench.judge import client as C

    class _Fake:
        name = "fake"
        model = "m"
        cfg = {"temperature": 0.0}

        def available(self):
            return True

        def chat(self, messages):
            return C.ChatResult(text='{"winner":"A","confidence":0.9}',
                                provider="fake", model="m")

    pool = C.JudgePool(
        {"providers": [{"name": "fake", "base_url": "x", "model": "m",
                        "api_key_env": "X"}]},
        client_factory=lambda _p: _Fake())
    out = V.validate_judge(pool, [_two_voice(), _two_voice(base=62)],
                           sample_size=2,
                           thresholds={"control_accuracy": 0.0,
                                       "swap_consistency": 0.0})
    assert out["available"] is True
    assert out["n_control_pairs"] == 6
    assert out["skipped_corruptions"] == []

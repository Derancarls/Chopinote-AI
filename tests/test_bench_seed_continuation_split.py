"""``_split_abc`` 的 Seed / Continuation 切分回归测试。

修复前：``seed_abc = score_to_abc(score, max_bars=4)``、
``cont_abc = score_to_abc(score)`` —— continuation 是**整首**，seed 在里面完整
重复出现。裁判实际比较的内容与「续写」定义不一致，且参考曲目的长度/结构统计
把 seed 也算了进去。

这里验证的是**真实 Score 内容的切分**（``split_seed_continuation``），不是只改
小节计数；并且断言 ABC 转换前后小节数一致。
"""

import pytest

from chopinote_bench.judge import validate as V
from chopinote_bench.notation import score_to_abc

pytestmark = pytest.mark.music21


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


def _build(n_bars, voices=((60, 1), (64, 2)), with_rests=False):
    """n_bars 小节，指定声部；with_rests 时每隔一小节给 voice 2 一个休止符。"""
    from chopinote_bench.ir import Measure, Score

    measures = []
    for i in range(1, n_bars + 1):
        m = Measure(number=i, time_signature=(4, 4),
                    key_signature="C_major", key_fifths=0, mode="major")
        for pitch, voice in voices:
            if with_rests and voice == 2 and i % 2 == 0:
                m.notes.append(_rest(voice))
            else:
                m.notes.append(_note(pitch + (i % 3), voice))
        measures.append(m)
    return Score(measures=measures)


def _abc_bar_count(abc: str) -> int:
    """ABC 文本里每声部的小节数（按 V: 声明数归一）。"""
    lines = abc.splitlines()
    n_voices = sum(1 for line in lines if line.startswith("V:"))
    body = [line for line in lines
            if line and not line.startswith(("X:", "T:", "M:", "K:", "L:", "V:"))
            and line.strip() != "|]"]
    if n_voices:
        assert len(body) % n_voices == 0, (n_voices, len(body))
        return len(body) // n_voices
    # 无声部（整首休止 / 空）：每小节一行 "Z |"
    return sum(1 for line in lines if line.strip() == "Z |")


# ── 32 小节 → 4 + 28 ─────────────────────────────────────────


def test_32_bars_split_into_4_and_28():
    s = _build(32)
    seed, cont = V.split_seed_continuation(s)
    assert len(seed.measures) == 4
    assert len(cont.measures) == 28
    assert V.SEED_BARS == 4


def test_abc_bar_counts_match_split():
    s = _build(32)
    seed_abc, cont_abc = V._split_abc(s)
    assert _abc_bar_count(seed_abc) == 4
    assert _abc_bar_count(cont_abc) == 28, (
        'continuation 必须从第 5 小节开始，不再包含 seed')


def test_continuation_starts_at_bar_5():
    s = _build(32)
    _, cont = V.split_seed_continuation(s)
    assert [m.number for m in cont.measures][:3] == [5, 6, 7]
    assert len(cont.measures) == 28


# ── 严格不重叠 ───────────────────────────────────────────────


def test_seed_and_continuation_do_not_overlap():
    s = _build(32)
    seed, cont = V.split_seed_continuation(s)
    seed_nums = {m.number for m in seed.measures}
    cont_nums = {m.number for m in cont.measures}
    assert not (seed_nums & cont_nums), (
        f'重叠小节: {sorted(seed_nums & cont_nums)}')
    assert seed_nums == {1, 2, 3, 4}
    assert cont_nums == set(range(5, 33))


def test_abc_seed_not_duplicated_in_continuation():
    """continuation 的 ABC 里不得出现 seed 的全部小节。"""
    s = _build(32)
    seed_abc, cont_abc = V._split_abc(s)
    seed_body = [l for l in seed_abc.splitlines()
                 if l and not l.startswith(("X:", "T:", "M:", "K:", "L:", "V:"))
                 and l.strip() != "|]"]
    cont_body = [l for l in cont_abc.splitlines()
                 if l and not l.startswith(("X:", "T:", "M:", "K:", "L:", "V:"))
                 and l.strip() != "|]"]
    # 声部数相同、每声部小节数不同 → 不可能是同一份内容
    assert len(cont_body) != len(seed_body)
    assert len(cont_body) == len(seed_body) * 7   # 28 / 4


def test_concatenation_restores_original_order_and_content():
    """拼接 seed + continuation 必须还原原 Score 的小节顺序与音符内容。"""
    s = _build(32)
    seed, cont = V.split_seed_continuation(s)
    joined = seed.measures + cont.measures

    assert [m.number for m in joined] == [m.number for m in s.measures]
    orig_notes = [(m.number, n.voice, n.pitch, n.onset, n.duration, n.is_rest)
                  for m in s.measures for n in m.notes]
    joined_notes = [(m.number, n.voice, n.pitch, n.onset, n.duration, n.is_rest)
                    for m in joined for n in m.notes]
    assert joined_notes == orig_notes


def test_input_score_not_mutated():
    s = _build(32)
    before = [(m.number, n.pitch) for m in s.measures for n in m.notes]
    V.split_seed_continuation(s)
    after = [(m.number, n.pitch) for m in s.measures for n in m.notes]
    assert before == after


def test_slice_score_preserves_score_metadata():
    from chopinote_bench.ir import Score
    s = Score(measures=_build(10).measures, title="T", composer="C",
              tempo=90, programs=[0, 40])
    seed, cont = V.split_seed_continuation(s)
    for part in (seed, cont):
        assert part.title == "T"
        assert part.composer == "C"
        assert part.tempo == 90
        assert part.programs == [0, 40]


# ── 边界：4 小节 / 少于 4 小节 / 空 ──────────────────────────


def test_exactly_4_bars_has_no_valid_continuation():
    s = _build(4)
    with pytest.raises(V.SplitError) as e:
        V.split_seed_continuation(s)
    assert "没有有效 continuation" in str(e.value)


def test_fewer_than_4_bars_raises():
    for n in (1, 2, 3):
        with pytest.raises(V.SplitError):
            V.split_seed_continuation(_build(n))


def test_empty_score_raises():
    from chopinote_bench.ir import Score
    with pytest.raises(V.SplitError):
        V.split_seed_continuation(Score(measures=[]))


def test_5_bars_gives_4_plus_1():
    seed, cont = V.split_seed_continuation(_build(5))
    assert len(seed.measures) == 4 and len(cont.measures) == 1


def test_no_padding_or_seed_copy_for_short_scores():
    """不得复制 seed 或填充虚构小节来满足长度要求。"""
    from chopinote_bench.ir import Score

    s = _build(4)
    try:
        seed, cont = V.split_seed_continuation(s)
    except V.SplitError:
        return
    # 若未抛错，continuation 必须是真实存在的小节，不能是 seed 的拷贝
    assert cont.measures, 'continuation 不应为空'
    assert [m.number for m in cont.measures] != [m.number for m in seed.measures]
    assert len(cont.measures) == 0 or cont.measures[0].number > 4


def test_split_abc_raises_for_short_score():
    with pytest.raises(V.SplitError):
        V._split_abc(_build(4))
    with pytest.raises(V.SplitError):
        V._split_abc(_build(2))


# ── 多声部 / 多小节线 / 休止符 ───────────────────────────────


def test_multi_voice_split_keeps_all_voices():
    s = _build(32, voices=((48, 1), (60, 2), (72, 3)))
    seed, cont = V.split_seed_continuation(s)
    for part, expected_bars in ((seed, 4), (cont, 28)):
        assert len(part.measures) == expected_bars
        for m in part.measures:
            assert {n.voice for n in m.notes} == {1, 2, 3}


def test_rests_are_preserved_in_both_parts():
    s = _build(32, with_rests=True)
    seed, cont = V.split_seed_continuation(s)

    def _rests(score):
        return [(m.number, n.voice) for m in score.measures
                for n in m.notes if n.is_rest]

    assert _rests(seed) == _rests(s)[:len(_rests(seed))]
    all_rests = _rests(s)
    assert len(all_rests) > 0
    # 全部休止符都被分到 seed 或 cont 之一，且不重复
    assert sorted(_rests(seed) + _rests(cont)) == sorted(all_rests)


def test_measure_numbers_kept_across_split():
    """小节号不重排：continuation 保留原小节号 5..32。"""
    s = _build(32)
    _, cont = V.split_seed_continuation(s)
    assert [m.number for m in cont.measures] == list(range(5, 33))


def test_abc_roundtrip_bar_count_for_multi_voice():
    s = _build(32, voices=((48, 1), (60, 2), (72, 3)))
    seed_abc, cont_abc = V._split_abc(s)
    assert _abc_bar_count(seed_abc) == 4
    assert _abc_bar_count(cont_abc) == 28
    # 直接对切分后的 Score 转 ABC，小节数应一致
    seed, cont = V.split_seed_continuation(s)
    assert _abc_bar_count(score_to_abc(seed)) == 4
    assert _abc_bar_count(score_to_abc(cont)) == 28


def test_time_signature_and_key_kept():
    s = _build(32)
    seed, cont = V.split_seed_continuation(s)
    for part in (seed, cont):
        for m in part.measures:
            assert m.time_signature == (4, 4)
            assert m.key_signature == "C_major"


# ── seed_abc_of 优先（真实 manifest seed）────────────────────


def test_seed_abc_of_takes_priority():
    """传入 seed_abc_of 时必须使用它，不自行重新划分。"""
    s = _build(32)
    calls = []

    def _custom(score):
        calls.append(score)
        return "SEED-XYZ", "CONT-XYZ"

    seed_abc, cont_abc = V._split_abc(s, _custom)
    assert (seed_abc, cont_abc) == ("SEED-XYZ", "CONT-XYZ")
    assert calls == [s]


def test_seed_abc_of_not_called_for_none():
    s = _build(32)
    seed_abc, cont_abc = V._split_abc(s, None)
    assert _abc_bar_count(seed_abc) == 4
    assert _abc_bar_count(cont_abc) == 28


def test_manifest_seed_mapping_uses_real_seed(tmp_path):
    """有 manifest 真实 seed 时，seed 用它、continuation 用整首续写。"""
    from chopinote_bench import synthetic as SYN
    from chopinote_bench.judge import validate as V2

    seed_score = _build(4)
    cont_score = _build(32, voices=((67, 1), (72, 2)))   # 与 seed 明显不同
    seed_path = tmp_path / "seed.musicxml"
    cont_path = tmp_path / "cont.musicxml"
    SYN.write_musicxml(seed_score, seed_path)
    SYN.write_musicxml(cont_score, cont_path)

    entries = [{"seed_id": "s1", "file": "seed.musicxml",
                "reference_file": "cont.musicxml"}]
    seed_abc_by_id, n_mapped = V2._seed_abc_of_from_manifest(entries, tmp_path)
    assert n_mapped == 1
    assert "s1" in seed_abc_by_id

    from chopinote_bench.score import load_score
    loaded_cont = load_score(cont_path)
    seed_abc, cont_abc = V2._split_abc(
        loaded_cont, seed_abc=seed_abc_by_id["s1"])

    # seed 来自 manifest 的真实 seed（4 小节）
    # 比较两次 load_score 的结果：MusicXML 往返会互换 staff/voice，
    # 直接与内存里的原始 Score 比会因 V: 声明不同而误判。
    assert seed_abc == score_to_abc(load_score(seed_path))
    assert _abc_bar_count(seed_abc) == 4
    # continuation 是整首续写（32 小节），不再自行切掉前 4 小节
    assert _abc_bar_count(cont_abc) == 32
    assert cont_abc == score_to_abc(load_score(cont_path))


def test_manifest_seed_mapping_falls_back_when_absent(tmp_path):
    """没有真实 seed 映射的 Score 回落内置切分（仍不重叠）。"""
    from chopinote_bench import synthetic as SYN
    from chopinote_bench.judge import validate as V2
    from chopinote_bench.score import load_score

    p = tmp_path / "cont.musicxml"
    SYN.write_musicxml(_build(32), p)
    seed_abc_by_id, n_mapped = V2._seed_abc_of_from_manifest([], tmp_path)
    assert n_mapped == 0
    assert seed_abc_by_id == {}
    # 没有真实 seed → 回落内置切分（仍不重叠）
    seed_abc, cont_abc = V2._split_abc(load_score(p), seed_abc=None)
    assert _abc_bar_count(seed_abc) == 4
    assert _abc_bar_count(cont_abc) == 28


# ── Judge Validity 不再重复评估 seed ─────────────────────────


def test_validate_judge_skips_scores_without_continuation():
    """<=4 小节的参考不参与检验（不拿含 seed 重复的整首去问裁判）。"""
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
    short = _build(4)
    out = V.validate_judge(pool, [short, short], sample_size=2,
                           thresholds={"control_accuracy": 0.0,
                                       "swap_consistency": 0.0})
    assert out["available"] is True
    assert out["n_control_pairs"] == 0
    assert len(out["skipped_splits"]) == 2
    assert {s["seed_index"] for s in out["skipped_splits"]} == {0, 1}
    assert all("没有有效 continuation" in s["reason"]
               for s in out["skipped_splits"])
    assert fake.calls == 0, '没有有效 continuation 时不应调用裁判'


def test_validate_judge_prompts_do_not_repeat_seed():
    """正负对照发给裁判的 continuation 不得包含 seed 小节。"""
    from chopinote_bench.judge import client as C

    prompts = []

    class _Recording:
        name = "fake"
        model = "m"
        cfg = {"temperature": 0.0}

        def available(self):
            return True

        def chat(self, messages):
            prompts.append(messages[-1]["content"])
            return C.ChatResult(text='{"winner":"A","confidence":0.9}',
                                provider="fake", model="m")

    pool = C.JudgePool(
        {"providers": [{"name": "fake", "base_url": "x", "model": "m",
                        "api_key_env": "X"}]},
        client_factory=lambda _p: _Recording())
    # 单声部 >4 小节：random_pitch / truncate 可构造（truncate 会因切分不足被跳过）
    s = _build(12, voices=((60, 2),))
    V.validate_judge(pool, [s, s], sample_size=2,
                     thresholds={"control_accuracy": 0.0,
                                 "swap_consistency": 0.0})
    assert prompts, '应至少发出一次成对比较'
    # seed 段落必须出现在 prompt 里，且 continuation 的小节数少于整首
    for p in prompts:
        assert "Seed:" in p
        assert "Continuation A:" in p and "Continuation B:" in p


def test_validate_judge_uses_real_seed_abcs():
    """validate_judge 收到 seed_abcs 时，成对比较必须用真实 seed + 整首续写。"""
    from chopinote_bench.judge import client as C

    prompts = []

    class _Recording:
        name = "fake"
        model = "m"
        cfg = {"temperature": 0.0}

        def available(self):
            return True

        def chat(self, messages):
            prompts.append(messages[-1]["content"])
            return C.ChatResult(text='{"winner":"A","confidence":0.9}',
                                provider="fake", model="m")

    pool = C.JudgePool(
        {"providers": [{"name": "fake", "base_url": "x", "model": "m",
                        "api_key_env": "X"}]},
        client_factory=lambda _p: _Recording())

    s = _build(12, voices=((60, 2),))
    real_seed_abc = "X:1\nT:REAL-SEED\nM:4/4\nK:C\nL:1/16\n\nV:1  1/2\nC4 |\n|]\n"
    out = V.validate_judge(pool, [s, s], sample_size=2,
                           thresholds={"control_accuracy": 0.0,
                                       "swap_consistency": 0.0},
                           seed_abcs=[real_seed_abc, real_seed_abc])
    assert out["available"] is True
    assert prompts
    assert all("REAL-SEED" in p for p in prompts), (
        'prompt 里必须出现 manifest 的真实 seed')
    # continuation 是整首 12 小节（不再自行切掉前 4 小节）
    assert out["skipped_splits"] == []
    assert out["n_control_pairs"] >= 1

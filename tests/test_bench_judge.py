"""Chopinote Bench — LLM 裁判（prompts/cache/client/validate/runner）。

**不发真实网络请求**：所有客户端行为用 FakeClient / monkeypatch os.environ 注入。
"""

import json
import os

import pytest

# 本文件大部分测试是纯 Python（不需要 music21）；只有构造乐谱的 6 个用例
# 需要 music21，逐个用 `_needs_music21` 守卫 —— 这样 CI 的 contracts job
# （裸 Python）也能跑其余用例。
pytest.importorskip  # noqa: B018  (占位说明：本文件不做全局 skip)

from chopinote_bench.judge import client as C
from chopinote_bench.judge import cache as CACHE
from chopinote_bench.judge import prompts as P
from chopinote_bench.judge import validate as V


# ── 配置与客户端 ─────────────────────────────────────────────


def test_load_default_config_is_deepseek():
    cfg = C.load_judge_config(None)
    assert cfg["providers"], "默认配置必须至少有一个 provider"
    p0 = cfg["providers"][0]
    assert p0["name"] == "deepseek"
    assert p0["base_url"].startswith("https://api.deepseek.com")
    assert p0["api_key_env"] == "DEEPSEEK_API_KEY"


def test_load_config_missing_key_env_rejected(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("providers: []\n")
    with pytest.raises(C.JudgeConfigError):
        C.load_judge_config(str(bad))


def test_missing_api_key_means_unavailable(monkeypatch):
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    cfg = C.load_judge_config(None)
    cl = C.OpenAICompatibleClient(cfg["providers"][0])
    assert cl.available() is False
    with pytest.raises(C.JudgeUnavailable):
        cl.chat([{"role": "user", "content": "hi"}])


def test_api_key_from_env(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test-should-not-leak")
    cfg = C.load_judge_config(None)
    cl = C.OpenAICompatibleClient(cfg["providers"][0])
    assert cl.available() is True
    assert cl.api_key() == "sk-test-should-not-leak"


class _FakeClient:
    """假客户端：按脚本返回文本，不发网络请求。"""

    def __init__(self, name="fake", model="fake-model", answers=None,
                 available=True):
        self.name = name
        self.model = model
        self.cfg = {"temperature": 0.0}
        self._answers = list(answers or [])
        self._available = available
        self.calls = 0

    def available(self):
        return self._available

    def chat(self, messages):
        self.calls += 1
        text = self._answers.pop(0) if self._answers else '{"winner":"tie"}'
        return C.ChatResult(text=text, provider=self.name, model=self.model)


def test_pool_reports_unavailable_without_key(monkeypatch):
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    cfg = C.load_judge_config(None)
    pool = C.JudgePool(cfg)
    assert pool.any_available() is False
    with pytest.raises(C.JudgeUnavailable):
        pool.judge([{"role": "user", "content": "x"}])


# ── prompts 与解析 ───────────────────────────────────────────


def test_absolute_messages_shape():
    msgs = P.build_absolute_messages("X:1\nC D E", "X:1\nF G A")
    assert len(msgs) == 2
    assert msgs[0]["role"] == "system"
    assert "harmonic_coherence" in msgs[1]["content"]
    assert "X:1" in msgs[1]["content"]


def test_pairwise_messages_shape():
    msgs = P.build_pairwise_messages("seed", "A", "B")
    assert '"winner"' in msgs[1]["content"]
    assert "Continuation A" in msgs[1]["content"]


def test_blind_messages_shape():
    msgs = P.build_blind_detection_messages("seed", "cont")
    assert '"source"' in msgs[1]["content"]


def test_parse_absolute_valid():
    text = json.dumps({"scores": {
        "harmonic_coherence": 4, "melodic_coherence": 3,
        "structural_integrity": 5, "style_consistency": 4,
        "overall_musicality": 4}, "rationale": "ok", "confidence": 0.8})
    v = P.parse_absolute_json(text)
    assert v["scores"]["harmonic_coherence"] == 4
    assert v["confidence"] == pytest.approx(0.8)


def test_parse_absolute_with_code_fence():
    inner = json.dumps({"scores": {k: 3 for k, _ in P.DIMENSIONS},
                        "rationale": "", "confidence": 0.5})
    v = P.parse_absolute_json("```json\n" + inner + "\n```")
    assert v["scores"]["overall_musicality"] == 3


def test_parse_absolute_missing_dimension():
    text = json.dumps({"scores": {"harmonic_coherence": 4},
                       "rationale": "", "confidence": 0.5})
    with pytest.raises(P.JudgeParseError):
        P.parse_absolute_json(text)


@pytest.mark.parametrize("bad", [0, 6, 4.5, "4", True, None])
def test_parse_absolute_score_out_of_range(bad):
    scores = {k: 3 for k, _ in P.DIMENSIONS}
    scores["harmonic_coherence"] = bad
    text = json.dumps({"scores": scores, "rationale": "", "confidence": 0.5})
    with pytest.raises(P.JudgeParseError):
        P.parse_absolute_json(text)


def test_parse_pairwise_valid_and_bad():
    assert P.parse_pairwise_json('{"winner":"A","confidence":0.7}')["winner"] == "A"
    with pytest.raises(P.JudgeParseError):
        P.parse_pairwise_json('{"winner":"C","confidence":0.7}')
    with pytest.raises(P.JudgeParseError):
        P.parse_pairwise_json("not json")


def test_parse_blind_valid_and_bad():
    assert P.parse_blind_detection_json(
        '{"source":"human","confidence":0.6}')["source"] == "human"
    with pytest.raises(P.JudgeParseError):
        P.parse_blind_detection_json('{"source":"robot"}')


def test_parse_judge_json_dispatch():
    assert P.parse_judge_json('{"winner":"tie"}', "pairwise")["winner"] == "tie"
    with pytest.raises(ValueError):
        P.parse_judge_json("{}", "unknown")


def test_no_json_object_raises():
    with pytest.raises(P.JudgeParseError):
        P.parse_absolute_json("I think it is fine.")


# ── 缓存 ─────────────────────────────────────────────────────


def test_cache_key_deterministic():
    msgs = [{"role": "user", "content": "hello"}]
    k1 = CACHE.cache_key("deepseek", "deepseek-chat", 0.0, msgs)
    k2 = CACHE.cache_key("deepseek", "deepseek-chat", 0.0, msgs)
    assert k1 == k2
    # temperature 不同 → key 不同
    k3 = CACHE.cache_key("deepseek", "deepseek-chat", 0.7, msgs)
    assert k3 != k1
    # provider 不同 → key 不同
    k4 = CACHE.cache_key("other", "deepseek-chat", 0.0, msgs)
    assert k4 != k1


def test_cache_roundtrip(tmp_path):
    cache = CACHE.JudgeCache(tmp_path)
    msgs = [{"role": "user", "content": "hi"}]
    assert cache.get("p", "m", 0.0, msgs) is None
    cache.put("p", "m", 0.0, msgs, '{"winner":"A"}')
    assert cache.get("p", "m", 0.0, msgs) == '{"winner":"A"}'
    assert cache.hits == 1


def test_pool_uses_cache(tmp_path):
    cache = CACHE.JudgeCache(tmp_path)
    fake = _FakeClient(answers=['{"winner":"A","confidence":0.9}'])
    pool = C.JudgePool({"providers": [{"name": "fake", "base_url": "x",
                                       "model": "m",
                                       "api_key_env": "X"}]},
                       client_factory=lambda _p: fake)
    msgs = [{"role": "user", "content": "hi"}]
    r1 = pool.judge(msgs, cache=cache)
    assert r1[0].cached is False
    r2 = pool.judge(msgs, cache=cache)
    assert r2[0].cached is True
    assert fake.calls == 1, "第二次应命中缓存，不再调用"


# ── 效度检验 ─────────────────────────────────────────────────


def _make_score(pitches=(60, 64, 67, 72)):
    from chopinote_bench.ir import Measure, Note, Score

    m = Measure(number=1, time_signature=(4, 4), key_signature="C_major",
                key_fifths=0, mode="major")
    m.notes = [Note(pitch=p, onset=i * 1.0, duration=1.0,
                    duration_ticks=480, velocity=64, voice=1, staff=1,
                    is_rest=False, is_tie_start=False, is_tie_stop=False)
               for i, p in enumerate(pitches)]
    return Score(measures=[m])


def _make_two_voice_score(base=60, n_bars=12):
    """两声部 × n_bars 小节，各小节音程都不是纯五度（原谱无平行五度）。

    ``corrupt_parallel_fifths`` 需要至少两个声部、连续两小节都有音；
    ``_split_abc`` 需要多于 4 小节才有有效 continuation，故默认 12 小节。
    """
    from chopinote_bench.ir import Measure, Note, Score

    # (低音声部, 高音声部)：相邻小节的位移方向一致，但音程不是 7
    pairs = ((0, 4), (2, 5), (4, 7), (5, 9))
    measures = []
    for i in range(1, n_bars + 1):
        lo, hi = pairs[(i - 1) % len(pairs)]
        m = Measure(number=i, time_signature=(4, 4),
                    key_signature="C_major", key_fifths=0, mode="major")
        for voice, pitch in ((1, base + lo), (2, base + hi)):
            m.notes.append(Note(pitch=pitch, onset=0.0, duration=1.0,
                                duration_ticks=480, velocity=64, voice=voice,
                                staff=1, is_rest=False, is_tie_start=False,
                                is_tie_stop=False))
        measures.append(m)
    return Score(measures=measures)


def test_swap_of():
    assert V._swap_of("A") == "B"
    assert V._swap_of("B") == "A"
    assert V._swap_of("tie") == "tie"


def test_majority():
    assert V._majority({"p1": {"winner": "A"}, "p2": {"winner": "A"}}) == "A"
    assert V._majority({"p1": {"winner": "A"}, "p2": {"winner": "B"}}) in ("A", "B")


@pytest.mark.music21
def test_corruptions_change_score():
    s = _make_score()
    out = V.corrupt_random_pitch(s, frac=1.0, seed=1)
    assert [n.pitch for n in out.measures[0].notes] != [
        n.pitch for n in s.measures[0].notes]
    t = V.corrupt_truncate(s, bars=0)
    assert len(t.measures) == 0
    # 单声部无法构造平行五度 → 必须明确失败，而不是返回无效样本
    with pytest.raises(V.CorruptionError):
        V.corrupt_parallel_fifths(s)


def test_corrupt_parallel_fifths_on_two_voice_score():
    """两声部 Score：构造结果必须真的被 bench 的平行五度规则判为违规。"""
    from chopinote_bench.theory_rules import check_parallel_fifths_score

    s = _make_two_voice_score()
    assert check_parallel_fifths_score(s) == []
    bad = V.corrupt_parallel_fifths(s)
    assert check_parallel_fifths_score(bad), (
        '构造出的负样本必须真的违反平行五度约束')


@pytest.mark.music21
def test_validate_judge_needs_two_references():
    fake = _FakeClient()
    pool = C.JudgePool({"providers": [{"name": "fake", "base_url": "x",
                                       "model": "m",
                                       "api_key_env": "X"}]},
                       client_factory=lambda _p: fake)
    out = V.validate_judge(pool, [_make_score()])
    assert out["available"] is False
    assert "不足" in out["reason"]


@pytest.mark.music21
def test_validate_judge_with_fake_client():
    """正负对照：真实 vs 破坏版 —— fake 永远选 A，应得到 control_accuracy 正确。"""
    # forward: A=真实 B=坏的 → 期望 A；swapped: A=坏的 B=真实 → 期望 B
    answers = []
    for _ in range(2 * 3 * 2):   # refs(2) * corruptions(3) * two directions
        answers.append('{"winner":"A","confidence":0.9}')
    fake = _FakeClient(answers=answers)
    pool = C.JudgePool({"providers": [{"name": "fake", "base_url": "x",
                                       "model": "m",
                                       "api_key_env": "X"}]},
                       client_factory=lambda _p: fake)
    # 两声部、>4 小节：三种破坏器都能构造，且切分有有效 continuation
    refs = [_make_two_voice_score(), _make_two_voice_score(base=62)]
    out = V.validate_judge(pool, refs, sample_size=2,
                           thresholds={"control_accuracy": 0.0,
                                       "swap_consistency": 0.0})
    assert out["available"] is True
    assert out["n_control_pairs"] == 6
    assert out["skipped_corruptions"] == []
    assert out["skipped_splits"] == []
    assert out["control_accuracy"] is not None
    assert out["threshold_passed"] is True


def _make_single_voice_long_score(n_bars=12):
    """单声部 × n_bars 小节（>4 小节，切分有效；但无法构造平行五度）。"""
    from chopinote_bench.ir import Measure, Note, Score

    measures = []
    for i in range(1, n_bars + 1):
        m = Measure(number=i, time_signature=(4, 4),
                    key_signature="C_major", key_fifths=0, mode="major")
        m.notes.append(Note(pitch=60 + (i % 5), onset=0.0, duration=1.0,
                            duration_ticks=480, velocity=64, voice=2,
                            staff=1, is_rest=False, is_tie_start=False,
                            is_tie_stop=False))
        measures.append(m)
    return Score(measures=measures)


@pytest.mark.music21
def test_validate_judge_records_skipped_corruption():
    """单声部参考无法构造平行五度 → 记入 skipped，不计入 control_accuracy。"""
    fake = _FakeClient(answers=['{"winner":"A","confidence":0.9}'] * 64)
    pool = C.JudgePool({"providers": [{"name": "fake", "base_url": "x",
                                       "model": "m",
                                       "api_key_env": "X"}]},
                       client_factory=lambda _p: fake)
    refs = [_make_single_voice_long_score(), _make_single_voice_long_score()]
    out = V.validate_judge(pool, refs, sample_size=2,
                           thresholds={"control_accuracy": 0.0,
                                       "swap_consistency": 0.0})
    assert out["available"] is True
    assert out["skipped_splits"] == []
    # 每个 ref 只有 random_pitch / truncate 两种可构造 → 4 对
    assert out["n_control_pairs"] == 4
    skipped = out["skipped_corruptions"]
    assert len(skipped) == 2
    assert all(s["corruption"] == "parallel_fifths" for s in skipped)
    assert {s["seed_index"] for s in skipped} == {0, 1}


@pytest.mark.music21
def test_runner_l5_unavailable_without_key(monkeypatch):
    from chopinote_bench.judge import runner as JR

    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    parsed = [{"seed_id": "s1", "k": 0, "score": _make_score()}]
    seed_scores = {"s1": _make_score()}
    out = JR.evaluate_with_judge(parsed, seed_scores, [], None,
                                 judge_k=1, max_calls=0)
    assert out["available"] is False
    assert "missing_api_key" in out["reason"]


@pytest.mark.music21
def test_runner_l5_with_fake_client(monkeypatch):
    """有 available 的 provider 时，L5 正常产出绝对分与成对胜率。"""
    from chopinote_bench.judge import runner as JR
    from chopinote_bench.judge import client as C2

    abs_json = json.dumps({"scores": {k: 4 for k, _ in P.DIMENSIONS},
                           "rationale": "ok", "confidence": 0.8})
    pair_json = '{"winner":"A","confidence":0.7}'

    class FakeClient:
        name = "fake"
        model = "fake-model"
        cfg = {"temperature": 0.0}

        def available(self):
            return True

        def chat(self, messages):
            content = messages[-1]["content"]
            text = pair_json if '"winner"' in content else abs_json
            return C2.ChatResult(text=text, provider="fake",
                                 model="fake-model")

    monkeypatch.setattr(C2, "OpenAICompatibleClient", lambda p: FakeClient())
    parsed = [{"seed_id": "s1", "k": 0, "score": _make_score()}]
    seed_scores = {"s1": _make_score()}
    # 参考按 seed_id 配对（裸 list 无 seed 信息，不会进入成对比较）
    refs = {"scores": [_make_score()], "by_seed": {"s1": _make_score()},
            "mode": "paired"}
    out = JR.evaluate_with_judge(parsed, seed_scores, refs,
                                 None, judge_k=1, max_calls=0)
    assert out["available"] is True
    assert out["providers"] == ["fake"]
    assert out["absolute"]["harmonic_coherence"]["mean"] == 4.0
    assert out["pairwise"]["n"] >= 1
    assert out["pairwise"]["win_rate"] is not None
    assert out["reference_pairing"]["mode"] == "paired"
    assert out["reference_pairing"]["n_matched"] == 1
    assert out["reference_pairing"]["n_unmatched"] == 0


@pytest.mark.music21
def test_runner_respects_max_calls(monkeypatch):
    from chopinote_bench.judge import runner as JR
    from chopinote_bench.judge import client as C2

    class FakeClient:
        name = "fake"
        model = "m"
        cfg = {"temperature": 0.0}

        def available(self):
            return True

        def chat(self, messages):
            return C2.ChatResult(text='{"scores": {}, "rationale": "", '
                                      '"confidence": 0.0}', provider="fake",
                                 model="m")

    monkeypatch.setattr(C2, "OpenAICompatibleClient", lambda p: FakeClient())
    parsed = [{"seed_id": f"s{i}", "k": 0, "score": _make_score()}
              for i in range(5)]
    seed_scores = {f"s{i}": _make_score() for i in range(5)}
    out = JR.evaluate_with_judge(parsed, seed_scores, [_make_score()],
                                 None, judge_k=1, max_calls=2)
    assert out["available"] is True
    assert out["n_calls"] <= 2
    assert out["max_calls"] == 2

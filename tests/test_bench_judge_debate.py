"""Chopinote Bench — 多角色 / 辩论式裁判（v1.1，FakeClient，不发网络请求）。"""

import json

import pytest

from chopinote_bench.judge import client as C
from chopinote_bench.judge import debate as D
from chopinote_bench.judge import prompts as P


def _make_score(pitches=(60, 64, 67, 72)):
    from chopinote_bench.ir import Measure, Note, Score

    m = Measure(number=1, time_signature=(4, 4), key_signature="C_major",
                key_fifths=0, mode="major")
    m.notes = [Note(pitch=p, onset=i * 1.0, duration=1.0,
                    duration_ticks=480, velocity=64, voice=1, staff=1,
                    is_rest=False, is_tie_start=False, is_tie_stop=False)
               for i, p in enumerate(pitches)]
    return Score(measures=[m])


# ── prompts ─────────────────────────────────────────────────


def test_default_roles_exist():
    assert "general_public" in P.DEFAULT_ROLES
    assert "critic" in P.DEFAULT_ROLES


def test_build_role_pairwise_messages():
    msgs = P.build_role_pairwise_messages("seed", "A", "B", "critic")
    assert len(msgs) == 2
    assert "critic" in msgs[0]["content"].lower()
    assert '"winner"' in msgs[1]["content"]


def test_build_role_pairwise_unknown_role():
    with pytest.raises(ValueError):
        P.build_role_pairwise_messages("s", "a", "b", "nobody")


def test_build_debate_messages_includes_peers():
    msgs = P.build_debate_messages(
        "seed", "A", "B", "critic",
        [{"role": "general_public", "winner": "A", "rationale": "sounds ok"}])
    assert len(msgs) == 2
    assert "general_public" in msgs[1]["content"]
    assert '"winner"' in msgs[1]["content"]


def test_build_debate_no_peers():
    msgs = P.build_debate_messages("s", "a", "b", "critic", [])
    assert "no peer" in msgs[1]["content"].lower() or "peer" in msgs[1]["content"].lower()


# ── 辩论逻辑 ─────────────────────────────────────────────────


def test_majority():
    """W4.9: 多数票在统一的 gen_better/ref_better/tie 空间里聚合。

    旧实现只认 "A"/"B"/"tie"，而调用方传的是 `_normalize_to_gen_side`
    产出的 gen_better/ref_better —— 每一对都返回 "error"，辩论轮与
    win/tie/loss 汇总恒为 0。
    """
    assert D._majority(["gen_better", "gen_better", "ref_better"]) == "gen_better"
    assert D._majority(["tie", "tie", "gen_better"]) == "tie"
    assert D._majority(["ref_better", "gen_better"]) in ("gen_better", "ref_better")
    assert D._majority([]) == "error"
    assert D._majority(["A", "A", "B"]) == "error", "A/B 不是聚合层的标签空间"


def test_normalize_to_gen_side():
    assert D._normalize_to_gen_side("B", False) == "gen_better"
    assert D._normalize_to_gen_side("A", False) == "ref_better"
    assert D._normalize_to_gen_side("A", True) == "gen_better"
    assert D._normalize_to_gen_side("B", True) == "ref_better"
    assert D._normalize_to_gen_side("tie", False) == "tie"


def _make_pool(answers):
    class FakeClient:
        name = "fake"
        model = "fake-model"
        cfg = {"temperature": 0.0}

        def __init__(self, answers):
            self._answers = list(answers)
            self.calls = 0

        def available(self):
            return True

        def chat(self, messages):
            self.calls += 1
            text = (self._answers.pop(0) if self._answers
                    else '{"winner":"tie","confidence":0.5}')
            return C.ChatResult(text=text, provider="fake",
                                model="fake-model")

    fake = FakeClient(answers)
    pool = C.JudgePool(
        {"providers": [{"name": "fake", "base_url": "x", "model": "m",
                        "api_key_env": "X"}]},
        client_factory=lambda _p: fake)
    return pool, fake


def test_debate_no_reference(monkeypatch):
    """参考集为空 → 不可用（需要先注入 fake 池才能走到该分支）。"""
    pool, fake = _make_pool([])
    import chopinote_bench.judge.client as C2

    class _Pool:
        def __init__(self, config):
            self.clients = [fake]
            self.usage = C.JudgeUsage()

        def any_available(self):
            return True

        def judge(self, messages, cache=None):
            return [fake.chat(messages)]

    monkeypatch.setattr(C2, "JudgePool", _Pool)
    parsed = [{"seed_id": "s1", "k": 0, "score": _make_score()}]
    out = D.evaluate_debate(parsed, {"s1": _make_score()}, [], None)
    assert out["available"] is False
    assert out["reason"] == "no_reference_for_pairwise"


def test_debate_with_fake_answers(monkeypatch):
    # 4 次首轮（2 角色 × 2 方向）+ 2 次辩论 = 6 次调用
    answers = [
        '{"winner":"A","confidence":0.8}',   # 角色1 正向（A=ref → ref_better）
        '{"winner":"B","confidence":0.8}',   # 角色1 交换（B=ref → ref_better）
        '{"winner":"B","confidence":0.8}',   # 角色2 正向（B=gen → gen_better）
        '{"winner":"A","confidence":0.8}',   # 角色2 交换（A=gen → gen_better）
        '{"winner":"A","confidence":0.9}',   # 辩论 角色1
        '{"winner":"B","confidence":0.9}',   # 辩论 角色2
    ]
    pool, fake = _make_pool(answers)

    orig_factory = C.JudgePool

    class _Pool(orig_factory):
        def __init__(self, config, **kw):
            super().__init__(config, client_factory=lambda _p: fake)

    import chopinote_bench.judge.client as C2
    monkeypatch.setattr(C2, "JudgePool", _Pool)

    parsed = [{"seed_id": "s1", "k": 0, "score": _make_score()}]
    seed_scores = {"s1": _make_score()}
    refs = {"scores": [_make_score()], "by_seed": {"s1": _make_score()},
            "mode": "paired"}
    out = D.evaluate_debate(parsed, seed_scores, refs, None,
                            debate_rounds=1, roles=["general_public", "critic"])
    assert out["available"] is True
    assert out["roles"] == ["general_public", "critic"]
    assert out["n_calls"] >= 4
    assert "pairwise" in out
    assert "by_role" in out
    assert set(out["by_role"]) == {"general_public", "critic"}
    assert out["debate"]["rounds"] == 1
    assert out["debate"]["n_pairs"] == 1
    assert out["reference_pairing"]["n_matched"] == 1


def test_debate_unavailable_without_key(monkeypatch):
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    parsed = [{"seed_id": "s1", "k": 0, "score": _make_score()}]
    out = D.evaluate_debate(parsed, {"s1": _make_score()},
                            [_make_score()], None)
    assert out["available"] is False
    assert out["reason"] == "missing_api_key"

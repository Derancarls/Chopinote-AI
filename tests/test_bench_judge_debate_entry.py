"""Chopinote Bench — ``evaluate_with_judge(debate=True)`` 入口级回归测试。

修复前：Debate 分支在 ``absolute`` 赋值之前就 ``return _finish_l5(..., absolute, ...)``，
真实入口一跑就 ``UnboundLocalError``；同时 ``evaluate_debate`` 内层 pool 的 token usage
没有并入外层，Debate 的 API 消耗在最终报告里全部丢失。

这些测试**只走 ``evaluate_with_judge`` 真实入口**（不直接调 ``evaluate_debate``），
用会统计调用量与 usage 的 FakeClient 断言：分支可完整执行、absolute 来自真实打分、
debate 结构完整、usage 合计等于实际调用之和、异常按现有约定返回 available:false。
**不发真实网络请求**。
"""

import json

import pytest

from chopinote_bench.ir import Measure, Note, Score
from chopinote_bench.judge import client as C
from chopinote_bench.judge import runner as JR
from chopinote_bench.judge import cache as CACHE
from chopinote_bench.judge.prompts import DIMENSIONS

pytestmark = pytest.mark.music21


# ── fixture ───────────────────────────────────────────────────


def _score(base: int) -> Score:
    m = Measure(number=1, time_signature=(4, 4), key_signature="C_major",
                key_fifths=0, mode="major")
    m.notes = [Note(pitch=base + i, onset=i * 1.0, duration=1.0,
                    duration_ticks=480, velocity=64, voice=1, staff=1,
                    is_rest=False, is_tie_start=False, is_tie_stop=False)
               for i in range(4)]
    return Score(measures=[m])


class _UsageClient:
    """每次调用固定消耗 (10 prompt, 5 completion) token，并记录调用类型。"""

    def __init__(self, abs_score: int = 4, winner: str = "A"):
        self.name = "fake"
        self.model = "fake-model"
        self.cfg = {"temperature": 0.0}
        self._abs_score = abs_score
        self._winner = winner
        self.abs_calls = 0
        self.pair_calls = 0

    def available(self):
        return True

    def chat(self, messages):
        content = messages[-1]["content"]
        if '"winner"' in content:
            self.pair_calls += 1
            text = json.dumps({"winner": self._winner, "confidence": 0.8})
        else:
            self.abs_calls += 1
            text = json.dumps({
                "scores": {k: self._abs_score for k, _ in DIMENSIONS},
                "rationale": "ok", "confidence": 0.8})
        return C.ChatResult(text=text, usage={"prompt_tokens": 10,
                                              "completion_tokens": 5},
                            provider=self.name, model=self.model)

    @property
    def calls(self):
        return self.abs_calls + self.pair_calls


@pytest.fixture
def usage_pool(monkeypatch):
    """替换 JudgePool：外层与 evaluate_debate 内层共用同一个 FakeClient。

    返回 ``(make_client)``，调用方拿到 client 后可读 abs_calls / pair_calls。
    JudgeCache 置 None，避免磁盘缓存让调用数失真。
    """
    monkeypatch.setattr(CACHE, "JudgeCache", lambda *a, **k: None)

    def _install(abs_score: int = 4, winner: str = "A") -> _UsageClient:
        client = _UsageClient(abs_score, winner)

        class _Pool:
            def __init__(self, config, **kw):
                self.clients = [client]
                self.usage = C.JudgeUsage()

            def any_available(self):
                return True

            def judge(self, messages, cache=None):
                # 与真实 JudgePool.judge 一致：累加每条结果的 usage
                r = client.chat(messages)
                self.usage.add(C.JudgeUsage(
                    prompt_tokens=int(r.usage.get("prompt_tokens", 0)),
                    completion_tokens=int(r.usage.get("completion_tokens", 0))))
                return [r]

        monkeypatch.setattr(C, "JudgePool", _Pool)
        return client

    return _install


def _refs(seed_ids, base_of):
    by_seed = {sid: _score(base_of[sid]) for sid in seed_ids}
    return {"scores": list(by_seed.values()), "by_seed": by_seed,
            "mode": "paired"}


# ── 入口可执行 ───────────────────────────────────────────────


def test_debate_entry_runs_without_unbound_local(usage_pool):
    client = usage_pool()
    refs = _refs(["s1"], {"s1": 60})
    parsed = [{"seed_id": "s1", "k": 0, "score": _score(50)}]
    out = JR.evaluate_with_judge(parsed, {"s1": _score(40)}, refs, None,
                                 judge_k=1, max_calls=0, debate=True)
    # 修复前这里直接 UnboundLocalError
    assert out["available"] is True
    assert out["n_calls"] == client.calls == 7   # 1 abs + 2 roles×2 swap + 2 debate
    assert client.abs_calls == 1
    assert client.pair_calls == 6


def test_debate_entry_absolute_is_real_score_not_default(usage_pool):
    """absolute 必须来自真实打分（这里 2 分），不能是占位 0 或 3。"""
    client = usage_pool(abs_score=2)
    refs = _refs(["s1"], {"s1": 60})
    parsed = [{"seed_id": "s1", "k": 0, "score": _score(50)}]
    out = JR.evaluate_with_judge(parsed, {"s1": _score(40)}, refs, None,
                                 judge_k=1, max_calls=0, debate=True)
    assert client.abs_calls == 1
    for d, _ in DIMENSIONS:
        assert out["absolute"][d] == {"mean": 2.0, "std": 0.0, "n": 1}
    assert out["absolute_errors"] == 0


def test_debate_entry_structure_complete(usage_pool):
    usage_pool()
    refs = _refs(["s1", "s2"], {"s1": 60, "s2": 72})
    parsed = [{"seed_id": sid, "k": 0, "score": _score(50 + i)}
              for i, sid in enumerate(["s2", "s1"])]
    seed_scores = {sid: _score(40) for sid in ("s1", "s2")}
    out = JR.evaluate_with_judge(parsed, seed_scores, refs, None,
                                 judge_k=1, max_calls=0, debate=True)
    for key in ("available", "providers", "n_calls", "max_calls", "absolute",
                "absolute_errors", "pairwise", "rationales_sample", "usage",
                "debate", "reference_pairing"):
        assert key in out, key
    deb = out["debate"]
    assert set(deb) == {"roles", "by_role", "debate"}
    assert deb["roles"] and set(deb["by_role"]) == set(deb["roles"])
    assert deb["debate"]["rounds"] == 1
    assert deb["debate"]["n_pairs"] == 2
    for role, st in deb["by_role"].items():
        assert st["n"] == 2
        assert st["win"] + st["tie"] + st["loss"] == 2
    assert out["pairwise"]["n"] == 2
    assert out["pairwise"]["win_rate"] is not None
    assert out["reference_pairing"]["n_matched"] == 2


# ── Usage 汇总 ────────────────────────────────────────────────


def test_debate_entry_usage_includes_debate_calls(usage_pool):
    """外层 usage 必须 = 绝对打分 + 全部辩论调用的 token 总和。"""
    client = usage_pool()
    refs = _refs(["s1"], {"s1": 60})
    parsed = [{"seed_id": "s1", "k": 0, "score": _score(50)}]
    out = JR.evaluate_with_judge(parsed, {"s1": _score(40)}, refs, None,
                                 judge_k=1, max_calls=0, debate=True)
    n = client.calls
    assert n == out["n_calls"]
    # 修复前这里只有 1 次绝对打分的 (10, 5)，辩论的 6 次 (60, 30) 丢失
    assert out["usage"] == {"prompt_tokens": 10 * n,
                            "completion_tokens": 5 * n}


def test_debate_entry_usage_across_multiple_seeds(usage_pool):
    client = usage_pool()
    refs = _refs(["s1", "s2", "s3"], {"s1": 60, "s2": 72, "s3": 84})
    parsed = [{"seed_id": sid, "k": 0, "score": _score(50 + i)}
              for i, sid in enumerate(["s3", "s1", "s2"])]
    seed_scores = {sid: _score(40) for sid in ("s1", "s2", "s3")}
    out = JR.evaluate_with_judge(parsed, seed_scores, refs, None,
                                 judge_k=1, max_calls=0, debate=True)
    n = client.calls
    assert n == out["n_calls"]
    assert out["usage"]["prompt_tokens"] == 10 * n
    assert out["usage"]["completion_tokens"] == 5 * n


def test_debate_entry_providers_merged(usage_pool, monkeypatch):
    """辩论侧若出现外层没有的 provider 名，providers 列表应取并集。"""
    client = usage_pool()
    refs = _refs(["s1"], {"s1": 60})
    parsed = [{"seed_id": "s1", "k": 0, "score": _score(50)}]

    import chopinote_bench.judge.debate as D
    orig = D.evaluate_debate

    def fake_debate(*a, **kw):
        r = orig(*a, **kw)
        if r.get("available"):
            r["providers"] = list(r["providers"]) + ["debate_only_provider"]
        return r

    monkeypatch.setattr(D, "evaluate_debate", fake_debate)
    out = JR.evaluate_with_judge(parsed, {"s1": _score(40)}, refs, None,
                                 judge_k=1, max_calls=0, debate=True)
    assert "fake" in out["providers"]
    assert "debate_only_provider" in out["providers"]
    assert client.calls == out["n_calls"]


# ── 异常处理约定 ─────────────────────────────────────────────


def test_debate_entry_unavailable_when_debate_has_no_key(monkeypatch):
    """辩论模块因缺 key 不可用时，入口仍应返回可用的 L5（绝对分保留）。"""
    monkeypatch.setattr(CACHE, "JudgeCache", lambda *a, **k: None)
    client = _UsageClient()

    class _Pool:
        def __init__(self, config, **kw):
            self.clients = [client]
            self.usage = C.JudgeUsage()

        def any_available(self):
            return True

        def judge(self, messages, cache=None):
            r = client.chat(messages)
            self.usage.add(C.JudgeUsage(
                prompt_tokens=int(r.usage.get("prompt_tokens", 0)),
                completion_tokens=int(r.usage.get("completion_tokens", 0))))
            return [r]

    monkeypatch.setattr(C, "JudgePool", _Pool)
    import chopinote_bench.judge.debate as D

    def unavailable(*a, **kw):
        return {"available": False, "reason": "missing_api_key",
                "providers": ["gone"]}

    monkeypatch.setattr(D, "evaluate_debate", unavailable)
    refs = _refs(["s1"], {"s1": 60})
    parsed = [{"seed_id": "s1", "k": 0, "score": _score(50)}]
    out = JR.evaluate_with_judge(parsed, {"s1": _score(40)}, refs, None,
                                 judge_k=1, max_calls=0, debate=True)
    # 现有约定：辩论不可用 → 不伪造成对结果，absolute 仍然真实
    assert out["available"] is True
    assert out["absolute"]["harmonic_coherence"]["n"] == 1
    assert out["pairwise"]["n"] == 0
    assert out["pairwise"]["win_rate"] is None
    assert "debate" not in out
    assert out["usage"] == {"prompt_tokens": 10, "completion_tokens": 5}


def test_debate_entry_unavailable_when_no_reference(usage_pool):
    """没有可配对的参考 → 不进入辩论，也不伪造成对结果。"""
    client = usage_pool()
    refs = _refs(["other"], {"other": 60})
    parsed = [{"seed_id": "s1", "k": 0, "score": _score(50)}]
    out = JR.evaluate_with_judge(parsed, {"s1": _score(40)}, refs, None,
                                 judge_k=1, max_calls=0, debate=True)
    assert out["available"] is True
    assert out["pairwise"]["n"] == 0
    assert out["reference_pairing"]["unmatched_seed_ids"] == ["s1"]
    assert out["absolute"]["harmonic_coherence"]["n"] == 1
    assert client.pair_calls == 0
    assert out["usage"] == {"prompt_tokens": 10, "completion_tokens": 5}


def test_debate_entry_respects_max_calls(usage_pool):
    """max_calls 覆盖绝对打分 + 辩论全部调用。"""
    client = usage_pool()
    refs = _refs(["s1"], {"s1": 60})
    parsed = [{"seed_id": "s1", "k": 0, "score": _score(50)}]
    out = JR.evaluate_with_judge(parsed, {"s1": _score(40)}, refs, None,
                                 judge_k=1, max_calls=3, debate=True)
    assert out["n_calls"] <= 3
    assert client.calls == out["n_calls"]
    assert out["max_calls"] == 3


# ── 普通 Pairwise 路径不受影响 ───────────────────────────────


def test_single_pairwise_path_unchanged(usage_pool):
    client = usage_pool()
    refs = _refs(["s1", "s2"], {"s1": 60, "s2": 72})
    parsed = [{"seed_id": "s1", "k": 0, "score": _score(50)},
              {"seed_id": "s2", "k": 0, "score": _score(51)}]
    seed_scores = {sid: _score(40) for sid in ("s1", "s2")}
    out = JR.evaluate_with_judge(parsed, seed_scores, refs, None,
                                 judge_k=1, max_calls=0, debate=False)
    # 2 abs + 2 items × 2 swap
    assert client.abs_calls == 2 and client.pair_calls == 4
    assert out["n_calls"] == 6
    assert out["usage"] == {"prompt_tokens": 60, "completion_tokens": 30}
    assert out["absolute"]["harmonic_coherence"] == {"mean": 4.0, "std": 0.0,
                                                     "n": 2}
    assert out["pairwise"]["n"] == 2
    assert "debate" not in out


def test_debate_and_single_share_same_absolute(usage_pool):
    """同一输入下，debate 与普通路径的 absolute 必须一致（都来自真实打分）。"""
    client_a = usage_pool(abs_score=3)
    refs = _refs(["s1"], {"s1": 60})
    parsed = [{"seed_id": "s1", "k": 0, "score": _score(50)}]
    seed_scores = {"s1": _score(40)}
    single = JR.evaluate_with_judge(parsed, seed_scores, refs, None,
                                    judge_k=1, max_calls=0, debate=False)
    client_b = usage_pool(abs_score=3)
    debate = JR.evaluate_with_judge(parsed, seed_scores, refs, None,
                                    judge_k=1, max_calls=0, debate=True)
    assert single["absolute"] == debate["absolute"]
    assert client_a.abs_calls == client_b.abs_calls == 1

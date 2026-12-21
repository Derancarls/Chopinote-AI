"""Chopinote Bench — L5 参考续写按 seed_id 配对（回归测试）。

修复前：``_load_reference_scores`` 丢弃 manifest 的 ``seed_id``，两个裁判都用
``refs[idx % len(refs)]`` 按列表位置取参考，顺序一变就交叉配对。

这些测试不验证「返回数量」，而是让 FakeClient 记录每次成对调用里实际出现的
参考 ABC，再断言每个 generated item 用到的参考正是它自己 seed_id 的那一条。
**不发真实网络请求**。
"""

import json

import pytest

from chopinote_bench.ir import Measure, Note, Score

pytestmark = pytest.mark.music21


# ── fixture ───────────────────────────────────────────────────


def _score_with_pitch(base: int) -> Score:
    """构造一首音高完全由 ``base`` 决定的单小节乐谱（用于区分不同 seed）。"""
    m = Measure(number=1, time_signature=(4, 4), key_signature="C_major",
                key_fifths=0, mode="major")
    m.notes = [Note(pitch=base + i, onset=i * 1.0, duration=1.0,
                    duration_ticks=480, velocity=64, voice=1, staff=1,
                    is_rest=False, is_tie_start=False, is_tie_stop=False)
               for i in range(4)]
    return Score(measures=[m])


def _abc_of(score) -> str:
    from chopinote_bench.notation import score_to_abc
    return score_to_abc(score)


class _RecordingClient:
    """记录每次成对 prompt 里 A/B 文本的假客户端。"""

    def __init__(self, pairwise_answer='{"winner":"tie","confidence":0.5}'):
        self.name = "fake"
        self.model = "fake-model"
        self.cfg = {"temperature": 0.0}
        self._pair = pairwise_answer
        self.pair_prompts: list[str] = []

    def available(self):
        return True

    def chat(self, messages):
        from chopinote_bench.judge.client import ChatResult
        content = messages[-1]["content"]
        if '"winner"' in content:
            self.pair_prompts.append(content)
            text = self._pair
        else:
            from chopinote_bench.judge.prompts import DIMENSIONS
            text = json.dumps({
                "scores": {k: 4 for k, _ in DIMENSIONS},
                "rationale": "", "confidence": 0.5})
        return ChatResult(text=text, provider=self.name, model=self.model)


@pytest.fixture
def recording_pool(monkeypatch):
    """把 JudgePool 换成只含一个 RecordingClient 的池；返回 (client, factory)。"""
    from chopinote_bench.judge import client as C

    def _install(answer='{"winner":"tie","confidence":0.5}'):
        client = _RecordingClient(answer)

        class _Pool:
            def __init__(self, config, **kw):
                self.clients = [client]
                self.usage = C.JudgeUsage()

            def any_available(self):
                return True

            def judge(self, messages, cache=None):
                return [client.chat(messages)]

        monkeypatch.setattr(C, "JudgePool", _Pool)
        return client

    return _install


def _refs(seed_ids, base_of):
    """构造 ``_load_reference_scores`` 形态的 references dict。"""
    by_seed = {sid: _score_with_pitch(base_of[sid]) for sid in seed_ids}
    return {"scores": list(by_seed.values()), "by_seed": by_seed,
            "mode": "paired"}


def _which_ref_in_prompt(prompt: str, refs_abc: dict) -> set:
    """返回 prompt 中出现过的 reference seed_id 集合（应恰好 1 个）。"""
    return {sid for sid, abc in refs_abc.items() if abc in prompt}


# ── pair_with_references 纯函数 ───────────────────────────────


def test_pairing_is_independent_of_order_and_k():
    from chopinote_bench.judge.runner import pair_with_references

    refs = _refs(["s1", "s2", "s3"], {"s1": 60, "s2": 72, "s3": 84})
    parsed = [
        {"seed_id": "s3", "k": 2, "score": _score_with_pitch(40)},
        {"seed_id": "s1", "k": 1, "score": _score_with_pitch(41)},
        {"seed_id": "s2", "k": 0, "score": _score_with_pitch(42)},
        {"seed_id": "s1", "k": 0, "score": _score_with_pitch(43)},
        {"seed_id": "s3", "k": 0, "score": _score_with_pitch(44)},
    ]
    pairs, summary = pair_with_references(parsed, refs)
    assert [(p["item"]["seed_id"], p["item"]["k"], p["ref_seed_id"])
            for p in pairs] == [
        ("s3", 2, "s3"), ("s1", 1, "s1"), ("s2", 0, "s2"),
        ("s1", 0, "s1"), ("s3", 0, "s3")]
    for p in pairs:
        # 参考 object 本身也必须是对应 seed 的
        assert p["ref"] is refs["by_seed"][p["item"]["seed_id"]]
    assert summary == {"n_total": 5, "n_matched": 5, "n_unmatched": 0,
                       "n_missing_seed": 0, "unmatched_seed_ids": [],
                       "mode": "paired"}


def test_pairing_marks_missing_reference_without_borrowing():
    from chopinote_bench.judge.runner import pair_with_references

    # s2 没有参考；只有 s1 / s3 有
    refs = _refs(["s1", "s3"], {"s1": 60, "s3": 84})
    parsed = [
        {"seed_id": "s1", "k": 0, "score": _score_with_pitch(40)},
        {"seed_id": "s2", "k": 0, "score": _score_with_pitch(41)},
        {"seed_id": "s2", "k": 1, "score": _score_with_pitch(42)},
        {"seed_id": "s3", "k": 0, "score": _score_with_pitch(43)},
    ]
    pairs, summary = pair_with_references(parsed, refs)
    assert [p["item"]["seed_id"] for p in pairs] == ["s1", "s3"]
    assert all(p["ref_seed_id"] != "s2" for p in pairs)
    assert summary["n_unmatched"] == 2
    assert summary["unmatched_seed_ids"] == ["s2"]
    assert summary["mode"] == "paired"


def test_bare_list_is_unpaired_and_never_pairs():
    """裸 list 没有 seed 信息：不能伪装成严格配对，必须 unpaired + 0 匹配。"""
    from chopinote_bench.judge.runner import pair_with_references

    parsed = [{"seed_id": "s1", "k": 0, "score": _score_with_pitch(40)}]
    pairs, summary = pair_with_references(parsed, [_score_with_pitch(60)])
    assert pairs == []
    assert summary["mode"] == "unpaired"
    assert summary["n_matched"] == 0
    assert summary["n_unmatched"] == 1
    assert summary["unmatched_seed_ids"] == ["s1"]


# ── _load_reference_scores 保留 seed_id ───────────────────────


def test_load_reference_scores_keeps_seed_mapping(tmp_path):
    from chopinote_bench.runner import _load_reference_scores
    from chopinote_bench.synthetic import write_musicxml

    # manifest 顺序故意与 seed_id 排序相反
    entries = []
    for sid, base in (("zeta", 84), ("alpha", 60), ("mid", 72)):
        p = tmp_path / f"{sid}.musicxml"
        write_musicxml(_score_with_pitch(base), p)
        entries.append({"seed_id": sid, "reference_file": f"{sid}.musicxml",
                        "source": "test", "bars": 4,
                        "strata": {"key": "C", "mode": "major",
                                   "time_signature": "4/4",
                                   "texture": "arpeggio", "density": "medium"},
                        "license": "CC0", "attribution": "", "sha256": ""})
    manifest = tmp_path / "reference_manifest.jsonl"
    manifest.write_text("\n".join(json.dumps(e) for e in entries),
                        encoding="utf-8")

    refs = _load_reference_scores(manifest, None)
    assert refs["mode"] == "paired"
    assert set(refs["by_seed"]) == {"zeta", "alpha", "mid"}
    assert len(refs["scores"]) == 3
    # by_seed 的映射必须与 seed 对应，而不是与 manifest 行序对应
    assert _abc_of(refs["by_seed"]["alpha"]) == _abc_of(_score_with_pitch(60))
    assert _abc_of(refs["by_seed"]["zeta"]) == _abc_of(_score_with_pitch(84))


def test_load_reference_corpus_is_unpaired(tmp_path):
    from chopinote_bench.runner import _load_reference_scores
    from chopinote_bench.synthetic import write_musicxml

    sub = tmp_path / "corpus"
    sub.mkdir()
    for base in (60, 72):
        write_musicxml(_score_with_pitch(base), sub / f"{base}.musicxml")
    refs = _load_reference_scores(None, sub)
    assert refs["mode"] == "unpaired"
    assert refs["by_seed"] == {}
    assert len(refs["scores"]) == 2


# ── 普通裁判：实际使用的参考 seed ─────────────────────────────


def test_single_judge_uses_reference_of_own_seed(recording_pool):
    from chopinote_bench.judge import runner as JR

    client = recording_pool()
    refs = _refs(["s1", "s2", "s3"], {"s1": 60, "s2": 72, "s3": 84})
    refs_abc = {sid: _abc_of(sc) for sid, sc in refs["by_seed"].items()}
    # generated 顺序打乱 + 每个 seed 多个 k
    parsed = [
        {"seed_id": "s2", "k": 1, "score": _score_with_pitch(50)},
        {"seed_id": "s3", "k": 0, "score": _score_with_pitch(51)},
        {"seed_id": "s1", "k": 0, "score": _score_with_pitch(52)},
        {"seed_id": "s2", "k": 0, "score": _score_with_pitch(53)},
        {"seed_id": "s1", "k": 1, "score": _score_with_pitch(54)},
    ]
    seed_scores = {sid: _score_with_pitch(40) for sid in ("s1", "s2", "s3")}

    out = JR.evaluate_with_judge(parsed, seed_scores, refs, None,
                                 judge_k=1, max_calls=0)
    assert out["available"] is True
    assert out["reference_pairing"]["n_matched"] == 5
    assert out["reference_pairing"]["n_unmatched"] == 0

    # 每对 A/B 双向各一次 → 恰好 2 条 prompt / item；每条 prompt 只含 1 个参考
    assert len(client.pair_prompts) == 2 * len(parsed)
    used: dict[tuple, set] = {}
    # prompt 顺序 = pairs 顺序（s2k1, s3k0, s1k0, s2k0, s1k1）
    order = [("s2", 1), ("s3", 0), ("s1", 0), ("s2", 0), ("s1", 1)]
    for i, key in enumerate(order):
        seen = set()
        for prompt in client.pair_prompts[2 * i: 2 * i + 2]:
            hit = _which_ref_in_prompt(prompt, refs_abc)
            assert len(hit) == 1, (key, hit)
            seen |= hit
        used[key] = seen
    assert used == {("s2", 1): {"s2"}, ("s3", 0): {"s3"}, ("s1", 0): {"s1"},
                    ("s2", 0): {"s2"}, ("s1", 1): {"s1"}}
    # 任何 s1 的样本都没碰过 s2/s3 的参考
    for (sid, _k), seen in used.items():
        assert seen == {sid}


def test_single_judge_skips_seed_without_reference(recording_pool):
    from chopinote_bench.judge import runner as JR

    client = recording_pool()
    refs = _refs(["s1", "s3"], {"s1": 60, "s3": 84})   # s2 缺参考
    refs_abc = {sid: _abc_of(sc) for sid, sc in refs["by_seed"].items()}
    parsed = [
        {"seed_id": "s1", "k": 0, "score": _score_with_pitch(50)},
        {"seed_id": "s2", "k": 0, "score": _score_with_pitch(51)},
        {"seed_id": "s3", "k": 0, "score": _score_with_pitch(52)},
    ]
    seed_scores = {sid: _score_with_pitch(40) for sid in ("s1", "s2", "s3")}

    out = JR.evaluate_with_judge(parsed, seed_scores, refs, None,
                                 judge_k=1, max_calls=0)
    rp = out["reference_pairing"]
    assert rp["n_matched"] == 2 and rp["n_unmatched"] == 1
    assert rp["unmatched_seed_ids"] == ["s2"]
    assert out["pairwise"]["n"] == 2
    assert len(client.pair_prompts) == 4
    # 缺参考的 s2 不能借用 s1/s3 的参考：prompt 中出现的参考只能是 s1 或 s3，
    # 且恰好各 2 条
    seen = [_which_ref_in_prompt(p, refs_abc) for p in client.pair_prompts]
    assert all(len(s) == 1 for s in seen)
    assert sum(1 for s in seen if s == {"s1"}) == 2
    assert sum(1 for s in seen if s == {"s3"}) == 2


def test_single_judge_no_cross_matching_between_seeds(recording_pool):
    """修复前 ``refs[idx % len(refs)]`` 会把 s1 的样本配到别的参考。"""
    from chopinote_bench.judge import runner as JR

    client = recording_pool()
    # by_seed 顺序与 parsed 顺序完全相反，取模配对必然交叉
    refs = _refs(["s3", "s2", "s1"], {"s1": 60, "s2": 72, "s3": 84})
    refs_abc = {sid: _abc_of(sc) for sid, sc in refs["by_seed"].items()}
    parsed = [{"seed_id": sid, "k": 0, "score": _score_with_pitch(50 + i)}
              for i, sid in enumerate(["s1", "s2", "s3"])]
    seed_scores = {sid: _score_with_pitch(40) for sid in ("s1", "s2", "s3")}

    JR.evaluate_with_judge(parsed, seed_scores, refs, None,
                           judge_k=1, max_calls=0)
    for i, sid in enumerate(["s1", "s2", "s3"]):
        for prompt in client.pair_prompts[2 * i: 2 * i + 2]:
            assert _which_ref_in_prompt(prompt, refs_abc) == {sid}


# ── 辩论裁判：与普通裁判同一匹配规则 ──────────────────────────


def test_debate_judge_uses_reference_of_own_seed(recording_pool):
    from chopinote_bench.judge import debate as D

    client = recording_pool()
    roles = ["general_public", "critic"]
    refs = _refs(["s1", "s2", "s3"], {"s1": 60, "s2": 72, "s3": 84})
    refs_abc = {sid: _abc_of(sc) for sid, sc in refs["by_seed"].items()}
    parsed = [
        {"seed_id": "s3", "k": 0, "score": _score_with_pitch(50)},
        {"seed_id": "s1", "k": 1, "score": _score_with_pitch(51)},
        {"seed_id": "s2", "k": 0, "score": _score_with_pitch(52)},
    ]
    seed_scores = {sid: _score_with_pitch(40) for sid in ("s1", "s2", "s3")}

    out = D.evaluate_debate(parsed, seed_scores, refs, None,
                            debate_rounds=0, roles=roles)
    assert out["available"] is True
    assert out["reference_pairing"]["n_matched"] == 3
    assert out["reference_pairing"]["mode"] == "paired"
    # 首轮：每对 2 方向 × len(roles) 个角色 = 4 条 prompt / item
    assert len(client.pair_prompts) == 4 * len(parsed)
    for i, sid in enumerate(["s3", "s1", "s2"]):
        for prompt in client.pair_prompts[4 * i: 4 * i + 4]:
            assert _which_ref_in_prompt(prompt, refs_abc) == {sid}


def test_debate_judge_skips_seed_without_reference(recording_pool):
    from chopinote_bench.judge import debate as D

    client = recording_pool()
    refs = _refs(["s1", "s3"], {"s1": 60, "s3": 84})   # s2 缺参考
    parsed = [
        {"seed_id": "s1", "k": 0, "score": _score_with_pitch(50)},
        {"seed_id": "s2", "k": 0, "score": _score_with_pitch(51)},
        {"seed_id": "s3", "k": 0, "score": _score_with_pitch(52)},
    ]
    seed_scores = {sid: _score_with_pitch(40) for sid in ("s1", "s2", "s3")}
    out = D.evaluate_debate(parsed, seed_scores, refs, None,
                            debate_rounds=0, roles=["general_public"])
    rp = out["reference_pairing"]
    assert rp["n_matched"] == 2 and rp["unmatched_seed_ids"] == ["s2"]
    assert out["pairwise"]["n"] == 2
    assert len(client.pair_prompts) == 4   # 2 个匹配 × 2 方向 × 1 角色


def test_single_and_debate_use_identical_pairing(recording_pool):
    """两种裁判对同一输入必须产生相同的 (item → ref_seed_id) 映射。"""
    from chopinote_bench.judge import debate as D
    from chopinote_bench.judge import runner as JR

    recording_pool()
    refs = _refs(["s1", "s3"], {"s1": 60, "s3": 84})
    parsed = [
        {"seed_id": "s3", "k": 2, "score": _score_with_pitch(50)},
        {"seed_id": "s2", "k": 0, "score": _score_with_pitch(51)},
        {"seed_id": "s1", "k": 0, "score": _score_with_pitch(52)},
        {"seed_id": "s1", "k": 1, "score": _score_with_pitch(53)},
    ]
    seed_scores = {sid: _score_with_pitch(40) for sid in ("s1", "s2", "s3")}
    single = JR.evaluate_with_judge(parsed, seed_scores, refs, None,
                                    judge_k=1, max_calls=0)
    debate = D.evaluate_debate(parsed, seed_scores, refs, None,
                               debate_rounds=0, roles=["general_public"])
    assert single["reference_pairing"] == debate["reference_pairing"]
    assert single["reference_pairing"]["unmatched_seed_ids"] == ["s2"]
    assert single["reference_pairing"]["n_matched"] == 3


# ── K 变化 ─────────────────────────────────────────────────────


@pytest.mark.parametrize("k_per_seed", [1, 2, 3])
def test_pairing_holds_when_k_changes(recording_pool, k_per_seed):
    from chopinote_bench.judge import runner as JR

    client = recording_pool()
    seeds = ["s1", "s2"]
    refs = _refs(seeds, {"s1": 60, "s2": 72})
    refs_abc = {sid: _abc_of(sc) for sid, sc in refs["by_seed"].items()}
    parsed = [{"seed_id": sid, "k": k, "score": _score_with_pitch(50 + k)}
              for sid in reversed(seeds) for k in range(k_per_seed)]
    seed_scores = {sid: _score_with_pitch(40) for sid in seeds}

    out = JR.evaluate_with_judge(parsed, seed_scores, refs, None,
                                 judge_k=1, max_calls=0)
    n = len(parsed)
    assert out["reference_pairing"]["n_matched"] == n
    assert len(client.pair_prompts) == 2 * n
    for i, it in enumerate(parsed):
        for prompt in client.pair_prompts[2 * i: 2 * i + 2]:
            assert _which_ref_in_prompt(prompt, refs_abc) == {it["seed_id"]}


# ── 报告体现 unmatched / unpaired ─────────────────────────────


def test_report_renders_pairing_summary():
    from chopinote_bench.report import render_markdown

    report = {
        "meta": {"benchmark_version": "x"},
        "counts": {},
        "L1_legality": {}, "L2_distribution": {}, "L3_theory": {},
        "L4_continuation": {},
        "L5_judge": {
            "available": True, "providers": ["fake"], "n_calls": 4,
            "absolute": {}, "pairwise": {"win": 1, "tie": 0, "loss": 1, "n": 2},
            "reference_pairing": {
                "mode": "paired", "n_total": 3, "n_matched": 2,
                "n_unmatched": 1, "n_missing_seed": 0,
                "unmatched_seed_ids": ["s2"],
            },
        },
    }
    md = render_markdown(report)
    assert "严格配对" in md
    assert "匹配 2 / 总 3" in md
    assert "s2" in md

    report["L5_judge"]["reference_pairing"] = {
        "mode": "unpaired", "n_total": 1, "n_matched": 0, "n_unmatched": 1,
        "n_missing_seed": 0, "unmatched_seed_ids": ["s1"],
    }
    md = render_markdown(report)
    assert "非配对" in md
    assert "不构成" in md


# ── evaluate_submission 端到端：manifest → L5 ─────────────────


def test_evaluate_submission_pairs_by_seed_id_end_to_end(tmp_path, monkeypatch):
    """真实 manifest + 真实提交包 → L5 的配对统计与 meta.reference 都正确。

    manifest 行序与提交 outputs 顺序故意相反；s2 的参考缺失。
    """
    from chopinote_bench import baselines as BL
    from chopinote_bench import runner as R
    from chopinote_bench import synthetic as SYN
    from chopinote_bench.protocol import build_submission
    from chopinote_bench.score import load_score
    from chopinote_bench.seeds import sample_seeds, write_snapshot

    out = tmp_path / "e2e"
    out.mkdir()
    entries = SYN.build_synthetic_library(out / "seeds", n=3, seed="pair")
    snap = sample_seeds(entries, R.BENCHMARK_VERSION, "pair", n=3)
    snap_path = out / "snapshot.json"
    write_snapshot(snap, snap_path)
    seed_scores = {s["seed_id"]: load_score(out / "seeds" / s["file"])
                   for s in snap["selected"]}
    sids = list(seed_scores)

    outputs = []
    for i, (sid, sc) in enumerate(seed_scores.items()):
        # 声明顺序与 manifest 顺序相反
        order_sid = sids[len(sids) - 1 - i]
        p = out / f"{order_sid}__k0.musicxml"
        # 32 小节续写（与 demo 同款基线），才能通过 L1 的 bars_exact
        SYN.write_musicxml(BL.ngram_continuation(seed_scores[order_sid], 0), p)
        outputs.append((order_sid, 0, str(p)))
    bundle = build_submission(
        outputs, snap,
        {"model": "m", "checkpoint": "n/a", "code_commit": "n/a",
         "sample_config": {"temperature": 0.0, "top_k": 0, "k_samples": 1}},
        out / "submission", k_samples=1)

    # manifest：只给 sids[0] 与 sids[2] 参考，sids[1] 缺失
    ref_dir = out / "reference"
    ref_dir.mkdir()
    lines = []
    for sid in reversed(sids):
        if sid == sids[1]:
            continue
        SYN.write_musicxml(seed_scores[sid], ref_dir / f"{sid}.musicxml")
        lines.append(json.dumps({
            "seed_id": sid, "source": "synthetic",
            "file": f"{sid}.musicxml", "bars": 4,
            "strata": {"key": "C", "mode": "major", "time_signature": "4/4",
                       "texture": "arpeggio", "density": "medium"},
            "license": "CC0", "attribution": "", "sha256": "",
            "reference_file": f"{sid}.musicxml"}))
    manifest = ref_dir / "reference_manifest.jsonl"
    manifest.write_text("\n".join(lines), encoding="utf-8")

    # 注入记录型裁判池，断言每个 prompt 用到的参考
    from chopinote_bench.judge import client as C
    client = _RecordingClient()

    class _Pool:
        def __init__(self, config, **kw):
            self.clients = [client]
            self.usage = C.JudgeUsage()

        def any_available(self):
            return True

        def judge(self, messages, cache=None):
            return [client.chat(messages)]

    monkeypatch.setattr(C, "JudgePool", _Pool)

    rep = R.evaluate_submission(
        bundle, snap_path, seed_root=out / "seeds",
        reference_manifest=manifest, use_judge=True, judge_k=1,
        out_dir=out / "report", k_samples=1)

    meta_ref = rep["meta"]["reference"]
    assert meta_ref["pairing_mode"] == "paired"
    assert meta_ref["n_scores"] == 2
    assert meta_ref["n_seeds_with_reference"] == 2

    rp = rep["L5_judge"]["reference_pairing"]
    assert rp["mode"] == "paired"
    assert rp["n_total"] == 3 and rp["n_matched"] == 2
    assert rp["unmatched_seed_ids"] == [sids[1]]
    assert rep["L5_judge"]["pairwise"]["n"] == 2

    refs_abc = {sid: _abc_of(seed_scores[sid])
                for sid in sids if sid != sids[1]}
    seen = [_which_ref_in_prompt(p, refs_abc) for p in client.pair_prompts]
    assert all(len(s) == 1 for s in seen)
    assert sum(1 for s in seen if s == {sids[0]}) == 2
    assert sum(1 for s in seen if s == {sids[2]}) == 2

    md = (out / "report" / "report.md").read_text(encoding="utf-8")
    assert "严格配对" in md
    assert sids[1] in md

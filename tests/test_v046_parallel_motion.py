"""v0.4.6 — L3 平行五度/八度：事件级声部运动判定的独立测试。

覆盖（bench theory_rules 与 ABC constraints 共用语义）：
- 真平行五度 / 真平行八度 → 计数
- 持续同音（static）→ 不计数
- 斜向（oblique）、反向（contrary）、同向但音程改变（similar）→ 不计数
- 声部交叉：按声部身份而非「最低音」追踪
- 多声部复杂织体：只计真正平行的声部对
- 不同起音（onset）的声部：按共同发声事件比较
- 持续音 + 休止：不跨空档误判
- bench 与 ABC 两套实现的判定一致
"""

from __future__ import annotations

import pytest

from chopinote_bench.ir import Measure as BMeasure, Note as BNote, Score as BScore
from chopinote_bench.theory_rules import (
    check_parallel_fifths_score as bench_fifths,
    check_parallel_octaves_score as bench_octaves,
)

abc = pytest.importorskip('chopinote_abc.constraints')
ABCMeasure = pytest.importorskip('chopinote_abc.parser').Measure
ABCNote = pytest.importorskip('chopinote_abc.parser').Note
ABCScore = pytest.importorskip('chopinote_abc.parser').Score


# ── fixtures ────────────────────────────────────────────────────

def _bnote(pitch, voice, onset=0.0, duration=4.0, staff=1):
    return BNote(pitch=pitch, onset=onset, duration=duration,
                 duration_ticks=int(duration * 480), velocity=64,
                 voice=voice, staff=staff, is_rest=False,
                 is_tie_start=False, is_tie_stop=False)


def _ameasure_notes(entries):
    """entries: [(pitch, voice, onset, duration)]"""
    out = []
    for pitch, voice, onset, duration in entries:
        out.append(ABCNote(
            pitch=None if pitch is None else pitch, onset=onset,
            duration=duration, duration_ticks=int(duration * 480),
            velocity=64, voice=voice, staff=1,
            is_rest=pitch is None, is_tie_start=False, is_tie_stop=False))
    return out


def _bench_score(measures):
    """measures: list of list of (pitch, voice, onset, duration)."""
    out = []
    for i, entries in enumerate(measures, 1):
        out.append(BMeasure(
            number=i, time_signature=(4, 4), key_signature='C_major',
            key_fifths=0, mode='major',
            notes=[_bnote(*e) for e in entries]))
    return BScore(measures=out)


def _abc_score(measures):
    out = []
    for i, entries in enumerate(measures, 1):
        out.append(ABCMeasure(
            number=i, time_signature=(4, 4), key_signature='C_major',
            key_fifths=0, mode='major', notes=_ameasure_notes(entries)))
    return ABCScore(measures=out)


def _both(measures):
    """返回 (bench_fifths, bench_octaves, abc_fifths, abc_octaves)."""
    bs = _bench_score(measures)
    as_ = _abc_score(measures)
    return (bench_fifths(bs), bench_octaves(bs),
            abc.check_parallel_fifths_score(as_),
            abc.check_parallel_octaves_score(as_))


# ── 1. 真平行 ──────────────────────────────────────────────────

def test_true_parallel_fifth_counted_by_both():
    m = [
        [(48, 1, 0.0, 4.0), (55, 2, 0.0, 4.0)],   # 五度
        [(50, 1, 0.0, 4.0), (57, 2, 0.0, 4.0)],   # 同向上行 → 平行五度
        [(52, 1, 0.0, 4.0), (59, 2, 0.0, 4.0)],   # 再一处
    ]
    bf, bo, af, ao = _both(m)
    assert len(bf) == 2, f'bench 应计 2 处平行五度: {len(bf)}'
    assert len(af) == 2, f'ABC 应计 2 处平行五度: {len(af)}'
    assert len(bo) == 0 and len(ao) == 0


def test_true_parallel_octave_counted_by_both():
    m = [
        [(48, 1, 0.0, 4.0), (60, 2, 0.0, 4.0)],
        [(50, 1, 0.0, 4.0), (62, 2, 0.0, 4.0)],
    ]
    bf, bo, af, ao = _both(m)
    assert len(bf) == 0 and len(af) == 0
    assert len(bo) == 1, f'bench 应计 1 处平行八度: {len(bo)}'
    assert len(ao) == 1, f'ABC 应计 1 处平行八度: {len(ao)}'


# ── 2. 非平行运动不得计入 ──────────────────────────────────────

def test_static_sustained_notes_not_counted():
    """两声部整首都保持不动（持续五度）→ 不能算平行。"""
    m = [[(48, 1, 0.0, 4.0), (55, 2, 0.0, 4.0)]] * 4
    bf, bo, af, ao = _both(m)
    assert bf == [] and af == [], '持续五度被误判为平行五度'
    assert bo == [] and ao == [], '持续八度被误判为平行八度'


def test_oblique_motion_not_counted():
    """一声部为持续音、另一声部移动 → 斜向进行，不是平行。"""
    m = [
        [(48, 1, 0.0, 4.0), (55, 2, 0.0, 4.0)],
        [(48, 1, 0.0, 4.0), (57, 2, 0.0, 4.0)],   # 低音不动，高音动
        [(48, 1, 0.0, 4.0), (59, 2, 0.0, 4.0)],
    ]
    bf, bo, af, ao = _both(m)
    assert bf == [] and af == []


def test_contrary_motion_not_counted():
    """两声部反向移动但音程不变 → 反向进行，不是平行。"""
    m = [
        [(48, 1, 0.0, 4.0), (55, 2, 0.0, 4.0)],   # 五度
        [(50, 1, 0.0, 4.0), (53, 2, 0.0, 4.0)],   # 低音↑2 高音↓2 → 音程 3，不是 7
    ]
    bf, bo, af, ao = _both(m)
    assert bf == [] and af == []


def test_similar_motion_with_changed_interval_not_counted():
    m = [
        [(48, 1, 0.0, 4.0), (55, 2, 0.0, 4.0)],
        [(50, 1, 0.0, 4.0), (54, 2, 0.0, 4.0)],   # 同向但音程变为 4
    ]
    bf, bo, af, ao = _both(m)
    assert bf == [] and af == []


def test_contrary_with_constant_perfect_interval_not_counted():
    """两声部反向进行，音程始终保持纯五度（mod 12 仍为 7）—— 不是平行。"""
    m = [
        [(48, 1, 0.0, 4.0), (55, 2, 0.0, 4.0)],   # 7
        [(50, 1, 0.0, 4.0), (45, 2, 0.0, 4.0)],   # |50-45| = 5？需保持 7
    ]
    # 重新构造：低音 48→50（+2），高音 55→41（-14）：|50-41|=9... 
    # 用八度等价：音程 mod 12：低 48→50, 高 55→57? 同向。反向且 mod 12 == 7：
    # 低 48→50 (+2)，高 55→45 (-10)：|50-45|=5（不对）。
    # 低 48→50 (+2)，高 55→41 (-14)：|50-41|=9。
    # 正确构造：低 48→50 (+2)，高 55→41 是 -14 → 9。
    # 要 mod 12 == 7 且反向：低 +2 → 50，高 -2 → 53：|50-53|=3。
    # 所以反向时保持音程 mod 12 == 7 需要： (p2 - p1) ≡ 7 且 p2 减小 p1 增大 →
    # 差减少 4 → 不是 7。反向+恒定 mod 12 音程 7 不可能除非相差 12 的倍数。
    # 因此改为：低 48→60 (+12)，高 55→43 (-12)：音程 7 保持，反向。
    m = [
        [(48, 1, 0.0, 4.0), (55, 2, 0.0, 4.0)],
        [(60, 1, 0.0, 4.0), (43, 2, 0.0, 4.0)],
    ]
    bf, bo, af, ao = _both(m)
    assert bf == [] and af == [], '反向且音程不变被误判为平行'


# ── 3. 声部交叉 / 身份追踪 ─────────────────────────────────────

def test_voice_crossing_tracks_identity_not_lowest_note():
    """声部交叉：高音声部下行穿过低音声部。

    bar1: v1=48, v2=55（五度，v2 在上）
    bar2: v1=52 (↑4), v2=45 (↓10) → v2 穿过 v1；反向进行、音程仍为 7（mod 12），
          不是平行（不能因为音程没变就记为平行）。
    bar3: v1=54 (↑2), v2=47 (↑2) → 两声部同向上行、保持五度 → 平行五度（v2 在下）
    bar4: v1=56 (↑2), v2=49 (↑2) → 平行五度（v2 在下）
    结果：只有 bar2→bar3、bar3→bar4 两处平行五度。若按「每小节最低音」追踪
    声部，交叉后声部身份会互换，导致 bar3/bar4 的声部被错配。
    """
    m = [
        [(48, 1, 0.0, 4.0), (55, 2, 0.0, 4.0)],
        [(52, 1, 0.0, 4.0), (45, 2, 0.0, 4.0)],
        [(54, 1, 0.0, 4.0), (47, 2, 0.0, 4.0)],
        [(56, 1, 0.0, 4.0), (49, 2, 0.0, 4.0)],
    ]
    bf, bo, af, ao = _both(m)
    assert len(bf) == 2, f'bench 交叉后应计 2 处: {len(bf)}'
    assert len(af) == 2, f'ABC 交叉后应计 2 处: {len(af)}'
    assert sorted(v.measure for v in bf) == [3, 4]


def test_voice_crossing_does_not_create_false_parallel():
    """两声部交叉一次后保持不动 → 无平行。"""
    m = [
        [(48, 1, 0.0, 4.0), (55, 2, 0.0, 4.0)],
        [(50, 1, 0.0, 4.0), (53, 2, 0.0, 4.0)],
        [(50, 1, 0.0, 4.0), (53, 2, 0.0, 4.0)],
    ]
    bf, bo, af, ao = _both(m)
    assert bf == [] and af == []


# ── 4. 多声部复杂织体 ──────────────────────────────────────────

def test_multi_voice_complex_only_parallel_pairs_counted():
    """4 个声部：只有 v1/v2 做平行五度，其余声部不参与平行。"""
    m = [
        [(48, 1, 0.0, 4.0), (55, 2, 0.0, 4.0),
         (60, 3, 0.0, 4.0), (64, 4, 0.0, 4.0)],
        [(50, 1, 0.0, 4.0), (57, 2, 0.0, 4.0),
         (60, 3, 0.0, 4.0), (65, 4, 0.0, 4.0)],   # v1/v2 平移五度；
        # v3 保持不动、v4 移动 → oblique；v3/v4 不平行
    ]
    bf, bo, af, ao = _both(m)
    assert len(bf) == 1, f'仅 v1/v2 一对应计 1 处: {len(bf)}'
    assert len(af) == 1
    assert len(bo) == 0 and len(ao) == 0


# ── 5. 不同起音（onset） ───────────────────────────────────────

def test_different_onsets_uses_common_sounding_events():
    """两声部起音不同，但在共同发声音符点上是真平行 → 计入。"""
    # v1: onset 0 (d=2) 48；onset 2 (d=2) 50
    # v2: onset 1 (d=1) 55；onset 2 (d=2) 57
    # 共同比较点 t=0,1,2,...: t=0 只有 v1 → skip; t=1 v1=48,v2=55; t=2 v1=50,v2=57 → 平移五度
    m = [
        [(48, 1, 0.0, 2.0), (50, 1, 2.0, 2.0),
         (55, 2, 1.0, 1.0), (57, 2, 2.0, 2.0)],
    ]
    bf, bo, af, ao = _both(m)
    assert len(bf) == 1, f'共同发声点上的平移五度应计 1 处: {len(bf)}'
    assert len(af) == 1


def test_different_onsets_no_false_parallel():
    """起音错开，且音程变化 → 无平行。"""
    m = [
        [(48, 1, 0.0, 2.0), (49, 1, 2.0, 2.0),
         (55, 2, 1.0, 1.0), (60, 2, 2.0, 2.0)],
    ]
    bf, bo, af, ao = _both(m)
    assert bf == [] and af == []


# ── 6. 持续音 + 休止 ───────────────────────────────────────────

def test_sustained_note_against_moving_voice_not_counted():
    """一个声部持续整小节长音（sustained），另一个声部移动 → 斜向，不是平行。"""
    m = [
        [(48, 1, 0.0, 4.0), (55, 2, 0.0, 2.0), (57, 2, 2.0, 2.0)],
        [(48, 1, 0.0, 4.0), (59, 2, 0.0, 4.0)],
    ]
    bf, bo, af, ao = _both(m)
    # t=2 到 t=4 之间：v1=48 保持，v2 57→59 → oblique
    assert bf == [] and af == []


def test_rest_gap_prevents_false_parallel():
    """中间有一个声部休止的声部对不跨空档比较。"""
    m = [
        [(48, 1, 0.0, 2.0), (55, 2, 0.0, 2.0)],       # 五度
        [(48, 1, 2.0, 2.0)],                           # v2 这一小节前半休止（后面没音符）
        [(50, 1, 0.0, 4.0), (57, 2, 0.0, 4.0)],       # 五度，但与前面隔着空档
    ]
    bf, bo, af, ao = _both(m)
    # 空档（v2 没有发声音高）让 prev 重置，所以 bar1 与 bar3 之间不应被判平行
    assert bf == [] and af == [], '跨空档的声部对不应被判为平行'


def test_bench_and_abc_agree_on_all_patterns():
    patterns = [
        [[(48, 1, 0.0, 4.0), (55, 2, 0.0, 4.0)],
         [(50, 1, 0.0, 4.0), (57, 2, 0.0, 4.0)]],
        [[(48, 1, 0.0, 4.0), (55, 2, 0.0, 4.0)]] * 3,
        [[(48, 1, 0.0, 4.0), (55, 2, 0.0, 4.0)],
         [(50, 1, 0.0, 4.0), (53, 2, 0.0, 4.0)]],
    ]
    for m in patterns:
        bs = _bench_score(m)
        as_ = _abc_score(m)
        assert [(v.measure, v.rule) for v in bench_fifths(bs)] == \
               [(v.measure, v.rule) for v in
                abc.check_parallel_fifths_score(as_)], f'bench/ABC 不一致: {m}'
        assert [(v.measure, v.rule) for v in bench_octaves(bs)] == \
               [(v.measure, v.rule) for v in
                abc.check_parallel_octaves_score(as_)], f'bench/ABC 不一致: {m}'

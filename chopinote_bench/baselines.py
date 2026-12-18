"""基线生成器 —— 没有 baseline 的 benchmark 不算 benchmark。

提供：
- 随机合法序列（地板）：同调同拍号，随机合法音符
- 动机重复（简单模板拼接）：重复 seed 的动机并做级进移调
- 一阶马尔可夫（音程转移）：用 seed 自身的音程统计生成
- 合成参考（demo 用「真实续写」）

全部**确定性**（给定 seed_id 与配置 → 相同输出），并尽量落在合法约束内
（音域、拍容量、声部数 ≤ 4），以便评测比较的是「音乐质量」而不是「崩坏率」。
"""

from __future__ import annotations

import hashlib
import random

from .version import CONTINUATION_BARS, SAMPLES_PER_SEED

_EPS = 1e-6
_MAJOR_SCALE = (0, 2, 4, 5, 7, 9, 11)
_MINOR_SCALE = (0, 2, 3, 5, 7, 8, 10)


def _rng(seed_id: str, k: int, tag: str) -> random.Random:
    h = hashlib.sha256(f"{tag}|{seed_id}|{k}".encode("utf-8")).hexdigest()
    return random.Random(int(h[:16], 16))


def _tonic_pc(score) -> int:
    from .metrics.theory import _tonic_pc_of
    measures = getattr(score, "measures", []) or []
    for m in measures:
        ks = getattr(m, "key_signature", None)
        if ks:
            return _tonic_pc_of(ks)
    return 0


def _is_minor(score) -> bool:
    measures = getattr(score, "measures", []) or []
    for m in measures:
        mode = str(getattr(m, "mode", "") or "").lower()
        if mode:
            return mode.startswith("min")
        ks = getattr(m, "key_signature", None) or ""
        if ks:
            return ks.endswith("m") or "_minor" in ks
    return False


def _ts(score) -> tuple[int, int]:
    for m in getattr(score, "measures", []) or []:
        ts = getattr(m, "time_signature", None)
        if ts:
            return tuple(ts)
    return (4, 4)


def _cap(ts: tuple[int, int]) -> float:
    return ts[0] * 4.0 / ts[1]


def _key_str(score) -> str:
    for m in getattr(score, "measures", []) or []:
        ks = getattr(m, "key_signature", None)
        if ks:
            return str(ks).split("_")[0]
    return "C"


# ── 1) 随机合法序列 ───────────────────────────────────────────


def random_legal_continuation(seed_score, k: int = 0,
                              bars: int = CONTINUATION_BARS):
    """随机但合法：同调同拍号，音符在音域/时值/拍容量约束内。"""
    from chopinote_abc.parser import Measure, Note, Score

    rng = _rng("random", k, "baseline-random")
    tonic = _tonic_pc(seed_score)
    minor = _is_minor(seed_score)
    scale = _MINOR_SCALE if minor else _MAJOR_SCALE
    ts = _ts(seed_score)
    cap = _cap(ts)
    key_sig = _key_str(seed_score)
    mode = "minor" if minor else "major"

    measures: list[Measure] = []
    for i in range(bars):
        m = Measure(number=i + 1, time_signature=ts,
                    key_signature=f"{key_sig}_{mode}",
                    key_fifths=0, mode=mode)
        step = 1.0 if cap >= 2.0 else 0.5
        n_steps = max(1, int(cap / step))
        for j in range(n_steps):
            if rng.random() < 0.2:
                continue
            deg = rng.randrange(len(scale))
            pitch = 60 + tonic + scale[deg]
            # 偶尔加入和弦音
            pitches = [pitch]
            if rng.random() < 0.25:
                pitches.append(pitch + 4)
            for idx, p in enumerate(pitches):
                m.notes.append(Note(
                    pitch=p, onset=j * step, duration=step,
                    duration_ticks=int(step * 480), velocity=64,
                    voice=1 + idx, staff=1,
                    is_rest=False, is_tie_start=False, is_tie_stop=False))
        measures.append(m)
    return Score(measures=measures)


# ── 2) 动机重复 ──────────────────────────────────────────────


def motif_repeat_continuation(seed_score, k: int = 0,
                              bars: int = CONTINUATION_BARS):
    """重复 seed 的乐句并做级进移调（模板拼接基线）。"""
    from chopinote_abc.parser import Measure, Note, Score

    rng = _rng("motif", k, "baseline-motif")
    seed_measures = list(getattr(seed_score, "measures", []) or [])
    if not seed_measures:
        return random_legal_continuation(seed_score, k, bars)

    ts = _ts(seed_score)
    cap = _cap(ts)
    key_sig = _key_str(seed_score)
    mode = "minor" if _is_minor(seed_score) else "major"
    tonic = _tonic_pc(seed_score)

    measures: list[Measure] = []
    for i in range(bars):
        src = seed_measures[i % len(seed_measures)]
        shift = rng.choice((0, 2, -2, 3, -3))   # 级进移调
        m = Measure(number=i + 1, time_signature=ts,
                    key_signature=f"{key_sig}_{mode}",
                    key_fifths=0, mode=mode)
        for n in src.notes:
            if n.is_rest or n.pitch is None:
                continue
            pitch = max(21, min(108, int(n.pitch) + shift))
            onset = min(float(n.onset), max(0.0, cap - 0.25))
            dur = min(float(n.duration), cap - onset)
            if dur <= 0:
                continue
            m.notes.append(Note(
                pitch=pitch, onset=onset, duration=dur,
                duration_ticks=max(1, int(dur * 480)), velocity=64,
                voice=int(getattr(n, "voice", 1) or 1),
                staff=int(getattr(n, "staff", 1) or 1),
                is_rest=False, is_tie_start=False, is_tie_stop=False))
        measures.append(m)
    return Score(measures=measures)


# ── 3) 一阶马尔可夫（音程转移）──────────────────────────────────


def _seed_intervals(seed_score) -> list[int]:
    """从 seed 取同声部相邻音程（截到 [-5, 5] 级进范围外也保留）。"""
    seq: list[int] = []
    measures = list(getattr(seed_score, "measures", []) or [])
    for m in measures:
        for n in sorted(m.notes, key=lambda x: float(x.onset)):
            if n.is_rest or n.pitch is None:
                continue
            seq.append(int(n.pitch))
    return [seq[i + 1] - seq[i] for i in range(len(seq) - 1)]


def ngram_continuation(seed_score, k: int = 0,
                       bars: int = CONTINUATION_BARS):
    """一阶音程马尔可夫：用 seed 的音程分布生成（训练语料缺省 = seed 自身）。"""
    from chopinote_abc.parser import Measure, Note, Score

    rng = _rng("ngram", k, "baseline-ngram")
    ivs = _seed_intervals(seed_score)
    tonic = _tonic_pc(seed_score)
    ts = _ts(seed_score)
    cap = _cap(ts)
    key_sig = _key_str(seed_score)
    mode = "minor" if _is_minor(seed_score) else "major"

    # 起始音：主音
    pitch = 60 + tonic
    measures: list[Measure] = []
    for i in range(bars):
        m = Measure(number=i + 1, time_signature=ts,
                    key_signature=f"{key_sig}_{mode}",
                    key_fifths=0, mode=mode)
        step = 1.0 if cap >= 2.0 else 0.5
        n_steps = max(1, int(cap / step))
        for j in range(n_steps):
            if ivs:
                iv = rng.choice(ivs)
            else:
                iv = rng.choice((-2, -1, 1, 2))
            pitch = max(33, min(96, pitch + iv))
            m.notes.append(Note(
                pitch=pitch, onset=j * step, duration=step,
                duration_ticks=int(step * 480), velocity=64,
                voice=1, staff=1,
                is_rest=False, is_tie_start=False, is_tie_stop=False))
        measures.append(m)
    return Score(measures=measures)


# ── 基线产物写出 ─────────────────────────────────────────────

BASELINES = {
    "random": random_legal_continuation,
    "motif": motif_repeat_continuation,
    "ngram": ngram_continuation,
}


def make_baseline_outputs(seed_scores: dict, baseline: str,
                          out_dir: str,
                          k_samples: int = SAMPLES_PER_SEED) -> list[tuple[str, int, str]]:
    """为一批 seed 生成基线续写，写出 MusicXML 文件。

    Args:
        seed_scores: {seed_id: Score}
        baseline: 'random' | 'motif' | 'ngram'
        out_dir: 输出目录
        k_samples: 每 seed 样本数

    Returns: [(seed_id, k, 文件路径)]
    """
    from pathlib import Path

    from .synthetic import write_musicxml

    fn = BASELINES.get(baseline)
    if fn is None:
        raise ValueError(f"未知基线: {baseline}，可用: {sorted(BASELINES)}")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    results: list[tuple[str, int, str]] = []
    for seed_id, seed_score in seed_scores.items():
        for k in range(k_samples):
            cont = fn(seed_score, k)
            p = out / f"{seed_id}__k{k}.musicxml"
            write_musicxml(cont, p)
            results.append((seed_id, k, str(p)))
    return results

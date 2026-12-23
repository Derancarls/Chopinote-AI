"""L1 合法性与完整性（硬门槛）。

原则：**任一 error 即判 FAIL，该样本不进入 L2–L4 的均值**（只计入失败率）。
这样「崩坏」不会以一个低分混进平均，而是被单独暴露出来。
"""

from __future__ import annotations

from ..score import measure_length_quarters

PIANO_MIN_PITCH = 21
PIANO_MAX_PITCH = 108
# v0.4.5: 声部槽从 4 扩到 8（与 REMITokenizer.MAX_VOICE_SLOTS 对齐）。
# 这里是 bench 自包含副本，不能 import 仓库其他包 —— 所以单独声明。
MAX_VOICES = 8
_EPS = 1e-6


def _voice_keys(score) -> set:
    keys = set()
    for m in getattr(score, "measures", []) or []:
        for n in m.notes:
            if n.is_rest or n.pitch is None:
                continue
            keys.add((int(getattr(n, "staff", 1) or 1),
                      int(getattr(n, "voice", 1) or 1)))
    return keys


def evaluate_legality(score, expected_bars: int | None = None) -> dict:
    """检查一首乐谱是否合法。

    Returns:
        {
          "passed": bool,
          "errors": [str],
          "warnings": [str],
          "criteria": {name: bool},
          "voice_count": int,
          "n_notes": int,
        }
    """
    errors: list[str] = []
    warnings: list[str] = []
    criteria: dict[str, bool] = {}

    measures = list(getattr(score, "measures", []) or [])
    n_bars = len(measures)

    # 1) 小节数
    if expected_bars is not None:
        bars_exact = (n_bars == expected_bars)
        criteria["bars_exact"] = bars_exact
        if not bars_exact:
            errors.append(f"bars_exact: 小节数 {n_bars} != 期望 {expected_bars}")

    # 2) 有音符
    n_notes = 0
    for m in measures:
        for n in m.notes:
            if not n.is_rest and n.pitch is not None:
                n_notes += 1
    criteria["has_notes"] = n_notes > 0
    if n_notes == 0:
        errors.append("has_notes: 无任何音符")

    # 3) 音域
    bad_pitches = []
    for m in measures:
        for n in m.notes:
            if n.is_rest or n.pitch is None:
                continue
            if int(n.pitch) < PIANO_MIN_PITCH or int(n.pitch) > PIANO_MAX_PITCH:
                bad_pitches.append(int(n.pitch))
    criteria["pitch_range"] = not bad_pitches
    if bad_pitches:
        errors.append(f"pitch_range: {len(bad_pitches)} 个音符超出 "
                      f"{PIANO_MIN_PITCH}-{PIANO_MAX_PITCH}（如 {bad_pitches[0]}）")

    # 4) 声部数
    voices = _voice_keys(score)
    criteria["voice_count"] = len(voices) <= MAX_VOICES
    if len(voices) > MAX_VOICES:
        errors.append(f"voice_count: {len(voices)} 个声部 > {MAX_VOICES}")

    # 5) 拍号容量：每小节 onset+duration 不超过小节长度
    over = []
    for m in measures:
        cap = measure_length_quarters(m)
        for n in m.notes:
            end = float(n.onset) + float(n.duration)
            if end > cap + 1e-3:
                over.append((m.number, round(float(n.onset), 3),
                             round(float(n.duration), 3), cap))
    criteria["time_capacity"] = not over
    if over:
        errors.append(f"time_capacity: {len(over)} 个音符越过小节线"
                      f"（如 m{over[0][0]} onset={over[0][1]} "
                      f"dur={over[0][2]} cap={over[0][3]}）")

    # 6) 警告：连续 >= 2 空小节
    empty_streak = 0
    for m in measures:
        has_note = any((not n.is_rest) and n.pitch is not None for n in m.notes)
        if not has_note:
            empty_streak += 1
            if empty_streak >= 2:
                warnings.append(f"empty_measures: 连续 {empty_streak} 个空小节"
                                f"（至 m{m.number}）")
        else:
            empty_streak = 0

    return {
        "passed": not errors,
        "errors": errors,
        "warnings": warnings,
        "criteria": criteria,
        "voice_count": len(voices),
        "n_notes": n_notes,
    }


def aggregate_legality(results: list[dict]) -> dict:
    """聚合 L1 结果 → report 的 ``L1_legality`` 节。"""
    n = len(results)
    if n == 0:
        return {"available": False, "reason": "no_samples"}

    criteria_names = sorted({k for r in results for k in (r.get("criteria") or {})})
    criteria = {}
    for name in criteria_names:
        flags = [bool((r.get("criteria") or {}).get(name, False)) for r in results]
        c = sum(1 for f in flags if f)
        criteria[name] = {"count": c, "n": n,
                          "rate": round(c / n, 6) if n else None}
    passed = sum(1 for r in results if r.get("passed"))
    reasons: dict[str, int] = {}
    for r in results:
        for err in r.get("errors") or []:
            key = err.split(":", 1)[0].strip()
            reasons[key] = reasons.get(key, 0) + 1
    return {
        "available": True,
        "pass_rate": round(passed / n, 6),
        "n": n,
        "criteria": criteria,
        "failure_reasons": reasons,
    }

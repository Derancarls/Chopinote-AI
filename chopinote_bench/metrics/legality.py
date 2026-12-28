"""L1 合法性与完整性（硬门槛）。

原则：**任一 error 即判 FAIL，该样本不进入 L2–L4 的均值**（只计入失败率）。
这样「崩坏」不会以一个低分混进平均，而是被单独暴露出来。

v0.4.6 指标定义变更（L1 从「格式合法性」扩展为「格式合法性 + 内容完整性」）
--------------------------------------------------------------------------------
旧实现只检查 ``has_notes``（``n_notes > 0``）—— 一个 32 小节、只有 1 个音符的
退化作品也能通过全部判据。这会让「几乎空白」的生成混进 L2–L4 均值，夸高质量。

新增三类**相互独立**的判据（每个都在 ``criteria`` 里单独报告通过率，
任一失败都计 error，不短路）：

1. ``note_density`` —— 有效音符密度（音符数 / 总四分音符容量）。
   阈值 ``MIN_NOTE_DENSITY = 0.15`` notes / quarter-note。
   依据：
   - 合法稀疏音乐仍应通过：bench 自带合成 seed 的 monophonic+sparse 实测密度
     0.33–0.50，基线续写（ngram/random/motif）实测 0.91–1.00，均远高于 0.15；
   - 真实钢琴曲（稀疏乐句 + 大量休止）通常也在 0.3 以上；
   - 0.15 约为「每 2 小节至少 1 个四分音符」的下限量级，只用来拦截
     「几乎空白」的退化输出，不是对音乐密度的美学评判（那属于 L2/L3）。
   注意：阈值不是用来「靠提高音符数掩盖其它问题」—— 其它判据（pitch_range /
   time_capacity / voice_count / bars_exact / valid_bar_ratio）仍各自独立判定。

2. ``valid_bar_ratio`` —— 有效小节比例（至少含 1 个发声音符的小节 / 总小节数）。
   阈值 ``MIN_VALID_BAR_RATIO = 0.25``。
   依据：
   - 允许「大量休止」的合理音乐：40–60% 小节为空仍可通过（0.5 > 0.25）；
   - 拦截「绝大多数小节空白」的退化输出（例如 32 小节里只有 1–2 个小节有音符，
     比例 0.03–0.06）；
   - 合成 seed 与所有基线续写实测有效小节比例均为 1.0。

3. ``empty_span`` —— 异常长空白区间（连续无发声音符的小节数）。
   阈值 ``MAX_EMPTY_SPAN_BARS = 16``（软硬阈分离）：
   - ``MAX_EMPTY_SPAN_WARN_BARS = 2``：连续 >= 2 空小节 → 记 warning
     （保持原有 ``empty_measures`` warning 语义与格式兼容）；
   - ``MAX_EMPTY_SPAN_BARS = 16``：连续 >= 16 空小节 → 记 error（硬失败）。
   依据：32 小节续写（bench 固定 CONTINUATION_BARS）里连续 16 小节无任何音符
   意味着该作品一半以上篇幅完全空白，不属于「稀疏音乐」；而连续 2–15 小节的
   休止在钢琴曲（特别是慢板 / 乐句间停顿）是合理的，所以只警告不判失败。

这些常量位于模块顶部，供测试与调用方引用；修改阈值必须同步更新本 docstring
与 tests/test_v046_legality.py 的边界测试。
"""

from __future__ import annotations

from ..score import measure_length_quarters

PIANO_MIN_PITCH = 21
PIANO_MAX_PITCH = 108
# v0.4.5: 声部槽从 4 扩到 8（与 REMITokenizer.MAX_VOICE_SLOTS 对齐）。
# 这里是 bench 自包含副本，不能 import 仓库其他包 —— 所以单独声明。
MAX_VOICES = 8
_EPS = 1e-6

# ── v0.4.6 内容完整性阈值（依据见模块 docstring）────────────────
MIN_NOTE_DENSITY = 0.15          # notes per quarter-note（硬失败）
MIN_VALID_BAR_RATIO = 0.25       # 有音符小节 / 总小节（硬失败）
MAX_EMPTY_SPAN_WARN_BARS = 2     # 连续空小节 >= 此值 → warning（沿用旧语义）
MAX_EMPTY_SPAN_BARS = 16         # 连续空小节 >= 此值 → error（硬失败）


def _voice_keys(score) -> set:
    keys = set()
    for m in getattr(score, "measures", []) or []:
        for n in m.notes:
            if n.is_rest or n.pitch is None:
                continue
            keys.add((int(getattr(n, "staff", 1) or 1),
                      int(getattr(n, "voice", 1) or 1)))
    return keys


def _has_sounding_note(measure) -> bool:
    return any((not n.is_rest) and n.pitch is not None for n in measure.notes)


def evaluate_legality(score, expected_bars: int | None = None) -> dict:
    """检查一首乐谱是否合法且内容完整。

    返回:
        {
          "passed": bool,               # errors 为空
          "errors": [str],              # 硬失败，形如 ``<criterion>: <detail>``
          "warnings": [str],            # 软告警
          "criteria": {name: bool},     # 每个判据独立 True/False
          "voice_count": int,
          "n_notes": int,
          "n_bars": int,
          "valid_bars": int,            # 含 >=1 发声音符的小节数
          "note_density": float,        # n_notes / 总小节容量（四分音符数）
          "valid_bar_ratio": float,     # valid_bars / n_bars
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

    # 2) 音符存在性（仅「是否有任何音符」；内容完整性见 7–9）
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

    # 6) 警告：连续 >= 2 空小节（保持兼容）+ 连续 >= 16 空小节 → 硬失败
    empty_streak = 0
    max_empty_streak = 0
    for m in measures:
        if not _has_sounding_note(m):
            empty_streak += 1
            max_empty_streak = max(max_empty_streak, empty_streak)
            if empty_streak >= MAX_EMPTY_SPAN_WARN_BARS:
                warnings.append(f"empty_measures: 连续 {empty_streak} 个空小节"
                                f"（至 m{m.number}）")
        else:
            empty_streak = 0
    if n_bars > 0 and max_empty_streak >= MAX_EMPTY_SPAN_BARS:
        offending = max_empty_streak
        criteria["empty_span"] = False
        errors.append(
            f"empty_span: 连续 {offending} 个空小节 >= 阈值 "
            f"{MAX_EMPTY_SPAN_BARS}（内容完整性问题）")
    else:
        criteria["empty_span"] = True

    # 7) 有效小节比例（至少含 1 个发声音符的小节 / 总小节）
    valid_bars = sum(1 for m in measures if _has_sounding_note(m))
    valid_bar_ratio = (valid_bars / n_bars) if n_bars else 0.0
    if n_bars == 0:
        criteria["valid_bar_ratio"] = False
        errors.append("valid_bar_ratio: 乐谱没有任何小节")
    else:
        ok = valid_bar_ratio >= MIN_VALID_BAR_RATIO
        criteria["valid_bar_ratio"] = ok
        if not ok:
            errors.append(
                f"valid_bar_ratio: 有效小节 {valid_bars}/{n_bars} "
                f"= {valid_bar_ratio:.3f} < 阈值 {MIN_VALID_BAR_RATIO}")

    # 8) 有效音符密度（音符数 / 总四分音符容量）
    total_quarters = sum(measure_length_quarters(m) for m in measures)
    note_density = (n_notes / total_quarters) if total_quarters > 0 else 0.0
    ok_density = note_density >= MIN_NOTE_DENSITY
    criteria["note_density"] = ok_density
    if total_quarters <= 0:
        errors.append("note_density: 乐谱总时长容量为 0")
    elif not ok_density:
        errors.append(
            f"note_density: {n_notes} 个音符 / {total_quarters:.2f} 四分音符 "
            f"= {note_density:.4f} < 阈值 {MIN_NOTE_DENSITY}")

    return {
        "passed": not errors,
        "errors": errors,
        "warnings": warnings,
        "criteria": criteria,
        "voice_count": len(voices),
        "n_notes": n_notes,
        "n_bars": n_bars,
        "valid_bars": valid_bars,
        "note_density": round(note_density, 6),
        "valid_bar_ratio": round(valid_bar_ratio, 6),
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
        # 附加：内容完整性指标的逐样本均值（不是总分，而是原始观测）
        "mean_note_density": round(
            sum(float(r.get("note_density") or 0.0) for r in results) / n, 6),
        "mean_valid_bar_ratio": round(
            sum(float(r.get("valid_bar_ratio") or 0.0) for r in results) / n, 6),
        "note_density_threshold": MIN_NOTE_DENSITY,
        "valid_bar_ratio_threshold": MIN_VALID_BAR_RATIO,
        "max_empty_span_bars": MAX_EMPTY_SPAN_BARS,
    }

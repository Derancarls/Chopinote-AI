"""L3 音乐质量（乐理规则）—— Score 级，复用 ``chopinote_abc.constraints``。

包含：
- 平行五度 / 平行八度 / 声部间距 / 声部交叉 / 导音解决（Score 级规则）
- 结尾终止式判定（正格 PAC/IAC / 半终止 HC / 变格 PC / 阻碍 DC）

v1 明确**不做**（需要更可靠的乐理判据，留到 v1.1 评估）：
- 乐句边界处的终止式检测
- 不协和音解决率
"""

from __future__ import annotations

from collections import Counter

from ..score import bar_count

# ── 终结式判定（自包含实现，避免依赖 chopinote_abc 的私有函数）──

_KEY_PC = {
    'C': 0, 'C#': 1, 'Db': 1, 'D': 2, 'D#': 3, 'Eb': 3,
    'E': 4, 'Fb': 4, 'E#': 4, 'F': 5, 'F#': 6, 'Gb': 6,
    'G': 7, 'G#': 8, 'Ab': 8, 'A': 9, 'A#': 10, 'Bb': 10,
    'B': 11, 'Cb': 11, 'B#': 11,
    # music21 的降号写法：用 `-` 而不是 `b`（如 `E-` = Eb、`A-` = Ab）
    'C-': 11, 'D-': 1, 'E-': 3, 'F-': 4, 'G-': 6, 'A-': 8, 'B-': 10,
}


def _tonic_pc_of(key_signature: str | None) -> int:
    if not key_signature:
        return 0
    name = str(key_signature).split('_')[0]
    if name.endswith('m'):
        name = name[:-1]
    return _KEY_PC.get(name, 0)


def _is_minor_key(key_signature: str | None, mode: str | None = None) -> bool:
    if mode:
        return str(mode).lower().startswith('min')
    ks = str(key_signature or '')
    return ks.endswith('m') or '_minor' in ks


def _chord_root(pitches: list[int]) -> int | None:
    """由音高集合估计和弦根音（模板匹配 + 低音加权）。"""
    pcs = {int(p) % 12 for p in pitches}
    if not pcs:
        return None
    bass_pc = min(pitches) % 12
    best_root, best_score = bass_pc, float('-inf')
    for root in range(12):
        for intervals in ((0, 4, 7), (0, 3, 7), (0, 3, 6), (0, 4, 8)):
            chord_pcs = {(root + i) % 12 for i in intervals}
            covered = len(chord_pcs & pcs)
            extras = len(pcs - chord_pcs)
            score = covered * 3.0 - extras * 0.5
            if root == bass_pc:
                score += 1.5
            if score > best_score:
                best_score, best_root = score, root
    return best_root


def ending_cadence(score) -> str | None:
    """判定结尾两小节的和声终止类型。

    返回 ``"PAC" | "IAC" | "HC" | "PC" | "DC" | None``。只用最后两小节的
    最后两个 sonority（按 onset 分组），避免把整小节当和弦。
    """
    measures = [m for m in (getattr(score, "measures", []) or []) if m.notes]
    if len(measures) < 2:
        return None
    last_two = measures[-2:]
    last = last_two[-1]
    tonic = _tonic_pc_of(getattr(last, "key_signature", None))
    is_minor = _is_minor_key(getattr(last, "key_signature", None),
                             getattr(last, "mode", None))

    sonorities: list[tuple[int, float, list[int]]] = []
    for idx, m in enumerate(last_two):
        by_onset: dict[float, list[int]] = {}
        for n in m.notes:
            if n.is_rest or n.pitch is None:
                continue
            by_onset.setdefault(round(float(n.onset), 6), []).append(int(n.pitch))
        for onset, pitches in by_onset.items():
            sonorities.append((idx, onset, pitches))
    if len(sonorities) < 2:
        return None
    sonorities.sort(key=lambda t: (t[0], t[1]))

    prev_pitches = sonorities[-2][2]
    final_pitches = sonorities[-1][2]
    prev_root = _chord_root(prev_pitches)
    final_root = _chord_root(final_pitches)
    if prev_root is None or final_root is None:
        return None

    prev_rel = (prev_root - tonic) % 12
    final_rel = (final_root - tonic) % 12

    dominant = 7
    tonic_rel = 0
    subdominant = 5
    relative_minor = 9 if not is_minor else 8
    relative_major = 3

    # 正格终止：属 → 主
    if prev_rel == dominant and final_rel == tonic_rel:
        # PAC vs IAC：结尾是否落在主音（最高/最低音里有主音）且主和弦三音齐全
        final_pcs = {int(p) % 12 for p in final_pitches}
        third = (tonic_rel + (3 if is_minor else 4)) % 12
        fifth = (tonic_rel + 7) % 12
        triad_complete = {tonic_rel, third, fifth} <= final_pcs
        top_is_tonic = (max(final_pitches) % 12) == tonic_rel
        return "PAC" if (triad_complete and top_is_tonic) else "IAC"

    # 半终止：终点停在属和弦
    if final_rel == dominant:
        return "HC"

    # 变格：下属 → 主
    if prev_rel == subdominant and final_rel == tonic_rel:
        return "PC"

    # 阻碍终止：属 → 六级（或关系小调）
    if prev_rel == dominant and final_rel in (relative_minor, relative_major):
        return "DC"

    return None


# ── 规则统计 ─────────────────────────────────────────────────


def _safe_import_constraints():
    try:
        from chopinote_abc import constraints as C
        return C
    except Exception:  # noqa: BLE001
        return None


RULE_NAMES = (
    ("parallel_fifth", "parallel_fifths"),
    ("parallel_octave", "parallel_octaves"),
    ("voice_distance", "voice_distance"),
    ("voice_crossing", "voice_crossing"),
    ("leading_tone_unresolved", "leading_tone"),
)


def evaluate_theory_rules(score) -> dict:
    """对一首乐谱运行 Score 级乐理规则。

    Returns:
        {
          "per_rule": {rule_key: count},
          "ending_cadence": type|None,
        }
    """
    C = _safe_import_constraints()
    per_rule: dict[str, int] = {label: 0 for _rule, label in RULE_NAMES}
    if C is not None:
        try:
            violations = []
            for rule in C.SCORE_RULES:
                violations.extend(rule(score))
            for v in violations:
                for rule_name, label in RULE_NAMES:
                    if getattr(v, "rule", "") == rule_name:
                        per_rule[label] += 1
        except Exception:  # noqa: BLE001  (规则失败不崩整场)
            pass
    return {
        "per_rule": per_rule,
        "ending_cadence": ending_cadence(score),
    }


def aggregate_theory(results: list[dict], total_bars: int) -> dict:
    """聚合 L3。返回 report 的 ``L3_theory`` 节。"""
    n = len(results)
    if n == 0:
        return {"available": False, "reason": "no_samples"}
    if total_bars <= 0:
        total_bars = 1

    out: dict = {"available": True}
    for _rule, label in RULE_NAMES:
        count = sum(int((r.get("per_rule") or {}).get(label, 0))
                    for r in results)
        out[label] = {
            "count": count,
            "per_100_bars": round(count * 100.0 / total_bars, 4),
        }

    cad_types = Counter()
    for r in results:
        cad = r.get("ending_cadence")
        cad_types[cad or "None"] += 1
    authentic = cad_types.get("PAC", 0) + cad_types.get("IAC", 0)
    out["ending_cadence"] = {
        "types": dict(cad_types),
        "authentic_rate": round(authentic / n, 6),
        "n": n,
    }
    return out


def count_bars(scores: list) -> int:
    return sum(bar_count(s) for s in scores)

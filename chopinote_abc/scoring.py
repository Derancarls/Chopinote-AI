"""C 层评分后端 — intrinsic（内在）+ consistency（一致性）双维度评价。

提供统一的生成后评价入口:
  - evaluate_generation(): 完整评分（合法性 + 统计 + 理论 + 一致性 + 连贯性）
  - 支持 token 级指标（metrics.py）和 Score 级规则（constraints.py）

ABC Engine C 层评分维度:
  - intrinsic_score  (内在评分): 生成乐谱自身质量 — token 指标 + 理论规则
  - consistency_score (一致性评分): 与 seed 的匹配度 — 仅续写场景有值
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from .parser import Score, parse_musicxml
from .constraints import evaluate_theory, parallel_perfect_transitions
from .metrics import compute_all_metrics


@dataclass
class EvalReport:
    """C 层综合评价报告。"""
    total_score: float
    alpha: float = 0.3
    legality_passed: bool = True
    legality_issues: int = 0
    intrinsic_score: float = 0.0    # 内在评分：乐谱自身质量（不依赖 seed）
    consistency_score: float = 0.0  # 一致性评分：与 seed 的匹配度（仅续写场景）
    token_metrics: dict = field(default_factory=dict)
    theory: dict = field(default_factory=dict)
    structural_fixes: list = field(default_factory=list)
    archive_commands: list = field(default_factory=list)
    novelty_bonus: float = 0.0
    diversity_bonus: float = 0.0
    details: dict = field(default_factory=dict)


def evaluate_generation(
    tokens: list[int],
    tokenizer,
    seed_tokens: list[int] | None = None,
    musicxml_path: str | Path | None = None,
    score: Score | None = None,
    benchmarks: dict | None = None,
    alpha: float = 0.3,
    novelty_bonus: float = 0.0,
    diversity_bonus: float = 0.0,
    structural_fixes: list | None = None,
    archive_commands: list | None = None,
) -> EvalReport:
    """C 层完整评价 — 单次调用完成所有评分维度。

    参数:
        tokens: 生成的完整 token 序列
        tokenizer: REMI tokenizer
        seed_tokens: 种子 token 序列（续写场景，用于一致性/连贯性）
        musicxml_path: 生成结果的 MusicXML 路径（用于 Score 级评价）
        score: 已解析的 Score 对象（与 musicxml_path 二选一）
        benchmarks: 基准数据（可选，用于统计对比）
        alpha: 场景权重（0~1，越高越看重统计/理论分）
        novelty_bonus: C 创新加分
        diversity_bonus: C 多样性奖励
        structural_fixes: C 诊断修复列表
        archive_commands: C 归档指令

    返回:
        EvalReport
    """
    report = EvalReport(
        total_score=0.0,
        alpha=alpha,
        novelty_bonus=novelty_bonus,
        diversity_bonus=diversity_bonus,
        structural_fixes=structural_fixes or [],
        archive_commands=archive_commands or [],
    )

    # ── 1. Token 级指标 ──
    # v0.4.2-fix39: 传 seed_tokens，让 melodic_contour_match 有参照
    # （原先不传 → 恒返回 0.7，等权计入 token_mean 稀释真实信号）
    token_metrics = compute_all_metrics(tokens, tokenizer,
                                        seed_tokens=seed_tokens)
    report.token_metrics = token_metrics

    # 计算 token 级平均分
    if token_metrics:
        token_mean = sum(token_metrics.values()) / len(token_metrics)
    else:
        token_mean = 0.5

    # ── 2. Score 级评价（如果有 MusicXML）──
    score_obj = score
    if musicxml_path and score_obj is None:
        try:
            score_obj = parse_musicxml(str(musicxml_path))
        except Exception:
            pass

    if score_obj is not None:
        # 合法性检查
        legality = _check_legality(score_obj)
        report.legality_passed = legality['passed']
        report.legality_issues = legality['n_issues']

        if legality['has_error']:
            report.total_score = 0.0
            return report

        # 理论规则评估
        report.theory = evaluate_theory(score_obj)
        theory_score = report.theory.get('score', 0.0)

        # 内在评分: token 指标 + 理论
        report.intrinsic_score = token_mean * 0.6 + theory_score * 0.4

        # 一致性评分（有种子时）
        if seed_tokens is not None:
            try:
                consistency = _evaluate_specific(score_obj, seed_tokens, tokenizer)
                report.consistency_score = consistency.get('score', 0.0)
            except Exception:
                report.consistency_score = 0.0
    else:
        # 无 MusicXML — 仅 token 级指标
        report.intrinsic_score = token_mean

    # ── 3. 综合打分 ──
    intrinsic = report.intrinsic_score
    consistency = report.consistency_score

    if consistency > 0:
        total = intrinsic * alpha + consistency * (1 - alpha)
    else:
        total = intrinsic

    # 加上创新/多样性加成（最多 +0.1）
    total = min(1.0, total + novelty_bonus * 0.03 + diversity_bonus * 0.02)

    report.total_score = total
    return report


# ═══════════════════════════════════════════════════════════════
#  合法性检查（简化版，从 legality.py 移植）
# ═══════════════════════════════════════════════════════════════

def _check_legality(score: Score) -> dict:
    """执行基本合法性检查。"""
    issues = []
    has_error = False

    # 1. 音符密度
    total_notes = sum(1 for m in score.measures for n in m.notes if not n.is_rest)
    if total_notes == 0:
        issues.append({'rule': 'no_notes', 'severity': 'error', 'msg': '无音符'})
        has_error = True

    # 2. 音域检查
    for m in score.measures:
        for n in m.notes:
            if not n.is_rest and n.pitch is not None:
                if n.pitch < 21 or n.pitch > 108:
                    issues.append({
                        'rule': 'pitch_range', 'measure': m.number,
                        'severity': 'error', 'msg': f'音高 {n.pitch} 超出 21-108'
                    })
                    has_error = True
                    break

    # 3. 连续空小节
    empty_streak = 0
    for m in score.measures:
        has_note = any(not n.is_rest for n in m.notes)
        if not has_note:
            empty_streak += 1
        else:
            if empty_streak >= 2:
                issues.append({
                    'rule': 'empty_measures', 'measure': m.number - empty_streak,
                    'severity': 'warning', 'msg': f'连续 {empty_streak} 空小节'
                })
            empty_streak = 0

    return {
        'passed': not has_error,
        'has_error': has_error,
        'n_issues': len(issues),
        'issues': issues,
    }


# ═══════════════════════════════════════════════════════════════
#  一致性评价 — 对比生成与种子的关键特征（C 层 seed-relative）
# ═══════════════════════════════════════════════════════════════

# ── Cadence 相似度矩阵 ──────────────────────────────
_CADENCE_SIMILARITY = {
    ('PAC', 'PAC'): 1.0, ('PAC', 'IAC'): 0.7, ('PAC', 'HC'): 0.4,
    ('PAC', 'DC'): 0.2, ('PAC', 'PC'): 0.5,
    ('IAC', 'IAC'): 1.0, ('IAC', 'PAC'): 0.7, ('IAC', 'HC'): 0.5,
    ('IAC', 'DC'): 0.2, ('IAC', 'PC'): 0.6,
    ('HC', 'HC'): 1.0, ('HC', 'PAC'): 0.3, ('HC', 'IAC'): 0.4,
    ('HC', 'DC'): 0.5, ('HC', 'PC'): 0.2,
    ('DC', 'DC'): 1.0, ('DC', 'PAC'): 0.2, ('DC', 'IAC'): 0.3,
    ('DC', 'HC'): 0.5, ('DC', 'PC'): 0.1,
    ('PC', 'PC'): 1.0, ('PC', 'PAC'): 0.5, ('PC', 'IAC'): 0.6,
    ('PC', 'HC'): 0.2, ('PC', 'DC'): 0.1,
}


# ── 调名规范化（key_match 比较用）──────────────────
_KEY_FLAT_TO_SHARP = {
    'Db': 'C#', 'Eb': 'D#', 'Gb': 'F#', 'Ab': 'G#', 'Bb': 'A#',
    'Cb': 'B', 'Fb': 'E',
}


def _canonical_tonic(key_name: str | None) -> str:
    """把各种调名写法归一为可比较的主音名（如 'C_major' → 'C'）。

    parser 输出 `f"{name}_{mode}"`（'C_major' / 'A_minor'，music21 的
    降号写成 `G-_major`），而 seed token 只有 `<Tonic C>` / `<Key Am>`
    这类主音名。比较前统一取主音并转升号名，否则集合交集恒空 →
    key_match 恒为 0.5。
    """
    if not key_name:
        return ''
    raw = str(key_name).strip()
    tonic = raw.split('_', 1)[0]
    # 旧式 <Key Am> 没有 '_mode' 后缀，小调标记是末尾的 'm'
    if '_' not in raw and len(tonic) > 1 and tonic.endswith('m'):
        tonic = tonic[:-1]
    # music21 的降号写法：'G-' → 'Gb'，再并入升号名
    if len(tonic) == 2 and tonic[1] == '-':
        tonic = tonic[0] + 'b'
    return _KEY_FLAT_TO_SHARP.get(tonic, tonic)


def _detect_cadence_from_tokens(tokens: list[int], tokenizer) -> str | None:
    """从 token 序列提取终止式类型 — 扫描 <Cad X> token。"""
    for tid in reversed(tokens[-512:]):  # 只看最后 512 tokens
        ts = tokenizer.decode_token(tid)
        if ts.startswith('<Cad ') and ts.endswith('>'):
            cad_type = ts[5:-1]  # extract 'PAC', 'IAC', etc.
            if cad_type != 'none':
                return cad_type
    return None


def _detect_cadence_from_score(score: Score,
                               target: str | None) -> str | None:
    """Detect a cadence from the final two harmonic sonorities."""
    if not score or not score.measures:
        return None
    measures = [m for m in score.measures if m.notes]
    if len(measures) < 2:
        return None

    last_two = measures[-2:]
    key_name = str(last_two[-1].key_signature or 'C')
    tonic_name = _canonical_tonic(key_name)
    tonic_pc = {
        'C': 0, 'C#': 1, 'Db': 1, 'D': 2, 'D#': 3, 'Eb': 3,
        'E': 4, 'F': 5, 'F#': 6, 'Gb': 6, 'G': 7, 'G#': 8,
        'Ab': 8, 'A': 9, 'A#': 10, 'Bb': 10, 'B': 11,
    }.get(tonic_name, 0)
    is_minor = ('_minor' in key_name or key_name.endswith('m')
                or getattr(last_two[-1], 'mode', '') == 'minor')

    # Build the final chord progression by onset. This preserves two changes
    # inside one measure instead of treating the whole measure as one chord.
    sonorities: list[tuple[int, float, list]] = []
    for measure_idx, measure in enumerate(last_two):
        by_onset: dict[float, list] = {}
        for note in measure.notes:
            if note.is_rest or note.pitch is None:
                continue
            by_onset.setdefault(round(float(note.onset), 6), []).append(note)
        for onset, notes in by_onset.items():
            sonorities.append((measure_idx, onset, notes))
    if len(sonorities) < 2:
        return None

    sonorities.sort(key=lambda item: (item[0], item[1]))
    previous_notes = sonorities[-2][2]
    final_notes = sonorities[-1][2]

    def _root(notes: list) -> int | None:
        pcs = {int(n.pitch) % 12 for n in notes if n.pitch is not None}
        if not pcs:
            return None
        bass_pc = min((int(n.pitch) for n in notes if n.pitch is not None),
                      default=0) % 12
        best_root = bass_pc
        best_score = float('-inf')
        templates = (
            (0, 4, 7), (0, 3, 7), (0, 3, 6), (0, 4, 8),
        )
        for root in range(12):
            for intervals in templates:
                chord_pcs = {(root + i) % 12 for i in intervals}
                covered = len(chord_pcs & pcs)
                extras = len(pcs - chord_pcs)
                score = covered * 3.0 - extras * 0.5
                if root == bass_pc:
                    score += 1.5
                if score > best_score:
                    best_score = score
                    best_root = root
        return best_root

    previous_root = _root(previous_notes)
    final_root = _root(final_notes)
    if previous_root is None or final_root is None:
        return None

    prev_rel = (previous_root - tonic_pc) % 12
    final_rel = (final_root - tonic_pc) % 12
    dominant = 7
    tonic = 0
    subdominant = 5
    supertonic = 2
    relative_minor = 9 if not is_minor else 8
    relative_major = 3

    if final_rel == tonic:
        if prev_rel == dominant:
            bass_pc = min(
                (int(n.pitch) for n in final_notes if n.pitch is not None),
                default=0,
            ) % 12
            return 'PAC' if bass_pc == tonic_pc else 'IAC'
        if prev_rel in (subdominant, supertonic):
            return 'PC'
        return None

    if final_rel == dominant:
        return 'HC'

    if prev_rel == dominant and final_rel in (relative_minor, relative_major):
        return 'DC'

    # Tolerate omitted roots: an anacrusis-like final sonority can contain the
    # leading tone and dominant scale degree without a spelled V root.
    final_pcs = {(int(n.pitch) - tonic_pc) % 12
                 for n in final_notes if n.pitch is not None}
    if dominant in final_pcs and 11 in final_pcs:
        return 'HC'

    # `target` is intentionally only a tie-breaker for authentic cadences.
    if target in ('PAC', 'IAC') and tonic in final_pcs and dominant in {
        (int(n.pitch) - tonic_pc) % 12 for n in previous_notes
        if n.pitch is not None
    }:
        return target
    return None


def _compute_cadence_match(target: str | None,
                           actual: str | None) -> float:
    """计算终止式匹配分数。"""
    if target is None:
        return 1.0 if actual is None else 0.5  # 无目标时中性
    if actual is None:
        return 0.3  # 未检测到终止式 → 低分
    return _CADENCE_SIMILARITY.get((target, actual), 0.3)


def _evaluate_specific(score: Score, seed_tokens: list[int],
                       tokenizer) -> dict[str, float]:
    """一致性评价 — 对比生成与种子的关键特征。

    从 seed_tokens 计算参考分布，再评估 Score 与参考的一致性。
    """
    from .metrics import (
        pitch_class_kl, interval_kl, key_consistency,
    )

    # 从种子 token 计算参考分布
    seed_bar_id = tokenizer.bar_token_id
    seed_bars = 0
    seed_notes = []
    for t in seed_tokens:
        if t == seed_bar_id:
            seed_bars += 1
        else:
            s = tokenizer.decode_token(t)
            if s.startswith('<Note_ON'):
                seed_notes.append(int(s[len('<Note_ON') + 1:-1]))

    # 计算 seed 的音级分布作为参考
    seed_pc_ref = [0.0] * 12
    for p in seed_notes:
        seed_pc_ref[p % 12] += 1.0
    total_pc = sum(seed_pc_ref)
    if total_pc > 0:
        seed_pc_ref = [c / total_pc for c in seed_pc_ref]

    # 从 Score 提取生成音符
    gen_notes = []
    gen_keys = set()
    for m in score.measures:
        if m.key_signature:
            gen_keys.add(m.key_signature)
        for n in m.notes:
            if not n.is_rest and n.pitch is not None:
                gen_notes.append(n.pitch)

    # 用 seed 分布作为参考评估生成结果的一致性
    if seed_notes and gen_notes:
        pc_score = pitch_class_kl(
            [], tokenizer, reference=seed_pc_ref) if seed_pc_ref else 0.5
        # 实际对比: 从 gen_notes 建分布 vs seed 参考
        gen_pc = [0.0] * 12
        for p in gen_notes:
            gen_pc[p % 12] += 1.0
        gen_total = sum(gen_pc)
        if gen_total > 0:
            gen_pc = [c / gen_total for c in gen_pc]
        from .metrics import _kl_divergence
        import math
        pc_score = math.exp(-_kl_divergence(gen_pc, seed_pc_ref) * 5) if seed_pc_ref else 0.5
    else:
        pc_score = 0.5

    # 连贯性
    seed_keys = set()
    for t in seed_tokens:
        s = tokenizer.decode_token(t)
        if s.startswith(tokenizer.TONIC):
            seed_keys.add(s[len(tokenizer.TONIC) + 1:-1])
        elif s.startswith('<Key'):
            name = s[len('<Key') + 1:-1]
            seed_keys.add(name[:-1] if name.endswith('m') else name)
    seed_tonics = {_canonical_tonic(k) for k in seed_keys} - {''}
    gen_tonics = {_canonical_tonic(k) for k in gen_keys} - {''}
    key_match = 1.0 if not seed_tonics or seed_tonics & gen_tonics else 0.5

    consistency = {
        'pitch_class_continuity': pc_score,
        'interval_continuity': 0.5,  # 简化
    }

    # ── cadence_match: 从 seed tokens 提取目标终止式, 与生成结果对比 ──
    seed_cadence = _detect_cadence_from_tokens(seed_tokens, tokenizer)
    gen_cadence = _detect_cadence_from_score(score, seed_cadence)
    cadence_match = _compute_cadence_match(seed_cadence, gen_cadence)

    coherence = {
        'key_match': key_match,
        'voice_count_delta': 0.7,
        'tempo_continuity': 0.8,
        'cadence_match': cadence_match,
    }

    cons_total = sum(consistency.values()) / len(consistency)
    coh_total = sum(coherence.values()) / len(coherence)

    return {
        'score': cons_total * 0.5 + coh_total * 0.5,
        'consistency': consistency,
        'consistency_score': cons_total,
        'coherence': coherence,
        'coherence_score': coh_total,
    }


# ═══════════════════════════════════════════════════════════════
#  C 增强 ①: MusicXML 快速审查 — 逐 bar 结构级诊断
# ═══════════════════════════════════════════════════════════════

@dataclass
class BarInspection:
    """单个 bar 的快速审查结果。"""
    bar: int                                    # bar 号（全局）
    section_idx: int | None = None              # 所属段落索引
    part_notes: dict[int, int] = field(default_factory=dict)    # part_idx → note_count
    part_rests: dict[int, int] = field(default_factory=dict)    # part_idx → rest_count
    part_silent: dict[int, bool] = field(default_factory=dict)  # part_idx → 完全沉默?
    pitch_min: dict[int, int] = field(default_factory=dict)     # part_idx → 最低音
    pitch_max: dict[int, int] = field(default_factory=dict)     # part_idx → 最高音
    range_violations: list[str] = field(default_factory=list)   # 音域违规描述
    density_extreme: bool = False               # 密度极端（>15 或 <1）
    voice_crossing: bool = False                # 声部交错
    parallel_perfect: list[str] = field(default_factory=list)   # 平行五度/八度
    warnings: list[str] = field(default_factory=list)
    score: float = 1.0                          # 本 bar 质量分 0~1


@dataclass
class CFeedback:
    """C → B 的结构化实时反馈。B 直接消费这些字段做决策。

    与 StructuralFix（仅用于 retry）不同，CFeedback 可以每段/每 bar
    实时调整 B 的约束和参数。
    """
    # ── Token 级禁令 ──
    ban_pitches: set[int] = field(default_factory=set)       # 绝对禁掉的具体 MIDI pitch
    ban_intervals: set[int] = field(default_factory=set)     # 禁掉的音程（半音数）
    ban_octave_above: int | None = None                      # 禁掉此八度及以上
    ban_octave_below: int | None = None                      # 禁掉此八度及以下

    # ── 声部引导 ──
    part_bias: dict[int, float] = field(default_factory=dict)      # part_idx → 生成偏置
    force_part_switch: bool = False                                 # 强制下一 token 切声部
    silence_alert: set[int] = field(default_factory=set)           # 沉默的 part 索引集合

    # ── 参数调节 ──
    temperature_delta: float = 0.0          # B temperature 调节量
    complexity_delta: float = 0.0           # B complexity 调节量
    rest_penalty_delta: float = 0.0         # B rest_penalty 调节量

    # ── 致命信号 ──
    fatal: str | None = None                # 'reharmonize' | 'abort' | 'reset_section'
    fatal_reason: str = ''                  # 人类可读原因

    # ── 段落级建议 ──
    section_alerts: list[str] = field(default_factory=list)


def review_musicxml(
    musicxml_path: str,
    programs: list[int] | None = None,
    seed_bar_count: int = 0,
) -> list[BarInspection]:
    """快速审查 MusicXML — 逐 bar 结构级诊断，不依赖重型理论引擎。

    比 evaluate_theory() 轻量 100x，适合在生成循环中频繁调用。
    只做 O(n) 扫描，不做完整和声分析。

    Args:
        musicxml_path: 生成的 MusicXML 路径
        programs: 预期的 program 列表（如 [0, 0_1 对应 program 0]）
        seed_bar_count: seed bar 数，审查时跳过 seed bar

    Returns:
        BarInspection 列表，按 bar 号排序
    """
    from .parser import parse_musicxml

    inspections: list[BarInspection] = []

    try:
        score = parse_musicxml(musicxml_path)
    except Exception:
        return inspections

    if not score.measures:
        return inspections

    # 按 bar 组织
    bars: dict[int, dict[int, list]] = {}  # bar_number → {part_idx → [Note]}
    for m in score.measures:
        mn = m.number
        if mn <= seed_bar_count:  # 跳过 seed bar
            continue
        if mn not in bars:
            bars[mn] = {}
        for n in m.notes:
            # 推断 part: staff=1 → part 0 (treble), staff=2 → part 1 (bass)
            part_idx = n.staff - 1 if n.staff > 0 else 0
            if part_idx not in bars[mn]:
                bars[mn][part_idx] = []
            bars[mn][part_idx].append(n)

    prev_bar_top_pitches: dict[int, int] = {}  # part → 上一 bar 最高音（声部交错检测）

    # 平行五度/八度：与 Score 级规则共用事件级检测（v0.4.6）。
    # 全谱只算一次，再按 t1 所在小节归属到各 bar。
    parallel_transitions = parallel_perfect_transitions(score)

    for bar_num in sorted(bars.keys()):
        insp = BarInspection(bar=bar_num)
        part_notes = bars[bar_num]

        for part_idx, notes in sorted(part_notes.items()):
            non_rest = [n for n in notes if not n.is_rest]
            rests = [n for n in notes if n.is_rest]
            pitches = [n.pitch for n in non_rest if n.pitch is not None]

            insp.part_notes[part_idx] = len(non_rest)
            insp.part_rests[part_idx] = len(rests)
            insp.part_silent[part_idx] = len(non_rest) == 0

            if pitches:
                insp.pitch_min[part_idx] = min(pitches)
                insp.pitch_max[part_idx] = max(pitches)

                # 音域检查：钢琴标准 E1(28) ~ C8(108)
                for p in pitches:
                    if p < 21:
                        insp.range_violations.append(
                            f'P{part_idx} bar{bar_num}: pitch {p} < 21')
                    elif p > 108:
                        insp.range_violations.append(
                            f'P{part_idx} bar{bar_num}: pitch {p} > 108')

                # 极端密度
                if len(non_rest) > 15:
                    insp.density_extreme = True
                    insp.warnings.append(
                        f'P{part_idx} bar{bar_num}: 密度 {len(non_rest)} > 15')
                elif len(non_rest) == 0:
                    insp.warnings.append(
                        f'P{part_idx} bar{bar_num}: 完全沉默')

        # 声部交错（相邻 part 音域重叠严重）
        #
        # v0.4.2-fix33: 高低标签反了，导致**任何正常钢琴谱都被误判为交叉**。
        #
        # `part_idx = n.staff - 1`（见上方），所以 part 0 = staff 1 = 高音谱表
        # （右手、高），part 1 = staff 2 = 低音谱表（左手、低）。
        # 原代码把 sorted_parts[i]（= part 0）命名为 p_low，判据写成
        # `pitch_max[p_low] > pitch_min[p_high] + 6`，实际是
        # 「右手最高音 > 左手最低音 + 6」—— 正常两行谱表几乎必然成立
        # （实测 RH max=84 / LH min=36 → flagged=True）。
        #
        # 正确判据：低音声部的最高音越过高音声部的最低音。
        sorted_parts = sorted(part_notes.keys())
        for i in range(len(sorted_parts) - 1):
            p_high = sorted_parts[i]      # 索引小 = staff 1 = 高音谱表
            p_low = sorted_parts[i + 1]   # 索引大 = staff 2 = 低音谱表
            if p_low in insp.pitch_max and p_high in insp.pitch_min:
                # 低音声部最高音 > 高音声部最低音 → 交错
                if insp.pitch_max[p_low] > insp.pitch_min[p_high]:
                    insp.voice_crossing = True
                    insp.warnings.append(
                        f'声部交错 P{p_low}(低) max={insp.pitch_max[p_low]} '
                        f'vs P{p_high}(高) min={insp.pitch_min[p_high]}')

        # 平行五度/八度：与 Score 级规则共用同一事件级检测（v0.4.6）。
        # 逐 bar 归属：违规记到第二个事件 t1 所在的小节。
        for tr in parallel_transitions:
            if int(tr["measure"]) != bar_num:
                continue
            if tr["interval_after"] == 7:
                insp.parallel_perfect.append(
                    f'V{tr["voice_a"]}->V{tr["voice_b"]} '
                    f'bar{bar_num}: 平行五度')
            else:
                insp.parallel_perfect.append(
                    f'V{tr["voice_a"]}->V{tr["voice_b"]} '
                    f'bar{bar_num}: 平行八度/同度')

        # 计分
        score = 1.0
        if insp.range_violations:
            score -= 0.2 * len(insp.range_violations)
        if insp.density_extreme:
            score -= 0.3
        if insp.voice_crossing:
            score -= 0.3
        if insp.parallel_perfect:
            score -= 0.15 * len(insp.parallel_perfect)
        if any(insp.part_silent.values()):
            score -= 0.2 * sum(1 for v in insp.part_silent.values() if v)
        insp.score = max(0.0, score)

        inspections.append(insp)

    return inspections


def _collect_piano_voices(tokens: list[int], tokenizer) -> set[int]:
    """扫描 token 流，返回 prog=0（钢琴）出现过的声部槽号集合。

    与 renderer `_merge_piano_parts` 的分半规则同源：必须看到全部活跃槽
    才能决定哪一半是右手，所以要在统计音符之前先扫一遍。
    """
    voices: set[int] = set()
    prog = 0
    for t in tokens:
        ts = tokenizer.decode_token(t)
        if ts.startswith('<Program '):
            try:
                prog = int(ts[len('<Program '):-1].split('_', 1)[0])
            except ValueError:
                pass
        elif ts.startswith('<Voice '):
            if prog == 0:
                try:
                    voices.add(int(ts[len('<Voice '):-1]))
                except ValueError:
                    pass
    return voices


# 与 `renderer._apply_tuplet` 同口径的守卫。渲染器在这两种情况下**不会**
# 挂 tuplet（时值保持原样），对比脚本也不能缩：
#   * actual > 16 的极端比例（17:8 / 19:8 ...）；
#   * 基础时值的 music21 type 不可写（`complex` 等）。
_MAX_TUPLET_ACTUAL = 16
# 基础时值的 music21 type 不可写（`complex` 等）时渲染器会跳过 tuplet。
# dur_pos（十六分音符格数）→ music21 duration type，只列 1..32（4/4 容量
# 上界），与 renderer 的 quarter_per_position=0.25 一致。
# 不可写的 dur_pos：5,9,10,11,13,17..23,25,26,27,29；其余可写。
_UNWRITABLE_DUR_POS = frozenset({
    5, 9, 10, 11, 13, 17, 18, 19, 20, 21, 22, 23, 25, 26, 27, 29,
})


def _tuplet_scaled_dur_pos(dur_pos: int, tuplet: tuple | None) -> int:
    """把 token 的 `Duration` 格数换算成 XML 里写出的格数。

    token 记录的是**未缩放**的时值（`<Duration 4>` = 1 拍），渲染器挂上
    tuplet 后 music21 把 `quarterLength` 缩成 `normal/actual`（3:2 →
    2/3 拍），XML 解析出来的 `duration*4` 因此更小。对比前要按同一比例
    缩放，否则含连音的小节必然全部算成不匹配。

    返回缩放后的格数（四舍五入到整数，至少 1）——XML 一侧同样用
    `round(duration * 4)` 取整，两边口径一致。
    """
    if not tuplet:
        return dur_pos
    actual, normal = tuplet
    if actual <= 0 or normal <= 0 or actual > _MAX_TUPLET_ACTUAL:
        return dur_pos
    if dur_pos in _UNWRITABLE_DUR_POS:
        return dur_pos
    return max(1, int(round(dur_pos * normal / actual)))


def compare_tokens_to_xml(
    tokens: list[int],
    tokenizer,
    musicxml_path: str,
    seed_bar_count: int = 0,
) -> dict:
    """对比生成 token 与渲染后的 MusicXML，检查 roundtrip 保真度。

    检测:
      - 各声部音符数量是否匹配
      - 是否有 token 被渲染器丢弃
      - 是否有渲染器凭空多出的音符
      - 休止符比例差异

    Returns:
        {
            'fidelity': float,           # 0~1 总体保真度
            'token_note_counts': dict,   # {part_idx: count}
            'xml_note_counts': dict,     # {part_idx: count}
            'missing_notes': int,        # token 有但 XML 无
            'extra_notes': int,          # XML 有但 token 无
            'part_mismatches': list,     # 描述
            'ok': bool,                  # 是否在容忍范围内
        }
    """
    from .parser import parse_musicxml
    from chopinote_dataset.tokenizer import tonic_name_to_midi

    result = {
        'fidelity': 1.0,
        'token_note_counts': {},
        'xml_note_counts': {},
        'missing_notes': 0,
        'extra_notes': 0,
        'content_match': 1.0,
        'part_mismatches': [],
        'ok': True,
    }

    # ── v0.4.5: 钢琴声部信道的「右手/左手」分组 ──
    # renderer._merge_piano_parts 现在按**实际活跃槽位分半**（不再固定
    # V0/V1→右手、V2/V3→左手），roundtrip 对比必须用同一规则，否则
    # staff 音符数永远对不上。
    _piano_voice_subs = _collect_piano_voices(tokens, tokenizer)
    _pv_sorted = sorted(_piano_voice_subs)
    _pv_split = max(1, (len(_pv_sorted) + 1) // 2)
    # 没有任何 <Voice> token 时（例如只给骨架的测试/旧序列）全部归到槽 0，
    # 槽 0 按右手处理 —— 与旧实现 `voice in (0, 1) → group 0` 的默认一致。
    _piano_right = set(_pv_sorted[:_pv_split]) if _pv_sorted else {0}

    # ── 从 token 统计音符数 ──
    token_part_notes: dict[int, int] = {}
    # (bar, position, pitch, duration) multiset for content comparison.
    # Counting alone let a render with every pitch or every onset wrong pass
    # with fidelity 1.0; without position a score whose notes all collapsed
    # onto one beat still matched as long as bar/pitch/duration agreed.
    token_note_keys: list[tuple[int, int, int, int]] = []
    current_program = 0
    current_voice = 0
    current_tonic_midi = 60
    current_position = 0
    pending_pitch: int | None = None
    pending_position = 0
    # W1.14: 连音上下文（按声部槽）。渲染器挂上 tuplet 后，music21 把
    # `duration.quarterLength` 缩成 `normal/actual`（3:2 的四分音符 →
    # 2/3 拍），XML 里写出的时值因此是**缩放后**的。对比脚本若拿 token 的
    # 原始 `Duration` 值去比，含连音的小节必然对不上 —— 实测 20 个生成小节
    # 有 13 个含连音，保真度被算成 0.385（bar 17 实例：token 记时值 4，
    # XML 解析出 3）。
    pending_tuplet: tuple | None = None
    # 与 renderer._apply_tuplet 同口径：actual > 16 或基础时值不可写时，
    # 渲染器**不会**挂 tuplet（时值保持原样），这里也不能缩。
    _tuplet_by_voice: dict[int, tuple | None] = {}
    programs_seen: set[int] = set()
    bar_id = tokenizer.bar_token_id
    note_on_prefix = tokenizer.NOTE_ON
    tonic_prefix = tokenizer.TONIC
    position_prefix = tokenizer.POSITION
    bar_count = 0

    for t in tokens:
        if t == bar_id:
            bar_count += 1
            current_position = 0
            if bar_count <= seed_bar_count:
                continue
        elif bar_count <= seed_bar_count:
            continue
        ts = tokenizer.decode_token(t)
        if ts.startswith('<Program '):
            # 提取 program 编号: "<Program 0>" → 0, "<Program 0_1>" → 0
            prog_str = ts[len('<Program '):-1]
            try:
                program_and_voice = prog_str.split('_', 1)
                current_program = int(program_and_voice[0])
                if len(program_and_voice) == 2:
                    current_voice = int(program_and_voice[1])
                else:
                    # 与 renderer._parse_events 同口径：不带 `_N` 的
                    # `<Program 0>` 会把声部槽复位到 0（下一个 Voice token
                    # 再覆盖）。这里不复位的话，生成区里 `<Program 0>` 之后
                    # 若没有 `<Voice>`，音符会被归到上一个 Voice —— 实测
                    # 20 小节生成 token 侧 28/96、XML 侧 68/56，保真度算成
                    # 0.00 → C 层判 reset_section → 整首生成被中止在 11 小节。
                    current_voice = 0
                programs_seen.add(current_program)
            except ValueError:
                pass
        elif ts.startswith('<Voice '):
            try:
                current_voice = int(ts[len('<Voice '):-1])
            except ValueError:
                pass
        elif ts.startswith(position_prefix):
            try:
                current_position = int(ts[len(position_prefix) + 1:-1])
            except ValueError:
                current_position = 0
        elif ts.startswith(tonic_prefix):
            name = ts[len(tonic_prefix) + 1:-1]
            # tonic_name_to_midi is a module-level helper, not a tokenizer
            # method; a minor key name such as 'Am' is not in its table.
            current_tonic_midi = tonic_name_to_midi(name.removesuffix('m'))
        elif ts.startswith(tokenizer.TUPLET_START):
            try:
                _a, _n = ts[len(tokenizer.TUPLET_START) + 1:-1].split(':')
                _tuplet_by_voice[current_voice] = (int(_a), int(_n))
            except ValueError:
                pass
        elif ts == tokenizer.TUPLET_END:
            _tuplet_by_voice[current_voice] = None
        elif ts.startswith(note_on_prefix):
            if current_program == 0:
                group = 0 if current_voice in _piano_right else 1
                token_part_notes[group] = token_part_notes.get(group, 0) + 1
            else:
                group = 2 + current_program
                token_part_notes[group] = token_part_notes.get(group, 0) + 1
            try:
                interval = int(ts[len(note_on_prefix) + 1:-1])
            except ValueError:
                interval = 0
            pending_pitch = max(0, min(127, current_tonic_midi + interval))
            # Snapshot the position at Note_ON: a <Position> token appearing
            # between Note_ON and Duration must not move this note.
            pending_position = current_position
            # 连音同样在 Note_ON 时刻快照（renderer 把 tuplet 挂在 pending_notes
            # 上，改 <TupletEnd> 只影响后续音符）。
            pending_tuplet = _tuplet_by_voice.get(current_voice)
        elif ts.startswith(tokenizer.DURATION):
            if pending_pitch is not None:
                try:
                    dur_pos = int(ts[len(tokenizer.DURATION) + 1:-1])
                except ValueError:
                    dur_pos = 1
                dur_pos = _tuplet_scaled_dur_pos(dur_pos, pending_tuplet)
                token_note_keys.append(
                    (bar_count, pending_position, pending_pitch, dur_pos))
                pending_pitch = None

    result['token_note_counts'] = dict(token_part_notes)

    # ── 从 MusicXML 统计 ──
    try:
        score = parse_musicxml(musicxml_path)
    except Exception:
        result['ok'] = False
        result['part_mismatches'].append('MusicXML 解析失败')
        return result

    xml_part_notes: dict[int, int] = {}
    xml_note_keys: list[tuple[int, int, int, int]] = []
    for m in score.measures:
        if m.number <= seed_bar_count:
            continue
        for n in m.notes:
            if not n.is_rest and n.pitch is not None:
                part_idx = n.staff - 1 if n.staff > 0 else 0
                xml_part_notes[part_idx] = \
                    xml_part_notes.get(part_idx, 0) + 1
                # Note.onset / Note.duration are in quarterLength units for
                # every time signature (parser divides by beat_unit and
                # _convert_score multiplies it back). v0.4.2: one grid
                # position is a fixed sixteenth note, so * 4 converts for any
                # meter; the clamp is the Position vocabulary bound.
                pos = max(0, min(tokenizer.grid_size - 1,
                                 int(round(n.onset * 4))))
                dur_pos = max(1, min(tokenizer.grid_size,
                                     int(round(n.duration * 4))))
                xml_note_keys.append((m.number, pos, int(n.pitch), dur_pos))

    result['xml_note_counts'] = dict(xml_part_notes)

    # ── 内容对比（小节 + 位置 + 音高 + 时值），不只是数量 ──
    # Comparing counts only let a render with every pitch transposed or every
    # onset collapsed pass with fidelity 1.0.
    if token_note_keys and xml_note_keys:
        from collections import Counter
        tok_c = Counter(token_note_keys)
        xml_c = Counter(xml_note_keys)
        shared = sum((tok_c & xml_c).values())
        total_keys = max(len(token_note_keys), len(xml_note_keys))
        result['content_match'] = shared / total_keys if total_keys else 0.0
        content_bad = total_keys - shared
        if content_bad:
            result['part_mismatches'].append(
                f'内容不一致: {content_bad}/{total_keys} 个音符的 '
                '(小节, 音高, 时值) 不匹配')
            result['missing_notes'] += content_bad
    elif token_note_keys or xml_note_keys:
        result['content_match'] = 0.0

    # ── 对比 ──
    total_token_notes = sum(token_part_notes.values())
    total_xml_notes = sum(xml_part_notes.values())
    if total_token_notes > total_xml_notes:
        result['missing_notes'] = total_token_notes - total_xml_notes
        result['part_mismatches'].append(
            f'总音符: token={total_token_notes} XML={total_xml_notes} '
            '(渲染器丢失音符)')
    elif total_xml_notes > total_token_notes:
        result['extra_notes'] = total_xml_notes - total_token_notes
        result['part_mismatches'].append(
            f'总音符: token={total_token_notes} XML={total_xml_notes} '
            '(渲染器多出音符)')

    # 钢琴声部槽渲染为两行谱表：活跃槽前一半→staff 0，后一半→staff 1。
    # 只有单钢琴场景才做分部严格对比；多 Program 在 fast renderer 中
    # 的 program→part 身份不稳定，先以总音符数和丢/多音检测为准。
    if programs_seen <= {0} and total_token_notes == total_xml_notes:
        for group in (0, 1):
            tn = token_part_notes.get(group, 0)
            xn = xml_part_notes.get(group, 0)
            if tn != xn:
                result['part_mismatches'].append(
                    f'Piano staff {group}: token={tn} XML={xn}')
                if tn > xn:
                    result['missing_notes'] += tn - xn
                else:
                    result['extra_notes'] += xn - tn

    # 计算保真度
    denominator = max(total_token_notes, total_xml_notes)
    if denominator > 0:
        fidelity = 1.0 - (
            result['missing_notes'] + result['extra_notes']) / denominator
        result['fidelity'] = max(0.0, fidelity)
    else:
        result['fidelity'] = 0.0

    # Content mismatches are hard failures: a score whose pitches or onsets
    # are wrong is not a usable roundtrip even if the counts agree.
    content_ok = result.get('content_match', 1.0) >= 0.7
    result['ok'] = (
        result['fidelity'] >= 0.7
        and content_ok
        and len(result['part_mismatches']) <= 2
    )
    return result


def c_review_to_feedback(
    inspections: list[BarInspection],
    comparison: dict | None = None,
    num_parts: int = 2,
) -> CFeedback:
    """将 MusicXML 审查 + 对比结果翻译为 B 可直接消费的 CFeedback。

    B 在下一段生成前调用这个函数，根据反馈调整硬约束和参数。

    Args:
        inspections: review_musicxml() 的输出
        comparison: compare_tokens_to_xml() 的输出（可选）
        num_parts: 预期的声部数

    Returns:
        CFeedback 结构体
    """
    fb = CFeedback()

    if not inspections:
        return fb

    # ── 汇总审查发现 ──
    total_bars = len(inspections)
    silent_parts: dict[int, int] = {}  # part → 沉默 bar 数
    crossing_bars = 0
    extreme_bars = 0
    range_violations_total = 0

    for insp in inspections:
        for part_idx, silent in insp.part_silent.items():
            if silent:
                silent_parts[part_idx] = silent_parts.get(part_idx, 0) + 1
        if insp.voice_crossing:
            crossing_bars += 1
        if insp.density_extreme:
            extreme_bars += 1
        range_violations_total += len(insp.range_violations)

        # 收集音域违规的 pitch → ban
        for v in insp.range_violations:
            # 解析 "P0 bar5: pitch 127 > 108" → 提取 pitch
            import re
            m = re.search(r'pitch (\d+)', v)
            if m:
                fb.ban_pitches.add(int(m.group(1)))

    # ── 声部沉默 → 强制切换 + bias ──
    for part_idx in range(num_parts):
        silent_count = silent_parts.get(part_idx, 0)
        silent_ratio = silent_count / max(total_bars, 1)

        if silent_ratio > 0.5:
            fb.silence_alert.add(part_idx)
            fb.force_part_switch = True
            fb.part_bias[part_idx] = 2.0  # 强偏置
            fb.section_alerts.append(
                f'Part {part_idx} 沉默率 {silent_ratio:.0%}，强制声部切换+bias=2.0')
        elif silent_ratio > 0.2:
            fb.part_bias[part_idx] = 1.3
            fb.section_alerts.append(
                f'Part {part_idx} 沉默率 {silent_ratio:.0%}，偏置=1.3')

    # ── 声部交错 → 收紧音域 ──
    if crossing_bars > total_bars * 0.3:
        fb.ban_octave_below = 2   # 禁止太低（交错通常是因为低音声部太高）
        fb.temperature_delta -= 0.1
        fb.complexity_delta -= 1.0
        fb.section_alerts.append(
            f'声部交错率 {crossing_bars}/{total_bars}，收紧音域+temperature-0.1')

    # ── 密度极端 ──
    if extreme_bars > total_bars * 0.3:
        fb.complexity_delta -= 1.5
        fb.temperature_delta -= 0.05
        fb.section_alerts.append(
            f'密度极端率 {extreme_bars}/{total_bars}，complexity-1.5')

    # ── 音域违规 ──
    if range_violations_total > 3:
        fb.ban_octave_above = 7  # 禁 C8 及以上
        fb.ban_octave_below = 1  # 禁 C1 及以下
        fb.section_alerts.append(
            f'音域违规 {range_violations_total} 处，ban octave <2 & >7')

    # ── Roundtrip 对比反馈 ──
    if comparison and not comparison.get('ok', True):
        fidelity = comparison.get('fidelity', 1.0)
        fb.section_alerts.append(
            f'Token↔XML 保真度 {fidelity:.2f}: {comparison.get("part_mismatches", [])}')
        if fidelity < 0.5:
            fb.fatal = 'reset_section'
            fb.fatal_reason = f'Roundtrip 保真度过低 ({fidelity:.2f})'

    # ── 综合致命判定 ──
    if all(silent_parts.get(p, 0) > total_bars * 0.8 for p in range(num_parts)):
        fb.fatal = 'abort'
        fb.fatal_reason = '所有声部大面积沉默'

    return fb


def apply_c_feedback_to_bans(
    feedback: CFeedback,
    hard_bans: object,  # BHardBans
    gen_params: object,  # GenerationParams
    tokenizer=None,
    tonic_midi: int = 60,
) -> dict:
    """将 CFeedback 应用到 B 的硬约束和生成参数。

    在每段生成前调用，修改 hard_bans 和 gen_params。

    Args:
        feedback: c_review_to_feedback() 的输出
        hard_bans: BHardBans 实例
        gen_params: GenerationParams 实例

    Returns:
        {'actions': [...], 'fatal': str|None}
    """
    actions = []

    if tokenizer is None:
        from chopinote_dataset.tokenizer import REMITokenizer
        tokenizer = REMITokenizer()

    def _ban_interval(interval: int):
        interval = max(-60, min(60, int(interval)))
        if hard_bans is None:
            return
        hard_bans.c_feedback_intervals.add(interval)
        hard_bans.c_feedback_tokens.add(
            tokenizer.encode_token(f'<Note_ON {interval}>'))

    # ── Token 禁令 ──
    if feedback.ban_pitches:
        for pid in feedback.ban_pitches:
            # CFeedback stores absolute MIDI pitches; model tokens store
            # tonic-relative semitone intervals.
            _ban_interval(int(pid) - int(tonic_midi))
        actions.append(f'ban_pitches: {len(feedback.ban_pitches)} pitches')

    if feedback.ban_intervals:
        for interval in feedback.ban_intervals:
            _ban_interval(interval)
        actions.append(f'ban_intervals: {sorted(feedback.ban_intervals)}')

    # ── 八度禁令 → banned_tokens (在 generate loop 中按需动态判定) ──
    if feedback.ban_octave_above is not None:
        if hard_bans is not None:
            hard_bans.c_ban_octave_above = feedback.ban_octave_above
        actions.append(f'ban_octave_above: {feedback.ban_octave_above}')
    if feedback.ban_octave_below is not None:
        if hard_bans is not None:
            hard_bans.c_ban_octave_below = feedback.ban_octave_below
        actions.append(f'ban_octave_below: {feedback.ban_octave_below}')
    if feedback.force_part_switch and hard_bans is not None:
        actions.append('force_part_switch: next voice bias requested')

    # ── 参数调节 ──
    if feedback.temperature_delta != 0.0:
        old_t = gen_params.temperature
        gen_params.temperature = max(0.2, min(2.5,
            gen_params.temperature + feedback.temperature_delta))
        actions.append(f'temperature: {old_t:.2f}→{gen_params.temperature:.2f}')

    if feedback.complexity_delta != 0.0:
        gen_params.complexity = max(0.5, min(10.0,
            gen_params.complexity + feedback.complexity_delta))
        actions.append(f'complexity: {gen_params.complexity:.1f}')

    if feedback.rest_penalty_delta != 0.0:
        gen_params.rest_penalty = max(0.0,
            gen_params.rest_penalty + feedback.rest_penalty_delta)
        actions.append(f'rest_penalty: {gen_params.rest_penalty:.1f}')

    return {
        'actions': actions,
        'fatal': feedback.fatal,
    }

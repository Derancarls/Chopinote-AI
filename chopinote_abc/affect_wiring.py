"""把 AffectBias 的 12 个参数接到采样 logits 上（v0.4.2-fix13）。

## 为什么需要这个模块

`chopinote_abc/affect.py` 的 `AffectCalculator` 会算出每小节的 8 维情感色彩，
`decision.apply_affect_bias()` 把它映射成 13 个生成参数（`AffectBias`）。

但实测接线状态是：**13 个参数里只有 `temperature` 真正生效**，其余 12 个
在生成代码里零引用 —— 也就是算完就扔掉。8 维情感分析做了约 95% 的计算，
只用到了 1/13 的输出。

本模块补齐这条接线：每个参数明确影响哪一类 token 的 logits。

## 设计原则

1. **只加偏置，不做硬禁令**。Affect 是"倾向"，不是"规则"；硬约束归 B1。
   所有偏置都用可加性 `logits[tid] += delta`，且幅度有上限。
2. **默认全零偏置**。`AffectBias` 的默认值对应中性情感，接入后行为不变，
   只有情感偏离中性（0.5）时才产生可见影响。
3. **不碰 `temperature`**。那个由调用方单独处理（已有逻辑）。
4. **可选关闭**。由 `GenerationParams.use_affect_bias` 控制。

## 各参数的语义与接法

| 参数 | 来源维度 | 接法 |
|------|---------|------|
| `major_key_bias` | brightness | 大调音级的 Note_ON 加分（明亮→偏大调） |
| `dissonance_tolerance` | tension | 高不协和音程的惩罚（容忍度高→少罚） |
| `tonic_field_strength` | stability | 偏离主音的 Note_ON 惩罚（稳定→更贴主音） |
| `modulation_allowance` | stability | `<Tonic>` 变更的偏置（允许→加分） |
| `density_ceiling` | energy | 本 bar 音符数接近上限时压制 Note_ON |
| `rest_penalty` | energy | `<Rest>` 的偏置（能量高→少休止） |
| `register_bias_low` | warmth | 低音区（< C4）Note_ON 偏置 |
| `register_bias_high` | warmth | 高音区（> C6）Note_ON 偏置 |
| `harmonic_rhythm` | depth | 当前 bar 已有音符数→和声变化频率约束 |
| `step_bonus` | motion | 级进（±1..2 半音）加分 |
| `leap_penalty` | motion | 大跳（>4 半音）惩罚 |
| `cadence_strength` | closure | 终止区内的 `<Cad>` 与收束行为 |

## 幅度约束

所有偏置经 `LOGIT_SCALE` 缩放并 clamp，避免单参数主导采样。情感偏离中性
到极值（0 或 1）时，单个参数最大影响约 ±2.0 logits —— 足以改变倾向，
但不足以压过 content_mask 和 hard_bans。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover
    from chopinote_abc.decision import AffectBias

# 所有 affect 偏置的全局缩放。实测 logits 量级在 ±10 左右，
# 2.0 的偏置能明显改变采样倾向但不至于完全锁死选择。
LOGIT_SCALE = 2.0

# 单个参数允许的最大 |偏置|
MAX_ABS_BIAS = 2.0

# 中性情感的基准值（AffectVector.neutral() 经 AFFECT_PARAM_MAP 映射的结果）。
#
# 关键理解：AffectBias 的字段是**绝对参数值**（如 rest_penalty=1.25、
# density_ceiling=10.0），不是"偏置增量"。所以接线时必须用「当前值 − 中性
# 基准值」作为偏置量，否则中性情感也会产生非零影响，改变默认生成行为。
_NEUTRAL = {
    'major_key_bias': 0.0,
    'dissonance_tolerance': 0.5,
    'tonic_field_strength': 0.65,
    'modulation_allowance': 0.5,
    'density_ceiling': 10.0,
    'rest_penalty': 1.25,
    'register_bias_low': 0.0,
    'register_bias_high': 0.0,
    'harmonic_rhythm': 1.5,
    'step_bonus': 0.0,
    'leap_penalty': 0.0,
    'cadence_strength': 0.5,
}


def _rel(bias, name: str) -> float:
    """取参数相对中性基准的偏离量。"""
    return float(getattr(bias, name, _NEUTRAL.get(name, 0.0))) - _NEUTRAL.get(name, 0.0)

# Note_ON 的主音相对音程范围（与词表一致）
_MIN_INTERVAL = -60
_MAX_INTERVAL = 60

# 大调音级（相对主音的半音数）
_MAJOR_DEGREES = frozenset({0, 2, 4, 5, 7, 9, 11})

# 高不协和音程（相对主音，取模 12）：小二度、大二度、三全音、小七度
_DISSONANT = frozenset({1, 2, 6, 10, 11})

# 低音区 / 高音区的相对音程分界（主音为 C4=60 时，
# -24 约等于 C2，+24 约等于 C6）
_LOW_REGISTER = -24
_HIGH_REGISTER = 24


def _clamp(v: float) -> float:
    return max(-MAX_ABS_BIAS, min(MAX_ABS_BIAS, v))


def apply_affect_to_logits(
    logits,
    bias: 'AffectBias',
    tokenizer,
    *,
    current_interval: int | None = None,
    notes_in_bar: int = 0,
    bar_capacity: int = 16,
    in_cadence_zone: bool = False,
) -> dict[str, int]:
    """把 AffectBias 的 12 个参数施加到 logits 上（原地修改）。

    Args:
        logits: (1, V) 或 (V,) 的 logits 张量，原地修改
        bias: apply_affect_bias() 的输出
        tokenizer: REMITokenizer，用于取各类 token 的 ID
        current_interval: 本 voice 上一个音的相对音程（用于 step/leap 判定）
        notes_in_bar: 当前小节已有的音符数（用于 density_ceiling）
        bar_capacity: 当前拍号的小节容量
        in_cadence_zone: 是否在终止区（用于 cadence_strength）

    Returns:
        {参数名: 实际施加的 token 数}，便于日志与测试断言
    """
    try:
        import torch
    except ImportError:  # pragma: no cover
        return {}

    applied: dict[str, int] = {}
    vec = logits if logits.dim() == 1 else logits[0]
    V = vec.size(0)

    def _note_on_id(interval: int) -> int | None:
        if not (_MIN_INTERVAL <= interval <= _MAX_INTERVAL):
            return None
        try:
            tid = tokenizer.encode_token(f'<Note_ON {interval}>')
        except Exception:  # noqa: BLE001
            return None
        return tid if 0 <= tid < V else None

    def _add(tid: int | None, delta: float, param: str) -> None:
        if tid is None or abs(delta) < 1e-9:
            return
        vec[tid] += _clamp(delta)
        applied[param] = applied.get(param, 0) + 1

    # ── 1. major_key_bias：明亮 → 大调音级加分 ──────────────
    mkb = _rel(bias, 'major_key_bias')
    if abs(mkb) > 1e-9:
        for iv in range(_MIN_INTERVAL, _MAX_INTERVAL + 1):
            if (iv % 12) in _MAJOR_DEGREES:
                _add(_note_on_id(iv), mkb * LOGIT_SCALE, 'major_key_bias')

    # ── 2. dissonance_tolerance：容忍度 0..1，越高越少罚不协和 ──
    # 公式：惩罚 = (0.5 - tol) * SCALE，tol=0.5 时中性
    dt = -_rel(bias, 'dissonance_tolerance') * LOGIT_SCALE
    if abs(dt) > 1e-9:
        for iv in range(_MIN_INTERVAL, _MAX_INTERVAL + 1):
            if (iv % 12) in _DISSONANT:
                _add(_note_on_id(iv), dt, 'dissonance_tolerance')

    # ── 3. tonic_field_strength：越强越贴主音 ──────────────
    tfs = _rel(bias, 'tonic_field_strength') * LOGIT_SCALE
    if abs(tfs) > 1e-9:
        for iv in range(_MIN_INTERVAL, _MAX_INTERVAL + 1):
            if (iv % 12) != 0:
                _add(_note_on_id(iv), -tfs, 'tonic_field_strength')

    # ── 4. modulation_allowance：是否允许换调 ──────────────
    ma = _rel(bias, 'modulation_allowance') * LOGIT_SCALE
    if abs(ma) > 1e-9:
        try:
            for name in getattr(tokenizer, 'TONIC_NAMES', []):
                _add(tokenizer.encode_token(f'<Tonic {name}>'), ma,
                     'modulation_allowance')
        except Exception:  # noqa: BLE001
            pass

    # ── 5. density_ceiling：接近上限时压制 Note_ON ─────────
    # 只在已经超过 80% 上限后才开始压制，避免影响正常段落
    ceiling_rel = _rel(bias, 'density_ceiling') / 10.0   # -1..+1 量级
    if notes_in_bar > 0 and bar_capacity > 0 and abs(ceiling_rel) > 1e-9:
        ratio = notes_in_bar / max(1, bar_capacity)
        # 能量高（ceiling 高）→ 允许更密；能量低 → 更早压制
        threshold = 0.8 - ceiling_rel * 0.3
        if ratio > threshold:
            over = min(1.0, (ratio - threshold) / max(1e-6, 1 - threshold))
            ceiling_head = -over * LOGIT_SCALE
            cnt = 0
            for iv in range(_MIN_INTERVAL, _MAX_INTERVAL + 1):
                tid = _note_on_id(iv)
                if tid is not None:
                    vec[tid] += _clamp(ceiling_head)
                    cnt += 1
            if cnt:
                applied['density_ceiling'] = cnt

    # ── 6. rest_penalty：能量高 → 少休止 ───────────────────
    rp = -_rel(bias, 'rest_penalty') * (LOGIT_SCALE / 2.0)
    if abs(rp) > 1e-9:
        try:
            _add(tokenizer.encode_token(tokenizer.REST), rp, 'rest_penalty')
        except Exception:  # noqa: BLE001
            pass

    # ── 7/8. register_bias_low / high：音区倾向 ───────────
    rbl = _rel(bias, 'register_bias_low')
    rbh = _rel(bias, 'register_bias_high')
    if abs(rbl) > 1e-9:
        for iv in range(_MIN_INTERVAL, _LOW_REGISTER + 1):
            _add(_note_on_id(iv), rbl * LOGIT_SCALE, 'register_bias_low')
    if abs(rbh) > 1e-9:
        for iv in range(_HIGH_REGISTER, _MAX_INTERVAL + 1):
            _add(_note_on_id(iv), rbh * LOGIT_SCALE, 'register_bias_high')

    # ── 9. harmonic_rhythm：和声变化频率 ──────────────────
    # 值越小 → 越倾向保持（压制本 bar 内新的 Note_ON 密集出现）
    hr = -_rel(bias, 'harmonic_rhythm') * (LOGIT_SCALE / 4.0)
    if abs(hr) > 1e-9 and notes_in_bar > 0:
        cnt = 0
        for iv in range(_MIN_INTERVAL, _MAX_INTERVAL + 1):
            tid = _note_on_id(iv)
            if tid is not None:
                vec[tid] += _clamp(hr)
                cnt += 1
        if cnt:
            applied['harmonic_rhythm'] = cnt

    # ── 10/11. step_bonus / leap_penalty：旋律走向 ────────
    if current_interval is not None:
        sb = _rel(bias, 'step_bonus') * LOGIT_SCALE
        lp = _rel(bias, 'leap_penalty') * LOGIT_SCALE
        if abs(sb) > 1e-9:
            for d in (-2, -1, 1, 2):
                _add(_note_on_id(current_interval + d), sb, 'step_bonus')
        if abs(lp) > 1e-9:
            for iv in range(_MIN_INTERVAL, _MAX_INTERVAL + 1):
                if abs(iv - current_interval) > 4:
                    _add(_note_on_id(iv), lp, 'leap_penalty')

    # ── 12. cadence_strength：终止区收束 ──────────────────
    if in_cadence_zone:
        cs = _rel(bias, 'cadence_strength') * LOGIT_SCALE
        if abs(cs) > 1e-9:
            try:
                for name in getattr(tokenizer, 'CADENCE_NAMES', []):
                    _add(tokenizer.encode_token(f'<Cad {name}>'), cs,
                         'cadence_strength')
            except Exception:  # noqa: BLE001
                pass

    return applied

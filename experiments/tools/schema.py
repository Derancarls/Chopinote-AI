"""消融试验 YAML schema 校验。

纯 stdlib + PyYAML。suites/*.yaml 与 records/*.md 的字段规范见 SCHEMA.md。
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

# 三档成本。tier 决定 run.py 用哪套规模与入口。
TIERS = ('infer', 'proxy-s', 'proxy-l', 'full')

# 架构 flag：控制 nn.Module 创建的 10 个。关闭后 state_dict 少键，
# 旧 checkpoint 加载会静默跳过，因此这些只能走重训档。
ARCHITECTURE_FLAGS = (
    'use_ssf', 'use_section_attention', 'use_voice_identity', 'use_voice_bias',
    'use_voice_count', 'use_figuration', 'use_cadence', 'use_dur_sat',
    'use_measure_in_section', 'use_func_section', 'use_func_bar',
    'use_func_beat', 'use_qk_norm', 'use_head_scale',
)

# 纯行为 flag：不创建参数，旧 checkpoint 可加载。
BEHAVIOR_FLAGS = (
    'use_ssf_reconstruction', 'use_circular_ssf_loss',
    'use_voice_weighted_loss', 'use_sequence_packing',
)

# 各档的代理模型规模。side_channel_share 是侧信道 embedding 的参数量占比，
# 用来提示消融幅度相对全量模型的失真程度。
#
# 侧信道都是 nn.Embedding(vocab, d_model) / nn.Linear(12, d_model)，参数量随
# d_model 线性缩放，所以代理模型里它们的占比被放大：proxy-s 约 1.5%，
# 全量约 0.034%（约 44x，不是固定参数量的 380x）。
TIER_SCALES: dict[str, dict[str, Any]] = {
    'infer': {'entry': 'batch_evaluate', 'side_channel_share': None},
    'proxy-s': {
        'entry': 'run_curriculum_training',
        'model': {'d_model': 256, 'n_layers': 4, 'n_heads': 4, 'd_ff': 1024},
        'side_channel_share': 0.0149,
    },
    'proxy-l': {
        'entry': 'run_curriculum_training',
        'model': {'d_model': 512, 'n_layers': 6, 'n_heads': 8, 'd_ff': 2048},
        'side_channel_share': 0.0053,
    },
    'full': {'entry': 'run_curriculum_training', 'side_channel_share': 0.00034},
}

# 训练侧可覆盖字段（TrainingConfig 子集，够用且安全）
TRAIN_FIELDS = (
    'total_steps', 'warmup_steps', 'lr', 'batch_size', 'grad_accum_steps',
    'frame_weight', 'position_token_loss_weight', 'repetition_penalty',
    'z_loss_weight', 'ema_beta', 'aux_head_lr_mult', 'attn_bias_lr_mult',
    'gradient_checkpointing', 'use_sequence_packing', 'dropout_schedule',
)

# 生成侧可覆盖字段（infer 档）
GEN_FIELDS = (
    'temperature', 'top_k', 'max_bars', 'max_retries', 'form',
    'use_contour_bias', 'use_motif_guidance', 'use_dramatic_curve',
    'use_affect_bias', 'use_motif_transform', 'ssf_template',
    'use_cadence_boost', 'use_note_on_range', 'enable_a3', 'enable_c_feedback',
)


class SchemaError(ValueError):
    """suite YAML 不符合 schema。"""


@dataclasses.dataclass
class Trial:
    id: str
    tier: str
    desc: str = ''
    model: dict = dataclasses.field(default_factory=dict)
    train: dict = dataclasses.field(default_factory=dict)
    gen: dict = dataclasses.field(default_factory=dict)
    expect: str = ''
    promote_to: str | None = None


@dataclasses.dataclass
class Suite:
    suite: str
    baseline: dict
    trials: list[Trial]

    def baseline_tier(self) -> str:
        return self.baseline.get('tier', 'proxy-s')

    def scale(self, tier: str | None = None) -> dict[str, Any]:
        return TIER_SCALES[tier or self.baseline_tier()]


def _check_keys(where: str, given: dict, allowed: tuple[str, ...],
                known: tuple[str, ...] | None = None) -> None:
    """拒绝未知字段：静默忽略拼错的键会让试验跑成 baseline 而无人察觉。"""
    unknown = [k for k in given if k not in allowed]
    if unknown:
        raise SchemaError(f'{where}: 未知字段 {unknown}；允许 {list(allowed)}')
    if known is not None:
        bad = [k for k in given if k not in known]
        if bad:
            raise SchemaError(
                f'{where}: {bad} 不是可覆盖的模型/训练字段')


def load_suite(path: str | Path) -> Suite:
    """读取并校验一个 suite YAML。"""
    import yaml

    path = Path(path)
    try:
        raw = yaml.safe_load(path.read_text(encoding='utf-8'))
    except Exception as e:  # noqa: BLE001
        raise SchemaError(f'{path}: YAML 解析失败: {e}') from e

    if not isinstance(raw, dict):
        raise SchemaError(f'{path}: 顶层必须是 mapping')
    for key in ('suite', 'baseline', 'trials'):
        if key not in raw:
            raise SchemaError(f'{path}: 缺少顶层字段 {key!r}')

    baseline = raw['baseline']
    if not isinstance(baseline, dict):
        raise SchemaError(f'{path}: baseline 必须是 mapping')
    if baseline.get('tier') not in TIERS:
        raise SchemaError(
            f"{path}: baseline.tier={baseline.get('tier')!r} 不在 {TIERS}")

    trials: list[Trial] = []
    seen: set[str] = set()
    for i, t in enumerate(raw['trials'] or []):
        where = f'{path}: trials[{i}]'
        if not isinstance(t, dict):
            raise SchemaError(f'{where} 必须是 mapping')
        if 'id' not in t:
            raise SchemaError(f'{where} 缺少 id')
        tid = t['id']
        if tid in seen:
            raise SchemaError(f'{where}: id {tid!r} 重复')
        seen.add(tid)
        if t.get('tier') not in TIERS:
            raise SchemaError(f"{where}: tier={t.get('tier')!r} 不在 {TIERS}")
        if t.get('promote_to') is not None and t['promote_to'] not in TIERS:
            raise SchemaError(f"{where}: promote_to={t['promote_to']!r} 不在 {TIERS}")

        model = t.get('model') or {}
        train = t.get('train') or {}
        gen = t.get('gen') or {}
        _check_keys(f'{where}.model', model, ARCHITECTURE_FLAGS + BEHAVIOR_FLAGS)
        _check_keys(f'{where}.train', train, TRAIN_FIELDS)
        _check_keys(f'{where}.gen', gen, GEN_FIELDS)

        # 架构 flag 关掉后必须重训：infer 档会静默失效。
        arch_off = [k for k, v in model.items()
                    if k in ARCHITECTURE_FLAGS and v is False]
        if arch_off and t['tier'] == 'infer':
            raise SchemaError(
                f'{where}: 关闭架构 flag {arch_off} 需要重训，tier 不能是 infer'
                '（旧 checkpoint 缺对应参数，会被静默跳过）')

        trials.append(Trial(
            id=tid, tier=t['tier'], desc=t.get('desc', ''),
            model=model, train=train, gen=gen,
            expect=t.get('expect', ''), promote_to=t.get('promote_to'),
        ))

    if not trials:
        raise SchemaError(f'{path}: trials 不能为空')
    return Suite(suite=raw['suite'], baseline=baseline, trials=trials)


def validate_dir(directory: str | Path) -> list[Suite]:
    """校验目录下所有 suite，返回成功的列表。"""
    directory = Path(directory)
    out: list[Suite] = []
    for path in sorted(directory.glob('*.yaml')):
        out.append(load_suite(path))
    return out

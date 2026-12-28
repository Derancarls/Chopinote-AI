"""消融试验 YAML schema 校验。

纯 stdlib + PyYAML。suites/*.yaml 与 records/*.md 的字段规范见 SCHEMA.md。
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

# 成本档。tier 决定 run.py 用哪套规模与入口。
# cpu-tiny 只用于 CPU 端到端链路验证，不能用于质量评估或消融结论。
TIERS = ('infer', 'proxy-s', 'proxy-l', 'full', 'cpu-tiny')

# 架构 flag：控制 nn.Module 创建 / checkpoint 参数集合。关闭或打开后
# state_dict 键集合变化，旧 checkpoint 加载会静默跳过或随机初始化，
# 因此这些只能走重训档。
ARCHITECTURE_FLAGS = (
    'use_ssf', 'use_section_attention', 'use_voice_identity', 'use_voice_bias',
    'use_voice_count', 'use_figuration', 'use_cadence', 'use_dur_sat',
    'use_measure_in_section', 'use_func_section', 'use_func_bar',
    'use_func_beat', 'use_qk_norm', 'use_head_scale',
    # 会创建投影/嵌入参数（cadence_proj / harmony color），同样影响
    # checkpoint 键集合；打开时旧 checkpoint 缺参数会被随机初始化。
    'use_cadence_contrastive', 'use_harmony_color',
)

# 纯行为 flag：不创建参数，旧 checkpoint 可加载。
# 注意：use_sequence_packing 是 TrainingConfig 字段，不在其中（见 train:）。
BEHAVIOR_FLAGS = (
    'use_ssf_reconstruction', 'use_circular_ssf_loss',
    'use_voice_weighted_loss',
)

# 各档的代理模型规模。side_channel_share 是侧信道 embedding 的参数量占比，
# 用来提示消融幅度相对全量模型的失真程度。
TIER_SCALES: dict[str, dict[str, Any]] = {
    'infer': {'entry': 'batch_evaluate', 'side_channel_share': None},
    'proxy-s': {
        'entry': 'run_curriculum_training',
        'model': {'d_model': 256, 'n_layers': 4, 'n_heads': 4, 'd_ff': 1024,
                  'max_seq_len': 1024},
        'side_channel_share': 0.0149,
    },
    'proxy-l': {
        'entry': 'run_curriculum_training',
        'model': {'d_model': 512, 'n_layers': 6, 'n_heads': 8, 'd_ff': 2048,
                  'max_seq_len': 2048},
        'side_channel_share': 0.0053,
    },
    'full': {'entry': 'run_curriculum_training', 'side_channel_share': 0.00034},
    'cpu-tiny': {
        'entry': 'run_curriculum_training',
        'model_scale': 'cpu-tiny',
        'model': {'d_model': 64, 'n_layers': 2, 'n_heads': 4, 'd_ff': 128,
                  'max_seq_len': 512},
        'side_channel_share': None,
        'note': 'CPU 端到端链路验证（约 0.15M 参数），不能用于质量评估或消融结论',
    },
}

# 训练侧可覆盖字段。
# - 直接进 TrainingConfig 的字段通过 --train-override 传入；
# - phase1_steps / phase2_steps / phase_mode 由 run.py 翻译成 CLI 参数
#   （多阶段训练读的是 PhaseConfig，不是 TrainingConfig.total_steps）。
TRAIN_FIELDS = (
    'total_steps', 'warmup_steps', 'lr', 'batch_size', 'grad_accum_steps',
    'frame_weight', 'position_token_loss_weight', 'repetition_penalty',
    'z_loss_weight', 'ema_beta', 'aux_head_lr_mult', 'attn_bias_lr_mult',
    'gradient_checkpointing', 'use_sequence_packing', 'dropout_schedule',
    'logging_steps', 'eval_steps', 'save_steps', 'max_eval_batches',
    'strict_condition_sources',
    # 预算拆分 / 阶段模式（run.py 翻译，不进 --train-override）
    'phase1_steps', 'phase2_steps', 'phase_mode',
)

# 生成侧可覆盖字段（infer 档）。samples_per_seed / temperatures 由 run.py
# 翻译成 CLI 参数，其余进 --gen-override。
GEN_FIELDS = (
    'temperature', 'top_k', 'max_bars', 'max_retries', 'form',
    'use_contour_bias', 'use_motif_guidance', 'use_dramatic_curve',
    'use_affect_bias', 'use_motif_transform', 'ssf_template',
    'use_cadence_boost', 'use_note_on_range', 'enable_a3', 'enable_c_feedback',
    'use_theory_bans', 'use_range_bans',
    'samples_per_seed', 'temperatures',
)

# 顶层 / baseline 可选的 data 配置（路径、LMDB、评估与 benchmark 设置）。
DATA_FIELDS = (
    'midi_train_list', 'musicxml_train_list', 'val_list', 'eval_seed_list',
    'data_dir', 'use_lmdb', 'lmdb_path',
    'eval_enabled', 'eval_interval', 'eval_samples', 'eval_max_bars',
    'eval_temperatures', 'eval_after_train',
    'benchmark_mode',          # 'off' | 'snapshot' | 'synthetic'
    'benchmark_snapshot',      # snapshot 模式：seed 快照路径
    'benchmark_k',             # 每 seed 生成样本数（默认 1）
    'benchmark_max_bars',      # 续写小节数（bench 要求 32）
    'benchmark_temperature', 'benchmark_top_k',
    'benchmark_use_judge', 'benchmark_reference_manifest', 'benchmark_reference_corpus',
    'benchmark_synthetic_seeds',  # synthetic 模式：合成 seed 数量
    'benchmark_seed',          # synthetic 模式的合成种子
    # 运行模式：development（默认，允许 synthetic/少量 seed）/ smoke /
    # research（正式研究：必须真实 benchmark 快照 + 参考语料）
    'run_mode',
)

# 顶层 / baseline 可选的其他设置。
OPTION_FIELDS = (
    'checkpoint',          # infer 档固定 checkpoint（或 baseline.checkpoint）
    'keep_checkpoints',    # 'all' 或整数（保留最新 N 个 step checkpoint）
    'eval_after_train',    # 训练后是否自动跑生成评测（默认 True）
)

PHASE_MODES = ('curriculum', 'single')
BENCHMARK_MODES = ('off', 'snapshot', 'synthetic')
RUN_MODES = ('development', 'smoke', 'research')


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
    data: dict = dataclasses.field(default_factory=dict)
    options: dict = dataclasses.field(default_factory=dict)

    def baseline_tier(self) -> str:
        return self.baseline.get('tier', 'proxy-s')

    def scale(self, tier: str | None = None) -> dict[str, Any]:
        return TIER_SCALES[tier or self.baseline_tier()]

    def repeat_seeds(self) -> list[int]:
        seeds = self.baseline.get('repeat_seeds') or [42]
        return [int(s) for s in seeds]


def _check_keys(where: str, given: dict, allowed: tuple[str, ...],
                known: tuple[str, ...] | None = None) -> None:
    """拒绝未知字段：静默忽略拼错的键会让试验跑成 baseline 而无人察觉。"""
    if not isinstance(given, dict):
        raise SchemaError(f'{where}: 必须是 mapping，实际为 {type(given).__name__}')
    unknown = [k for k in given if k not in allowed]
    if unknown:
        raise SchemaError(f'{where}: 未知字段 {unknown}；允许 {list(allowed)}')
    if known is not None:
        bad = [k for k in given if k not in known]
        if bad:
            raise SchemaError(
                f'{where}: {bad} 不是可覆盖的模型/训练字段')


def _check_seeds(where: str, seeds: Any) -> list[int]:
    if not isinstance(seeds, list) or not seeds:
        raise SchemaError(f'{where}: repeat_seeds 必须是非空列表')
    out: list[int] = []
    for s in seeds:
        if isinstance(s, bool) or not isinstance(s, int):
            raise SchemaError(f'{where}: repeat_seeds 元素必须是整数，实际 {s!r}')
        out.append(s)
    if len(set(out)) != len(out):
        raise SchemaError(f'{where}: repeat_seeds 有重复值 {out}')
    if len(out) < 2:
        raise SchemaError(
            f'{where}: repeat_seeds 至少 2 个不同 seed（当前 {out}）；'
            '没有重复种子无法区分「组件无效」与「随机波动」')
    return out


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
    _check_keys(f'{path}', raw,
                ('suite', 'baseline', 'trials', 'data') + OPTION_FIELDS)

    baseline = raw['baseline']
    if not isinstance(baseline, dict):
        raise SchemaError(f'{path}: baseline 必须是 mapping')
    if baseline.get('tier') not in TIERS:
        raise SchemaError(
            f"{path}: baseline.tier={baseline.get('tier')!r} 不在 {TIERS}")
    _check_keys(f'{path}: baseline', baseline,
                ('tier', 'model', 'train', 'gen', 'repeat_seeds', 'desc')
                + OPTION_FIELDS)

    data = raw.get('data') or {}
    _check_keys(f'{path}: data', data, DATA_FIELDS)
    baseline_data = baseline.get('data') or {}
    if baseline_data:
        _check_keys(f'{path}: baseline.data', baseline_data, DATA_FIELDS)
    for where, d in ((f'{path}: data', data),
                     (f'{path}: baseline.data', baseline_data)):
        bm = d.get('benchmark_mode')
        # YAML 1.1 把裸 `off`/`on` 解析成 bool；这里归一化回字符串
        if bm is False:
            d['benchmark_mode'] = bm = 'off'
        elif bm is True:
            raise SchemaError(
                f'{where}: benchmark_mode 不能写 on/true；'
                f'用 {BENCHMARK_MODES} 之一')
        if bm is not None and bm not in BENCHMARK_MODES:
            raise SchemaError(
                f'{where}: benchmark_mode={bm!r} 不在 {BENCHMARK_MODES}')
        if bm == 'snapshot' and not d.get('benchmark_snapshot'):
            raise SchemaError(
                f'{where}: benchmark_mode=snapshot 需要 benchmark_snapshot 路径')
        if bm == 'synthetic' and not d.get('benchmark_synthetic_seeds'):
            raise SchemaError(
                f'{where}: benchmark_mode=synthetic 需要 benchmark_synthetic_seeds')
        rm = d.get('run_mode')
        if rm is not None and rm not in RUN_MODES:
            raise SchemaError(
                f'{where}: run_mode={rm!r} 不在 {RUN_MODES}')
        if rm == 'research':
            if bm == 'synthetic':
                raise SchemaError(
                    f'{where}: run_mode=research 不允许 benchmark_mode=synthetic'
                    '（合成 benchmark 只能用于开发/冒烟）')
            if not (d.get('benchmark_reference_manifest')
                    or d.get('benchmark_reference_corpus')):
                raise SchemaError(
                    f'{where}: run_mode=research 需要指定参考语料'
                    '（benchmark_reference_manifest 或 benchmark_reference_corpus）')

    if 'repeat_seeds' in baseline:
        _check_seeds(f'{path}: baseline', baseline['repeat_seeds'])
    else:
        raise SchemaError(
            f'{path}: baseline 缺少 repeat_seeds（至少 2 个 seed）')

    # baseline 自身的 model/train/gen 也要校验
    b_model = baseline.get('model') or {}
    b_train = baseline.get('train') or {}
    b_gen = baseline.get('gen') or {}
    _check_keys(f'{path}: baseline.model', b_model,
                ARCHITECTURE_FLAGS + BEHAVIOR_FLAGS)
    _check_keys(f'{path}: baseline.train', b_train, TRAIN_FIELDS)
    _check_keys(f'{path}: baseline.gen', b_gen, GEN_FIELDS)
    _check_phase_mode(f'{path}: baseline.train', b_train)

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
        _check_keys(where, t,
                    ('id', 'tier', 'desc', 'model', 'train', 'gen', 'expect',
                     'promote_to'))

        model = t.get('model') or {}
        train = t.get('train') or {}
        gen = t.get('gen') or {}
        _check_keys(f'{where}.model', model, ARCHITECTURE_FLAGS + BEHAVIOR_FLAGS)
        _check_keys(f'{where}.train', train, TRAIN_FIELDS)
        _check_keys(f'{where}.gen', gen, GEN_FIELDS)
        _check_phase_mode(f'{where}.train', train)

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
    options = {k: raw[k] for k in OPTION_FIELDS if k in raw}
    options.update({k: baseline[k] for k in OPTION_FIELDS if k in baseline})
    return Suite(suite=raw['suite'], baseline=baseline, trials=trials,
                 data={**data, **baseline_data}, options=options)


def _check_phase_mode(where: str, train: dict) -> None:
    mode = train.get('phase_mode')
    if mode is not None and mode not in PHASE_MODES:
        raise SchemaError(f'{where}: phase_mode={mode!r} 不在 {PHASE_MODES}')
    for key in ('phase1_steps', 'phase2_steps', 'total_steps'):
        if key in train:
            v = train[key]
            if isinstance(v, bool) or not isinstance(v, int) or v < 1:
                raise SchemaError(f'{where}: {key}={v!r} 必须是正整数')


def validate_dir(directory: str | Path) -> list[Suite]:
    """校验目录下所有 suite，返回成功的列表。"""
    directory = Path(directory)
    out: list[Suite] = []
    for path in sorted(directory.glob('*.yaml')):
        out.append(load_suite(path))
    return out

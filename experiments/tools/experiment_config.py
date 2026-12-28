"""把 suite 声明解析为「实际会传给子进程」的配置与命令。

纯 stdlib（+PyYAML）。不 import torch：ModelConfig / TrainingConfig 的默认值
通过 importlib 直接加载 `chopinote_model/config.py`（该模块顶层只依赖 stdlib），
这样 manifest 里的 effective config 与真实运行使用同一份默认值，而不是手抄。

预算语义（显式、可审计）：
- `train.total_steps` 是总 optimizer 步数。
- `phase_mode: curriculum`（默认）：`phase1_steps` 默认 total//2，`phase2_steps`
  为剩余；两阶段共享 `lr` / `warmup_steps`（除非单独给 phase1_lr 等）。
- `phase_mode: single`：只有 finetune 一个阶段，`phase1_steps` 默认 total。
- `lr` / `warmup_steps` 走 CLI（--phase1-lr 等），不进 --train-override，
  因为多阶段训练读的是 PhaseConfig。
"""

from __future__ import annotations

import dataclasses
import importlib.util
import json
import os
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from schema import (  # noqa: E402
    GEN_FIELDS,
    TIER_SCALES,
    TRAIN_FIELDS,
    Suite,
    Trial,
)

ROOT = _HERE.parent.parent

# 本仓库随附的样例数据（sample200）。真实实验应在 suite 的 `data:` 里改成
# 自己的 split 文件，manifest 会记录实际路径与内容哈希。
DEFAULT_DATA: dict[str, Any] = {
    'midi_train_list': 'data/processed/lmdb/chopinote_sample200.train.txt',
    'musicxml_train_list': 'data/processed/lmdb/chopinote_sample200.train.txt',
    'val_list': 'data/processed/lmdb/chopinote_sample200.val.txt',
    'eval_seed_list': 'data/eval_seeds.txt',
    'data_dir': 'data/processed',
    'use_lmdb': True,
    'lmdb_path': 'data/processed/lmdb/chopinote_sample200.lmdb',
    'eval_enabled': False,
    'eval_interval': 5000,
    'eval_samples': 2,
    'eval_max_bars': 48,
    'eval_temperatures': '0.9,1.1',
    'benchmark_mode': 'synthetic',
    'benchmark_snapshot': None,
    'benchmark_k': 1,
    'benchmark_max_bars': 32,
    'benchmark_temperature': 1.0,
    'benchmark_top_k': 20,
    'benchmark_use_judge': False,
    'benchmark_reference_manifest': None,
    'benchmark_reference_corpus': None,
    'benchmark_synthetic_seeds': 4,
    'benchmark_seed': 'chopinote-exp',
    'eval_after_train': True,
    # development: 开发/调试可用 synthetic、少量 seed，结果不能作为论文正式证据
    # smoke: 冒烟验证；research: 正式研究，要求真实 benchmark 快照 + 参考语料
    'run_mode': 'development',
}

DEFAULT_GEN: dict[str, Any] = {
    'temperature': 1.0,
    'top_k': 20,
    'max_bars': 48,
    'max_retries': 2,
    'form': 'free',
    'samples_per_seed': 1,
}

# 由 CLI 参数承载、不能进 --train-override 的字段
_TRAIN_CLI_KEYS = frozenset({
    'total_steps', 'warmup_steps', 'lr', 'batch_size', 'grad_accum_steps',
    'phase1_steps', 'phase2_steps', 'phase_mode',
})

# 由 batch_evaluate CLI 承载、不能进 --gen-override 的字段
_GEN_CLI_KEYS = frozenset({
    'temperature', 'temperatures', 'max_bars', 'samples_per_seed',
})

# TrainingConfig 里与 run.py 归档相关的路径字段，一律由 run.py 指定
_RUN_OWNED_TRAIN = {
    'dpo_reward_dir': None,  # 由 run.py 填 run_dir/generated_scores
}


def _load_config_module():
    path = ROOT / 'chopinote_model' / 'config.py'
    name = '_chopinote_model_config_standalone'
    if name in sys.modules:
        return sys.modules[name]
    root_str = str(ROOT)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@lru_cache(maxsize=1)
def model_config_defaults() -> dict[str, Any]:
    """ModelConfig() 的全部默认值（与真实训练使用同一份 dataclass）。"""
    mod = _load_config_module()
    return dataclasses.asdict(mod.ModelConfig())


@lru_cache(maxsize=1)
def training_config_defaults() -> dict[str, Any]:
    """TrainingConfig() 的默认值（剔除 phases）。"""
    mod = _load_config_module()
    data = dataclasses.asdict(mod.TrainingConfig())
    data.pop('phases', None)
    return data


def resolve_data(suite: Suite) -> dict[str, Any]:
    """data 配置：默认 → 顶层 options → data: 块（后者优先）。"""
    data = dict(DEFAULT_DATA)
    data.update(suite.options or {})
    data.update(suite.data or {})
    return data


def _merge_model(suite: Suite, trial: Trial | None, tier: str) -> dict[str, Any]:
    """模型覆盖：档位规模 → baseline → trial（trial 最后，优先级最高）。"""
    scale = TIER_SCALES[tier]
    merged: dict[str, Any] = dict(scale.get('model', {}))
    merged.update(suite.baseline.get('model', {}))
    if trial:
        merged.update(trial.model)
    return merged


def _merge_gen(suite: Suite, trial: Trial | None) -> dict[str, Any]:
    gen = dict(DEFAULT_GEN)
    gen.update(suite.baseline.get('gen', {}))
    if trial:
        gen.update(trial.gen)
    return gen


def _resolve_budget(train: dict[str, Any]) -> dict[str, Any]:
    mode = train.get('phase_mode', 'curriculum')
    if 'total_steps' in train:
        total = int(train['total_steps'])
    elif 'phase1_steps' in train or 'phase2_steps' in train:
        total = int(train.get('phase1_steps', 0)) + int(train.get('phase2_steps', 0))
    else:
        total = 20000
    if mode == 'single':
        p1 = int(train.get('phase1_steps', total))
        p2 = 0
    else:
        p1 = int(train.get('phase1_steps', total // 2))
        p2 = int(train.get('phase2_steps', total - p1))
    if p1 < 1:
        raise ValueError(f'phase1_steps 必须 >= 1（当前 {p1}）')
    if mode == 'curriculum' and p2 < 1:
        raise ValueError(f'curriculum 模式 phase2_steps 必须 >= 1（当前 {p2}）')
    warmup = int(train.get('warmup_steps', 1000))
    # warmup 不能超过阶段步数，否则 LR 永远到不了峰值
    if mode == 'single':
        warmup = min(warmup, max(1, p1 // 10)) if warmup > p1 else warmup
    else:
        warmup = min(warmup, max(1, min(p1, p2) // 10)) if warmup > min(p1, p2) else warmup
    return {
        'phase_mode': mode,
        'total_steps': total,
        'phase1_steps': p1,
        'phase2_steps': p2,
        'lr': float(train.get('lr', 1.5e-4)),
        'warmup_steps': warmup,
    }


def resolve_experiment(suite: Suite, trial: Trial | None, *,
                       tier: str | None = None,
                       checkpoint: str | None = None) -> dict[str, Any]:
    """解析一个 (suite, trial, tier) 的实际生效配置。

    返回纯 JSON 可序列化 dict，包含每层来源（baseline/trial）与合并后的
    effective 值；run.py 会把它写进 config.json，子进程再回写
    effective_config.json 作为最终真值。
    """
    t = tier or (trial.tier if trial else suite.baseline_tier())
    scale = TIER_SCALES[t]
    entry = scale['entry']

    model_declared = _merge_model(suite, trial, t)
    model_defaults = model_config_defaults()
    model_effective = {k: model_defaults[k] for k in model_defaults}
    model_effective.update(model_declared)

    train_declared: dict[str, Any] = {}
    train_declared.update(suite.baseline.get('train', {}))
    if trial:
        train_declared.update(trial.train)
    budget = _resolve_budget(train_declared)
    train_override = {
        k: v for k, v in train_declared.items()
        if k not in _TRAIN_CLI_KEYS
    }
    # 只保留确实是 TrainingConfig 字段的键（schema 已校验，这里再兜底）
    train_defaults = training_config_defaults()
    train_override = {k: v for k, v in train_override.items()
                      if k in train_defaults}
    train_effective = dict(train_defaults)
    train_effective.update(train_override)
    for k in ('batch_size', 'grad_accum_steps'):
        if k in train_declared:
            train_effective[k] = train_declared[k]
    train_effective.update({
        'lr': budget['lr'],
        'warmup_steps': budget['warmup_steps'],
        'total_steps': budget['total_steps'],
    })

    gen_declared = _merge_gen(suite, trial)
    gen_override = {
        k: v for k, v in gen_declared.items() if k not in _GEN_CLI_KEYS
    }
    gen_override = {k: v for k, v in gen_override.items() if k in GEN_FIELDS}
    temperatures = gen_declared.get('temperatures')
    if temperatures is None:
        temperatures = [float(gen_declared.get('temperature', 1.0))]
    else:
        temperatures = [float(x) for x in temperatures]

    data = resolve_data(suite)
    if checkpoint is None:
        checkpoint = (suite.baseline.get('checkpoint')
                      or suite.options.get('checkpoint')
                      or suite.data.get('checkpoint')
                      or suite.baseline.get('data', {}).get('checkpoint')
                      or os.environ.get('CHOPINOTE_EXPERIMENT_CHECKPOINT')
                      or None)

    return {
        'suite': suite.suite,
        'trial': trial.id if trial else 'baseline',
        'tier': t,
        'entry': entry,
        'model_scale': scale.get('model_scale', t),
        'side_channel_share': scale.get('side_channel_share'),
        'model': {
            'scale': scale.get('model', {}),
            'baseline': suite.baseline.get('model', {}),
            'trial': trial.model if trial else {},
            'override': model_declared,   # 实际传给 --config-override 的
            'effective': model_effective,
        },
        'train': {
            'baseline': suite.baseline.get('train', {}),
            'trial': trial.train if trial else {},
            'declared': train_declared,
            'budget': budget,
            'override': train_override,   # 实际传给 --train-override 的
            'effective': train_effective,
        },
        'gen': {
            'baseline': suite.baseline.get('gen', {}),
            'trial': trial.gen if trial else {},
            'declared': gen_declared,
            'override': gen_override,     # 实际传给 --gen-override 的
            'temperatures': temperatures,
            'samples_per_seed': int(gen_declared.get('samples_per_seed', 1)),
            'max_bars': int(gen_declared.get('max_bars', 48)),
        },
        'data': data,
        'checkpoint': checkpoint,
        'expect': trial.expect if trial else '',
        'promote_to': trial.promote_to if trial else None,
        'desc': trial.desc if trial else '',
    }


def _entry_script(env_key: str, default: Path) -> Path:
    """入口脚本路径；测试可通过环境变量注入 mock 脚本（不改变执行语义）。"""
    override = os.environ.get(env_key)
    if override:
        p = Path(override)
        if not p.is_absolute():
            p = ROOT / p
        return p
    return default


def build_train_command(cfg: dict[str, Any], *, seed: int, run_dir: str | Path,
                        effective_config_out: str | Path | None = None,
                        resume_checkpoint: str | None = None) -> list[str]:
    """组装 run_curriculum_training.py 的完整命令（含全部必需参数）。"""
    run_dir = Path(run_dir)
    data = cfg['data']
    budget = cfg['train']['budget']
    cmd = [
        sys.executable,
        str(_entry_script('CHOPINOTE_EXPERIMENT_TRAIN_SCRIPT',
                          ROOT / 'scripts/train/run_curriculum_training.py')),
        '--model-scale', str(cfg['model_scale']),
        '--seed', str(seed),
        '--midi-train-list', str(data['midi_train_list']),
        '--musicxml-train-list', str(data['musicxml_train_list']),
        '--phase-mode', budget['phase_mode'],
        '--phase1-steps', str(budget['phase1_steps']),
        '--phase2-steps', str(budget['phase2_steps']),
        '--phase1-lr', repr(budget['lr']),
        '--phase2-lr', repr(budget['lr']),
        '--phase1-warmup', str(budget['warmup_steps']),
        '--phase2-warmup', str(budget['warmup_steps']),
        '--batch-size', str(int(cfg['train']['effective']['batch_size'])),
        '--grad-accum', str(int(cfg['train']['effective']['grad_accum_steps'])),
        '--output-dir', str(run_dir / 'checkpoints'),
        '--log-dir', str(run_dir / 'logs'),
        '--experiment-id', str(cfg.get('experiment_id', '')),
        '--metrics-jsonl-path', str(run_dir / 'train_metrics.jsonl'),
        '--keep-checkpoints', str(int(cfg.get('keep_checkpoints', 2))),
    ]
    if data.get('val_list'):
        cmd += ['--val-list', str(data['val_list'])]
    if data.get('data_dir'):
        cmd += ['--data-dir', str(data['data_dir'])]
    if data.get('use_lmdb'):
        cmd += ['--use-lmdb']
        if data.get('lmdb_path'):
            cmd += ['--lmdb-path', str(data['lmdb_path'])]
    if cfg['model']['override']:
        cmd += ['--config-override', json.dumps(cfg['model']['override'],
                                                ensure_ascii=False)]
    train_override = dict(cfg['train']['override'])
    # 隔离 DPO/reward 落盘目录，避免写到 /root/autodl-tmp
    train_override['dpo_reward_dir'] = str(run_dir / 'generated_scores')
    if data.get('eval_enabled'):
        cmd += ['--eval-enabled', '--eval-interval', str(int(data['eval_interval'])),
                '--eval-seeds', str(data['eval_seed_list']),
                '--eval-samples', str(int(data['eval_samples'])),
                '--eval-max-bars', str(int(data['eval_max_bars'])),
                '--eval-temperatures', str(data['eval_temperatures'])]
    cmd += ['--train-override', json.dumps(train_override, ensure_ascii=False)]
    if resume_checkpoint:
        cmd += ['--resume', str(resume_checkpoint)]
    if effective_config_out:
        cmd += ['--effective-config-out', str(effective_config_out)]
    return cmd


def build_eval_command(cfg: dict[str, Any], *, seed: int, checkpoint: str,
                       run_dir: str | Path,
                       output_dir: str | Path | None = None,
                       effective_config_out: str | Path | None = None) -> list[str]:
    """组装 batch_evaluate.py 的完整命令（含 --checkpoint）。"""
    run_dir = Path(run_dir)
    data = cfg['data']
    out_dir = Path(output_dir) if output_dir else run_dir / 'generated_scores'
    cmd = [
        sys.executable,
        str(_entry_script('CHOPINOTE_EXPERIMENT_EVAL_SCRIPT',
                          ROOT / 'scripts/train/batch_evaluate.py')),
        '--checkpoint', str(checkpoint),
        '--seeds', str(data['eval_seed_list']),
        '--temperatures', ','.join(str(t) for t in cfg['gen']['temperatures']),
        '--samples-per-seed', str(cfg['gen']['samples_per_seed']),
        '--max-bars', str(cfg['gen']['max_bars']),
        '--output-dir', str(out_dir),
        '--reward-log', str(run_dir / 'generated_scores' / 'reward_log.jsonl'),
        '--seed', str(seed),
        '--experiment-id', str(cfg.get('experiment_id', '')),
        '--seed-id', f'seed{seed}',
    ]
    if cfg['gen']['override']:
        cmd += ['--gen-override', json.dumps(cfg['gen']['override'],
                                             ensure_ascii=False)]
    if cfg['model']['override']:
        cmd += ['--config-override', json.dumps(cfg['model']['override'],
                                                ensure_ascii=False)]
    if effective_config_out:
        cmd += ['--effective-config-out', str(effective_config_out)]
    return cmd

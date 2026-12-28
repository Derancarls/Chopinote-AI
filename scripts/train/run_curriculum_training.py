"""
分层训练入口脚本。

Phase 1: MIDI 数据预训练（屏蔽表现力 token，学习音符骨架）
Phase 2: MusicXML 数据微调（全量 token，学习完整表达）

用法:
    python scripts/train/run_curriculum_training.py \
        --midi-train-list data/processed/midi_train.txt \
        --musicxml-train-list data/processed/train.txt \
        --val-list data/processed/val.txt \
        --phase1-steps 50000 --phase2-steps 50000

消融用法（experiments/tools/run.py 组装这些参数）:
    python scripts/train/run_curriculum_training.py \
        --midi-train-list ... --musicxml-train-list ... \
        --model-scale proxy-s \
        --config-override '{"use_ssf": false}' \
        --train-override '{"total_steps": 20000}' \
        --seed 42
"""
import argparse
import gc
import json
import logging
import random
import sys
from pathlib import Path

# scripts/train/ 距仓库根 3 层；parent.parent 指向 scripts/，会让
# `import chopinote_model` 只在 CWD 恰好是仓库根时可用。
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

# ── CUDA 分配器配置（必须在 torch import 前设置）───────────────
import os
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = (
    'expandable_segments:True,'
    'roundup_power2_divisions:16,'
    'garbage_collection_threshold:0.6'
)
# ─────────────────────────────────────────────────────────────

import numpy as np
import torch
from torch.utils.data import DataLoader

# 限制 PyTorch CUDA 分配器上限为 85%，避免缓存分配器膨胀至 OOM
if torch.cuda.is_available():
    total_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
    torch.cuda.set_per_process_memory_fraction(0.85)
    print(f'[Memory] GPU 显存上限: 85% ({total_gb * 0.85:.1f} GiB / {total_gb:.1f} GiB)')

torch.set_float32_matmul_precision('high')   # TF32: 免费加速，不增加显存
torch.backends.cudnn.benchmark = True        # cuDNN autotune

from chopinote_model.config import ModelConfig, TrainingConfig, PhaseConfig, TokenLossMask
from chopinote_model.model import MusicTransformer
from chopinote_model.train import Trainer
from chopinote_model.dataset import TokenDataset, collate_fn

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(name)s | %(levelname)s | %(message)s',
)
logger = logging.getLogger(__name__)


# ── 模型规模档位 ────────────────────────────────────────────────
# `--model-scale` 的取值表；main() 与测试都引用这份单一真值。
_SCALES = {
    'full': {},
    'proxy-s': {'d_model': 256, 'n_layers': 4, 'n_heads': 4, 'd_ff': 1024,
                'max_seq_len': 1024},
    'proxy-l': {'d_model': 512, 'n_layers': 6, 'n_heads': 8, 'd_ff': 2048,
                'max_seq_len': 2048},
    # CPU 端到端微型模型（约 0.15M 参数，实测 145,502）：只验证链路，不做质量评估。
    # 实测 8 核 CPU 上 ~5k tok/s（B=4, T=512），1 万步约 1.6 小时；
    # proxy-s 在 CPU 上仅 142 tok/s（慢 ~35x），不适合做 CPU 端到端。
    'cpu-tiny': {'d_model': 64, 'n_layers': 2, 'n_heads': 4, 'd_ff': 128,
                 'max_seq_len': 512},
}


def main():
    parser = argparse.ArgumentParser(description='分层训练 Chopinote-AI 模型')
    # 数据路径
    parser.add_argument('--midi-train-list', type=str, required=True,
                        help='Phase 1 MIDI 训练文件列表')
    parser.add_argument('--musicxml-train-list', type=str, required=True,
                        help='Phase 2 MusicXML 训练文件列表')
    parser.add_argument('--val-list', type=str, default=None,
                        help='验证集文件列表（通常使用 MusicXML 验证集）')
    # v0.4.2-fix34: LMDB 模式（fig/cadence 侧信道只在 LMDB 下可用）
    parser.add_argument('--use-lmdb', action='store_true', default=False,
                        help='从 LMDB 读取 sec/fig/cadence 侧信道。'
                             '不开启则 fig_ids / cadence_ids 全为 0。')
    parser.add_argument('--lmdb-path', type=str, default=None,
                        help='LMDB 路径（--use-lmdb 时需要）')
    parser.add_argument('--data-dir', type=str, default='data/processed',
                        help='数据目录')
    # Phase 1
    parser.add_argument('--phase1-steps', type=int, default=250000,
                        help='Phase 1 训练步数 (default: 250000)')
    parser.add_argument('--phase1-lr', type=float, default=2e-4,
                        help='Phase 1 学习率 (default: 2e-4)')
    parser.add_argument('--phase1-warmup', type=int, default=5000,
                        help='Phase 1 warmup 步数 (default: 5000)')
    # Phase 2
    parser.add_argument('--phase2-steps', type=int, default=100000,
                        help='Phase 2 训练步数 (default: 100000)')
    parser.add_argument('--phase2-lr', type=float, default=1e-4,
                        help='Phase 2 学习率 (default: 1e-4)')
    parser.add_argument('--phase2-warmup', type=int, default=2000,
                        help='Phase 2 warmup 步数 (default: 2000)')
    # 通用
    parser.add_argument('--batch-size', type=int, default=8,
                        help='batch size per step (default: 8)')
    parser.add_argument('--grad-accum', type=int, default=2,
                        help='gradient accumulation steps (default: 2, effective batch=16)')
    parser.add_argument('--compile', action='store_true', default=False,
                        help='启用 torch.compile (mode=reduce-overhead)')
    parser.add_argument('--use-fp8', action='store_true', default=False,
                        help='启用 FP8 混合精度（Blackwell tensor core 加速）')
    parser.add_argument('--fp8-warmup-steps', type=int, default=100,
                        help='FP8 前用 BF16 warmup 的步数 (default: 100)')
    parser.add_argument('--no-checkpointing', action='store_true', default=False,
                        help='关闭 gradient checkpointing 提高训练速度')
    # v0.4.5-fix2: 默认输出目录曾是 AutoDL 专用路径 /root/autodl-tmp/...，
    # 在非 AutoDL 机器（本地 CPU、CI）上不可写 → Trainer 初始化直接 PermissionError。
    # 改为「CHOPINOTE_CHECKPOINT_DIR 环境变量 → ./checkpoints」。
    parser.add_argument('--output-dir', type=str,
                        default=os.environ.get('CHOPINOTE_CHECKPOINT_DIR',
                                                './checkpoints'),
                        help='checkpoint 输出目录（默认 CHOPINOTE_CHECKPOINT_DIR '
                             '或 ./checkpoints）')
    parser.add_argument('--log-dir', type=str, default='./logs',
                        help='TensorBoard 日志目录 (default: ./logs)')
    parser.add_argument('--resume', type=str, default=None,
                        help='从 checkpoint 恢复（跳过之前的 phase）')
    parser.add_argument('--dpo-enabled', action='store_true', default=False,
                        help='启用 DPO 自动微调（C 进化层）')
    parser.add_argument('--dpo-interval', type=int, default=0,
                        help='DPO 检查间隔（训练步数），0=不触发')
    parser.add_argument('--dpo-min-entries', type=int, default=20,
                        help='触发 DPO 所需最小新增 reward 条目数')
    parser.add_argument('--dpo-epochs', type=int, default=3,
                        help='每次 DPO 训练 epoch 数')
    parser.add_argument('--dpo-beta', type=float, default=0.1,
                        help='DPO beta 参数')
    parser.add_argument('--dpo-lora-rank', type=int, default=8,
                        help='DPO LoRA rank')
    parser.add_argument('--eval-enabled', action='store_true', default=False,
                        help='启用自动评估生成（填充 reward_log）')
    parser.add_argument('--eval-interval', type=int, default=5000,
                        help='评估生成间隔（训练步数）')
    parser.add_argument('--eval-seeds', type=str, default='',
                        help='种子列表文件（一行一个 MusicXML 路径）')
    parser.add_argument('--eval-samples', type=int, default=2,
                        help='每种子每温度重复次数')
    parser.add_argument('--eval-max-bars', type=int, default=48,
                        help='评估生成长度')
    parser.add_argument('--eval-temperatures', type=str, default='0.9,1.1',
                        help='评估温度档位（逗号分隔）')
    # ── 消融试验支持（experiments/tools/run.py 使用）──────────────
    parser.add_argument('--model-scale', type=str, default='full',
                        choices=['full', 'proxy-s', 'proxy-l', 'cpu-tiny'],
                        help='模型规模档位。proxy-* 用于消融筛选，cpu-tiny 用于'
                             ' CPU 端到端链路验证，full 为 1.21B')
    parser.add_argument('--config-override', type=str, default=None,
                        help='覆盖 ModelConfig 字段的 JSON，如 \'{"use_ssf": false}\'')
    parser.add_argument('--train-override', type=str, default=None,
                        help='覆盖 TrainingConfig 字段的 JSON')
    parser.add_argument('--seed', type=int, default=None,
                        help='随机种子。消融必须固定，否则无法区分组件无效与随机波动')
    # ── 实验归档（experiments/tools/run.py 使用）────────────────
    parser.add_argument('--experiment-id', type=str, default='',
                        help='实验 ID（写入 JSONL 指标与 checkpoint 元数据）')
    parser.add_argument('--metrics-jsonl-path', type=str, default=None,
                        help='训练指标 JSONL 输出路径（机器可读主来源）')
    parser.add_argument('--keep-checkpoints', type=int, default=2,
                        help='保留最新 N 个 step checkpoint；-1 表示全部保留'
                             '（best.pt / final.pt 始终保留）')
    parser.add_argument('--phase-mode', type=str, default='curriculum',
                        choices=['curriculum', 'single'],
                        help='curriculum=两阶段（默认）；single=单阶段，'
                             '用 phase1_steps 作为总步数且不屏蔽 token')
    parser.add_argument('--effective-config-out', type=str, default=None,
                        help='把实际生效的 ModelConfig/TrainingConfig 写到该 JSON')
    args = parser.parse_args()

    # v0.4.2-fix34: --use-lmdb 必须真正传进 TrainingConfig，否则 Trainer
    # 内部的 TokenDataset 仍按文件模式加载（fig/cadence 侧信道恒为 0）。
    # 未显式给 --lmdb-path 时与 TokenDataset 默认口径一致：<data-dir>/lmdb/...
    if args.use_lmdb:
        if not args.lmdb_path:
            args.lmdb_path = str(Path(args.data_dir) / 'lmdb' /
                                 'chopinote_v0.3.4.lmdb')
        if not os.path.isdir(args.lmdb_path):
            parser.error(f'--use-lmdb 指定的 LMDB 不存在: {args.lmdb_path}'
                         f'（用 --lmdb-path 指定有效路径）')

    # ── 随机种子（必须在建模型前设置）──────────────────────────────
    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)
        logger.info(f'随机种子: {args.seed}')
    else:
        logger.warning('未指定 --seed：本次训练不可复现，消融结果无法与对照组比较')

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f'设备: {device}')

    # ── 模型规模档位（模块级 _SCALES，见文件顶部）────────────────
    model_kwargs = dict(_SCALES[args.model_scale])
    if args.model_scale != 'full':
        logger.info(f'模型规模: {args.model_scale} → {model_kwargs}')
        logger.warning(
            'proxy 档的侧信道 embedding 参数量占比被放大（proxy-s 约 1.5%，'
            '全量约 0.034%），消融幅度相对全量有失真，仅作方向性参考')
    if args.model_scale == 'cpu-tiny':
        logger.warning(
            'cpu-tiny 档（64d/2L，约 0.15M 参数）只用于验证 CPU 端到端链路，'
            '不能用于质量评估或消融结论')

    if args.config_override:
        try:
            override = json.loads(args.config_override)
        except json.JSONDecodeError as e:
            parser.error(f'--config-override 不是合法 JSON: {e}')
        unknown = [k for k in override if not hasattr(ModelConfig(), k)]
        if unknown:
            parser.error(f'--config-override 含未知 ModelConfig 字段: {unknown}')
        model_kwargs.update(override)
        logger.info(f'ModelConfig 覆盖: {override}')

    # Model — 直接在 GPU bf16 创建，避免 fp32→bf16 中间态翻倍
    # CPU 路径（torch 为 +cpu 构建）没有 CUDA 分配器：memory_allocated 是空
    # 操作，empty_cache 安全；但下面的 mem_get_info 会抛 ValueError，所以统一
    # 用 `_cuda_available` 守卫分支，避免 CPU 上直接崩溃。
    _cuda_available = torch.cuda.is_available()
    model_config = ModelConfig(
        gradient_checkpointing=not args.no_checkpointing, **model_kwargs)
    model = MusicTransformer(model_config).bfloat16().to(device)
    total_params = sum(p.numel() for p in model.parameters())
    if _cuda_available:
        mem = torch.cuda.memory_allocated(device) / 1024**3
        logger.info(f'模型参数量: {total_params:,} | 显存: {mem:.2f} GiB')
    else:
        logger.info(f'模型参数量: {total_params:,} | 设备: {device}（无 CUDA，跳过显存统计）')
    # 释放模型创建过程中的缓存碎片
    gc.collect()
    if _cuda_available:
        torch.cuda.empty_cache()

    if args.phase_mode == 'single':
        # 单阶段：总步数 = phase1_steps，全量 token，不屏蔽表现力 token。
        phases = [PhaseConfig(
            name='finetune',
            total_steps=args.phase1_steps,
            data_split_file=args.musicxml_train_list,
            warmup_steps=args.phase1_warmup,
            lr=args.phase1_lr,
            loss_mask=None,
        )]
    else:
        # Phase 1: MIDI 预训练，屏蔽所有表现力 token
        phase1_mask = TokenLossMask()
        phase1 = PhaseConfig(
            name='pretrain',
            total_steps=args.phase1_steps,
            data_split_file=args.midi_train_list,
            warmup_steps=args.phase1_warmup,
            lr=args.phase1_lr,
            loss_mask=phase1_mask,
        )

        # Phase 2: MusicXML 微调，全量 token
        phase2 = PhaseConfig(
            name='finetune',
            total_steps=args.phase2_steps,
            data_split_file=args.musicxml_train_list,
            warmup_steps=args.phase2_warmup,
            lr=args.phase2_lr,
            loss_mask=None,  # 不屏蔽，全量 loss
        )
        phases = [phase1, phase2]

    train_config = TrainingConfig(
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum,
        compile=args.compile,
        use_fp8=args.use_fp8,
        fp8_warmup_steps=args.fp8_warmup_steps,
        gradient_checkpointing=not args.no_checkpointing,
        output_dir=args.output_dir,
        log_dir=args.log_dir,
        data_dir=args.data_dir,
        # v0.4.2-fix34: LMDB 模式必须写进 TrainingConfig —— Trainer 的
        # _train_multiphase 读的是 config.use_lmdb/lmdb_path，而不是 CLI args。
        use_lmdb=args.use_lmdb,
        lmdb_path=args.lmdb_path,
        phases=phases,
        # 实验归档
        experiment_id=args.experiment_id or '',
        metrics_jsonl_path=args.metrics_jsonl_path,
        checkpoint_keep_latest=args.keep_checkpoints,
        # DPO (C 进化层)
        dpo_enabled=args.dpo_enabled,
        dpo_interval_steps=args.dpo_interval,
        dpo_min_new_entries=args.dpo_min_entries,
        dpo_epochs=args.dpo_epochs,
        dpo_beta=args.dpo_beta,
        dpo_lora_rank=args.dpo_lora_rank,
        # 自动评估生成
        eval_enabled=args.eval_enabled,
        eval_interval_steps=args.eval_interval,
        eval_seed_list=args.eval_seeds,
        eval_samples_per_seed=args.eval_samples,
        eval_max_bars=args.eval_max_bars,
        eval_temperatures=args.eval_temperatures,
    )
    if args.train_override:
        try:
            t_override = json.loads(args.train_override)
        except json.JSONDecodeError as e:
            parser.error(f'--train-override 不是合法 JSON: {e}')
        unknown = [k for k in t_override if not hasattr(train_config, k)]
        if unknown:
            parser.error(f'--train-override 含未知 TrainingConfig 字段: {unknown}')
        # v0.4.5-fix9: 多阶段模式下 _train_multiphase 读的是 **PhaseConfig**
        # 的 eval_steps / save_steps / max_eval_batches，不是 TrainingConfig
        # 的同名字段。以前 `--train-override '{"eval_steps": 100}'` 只改了
        # TrainingConfig，phase 仍用默认 1000 —— 实测 300 步训练里验证集
        # loss 一次都没打印。这里把这三个键同步进每个 phase。
        _PHASE_INHERITED = ('eval_steps', 'save_steps', 'max_eval_batches')
        for k, v in t_override.items():
            setattr(train_config, k, v)
        for _ph in train_config.phases:
            for _k in _PHASE_INHERITED:
                if _k in t_override:
                    setattr(_ph, _k, t_override[_k])
        logger.info(f'TrainingConfig 覆盖: {t_override}')
        _phase_override = {k: v for k, v in t_override.items()
                           if k in _PHASE_INHERITED}
        if _phase_override:
            logger.info(f'PhaseConfig 同步覆盖: {_phase_override}')
    if args.effective_config_out:
        try:
            from dataclasses import asdict as _asdict
            _effective = {
                'model': _asdict(model_config),
                'train': {
                    k: v for k, v in _asdict(train_config).items()
                    if k != 'phases'
                },
                'phases': [
                    {
                        'name': ph.name,
                        'total_steps': ph.total_steps,
                        'data_split_file': ph.data_split_file,
                        'warmup_steps': ph.warmup_steps,
                        'lr': ph.lr,
                        'loss_mask': (None if ph.loss_mask is None
                                      else _asdict(ph.loss_mask)),
                        'save_steps': ph.save_steps,
                        'eval_steps': ph.eval_steps,
                        'max_eval_batches': ph.max_eval_batches,
                    }
                    for ph in train_config.phases or []
                ],
                'model_scale': args.model_scale,
                'seed': args.seed,
                'experiment_id': args.experiment_id or '',
                # v0.4.6: 声明使用的 phase 模式（供归档核对「声明 vs 实际执行」）
                'claimed_phase_mode': args.phase_mode,
                'cli': {k: v for k, v in vars(args).items()},
            }
            _p = Path(args.effective_config_out)
            _p.parent.mkdir(parents=True, exist_ok=True)
            _p.write_text(json.dumps(_effective, ensure_ascii=False, indent=2,
                                     default=str) + '\n', encoding='utf-8')
            logger.info('实际生效配置已写入: %s', _p)
        except Exception as _e:  # noqa: BLE001
            logger.warning('写 effective config 失败: %s', _e)

    if args.dpo_enabled:
        logger.info('DPO 自动微调: 启用 (间隔=%d步, 最少=%d条目)',
                    args.dpo_interval, args.dpo_min_entries)
    if args.eval_enabled:
        logger.info('自动评估生成: 启用 (间隔=%d步, seeds=%s, samples=%d, bars=%d)',
                    args.eval_interval, args.eval_seeds,
                    args.eval_samples, args.eval_max_bars)

    logger.info('=' * 60)
    for _ph in phases:
        logger.info(f'Phase {_ph.name}:')
        logger.info(f'  数据: {_ph.data_split_file}')
        logger.info(f'  步数: {_ph.total_steps}, LR: {_ph.lr}, Warmup: {_ph.warmup_steps}')
        logger.info(f'  Loss 屏蔽: {"表现力 token" if _ph.loss_mask is not None else "无（全量）"}')
    logger.info('=' * 60)

    # Trainer
    trainer = Trainer(model, model_config, train_config, device)

    if args.resume:
        # legacy checkpoint（v0.4.2 之前，无 behavior_version、dur_sat_buckets=17）
        # 的 saved config 不会被用于构造 ModelConfig —— 本脚本的 model_config
        # 来自 CLI/--config-override（当前 grid-32 → 33 桶）。Trainer.load_checkpoint
        # 只按 shape 加载权重：旧 17 桶 embedding 等不匹配参数会被跳过并给出
        # warning，不会触发 __post_init__ 断言。
        trainer.load_checkpoint(args.resume)

    # 构建验证集 DataLoader（如果提供了 --val-list）
    val_loader = None
    if args.val_list:
        val_dataset = TokenDataset(
            split_file=args.val_list,
            data_dir=args.data_dir,
            max_seq_len=model_config.max_seq_len,
            # v0.4.2-fix34: 不传 use_lmdb 会让 fig/cadence 通道恒为 0
            use_lmdb=getattr(args, 'use_lmdb', False),
            lmdb_path=getattr(args, 'lmdb_path', None),
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=8,  # 降低 val batch 减少大张量分配，避免缓存分配器膨胀
            shuffle=False,
            num_workers=0,          # 0: 禁用 multiprocessing，避免 worker 连接丢失崩溃
            pin_memory=False,       # False: 避免 worker 异常退出导致 pin_memory 线程崩溃
            collate_fn=collate_fn,
            drop_last=False,
        )
        logger.info(f'验证集: {len(val_dataset)} 个样本，来自 {args.val_list}')

    # 进入训练前整理显存（CPU 构建没有 CUDA 分配器，mem_get_info 会抛
    # ValueError，所以只在 CUDA 可用时统计）
    gc.collect()
    if _cuda_available:
        torch.cuda.empty_cache()
        mem_info = torch.cuda.mem_get_info(device)
        logger.info(f'训练前显存: 已用 {(mem_info[1] - mem_info[0]) / 1024**3:.2f} GiB / {mem_info[1] / 1024**3:.2f} GiB')
    else:
        logger.info(f'训练前设备: {device}（CPU 模式）')

    trainer.train(val_dataloader=val_loader)


if __name__ == '__main__':
    main()

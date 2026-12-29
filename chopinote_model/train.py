"""训练循环。"""
import os
import itertools
import random
import shutil
import time
import logging
import threading
from dataclasses import asdict
from pathlib import Path
from typing import Optional, List

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.amp import autocast
from torch.utils.tensorboard import SummaryWriter

from .config import ModelConfig, TrainingConfig
from .checkpoint import (
    LEGACY_TOKENIZER_ENV,
    load_checkpoint,
    migrate_tokenizer_state,
    tokenizer_metadata,
)
from .dataset import TokenDataset, collate_fn, collate_fn_packed
from .metrics_log import MetricWindow, MetricsRecorder

try:
    from liger_kernel.transformers import LigerCrossEntropyLoss
    _ce_loss = LigerCrossEntropyLoss(ignore_index=-100, reduction='sum')
    _LIGER_AVAILABLE = True
except ImportError:
    _LIGER_AVAILABLE = False

logger = logging.getLogger(__name__)


# ── 参数语义变更登记（v0.4.4-fix12）──────────────────────────────
# shape 相同**不代表**语义相同：这些参数即使 shape 恰好一致，旧 optimizer
# moments 也不能复用（它们优化的是另一个目标）。key_head 在 fix11 从
# 「36 维 SSF 回归」改成「13 类调性分类」——若某次迁移后 shape 巧合相同，
# 复用旧 moments 等于用错误的二阶矩继续更新。
SEMANTIC_CHANGED_PARAMS: frozenset[str] = frozenset({
    'section_head.key_head.weight',
    'section_head.key_head.bias',
})


def _param_name(model: nn.Module, param) -> str:
    for n, p in model.named_parameters():
        if p is param:
            return n
    return f'<unnamed:{id(param)}>'


def sanitize_optimizer_state(model: nn.Module, optimizer,
                             *, reinit_params: set[str] | None = None,
                             ) -> dict:
    """校验并清理 ``optimizer.state``，确保每个 moments 与参数 shape 匹配。

    ``optimizer.load_state_dict()`` 按 ``param_groups`` 的**顺序**把旧 state
    映射到当前参数对象，不做任何 shape 校验：模型结构变化后旧 moments 会被
    挂到 shape 不同的新参数上，``load_state_dict`` 静默成功，直到第一次
    ``optimizer.step()`` 才抛 ``RuntimeError: The size of tensor a (36) must
    match the size of tensor b (13)``。

    本函数在 load 之后逐参数校验，原地删除不安全的 state：

      1. shape 不一致 → 删除（不能复用旧 moments）；
      2. 语义已变更（``SEMANTIC_CHANGED_PARAMS`` / ``reinit_params``）→ 删除，
         即使 shape 相同；
      3. 其余保留。

    Returns:
        ``{'kept': n, 'dropped_shape': [...], 'dropped_semantic': [...]}``
    """
    reinit = set(reinit_params or ())
    names = {id(p): n for n, p in model.named_parameters()}

    kept = 0
    dropped_shape: list[str] = []
    dropped_semantic: list[str] = []

    for param in list(optimizer.state.keys()):
        state = optimizer.state.get(param)
        if state is None:
            continue
        name = names.get(id(param), f'<unnamed:{id(param)}>')

        if name in SEMANTIC_CHANGED_PARAMS or name in reinit:
            dropped_semantic.append(name)
            del optimizer.state[param]
            continue

        mismatch = None
        for key in ('exp_avg', 'exp_avg_sq', 'max_exp_avg_sq'):
            buf = state.get(key)
            if (torch.is_tensor(buf)
                    and tuple(buf.shape) != tuple(param.shape)):
                mismatch = f'{name}.{key} {tuple(buf.shape)} → {tuple(param.shape)}'
                break
        if mismatch is not None:
            dropped_shape.append(mismatch)
            del optimizer.state[param]
            continue

        kept += 1

    return {
        'kept': kept,
        'dropped_shape': sorted(dropped_shape),
        'dropped_semantic': sorted(dropped_semantic),
    }


def check_condition_data_sources(dataset, model_config,
                                 *, strict: bool = True) -> dict:
    """训练启动前的 fig / cadence 数据源检查（v0.4.4-fix13）。

    模型开启 ``use_figuration`` / ``use_cadence`` 但数据源不可用时，
    侧信道会静默全零 —— 训练全程喂 0，推理时 A1 却注入非零的
    ``<FigV>`` / ``<Cad>`` 条件，形成分布偏移。这里在训练开始前明确报告，
    ``strict=True`` 时直接阻止启动。

    Args:
        dataset: ``TokenDataset``（或带 ``describe_condition_sources`` 的对象）。
        model_config: ``ModelConfig``。
        strict: 缺失数据源时抛 ``RuntimeError``；False 时只 warning。

    Returns:
        ``describe_condition_sources()`` 的探测结果。

    Raises:
        RuntimeError: ``strict=True`` 且某个已启用的功能缺少数据源。
    """
    sources = dataset.describe_condition_sources()
    problems: list[str] = []

    for feature, enabled, key, flag in (
            ('Figuration', model_config.use_figuration, 'fig', 'use_figuration'),
            ('Cadence', model_config.use_cadence, 'cadence', 'use_cadence')):
        info = sources.get(key, {})
        if not enabled:
            continue
        if info.get('source') == 'none' or info.get('available', 0) == 0:
            problems.append(
                f'{feature} 已启用（ModelConfig.{flag}=True）但数据源不可用：'
                f'当前 use_lmdb={sources.get("use_lmdb")}，'
                f'抽样 {info.get("probed", 0)} 个文件命中 {info.get("available", 0)} 个。'
                f'侧信道将全程为 0。'
                f'解决方式：① 用 --use-lmdb --lmdb-path <路径> 训练'
                f'（标注管线只写 LMDB）；'
                f'② 或显式关闭 ModelConfig.{flag}=False。')

    if problems:
        msg = ('训练条件数据源检查失败：\n  - ' + '\n  - '.join(problems))
        if strict:
            raise RuntimeError(msg)
        logger.warning(msg)
    return sources


def _report_condition_data_quality(dataset, model_config, *,
                                   strict: bool = True,
                                   n_samples: int = 64) -> dict:
    """检查数据源并输出 fig / cadence 数据质量统计（v0.4.4-fix13）。"""
    from .dataset import condition_quality_report

    sources = check_condition_data_sources(dataset, model_config, strict=strict)
    report = condition_quality_report(dataset, n_samples=n_samples)

    for key, label in (('fig', 'Figuration'), ('cadence', 'Cadence')):
        r = report.get(key, {})
        if not r:
            continue
        logger.info(
            '[%s] 数据源=%s 非零率=%.4f 缺失文件=%d/%d 未知类型=%d',
            label, r.get('source'), r.get('nonzero_rate', 0.0),
            r.get('missing_files', 0), report.get('n_sampled', 0),
            r.get('unknown_types', 0))
        logger.info('[%s] 类别频次: %s', label, r.get('class_counts'))
    logger.info('[条件数据源探测] %s', sources)
    return {'sources': sources, 'report': report}


def _validate_condition_coverage_strict(split_datasets: dict, model_config,
                                       *, strict: bool = True) -> dict:
    """v0.4.6: 训练启动前的正式覆盖率校验（全量扫描 valid_indices）。

    与 ``condition_quality_report``（快速抽样诊断）不同，这里逐文件读取
    已启用的 fig/cadence 标注并统计缺失数量/比例；strict 时低于阈值直接
    阻止训练（默认阈值 see ``dataset.CONDITION_COVERAGE_MIN_RATIO``）。
    任何异常（含旧替身 dataset 不支持）都原样抛出或降级为 warning，
    不静默吞掉。
    """
    from .dataset import validate_dataset_splits

    try:
        result = validate_dataset_splits(
            split_datasets, model_config, mode='strict', strict=strict)
    except TypeError as e:
        if strict:
            raise
        logger.warning('条件覆盖率校验失败（strict=False，已降级为警告）: %s', e)
        return {'passed': False, 'error': str(e)}
    for split_name, res in (result.get('splits') or {}).items():
        for cond, c in (res.get('conditions') or {}).items():
            logger.info(
                '[%s/%s] 覆盖率校验: n=%d 可用=%d 缺失=%d (%.2f%%) 非零率=%.4f '
                'passed=%s', split_name, cond, c.get('n_probed', 0),
                c.get('n_available', 0), c.get('missing_count', 0),
                float(c.get('missing_ratio', 0.0)) * 100,
                c.get('nonzero_ratio', 0.0), c.get('passed'))
    return result


def _ssf_dim_weights(config, device=None) -> torch.Tensor:
    """构造 SSF 重构 loss 的 per-dim 权重（每个粒度的 12 维整体加权）。

    36 维布局：TonicField dim[0:12] / LocalField dim[12:24] / BeatField dim[24:36]。

    ``ssf_tonic_weight`` / ``ssf_local_weight`` / ``ssf_beat_weight`` 各自作用于
    对应粒度的**全部 12 维**。旧实现 `dim_weights[0] = ssf_tonic_weight` 只改
    第 0 维（主音一个音级），与参数名的语义不符。

    ``ssf_dim`` 不是 12 的整数倍时，多出的尾部维度按 local 权重处理（防御性，
    当前默认 36 = 3×12）。
    """
    dim = int(config.ssf_dim)
    w = torch.full((dim,), float(config.ssf_local_weight),
                   dtype=torch.float, device=device)
    if dim >= 12:
        w[0:12] = float(config.ssf_tonic_weight)
    if dim >= 24:
        w[12:24] = float(config.ssf_local_weight)
    if dim >= 36:
        w[24:36] = float(config.ssf_beat_weight)
    return w


def _key_classification_loss(key_logits: torch.Tensor,
                             keys_target: torch.Tensor):
    """key_head 的调性分类 loss（CE on ``sec_keys_target``）。

    ``key_logits``: (B, T, n_key_classes)；``keys_target``: (B, T)，-1 忽略。
    target 全为 -1 时返回 None（该 batch 无段落调性标注）。

    与 ``_ssf_reconstruction_loss`` 的 target 完全不同：这里监督离散调性
    （0=未知 + 12 主音），那里监督连续 36 维 SSF 场。
    """
    if not bool((keys_target != -1).any()):
        return None
    return nn.functional.cross_entropy(
        key_logits.permute(0, 2, 1).float(), keys_target,
        ignore_index=-1, reduction='mean')


def _ssf_reconstruction_loss(ssf_pred: torch.Tensor, ssf_target: torch.Tensor,
                             valid_mask: torch.Tensor, config,
                             device=None):
    """SSF 重构 loss（36 维连续场），按粒度子空间加权。

    ``valid_mask``: (B, T, 1) 的 0/1 掩码。``ssf_pred`` / ``ssf_target``:
    (B, T, ssf_dim)。权重由 ``_ssf_dim_weights`` 给出，TonicField /
    LocalField / BeatField 三个子空间各自独立可配。
    """
    dim_weights = _ssf_dim_weights(config, device=device)
    if config.use_circular_ssf_loss:
        # v0.4.2-fix29: 必须**按粒度分组**做循环移位。
        #
        # 36 维 = TonicField[0:12] + LocalField[12:24] + BeatField[24:36]，
        # 每组 12 维对应 12 个音级。原实现对整个 36 维 torch.roll —— 会把
        # TonicField 尾部的音级移进 LocalField 开头，数学语义不成立。
        #
        # 正确做法：三组各自在 12 维内 roll，取三者中误差最小的旋转（每组
        # 统计的是相对当前主音的音级分布，转调等价于整体旋转 12 格）。
        #
        # 注意：本分支默认关闭（use_circular_ssf_loss=False），但启用前必须
        # 修对，否则实验结论是错的。
        n_groups = config.ssf_dim // 12
        pred_g = ssf_pred.float().view(*ssf_pred.shape[:-1], n_groups, 12)
        tgt_g = ssf_target.float().view(*ssf_target.shape[:-1], n_groups, 12)
        w_g = dim_weights.view(n_groups, 12)
        best_sq = None
        for shift in range(12):
            rot = torch.roll(tgt_g, shifts=shift, dims=-1)
            sq = ((pred_g - rot).square() * w_g).mean(dim=-1)
            best_sq = sq if best_sq is None else torch.minimum(best_sq, sq)
        circular_sq = best_sq.mean(dim=-1)   # 三组平均
        return (circular_sq * valid_mask.squeeze(-1)).sum() / max(
            1, valid_mask.sum())
    weighted_sq = (
        (ssf_pred.float() - ssf_target.float()).square()
        * dim_weights.view(1, 1, -1)
    )
    return (weighted_sq * valid_mask).sum() / max(
        1, valid_mask.sum() * config.ssf_dim)


def _clone_state_to_cpu(value, _memo=None):
    """Recursively snapshot nested optimizer/scheduler/EMA state for async saves.

    W3.6: 同一个张量对象出现多次时（tied weights 的 EMA 共享张量）必须复用
    同一份克隆 —— 各自 clone 会让 checkpoint 里的两份数值分叉，触发
    `load_model_state_with_tokenizer` 的 tied 一致性检查而拒绝加载。
    """
    if _memo is None:
        _memo = {}
    if isinstance(value, torch.Tensor):
        key = id(value)
        cached = _memo.get(key)
        if cached is None:
            cached = value.detach().cpu().clone()
            _memo[key] = cached
        return cached
    if isinstance(value, dict):
        return {key: _clone_state_to_cpu(item, _memo)
                for key, item in value.items()}
    if isinstance(value, list):
        return [_clone_state_to_cpu(item, _memo) for item in value]
    if isinstance(value, tuple):
        return tuple(_clone_state_to_cpu(item, _memo) for item in value)
    return value


def _training_config_snapshot(train_config):
    """把 TrainingConfig 转成可 torch.save 的纯数据（剔除 DataLoader 等对象）。"""
    data = {}
    for key, value in asdict(train_config).items():
        if key == 'phases':
            continue
        data[key] = value
    phases = getattr(train_config, 'phases', None)
    if phases:
        data['phases'] = [
            {
                'name': getattr(p, 'name', ''),
                'total_steps': getattr(p, 'total_steps', None),
                'data_split_file': getattr(p, 'data_split_file', None),
                'warmup_steps': getattr(p, 'warmup_steps', None),
                'lr': getattr(p, 'lr', None),
                'save_steps': getattr(p, 'save_steps', None),
                'eval_steps': getattr(p, 'eval_steps', None),
                'max_eval_batches': getattr(p, 'max_eval_batches', None),
            }
            for p in phases
        ]
    return data


def _build_packed_mask(seq_ids: torch.Tensor) -> torch.Tensor:
    """v0.3.4: 从 seq_ids 构建 block-diagonal causal mask。

    seq_ids: (B, T), -1=pad, 0/1/2...=sequence index
    返回: (B, 1, T, T), 0=allow, -inf=block

    v0.4.2-fix28: 稠密掩码是 O(B·T²) 的 —— B=32、T=4096 时是 5.37 亿元素
    （float32 约 2.15 GB），必然 OOM。这里做**自动降级**而不是直接崩：

    - 超过阈值 → 记 warning，并回退到「按 batch 行序做 causal 掩码」的
      退路（等价于每行独立处理、不跨序列注意），保证训练能继续。
    - 调用方通过返回值是否为 None 判断是否降级；降级时不再做 block 隔离，
      改为在调用处用 padding 语义处理（见调用点）。

    真正的高效解法需要 varlen/block-sparse attention（不需要构造 B×T×T），
    但当前 attention 实现（加性稠密掩码）不支持 —— 那是一次大改，
    不在本轮范围。
    """
    B, T = seq_ids.shape
    # v0.4.2-fix31: 不再降级 —— 降级会让 packed chunk 里不同曲目之间
    # 互相看到对方的 token（注意力泄漏），这比 OOM 更糟：训练会静默地
    # 学到跨曲目的依赖。
    #
    # 内存分析（batch=32, T=4096, heads=16）：
    #   注意力 scores  B×H×T×T = 8590M 元素 = 17.2 GB (bf16) ← 真正的瓶颈
    #   packed mask    B×T×T   =  537M 元素
    # mask 只占 scores 的 1/H。原先用 float32 存（2.15 GB）并设 64M 上限，
    # 是把 mask 当成了瓶颈；改用 **bool**（1 字节/元素）后只需 0.54 GB，
    # SDPA 原生接受 bool mask（True=保留），内部会处理类型转换。
    #
    # 上限改为按字节算：bool mask 最多 1.5 GB（约 1.5e9 元素），
    # 超过才拒绝 —— 那时 scores 本身（16 倍）早已 OOM，这个上限只是
    # 防止极端参数下的无意义分配。
    max_mask_elements = 1536 * 1024 * 1024
    if B * T * T > max_mask_elements:
        raise MemoryError(
            f'packed bool 掩码 {B*T*T:,} 元素超过上限 {max_mask_elements:,}。'
            f'注意此时注意力 scores（{B}×heads×{T}×{T}）会是它的十余倍，'
            f'必然先 OOM。请降低 batch_size 或序列长度。'
        )
    device = seq_ids.device
    # 同一序列内允许注意力 + causal
    same_seq = (seq_ids.unsqueeze(-1) == seq_ids.unsqueeze(-2))  # (B, T, T)
    valid = (seq_ids >= 0)  # (B, T)
    valid_pair = valid.unsqueeze(-1) & valid.unsqueeze(-2)  # (B, T, T)
    causal = torch.tril(torch.ones(T, T, device=device, dtype=torch.bool))  # (T, T)
    allow = same_seq & valid_pair & causal.unsqueeze(0)  # (B, T, T)
    # Padding rows would otherwise be entirely -inf, which makes softmax
    # produce NaN and poisons the loss (the collate always pads the last
    # chunk). Let each padding query attend to itself so the row stays finite;
    # padding positions are excluded from the loss via labels == -100.
    pad_rows = ~valid  # (B, T)
    if bool(pad_rows.any()):
        eye = torch.eye(T, device=device, dtype=torch.bool).unsqueeze(0)
        allow = allow | (pad_rows.unsqueeze(-1) & eye)
    # 返回 bool（True=保留）。SDPA 原生接受 bool mask，比 float32 省 4 倍内存。
    return allow.unsqueeze(1)  # (B, 1, T, T) bool


def _get_collate_fn(train_config, max_seq_len: int = 4096):
    """根据配置选择 collate function。"""
    if train_config.use_sequence_packing:
        from functools import partial
        return partial(
            collate_fn_packed,
            max_seq_len=max_seq_len,
            pad_token_id=0,
        )
    return collate_fn


def _get_scheduler(optimizer, warmup_steps: int, total_steps: int):
    """Linear warmup + cosine decay scheduler."""
    if total_steps <= warmup_steps:
        raise ValueError(
            f'total_steps ({total_steps}) 必须大于 warmup_steps ({warmup_steps})，'
            '否则 cosine 段长度为零，LR 会在 warmup 之后保持线性增长'
        )

    def lr_lambda(step):
        if step < warmup_steps:
            return float(step) / float(max(1, warmup_steps))
        # Clamp: past total_steps an unclamped cosine rises back toward 1.0,
        # so a resumed or over-long run would re-inflate the LR.
        progress = float(step - warmup_steps) / float(total_steps - warmup_steps)
        progress = min(1.0, max(0.0, progress))
        return 0.5 * (1.0 + torch.cos(torch.tensor(progress * torch.pi)).item())
    return LambdaLR(optimizer, lr_lambda)


class Trainer:
    """模型训练器。"""

    def __init__(self, model: nn.Module, model_config: ModelConfig,
                 train_config: TrainingConfig, device: torch.device,
                 tokenizer=None):
        self.model = model.to(device)
        # v0.4.5-fix8: tokenizer 用于 checkpoint 的词表语义校验与迁移。
        # 不传时惰性用默认 REMITokenizer()（与训练数据口径一致）。
        self._tokenizer = tokenizer
        if train_config.compile:
            self.model = torch.compile(self.model)
        self.model_config = model_config
        self.train_config = train_config
        self.device = device
        self.backup_dir = Path(train_config.output_dir) / 'backups'
        self._token_id_to_type, self._type_names = self._build_token_type_map()

        # 去重参数（weight tying 会导致同一 tensor 作为多个 Parameter 被 yield）
        param_groups = self._build_param_groups(model, train_config.lr, train_config)
        try:
            self.optimizer = AdamW(
                param_groups, lr=train_config.lr, weight_decay=0.1,
                betas=(0.9, 0.95), fused=True,
            )
        except (RuntimeError, TypeError):
            self.optimizer = AdamW(
                param_groups, lr=train_config.lr, weight_decay=0.1,
                betas=(0.9, 0.95),
            )
        self.scheduler = _get_scheduler(
            self.optimizer, train_config.warmup_steps, train_config.total_steps
        )

        self.global_step = 0
        self.best_loss = float('inf')
        self._last_avg_loss = float('inf')
        self._save_thread: Optional[threading.Thread] = None
        # Seeded once from the global torch RNG, which the entry point seeds
        # before constructing the Trainer. Gives DataLoader a deterministic
        # shuffle order so two ablation runs with the same seed match.
        self._data_generator = torch.Generator()
        self._data_generator.manual_seed(int(torch.randint(0, 2**31 - 1, (1,)).item()))

        # ── EMA 权重追踪 ────────────────────────────────────
        #
        # v0.4.2-fix34: EMA 副本必须存 **fp32**。
        #
        # 模型是 bf16（run_curriculum_training.py: .bfloat16()），所以
        # `state_dict()` 的值也是 bf16。默认 ema_beta=0.999 → 每次更新量是
        # 0.001 × (p − e)。bf16 在 |w|≈0.02 附近的 ulp ≈ 6.1e-5，要产生一次
        # 1-ulp 变化需要 |p − e| > 0.03 —— 即参数与 EMA 相差超过自身幅度的
        # 150%，训练中永远不会发生。**EMA 永久停在初始随机权重**，写进
        # checkpoint 的 ema_state_dict 是垃圾。
        self._ema_beta = train_config.ema_beta
        self._ema_model: dict | None = None
        if self._ema_beta > 0:
            self._ema_model = {
                k: v.detach().cpu().float().clone()
                for k, v in model.state_dict().items()}
            # W3.6: tied weights（token_embedding.weight / lm_head.weight）在
            # state_dict 里是两个 key 但共享同一 storage；而 EMA 更新循环遍历
            # `named_parameters()`，PyTorch 会**去重** tied 参数 → 只有第一个
            # key 被更新，另一个永远停在初始随机值。保存出来的 ema_state_dict
            # 里两者数值不一致，`load_model_state_with_tokenizer` 的 tied 一致性
            # 检查因此直接拒绝加载（EMA 权重实际不可用）。
            # 让它们共享同一个 EMA 张量：更新一次，两边同步。
            from chopinote_model.checkpoint import _VOCAB_TIED_GROUP
            _tied = [k for k in _VOCAB_TIED_GROUP if k in self._ema_model]
            if len(_tied) > 1:
                _shared = self._ema_model[_tied[0]]
                for _k in _tied[1:]:
                    self._ema_model[_k] = _shared

        # TensorBoard 监控
        self.writer = SummaryWriter(log_dir=train_config.log_dir)
        logger.info(f'TensorBoard 日志目录: {train_config.log_dir}')

        # 机器可读 JSONL 指标（主来源；TensorBoard 只是辅助）
        self._metrics = MetricsRecorder(
            getattr(train_config, 'metrics_jsonl_path', None),
            getattr(train_config, 'experiment_id', '') or '')
        self._current_phase_name = ''
        self._current_phase_local_step = 0
        self._resume_phase_name = None
        self._resume_phase_local_step = 0
        self._completed_phases: list[str] = []
        # v0.4.6: 实际执行过的 phase 与各 phase 实际步数（不依赖配置声明）
        self._executed_phases: list[str] = []
        self._phase_steps_executed: dict[str, int] = {}
        self._phase_steps_this_run: dict[str, int] = {}
        self._tokenizer_migration_report: dict = {}
        self._resumed_from_checkpoint = False
        self._nan_skips = 0

        # 创建输出目录
        Path(train_config.output_dir).mkdir(parents=True, exist_ok=True)
        Path(train_config.log_dir).mkdir(parents=True, exist_ok=True)

    def _get_tokenizer(self):
        """当前训练使用的 tokenizer（惰性构造，固定口径 grid=32/vel=8）。"""
        if getattr(self, '_tokenizer', None) is None:
            from chopinote_dataset.tokenizer import REMITokenizer
            self._tokenizer = REMITokenizer()
        return self._tokenizer

    def save_checkpoint(self, loss: float, phase_complete: bool = False):
        """异步保存 checkpoint + cleanup（上个线程确保完成）。

        phase_complete=True 表示这是某个 phase 的收尾保存，checkpoint 的
        ``completed_phases`` 会把当前 phase 记为已完成（供 resume 跳过）。
        """
        # 等待上一个保存线程完成（避免并发写 best.pt / 旧的 step 文件）
        self._join_save_thread()

        output_dir = Path(self.train_config.output_dir)

        # ── 将数据 copy 到 CPU，避免 GPU→CPU 迁移阻塞训练 ───
        model_cpu = _clone_state_to_cpu(self.model.state_dict())
        opt_cpu = _clone_state_to_cpu(self.optimizer.state_dict())
        sched_cpu = _clone_state_to_cpu(self.scheduler.state_dict())
        ema_cpu = _clone_state_to_cpu(self._ema_model)
        # RNG state: without it a resumed run draws a different crop for every
        # sample and a different shuffle order, so the loss curve is not
        # comparable across a restart.
        rng_state = {
            'torch': torch.get_rng_state().clone(),
            'numpy': np.random.get_state(),
            'python': random.getstate(),
            'torch_cuda': (
                torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
            ),
        }
        step = self.global_step
        is_best = loss < self.best_loss
        if is_best:
            self.best_loss = loss
        backup_dir = str(self.backup_dir)
        phase_name = self._current_phase_name
        completed_phases = list(self._completed_phases)
        if phase_complete and phase_name and phase_name not in completed_phases:
            completed_phases.append(phase_name)
        keep_latest = int(getattr(self.train_config, 'checkpoint_keep_latest', 2) or 2)
        experiment_id = getattr(self.train_config, 'experiment_id', '') or ''
        train_cfg_snapshot = _training_config_snapshot(self.train_config)

        def _do_save():
            _output = Path(output_dir)
            step_path = _output / f'step_{step}.pt'
            # v0.4.5-fix8: 记录词表语义（id→token 映射 + 指纹），供加载时
            # 校验与按 token 名迁移 —— 仅靠 shape 判断会把 ID 语义错位的
            # 权重静默拷进来。
            _tk_meta = tokenizer_metadata(self._get_tokenizer())
            step_state = {
                'step': step,
                'model_state_dict': model_cpu,
                'optimizer_state_dict': opt_cpu,
                'scheduler_state_dict': sched_cpu,
                'loss': loss,
                'config': asdict(self.model_config),
                'ema_state_dict': ema_cpu,  # immutable CPU snapshot
                'rng_state': rng_state,
                # resume 需要的 phase 进度与实验标识
                'phase_name': phase_name,
                'phase_local_step': self._current_phase_local_step,
                'completed_phases': completed_phases,
                # v0.4.6: 实际执行过的 phase 与步数（区分配置声明与真实执行）
                'executed_phases': list(self._executed_phases),
                'phase_steps_executed': dict(self._phase_steps_executed),
                'phase_steps_this_run': dict(self._phase_steps_this_run),
                'experiment_id': experiment_id,
                'training_config': train_cfg_snapshot,
                'is_final': bool(phase_complete),
                **_tk_meta,
            }
            torch.save(step_state, step_path)
            logger.info(f'Checkpoint saved: {step_path}')

            # 备份
            _backup = Path(backup_dir)
            _backup.mkdir(parents=True, exist_ok=True)
            backup_path = _backup / f'step_{step}.pt'
            shutil.copy2(step_path, backup_path)
            logger.info(f'Backup saved: {backup_path}')

            # 清理旧文件（保留最新 keep_latest 个；-1 = 全部保留）
            if keep_latest >= 1:
                step_files = sorted(
                    _output.glob('step_*.pt'),
                    key=lambda p: int(p.stem.split('_')[1]),
                )
                for f in step_files[:-keep_latest]:
                    f.unlink()
                    logger.info(f'Deleted old checkpoint: {f}')
                    b = _backup / f.name
                    if b.exists():
                        b.unlink()
                        logger.info(f'Deleted old backup: {b}')

            # ── best checkpoint（原子写入）─────────────────
            if is_best:
                tmp_path = _output / 'best.tmp'
                best_path = _output / 'best.pt'
                best_state = {
                    'step': step,
                    'model_state_dict': model_cpu,
                    'loss': loss,
                    'config': asdict(self.model_config),
                    'ema_state_dict': ema_cpu,
                    'experiment_id': experiment_id,
                    'phase_name': phase_name,
                    'phase_local_step': self._current_phase_local_step,
                    'training_config': train_cfg_snapshot,
                    **_tk_meta,
                }
                torch.save(best_state, tmp_path)
                tmp_path.rename(best_path)
                logger.info(f'Best model saved: {best_path}')
                best_backup = _backup / 'best.pt'
                shutil.copy2(best_path, best_backup)
                logger.info(f'Best model backup saved: {best_backup}')

        self._save_thread = threading.Thread(target=_do_save, daemon=True)
        self._save_thread.start()

    def _join_save_thread(self):
        """等待上一个异步保存完成。"""
        if self._save_thread is not None:
            self._save_thread.join()
            self._save_thread = None

    def _cleanup_old_checkpoints(self, keep_latest: int | None = None):
        """保留最新的 keep_latest 个 step checkpoint，删除更早的（含备份）。

        keep_latest=-1 表示全部保留；None 时用 TrainingConfig.checkpoint_keep_latest。
        """
        if keep_latest is None:
            keep_latest = int(getattr(self.train_config, 'checkpoint_keep_latest', 2) or 2)
        if keep_latest < 0:
            return
        output_dir = Path(self.train_config.output_dir)
        step_files = sorted(
            output_dir.glob('step_*.pt'),
            key=lambda p: int(p.stem.split('_')[1]),
        )
        for f in step_files[:-keep_latest]:
            f.unlink()
            logger.info(f'Deleted old checkpoint: {f}')
            backup = self.backup_dir / f.name
            if backup.exists():
                backup.unlink()
                logger.info(f'Deleted old backup: {backup}')

    def load_checkpoint(self, checkpoint_path: str, *,
                        allow_legacy_tokenizer: bool | None = None):
        """恢复 checkpoint（支持 vocab/参数量变化，自动跳过 shape 不匹配的权重）。

        ``allow_legacy_tokenizer``：None 时读取环境变量
        ``CHOPINOTE_ALLOW_LEGACY_TOKENIZER_MISMATCH``；True 表示显式启用
        危险兼容模式（仅当 checkpoint 缺少 tokenizer 语义信息且形状相同时）。
        """
        checkpoint = load_checkpoint(checkpoint_path, map_location=self.device)
        state_dict = checkpoint['model_state_dict']
        model_state = self.model.state_dict()
        saved_config = checkpoint.get('config')
        legacy_config = (
            isinstance(saved_config, dict)
            and saved_config.get('behavior_version') is None
        ) or (
            saved_config is not None
            and not isinstance(saved_config, dict)
            and 'behavior_version' not in vars(saved_config)
        )
        if legacy_config:
            logger.warning(
                'Legacy checkpoint has no behavior_version; resuming will use '
                'the new attention/voice-bias semantics for training.')

        loaded = 0
        skipped = []
        reinit_keys: list[str] = []
        # v0.4.4-fix12: 记录「模型侧被丢弃/重初始化」的参数名，供
        # optimizer 状态迁移时一并丢弃它们的 moments（模型参数换了新初始化，
        # 旧 moments 描述的是另一个参数，不能复用）。
        reinit_params: set[str] = set()
        missing = sorted(set(model_state) - set(state_dict))
        # vocab 维度的权重（token_embedding / lm_head / mtp_heads）不在这里
        # 按行号拷贝，统一交给 migrate_tokenizer_state 做语义校验与迁移。
        _vocab_keys = {
            k for k in model_state
            if k in ('token_embedding.weight', 'lm_head.weight')
            or (k.startswith('mtp_heads.') and k.endswith('.weight'))
        }
        for k, v in state_dict.items():
            if k in _vocab_keys:
                continue
            if k in model_state and v.shape == model_state[k].shape:
                model_state[k] = v
                loaded += 1
            else:
                skipped.append(k)
                if k in model_state:
                    reinit_params.add(k)

        # ── Tokenizer 语义校验与词表权重迁移（v0.4.6）──────────
        #
        # 不再按「行号前缀」静默复制。`migrate_tokenizer_state` 先判定
        # checkpoint 的 tokenizer 元数据等级（new / old / legacy /
        # inconsistent），再按 token 名迁移 token_embedding、lm_head（tied）
        # 与 mtp_heads；legacy（没有可验证映射）默认拒绝加载，必须显式
        # opt-in 危险兼容模式，且形状不同时一律拒绝。迁移完成后再统一
        # load_state_dict，保证 tied 的两个键指向同一份结果。
        tok_report = migrate_tokenizer_state(
            state_dict, model_state, checkpoint, self._get_tokenizer(),
            allow_legacy_tokenizer=allow_legacy_tokenizer, log=logger)
        for _k in tok_report.get('keys') or {}:
            reinit_params.discard(_k)
        for _k in tok_report.get('reinit_keys') or []:
            reinit_params.add(_k)
        self._tokenizer_migration_report = tok_report
        for _k, _st in (tok_report.get('keys') or {}).items():
            logger.info(
                'Tokenizer 词表权重 %s: status=%s kind=%s 迁移 %d 行 / 新矩阵 %d 行'
                '（跳过新初始化 %d 行）',
                _k, tok_report.get('status'), _st.get('kind'),
                _st.get('migrated', 0), _st.get('new_rows', 0),
                _st.get('skipped', 0))
            if _k in missing:
                missing.remove(_k)
            while _k in skipped:
                skipped.remove(_k)
        # 迁移后的权重已在 model_state 中，交给统一 load_state_dict 写回模型
        # （tied 参数在模型里共享 storage，两者都会被赋成同一份结果）。

        # ── key_head 语义迁移（v0.4.4-fix11）──────────────────
        # 旧 checkpoint 的 section_head.key_head 是 ssf_dim(36) 维、对 ssf_fields
        # 做 MSE；现在它是 n_key_classes(13) 维、对 sec_keys_target 做 CE。
        # 两者语义不同，**不能**按行拷贝（36 维回归权重的前 13 行与 13 类
        # 分类 logits 无对应关系）。这里显式丢弃并保留新初始化，同时给出
        # 明确提示 —— 其余参数照常加载，训练可继续。
        for key in ('section_head.key_head.weight', 'section_head.key_head.bias'):
            old_v = state_dict.get(key)
            new_v = model_state.get(key)
            if old_v is not None and new_v is not None and old_v.shape != new_v.shape:
                if key in skipped:
                    skipped.remove(key)
                reinit_keys.append(
                    f'{key} {tuple(old_v.shape)} → {tuple(new_v.shape)}')
                reinit_params.add(key)

        # ─────────────────────────────────────────────────────

        self.model.load_state_dict(model_state)
        self._reinit_params = reinit_params

        if skipped:
            logger.warning(f'Checkpoint 加载: {loaded} 个参数加载成功, '
                           f'{len(skipped)} 个 shape 不匹配已跳过')
        if missing:
            logger.warning(
                'Checkpoint 缺失 %d 个模型参数，将保留当前初始化；示例: %s',
                len(missing), ', '.join(missing[:8]))
        if reinit_keys:
            logger.warning(
                'key_head 语义变更（SSF 回归 → 调性分类），以下参数已丢弃并'
                '重新初始化，其余权重照常加载：%s', ', '.join(reinit_keys))

        # 保存优化器/调度器状态，等 _run_training_loop 创建 optimizer 后恢复
        self._resume_opt_state = checkpoint.get('optimizer_state_dict')
        self._resume_sched_state = checkpoint.get('scheduler_state_dict')
        self.global_step = checkpoint['step']
        self.best_loss = checkpoint.get('loss', float('inf'))
        # ── phase 进度（resume 时跳过已完成 phase，不重跑当前 phase）──
        self._resumed_from_checkpoint = True
        self._resume_phase_name = checkpoint.get('phase_name')
        self._resume_phase_local_step = int(checkpoint.get('phase_local_step', 0) or 0)
        self._completed_phases = list(checkpoint.get('completed_phases', []) or [])
        self._executed_phases = list(checkpoint.get('executed_phases', []) or [])
        self._phase_steps_executed = dict(checkpoint.get('phase_steps_executed', {}) or {})
        self._phase_steps_this_run = {}
        logger.info(
            'checkpoint phase 状态: phase=%r local_step=%s completed=%s',
            self._resume_phase_name, self._resume_phase_local_step,
            self._completed_phases)
        # ── 恢复 RNG 状态（保证 resume 后裁剪/洗牌序列可复现）──
        rng_state = checkpoint.get('rng_state')
        if rng_state is not None:
            try:
                if rng_state.get('torch') is not None:
                    torch.set_rng_state(rng_state['torch'].cpu().to(torch.uint8))
                if rng_state.get('numpy') is not None:
                    np.random.set_state(rng_state['numpy'])
                if rng_state.get('python') is not None:
                    random.setstate(rng_state['python'])
                cuda_rng = rng_state.get('torch_cuda')
                if cuda_rng is not None and torch.cuda.is_available():
                    torch.cuda.set_rng_state_all([s.cpu().to(torch.uint8) for s in cuda_rng])
                logger.info('RNG state restored from checkpoint')
            except Exception as e:
                logger.warning(f'无法恢复 RNG 状态: {e}；resume 后数据顺序将不同')
        else:
            logger.warning(
                'Checkpoint 无 rng_state（旧格式）；resume 后数据裁剪/洗牌序列'
                '与中断前不同，loss 曲线不可直接比较')
        # ── 恢复 EMA 权重 ──
        #
        # v0.4.4-fix12: 旧实现 `if k in ema` 不校验 shape —— 结构变化后旧
        # EMA 张量会被整块拷进新形状的槽位，随后 `ema.mul_(beta).add_(p)`
        # 在形状不匹配时抛 RuntimeError（与 optimizer moments 同类问题）。
        ema = checkpoint.get('ema_state_dict')
        if ema is not None and self._ema_model is not None:
            restored = 0
            mismatched: list[str] = []
            for k in self._ema_model:
                if k not in ema:
                    continue
                old_v = ema[k]
                new_v = self._ema_model[k]
                if (torch.is_tensor(old_v)
                        and tuple(old_v.shape) != tuple(new_v.shape)):
                    mismatched.append(
                        f'{k} {tuple(old_v.shape)} → {tuple(new_v.shape)}')
                    continue
                self._ema_model[k] = old_v.cpu().clone()
                restored += 1
            logger.info(f'EMA weights restored from checkpoint: {restored} 个')
            if mismatched:
                logger.warning(
                    'EMA 状态迁移: %d 个张量 shape 不兼容已丢弃（保留当前初始化）: %s',
                    len(mismatched), ', '.join(mismatched[:8]))
        logger.info(f'Resumed from checkpoint: {checkpoint_path} (step {self.global_step})')

    def train(self, train_dataloader: DataLoader = None,
              val_dataloader: Optional[DataLoader] = None):
        """训练入口：根据 phases 配置自动选择单阶段或多阶段模式。

        单阶段（phases=None，向后兼容）：
            train(train_dataloader, val_dataloader)

        多阶段（phases 非空）：
            自动从 phase.data_split_file 创建 dataloader。
        """
        if self.train_config.phases is not None and len(self.train_config.phases) > 0:
            self._train_multiphase(val_dataloader)
        else:
            self._train_single_phase(train_dataloader, val_dataloader)

    def _train_single_phase(self, train_dataloader: DataLoader,
                            val_dataloader: Optional[DataLoader] = None):
        """单阶段训练循环（向后兼容）。"""
        config = self.train_config
        logger.info(f'开始训练 | batch_size={config.batch_size} '
                    f'accum={config.grad_accum_steps} '
                    f'effective_batch={config.effective_batch_size}')
        # v0.4.4-fix13: 启动前检查 fig/cadence 数据源并输出质量统计。
        # v0.4.6: 正式覆盖率校验（全量扫描，不再只看前 8 个文件）。
        dataset = getattr(train_dataloader, 'dataset', None)
        if dataset is not None and hasattr(dataset, 'describe_condition_sources'):
            _report_condition_data_quality(
                dataset, self.model_config,
                strict=getattr(config, 'strict_condition_sources', True))
            _validate_condition_coverage_strict(
                {'train': dataset}, self.model_config,
                strict=getattr(config, 'strict_condition_sources', True))
        self._run_training_loop(
            train_dataloader, config.total_steps, config.warmup_steps, config.lr,
            eval_steps=config.eval_steps, save_steps=config.save_steps,
            val_dataloader=val_dataloader,
        )
        self._join_save_thread()  # 等待最后的异步保存完成
        self.writer.close()
        logger.info('训练完成')

    def _train_multiphase(self, val_dataloader: Optional[DataLoader] = None):
        """多阶段分层训练。每阶段可设置独立的 LR、warmup、数据、loss 屏蔽。"""
        config = self.train_config

        for phase_idx, phase in enumerate(config.phases):
            if phase.name in self._completed_phases:
                logger.info(f'Phase {phase_idx+1}/{len(config.phases)}: '
                            f'{phase.name} 已完成，resume 跳过')
                continue
            logger.info(f'{"="*60}')
            logger.info(f'Phase {phase_idx+1}/{len(config.phases)}: {phase.name}')
            logger.info(f'  数据: {phase.data_split_file}')
            logger.info(f'  步数: {phase.total_steps}')
            logger.info(f'  LR: {phase.lr}')
            logger.info(f'  Loss 屏蔽: {phase.loss_mask is not None}')
            logger.info(f'{"="*60}')

            dataset = TokenDataset(
                split_file=phase.data_split_file,
                data_dir=config.data_dir,
                max_seq_len=self.model_config.max_seq_len,
                # v0.4.2-fix34: 不传 use_lmdb 会让 fig/cadence 通道恒为 0
                use_lmdb=getattr(config, 'use_lmdb', False),
                lmdb_path=getattr(config, 'lmdb_path', None),
            )
            # v0.4.4-fix13: 启动前检查 fig/cadence 数据源 —— 开启功能却无
            # 数据源时阻止训练，而不是静默用全零侧信道。
            _report_condition_data_quality(
                dataset, self.model_config,
                strict=getattr(config, 'strict_condition_sources', True))
            _validate_condition_coverage_strict(
                {f'train:{phase.name}': dataset}, self.model_config,
                strict=getattr(config, 'strict_condition_sources', True))
            phase_loader = DataLoader(
                dataset,
                batch_size=config.batch_size,
                shuffle=True,
                num_workers=0,          # 0: 禁用 multiprocessing，避免 worker 连接丢失崩溃
                pin_memory=False,       # False: 避免 worker 异常退出导致 pin_memory 线程崩溃
                collate_fn=_get_collate_fn(
                    config, self.model_config.max_seq_len),
                drop_last=True,
                # Seeded generator: without it the shuffle order comes from the
                # unseeded global RNG, so two ablation runs with the same seed
                # would still see different batch orders.
                generator=self._data_generator,
            )

            masked_ids: Optional[set] = None
            if phase.loss_mask is not None:
                from chopinote_dataset.tokenizer import REMITokenizer
                t = REMITokenizer(grid_size=32, velocity_levels=8)
                masked_ids = phase.loss_mask.get_masked_token_ids(t)
                logger.info(f'  屏蔽 token 数: {len(masked_ids)}')

            self._run_training_loop(
                phase_loader, phase.total_steps, phase.warmup_steps, phase.lr,
                phase_name=phase.name, masked_ids=masked_ids,
                eval_steps=phase.eval_steps, save_steps=phase.save_steps,
                val_dataloader=val_dataloader,
            )
            if phase.name not in self._completed_phases:
                self._completed_phases.append(phase.name)
            logger.info(f'Phase {phase.name} 完成 (global_step={self.global_step})')

        self.writer.close()
        logger.info('多阶段训练完成')

    def _run_training_loop(self, dataloader: DataLoader,
                           total_steps: int, warmup_steps: int, lr: float,
                           phase_name: str = '', masked_ids: Optional[set] = None,
                           eval_steps: int | None = None,
                           save_steps: int | None = None,
                           val_dataloader: Optional[DataLoader] = None):
        """共享训练循环（单阶段和多阶段共用）。"""
        config = self.train_config
        model = self.model

        param_groups = self._build_param_groups(model, lr, config)
        try:
            self.optimizer = AdamW(param_groups, lr=lr, weight_decay=0.1,
                                   betas=(0.9, 0.95), fused=True)
        except (RuntimeError, TypeError):
            self.optimizer = AdamW(param_groups, lr=lr, weight_decay=0.1, betas=(0.9, 0.95))
        self.scheduler = _get_scheduler(self.optimizer, warmup_steps, total_steps)

        prefix = f'[{phase_name}] ' if phase_name else ''

        # 恢复 checkpoint 中的优化器/调度器状态（_run_training_loop 新创建了 optimizer）
        if getattr(self, '_resume_opt_state', None) is not None:
            try:
                self.optimizer.load_state_dict(self._resume_opt_state)
                # ── v0.4.4-fix12: 逐参数校验 moments shape / 语义 ──
                #
                # load_state_dict 按 param_groups 顺序把旧 state 映射到当前
                # 参数对象，**不做任何 shape 校验**。模型结构变化后（如 key_head
                # 36→13 维、vocab 扩展）旧 moments 会被挂到 shape 不同的新参数
                # 上，load 静默成功，直到第一次 optimizer.step() 才抛
                # RuntimeError。这里在替换 param_groups 之前先清理。
                report = sanitize_optimizer_state(
                    model, self.optimizer,
                    reinit_params=getattr(self, '_reinit_params', None))
                if report['dropped_shape'] or report['dropped_semantic']:
                    logger.warning(
                        '%soptimizer 状态迁移: 保留 %d 个参数的 moments；'
                        'shape 不兼容已丢弃 %d 个: %s；'
                        '语义变更已丢弃 %d 个: %s',
                        prefix, report['kept'],
                        len(report['dropped_shape']),
                        ', '.join(report['dropped_shape'][:8]),
                        len(report['dropped_semantic']),
                        ', '.join(report['dropped_semantic'][:8]))
                else:
                    logger.info(
                        '%soptimizer 状态迁移: 全部 %d 个参数的 moments 保留',
                        prefix, report['kept'])
                # 重建正确的参数组结构（旧 checkpoint 可能只有 1 个 flat group）
                fixed = self._build_param_groups(model, lr, config)
                # 保留已恢复的超参（betas/eps/weight_decay），避免 KeyError
                restored_hparams = {}
                for g in self.optimizer.param_groups:
                    for k, v in g.items():
                        if k != 'params':
                            restored_hparams[k] = v
                for g in fixed:
                    for k, v in restored_hparams.items():
                        g.setdefault(k, v)
                self.optimizer.param_groups = fixed
                if self._resume_sched_state is not None:
                    self.scheduler.load_state_dict(self._resume_sched_state)
                logger.info(f'{prefix}从 checkpoint 恢复 optimizer/scheduler 状态 (step {self.global_step})')
            except Exception as e:
                logger.warning(f'{prefix}无法恢复 optimizer 状态: {e}，使用新初始化')
                self._resume_opt_state = None
                # scheduler 不依赖 param groups，单独恢复
                if self._resume_sched_state is not None:
                    try:
                        self.scheduler.load_state_dict(self._resume_sched_state)
                        logger.info(f'{prefix}独立恢复 scheduler 状态 (step {self.global_step})')
                    except Exception as se:
                        logger.warning(f'{prefix}无法恢复 scheduler 状态: {se}')
                        self._resume_sched_state = None
            # Consume the resume state. Leaving it set would make the NEXT
            # phase load phase-1's optimizer moments and scheduler
            # last_epoch/base_lrs into its freshly built optimizer, so phase 2
            # would start at LR 0 and climb past its own configured peak.
            self._resume_opt_state = None
            self._resume_sched_state = None

        # 恢复训练时从 checkpoint 记录的本 phase 进度继续，而不是重跑整个
        # phase（旧实现从 0 重跑，预算会翻倍）。旧 checkpoint 没有 phase
        # 信息时保守地按 global_step 推断；无法推断则从头开始该 phase。
        resume_start = 0
        if self._resumed_from_checkpoint and self._resume_phase_name == phase_name:
            resume_start = min(self._resume_phase_local_step, total_steps)
        elif (self._resumed_from_checkpoint and not phase_name
              and self._resume_phase_name is None):
            resume_start = min(self.global_step, total_steps)
        elif self._resumed_from_checkpoint and phase_name and self._resume_phase_name is None:
            # legacy checkpoint：无 phase 记录，按 global_step 估算本 phase 起点
            resume_start = min(self.global_step, total_steps)
        # 注意：`local_step` 从 `resume_start` 起算（下面的 while 也是
        # `while local_step < total_steps`），它**本身**就是本 phase 的
        # 绝对步数。日志里再叠加 resume_offset 会重复计数 —— 从 step 250
        # 续训时日志显示 "Step 520/2000" 而实际 `global_step` 只有 270。
        resume_offset = 0
        adjusted_total = total_steps

        model.train()
        model.set_gradient_checkpointing(config.gradient_checkpointing)
        _fp8_enabled = False
        if config.use_fp8 and config.fp8_warmup_steps == 0:
            model.set_fp8_mode(True)
            _fp8_enabled = True
            logger.info(f'{prefix}FP8 模式已启用 (warmup=0)')
        elif config.use_fp8:
            model.set_fp8_mode(False)
            logger.info(f'{prefix}FP8 warmup 阶段: 前 {config.fp8_warmup_steps} 步使用 BF16')

        total_loss = 0.0
        start_time = time.time()
        local_step = resume_start
        accum = 0
        epoch = 0
        _vocab_checked = False
        self._current_phase_name = phase_name
        self._current_phase_local_step = local_step
        # 每步计时（用于吞吐与 step_time 指标；不引入额外同步）
        _win = MetricWindow()
        _win_start = time.time()
        _win_tokens = 0
        _win_optimizer_steps = 0
        _win_flags: dict[str, bool] = {}
        _last_log_time = time.time()
        _last_log_tokens = 0
        _last_log_steps = 0
        _consecutive_nan_skips = 0

        while local_step < total_steps:
            for batch in dataloader:
                if local_step >= total_steps:
                    break

                input_ids = batch['input_ids'].to(self.device)
                labels = batch['labels'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)

                # ── v0.3.4: Sequence packing mask ──────────────────
                if config.use_sequence_packing and 'seq_ids' in batch:
                    seq_ids_tensor = batch['seq_ids'].to(self.device)
                    # v0.4.2-fix34: 不再降级 —— 降级会让 packed chunk 里
                    # 不同曲目互相看到对方的 token（注意力泄漏）。
                    # 掩码改用 bool（1 字节/元素），B=32/T=4096 只需 0.54 GB。
                    attention_mask = _build_packed_mask(seq_ids_tensor)
                else:
                    seq_ids_tensor = None
                if not _vocab_checked:
                    max_id = max(input_ids.max().item(), labels.max().item() if labels.numel() else 0)
                    assert max_id < model.config.vocab_size, \
                        f'数据中存在 token ID {max_id} ≥ vocab_size {model.config.vocab_size}'
                    if model.config.use_section_attention and 'section_ids' in batch:
                        max_sec = batch['section_ids'].max().item()
                        max_sec_type = batch['section_types'].max().item()
                        assert max_sec <= model.config.max_sections, \
                            f'section_id {max_sec} 超出 max_sections {model.config.max_sections}'
                        assert max_sec_type < model.config.n_section_types, \
                            f'section_type {max_sec_type} ≥ n_section_types {model.config.n_section_types}'
                    _vocab_checked = True

                if masked_ids:
                    labels = self._apply_loss_mask(labels, masked_ids)

                with autocast('cuda', dtype=torch.bfloat16):
                    # ── 多任务 forward ────────────────────────────
                    model_kwargs = {}
                    if 'measure_ids' in batch:
                        model_kwargs['measure_ids'] = batch['measure_ids'].to(self.device)
                    if model.config.use_ssf and 'ssf_fields' in batch:
                        model_kwargs['ssf_fields'] = batch['ssf_fields'].to(self.device)
                    if model.config.use_voice_count and 'voice_count_ids' in batch:
                        model_kwargs['voice_count_ids'] = batch['voice_count_ids'].to(self.device)
                    if model.config.use_measure_in_section and 'measure_in_section_ids' in batch:
                        model_kwargs['measure_in_section_ids'] = batch['measure_in_section_ids'].to(self.device)
                    if model.config.use_dur_sat and 'dur_sat_ids' in batch:
                        model_kwargs['dur_sat_ids'] = batch['dur_sat_ids'].to(self.device)
                    if model.config.use_figuration and 'fig_ids' in batch:
                        model_kwargs['fig_ids'] = batch['fig_ids'].to(self.device)
                    if model.config.use_cadence and 'cadence_ids' in batch:
                        model_kwargs['cadence_ids'] = batch['cadence_ids'].to(self.device)
                    if model.config.use_func_section and 'func_sec_ids' in batch:
                        model_kwargs['func_sec_ids'] = batch['func_sec_ids'].to(self.device)
                    if model.config.use_func_bar and 'func_bar_ids' in batch:
                        model_kwargs['func_bar_ids'] = batch['func_bar_ids'].to(self.device)
                    if model.config.use_func_beat and 'func_beat_ids' in batch:
                        model_kwargs['func_beat_ids'] = batch['func_beat_ids'].to(self.device)
                    if model.config.use_section_attention and 'section_ids' in batch:
                        model_kwargs['section_ids'] = batch['section_ids'].to(self.device)
                        model_kwargs['section_types'] = batch['section_types'].to(self.device)
                        model_kwargs['return_sec_head'] = True
                    if seq_ids_tensor is not None:
                        model_kwargs['seq_ids'] = seq_ids_tensor
                    # v0.4.2-fix25: 传入 collate 阶段预计算的 voice/position。
                    # 不传的话模型会走 _build_voice_ids/_build_position_ids，
                    # 那是 Python 双层循环 + input_ids[b,t].item()，在 GPU 张量
                    # 上每次 .item() 都是一次同步，batch=8×seq=4096 约 3.3 万次。
                    if 'voice_ids' in batch:
                        model_kwargs['voice_ids'] = batch['voice_ids'].to(self.device)
                    if 'position_ids' in batch:
                        model_kwargs['position_ids'] = batch['position_ids'].to(self.device)
                    model_kwargs['return_aux'] = True
                    output = model(input_ids, attention_mask, **model_kwargs)

                    # ── v0.3.4: 解析多任务输出 ─────────────────
                    # 可能的输出: logits, sec_head(dict), ssf_pred(T,12),
                    #             mtp_logits(list[T,vocab]), cadence_proj(T,proj_dim)
                    logits = output
                    sec_head_logits = None
                    ssf_pred = None
                    mtp_logits = None
                    cadence_proj = None
                    if isinstance(output, tuple):
                        logits = output[0]
                        for o in output[1:]:
                            if isinstance(o, dict):
                                sec_head_logits = o
                            elif isinstance(o, list):
                                mtp_logits = o
                            elif isinstance(o, torch.Tensor):
                                d_last = o.size(-1)
                                if d_last == model.config.ssf_dim:
                                    ssf_pred = o
                                elif d_last == model.config.cadence_proj_dim:
                                    cadence_proj = o

                    # Next-token prediction loss（主任务）
                    # NaN 诊断: 检查 logits 是否包含 NaN/Inf
                    _logits_flat = logits.view(-1, logits.size(-1))
                    if torch.isnan(_logits_flat).any() or torch.isinf(_logits_flat).any():
                        logger.error(
                            f'{prefix}NaN/Inf in logits before CE! '
                            f'logits range=[{_logits_flat.min().item():.4f}, {_logits_flat.max().item():.4f}] '
                            f'nan={torch.isnan(_logits_flat).any().item()} inf={torch.isinf(_logits_flat).any().item()} '
                            f'Resetting gradient accumulation.')
                        self.optimizer.zero_grad()
                        accum = 0
                        continue
                    # CE 转为 fp32 防止 bf16 log_softmax 下溢 NaN
                    loss = self._compute_weighted_loss(
                        logits, labels, input_ids, prefix,
                        seq_ids=seq_ids_tensor)
                    token_loss_val = loss.detach().item()
                    # ── Z-loss（压制 logit 漂移）─────────
                    # Mask to real positions: .mean() over the padded tensor
                    # makes the CE:z-loss ratio depend on how much padding
                    # the batch happened to need.
                    z_loss_val = 0.0
                    if config.z_loss_weight > 0:
                        z_valid = (labels != -100)
                        n_z = int(z_valid.sum())
                        if n_z > 0:
                            z_sq = logits.float().pow(2).mean(dim=-1)
                            z_term = (z_sq * z_valid).sum() / n_z
                            z_loss_val = z_term.item()
                            loss = loss + config.z_loss_weight * z_term
                    sec_loss_val = 0.0
                    ssf_loss_val = 0.0
                    cadence_contra_val = 0.0
                    section_loss_val = 0.0
                    key_loss_val = 0.0
                    _has_section_targets = False
                    _has_key_loss = False
                    _has_ssf_recon = False
                    _has_cadence_contra = False
                    _has_mtp = False
                    _mtp_enabled = (mtp_logits is not None
                                    and model.config.num_mtp_heads > 0)

                    # Section prediction loss (v0.3.0: key=MSE, type=CE)
                    if sec_head_logits is not None:
                        sec_types_target = batch['sec_types_target'].to(self.device)
                        has_sec_targets = (sec_types_target != -1).any()
                        if has_sec_targets:
                            types_loss = nn.functional.cross_entropy(
                                sec_head_logits['type'].permute(0, 2, 1).float(),
                                sec_types_target, ignore_index=-1, reduction='mean',
                            )
                            sec_loss_val = types_loss.item()
                            section_loss_val = sec_loss_val
                            _has_section_targets = True
                            loss = loss + model.config.sec_loss_weight * types_loss
                        # key_head → 离散调性分类（CE on sec_keys_target）。
                        #
                        # 旧实现让 key_head 输出 36 维、对 ssf_fields 做 MSE ——
                        # 与 ssf_reconstruction_head 的 target 完全相同，两个 Head
                        # 在同一 hidden state 上重复优化同一目标，而为 key 准备的
                        # sec_keys_target 从未被使用。改为分类后职责正交：
                        #   key_head                → 调性/调式环境（离散）
                        #   ssf_reconstruction_head → 局部/拍级和声状态（连续）
                        if (model.config.sec_key_loss_weight > 0
                                and 'sec_keys_target' in batch):
                            keys_target = batch['sec_keys_target'].to(self.device)
                            key_loss = _key_classification_loss(
                                sec_head_logits['key'], keys_target)
                            if key_loss is not None:
                                key_loss_val = key_loss.item()
                                _has_key_loss = True
                                sec_loss_val += key_loss_val
                                loss = loss + (model.config.sec_key_loss_weight
                                               * key_loss)

                    # SSF reconstruction loss (v0.3.4: circular MSE mod 12)
                    if ssf_pred is not None and model.config.use_ssf_reconstruction:
                        ssf_target = batch['ssf_fields'].to(self.device)
                        # W3.1: 目标前移 shift 个位置 —— 头必须预测当前步看不到的
                        # 未来 SSF 场，而不是复刻已注入 hidden state 的同一份场。
                        # 末 shift 个位置没有未来目标 → valid_mask 置 0。
                        _shift = int(getattr(model.config,
                                             'ssf_recon_target_shift', 0) or 0)
                        if _shift > 0 and ssf_target.size(1) > _shift:
                            ssf_target = torch.cat([
                                ssf_target[:, _shift:, :],
                                ssf_target[:, -1:, :].expand(
                                    -1, _shift, -1),
                            ], dim=1)
                        valid_mask = (labels != -100).unsqueeze(-1).float()
                        if _shift > 0 and ssf_target.size(1) > _shift:
                            valid_mask = valid_mask.clone()
                            valid_mask[:, -_shift:, :] = 0.0
                        ssf_loss = _ssf_reconstruction_loss(
                            ssf_pred, ssf_target, valid_mask, model.config,
                            device=self.device)
                        ssf_loss_val = ssf_loss.item()
                        _has_ssf_recon = True
                        loss = loss + model.config.ssf_loss_weight * ssf_loss

                    # ── v0.3.4: MTP loss (Multi-Token Prediction) ──
                    mtp_loss_val = 0.0
                    if mtp_logits is not None and model.config.num_mtp_heads > 0:
                        decay = model.config.mtp_decay
                        for k, head_logits in enumerate(mtp_logits):
                            # head k predicts token at position t+k+1
                            future_labels = labels[:, k + 1:]
                            head_logits_shifted = head_logits[:, :future_labels.size(1)]
                            if head_logits_shifted.size(1) > 0:
                                # v0.3.4: mask cross-sequence MTP targets
                                if config.use_sequence_packing and 'seq_ids' in batch and seq_ids_tensor is not None:
                                    mtp_labels_masked = future_labels.clone()
                                    # future seq_ids: compare current pos with k+1 ahead
                                    cur_seqs = seq_ids_tensor[:, :-(k + 1)]
                                    future_seqs = seq_ids_tensor[:, k + 1:]
                                    cross_seq = (cur_seqs != future_seqs) | (future_seqs < 0)
                                    mtp_labels_masked[cross_seq] = -100
                                else:
                                    mtp_labels_masked = future_labels
                                mtp_ce = nn.functional.cross_entropy(
                                    head_logits_shifted.contiguous().view(-1, head_logits_shifted.size(-1)).float(),
                                    mtp_labels_masked.contiguous().view(-1),
                                    ignore_index=-100,
                                    reduction='sum',
                                )
                                n_mtp = max(1, (mtp_labels_masked != -100).sum().item())
                                weight = decay ** (k + 1)
                                mtp_loss_component = weight * mtp_ce / n_mtp
                                loss = loss + mtp_loss_component
                                mtp_loss_val += mtp_loss_component.item()
                                _has_mtp = True

                    # ── v0.3.4: Cadence contrastive loss (NT-Xent) ─
                    cadence_contra_val = 0.0
                    if cadence_proj is not None and 'cadence_ids' in batch:
                        cadence_tgt = batch['cadence_ids'].to(self.device)
                        cadence_contra_loss = self._compute_cadence_contrastive(
                            cadence_proj, cadence_tgt, labels, model.config,
                            seq_ids=seq_ids_tensor)
                        cadence_contra_val = cadence_contra_loss.detach().item()
                        _has_cadence_contra = True
                        loss = loss + model.config.cadence_contrastive_weight * cadence_contra_loss

                # ── JSONL 指标窗口累加（与 TB 同一批数值，供机器读取）──
                _win.add('token_loss', token_loss_val)
                if config.z_loss_weight > 0:
                    _win.add('z_loss', z_loss_val)
                if _has_section_targets:
                    _win.add('section_loss', section_loss_val)
                if _has_key_loss:
                    _win.add('key_loss', key_loss_val)
                if _has_ssf_recon:
                    _win.add('ssf_reconstruction_loss', ssf_loss_val)
                if _has_mtp:
                    _win.add('mtp_loss', mtp_loss_val)
                if _has_cadence_contra:
                    _win.add('cadence_contrastive_loss', cadence_contra_val)
                _win_tokens += int((labels != -100).sum().item())
                _win_flags['section_loss'] = (_win_flags.get('section_loss', False)
                                              or _has_section_targets)
                _win_flags['key_loss'] = (_win_flags.get('key_loss', False)
                                          or _has_key_loss)
                _win_flags['ssf_reconstruction_loss'] = (
                    _win_flags.get('ssf_reconstruction_loss', False)
                    or _has_ssf_recon)
                _win_flags['mtp_loss'] = (_win_flags.get('mtp_loss', False)
                                          or _has_mtp)
                _win_flags['cadence_contrastive_loss'] = (
                    _win_flags.get('cadence_contrastive_loss', False)
                    or _has_cadence_contra)

                total_loss += loss.item()
                loss = loss / config.grad_accum_steps
                loss.backward()
                accum += 1

                if accum % config.grad_accum_steps == 0:
                    total_norm = nn.utils.clip_grad_norm_(model.parameters(), 1.0)

                    # 梯度 NaN/Inf 检测：跳过 optimizer step 防止权重污染
                    if torch.isnan(torch.tensor(total_norm)) or torch.isinf(torch.tensor(total_norm)):
                        _consecutive_nan_skips += 1
                        self._nan_skips += 1
                        logger.error(f'{prefix}梯度 NaN/Inf (norm={total_norm}), 跳过 optimizer step!')
                        self.optimizer.zero_grad()
                        accum = 0
                        total_loss = 0.0  # 防止 NaN 污染 logging 累加器
                        # 连续跳过会把训练卡成死循环（local_step 不前进），
                        # 超过阈值必须失败退出，交给上层记录 failed。
                        if _consecutive_nan_skips >= 20:
                            raise RuntimeError(
                                f'{prefix}连续 {_consecutive_nan_skips} 次梯度 NaN/Inf，'
                                '训练无法继续（学习率/数据可能已损坏）')
                        continue
                    _consecutive_nan_skips = 0

                    self.optimizer.step()
                    self.scheduler.step()
                    self.optimizer.zero_grad()
                    _win_optimizer_steps += 1

                    # ── EMA 更新 ────────────────────────────
                    if self._ema_model is not None:
                        beta = self._ema_beta
                        with torch.no_grad():
                            for name, p in model.named_parameters():
                                self._ema_model[name].mul_(beta).add_(
                                    p.detach().cpu(), alpha=1 - beta)

                    if _fp8_enabled:
                        model.invalidate_fp8_caches()
                    local_step += 1
                    self.global_step += 1
                    self._current_phase_local_step = local_step

                    if not _fp8_enabled and config.use_fp8 and \
                       (local_step >= config.fp8_warmup_steps or self.global_step >= config.fp8_warmup_steps):
                        model.set_fp8_mode(True)
                        _fp8_enabled = True
                        logger.info(f'{prefix}Step {local_step + resume_offset}: FP8 模式已启用')

                    self.writer.add_scalar('train/grad_norm', total_norm, self.global_step)

                    if local_step % config.logging_steps == 0:
                        # ── Dropout 阶梯衰减 ──────────────────
                        ds = config.dropout_schedule
                        if ds:
                            milestones = sorted(ds.keys())
                            applicable = [m for m in milestones if self.global_step >= m]
                            if applicable:
                                target_p = ds[applicable[-1]]
                                current_p = model.dropout.p
                                if abs(current_p - target_p) > 1e-6:
                                    model.set_dropout(target_p)
                                    logger.info(f'{prefix}Step {self.global_step}: '
                                                f'dropout {current_p:.3f}→{target_p:.3f}')

                        n_micro = config.logging_steps * config.grad_accum_steps
                        avg_loss = total_loss / n_micro
                        self._last_avg_loss = avg_loss
                        self.writer.add_scalar('train/loss', avg_loss, self.global_step)
                        self.writer.add_scalar('train/lr', self.scheduler.get_last_lr()[0], self.global_step)
                        self.writer.add_scalar('train/grad_norm', total_norm, self.global_step)
                        if sec_loss_val > 0:
                            self.writer.add_scalar('train/sec_loss', sec_loss_val, self.global_step)
                        if ssf_loss_val > 0:
                            self.writer.add_scalar('train/ssf_loss', ssf_loss_val, self.global_step)
                        if mtp_loss_val > 0:
                            self.writer.add_scalar('train/mtp_loss', mtp_loss_val, self.global_step)
                        if cadence_contra_val > 0:
                            self.writer.add_scalar('train/cadence_contra_loss', cadence_contra_val, self.global_step)
                        if _fp8_enabled:
                            from .fp8_linear import FP8Linear
                            scales_x, scales_w = [], []
                            for m in model.modules():
                                if isinstance(m, FP8Linear) and m._scale_x is not None:
                                    scales_x.append(m._scale_x.item())
                                    scales_w.append(m._scale_w.item())
                            if scales_x:
                                self.writer.add_scalar('train/fp8_scale_x', sum(scales_x) / len(scales_x), self.global_step)
                                self.writer.add_scalar('train/fp8_scale_w', sum(scales_w) / len(scales_w), self.global_step)
                        elapsed = time.time() - start_time
                        sec_str = f' | Sec: {sec_loss_val:.4f}' if sec_loss_val > 0 else ''
                        ssf_str = f' | SSF: {ssf_loss_val:.4f}' if ssf_loss_val > 0 else ''
                        mtp_str = f' | MTP: {mtp_loss_val:.4f}' if mtp_loss_val > 0 else ''
                        ctr_str = f' | CadC: {cadence_contra_val:.4f}' if cadence_contra_val > 0 else ''
                        logger.info(
                            f'{prefix}Step {local_step + resume_offset}/{adjusted_total}'
                            f' | Loss: {avg_loss:.4f} | '
                            f'LR: {self.scheduler.get_last_lr()[0]:.2e} | '
                            f'GN: {total_norm:.2f}{sec_str}{ssf_str}{mtp_str}{ctr_str} | '
                            f'Time: {elapsed:.1f}s'
                        )
                        # ── JSONL 机器可读指标（主来源）──────────────
                        _now = time.time()
                        _dt = max(1e-9, _now - _win_start)
                        _step_time = _dt / max(1, _win_optimizer_steps)
                        _tps = _win_tokens / _dt
                        gpu_alloc = 'unavailable'
                        gpu_reserved = 'unavailable'
                        if torch.cuda.is_available():
                            try:
                                gpu_alloc = float(torch.cuda.memory_allocated()) / (1024 ** 2)
                                gpu_reserved = float(torch.cuda.memory_reserved()) / (1024 ** 2)
                            except Exception:  # noqa: BLE001
                                pass
                        else:
                            gpu_alloc = 'not_applicable'
                            gpu_reserved = 'not_applicable'
                        metrics = {
                            'train_loss': avg_loss,
                            'token_loss': _win.mean('token_loss'),
                            'validation_loss': 'not_applicable',
                            'section_loss': _win.mean(
                                'section_loss',
                                enabled=_win_flags.get('section_loss', False)),
                            'key_loss': _win.mean(
                                'key_loss',
                                enabled=_win_flags.get('key_loss', False)),
                            'ssf_reconstruction_loss': _win.mean(
                                'ssf_reconstruction_loss',
                                enabled=_win_flags.get('ssf_reconstruction_loss', False)),
                            'mtp_loss': _win.mean(
                                'mtp_loss', enabled=_win_flags.get('mtp_loss', False)),
                            'cadence_contrastive_loss': _win.mean(
                                'cadence_contrastive_loss',
                                enabled=_win_flags.get('cadence_contrastive_loss', False)),
                            'z_loss': _win.mean('z_loss',
                                                enabled=config.z_loss_weight > 0),
                            'learning_rate': self.scheduler.get_last_lr()[0],
                            'grad_norm': float(total_norm),
                            'throughput_tokens_per_sec': _tps,
                            'gpu_memory_allocated_mb': gpu_alloc,
                            'gpu_memory_reserved_mb': gpu_reserved,
                            'step_time_sec': _step_time,
                            'effective_batch_size': config.effective_batch_size,
                        }
                        self._metrics.write(
                            'train', self.global_step, phase_name, metrics,
                            phase_local_step=local_step,
                            optimizer_steps=_win_optimizer_steps,
                            tokens=_win_tokens,
                        )
                        _win.reset()
                        _win_flags.clear()
                        _win_start = _now
                        _win_tokens = 0
                        _win_optimizer_steps = 0
                        total_loss = 0.0

                    if val_dataloader is not None and eval_steps and \
                       local_step % eval_steps == 0:
                        val_metrics = self.evaluate(val_dataloader, config.max_eval_batches)
                        self.writer.add_scalar('val/loss', val_metrics['loss'], self.global_step)
                        # Log per-type accuracy
                        acc_strs = []
                        for key in sorted(val_metrics):
                            if key.startswith('acc/'):
                                self.writer.add_scalar(f'val/{key}', val_metrics[key], self.global_step)
                                acc_strs.append(f'{key}={val_metrics[key]:.4f}')
                        acc_log = '  '.join(acc_strs) if acc_strs else ''
                        logger.info(f'{prefix}Val loss: {val_metrics["loss"]:.4f}  {acc_log}')
                        val_record_metrics = {
                            'validation_loss': val_metrics['loss'],
                        }
                        for key in sorted(val_metrics):
                            if key.startswith('acc/'):
                                val_record_metrics[key.replace('/', '_')] = val_metrics[key]
                        self._metrics.write(
                            'validation', self.global_step, phase_name,
                            val_record_metrics,
                            phase_local_step=local_step)
                        model.train()
                        # 释放验证阶段缓存，防止 PyTorch 分配器占用显存不还
                        torch.cuda.empty_cache()
                        # 验证耗时不计入训练吞吐窗口
                        _win_start = time.time()
                        _win_tokens = 0
                        _win_optimizer_steps = 0

                    if save_steps and local_step % save_steps == 0:
                        self.save_checkpoint(self._last_avg_loss)
                        # ── 自动评估生成：填充 reward_log ──
                        self._run_eval_generation()
                        # ── C 进化层：DPO 自动微调 ──
                        self._check_dpo_trigger()
            else:  # DataLoader 自然耗尽 → 新 epoch
                # v0.4.2-fix34: 空 DataLoader 会无限空转，必须报错。
                #
                # `_train_multiphase` 用 `drop_last=True`，若某 phase 的
                # `len(dataset) < batch_size`（默认 32），DataLoader 产出
                # **0 个 batch** → for 立即结束 → else 只加 epoch，
                # local_step 永远为 0 → **死循环，无日志、无 checkpoint、
                # 无报错**。TokenDataset 只在 valid_indices 完全为空时才抛
                # 异常，不检查是否够一个 batch。
                if local_step == 0:
                    raise RuntimeError(
                        f'{prefix}DataLoader 在一个 epoch 内没有产出任何 batch '
                        f'（local_step 仍为 0）。常见原因：'
                        f'数据集样本数 < batch_size={config.batch_size}'
                        f'（drop_last=True 会丢弃全部），或 split 文件里'
                        f'长度 > max_seq_len+1 的文件不足一个 batch。'
                        f'请检查 phase 的 data_split_file。')
                epoch += 1
                logger.info(f'{prefix}DataLoader epoch {epoch} 完成 (step {local_step}/{total_steps}), 启动新 epoch')

        self._current_phase_local_step = local_step
        # v0.4.6: 记录实际执行的 phase 与步数（resume 时保留历史累计值，
        # 同时记录本次实际跑的步数，便于核对「配置声明 → 真实执行」）
        _phase_key = phase_name or 'single'
        if _phase_key not in self._executed_phases:
            self._executed_phases.append(_phase_key)
        self._phase_steps_executed[_phase_key] = int(local_step)
        self._phase_steps_this_run[_phase_key] = int(local_step - resume_start)
        self.save_checkpoint(self._last_avg_loss, phase_complete=True)
        self._join_save_thread()  # 等待最后的异步保存完成
        # 最终 checkpoint 明确留一份（即使保留策略只留 N 个 step 文件）
        try:
            _out = Path(config.output_dir)
            _step_path = _out / f'step_{self.global_step}.pt'
            if _step_path.exists():
                _final_tmp = _out / 'final.tmp'
                shutil.copy2(_step_path, _final_tmp)
                _final_tmp.rename(_out / 'final.pt')
        except Exception as _e:  # noqa: BLE001
            logger.warning(f'写入 final.pt 失败: {_e}')

    def _build_token_type_map(self):
        """构建 token ID → 类型名映射，用于 per-token-type accuracy 统计。"""
        from chopinote_dataset.tokenizer import REMITokenizer

        tokenizer = REMITokenizer(grid_size=32, velocity_levels=8)

        # 自闭合 token（精确匹配）
        exact = {
            tokenizer.PAD: 'special', tokenizer.BOS: 'special',
            tokenizer.EOS: 'special', tokenizer.MASK: 'special',
            tokenizer.BAR: 'bar',
            tokenizer.TUPLET_END: 'tuplet',
            tokenizer.REST: 'rest',
            tokenizer.ARPEGGIO: 'arpeggio',
        }

        # 参数化 token（前缀匹配）
        prefixes = [
            ('position', tokenizer.POSITION),
            ('program', tokenizer.PROGRAM),
            ('note', tokenizer.NOTE_ON),
            ('velocity', tokenizer.VELOCITY),
            ('duration', tokenizer.DURATION),
            ('clef', tokenizer.CLEF),
            ('dynamic', tokenizer.DYNAMIC),
            ('hairpin', tokenizer.HAIRPIN),
            ('artic', tokenizer.ARTIC),
            ('ornament', tokenizer.ORNAMENT),
            ('pedal', tokenizer.PEDAL),
            ('slur', tokenizer.SLUR),
            ('repeat', tokenizer.REPEAT),
            ('jump', tokenizer.JUMP),
            ('tempo', tokenizer.TEMPO),
            ('tuplet', tokenizer.TUPLET_START),
            ('timesig', tokenizer.TIMESIG),
            ('grace_note', tokenizer.GRACE_NOTE),
            ('tonic', tokenizer.TONIC),
            ('beat', tokenizer.BEAT),
            ('octave', tokenizer.OCTAVE),
            ('bass', tokenizer.BASS),
            ('voice', tokenizer.VOICE),
            ('fig', tokenizer.FIGV),
            ('cadence', tokenizer.CADENCE),
        ]

        # 收集类型名，保持有序，unknown 放最后
        seen: list = []
        for name, _ in prefixes:
            if name not in seen:
                seen.append(name)
        type_names = ['special', 'bar', *seen, 'rest', 'arpeggio', 'unknown']

        # 构建 vocab_size 大小的 index 张量
        num_types = len(type_names)
        name_to_idx = {n: i for i, n in enumerate(type_names)}
        type_index = torch.full((tokenizer.vocab_size,), name_to_idx['unknown'], dtype=torch.long)

        for token_id in range(tokenizer.vocab_size):
            token_str = tokenizer.decode_token(token_id)
            if token_str in exact:
                type_index[token_id] = name_to_idx[exact[token_str]]
                continue
            for name, prefix in prefixes:
                if token_str.startswith(prefix):
                    type_index[token_id] = name_to_idx[name]
                    break

        # ── v0.3.2: 框架 token ID 集合 (用于 loss 降权) ──
        self._framework_token_ids = tokenizer.framework_token_ids

        return type_index, type_names

    @staticmethod
    def _build_param_groups(model: nn.Module, lr: float,
                            train_config: TrainingConfig) -> list[dict]:
        """按模块分组设不同 LR，防止 aux heads / bias scalars 梯度爆炸。

        - backbone (全部非 aux): lr
        - aux_head (section_head, ssf_*): lr * aux_head_lr_mult
        - attn_bias (sec_bias_*, voice_*, cadence_*): lr * attn_bias_lr_mult
        """
        backbone, aux_head, attn_bias = [], [], []
        backbone_nd, aux_head_nd, attn_bias_nd = [], [], []
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            # bias、LayerNorm/RMSNorm 权重和 0 维标量不做 weight decay。
            # sec_bias_alpha/beta/gamma/delta 与 voice_same/samepos 是 0 维
            # 注意力偏置系数，衰减会把它们推向 0。
            no_decay = (
                p.ndim < 2
                or name.endswith('.bias')
                or 'ln_' in name or '.ln' in name
                or 'norm' in name.lower()
            )
            if any(k in name for k in ('section_head', 'ssf_reconstruction', 'ssf_proj',
                                          'mtp_heads', 'cadence_proj')):
                (aux_head_nd if no_decay else aux_head).append(p)
            elif any(k in name for k in ('sec_bias_', 'voice_same', 'voice_samepos')):
                (attn_bias_nd if no_decay else attn_bias).append(p)
            else:
                (backbone_nd if no_decay else backbone).append(p)
        aux_lr = lr * train_config.aux_head_lr_mult
        bias_lr = lr * train_config.attn_bias_lr_mult
        groups = []
        for params, group_lr, decay in (
            (backbone, lr, 0.1), (backbone_nd, lr, 0.0),
            (aux_head, aux_lr, 0.1), (aux_head_nd, aux_lr, 0.0),
            (attn_bias, bias_lr, 0.1), (attn_bias_nd, bias_lr, 0.0),
        ):
            if params:
                # Must be set per group: AdamW's constructor weight_decay is a
                # default that applies to every group lacking the key.
                groups.append({'params': params, 'lr': group_lr,
                               'weight_decay': decay})
        logger.info(
            f'Param groups: backbone={len(backbone)}+{len(backbone_nd)}(nd)'
            f' aux_head={len(aux_head)}+{len(aux_head_nd)}(nd)'
            f' attn_bias={len(attn_bias)}+{len(attn_bias_nd)}(nd)'
            f' (aux_lr={aux_lr:.2e} bias_lr={bias_lr:.2e})')
        return groups

    @staticmethod
    def _apply_loss_mask(labels: torch.Tensor, masked_ids: set) -> torch.Tensor:
        """向量化 loss 屏蔽：将 labels 中属于 masked_ids 的 token 设为 -100。"""
        if not masked_ids:
            return labels
        mask_tensor = torch.tensor(list(masked_ids), device=labels.device)
        is_masked = torch.isin(labels, mask_tensor)
        labels = labels.clone()
        labels[is_masked] = -100
        return labels

    def _compute_weighted_loss(self, logits: torch.Tensor, labels: torch.Tensor,
                                input_ids: torch.Tensor, prefix: str,
                                seq_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        """带 token 类型加权 + 和弦上限过滤 + 重复惩罚的 CE loss。"""
        cfg = self.train_config
        B, T, V = logits.shape

        # Per-token CE (sum reduction, ignore -100)
        per_token = nn.functional.cross_entropy(
            logits.view(-1, V).float(),
            labels.view(-1),
            ignore_index=-100,
            reduction='none',
        )

        # ── Token 类型映射 ──────────────────────────────────
        type_idx_map = self._token_id_to_type.to(labels.device)
        label_types = type_idx_map[labels.view(-1).clamp(0, type_idx_map.size(0) - 1)]
        valid_mask = (labels.view(-1) != -100)
        type_seq = label_types.view(B, T)

        # ── Token type loss weighting ──────────────────────
        pos_type_idx = self._type_names.index('position') if 'position' in self._type_names else -1
        note_type_idx = self._type_names.index('note') if 'note' in self._type_names else -1

        weights = torch.ones(B * T, device=labels.device, dtype=torch.float)

        # ── v0.3.2: 框架 token CE loss 降权 (frame_weight=0.1) ──
        # 先应用框架降权，再叠加 Position 提权（位置权重不应被框架覆盖）
        if cfg.frame_weight != 1.0 and hasattr(self, '_framework_token_ids'):
            labels_flat = labels.view(-1)
            is_fw = torch.zeros(B * T, dtype=torch.bool, device=labels.device)
            for fid in self._framework_token_ids:
                is_fw |= (labels_flat == fid)
            weights[is_fw & valid_mask] = cfg.frame_weight

        if pos_type_idx >= 0 and cfg.position_token_loss_weight != 1.0:
            is_pos = (label_types == pos_type_idx) & valid_mask
            weights[is_pos] = cfg.position_token_loss_weight

        # ── 重复惩罚：连续 ≥4 同类型 token → loss × penalty ─
        if cfg.repetition_penalty > 1.0:
            for b in range(B):
                run_len = 1
                for t in range(1, T):
                    if valid_mask.view(B, T)[b, t] and type_seq[b, t] == type_seq[b, t - 1]:
                        run_len += 1
                        if run_len >= 4:
                            weights[b * T + t] *= cfg.repetition_penalty
                    else:
                        run_len = 1

        # ── v0.3.4: 声部加权 loss (V0/V3 外声部 ×1.5) ────────
        if (model_config := getattr(self, 'model_config', None)) and \
           getattr(model_config, 'use_voice_weighted_loss', False):
            outer_w = model_config.voice_outer_weight
            inner_w = model_config.voice_inner_weight
            if abs(outer_w - inner_w) > 1e-6:
                # Reuse model's cached voice token IDs (no tokenizer rebuild)
                voice_tids = self.model.voice_tids  # always populated by _init_token_maps()
                n_slots = len(voice_tids)
                assert n_slots >= 1 and all(v >= 0 for v in voice_tids), \
                    f"voice_tids invalid: {voice_tids}"
                # Track voice independently per packed sequence and never
                # carry state across batch samples.
                voice_appear = torch.zeros(
                    B, T, n_slots, dtype=torch.long, device=input_ids.device)
                for v, vtid in enumerate(voice_tids):
                    if vtid >= 0:
                        voice_appear[:, :, v] = (input_ids == vtid).long()
                seq_ref = (
                    seq_ids
                    if seq_ids is not None
                    else torch.zeros(B, T, dtype=torch.long, device=input_ids.device)
                )
                pos_idx = torch.arange(T, device=input_ids.device).view(1, T, 1)
                cur_voice_vec = torch.zeros(
                    B, T, dtype=torch.long, device=input_ids.device)
                any_voice = torch.zeros(
                    B, T, dtype=torch.bool, device=input_ids.device)
                for seq_id in seq_ref.unique().tolist():
                    if seq_id < 0:
                        continue
                    seq_mask = (seq_ref == seq_id)
                    pos_1d = torch.arange(
                        T, device=input_ids.device).view(1, T)
                    # seq_start is the first position of this sequence,
                    # shape (B,). Broadcasting it against last_seen_pos (B, T)
                    # only works when B == 1; unsqueeze to (B, 1) so batched
                    # training (B > 1) matches element-wise per row.
                    seq_start = torch.where(
                        seq_mask,
                        pos_1d,
                        torch.full_like(pos_1d, T),
                    ).min(dim=1).values.unsqueeze(1)
                    last_pos = torch.cummax(
                        voice_appear * pos_idx * seq_mask.unsqueeze(-1),
                        dim=1,
                    ).values
                    voice_positions = torch.where(
                        voice_appear.any(dim=-1),
                        pos_idx.squeeze(-1),
                        torch.full_like(seq_ref, -1),
                    )
                    last_seen_pos = torch.cummax(
                        torch.where(seq_mask, voice_positions, -1),
                        dim=1,
                    ).values
                    # A previous packed sequence may have populated the
                    # cumulative max. It is valid only once the last seen
                    # Voice position falls inside this sequence.
                    has_voice = last_seen_pos >= seq_start
                    selected = torch.where(
                        has_voice,
                        last_pos.argmax(dim=-1),
                        torch.zeros_like(cur_voice_vec),
                    )
                    cur_voice_vec = torch.where(seq_mask, selected, cur_voice_vec)
                    any_voice |= seq_mask & has_voice
                # v0.4.5: 「外声部」= 实际出现过的最高/最低槽。
                # 槽 0 = 最高线（按音高降序分配），所以外声部是「每条序列实际
                # 用到的第一个和最后一个槽」——固定 (0, 3) 在 8 槽/两声部曲目
                # 里会把不存在的槽当作外声部，也漏掉真正的最低线。
                used = voice_appear.any(dim=1)                     # (B, n_slots)
                slot_idx = torch.arange(n_slots, device=input_ids.device)
                hi_slot = torch.where(
                    used, slot_idx.unsqueeze(0),
                    torch.full((B, n_slots), n_slots, dtype=torch.long,
                               device=input_ids.device)).min(dim=1).values
                lo_slot = torch.where(
                    used, slot_idx.unsqueeze(0),
                    torch.full((B, n_slots), -1, dtype=torch.long,
                               device=input_ids.device)).max(dim=1).values
                is_outer = (
                    (cur_voice_vec == hi_slot.unsqueeze(1))
                    | (cur_voice_vec == lo_slot.unsqueeze(1))
                )
                voice_scoped_names = {
                    'note', 'velocity', 'duration', 'rest', 'artic',
                    'ornament', 'dynamic', 'hairpin', 'pedal', 'slur',
                    'grace_note', 'tuplet', 'octave', 'arpeggio',
                }
                voice_scoped_type = torch.zeros(
                    B, T, dtype=torch.bool, device=input_ids.device)
                for type_name in voice_scoped_names:
                    if type_name in self._type_names:
                        voice_scoped_type |= (
                            type_seq == self._type_names.index(type_name))
                weights_2d = weights.view(B, T)
                valid_2d = valid_mask.view(B, T)
                weighted_voice_mask = valid_2d & any_voice & voice_scoped_type
                weights_2d[is_outer & weighted_voice_mask] *= outer_w
                weights_2d[~is_outer & weighted_voice_mask] *= inner_w

        # ── 音符密度过滤：同 Position > max 个 note → mask 整 bar ─
        if note_type_idx >= 0 and cfg.max_notes_per_position > 0:
            # v0.4.2-fix34: 一次性搬到 CPU，避免 2×B×T 次 device→host 同步。
            #
            # 原实现每个 (b, t) 都调 `input_ids[b,t].item()` 与
            # `type_seq[b,t].item()` —— batch 32 × 4096 = 262,144 次同步，
            # 每 micro-batch 数秒纯 Python 开销，**比模型本身慢一个数量级**。
            # 这正是本项目在 v0.4.2-fix25 里消除过的反模式，这里漏掉了。
            _ids_cpu = input_ids.detach().cpu().tolist()
            _types_cpu = type_seq.detach().cpu().tolist()
            _seq_cpu = (
                seq_ids.detach().cpu().tolist()
                if seq_ids is not None
                else [[0] * T for _ in range(B)]
            )
            for b in range(B):
                _row_ids = _ids_cpu[b]
                _row_types = _types_cpu[b]
                _row_seq = _seq_cpu[b]
                # v0.4.4-fix16: 逐序列独立统计，**状态不得跨 seq_ids 泄漏**。
                #
                # 旧实现在整个 batch 行上累积 `bar_boundaries` 与
                # `pos_note_counts`。packed chunk 里后一条序列的 `<Position>`
                # 会 `clear()` 掉前一条序列的计数 —— 于是前一条序列的密集
                # 小节**应 mask 却没 mask**（同一份数据不 packing 时会被过滤，
                # packing 后不会）。
                #
                # 跨序列污染 Header 的路径（mask 范围越界到下一条序列）在真实
                # packing 下不可达：每条序列都以 BOS+`<Bar>` 开头，dense 判定
                # 的 bar 区间总落在自己序列内。但计数被 clear 是真实缺陷，
                # 因此这里按 seq_id 分组，各自重置。
                by_seq: dict = {}
                for t in range(T):
                    sid = _row_seq[t]
                    if sid < 0:
                        continue        # padding
                    by_seq.setdefault(sid, []).append(t)

                for sid, positions in by_seq.items():
                    pos_note_counts: dict = {}
                    current_pos = -1
                    bar_boundaries: list = []
                    for t in positions:
                        tid = _row_ids[t]
                        ltype = _row_types[t]
                        if tid == self.model_config.bar_token_id:
                            bar_boundaries.append(t)
                        if ltype == pos_type_idx:
                            pos_note_counts.clear()
                            current_pos = t
                        elif ltype == note_type_idx and current_pos >= 0:
                            cnt = pos_note_counts.get(current_pos, 0) + 1
                            pos_note_counts[current_pos] = cnt
                    if not bar_boundaries:
                        continue
                    # 结束标记：序列内最后一个 bar 到该序列末尾
                    bar_boundaries.append(positions[-1] + 1)
                    for i in range(len(bar_boundaries) - 1):
                        b_start = bar_boundaries[i]
                        b_end = bar_boundaries[i + 1]
                        too_dense = any(
                            b_start <= pos < b_end
                            and cnt > cfg.max_notes_per_position
                            for pos, cnt in pos_note_counts.items()
                        )
                        if too_dense:
                            for t in range(b_start, b_end):
                                weights[b * T + t] = 0.0
                            logger.debug(
                                '%sB%d seq=%d bar %d: masked '
                                '(>%d notes/pos)', prefix, b, sid, i,
                                cfg.max_notes_per_position)

        per_token = per_token * weights
        n_valid = (valid_mask & (weights > 0)).sum()
        return per_token.sum() / max(1, n_valid)

    # ── v0.3.4: Cadence contrastive loss ─────────────────────────

    def _compute_cadence_contrastive(self, cadence_proj: torch.Tensor,
                                      cadence_ids: torch.Tensor,
                                      labels: torch.Tensor,
                                      model_config,
                                      seq_ids: torch.Tensor | None = None) -> float:
        """NT-Xent contrastive loss on cadence zone representations.

        For each cadence type (1-5), pool hidden states within that zone,
        then pull same-type representations together across the batch.

        v0.4.2-fix28: 必须按在**原始序列**维度分组，而不是 packed chunk。

        Sequence Packing 会把多条原始音乐序列拼进同一个 chunk（例如
        seq_ids 同一行里有 0/1/2 三段）。原实现按 batch 维度 b 池化，于是
        「pchunk 里 A 曲的 PAC + B 曲的 PAC」会被混成一个表示 —— 破坏
        跨样本对比学习的语义：本应把 A 的 PAC 和 B 的 PAC 当作两个样本
        互相拉近/推远，实际却混在了一起。

        现在按 (seq_id, ctype) 分组池化。没有 seq_ids 时（非 packing 路径）
        退化为原来的按 b 分组。
        """
        B, T, D = cadence_proj.shape
        valid = (labels != -100) & (cadence_ids > 0)  # positions with cadence

        # 分组 key：打包时用 seq_ids（同一 chunk 内多段），否则按 b
        if seq_ids is not None:
            group_ids = seq_ids.reshape(B * T)
            base = seq_ids.max().item() + 1 if seq_ids.numel() else 1
            # 全局唯一组号：seq_id + b * base（不同 batch 行也可能同 seq_id）
            flat_group = group_ids + torch.arange(
                B, device=seq_ids.device).unsqueeze(1).expand(*seq_ids.shape).reshape(-1) * base
        else:
            flat_group = torch.arange(
                B, device=cadence_proj.device).unsqueeze(1).expand(B, T).reshape(-1)

        flat_proj = cadence_proj.reshape(B * T, D)
        flat_valid = valid.reshape(B * T)
        flat_ctype = cadence_ids.reshape(B * T)

        # 收集每个 (group, ctype) 的池化表示
        reps = []
        rep_types = []
        rep_groups = []
        for g in torch.unique(flat_group):
            g_mask = flat_valid & (flat_group == g)
            if not g_mask.any():
                continue
            for ctype in range(1, model_config.n_cadence_types):
                m = g_mask & (flat_ctype == ctype)
                if m.any():
                    reps.append(flat_proj[m].mean(dim=0))
                    rep_types.append(ctype)
                    rep_groups.append(int(g))

        if len(reps) < 2:
            return torch.tensor(0.0, device=cadence_proj.device, dtype=cadence_proj.dtype)

        reps = torch.stack(reps)  # (N, D)
        rep_types = torch.tensor(rep_types, device=cadence_proj.device)

        # Normalize
        reps = nn.functional.normalize(reps, dim=-1)

        # Cosine similarity matrix
        sim = reps @ reps.T  # (N, N)

        # Temperature-scaled NT-Xent
        temp = 0.1
        sim = sim / temp

        # Positive mask: same cadence type
        pos_mask = (rep_types.unsqueeze(0) == rep_types.unsqueeze(1)).float()
        pos_mask.fill_diagonal_(0.0)

        # Denominator: sum over all except self
        diag_mask = torch.eye(len(reps), device=cadence_proj.device)
        neg_mask = 1.0 - diag_mask

        exp_sim = sim.exp()
        pos_sum = (exp_sim * pos_mask).sum(dim=1)
        neg_sum = (exp_sim * neg_mask).sum(dim=1)

        n_pos = pos_mask.sum(dim=1)
        loss_per_sample = -torch.log(pos_sum / neg_sum.clamp(min=1e-8))
        loss_per_sample = loss_per_sample[n_pos > 0]

        if loss_per_sample.numel() == 0:
            return torch.tensor(0.0, device=cadence_proj.device, dtype=cadence_proj.dtype)

        return loss_per_sample.mean()  # tensor, keeps grad flow

    def _run_eval_generation(self):
        """在 checkpoint 后自动评估生成，填充 reward_log。

        只在训练暂停期间运行（save_checkpoint 之后、下一个 batch 之前），
        复用当前已加载的模型，避免子进程 GPU 争抢。
        """
        cfg = self.train_config
        if not cfg.eval_enabled:
            return
        if cfg.eval_interval_steps <= 0:
            return
        if self.global_step % cfg.eval_interval_steps != 0:
            return

        if not cfg.eval_seed_list or not os.path.isfile(cfg.eval_seed_list):
            logger.warning("eval_seed_list 不存在或为空: %s", cfg.eval_seed_list)
            return

        logger.info("=" * 50)
        logger.info("自动评估生成 (step %d)", self.global_step)

        from scripts.train.batch_evaluate import run_batch_evaluation
        from chopinote_dataset.tokenizer import REMITokenizer

        tokenizer = REMITokenizer(grid_size=32, velocity_levels=8)

        with open(cfg.eval_seed_list) as f:
            seeds = [line.strip() for line in f
                     if line.strip() and not line.startswith('#')]

        temperatures = [float(x.strip())
                       for x in cfg.eval_temperatures.split(',')]

        output_dir = os.path.join(
            cfg.output_dir, 'eval_output')

        reward_log = os.path.join(cfg.dpo_reward_dir, 'reward_log.jsonl')

        # 切 eval 模式
        was_training = self.model.training
        self.model.eval()

        try:
            run_batch_evaluation(
                self.model, tokenizer, seeds, temperatures,
                samples_per_seed=cfg.eval_samples_per_seed,
                max_bars=cfg.eval_max_bars,
                output_dir=output_dir,
                reward_log_path=reward_log,
            )
        except Exception as e:
            # 不中断训练，但必须把失败写进 JSONL，避免「评估静默失败」
            logger.error("评估生成异常: %s", e, exc_info=True)
            self._metrics.write(
                'generation_eval_error', self.global_step,
                self._current_phase_name,
                {'error': f'{type(e).__name__}: {e}'})
        finally:
            if was_training:
                self.model.train()
            torch.cuda.empty_cache()
            logger.info("自动评估生成完成")
            logger.info("=" * 50)

    def _check_dpo_trigger(self):
        """检查 reward_log 是否有足够新数据，触发 DPO 微调。"""
        cfg = self.train_config
        if not cfg.dpo_enabled:
            return
        if cfg.dpo_interval_steps <= 0:
            return
        if self.global_step % cfg.dpo_interval_steps != 0:
            return

        reward_log = Path(cfg.dpo_reward_dir) / 'reward_log.jsonl'
        if not reward_log.is_file():
            return

        new_count = self._count_new_reward_entries(reward_log)
        if new_count < cfg.dpo_min_new_entries:
            logger.info(
                f'DPO: {new_count} 条新 reward, 不足 {cfg.dpo_min_new_entries}, 跳过')
            return

        self._run_dpo_phase(reward_log)

    def _count_new_reward_entries(self, reward_log: Path) -> int:
        """统计自上次 DPO 以来新增的 reward 条目。"""
        total = 0
        try:
            with open(reward_log) as f:
                for _ in f:
                    total += 1
        except Exception:
            return 0
        last = getattr(self, '_dpo_last_processed_line', 0)
        return max(0, total - last)

    def _count_total_lines(self, path: Path) -> int:
        try:
            with open(path) as f:
                return sum(1 for _ in f)
        except Exception:
            return 0

    def _run_dpo_phase(self, reward_log: Path):
        """执行一次 DPO 微调，完成后恢复训练。"""
        logger.info('=' * 60)
        logger.info(f'DPO phase 启动 (step {self.global_step})')

        # 1. 保存 pre-DPO checkpoint
        pre_dpo_path = Path(self.train_config.output_dir) / f'step_{self.global_step}_pre_dpo.pt'
        self.save_checkpoint(self._last_avg_loss)
        self._join_save_thread()
        ckpt_path = Path(self.train_config.output_dir) / f'step_{self.global_step}.pt'
        if ckpt_path.is_file() and not pre_dpo_path.is_file():
            shutil.copy(ckpt_path, pre_dpo_path)
            logger.info(f'Pre-DPO backup: {pre_dpo_path}')

        # 2. 构建偏好对
        from scripts.train.dpo_train import (
            build_preference_dataset, apply_lora_to_model,
            compute_log_probs, dpo_loss,
            DPODataLoader, LoRALinear,
        )
        from chopinote_dataset.tokenizer import REMITokenizer

        tokenizer = REMITokenizer(grid_size=32, velocity_levels=8)
        pairs = build_preference_dataset(
            str(reward_log.parent), tokenizer,
            data_dir=self.train_config.data_dir,
            min_score_gap=self.train_config.dpo_min_score_gap,
            max_pairs=200,
        )
        if len(pairs) < 4:
            logger.info('DPO: 偏好对不足 4 对，跳过')
            if pre_dpo_path.is_file():
                pre_dpo_path.unlink()
            return

        # 3. 冻结全模型，只训练 LoRA
        # 任何异常都必须在 finally 里恢复，否则参数会永久停在 requires_grad=False
        # 且 QKV 仍是 LoRALinear 包装，checkpoint 键名变成 qkv.original.weight，
        # CLI 的 load_model 会静默跳过全部 24 个注意力投影。
        frozen = True
        try:
            for p in self.model.parameters():
                p.requires_grad_(False)

            # 4. 应用 LoRA
            lora_params, lora_param_names = apply_lora_to_model(
                self.model,
                rank=self.train_config.dpo_lora_rank,
                alpha=16.0,
            )
            logger.info(f'DPO: LoRA 可训练参数 {sum(p.numel() for p in lora_params)}')

            # 5. 参考模型 = 当前快照（不可训练）
            import copy
            ref_model = copy.deepcopy(self.model)
            ref_model.to(self.device)
            ref_model.eval()
            for p in ref_model.parameters():
                p.requires_grad_(False)

            # 6. 数据
            dpo_loader = DPODataLoader(pairs, tokenizer, batch_size=1)

            # 7. 优化
            dpo_optimizer = torch.optim.AdamW(lora_params, lr=1e-4, weight_decay=0.01)
            from torch.amp import autocast

            n_batches = 0
            final_loss = 0.0
            for epoch in range(self.train_config.dpo_epochs):
                for batch in dpo_loader:
                    pref_ids = batch['preferred'].to(self.device)
                    rej_ids = batch['rejected'].to(self.device)
                    pref_labels = batch['pref_labels'].to(self.device)
                    rej_labels = batch['rej_labels'].to(self.device)

                    dpo_optimizer.zero_grad()

                    with autocast('cuda', dtype=torch.bfloat16):
                        policy_w = compute_log_probs(self.model, pref_ids, pref_labels)
                        policy_l = compute_log_probs(self.model, rej_ids, rej_labels)
                        with torch.no_grad():
                            ref_w = compute_log_probs(ref_model, pref_ids, pref_labels)
                            ref_l = compute_log_probs(ref_model, rej_ids, rej_labels)
                        loss, acc = dpo_loss(
                            policy_w, policy_l, ref_w, ref_l,
                            beta=self.train_config.dpo_beta,
                        )

                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
                    dpo_optimizer.step()
                    n_batches += 1
                    final_loss = loss.item()

                logger.info(f'DPO epoch {epoch+1}/{self.train_config.dpo_epochs} '
                            f'loss={final_loss:.4f} acc={acc:.3f}')

            # 8. 合并 LoRA（成功后 frozen 置 False，finally 不再兜底解包）
            self._merge_lora_weights()
            frozen = False
        finally:
            if frozen:
                # 失败路径：丢弃 LoRA 增量，恢复可训练状态与原始模块结构
                logger.error('DPO 阶段异常，撤销 LoRA 并解冻全模型')
                self._unwrap_lora_modules()
                for p in self.model.parameters():
                    p.requires_grad_(True)

        # 9. 清理
        del ref_model
        torch.cuda.empty_cache()

        # 10. 记录游标 + 保存 post-DPO checkpoint
        self._dpo_last_processed_line = self._count_total_lines(reward_log)
        self.save_checkpoint(self._last_avg_loss)
        self._join_save_thread()

        logger.info(f'DPO phase 完成 ({n_batches} batch, final loss={final_loss:.4f})')
        logger.info('=' * 60)

    def _unwrap_lora_modules(self):
        """把 LoRALinear 还原为原始 nn.Linear，不合并增量（失败回滚用）。"""
        for name, module in list(self.model.named_modules()):
            if not hasattr(module, 'lora_a'):
                continue
            parent = self.model
            for p in name.split('.')[:-1]:
                parent = getattr(parent, p)
            if parent is not self.model:
                setattr(parent, name.split('.')[-1], module.original)

    def _merge_lora_weights(self):
        """LoRA ΔW 合并回原始权重，解冻全模型。"""
        for name, module in self.model.named_modules():
            if not hasattr(module, 'lora_a'):
                continue
            # LoRALinear.forward computes x @ lora_a.T @ lora_b.T, so in
            # nn.Linear weight space (out, in) the delta is lora_b @ lora_a.
            # The previous lora_b.T @ lora_a had inner dims (6144, 8) and
            # raised RuntimeError, which aborted DPO with every parameter
            # still frozen and the QKV modules still wrapped.
            delta = (module.lora_b @ module.lora_a) * module.scaling
            module.original.weight.data.add_(delta.to(module.original.weight.dtype))
            # 恢复为普通 nn.Linear
            parent_name = '.'.join(name.split('.')[:-1])
            parent = self.model
            for p in name.split('.')[:-1]:
                parent = getattr(parent, p)
            if parent is not self.model:
                setattr(parent, name.split('.')[-1], module.original)

        for p in self.model.parameters():
            p.requires_grad_(True)
        logger.info('DPO: LoRA 权重已合并，全模型参数已解冻')

    # ───────────────────────────────────────────────────────────

    @torch.no_grad()
    def evaluate(self, dataloader: DataLoader, max_batches: int = 0) -> dict:
        """评估验证集。返回 dict，含 'loss'、per-type acc、section acc (v0.3.0: 移除 chord acc)。"""
        self.model.eval()
        total_sum = 0.0
        total_tokens = 0
        sec_correct_types = 0
        sec_total = 0

        num_types = len(self._type_names)
        type_total = torch.zeros(num_types, dtype=torch.float, device=self.device)
        type_correct = torch.zeros(num_types, dtype=torch.float, device=self.device)
        type_idx_map = self._token_id_to_type.to(self.device)

        with torch.no_grad():
            for i, batch in enumerate(dataloader):
                if max_batches > 0 and i >= max_batches:
                    break
                input_ids = batch['input_ids'].to(self.device)
                labels = batch['labels'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                seq_ids_tensor = None
                if self.train_config.use_sequence_packing and 'seq_ids' in batch:
                    seq_ids_tensor = batch['seq_ids'].to(self.device)
                    attention_mask = _build_packed_mask(seq_ids_tensor)

                # 传递 section / voice / measure_in_section 数据
                model_kwargs = {}
                if 'measure_ids' in batch:
                    model_kwargs['measure_ids'] = batch['measure_ids'].to(self.device)
                if self.model_config.use_ssf and 'ssf_fields' in batch:
                    model_kwargs['ssf_fields'] = batch['ssf_fields'].to(self.device)
                if self.model_config.use_voice_count and 'voice_count_ids' in batch:
                    model_kwargs['voice_count_ids'] = batch['voice_count_ids'].to(self.device)
                if self.model_config.use_measure_in_section and 'measure_in_section_ids' in batch:
                    model_kwargs['measure_in_section_ids'] = batch['measure_in_section_ids'].to(self.device)
                if self.model_config.use_dur_sat and 'dur_sat_ids' in batch:
                    model_kwargs['dur_sat_ids'] = batch['dur_sat_ids'].to(self.device)
                if self.model_config.use_figuration and 'fig_ids' in batch:
                    model_kwargs['fig_ids'] = batch['fig_ids'].to(self.device)
                if self.model_config.use_cadence and 'cadence_ids' in batch:
                    model_kwargs['cadence_ids'] = batch['cadence_ids'].to(self.device)
                if self.model_config.use_func_section and 'func_sec_ids' in batch:
                    model_kwargs['func_sec_ids'] = batch['func_sec_ids'].to(self.device)
                if self.model_config.use_func_bar and 'func_bar_ids' in batch:
                    model_kwargs['func_bar_ids'] = batch['func_bar_ids'].to(self.device)
                if self.model_config.use_func_beat and 'func_beat_ids' in batch:
                    model_kwargs['func_beat_ids'] = batch['func_beat_ids'].to(self.device)
                if self.model_config.use_section_attention and 'section_ids' in batch:
                    model_kwargs['section_ids'] = batch['section_ids'].to(self.device)
                    model_kwargs['section_types'] = batch['section_types'].to(self.device)
                    model_kwargs['return_sec_head'] = True

                if seq_ids_tensor is not None:
                    model_kwargs['seq_ids'] = seq_ids_tensor
                # v0.4.2-fix25: 同主训练循环，传入预计算通道避免 GPU-CPU 同步
                if 'voice_ids' in batch:
                    model_kwargs['voice_ids'] = batch['voice_ids'].to(self.device)
                if 'position_ids' in batch:
                    model_kwargs['position_ids'] = batch['position_ids'].to(self.device)
                model_kwargs['return_aux'] = True
                with autocast('cuda', dtype=torch.bfloat16):
                    output = self.model(input_ids, attention_mask, **model_kwargs)

                logits = output
                sec_head = None
                if isinstance(output, tuple):
                    logits = output[0]
                    for o in output[1:]:
                        if isinstance(o, dict):
                            sec_head = o

                # ── Loss ──────────────────────────────────────
                if _LIGER_AVAILABLE:
                    loss = _ce_loss(logits.view(-1, logits.size(-1)).float(), labels.view(-1))
                else:
                    loss = nn.functional.cross_entropy(
                        logits.view(-1, logits.size(-1)).float(),
                        labels.view(-1),
                        ignore_index=-100,
                        reduction='sum',
                    )
                n_valid = max(1, (labels != -100).sum().item())
                total_sum += loss.item()
                total_tokens += n_valid

                # ── Per-type accuracy ─────────────────────────
                preds = logits.argmax(dim=-1)
                valid = labels != -100
                labels_v = labels[valid]
                types_v = type_idx_map[labels_v]
                correct_v = (preds[valid] == labels_v)

                ones = torch.ones_like(types_v, dtype=torch.float)
                type_total.scatter_add_(0, types_v, ones)
                type_correct.scatter_add_(0, types_v, correct_v.float())

                # ── Section accuracy ──────────────────────────
                if sec_head is not None and 'sec_types_target' in batch:
                    sec_types = batch['sec_types_target'].to(self.device)
                    sec_mask = sec_types != -1
                    if sec_mask.any():
                        sec_total += sec_mask.sum().item()
                        sec_correct_types += (sec_head['type'].argmax(-1)[sec_mask] == sec_types[sec_mask]).sum().item()

        results = {'loss': total_sum / max(1, total_tokens)}
        for i, name in enumerate(self._type_names):
            if type_total[i] > 0:
                results[f'acc/{name}'] = (type_correct[i] / type_total[i]).item()
        overall_total = type_total.sum().item()
        if overall_total > 0:
            results['acc/overall'] = (type_correct.sum() / overall_total).item()
        if sec_total > 0:
            results['acc/sec_types'] = sec_correct_types / sec_total

        return results

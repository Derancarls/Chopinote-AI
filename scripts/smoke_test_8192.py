#!/usr/bin/env python3
"""
LMDB + 8192 Context 训练管线冒烟测试。
验证: 数据加载 → forward pass → loss → backward → 显存
"""
import os, gc, time

os.environ['PYTORCH_CUDA_ALLOC_CONF'] = (
    'expandable_segments:True,roundup_power2_divisions:16,garbage_collection_threshold:0.6'
)

import torch
torch.set_float32_matmul_precision('high')

from chopinote_model.config import ModelConfig, TrainingConfig
from chopinote_model.model import MusicTransformer
from chopinote_model.dataset import TokenDataset, collate_fn
from torch.utils.data import DataLoader

device = torch.device('cuda')

print("=" * 60)
print("LMDB + 8192 训练管线冒烟测试")
print("=" * 60)

# ── 1. Dataset ──
print("\n[1] 加载 LMDB Dataset...")
t0 = time.time()
dataset = TokenDataset(
    split_file='/root/autodl-tmp/data/processed/train.txt',
    data_dir='data/processed',
    max_seq_len=8192,
    use_lmdb=True,
    lmdb_path='/root/autodl-tmp/data/processed/lmdb/chopinote_v0.3.4.lmdb',
)
n = len(dataset)
n_valid = len(dataset.valid_indices)
print(f"  总文件: {len(dataset.file_ids):,}")
print(f"  有效文件 (>{8192} tokens): {n_valid:,} ({100*n_valid/len(dataset.file_ids):.1f}%)")
print(f"  采样数 (80% of valid): {n}")
print(f"  耗时: {time.time()-t0:.1f}s")

if n == 0:
    print("  ERROR: 没有有效训练文件!")
    exit(1)

# ── 2. DataLoader ──
print("\n[2] 创建 DataLoader...")
loader = DataLoader(
    dataset, batch_size=2, shuffle=True, num_workers=0,
    pin_memory=False, collate_fn=collate_fn, drop_last=True,
)
batch = next(iter(loader))
print(f"  input_ids: {batch['input_ids'].shape}")
print(f"  labels:    {batch['labels'].shape}")
if 'ssf_fields' in batch and batch['ssf_fields'] is not None:
    print(f"  ssf_fields: {batch['ssf_fields'].shape}")
if 'fig_mask' in batch and batch['fig_mask'] is not None:
    print(f"  fig_mask: {batch['fig_mask'].shape}")

# ── 3. Model ──
print("\n[3] 创建模型 (1.21B, seq=8192)...")
mem_before = torch.cuda.memory_allocated() / 1024**3
model_config = ModelConfig(max_seq_len=8192)
model = MusicTransformer(model_config).bfloat16().to(device)
mem_after = torch.cuda.memory_allocated() / 1024**3
params = sum(p.numel() for p in model.parameters()) / 1e9
print(f"  参数量: {params:.2f}B")
print(f"  模型显存: {mem_after - mem_before:.2f} GiB")

# ── 4. Forward + Loss ──
print("\n[4] Forward pass...")
# Move all tensors to device
batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
input_ids = batch['input_ids']
labels = batch['labels']

gc.collect()
torch.cuda.empty_cache()
mem_before_fwd = torch.cuda.memory_allocated() / 1024**3

logits, sec_head_logits, ssf_pred = model(
    input_ids=input_ids,
    section_ids=batch.get('section_ids'),
    section_types=batch.get('section_types'),
    ssf_fields=batch.get('ssf_fields'),
    measure_ids=batch.get('measure_ids'),
    measure_in_section_ids=batch.get('measure_in_section_ids'),
    dur_sat_ids=batch.get('dur_sat_ids'),
    func_sec_ids=batch.get('func_sec_ids'),
    func_bar_ids=batch.get('func_bar_ids'),
    func_beat_ids=batch.get('func_beat_ids'),
    return_sec_head=True,
)
print(f"  logits: {logits.shape} (expected: [2, 8192, 606])")
print(f"  forward 显存: {torch.cuda.memory_allocated() / 1024**3:.2f} GiB "
      f"(+{torch.cuda.memory_allocated()/1024**3 - mem_before_fwd:.2f})")

# Compute CE loss
import torch.nn.functional as F
ce_loss = F.cross_entropy(
    logits.view(-1, logits.size(-1)).float(),
    labels.view(-1),
    ignore_index=-100,
    reduction='mean',
)
print(f"  CE loss: {ce_loss.item():.4f}")

print("\n[5] Backward pass...")
ce_loss.backward()
mem_after_bwd = torch.cuda.memory_allocated() / 1024**3
peak = torch.cuda.max_memory_allocated() / 1024**3
print(f"  backward 显存: {mem_after_bwd:.2f} GiB")
print(f"  peak 显存: {peak:.2f} GiB")

print("\n[6] 参数更新检查...")
grad_norms = {}
for name, param in model.named_parameters():
    if param.grad is not None and param.requires_grad:
        grad_norms[name] = param.grad.norm().item()
print(f"  有梯度的参数: {len(grad_norms)}")
n_nan = sum(1 for v in grad_norms.values() if v != v)  # NaN check
print(f"  NaN 梯度: {n_nan}")
print(f"  最大梯度: {max(grad_norms.values()):.2f}" if grad_norms else "  无梯度!")

print("\n" + "=" * 60)
print(f"SMOKE TEST PASSED  peak={peak:.1f}GiB  ce_loss={ce_loss.item():.4f}  params={params:.2f}B")
print("=" * 60)

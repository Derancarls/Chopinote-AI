"""CPU 端到端训练 support 回归测试（v0.4.5-fix2）。

背景：`scripts/train/run_curriculum_training.py` 之前无法在 CPU 上跑起来：

  1. `torch.cuda.mem_get_info(device)` 无条件调用 → CPU-only torch 上抛
     `ValueError: Expected a cuda device, but got: cpu`；
  2. `--output-dir` 默认是 AutoDL 专用路径 `/root/autodl-tmp/...`，在非
     AutoDL 机器上不可写 → Trainer 初始化 PermissionError；
  3. `_compute_weighted_loss` 的声部加权分支里 `seq_start` 是 (B,) 而
     `last_seen_pos` 是 (B, T)，B > 1 时广播失败（此前测试都在 B=1 下跑，
     没覆盖到）。

本文件锁定这三处修复，并检查新增的 `cpu-tiny` 规模档位。
"""

import pytest

torch = pytest.importorskip('torch')

from chopinote_dataset.tokenizer import REMITokenizer
from chopinote_model.config import ModelConfig, TrainingConfig
from chopinote_model.model import MusicTransformer
from chopinote_model.train import Trainer


def _cfg(**kw):
    base = dict(vocab_size=654, d_model=32, n_layers=2, n_heads=4, d_ff=64,
                max_seq_len=128, dropout=0.0)
    base.update(kw)
    return ModelConfig(**base)


@pytest.fixture(scope='module')
def tk():
    return REMITokenizer()


# ═══════════════════════════════════════════════════════════════════
#  1. cpu-tiny 规模档位
# ═══════════════════════════════════════════════════════════════════

def test_cpu_tiny_scale_preset():
    """cpu-tiny 档位应可实例化且参数规模适合 CPU 训练。"""
    from scripts.train.run_curriculum_training import _SCALES

    assert 'cpu-tiny' in _SCALES, '缺少 cpu-tiny 档位'
    kw = _SCALES['cpu-tiny']
    assert kw['d_model'] == 64 and kw['n_layers'] == 2

    cfg = ModelConfig(vocab_size=654, **kw)
    model = MusicTransformer(cfg)
    n_params = sum(p.numel() for p in model.parameters())
    # 约 0.15M 参数：8 核 CPU 上每步百毫秒级
    assert 100_000 < n_params < 500_000, f'cpu-tiny 参数量异常: {n_params}'


def test_cpu_tiny_max_seq_len_small():
    """cpu-tiny 的 max_seq_len 应明显小于 full，便于 CPU 快速迭代。"""
    from scripts.train.run_curriculum_training import _SCALES

    assert _SCALES['cpu-tiny']['max_seq_len'] <= 1024


# ═══════════════════════════════════════════════════════════════════
#  2. CPU 上不再调用会崩的 CUDA API
# ═══════════════════════════════════════════════════════════════════

def test_training_script_guards_mem_get_info():
    """run_curriculum_training.py 不得无条件调用 cuda.mem_get_info。"""
    from pathlib import Path

    src = (Path(__file__).resolve().parent.parent / 'scripts' / 'train' /
           'run_curriculum_training.py').read_text(encoding='utf-8')
    # 每处 mem_get_info 必须在 _cuda_available 保护下
    for i, line in enumerate(src.splitlines(), 1):
        if 'mem_get_info' in line and not line.strip().startswith('#'):
            window = '\n'.join(src.splitlines()[max(0, i - 8):i])
            assert 'if _cuda_available' in window or 'is_available()' in window, (
                f'line {i}: mem_get_info 没有 CUDA 可用性守卫')


def test_training_script_output_dir_portable():
    """默认输出目录不得是 AutoDL 专用路径。"""
    from pathlib import Path

    src = (Path(__file__).resolve().parent.parent / 'scripts' / 'train' /
           'run_curriculum_training.py').read_text(encoding='utf-8')
    assert "default='/root/autodl-tmp" not in src, \
        '默认 --output-dir 仍是 /root/autodl-tmp（非 AutoDL 机器不可写）'
    assert 'CHOPINOTE_CHECKPOINT_DIR' in src


# ═══════════════════════════════════════════════════════════════════
#  3. 声部加权 loss 在 B>1 下的广播
# ═══════════════════════════════════════════════════════════════════

def _make_trainer(tk, tmp_path, **cfg_kw):
    kw = dict(vocab_size=tk.vocab_size, use_voice_weighted_loss=True)
    kw.update(cfg_kw)
    cfg = _cfg(**kw)
    tc = TrainingConfig(
        compile=False, use_fp8=False, ema_beta=0.0,
        max_notes_per_position=0, frame_weight=1.0,
        position_token_loss_weight=1.0, repetition_penalty=1.0,
        z_loss_weight=0.0, output_dir=str(tmp_path))
    torch.manual_seed(0)
    model = MusicTransformer(cfg).eval()
    return Trainer(model, cfg, tc, torch.device('cpu'))


def test_voice_weighted_loss_handles_batch_gt_one(tk, tmp_path):
    """B=2 时声部加权分支不得广播失败。

    修复前：seq_start 是 (B,) 而 last_seen_pos 是 (B, T)，torch.where 里
    广播失败（B=2 时 T 与 B 维度冲突）。所有旧测试都在 B=1 下，未覆盖到。
    """
    import math

    tr = _make_trainer(tk, tmp_path)
    tr.model_config.voice_outer_weight = 1.5
    tr.model_config.voice_inner_weight = 1.0

    v0 = tk.encode_token('<Voice 0>')
    v3 = tk.encode_token('<Voice 3>')
    note = tk.encode_token('<Note_ON 0>')
    pos = tk.encode_token('<Position 0>')
    seq = [tk.bos_token_id, tk.bar_token_id, pos, v0, note]
    # 两条同形序列拼成 B=2 的 batch
    ids = torch.tensor([seq, seq])
    labels = torch.full_like(ids, -100)
    labels[:, 1:] = ids[:, 1:]
    seq_ids = torch.zeros_like(ids)

    logits = torch.randn(2, len(seq), tr.model_config.vocab_size)
    loss = tr._compute_weighted_loss(logits, labels, ids, '', seq_ids=seq_ids)
    assert math.isfinite(float(loss)), f'loss 非有限: {loss}'


def test_voice_weighted_loss_batch_two_distinct_voices(tk, tmp_path):
    """B=2、两行不同声部：外声部权重按各自序列独立计算，不得崩溃。"""
    import math

    tr = _make_trainer(tk, tmp_path)
    tr.model_config.voice_outer_weight = 2.0
    tr.model_config.voice_inner_weight = 1.0

    v0 = tk.encode_token('<Voice 0>')
    v3 = tk.encode_token('<Voice 3>')
    note = tk.encode_token('<Note_ON 0>')
    pos = tk.encode_token('<Position 0>')
    seq_a = [tk.bos_token_id, tk.bar_token_id, pos, v0, note]
    seq_b = [tk.bos_token_id, tk.bar_token_id, pos, v3, note]
    ids = torch.tensor([seq_a, seq_b])
    labels = torch.full_like(ids, -100)
    labels[:, 1:] = ids[:, 1:]
    seq_ids = torch.zeros_like(ids)

    logits = torch.randn(2, len(seq_a), tr.model_config.vocab_size)
    loss = tr._compute_weighted_loss(logits, labels, ids, '', seq_ids=seq_ids)
    assert math.isfinite(float(loss))

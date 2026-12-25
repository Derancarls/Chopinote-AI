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


# ═══════════════════════════════════════════════════════════════════
#  5. --train-override 的 eval_steps / save_steps 必须同步进 PhaseConfig
# ═══════════════════════════════════════════════════════════════════

def test_train_override_syncs_eval_save_steps_into_phases():
    """多阶段训练读 PhaseConfig 的 eval_steps/save_steps，不是 TrainingConfig。

    v0.4.5-fix9 之前：`--train-override '{"eval_steps": 100}'` 只改了
    TrainingConfig，而 `_train_multiphase` 传进 `_run_training_loop` 的是
    `phase.eval_steps`（默认 1000）—— 300 步训练里验证集 loss 一次都没打印。
    """
    from pathlib import Path

    src = (Path(__file__).resolve().parent.parent / 'scripts' / 'train' /
           'run_curriculum_training.py').read_text(encoding='utf-8')
    assert '_PHASE_INHERITED' in src, '缺少 PhaseConfig 同步覆盖逻辑'
    assert 'PhaseConfig 同步覆盖' in src, '缺少同步日志'
    # 三个键都要同步（max_eval_batches 也是 phase 级字段）
    for key in ('eval_steps', 'save_steps', 'max_eval_batches'):
        assert f"'{key}'" in src


def test_eval_steps_override_reaches_phase_config():
    """真实构造 phase 并验证覆盖后值确实变化。"""
    from chopinote_model.config import PhaseConfig

    ph = PhaseConfig(name='p', total_steps=10, data_split_file='x.txt')
    assert ph.eval_steps == 1000          # 默认值
    assert ph.save_steps == 1000

    # 模拟 run_curriculum_training.py 的同步逻辑
    override = {'eval_steps': 20, 'save_steps': 20}
    for k in ('eval_steps', 'save_steps', 'max_eval_batches'):
        if k in override:
            setattr(ph, k, override[k])
    assert ph.eval_steps == 20
    assert ph.save_steps == 20
    assert ph.max_eval_batches == 50       # 未被覆盖，保持默认


def test_val_eval_triggers_on_phase_eval_steps(tmp_path, caplog):
    """_run_training_loop 必须按传进来的 eval_steps 调 evaluate（端到端）。"""
    import logging

    import torch
    from torch.utils.data import DataLoader

    from chopinote_model.dataset import TokenDataset, collate_fn
    from chopinote_model.train import Trainer

    tk = REMITokenizer()
    # 造一个最小 token 文件（6 个小节，> max_seq_len）
    toks = [tk.bos_token_id]
    for bar in range(6):
        toks += [tk.bar_token_id, tk.encode_token('<Tonic C>'),
                 tk.encode_token('<TimeSig 4/4>')]
        for pos in range(0, 16, 4):
            toks += [tk.encode_token(f'<Position {pos}>'),
                     tk.encode_token('<Voice 0>'),
                     tk.encode_token('<Note_ON 0>'),
                     tk.encode_token('<Velocity 4>'),
                     tk.encode_token('<Duration 2>')]
    toks.append(tk.eos_token_id)

    tok_dir = tmp_path / 'toks'
    tok_dir.mkdir()
    path = tok_dir / 'a.tokens'
    import json
    path.write_text(json.dumps(toks), encoding='utf-8')
    split = tmp_path / 'split.txt'
    split.write_text('a.tokens\n', encoding='utf-8')

    cfg = ModelConfig(vocab_size=tk.vocab_size, d_model=32, n_layers=1,
                      n_heads=2, d_ff=64, max_seq_len=16, dropout=0.0)
    tc = TrainingConfig(compile=False, use_fp8=False, ema_beta=0.0,
                        output_dir=str(tmp_path / 'out'), batch_size=1,
                        grad_accum_steps=1, logging_steps=1,
                        save_steps=100, eval_steps=100)
    torch.manual_seed(0)
    model = MusicTransformer(cfg).eval()
    trainer = Trainer(model, cfg, tc, torch.device('cpu'))

    ds_tr = TokenDataset(str(split), str(tok_dir), 16, use_lmdb=False)
    ds_va = TokenDataset(str(split), str(tok_dir), 16, use_lmdb=False)
    tr_loader = DataLoader(ds_tr, batch_size=1, shuffle=False, num_workers=0,
                           collate_fn=collate_fn, drop_last=True)
    va_loader = DataLoader(ds_va, batch_size=1, shuffle=False, num_workers=0,
                           collate_fn=collate_fn, drop_last=False)

    seen = []
    real_eval = trainer.evaluate

    def _spy(loader, max_batches=0):
        seen.append(True)
        return real_eval(loader, 1)

    trainer.evaluate = _spy

    with caplog.at_level(logging.INFO):
        trainer._run_training_loop(
            tr_loader, total_steps=4, warmup_steps=1, lr=1e-4,
            eval_steps=2, save_steps=100, val_dataloader=va_loader)

    assert len(seen) >= 2, f'eval_steps=2 / 4 步应触发 2 次验证，实际 {len(seen)}'
    trainer._join_save_thread()

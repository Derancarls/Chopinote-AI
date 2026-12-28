"""训练侧实验基础设施回归测试（CPU torch）。

覆盖：
- 训练指标 JSONL：字段齐全、experiment_id/global_step/phase/timestamp、
  未启用模块记 not_applicable（不是 0）、validation 记录
- checkpoint 元数据：phase 进度、training_config、experiment_id、final.pt
- resume：已完成 phase 跳过，当前 phase 从断点继续（预算不翻倍）
- checkpoint 保留策略（keep-all / keep N；best/final 始终保留）
- NaN 梯度保护：连续跳过达到上限抛 RuntimeError 而不是死循环

torch 缺失时整文件跳过（CI contracts job 不跑本文件）。
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

torch = pytest.importorskip('torch')

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope='module')
def tk():
    from chopinote_dataset.tokenizer import REMITokenizer
    return REMITokenizer(grid_size=32, velocity_levels=8)


def _tiny_cfg(tk):
    from chopinote_model.config import ModelConfig
    return ModelConfig(
        vocab_size=tk.vocab_size, d_model=32, n_layers=2, n_heads=4,
        d_ff=64, max_seq_len=128, dropout=0.0,
        use_section_attention=False, use_ssf=False,
        use_ssf_reconstruction=False, use_voice_bias=False,
        use_voice_identity=False, use_figuration=False, use_cadence=False,
        use_dur_sat=False, use_func_section=False, use_func_bar=False,
        use_func_beat=False, use_voice_count=False,
        use_measure_in_section=False, use_voice_weighted_loss=False)


def _make_batch(vocab_size: int, b: int = 2, t: int = 8):
    ids = torch.randint(4, vocab_size, (b, t))
    return {
        'input_ids': ids,
        'labels': ids.clone(),
        'attention_mask': torch.ones_like(ids),
    }


def _make_trainer(tmp_path, tk, *, metrics_path=None, experiment_id='exp-t',
                  keep=2, batch=2, total_steps=4):
    from chopinote_model.config import TrainingConfig
    from chopinote_model.model import MusicTransformer
    from chopinote_model.train import Trainer

    cfg = _tiny_cfg(tk)
    model = MusicTransformer(cfg)
    tc = TrainingConfig(
        compile=False, use_fp8=False, ema_beta=0.0, batch_size=batch,
        gradient_checkpointing=False, warmup_steps=1, total_steps=total_steps,
        logging_steps=1, eval_steps=0, save_steps=0,
        output_dir=str(tmp_path / 'ckpt'), log_dir=str(tmp_path / 'logs'),
        metrics_jsonl_path=str(metrics_path) if metrics_path else None,
        experiment_id=experiment_id, checkpoint_keep_latest=keep,
    )
    return Trainer(model, cfg, tc, torch.device('cpu')), model


def _loader(vocab_size: int, n_batches: int = 4):
    from torch.utils.data import DataLoader

    class DS(torch.utils.data.Dataset):
        def __len__(self):
            return n_batches

        def __getitem__(self, i):
            return _make_batch(vocab_size, 2, 8)

    return DataLoader(DS(), batch_size=1, collate_fn=lambda b: b[0])


def test_train_metrics_jsonl_fields_and_unavailable_markers(tmp_path, tk):
    metrics = tmp_path / 'train_metrics.jsonl'
    trainer, _ = _make_trainer(tmp_path, tk, metrics_path=metrics,
                               experiment_id='exp-metrics')
    loader = _loader(tk.vocab_size)
    trainer._run_training_loop(loader, total_steps=2, warmup_steps=1,
                               lr=1e-3, eval_steps=0, save_steps=0)
    recs = [json.loads(l) for l in metrics.read_text().splitlines()]
    assert len(recs) == 2
    r = recs[0]
    assert r['experiment_id'] == 'exp-metrics'
    assert r['global_step'] == 1
    assert 'phase' in r and 'timestamp' in r
    assert r['record_type'] == 'train'
    m = r['metrics']
    for key in ('train_loss', 'token_loss', 'learning_rate', 'grad_norm',
                'throughput_tokens_per_sec', 'step_time_sec',
                'gpu_memory_allocated_mb', 'gpu_memory_reserved_mb',
                'effective_batch_size', 'z_loss'):
        assert key in m, key
    # 未启用的辅助 loss 必须标 not_applicable，而不是 0
    for key in ('section_loss', 'key_loss', 'ssf_reconstruction_loss',
                'mtp_loss', 'cadence_contrastive_loss'):
        assert m[key] == 'not_applicable', (key, m[key])
    # train_loss / token_loss 是真实数值
    assert isinstance(m['train_loss'], float)
    assert isinstance(m['token_loss'], float)


def test_validation_records_written(tmp_path, tk):
    metrics = tmp_path / 'train_metrics.jsonl'
    trainer, _ = _make_trainer(tmp_path, tk, metrics_path=metrics,
                               experiment_id='exp-val')
    loader = _loader(tk.vocab_size)

    class _Val:
        def __iter__(self):
            yield _make_batch(tk.vocab_size, 2, 8)

        def __len__(self):
            return 1

    trainer._run_training_loop(loader, total_steps=2, warmup_steps=1,
                               lr=1e-3, eval_steps=1, save_steps=0,
                               val_dataloader=_Val())
    recs = [json.loads(l) for l in metrics.read_text().splitlines()]
    vals = [r for r in recs if r['record_type'] == 'validation']
    assert vals
    assert 'validation_loss' in vals[0]['metrics']
    assert isinstance(vals[0]['metrics']['validation_loss'], float)


def test_checkpoint_metadata_and_final(tmp_path, tk):
    trainer, _ = _make_trainer(tmp_path, tk, experiment_id='exp-ckpt')
    loader = _loader(tk.vocab_size)
    trainer._run_training_loop(loader, total_steps=2, warmup_steps=1,
                               lr=1e-3, eval_steps=0, save_steps=0)
    ckpt_dir = tmp_path / 'ckpt'
    assert (ckpt_dir / 'final.pt').is_file()
    assert (ckpt_dir / 'best.pt').is_file()
    ck = torch.load(str(ckpt_dir / 'final.pt'), map_location='cpu',
                    weights_only=False)
    assert ck['step'] == 2
    assert ck['experiment_id'] == 'exp-ckpt'
    assert 'training_config' in ck and ck['training_config']
    assert 'phase_local_step' in ck
    assert 'completed_phases' in ck
    assert 'rng_state' in ck


def test_checkpoint_keep_policy(tmp_path, tk):
    trainer, _ = _make_trainer(tmp_path, tk, keep=2)
    trainer.global_step = 1
    for step in (1, 2, 3, 4):
        trainer.global_step = step
        trainer.save_checkpoint(1.0)
        trainer._join_save_thread()
    ckpt_dir = tmp_path / 'ckpt'
    steps = sorted(p.name for p in ckpt_dir.glob('step_*.pt'))
    assert steps == ['step_3.pt', 'step_4.pt']


def test_checkpoint_keep_all(tmp_path, tk):
    trainer, _ = _make_trainer(tmp_path, tk, keep=-1)
    for step in (1, 2, 3):
        trainer.global_step = step
        trainer.save_checkpoint(1.0)
        trainer._join_save_thread()
    ckpt_dir = tmp_path / 'ckpt'
    steps = sorted(p.name for p in ckpt_dir.glob('step_*.pt'))
    assert steps == ['step_1.pt', 'step_2.pt', 'step_3.pt']


def test_resume_skips_completed_phases(tmp_path, tk):
    from chopinote_model.config import PhaseConfig
    from chopinote_model.train import Trainer
    from chopinote_model.model import MusicTransformer

    cfg = _tiny_cfg(tk)
    split = tmp_path / 'split.txt'
    split.write_text('x\n')
    model = MusicTransformer(cfg)
    from chopinote_model.config import TrainingConfig
    tc = TrainingConfig(
        compile=False, use_fp8=False, ema_beta=0.0, batch_size=2,
        gradient_checkpointing=False, warmup_steps=1,
        output_dir=str(tmp_path / 'ckpt'), log_dir=str(tmp_path / 'logs'),
        experiment_id='exp-resume')
    trainer = Trainer(model, cfg, tc, torch.device('cpu'))
    # 手工写一个 checkpoint：pretrain 已完成、finetune 进度 3/5
    trainer.global_step = 8
    trainer._current_phase_name = 'finetune'
    trainer._current_phase_local_step = 3
    trainer._completed_phases = ['pretrain']
    trainer.save_checkpoint(1.0)
    trainer._join_save_thread()
    ckpt = tmp_path / 'ckpt' / 'step_8.pt'
    assert ckpt.is_file()

    # 新 trainer 加载后检查 phase 进度
    model2 = MusicTransformer(cfg)
    tc2 = TrainingConfig(
        compile=False, use_fp8=False, ema_beta=0.0, batch_size=2,
        gradient_checkpointing=False, warmup_steps=1,
        output_dir=str(tmp_path / 'ckpt2'), log_dir=str(tmp_path / 'logs2'))
    t2 = Trainer(model2, cfg, tc2, torch.device('cpu'))
    t2.load_checkpoint(str(ckpt))
    assert t2.global_step == 8
    assert t2._resume_phase_name == 'finetune'
    assert t2._resume_phase_local_step == 3
    assert t2._completed_phases == ['pretrain']


def test_nan_gradient_guard_raises(tmp_path, tk, monkeypatch):
    """连续 NaN 梯度不能无限 continue；达到上限必须抛错。"""
    import chopinote_model.train as train_mod

    trainer, _ = _make_trainer(tmp_path, tk)
    # 20 次连续 NaN 才会触发上限；batch 数要足够多，否则先撞上
    # DataLoader 耗尽（那是另一个错误路径）
    loader = _loader(tk.vocab_size, n_batches=30)

    real_clip = train_mod.nn.utils.clip_grad_norm_

    def _nan_clip(params, max_norm):
        real_clip(params, max_norm)
        return float('nan')

    monkeypatch.setattr(train_mod.nn.utils, 'clip_grad_norm_', _nan_clip)
    with pytest.raises(RuntimeError, match='NaN/Inf'):
        trainer._run_training_loop(loader, total_steps=2, warmup_steps=1,
                                   lr=1e-3, eval_steps=0, save_steps=0)

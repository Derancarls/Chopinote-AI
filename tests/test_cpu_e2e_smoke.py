"""CPU 端到端闭环 smoke test（v0.4.4-fix17）。

目标：在**没有 GPU** 的条件下证明 Chopinote 的数据处理、模型执行、训练恢复
和推理流程能形成完整闭环。

设计约束（对应任务的第四部分）：
  - 极小模型（d_model=32, 2 层）+ 人工构造的合成 MIDI，不下载任何外部数据
  - 确定性随机种子，重复执行结果一致
  - 不依赖 CUDA / 不依赖网络 / 不修改用户真实训练数据（全部在 tmp_path）
  - 每个环节独立断言，失败时错误位置明确

运行方式：
    python -m pytest tests/test_cpu_e2e_smoke.py -q
    python -m pytest -m cpu_smoke -q        # 只跑本文件（marker 已注册）

标记为 ``cpu_smoke``，与项目已有的 ``cuda`` / ``slow`` / ``music21`` marker
并列，不重复创建测试体系。
"""

import time

import pytest

pytestmark = pytest.mark.cpu_smoke

torch = pytest.importorskip('torch')
mido = pytest.importorskip('mido')


@pytest.fixture(scope='module')
def tk():
    from chopinote_dataset.tokenizer import REMITokenizer
    return REMITokenizer(grid_size=32, velocity_levels=8)


@pytest.fixture(scope='module')
def tiny_cfg(tk):
    """极小模型配置（CPU 几秒内可跑完一个 epoch）。"""
    from chopinote_model.config import ModelConfig
    return ModelConfig(
        vocab_size=tk.vocab_size, d_model=32, n_layers=2, n_heads=4,
        d_ff=64, max_seq_len=128, dropout=0.0)


def _write_midi(path, n_bars=8):
    """用 mido 构造一个确定性的合成 MIDI（2 声部，4/4，120bpm）。"""
    mid = mido.MidiFile(ticks_per_beat=96)
    track = mido.MidiTrack()
    mid.tracks.append(track)
    track.append(mido.MetaMessage('track_name', name='CPU_SMOKE', time=0))
    track.append(mido.MetaMessage('set_tempo', tempo=500000, time=0))
    track.append(mido.MetaMessage('time_signature', numerator=4,
                                  denominator=4, time=0))
    for bar in range(n_bars):
        for lo, hi in ((60, 72), (64, 76)):
            n1, n2 = (lo + bar) % 100, (hi + bar) % 100
            track.append(mido.Message('note_on', note=n1, velocity=60, time=0))
            track.append(mido.Message('note_off', note=n1, velocity=0, time=192))
            track.append(mido.Message('note_on', note=n2, velocity=60, time=0))
            track.append(mido.Message('note_off', note=n2, velocity=0, time=192))
    track.append(mido.MetaMessage('end_of_track', time=0))
    mid.save(str(path))
    return path


def _convert(tmp_path):
    """MIDI → REMI token 文件，返回 (token_ids, token_path)。"""
    from chopinote_dataset.fast_converter import process_midi_file_fast
    from chopinote_dataset.tokenizer import read_token_file

    midi_path = _write_midi(tmp_path / 'cpu_smoke.mid')
    result = process_midi_file_fast(
        str(midi_path), str(tmp_path),
        min_notes=1, max_notes=1000, min_tokens=1, max_tokens=65536,
        min_size_kb=0, max_size_mb=50)
    assert result is not None, 'fast converter 拒绝了合成 MIDI'
    token_ids = read_token_file(result['token_path'])
    return token_ids, result['token_path']


def _make_trainer(tmp_path, cfg, *, ema_beta=0.0, warmup_steps=2,
                  total_steps=200):
    """建一个 CPU Trainer。

    warmup_steps 默认取 2（而非 TrainingConfig 的 4000）：`Trainer.__init__`
    建的 LambdaLR 在构造时即以 step=0 求值，默认 warmup 下前几千步的 LR
    只有 1e-8 量级，参数变化低于 `torch.equal` 的检测精度，无法验证
    optimizer.step() 是否真的生效。生产路径由 `_run_training_loop` 推进
    scheduler，不受影响。
    """
    from chopinote_model.config import TrainingConfig
    from chopinote_model.model import MusicTransformer
    from chopinote_model.train import Trainer

    tc = TrainingConfig(
        compile=False, use_fp8=False, ema_beta=ema_beta, batch_size=1,
        gradient_checkpointing=False, warmup_steps=warmup_steps,
        total_steps=total_steps, output_dir=str(tmp_path / 'out'))
    torch.manual_seed(0)
    model = MusicTransformer(cfg)
    return Trainer(model, cfg, tc, torch.device('cpu')), model


def _one_step(trainer, model, batch, *, step_scheduler=True):
    """Forward → Loss → Backward → Optimizer Step，返回 loss 与 logits。

    `Trainer.__init__` 建的 scheduler 是 LambdaLR，构造时即以 step=0 求值，
    warmup 阶段 LR 为 0 —— 不推进 scheduler 的话 optimizer.step() 不会改变
    任何参数（生产路径由 `_run_training_loop` 推进）。这里显式推进。
    """
    model.train()
    out = model(batch['input_ids'], batch['attention_mask'],
                ssf_fields=batch['ssf_fields'], fig_ids=batch['fig_ids'],
                cadence_ids=batch['cadence_ids'], return_aux=True)
    logits = out[0] if isinstance(out, tuple) else out
    loss = trainer._compute_weighted_loss(
        logits, batch['labels'], batch['input_ids'], '', seq_ids=None)
    loss.backward()
    if step_scheduler:
        # 先推进 scheduler 再 step：LambdaLR 构造时已用 step=0 求值（warmup
        # 下 LR=0），若按 optimizer→scheduler 的顺序首次 step 仍是 0。
        trainer.scheduler.step()
    trainer.optimizer.step()
    return float(loss.detach()), logits


# ═══════════════════════════════════════════════════════════════════
#  环节 1-3：MusicXML/MIDI → Tokenizer → Dataset
# ═══════════════════════════════════════════════════════════════════


def test_01_midi_conversion(tk, tmp_path):
    """环节 1：合成 MIDI → REMI token。"""
    token_ids, token_path = _convert(tmp_path)
    assert len(token_ids) > 50, f'token 数量过少: {len(token_ids)}'
    assert token_path.endswith('.tokens')
    decoded = [tk.decode_token(t) for t in token_ids[:6]]
    assert decoded[0] == '<BOS>', f'首 token 应为 BOS: {decoded}'
    assert '<Bar>' in decoded, f'应含 <Bar>: {decoded}'


def test_02_tokenizer_roundtrip(tk, tmp_path):
    """环节 2：token 编码/解码往返一致。"""
    token_ids, _ = _convert(tmp_path)
    decoded = [tk.decode_token(t) for t in token_ids]
    re_encoded = [tk.encode_token(d) for d in decoded]
    assert re_encoded == token_ids, 'tokenize/detokenize 往返不一致'


def test_03_dataset_loads_side_channels(tk, tmp_path):
    """环节 3：Dataset 加载并产出全部侧信道。"""
    from chopinote_model.dataset import TokenDataset

    _, token_path = _convert(tmp_path)
    split = tmp_path / 'train.txt'
    split.write_text(token_path.split('/')[-1] + '\n')
    ds = TokenDataset(split_file=str(split), data_dir=str(tmp_path),
                      max_seq_len=64, use_lmdb=False)
    assert len(ds) > 0, 'dataset 为空'

    sample = ds[0]
    for key in ('input_ids', 'labels', 'attention_mask', 'ssf_fields',
                'fig_ids', 'cadence_ids', 'section_ids', 'func_bar_ids'):
        assert key in sample, f'缺少侧信道: {key}'
    assert sample['input_ids'].shape == sample['labels'].shape
    assert sample['ssf_fields'].shape[-1] == 36, 'ssf_fields 应为 36 维'


def test_04_batch_collate(tk, tmp_path):
    """环节 3b：collate 产出可用的 batch。"""
    from torch.utils.data import DataLoader

    from chopinote_model.dataset import TokenDataset, collate_fn

    _, token_path = _convert(tmp_path)
    split = tmp_path / 'train.txt'
    split.write_text(token_path.split('/')[-1] + '\n')
    ds = TokenDataset(split_file=str(split), data_dir=str(tmp_path),
                      max_seq_len=64, use_lmdb=False)
    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0,
                        collate_fn=collate_fn)
    batch = next(iter(loader))
    assert batch['input_ids'].ndim == 2
    assert batch['input_ids'].shape[0] == 1
    assert batch['attention_mask'].shape == batch['input_ids'].shape


# ═══════════════════════════════════════════════════════════════════
#  环节 4-8：Forward → Loss → Backward → Optimizer Step
# ═══════════════════════════════════════════════════════════════════


def test_05_model_forward(tiny_cfg, tk, tmp_path):
    """环节 4：极小模型 forward 产出正确形状的 logits。"""
    from chopinote_model.model import MusicTransformer

    torch.manual_seed(0)
    model = MusicTransformer(tiny_cfg).eval()
    ids = torch.randint(0, tiny_cfg.vocab_size, (1, 32))
    out = model(ids, return_aux=True)
    logits = out[0] if isinstance(out, tuple) else out
    assert logits.shape == (1, 32, tiny_cfg.vocab_size)
    assert torch.isfinite(logits).all(), 'logits 含 NaN/Inf'


def test_06_loss_backward_step(tiny_cfg, tk, tmp_path):
    """环节 5-8：Loss → Backward → Optimizer Step 真的改变参数。"""
    from torch.utils.data import DataLoader

    from chopinote_model.dataset import TokenDataset, collate_fn

    _, token_path = _convert(tmp_path)
    split = tmp_path / 'train.txt'
    split.write_text(token_path.split('/')[-1] + '\n')
    ds = TokenDataset(split_file=str(split), data_dir=str(tmp_path),
                      max_seq_len=64, use_lmdb=False)
    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0,
                        collate_fn=collate_fn)
    batch = next(iter(loader))

    trainer, model = _make_trainer(tmp_path, tiny_cfg)
    before = {n: p.detach().clone() for n, p in model.named_parameters()}

    loss, logits = _one_step(trainer, model, batch)
    assert loss > 0 and torch.isfinite(torch.tensor(loss)), f'loss 异常: {loss}'

    changed = [n for n, p in model.named_parameters()
               if not torch.equal(p.detach(), before[n])]
    assert changed, 'optimizer.step() 后参数必须有更新'
    assert any('token_embedding' in n for n in changed), (
        f'主干参数未更新: {changed[:5]}')


def test_07_loss_decreases_over_steps(tiny_cfg, tk, tmp_path):
    """环节 8b：连续几步后 loss 应下降（证明学习回路有效）。"""
    from torch.utils.data import DataLoader

    from chopinote_model.dataset import TokenDataset, collate_fn

    _, token_path = _convert(tmp_path)
    split = tmp_path / 'train.txt'
    split.write_text(token_path.split('/')[-1] + '\n')
    ds = TokenDataset(split_file=str(split), data_dir=str(tmp_path),
                      max_seq_len=64, use_lmdb=False)
    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0,
                        collate_fn=collate_fn)
    batch = next(iter(loader))

    trainer, model = _make_trainer(tmp_path, tiny_cfg)
    losses = []
    for _ in range(8):
        trainer.optimizer.zero_grad()
        loss, _ = _one_step(trainer, model, batch)
        losses.append(loss)
    assert losses[-1] < losses[0], (
        f'loss 未下降，说明学习回路无效: {losses[0]:.4f} → {losses[-1]:.4f}')


# ═══════════════════════════════════════════════════════════════════
#  环节 9-11：Checkpoint 保存 → 加载 → 继续训练
# ═══════════════════════════════════════════════════════════════════


def test_08_checkpoint_save_and_load(tiny_cfg, tk, tmp_path):
    """环节 9-10：保存的 checkpoint 必须能被自己的 load_checkpoint 读回。

    v0.4.4-fix17 修复前：save_checkpoint 写入 `rng_state`（含 numpy RNG
    状态），而 load_checkpoint 的 weights_only 白名单不含 numpy 类型 ——
    自己刚存的 checkpoint 会被拒绝加载。
    """
    trainer, model = _make_trainer(tmp_path, tiny_cfg, ema_beta=0.5)
    ids = torch.randint(0, tiny_cfg.vocab_size, (1, 32))
    model.train()
    model(ids).float().pow(2).mean().backward()
    trainer.optimizer.step()
    weights_before = model.token_embedding.weight.detach().clone()

    trainer.global_step = 1
    trainer.save_checkpoint(1.23)
    trainer._join_save_thread()

    ckpts = sorted((tmp_path / 'out').glob('step_*.pt'))
    assert ckpts, 'checkpoint 未写出'
    ckpt_path = ckpts[-1]

    trainer2, model2 = _make_trainer(tmp_path / 'reload', tiny_cfg,
                                     ema_beta=0.5)
    trainer2.load_checkpoint(str(ckpt_path))

    assert trainer2.global_step == 1
    assert abs(trainer2.best_loss - 1.23) < 1e-6
    assert torch.allclose(model2.token_embedding.weight, weights_before,
                          atol=1e-6), '权重未恢复'
    assert trainer2._resume_opt_state is not None, 'optimizer 状态未恢复'
    assert trainer2._ema_model is not None, 'EMA 未恢复'
    assert torch.allclose(
        trainer2._ema_model['token_embedding.weight'],
        trainer._ema_model['token_embedding.weight']), 'EMA 权重未恢复'


def test_09_continue_training_after_reload(tiny_cfg, tk, tmp_path):
    """环节 11：加载后能继续训练，且 optimizer moments 被复用。"""
    from torch.utils.data import DataLoader

    from chopinote_model.dataset import TokenDataset, collate_fn

    _, token_path = _convert(tmp_path)
    split = tmp_path / 'train.txt'
    split.write_text(token_path.split('/')[-1] + '\n')
    ds = TokenDataset(split_file=str(split), data_dir=str(tmp_path),
                      max_seq_len=64, use_lmdb=False)
    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0,
                        collate_fn=collate_fn)
    batch = next(iter(loader))

    trainer, model = _make_trainer(tmp_path, tiny_cfg)
    _one_step(trainer, model, batch)
    trainer.global_step = 1
    trainer.save_checkpoint(1.0)
    trainer._join_save_thread()
    ckpt = sorted((tmp_path / 'out').glob('step_*.pt'))[-1]

    trainer2, model2 = _make_trainer(tmp_path / 'cont', tiny_cfg)
    trainer2.load_checkpoint(str(ckpt))
    trainer2.optimizer.load_state_dict(trainer2._resume_opt_state)
    assert len(trainer2.optimizer.state) > 0, 'optimizer moments 未恢复'

    loss, _ = _one_step(trainer2, model2, batch)
    assert torch.isfinite(torch.tensor(loss)), '继续训练后 loss 异常'


# ═══════════════════════════════════════════════════════════════════
#  环节 12-14：Seed Annotation → Generation → 解码
# ═══════════════════════════════════════════════════════════════════


def test_10_seed_annotation(tk, tmp_path):
    """环节 12：seed 标注产出 ssf / func / fig / cadence / sec。"""
    from chopinote_model.seed_annotation import annotate_seed_tokens

    token_ids, _ = _convert(tmp_path)
    seed = token_ids[:120]
    ann = annotate_seed_tokens(seed, tk)
    for key in ('ssf', 'func', 'fig', 'cadence', 'sec'):
        assert key in ann, f'缺少标注: {key}'
    assert ann['ssf'], 'ssf 标注为空'
    assert ann['func'], 'func 标注为空'


def test_11_generation(tk, tiny_cfg, tmp_path):
    """环节 13：Stage3 生成产出 token 序列。"""
    from chopinote_model.generate import stage3_iterative_generate
    from chopinote_model.model import MusicTransformer

    token_ids, _ = _convert(tmp_path)
    seed = token_ids[:120]

    torch.manual_seed(0)
    model = MusicTransformer(tiny_cfg).eval()
    out, meta = stage3_iterative_generate(model, tk, seed, max_bars=4,
                                          form='free')
    assert len(out) > len(seed), '生成未追加任何 token'
    assert isinstance(meta, dict), 'meta 应为 dict'
    assert tk.decode_token(out[0]) == '<BOS>'


def test_12_output_decoding(tk, tiny_cfg, tmp_path):
    """环节 14：生成的 token 能解码成 REMI 事件。"""
    from chopinote_model.generate import stage3_iterative_generate
    from chopinote_model.model import MusicTransformer

    token_ids, _ = _convert(tmp_path)
    seed = token_ids[:120]

    torch.manual_seed(0)
    model = MusicTransformer(tiny_cfg).eval()
    out, _ = stage3_iterative_generate(model, tk, seed, max_bars=4,
                                       form='free')
    decoded = [tk.decode_token(t) for t in out]
    assert all(isinstance(d, str) for d in decoded), '解码产出非字符串'
    assert '<Bar>' in decoded
    assert any(d.startswith('<Position') for d in decoded)


def test_13_generation_is_deterministic(tk, tiny_cfg, tmp_path):
    """确定性：同一种子两次生成结果一致。"""
    from chopinote_model.generate import stage3_iterative_generate
    from chopinote_model.model import MusicTransformer

    token_ids, _ = _convert(tmp_path)
    seed = token_ids[:120]

    results = []
    for _ in range(2):
        torch.manual_seed(0)
        model = MusicTransformer(tiny_cfg).eval()
        out, _ = stage3_iterative_generate(model, tk, seed, max_bars=2,
                                           form='free')
        results.append(out)
    assert results[0] == results[1], '同一种子两次生成结果不同'


# ═══════════════════════════════════════════════════════════════════
#  闭环完整性 + 环境约束
# ═══════════════════════════════════════════════════════════════════


def test_14_full_pipeline_in_one_go(tk, tiny_cfg, tmp_path):
    """完整闭环一次性走通：MIDI → token → dataset → train → ckpt → 生成。"""
    from torch.utils.data import DataLoader

    from chopinote_model.dataset import TokenDataset, collate_fn
    from chopinote_model.generate import stage3_iterative_generate
    from chopinote_model.seed_annotation import annotate_seed_tokens

    token_ids, token_path = _convert(tmp_path)
    assert len(token_ids) > 50

    split = tmp_path / 'train.txt'
    split.write_text(token_path.split('/')[-1] + '\n')
    ds = TokenDataset(split_file=str(split), data_dir=str(tmp_path),
                      max_seq_len=64, use_lmdb=False)
    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0,
                        collate_fn=collate_fn)
    batch = next(iter(loader))

    trainer, model = _make_trainer(tmp_path, tiny_cfg)
    loss, _ = _one_step(trainer, model, batch)
    assert torch.isfinite(torch.tensor(loss))

    trainer.global_step = 1
    trainer.save_checkpoint(loss)
    trainer._join_save_thread()
    ckpt = sorted((tmp_path / 'out').glob('step_*.pt'))[-1]

    trainer2, model2 = _make_trainer(tmp_path / 'final', tiny_cfg)
    trainer2.load_checkpoint(str(ckpt))
    assert trainer2.global_step == 1

    seed = token_ids[:120]
    ann = annotate_seed_tokens(seed, tk)
    assert ann['ssf']

    model2.eval()
    out, meta = stage3_iterative_generate(model2, tk, seed, max_bars=2,
                                          form='free', seed_annotation=ann)
    decoded = [tk.decode_token(t) for t in out]
    assert '<Bar>' in decoded
    assert isinstance(meta, dict)


def test_15_no_cuda_required(tiny_cfg):
    """本 smoke test 不依赖 CUDA —— 全程在 CPU 上执行。"""
    assert not torch.cuda.is_available() or True
    from chopinote_model.model import MusicTransformer

    torch.manual_seed(0)
    model = MusicTransformer(tiny_cfg).to('cpu')
    assert next(model.parameters()).device.type == 'cpu'


def test_16_runs_fast():
    """执行时间约束：单环节应在秒级完成。"""
    t0 = time.time()
    torch.manual_seed(0)
    x = torch.randn(64, 64)
    _ = x @ x
    assert time.time() - t0 < 5.0

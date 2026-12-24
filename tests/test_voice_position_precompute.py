"""v0.4.2-fix25 — voice_ids / position_ids 预计算（消除 GPU-CPU 同步）。

## 问题

模型 forward 在没收到 `voice_ids` / `position_ids` 时会自建，实现是
Python 双层循环 + `input_ids[b, t].item()`：

```python
for b in range(B):
    for t in range(T):
        tid = input_ids[b, t].item()      # GPU → CPU 同步
```

训练时 `input_ids` 已在 GPU，batch=8 × seq=4096 约 3.3 万次同步，每次都要
等 GPU 队列排空。对 1.21B 模型的训练吞吐是明显损失。

## 修复

`collate_fn` 在 CPU 阶段一次性预计算（`build_voice_position_ids`），随
batch 送进模型；模型看到非 None 就跳过自建。
"""

import pytest

torch = pytest.importorskip('torch')


@pytest.fixture(scope="module")
def tk():
    from chopinote_dataset.tokenizer import REMITokenizer
    return REMITokenizer()


def _seq(tk):
    toks = [tk.bos_token_id, tk.bar_token_id,
            tk.encode_token('<Tonic C>'), tk.encode_token('<TimeSig 4/4>')]
    for pos in (0, 4, 8):
        for v in (0, 3):
            toks += [tk.encode_token(f'<Position {pos}>'),
                     tk.encode_token(f'<Voice {v}>'),
                     tk.encode_token('<Note_ON 0>'),
                     tk.encode_token('<Velocity 4>'),
                     tk.encode_token('<Duration 4>')]
    return toks


def test_precompute_matches_model_builders(tk):
    """预计算结果必须与模型自建逐位一致。

    这是最关键的验收：预计算只是为了省同步，语义不能有任何偏差。
    """
    from chopinote_model.config import ModelConfig
    from chopinote_model.dataset import build_voice_position_ids
    from chopinote_model.model import MusicTransformer

    ids = torch.tensor([_seq(tk)])
    v, p = build_voice_position_ids(ids, tk)

    cfg = ModelConfig(vocab_size=654, d_model=32, n_layers=1, n_heads=2,
                      d_ff=64, max_seq_len=512, dropout=0.0)
    m = MusicTransformer(cfg)

    assert torch.equal(v, m._build_voice_ids(ids)), 'voice_ids 与模型自建不一致'
    assert torch.equal(p, m._build_position_ids(ids)), 'position_ids 与模型自建不一致'


def test_voice_resets_at_structural_tokens(tk):
    """voice_ids 必须在 BOS/Bar 等结构性 token 处归零。"""
    from chopinote_model.dataset import build_voice_position_ids

    ids = torch.tensor([_seq(tk)])
    v, _ = build_voice_position_ids(ids, tk)
    bar_tid = tk.bar_token_id
    bos_tid = tk.bos_token_id

    for i, tid in enumerate(ids[0].tolist()):
        if tid in (bar_tid, bos_tid):
            assert v[0, i].item() == 0, f'位置 {i} 是结构性 token，voice 应为 0'


def test_position_resets_at_structural_tokens(tk):
    """position_ids 必须在结构性 token 处归零。"""
    from chopinote_model.dataset import build_voice_position_ids

    ids = torch.tensor([_seq(tk)])
    _, p = build_voice_position_ids(ids, tk)
    bar_tid = tk.bar_token_id

    for i, tid in enumerate(ids[0].tolist()):
        if tid == bar_tid:
            assert p[0, i].item() == 0


def test_batch_dimension_supported(tk):
    """必须支持 batch > 1。"""
    from chopinote_model.dataset import build_voice_position_ids

    s = _seq(tk)
    ids = torch.tensor([s, s])
    v, p = build_voice_position_ids(ids, tk)
    assert v.shape == (2, len(s))
    assert p.shape == (2, len(s))
    assert torch.equal(v[0], v[1]), '相同输入应得到相同结果'


def test_collate_emits_precomputed_fields(tk):
    """collate_fn 必须产出 voice_ids / position_ids。"""
    from chopinote_model.dataset import collate_fn

    toks = _seq(tk)
    batch = [{'input_ids': torch.tensor(toks),
              'labels': torch.tensor(toks),
              'attention_mask': torch.ones(len(toks), dtype=torch.long)}]
    out = collate_fn(batch)
    assert 'voice_ids' in out, 'collate 未产出 voice_ids'
    assert 'position_ids' in out, 'collate 未产出 position_ids'
    assert out['voice_ids'].shape == out['input_ids'].shape


def test_train_passes_precomputed_channels():
    """train.py 必须把预计算通道传给模型。"""
    from pathlib import Path

    src = (Path(__file__).resolve().parent.parent
           / 'chopinote_model' / 'train.py').read_text(encoding='utf-8')
    assert "model_kwargs['voice_ids']" in src, '训练未传 voice_ids'
    assert "model_kwargs['position_ids']" in src, '训练未传 position_ids'
    # 两个训练循环都要传
    assert src.count("model_kwargs['voice_ids']") >= 2, (
        '应有两个训练循环，都要传 voice_ids')

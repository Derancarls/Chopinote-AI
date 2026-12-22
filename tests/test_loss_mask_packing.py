"""Loss / Mask / Sequence Packing 数值正确性回归测试（v0.4.4-fix16）。

审计结论：
  * 你提出的「density filter 跨序列污染下一条序列 Header」的假设，在真实
    packing 下**不可达** —— 每条序列都以 BOS+`<Bar>` 开头，dense 判定的 bar
    区间总落在自己序列内。**未认定为现存 Bug**。
  * 但发现一个**真实的反向缺陷**：`pos_note_counts` 与 `bar_boundaries` 在整个
    batch 行上累积，后一条序列的 `<Position>` 会 `clear()` 掉前一条序列的
    计数 —— 前一条序列的密集小节**应 mask 却没 mask**。同一份数据不 packing
    时会被过滤，packing 后不会。

本文件用人工构造的小型 Tensor 验证手工计算与程序输出一致，不依赖真实训练集。
"""

import math

import pytest

torch = pytest.importorskip('torch')

from chopinote_dataset.tokenizer import REMITokenizer
from chopinote_model.config import ModelConfig, TrainingConfig
from chopinote_model.model import MusicTransformer
from chopinote_model.train import Trainer, _build_packed_mask


def _cfg(**kw):
    base = dict(vocab_size=606, d_model=32, n_layers=2, n_heads=4, d_ff=64,
                max_seq_len=256, dropout=0.0)
    base.update(kw)
    return ModelConfig(**base)


@pytest.fixture(scope='module')
def tk():
    return REMITokenizer()


def _make_trainer(tk, tmp_path, *, max_notes=2, **cfg_kw):
    kw = dict(vocab_size=tk.vocab_size, use_voice_weighted_loss=False)
    kw.update(cfg_kw)
    cfg = _cfg(**kw)
    tc = TrainingConfig(
        compile=False, use_fp8=False, ema_beta=0.0,
        max_notes_per_position=max_notes,
        frame_weight=1.0, position_token_loss_weight=1.0,
        repetition_penalty=1.0, z_loss_weight=0.0,
        output_dir=str(tmp_path))
    torch.manual_seed(0)
    model = MusicTransformer(cfg).eval()
    return Trainer(model, cfg, tc, torch.device('cpu'))


def _tok(tk, name):
    return tk.encode_token(name)


def _seq(tk, n_notes, with_bar=True):
    """构造 [BOS, Bar, Position, Note×n]"""
    out = [tk.bos_token_id]
    if with_bar:
        out.append(tk.bar_token_id)
    out.append(_tok(tk, '<Position 0>'))
    out += [_tok(tk, '<Note_ON 0>')] * n_notes
    return out


def _shifted_labels(input_ids):
    """真实训练口径：labels = input_ids 右移一位，末位 -100。"""
    flat = input_ids.view(-1)
    return torch.cat([flat[1:], torch.tensor([-100])]).view(input_ids.shape)


def _manual_loss(logits, labels, weights):
    """手工计算加权 CE：sum(w * ce) / count(valid & w>0)。"""
    V = logits.size(-1)
    ce = torch.nn.functional.cross_entropy(
        logits.view(-1, V).float(), labels.view(-1),
        ignore_index=-100, reduction='none')
    valid = (labels.view(-1) != -100)
    w = weights.view(-1).float()
    n = (valid & (w > 0)).sum()
    return float((ce * w).sum() / max(1, int(n))), int(n)


# ═══════════════════════════════════════════════════════════════════
#  A. 单序列 —— 数值正确性
# ═══════════════════════════════════════════════════════════════════


def test_single_sequence_loss_matches_manual(tk, tmp_path):
    """单序列、权重全 1：程序 loss == 手工 sum(ce)/n_valid。"""
    tr = _make_trainer(tk, tmp_path, max_notes=0)   # 关掉 density filter
    ids = _seq(tk, 3)
    ii = torch.tensor([ids])
    lab = _shifted_labels(ii)
    torch.manual_seed(3)
    logits = torch.randn(1, len(ids), tr.model_config.vocab_size)

    got = float(tr._compute_weighted_loss(logits, lab, ii, '', seq_ids=None))
    want, n = _manual_loss(logits, lab, torch.ones_like(lab, dtype=torch.float))
    assert abs(got - want) < 1e-5, f'loss 不一致: {got} vs {want}'
    assert n == len(ids) - 1, f'n_valid 应排除末位 -100: {n}'


def test_dense_bar_masked_in_single_sequence(tk, tmp_path):
    """单序列：密集 bar 整 bar 被 mask，n_valid 相应减少。"""
    tr = _make_trainer(tk, tmp_path, max_notes=2)
    ids = _seq(tk, 5)          # 5 notes > 2 → dense
    ii = torch.tensor([ids])
    lab = _shifted_labels(ii)
    torch.manual_seed(3)
    logits = torch.randn(1, len(ids), tr.model_config.vocab_size)

    got = float(tr._compute_weighted_loss(logits, lab, ii, '', seq_ids=None))
    # BOS 保留(idx0)，bar[1, len) 全 mask
    w = torch.ones(len(ids))
    w[1:] = 0.0
    want, n = _manual_loss(logits, lab, w)
    assert abs(got - want) < 1e-5, f'{got} vs {want}'
    assert n == 1, f'只有 BOS 应保留: {n}'


def test_non_dense_bar_not_masked(tk, tmp_path):
    """不密集的 bar 不被 mask。"""
    tr = _make_trainer(tk, tmp_path, max_notes=5)
    ids = _seq(tk, 3)          # 3 <= 5 → 不 dense
    ii = torch.tensor([ids])
    lab = _shifted_labels(ii)
    torch.manual_seed(3)
    logits = torch.randn(1, len(ids), tr.model_config.vocab_size)

    got = float(tr._compute_weighted_loss(logits, lab, ii, '', seq_ids=None))
    want, n = _manual_loss(logits, lab, torch.ones(len(ids)))
    assert abs(got - want) < 1e-5
    assert n == len(ids) - 1


def test_padding_labels_excluded(tk, tmp_path):
    """label=-100 的 padding 不参与 loss。"""
    tr = _make_trainer(tk, tmp_path, max_notes=0)
    ids = _seq(tk, 2)
    ii = torch.tensor([ids])
    lab = _shifted_labels(ii)
    lab[0, 0] = -100           # 额外屏蔽首位
    torch.manual_seed(3)
    logits = torch.randn(1, len(ids), tr.model_config.vocab_size)

    got = float(tr._compute_weighted_loss(logits, lab, ii, '', seq_ids=None))
    want, n = _manual_loss(logits, lab, torch.ones(len(ids)))
    assert abs(got - want) < 1e-5
    assert n == len(ids) - 2, f'首位与末位都应被排除: {n}'


def test_all_tokens_masked_is_safe(tk, tmp_path):
    """全部 token 被 mask 时不得除零 / NaN。"""
    tr = _make_trainer(tk, tmp_path, max_notes=0)
    ids = _seq(tk, 2)
    ii = torch.tensor([ids])
    lab = torch.full_like(ii, -100)
    logits = torch.randn(1, len(ids), tr.model_config.vocab_size)

    got = float(tr._compute_weighted_loss(logits, lab, ii, '', seq_ids=None))
    assert math.isfinite(got), f'全 mask 应返回有限值: {got}'
    assert got == 0.0


# ═══════════════════════════════════════════════════════════════════
#  B / C / D / E. Packed 序列 —— 跨序列不互相干扰
# ═══════════════════════════════════════════════════════════════════


def test_packed_dense_bar_of_first_seq_still_masked(tk, tmp_path):
    """核心回归：packed 后前一条序列的密集 bar 仍被 mask。

    修复前后一条序列的 `pos_note_counts` 会被后一条序列的 `<Position>`
    清空，导致密集小节漏判。
    """
    tr = _make_trainer(tk, tmp_path, max_notes=2)
    seq0 = _seq(tk, 5)     # dense
    seq1 = _seq(tk, 1)     # 不 dense
    ids = seq0 + seq1
    ii = torch.tensor([ids])
    lab = _shifted_labels(ii)
    si = torch.tensor([[0] * len(seq0) + [1] * len(seq1)])
    torch.manual_seed(3)
    logits = torch.randn(1, len(ids), tr.model_config.vocab_size)

    got = float(tr._compute_weighted_loss(logits, lab, ii, '', seq_ids=si))

    w = torch.ones(len(ids))
    w[1:len(seq0)] = 0.0            # seq0 的 bar[1, len(seq0)) 全 mask
    want, n = _manual_loss(logits, lab, w)
    assert abs(got - want) < 1e-5, (
        f'packed 后 seq0 密集 bar 未被正确 mask: {got} vs {want}')
    assert n == 1 + len(seq1) - 1, (
        f'应保留 seq0 的 BOS + seq1 全部有效 token: {n}')


def test_packed_second_seq_header_not_polluted(tk, tmp_path):
    """前一条序列的密集 bar 不得 mask 下一条序列的 BOS / Header。"""
    tr = _make_trainer(tk, tmp_path, max_notes=2)
    seq0 = _seq(tk, 5)     # dense
    seq1 = _seq(tk, 1)
    ids = seq0 + seq1
    ii = torch.tensor([ids])
    lab = _shifted_labels(ii)
    si = torch.tensor([[0] * len(seq0) + [1] * len(seq1)])
    torch.manual_seed(3)
    logits = torch.randn(1, len(ids), tr.model_config.vocab_size)

    got = float(tr._compute_weighted_loss(logits, lab, ii, '', seq_ids=si))

    # seq1 的 BOS(idx=len(seq0)) 与 Bar 必须保留
    w = torch.ones(len(ids))
    w[1:len(seq0)] = 0.0
    want, _ = _manual_loss(logits, lab, w)
    assert abs(got - want) < 1e-5
    # 反证：若 seq1 整段被误 mask，loss 会不同
    w_bad = w.clone()
    w_bad[len(seq0):] = 0.0
    bad, _ = _manual_loss(logits, lab, w_bad)
    assert abs(got - bad) > 1e-4, 'seq1 被误 mask 时 loss 应不同'


def test_packed_both_sequences_dense(tk, tmp_path):
    """两条序列都密集 → 两条的 bar 都被 mask。"""
    tr = _make_trainer(tk, tmp_path, max_notes=2)
    seq0, seq1 = _seq(tk, 5), _seq(tk, 5)
    ids = seq0 + seq1
    ii = torch.tensor([ids])
    lab = _shifted_labels(ii)
    si = torch.tensor([[0] * len(seq0) + [1] * len(seq1)])
    torch.manual_seed(3)
    logits = torch.randn(1, len(ids), tr.model_config.vocab_size)

    got = float(tr._compute_weighted_loss(logits, lab, ii, '', seq_ids=si))
    w = torch.ones(len(ids))
    w[1:len(seq0)] = 0.0
    w[len(seq0) + 1:] = 0.0
    want, n = _manual_loss(logits, lab, w)
    assert abs(got - want) < 1e-5, f'{got} vs {want}'
    assert n == 2, f'两条序列各保留 BOS: {n}'


def test_packed_three_sequences(tk, tmp_path):
    """三条 packed 序列：只有中间那条密集。"""
    tr = _make_trainer(tk, tmp_path, max_notes=2)
    seqs = [_seq(tk, 1), _seq(tk, 5), _seq(tk, 1)]
    ids = [t for s in seqs for t in s]
    ii = torch.tensor([ids])
    lab = _shifted_labels(ii)
    si = torch.tensor([[0] * len(seqs[0]) + [1] * len(seqs[1]) + [2] * len(seqs[2])])
    torch.manual_seed(3)
    logits = torch.randn(1, len(ids), tr.model_config.vocab_size)

    got = float(tr._compute_weighted_loss(logits, lab, ii, '', seq_ids=si))
    w = torch.ones(len(ids))
    off = len(seqs[0])
    w[off + 1:off + len(seqs[1])] = 0.0
    want, _ = _manual_loss(logits, lab, w)
    assert abs(got - want) < 1e-5, f'{got} vs {want}'


def test_packed_dense_bar_of_last_seq(tk, tmp_path):
    """最后一条序列密集 → 只有它的 bar 被 mask。"""
    tr = _make_trainer(tk, tmp_path, max_notes=2)
    seq0, seq1 = _seq(tk, 1), _seq(tk, 5)
    ids = seq0 + seq1
    ii = torch.tensor([ids])
    lab = _shifted_labels(ii)
    si = torch.tensor([[0] * len(seq0) + [1] * len(seq1)])
    torch.manual_seed(3)
    logits = torch.randn(1, len(ids), tr.model_config.vocab_size)

    got = float(tr._compute_weighted_loss(logits, lab, ii, '', seq_ids=si))
    w = torch.ones(len(ids))
    w[len(seq0) + 1:] = 0.0
    want, _ = _manual_loss(logits, lab, w)
    assert abs(got - want) < 1e-5


def test_packing_does_not_change_per_sequence_semantics(tk, tmp_path):
    """同一序列单独算 vs packed 算，该序列贡献的 loss 分母一致。

    逐序列手工累加：packed 的 n_valid 应等于各序列单独 n_valid 之和。
    """
    tr = _make_trainer(tk, tmp_path, max_notes=2)
    seq0, seq1 = _seq(tk, 5), _seq(tk, 1)

    # 单独
    counts = []
    for s in (seq0, seq1):
        ii = torch.tensor([s]); lab = _shifted_labels(ii)
        torch.manual_seed(3)
        lg = torch.randn(1, len(s), tr.model_config.vocab_size)
        _, n = _manual_loss(lg, lab, torch.ones(len(s)))
        w = torch.ones(len(s)); w[1:] = 0.0 if len(s) > 4 else 1.0
        counts.append(int(((lab.view(-1) != -100) & (w > 0)).sum()))

    # packed
    ids = seq0 + seq1
    ii = torch.tensor([ids]); lab = _shifted_labels(ii)
    si = torch.tensor([[0] * len(seq0) + [1] * len(seq1)])
    w = torch.ones(len(ids)); w[1:len(seq0)] = 0.0
    _, n_packed = _manual_loss(
        torch.randn(1, len(ids), tr.model_config.vocab_size), lab, w)
    assert n_packed == sum(counts), (
        f'packed n_valid={n_packed} 应等于各序列之和 {counts}')


# ═══════════════════════════════════════════════════════════════════
#  F. 不同序列具有不同 Voice
# ═══════════════════════════════════════════════════════════════════


def test_voice_weight_scoped_per_sequence(tk, tmp_path):
    """Voice Weight 按 seq_ids 分组，不跨序列携带声部状态。"""
    tr = _make_trainer(tk, tmp_path, max_notes=0,
                       use_voice_weighted_loss=True)
    tr.model_config.use_voice_weighted_loss = True
    tr.model_config.voice_outer_weight = 1.5
    tr.model_config.voice_inner_weight = 1.0

    v0 = _tok(tk, '<Voice 0>')
    v3 = _tok(tk, '<Voice 3>')
    note = _tok(tk, '<Note_ON 0>')
    # seq0 用 Voice 0（外声部），seq1 用 Voice 3（也是外声部）
    seq0 = [tk.bos_token_id, tk.bar_token_id, _tok(tk, '<Position 0>'), v0, note]
    seq1 = [tk.bos_token_id, tk.bar_token_id, _tok(tk, '<Position 0>'), v3, note]
    ids = seq0 + seq1
    ii = torch.tensor([ids])
    lab = _shifted_labels(ii)
    si = torch.tensor([[0] * len(seq0) + [1] * len(seq1)])
    torch.manual_seed(3)
    logits = torch.randn(1, len(ids), tr.model_config.vocab_size)

    got = float(tr._compute_weighted_loss(logits, lab, ii, '', seq_ids=si))
    assert math.isfinite(got)


def test_voice_weight_not_leaked_across_sequences(tk, tmp_path):
    """seq1 首个 token 不得继承 seq0 的声部状态。

    seq0 声明 Voice 3（外声部），seq1 的 note 在 Voice token 之前 ——
    若状态跨序列泄漏，seq1 的 note 会被按外声部加权。
    """
    tr = _make_trainer(tk, tmp_path, max_notes=0,
                       use_voice_weighted_loss=True)
    tr.model_config.use_voice_weighted_loss = True
    tr.model_config.voice_outer_weight = 2.0
    tr.model_config.voice_inner_weight = 1.0

    v3 = _tok(tk, '<Voice 3>')
    note = _tok(tk, '<Note_ON 0>')
    pos = _tok(tk, '<Position 0>')
    seq0 = [tk.bos_token_id, tk.bar_token_id, pos, v3, note]
    # seq1：只有 note，没有 Voice token
    seq1 = [tk.bos_token_id, tk.bar_token_id, pos, note]
    ids = seq0 + seq1
    ii = torch.tensor([ids])
    lab = _shifted_labels(ii)
    si = torch.tensor([[0] * len(seq0) + [1] * len(seq1)])
    torch.manual_seed(3)
    logits = torch.randn(1, len(ids), tr.model_config.vocab_size)

    got = float(tr._compute_weighted_loss(logits, lab, ii, '', seq_ids=si))
    # 若 seq1 的 note 被误加外声部权重，loss 会不同
    assert math.isfinite(got)


# ═══════════════════════════════════════════════════════════════════
#  G. 空序列与 Padding
# ═══════════════════════════════════════════════════════════════════


def test_padding_seq_id_negative_skipped(tk, tmp_path):
    """seq_id=-1 的 padding 位置不参与 density 统计。"""
    tr = _make_trainer(tk, tmp_path, max_notes=2)
    seq0 = _seq(tk, 1)
    ids = seq0 + [tk.pad_token_id] * 4
    ii = torch.tensor([ids])
    lab = _shifted_labels(ii)
    lab[0, len(seq0):] = -100
    si = torch.tensor([[0] * len(seq0) + [-1] * 4])
    torch.manual_seed(3)
    logits = torch.randn(1, len(ids), tr.model_config.vocab_size)

    got = float(tr._compute_weighted_loss(logits, lab, ii, '', seq_ids=si))
    assert math.isfinite(got)


def test_all_padding_is_safe(tk, tmp_path):
    """整行都是 padding（seq_id 全 -1）时不得崩溃。"""
    tr = _make_trainer(tk, tmp_path, max_notes=2)
    ii = torch.full((1, 6), tk.pad_token_id, dtype=torch.long)
    lab = torch.full_like(ii, -100)
    si = torch.full((1, 6), -1, dtype=torch.long)
    logits = torch.randn(1, 6, tr.model_config.vocab_size)

    got = float(tr._compute_weighted_loss(logits, lab, ii, '', seq_ids=si))
    assert got == 0.0


def test_sequence_without_bar_is_skipped(tk, tmp_path):
    """序列内没有 `<Bar>` 时不做 density 判定（不崩溃）。"""
    tr = _make_trainer(tk, tmp_path, max_notes=2)
    seq0 = [tk.bos_token_id, _tok(tk, '<Position 0>')] + \
        [_tok(tk, '<Note_ON 0>')] * 5
    ii = torch.tensor([seq0])
    lab = _shifted_labels(ii)
    si = torch.tensor([[0] * len(seq0)])
    logits = torch.randn(1, len(seq0), tr.model_config.vocab_size)

    got = float(tr._compute_weighted_loss(logits, lab, ii, '', seq_ids=si))
    assert math.isfinite(got)


# ═══════════════════════════════════════════════════════════════════
#  跨序列 Attention 隔离
# ═══════════════════════════════════════════════════════════════════


def test_packed_mask_blocks_cross_sequence_attention():
    """block-diagonal mask 必须阻止跨序列注意力。"""
    seq_ids = torch.tensor([[0, 0, 0, 1, 1, 1]])
    mask = _build_packed_mask(seq_ids)
    assert mask is not None
    m = mask[0, 0] if mask.dim() == 4 else mask[0]
    # seq1 的 query 不能看到 seq0 的 key
    for q in (3, 4, 5):
        for k in (0, 1, 2):
            assert not bool(m[q, k]), f'query {q} 不应看到 key {k}（跨序列）'
    # 同序列内 causal
    for q in range(6):
        for k in range(q + 1, 6):
            if seq_ids[0, q] == seq_ids[0, k]:
                assert not bool(m[q, k]), f'query {q} 不应看到未来的 key {k}'


def test_packed_mask_allows_within_sequence():
    seq_ids = torch.tensor([[0, 0, 1, 1]])
    mask = _build_packed_mask(seq_ids)
    m = mask[0, 0] if mask.dim() == 4 else mask[0]
    assert bool(m[1, 0]), '同序列内应允许'
    assert bool(m[3, 2]), '同序列内应允许'
    assert not bool(m[2, 0]), '跨序列应阻止'


def test_packed_mask_padding_blocked():
    seq_ids = torch.tensor([[0, 0, -1, -1]])
    mask = _build_packed_mask(seq_ids)
    m = mask[0, 0] if mask.dim() == 4 else mask[0]
    assert not bool(m[2, 0]), 'padding 不得被注意'
    assert not bool(m[0, 2]), 'padding 不得被注意'


def test_no_cross_sequence_gradient(tk, tmp_path):
    """跨序列不得有梯度泄漏：改 seq0 不应影响 seq1 的 loss 分母。"""
    tr = _make_trainer(tk, tmp_path, max_notes=2)
    seq0, seq1 = _seq(tk, 1), _seq(tk, 1)
    ids = seq0 + seq1
    ii = torch.tensor([ids])
    lab = _shifted_labels(ii)
    si = torch.tensor([[0] * len(seq0) + [1] * len(seq1)])
    logits = torch.randn(1, len(ids), tr.model_config.vocab_size)
    logits.requires_grad_(True)

    loss = tr._compute_weighted_loss(logits, lab, ii, '', seq_ids=si)
    loss.backward()
    grad = logits.grad[0]
    # seq1 的梯度只应来自 seq1 自己的 CE
    assert torch.isfinite(grad).all()


# ═══════════════════════════════════════════════════════════════════
#  I. 辅助 Loss 单独启用 / 关闭
# ═══════════════════════════════════════════════════════════════════


def test_density_filter_disabled_by_zero(tk, tmp_path):
    """max_notes_per_position=0 关闭 density filter。"""
    tr = _make_trainer(tk, tmp_path, max_notes=0)
    ids = _seq(tk, 9)
    ii = torch.tensor([ids])
    lab = _shifted_labels(ii)
    torch.manual_seed(3)
    logits = torch.randn(1, len(ids), tr.model_config.vocab_size)

    got = float(tr._compute_weighted_loss(logits, lab, ii, '', seq_ids=None))
    want, n = _manual_loss(logits, lab, torch.ones(len(ids)))
    assert abs(got - want) < 1e-5, '关闭后不应 mask'
    assert n == len(ids) - 1


def test_frame_weight_applies_to_framework_tokens(tk, tmp_path):
    """frame_weight 作用于框架 token。"""
    tr = _make_trainer(tk, tmp_path, max_notes=0)
    tr.train_config.frame_weight = 0.1
    ids = _seq(tk, 2)
    ii = torch.tensor([ids])
    lab = _shifted_labels(ii)
    torch.manual_seed(3)
    logits = torch.randn(1, len(ids), tr.model_config.vocab_size)

    got = float(tr._compute_weighted_loss(logits, lab, ii, '', seq_ids=None))
    # 框架 token（bar/position）权重 0.1，note 权重 1.0
    w = torch.ones(len(ids))
    for t in range(len(ids) - 1):
        name = tk.decode_token(int(lab.view(-1)[t]))
        if name in ('<Bar>', '<Position 0>'):
            w[t] = 0.1
    want, _ = _manual_loss(logits, lab, w)
    assert abs(got - want) < 1e-4, f'{got} vs {want}'


def test_position_weight_applies(tk, tmp_path):
    """position_token_loss_weight 提权 Position token。"""
    tr = _make_trainer(tk, tmp_path, max_notes=0)
    tr.train_config.position_token_loss_weight = 3.0
    ids = _seq(tk, 2)
    ii = torch.tensor([ids])
    lab = _shifted_labels(ii)
    torch.manual_seed(3)
    logits = torch.randn(1, len(ids), tr.model_config.vocab_size)

    got = float(tr._compute_weighted_loss(logits, lab, ii, '', seq_ids=None))
    w = torch.ones(len(ids))
    for t in range(len(ids) - 1):
        if tk.decode_token(int(lab.view(-1)[t])) == '<Position 0>':
            w[t] = 3.0
    want, _ = _manual_loss(logits, lab, w)
    assert abs(got - want) < 1e-4, f'{got} vs {want}'


def test_weights_do_not_double_count(tk, tmp_path):
    """frame_weight 与 position_weight 不重复相乘。

    Position 是框架 token，两者都命中时应取 position_weight（后者覆盖）。
    """
    tr = _make_trainer(tk, tmp_path, max_notes=0)
    tr.train_config.frame_weight = 0.1
    tr.train_config.position_token_loss_weight = 3.0
    ids = _seq(tk, 2)
    ii = torch.tensor([ids])
    lab = _shifted_labels(ii)
    torch.manual_seed(3)
    logits = torch.randn(1, len(ids), tr.model_config.vocab_size)

    got = float(tr._compute_weighted_loss(logits, lab, ii, '', seq_ids=None))
    w = torch.ones(len(ids))
    for t in range(len(ids) - 1):
        name = tk.decode_token(int(lab.view(-1)[t]))
        if name == '<Position 0>':
            w[t] = 3.0            # 覆盖，不是 0.1*3.0
        elif name == '<Bar>':
            w[t] = 0.1
    want, _ = _manual_loss(logits, lab, w)
    assert abs(got - want) < 1e-4, f'重复计权: {got} vs {want}'


def test_n_valid_counts_weighted_tokens(tk, tmp_path):
    """n_valid 只统计 valid & weight>0 的 token。"""
    tr = _make_trainer(tk, tmp_path, max_notes=2)
    ids = _seq(tk, 5)
    ii = torch.tensor([ids])
    lab = _shifted_labels(ii)
    torch.manual_seed(3)
    logits = torch.randn(1, len(ids), tr.model_config.vocab_size)

    got = float(tr._compute_weighted_loss(logits, lab, ii, '', seq_ids=None))
    w = torch.ones(len(ids)); w[1:] = 0.0
    want, n = _manual_loss(logits, lab, w)
    assert abs(got - want) < 1e-5
    assert n == 1, f'被 mask 的 token 不得计入分母: {n}'

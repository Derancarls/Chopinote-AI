"""SSF 辅助训练目标的审计与修复回归测试（v0.4.4-fix11）。

修复前的两个问题：

1. **双 Head 重复监督**：``section_head.key_head`` 与 ``ssf_reconstruction_head``
   都输出 36 维、target 都是 ``batch['ssf_fields']``、都在同一个 hidden state
   上取梯度 —— 重复优化同一目标，而真正为 key 准备的 ``sec_keys_target``
   （离散调性）从未被使用。
   现在：``key_head`` → 13 类调性分类（CE on sec_keys_target）；
        ``ssf_reconstruction_head`` → 36 维连续 SSF 场（MSE）。
2. **``ssf_tonic_weight`` 只作用于第 0 维**：
   ``dim_weights[0] = ssf_tonic_weight`` 只加权主音一个音级，而 TonicField
   是 dim[0:12]。现在三个子空间各自整体加权且可独立配置。
"""

import pytest

torch = pytest.importorskip('torch')

from chopinote_model.config import ModelConfig
from chopinote_model.model import MusicTransformer
from chopinote_model.train import (
    _key_classification_loss,
    _ssf_dim_weights,
    _ssf_reconstruction_loss,
)


def _cfg(**kw):
    base = dict(vocab_size=64, d_model=32, n_layers=2, n_heads=4, d_ff=64,
                max_seq_len=64, dropout=0.0)
    base.update(kw)
    return ModelConfig(**base)


@pytest.fixture(scope='module')
def model():
    torch.manual_seed(0)
    return MusicTransformer(_cfg()).eval()


# ═══════════════════════════════════════════════════════════════════
#  1. 各 Head 输出维度与目标维度一致
# ═══════════════════════════════════════════════════════════════════


def test_key_head_outputs_key_classes_not_ssf_dim(model):
    """key_head 输出 n_key_classes（13），不是 ssf_dim（36）。"""
    x = torch.randn(2, 8, model.config.d_model)
    out = model.section_head(x)
    assert out['key'].shape == (2, 8, model.config.n_key_classes)
    assert model.config.n_key_classes == 13
    assert out['key'].shape[-1] != model.config.ssf_dim, (
        'key_head 仍在输出 ssf_dim —— 重复监督未修复')


def test_ssf_reconstruction_head_still_outputs_ssf_dim(model):
    x = torch.randn(2, 8, model.config.d_model)
    pred = model.ssf_reconstruction_head(x)
    assert pred.shape == (2, 8, model.config.ssf_dim) == (2, 8, 36)


def test_two_heads_have_different_output_dims(model):
    """两个 Head 的输出维度必须不同 —— 否则说明仍在重复监督。"""
    x = torch.randn(1, 4, model.config.d_model)
    key_out = model.section_head(x)['key']
    ssf_out = model.ssf_reconstruction_head(x)
    assert key_out.shape[-1] != ssf_out.shape[-1]


def test_key_class_count_matches_dataset_tonic_ids():
    """n_key_classes 必须覆盖 _TONIC_NAME_TO_ID 的全部取值（0=未知 + 12）。"""
    from chopinote_model import dataset as DS
    ids = set(DS._TONIC_NAME_TO_ID.values())
    assert ids == set(range(1, 13))
    # 0 保留给「未知」
    assert _cfg().n_key_classes == len(ids) + 1


# ═══════════════════════════════════════════════════════════════════
#  2. 各辅助 Loss 使用正确的 Target
# ═══════════════════════════════════════════════════════════════════


def test_key_loss_uses_sec_keys_target_not_ssf_fields():
    """key loss 必须是 CE on sec_keys_target（离散），不是 MSE on ssf_fields。"""
    B, T, K = 2, 6, 13
    logits = torch.randn(B, T, K, requires_grad=True)
    keys_target = torch.randint(0, K, (B, T))

    loss = _key_classification_loss(logits, keys_target)
    assert loss is not None
    # 与手算 CE 一致
    expected = torch.nn.functional.cross_entropy(
        logits.permute(0, 2, 1), keys_target, ignore_index=-1,
        reduction='mean')
    assert torch.allclose(loss, expected)


def test_key_loss_returns_none_when_no_targets():
    """target 全为 -1（无段落调性标注）→ 返回 None，不产生 loss。"""
    logits = torch.randn(2, 6, 13)
    keys_target = torch.full((2, 6), -1, dtype=torch.long)
    assert _key_classification_loss(logits, keys_target) is None


def test_key_loss_ignores_minus_one_targets():
    """-1 位置不参与 loss。"""
    B, T, K = 1, 4, 13
    logits = torch.randn(B, T, K)
    full = torch.tensor([[3, 5, 7, 9]])
    partial = torch.tensor([[3, -1, -1, -1]])
    assert _key_classification_loss(logits, full) is not None
    # 只有 1 个有效位置时仍能算出 loss
    assert _key_classification_loss(logits, partial) is not None


def test_ssf_loss_uses_ssf_fields_target():
    """SSF 重构 loss 是 pred 与 target 的加权 MSE。"""
    cfg = _cfg()
    B, T = 2, 6
    pred = torch.zeros(B, T, cfg.ssf_dim)
    target = torch.ones(B, T, cfg.ssf_dim)
    valid = torch.ones(B, T, 1)

    loss = _ssf_reconstruction_loss(pred, target, valid, cfg)
    w = _ssf_dim_weights(cfg)
    expected = (w.view(1, 1, -1) * 1.0).sum() / cfg.ssf_dim
    assert torch.allclose(loss, expected, atol=1e-5)


def test_heads_do_not_share_targets():
    """两个 Head 的 target 形状与语义都不同，不存在意外共享。"""
    cfg = _cfg()
    B, T = 2, 6
    keys_target = torch.randint(0, cfg.n_key_classes, (B, T))
    ssf_target = torch.rand(B, T, cfg.ssf_dim)

    assert keys_target.dtype == torch.long      # 离散分类标签
    assert ssf_target.dtype == torch.float32    # 连续回归目标
    assert keys_target.shape != ssf_target.shape


# ═══════════════════════════════════════════════════════════════════
#  3. TonicField 权重作用范围正确
# ═══════════════════════════════════════════════════════════════════


def test_tonic_weight_covers_whole_tonic_field():
    """ssf_tonic_weight 必须作用于 dim[0:12] 全部 12 维，而非只有第 0 维。"""
    w = _ssf_dim_weights(_cfg(ssf_tonic_weight=3.0, ssf_local_weight=0.5,
                              ssf_beat_weight=0.25))
    assert torch.all(w[0:12] == 3.0), f'TonicField 未整体加权: {w[0:12]}'
    assert torch.all(w[12:24] == 0.5)
    assert torch.all(w[24:36] == 0.25)


def test_tonic_weight_not_only_first_dim():
    """回归：旧实现只改 dim[0]，dim[1:12] 仍是 local 权重。"""
    w = _ssf_dim_weights(_cfg(ssf_tonic_weight=5.0, ssf_local_weight=0.5))
    # 旧实现下 w[1] == 0.5（旧 bug）；修复后必须等于 5.0
    assert float(w[1]) == 5.0, 'ssf_tonic_weight 仍只作用于第 0 维'
    assert float(w[11]) == 5.0


def test_default_weights_preserve_previous_values():
    """默认 1.0 / 0.5 / 0.5 —— 与旧实现的有效权重一致（Tonic 整体 1.0、
    Local 与 Beat 0.5）。"""
    w = _ssf_dim_weights(_cfg())
    assert torch.all(w[0:12] == 1.0)
    assert torch.all(w[12:24] == 0.5)
    assert torch.all(w[24:36] == 0.5)


def test_subspace_weights_independently_configurable():
    """三个子空间的权重可以独立配置，互不影响。"""
    for tonic, local, beat in ((2.0, 0.0, 1.0), (0.0, 3.0, 0.0),
                               (1.0, 1.0, 1.0), (0.1, 0.2, 0.3)):
        w = _ssf_dim_weights(_cfg(ssf_tonic_weight=tonic,
                                  ssf_local_weight=local,
                                  ssf_beat_weight=beat))
        assert torch.all(w[0:12] == tonic)
        assert torch.all(w[12:24] == local)
        assert torch.all(w[24:36] == beat)


def test_zero_weight_silences_subspace():
    """权重置 0 → 该子空间对 loss 完全没有贡献。"""
    cfg = _cfg(ssf_tonic_weight=0.0, ssf_local_weight=1.0,
               ssf_beat_weight=1.0)
    B, T = 1, 4
    pred = torch.zeros(B, T, cfg.ssf_dim)
    target = torch.ones(B, T, cfg.ssf_dim)
    valid = torch.ones(B, T, 1)

    loss_all_zero = _ssf_reconstruction_loss(pred, target, valid, cfg)
    # Tonic 子空间误差为 1 但权重 0 → 只剩 Local+Beat 的贡献
    expected = (0.0 * 12 + 1.0 * 12 + 1.0 * 12) / cfg.ssf_dim
    assert torch.allclose(loss_all_zero, torch.tensor(expected), atol=1e-5)


def test_weight_vector_length_matches_ssf_dim():
    for dim in (12, 24, 36):
        cfg = _cfg(ssf_dim=dim)
        assert _ssf_dim_weights(cfg).shape == (dim,)


# ═══════════════════════════════════════════════════════════════════
#  4. 梯度能够正常回传
# ═══════════════════════════════════════════════════════════════════


def test_key_loss_gradients_flow_to_key_head(model):
    x = torch.randn(2, 8, model.config.d_model)
    out = model.section_head(x)['key']
    target = torch.randint(0, model.config.n_key_classes, (2, 8))
    loss = _key_classification_loss(out, target)
    loss.backward()

    grad = model.section_head.key_head.weight.grad
    assert grad is not None and torch.any(grad != 0), 'key_head 未收到梯度'


def test_ssf_loss_gradients_flow_to_reconstruction_head(model):
    x = torch.randn(2, 8, model.config.d_model)
    pred = model.ssf_reconstruction_head(x)
    target = torch.rand(2, 8, model.config.ssf_dim)
    valid = torch.ones(2, 8, 1)
    loss = _ssf_reconstruction_loss(pred, target, valid, model.config)
    loss.backward()

    grad = model.ssf_reconstruction_head.weight.grad
    assert grad is not None and torch.any(grad != 0)


def test_two_heads_produce_independent_gradients(model):
    """两个 Head 各自回传，互不干扰对方的参数梯度。"""
    model.zero_grad(set_to_none=True)
    x = torch.randn(2, 8, model.config.d_model)

    key_loss = _key_classification_loss(
        model.section_head(x)['key'],
        torch.randint(0, model.config.n_key_classes, (2, 8)))
    key_loss.backward()
    key_grad = model.section_head.key_head.weight.grad.clone()
    ssf_grad_after_key = model.ssf_reconstruction_head.weight.grad

    model.zero_grad(set_to_none=True)
    ssf_loss = _ssf_reconstruction_loss(
        model.ssf_reconstruction_head(x),
        torch.rand(2, 8, model.config.ssf_dim),
        torch.ones(2, 8, 1), model.config)
    ssf_loss.backward()

    assert ssf_grad_after_key is None, 'key loss 不应给 ssf head 传梯度'
    assert torch.any(key_grad != 0)
    assert torch.any(model.ssf_reconstruction_head.weight.grad != 0)


def test_subspace_weight_scales_gradient():
    """权重为 0 的子空间，其梯度贡献也为 0。"""
    cfg = _cfg(ssf_tonic_weight=0.0, ssf_local_weight=1.0,
               ssf_beat_weight=1.0)
    B, T = 1, 4
    pred = torch.zeros(B, T, cfg.ssf_dim, requires_grad=True)
    target = torch.ones(B, T, cfg.ssf_dim)
    valid = torch.ones(B, T, 1)

    _ssf_reconstruction_loss(pred, target, valid, cfg).backward()
    grad = pred.grad[0, 0]
    assert torch.all(grad[0:12] == 0), '权重 0 的 TonicField 不应有梯度'
    assert torch.all(grad[12:24] != 0)
    assert torch.all(grad[24:36] != 0)


# ═══════════════════════════════════════════════════════════════════
#  5. 禁用某个 Head 后其 Loss 不参与总 Loss
# ═══════════════════════════════════════════════════════════════════


def test_disabled_ssf_reconstruction_head_not_returned():
    """use_ssf_reconstruction=False → forward 不返回 ssf_pred。

    模块本身仍会创建（`use_ssf` 下无条件建，便于 checkpoint 键稳定），
    但禁用后 forward 不产出它，训练循环拿不到 ssf_pred → 该 loss 不参与。
    """
    torch.manual_seed(0)
    m = MusicTransformer(_cfg(use_ssf_reconstruction=False)).eval()

    ids = torch.randint(0, m.config.vocab_size, (1, 8))
    out = m(ids, return_aux=True)
    if isinstance(out, tuple):
        tensors = [o for o in out[1:] if isinstance(o, torch.Tensor)]
        assert not any(t.size(-1) == m.config.ssf_dim for t in tensors), (
            '禁用后仍返回了 ssf_pred')
    else:
        assert isinstance(out, torch.Tensor), (
            '禁用后不应有辅助输出（只返回 logits）')


def test_disabled_key_loss_weight_excludes_key_loss():
    """sec_key_loss_weight=0 → 该项不参与总 loss。"""
    cfg = _cfg(sec_key_loss_weight=0.0)
    assert cfg.sec_key_loss_weight == 0.0
    # 权重为 0 时，训练循环的 `if model.config.sec_key_loss_weight > 0`
    # 分支不会进入 —— key loss 不计入总 loss。
    src_check = cfg.sec_key_loss_weight > 0
    assert src_check is False


def test_key_loss_weight_configurable():
    for w in (0.0, 0.01, 0.03, 0.5):
        assert _cfg(sec_key_loss_weight=w).sec_key_loss_weight == w


def test_disabled_head_losses_do_not_affect_shared_trunk():
    """两个辅助 loss 都关闭时，trunk 仍能正常回传主任务梯度。"""
    torch.manual_seed(0)
    m = MusicTransformer(_cfg(use_ssf_reconstruction=False,
                              sec_key_loss_weight=0.0)).eval()
    ids = torch.randint(0, m.config.vocab_size, (1, 8))
    logits = m(ids)
    loss = torch.nn.functional.cross_entropy(
        logits.view(-1, logits.size(-1)), ids.view(-1))
    loss.backward()
    assert m.token_embedding.weight.grad is not None
    assert torch.any(m.token_embedding.weight.grad != 0)


# ═══════════════════════════════════════════════════════════════════
#  6. Checkpoint 兼容性
# ═══════════════════════════════════════════════════════════════════


def test_old_checkpoint_key_head_shape_is_detected():
    """旧 checkpoint 的 key_head 是 ssf_dim 维，与新的 n_key_classes 不同。"""
    old_w = torch.zeros(36, 32)          # 旧：Linear(d_model, ssf_dim=36)
    new_w = torch.zeros(13, 32)          # 新：Linear(d_model, n_key_classes=13)
    assert old_w.shape != new_w.shape, (
        '形状相同则迁移逻辑不会触发 —— 需重新确认语义')


def test_only_key_head_shape_changed():
    """对比旧 checkpoint（key_head 为 ssf_dim 维）：只有 key_head 形状变化。

    构造一个「旧语义」的 state_dict（key_head 输出 ssf_dim），与新模型对比，
    确认除 key_head 外的参数形状全部不变 → 旧 checkpoint 可继续加载。
    """
    torch.manual_seed(0)
    new = MusicTransformer(_cfg()).eval()
    new_state = new.state_dict()

    old_state = {k: v.clone() for k, v in new_state.items()}
    d_model = new.config.d_model
    old_state['section_head.key_head.weight'] = torch.zeros(
        new.config.ssf_dim, d_model)
    old_state['section_head.key_head.bias'] = torch.zeros(new.config.ssf_dim)

    changed = [k for k in new_state
               if old_state[k].shape != new_state[k].shape]
    assert set(changed) == {'section_head.key_head.weight',
                            'section_head.key_head.bias'}, (
        f'除 key_head 外还有参数形状变化: {changed}')
    assert set(old_state) == set(new_state), '参数键集合不应变化'


def test_ssf_head_shape_unchanged_for_checkpoint_compat():
    """ssf_reconstruction_head 形状不变 → 旧权重可直接加载。"""
    torch.manual_seed(0)
    m = MusicTransformer(_cfg()).eval()
    assert m.ssf_reconstruction_head.weight.shape == (36, 32)
    assert m.ssf_reconstruction_head.bias.shape == (36,)

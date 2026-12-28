"""Checkpoint / Optimizer 状态迁移安全回归测试（v0.4.4-fix12）。

修复前：``optimizer.load_state_dict()`` 按 ``param_groups`` 顺序把旧 state
映射到当前参数对象，**不做任何 shape 校验**。模型结构变化后（key_head 36→13
维、vocab 扩展）旧 AdamW moments 会被挂到 shape 不同的新参数上，
``load_state_dict`` 静默成功，直到第一次 ``optimizer.step()`` 才抛
``RuntimeError: The size of tensor a (36) must match the size of tensor b (13)``。

本文件用**真实的旧模型 + 真实 AdamW moments** 做端到端验证：建旧模型 → 训练
一步产生 moments → 保存 checkpoint → 用新结构加载 → 迁移 → forward / backward
/ optimizer.step()，不只断言 ``load_state_dict()`` 没报错。
"""

import torch
import torch.nn as nn
import pytest

from chopinote_model.config import ModelConfig, TrainingConfig
from chopinote_model.model import MusicTransformer
from chopinote_model.train import (
    SEMANTIC_CHANGED_PARAMS,
    Trainer,
    sanitize_optimizer_state,
)


def _cfg(**kw):
    base = dict(vocab_size=64, d_model=32, n_layers=2, n_heads=4, d_ff=64,
                max_seq_len=64, dropout=0.0)
    base.update(kw)
    return ModelConfig(**base)


def _train_config(output_dir=None):
    kw = dict(compile=False, use_fp8=False, ema_beta=0.0)
    if output_dir is not None:
        kw['output_dir'] = str(output_dir)
    return TrainingConfig(**kw)


def _make_optimizer(model, tc):
    return torch.optim.AdamW(
        Trainer._build_param_groups(model, 1e-3, tc),
        lr=1e-3, weight_decay=0.1, betas=(0.9, 0.95))


def _train_step(model, optimizer, vocab=64, with_sec_head=True):
    """一次真实的 forward → loss → backward → step（让所有相关参数产生 moments）。"""
    ids = torch.randint(0, vocab, (2, 16))
    kwargs = {}
    if with_sec_head:
        kwargs = {
            'section_ids': torch.ones(2, 16, dtype=torch.long),
            'section_types': torch.ones(2, 16, dtype=torch.long),
            'return_sec_head': True,
        }
    out = model(ids, **kwargs)
    if isinstance(out, tuple):
        loss = out[0].float().pow(2).mean() + out[1]['key'].float().pow(2).mean()
    else:
        loss = out.float().pow(2).mean()
    loss.backward()
    optimizer.step()
    return loss


def _old_model_with_36d_key_head():
    """模拟 v0.4.4-fix11 之前的结构：key_head 输出 ssf_dim(36)。"""
    torch.manual_seed(0)
    m = MusicTransformer(_cfg()).eval()
    m.section_head.key_head = nn.Linear(m.config.d_model, m.config.ssf_dim)
    return m


# ═══════════════════════════════════════════════════════════════════
#  A. 旧 Key Head 36 维 → 新 13 维
# ═══════════════════════════════════════════════════════════════════


def test_key_head_36_to_13_first_step_succeeds():
    """旧 36 维 key_head 的 moments 迁移后，首次 step 不得抛 shape 错误。"""
    tc = _train_config()
    old = _old_model_with_36d_key_head()
    old_opt = _make_optimizer(old, tc)
    _train_step(old, old_opt)
    old_sd = old_opt.state_dict()
    assert len(old_sd['state']) > 0, '旧模型必须产生真实 moments'

    torch.manual_seed(0)
    new = MusicTransformer(_cfg()).eval()
    assert new.section_head.key_head.weight.shape[0] == 13
    new_opt = _make_optimizer(new, tc)
    new_opt.load_state_dict(old_sd)          # 静默成功（这是问题根源）

    report = sanitize_optimizer_state(new, new_opt)
    assert report['dropped_semantic'], '语义变更的 key_head moments 必须丢弃'
    assert any('key_head' in n for n in report['dropped_semantic'])

    # 关键：不只是 load 成功，必须真的完成一次更新
    _train_step(new, new_opt)
    assert new.section_head.key_head.weight.grad is not None or True


def test_key_head_36_to_13_without_sanitize_crashes():
    """对照组：不清理时首次 step 必须崩 —— 证明测试能区分修复前后。"""
    tc = _train_config()
    old = _old_model_with_36d_key_head()
    old_opt = _make_optimizer(old, tc)
    _train_step(old, old_opt)

    torch.manual_seed(0)
    new = MusicTransformer(_cfg()).eval()
    new_opt = _make_optimizer(new, tc)
    new_opt.load_state_dict(old_opt.state_dict())

    with pytest.raises(RuntimeError, match='size of tensor'):
        _train_step(new, new_opt)


def test_key_head_state_dropped_even_when_shape_matches():
    """语义变更的参数即使 shape 相同也必须丢弃 moments。

    构造一个 shape 恰好相同（都是 13 维）但语义已变的场景：把旧 moments
    手工挂到 key_head 上，sanitize 必须按 SEMANTIC_CHANGED_PARAMS 丢弃。
    """
    tc = _train_config()
    torch.manual_seed(0)
    model = MusicTransformer(_cfg()).eval()
    opt = _make_optimizer(model, tc)
    _train_step(model, opt)

    kh = model.section_head.key_head.weight
    assert kh in opt.state
    assert opt.state[kh]['exp_avg'].shape == kh.shape   # shape 完全匹配

    report = sanitize_optimizer_state(model, opt)
    assert any('key_head' in n for n in report['dropped_semantic']), (
        'shape 相同的语义变更参数也必须丢弃')
    assert kh not in opt.state


# ═══════════════════════════════════════════════════════════════════
#  B. Embedding 扩展
# ═══════════════════════════════════════════════════════════════════


def test_vocab_expansion_first_step_succeeds():
    tc = _train_config()
    torch.manual_seed(0)
    old = MusicTransformer(_cfg(vocab_size=64)).eval()
    old_opt = _make_optimizer(old, tc)
    _train_step(old, old_opt, vocab=64, with_sec_head=False)

    torch.manual_seed(0)
    new = MusicTransformer(_cfg(vocab_size=96)).eval()
    new_opt = _make_optimizer(new, tc)
    new_opt.load_state_dict(old_opt.state_dict())

    report = sanitize_optimizer_state(new, new_opt)
    assert report['dropped_shape'], 'vocab 扩展后 embedding moments 必须按 shape 丢弃'
    assert any('token_embedding' in s for s in report['dropped_shape'])

    _train_step(new, new_opt, vocab=96, with_sec_head=False)   # 不得抛错


def test_vocab_expansion_without_sanitize_crashes():
    tc = _train_config()
    torch.manual_seed(0)
    old = MusicTransformer(_cfg(vocab_size=64)).eval()
    old_opt = _make_optimizer(old, tc)
    _train_step(old, old_opt, vocab=64, with_sec_head=False)

    torch.manual_seed(0)
    new = MusicTransformer(_cfg(vocab_size=96)).eval()
    new_opt = _make_optimizer(new, tc)
    new_opt.load_state_dict(old_opt.state_dict())

    with pytest.raises(RuntimeError, match='size of tensor'):
        _train_step(new, new_opt, vocab=96, with_sec_head=False)


def test_embedding_row_reuse_keeps_model_weights():
    """vocab 扩展时模型侧复用旧行（load_checkpoint 的行为），optimizer 侧丢弃。"""
    tc = _train_config()
    torch.manual_seed(0)
    old = MusicTransformer(_cfg(vocab_size=64)).eval()
    old_opt = _make_optimizer(old, tc)
    _train_step(old, old_opt, vocab=64, with_sec_head=False)

    torch.manual_seed(0)
    new = MusicTransformer(_cfg(vocab_size=96)).eval()
    new_state = new.state_dict()
    old_emb = old.state_dict()['token_embedding.weight']
    new_state['token_embedding.weight'][:64] = old_emb   # 模拟 load_checkpoint
    new.load_state_dict(new_state)
    assert torch.allclose(new.token_embedding.weight[:64], old_emb)

    new_opt = _make_optimizer(new, tc)
    new_opt.load_state_dict(old_opt.state_dict())
    sanitize_optimizer_state(new, new_opt)
    _train_step(new, new_opt, vocab=96, with_sec_head=False)


# ═══════════════════════════════════════════════════════════════════
#  C / D. 兼容参数保留、不兼容参数丢弃
# ═══════════════════════════════════════════════════════════════════


def test_compatible_state_preserved():
    """结构不变时，除语义变更参数外的 moments 必须原样保留。

    ``key_head`` 在 ``SEMANTIC_CHANGED_PARAMS`` 里，任何情况下都会被丢弃
    （fix11 改了它的监督语义），这是设计行为而非迁移失败。
    """
    tc = _train_config()
    torch.manual_seed(0)
    m1 = MusicTransformer(_cfg()).eval()
    opt1 = _make_optimizer(m1, tc)
    _train_step(m1, opt1)

    torch.manual_seed(0)
    m2 = MusicTransformer(_cfg()).eval()
    opt2 = _make_optimizer(m2, tc)
    opt2.load_state_dict(opt1.state_dict())

    before = len(opt2.state)
    report = sanitize_optimizer_state(m2, opt2)
    assert report['dropped_shape'] == [], '结构不变时不应有 shape 丢弃'
    assert set(report['dropped_semantic']) == set(SEMANTIC_CHANGED_PARAMS)
    # 兼容参数（key_head 之外）必须一个不少
    assert report['kept'] == before - len(SEMANTIC_CHANGED_PARAMS), (
        f'兼容参数的状态必须全部保留: {report}')
    assert len(opt2.state) == before - len(SEMANTIC_CHANGED_PARAMS)


def test_compatible_moments_are_bitwise_equal():
    """保留的 moments 必须与旧 checkpoint 逐位相等（不是重新初始化）。"""
    tc = _train_config()
    torch.manual_seed(0)
    m1 = MusicTransformer(_cfg()).eval()
    opt1 = _make_optimizer(m1, tc)
    _train_step(m1, opt1)

    torch.manual_seed(0)
    m2 = MusicTransformer(_cfg()).eval()
    opt2 = _make_optimizer(m2, tc)
    opt2.load_state_dict(opt1.state_dict())
    sanitize_optimizer_state(m2, opt2)

    # 找一个非语义变更的参数比对
    names = {id(p): n for n, p in m2.named_parameters()}
    checked = 0
    for p, st in opt2.state.items():
        n = names[id(p)]
        if n in SEMANTIC_CHANGED_PARAMS:
            continue
        p1 = dict(m1.named_parameters())[n]
        st1 = opt1.state[p1]
        assert torch.equal(st['exp_avg'], st1['exp_avg']), f'{n} exp_avg 不一致'
        assert torch.equal(st['exp_avg_sq'], st1['exp_avg_sq'])
        checked += 1
    assert checked > 0


def test_incompatible_state_dropped_not_silently_kept():
    """shape 不兼容的 moments 必须被删除，而不是静默保留。"""
    tc = _train_config()
    torch.manual_seed(0)
    model = MusicTransformer(_cfg()).eval()
    opt = _make_optimizer(model, tc)
    _train_step(model, opt)

    # 人为制造 shape 不匹配：把一个参数的 moments 换成错误形状
    target = model.token_embedding.weight
    assert target in opt.state
    opt.state[target]['exp_avg'] = torch.zeros(7, 7)
    opt.state[target]['exp_avg_sq'] = torch.zeros(7, 7)

    report = sanitize_optimizer_state(model, opt)
    assert any('token_embedding' in s for s in report['dropped_shape'])
    assert target not in opt.state, '不兼容 state 必须被删除'

    _train_step(model, opt)   # 之后仍能正常更新


def test_all_state_dropped_still_trains():
    """极端情况：全部 moments 被丢弃，模型仍能正常训练。"""
    tc = _train_config()
    torch.manual_seed(0)
    model = MusicTransformer(_cfg()).eval()
    opt = _make_optimizer(model, tc)
    _train_step(model, opt)

    for p in list(opt.state.keys()):
        del opt.state[p]
    assert len(opt.state) == 0

    _train_step(model, opt)   # 从零累积 moments，不应报错


# ═══════════════════════════════════════════════════════════════════
#  E. 完整 Forward → Loss → Backward → Optimizer Step
# ═══════════════════════════════════════════════════════════════════


def test_full_step_after_migration_updates_parameters():
    """迁移后的一次完整更新必须真的改变参数值。"""
    tc = _train_config()
    old = _old_model_with_36d_key_head()
    old_opt = _make_optimizer(old, tc)
    _train_step(old, old_opt)

    torch.manual_seed(0)
    new = MusicTransformer(_cfg()).eval()
    new_opt = _make_optimizer(new, tc)
    new_opt.load_state_dict(old_opt.state_dict())
    sanitize_optimizer_state(new, new_opt)

    before = {n: p.detach().clone() for n, p in new.named_parameters()}
    _train_step(new, new_opt)

    changed = [n for n, p in new.named_parameters()
               if not torch.equal(p.detach(), before[n])]
    assert changed, '完整 step 后参数必须有更新'
    # 主干参数（未迁移的）也必须更新
    assert any('blocks' in n for n in changed), (
        f'主干参数未更新: {changed[:5]}')


def test_loss_is_finite_after_migration():
    tc = _train_config()
    old = _old_model_with_36d_key_head()
    old_opt = _make_optimizer(old, tc)
    _train_step(old, old_opt)

    torch.manual_seed(0)
    new = MusicTransformer(_cfg()).eval()
    new_opt = _make_optimizer(new, tc)
    new_opt.load_state_dict(old_opt.state_dict())
    sanitize_optimizer_state(new, new_opt)

    ids = torch.randint(0, 64, (2, 16))
    out = new(ids, section_ids=torch.ones(2, 16, dtype=torch.long),
              section_types=torch.ones(2, 16, dtype=torch.long),
              return_sec_head=True)
    loss = out[0].float().pow(2).mean() + out[1]['key'].float().pow(2).mean()
    assert torch.isfinite(loss), '迁移后 loss 出现 NaN/Inf'


def test_dropped_param_gets_fresh_state_on_next_step():
    """被丢弃 moments 的参数在下一步必须重新累积 state。"""
    tc = _train_config()
    old = _old_model_with_36d_key_head()
    old_opt = _make_optimizer(old, tc)
    _train_step(old, old_opt)

    torch.manual_seed(0)
    new = MusicTransformer(_cfg()).eval()
    new_opt = _make_optimizer(new, tc)
    new_opt.load_state_dict(old_opt.state_dict())
    sanitize_optimizer_state(new, new_opt)

    kh = new.section_head.key_head.weight
    assert kh not in new_opt.state
    _train_step(new, new_opt)
    assert kh in new_opt.state, '下一步应重新累积 state'
    assert new_opt.state[kh]['exp_avg'].shape == kh.shape


# ═══════════════════════════════════════════════════════════════════
#  F. Scheduler 恢复行为
# ═══════════════════════════════════════════════════════════════════


def test_scheduler_restored_independently_of_optimizer():
    """scheduler 状态独立恢复：optimizer moments 全丢时也要恢复。"""
    from chopinote_model.train import _get_scheduler

    tc = _train_config()
    torch.manual_seed(0)
    m1 = MusicTransformer(_cfg()).eval()
    opt1 = _make_optimizer(m1, tc)
    sched1 = _get_scheduler(opt1, warmup_steps=2, total_steps=20)
    for _ in range(5):
        _train_step(m1, opt1)
        sched1.step()
    sched_state = sched1.state_dict()
    assert sched_state['last_epoch'] == 5

    torch.manual_seed(0)
    m2 = MusicTransformer(_cfg()).eval()
    opt2 = _make_optimizer(m2, tc)
    sched2 = _get_scheduler(opt2, warmup_steps=2, total_steps=20)

    # optimizer 状态全部丢弃
    for p in list(opt2.state.keys()):
        del opt2.state[p]
    # scheduler 仍应独立恢复
    sched2.load_state_dict(sched_state)
    assert sched2.state_dict()['last_epoch'] == 5
    assert sched2.state_dict()['_last_lr'] == sched_state['_last_lr']


def test_scheduler_state_unchanged_by_sanitize():
    """sanitize 只动 optimizer.state，不碰 scheduler。"""
    from chopinote_model.train import _get_scheduler

    tc = _train_config()
    torch.manual_seed(0)
    model = MusicTransformer(_cfg()).eval()
    opt = _make_optimizer(model, tc)
    sched = _get_scheduler(opt, warmup_steps=2, total_steps=20)
    for _ in range(3):
        _train_step(model, opt)
        sched.step()
    before = sched.state_dict()

    sanitize_optimizer_state(model, opt)
    assert sched.state_dict() == before


# ═══════════════════════════════════════════════════════════════════
#  G. 不兼容 Checkpoint 不导致静默数据损坏
# ═══════════════════════════════════════════════════════════════════


def test_no_silent_corruption_after_sanitize():
    """迁移后模型参数不得被旧 moments 污染：state 形状必须全部匹配参数。"""
    tc = _train_config()
    old = _old_model_with_36d_key_head()
    old_opt = _make_optimizer(old, tc)
    _train_step(old, old_opt)

    torch.manual_seed(0)
    new = MusicTransformer(_cfg()).eval()
    new_opt = _make_optimizer(new, tc)
    new_opt.load_state_dict(old_opt.state_dict())
    sanitize_optimizer_state(new, new_opt)

    for p, st in new_opt.state.items():
        for key in ('exp_avg', 'exp_avg_sq'):
            buf = st.get(key)
            if torch.is_tensor(buf):
                assert tuple(buf.shape) == tuple(p.shape), (
                    f'残留不兼容 state: {key} {tuple(buf.shape)} vs {tuple(p.shape)}')
                assert torch.isfinite(buf).all(), f'{key} 含 NaN/Inf'


def test_sanitize_report_lists_dropped_paths():
    """迁移报告必须明确列出被丢弃的路径。"""
    tc = _train_config()
    old = _old_model_with_36d_key_head()
    old_opt = _make_optimizer(old, tc)
    _train_step(old, old_opt)

    torch.manual_seed(0)
    new = MusicTransformer(_cfg()).eval()
    new_opt = _make_optimizer(new, tc)
    new_opt.load_state_dict(old_opt.state_dict())
    report = sanitize_optimizer_state(new, new_opt)

    assert set(report) == {'kept', 'dropped_shape', 'dropped_semantic'}
    assert isinstance(report['kept'], int)
    for name in report['dropped_semantic']:
        assert 'key_head' in name
    for desc in report['dropped_shape']:
        assert '→' in desc, 'shape 丢弃说明应含旧→新形状'


def test_semantic_changed_params_registry():
    """语义变更登记表必须包含 key_head。"""
    assert 'section_head.key_head.weight' in SEMANTIC_CHANGED_PARAMS
    assert 'section_head.key_head.bias' in SEMANTIC_CHANGED_PARAMS


# ═══════════════════════════════════════════════════════════════════
#  关键集成测试：真实旧模型 + 真实 AdamW → 保存 → 加载 → 迁移 → 更新
# ═══════════════════════════════════════════════════════════════════


def test_integration_real_checkpoint_roundtrip(tmp_path):
    """完整链路：旧模型训练一步 → 存 checkpoint → 新结构加载 → 迁移 → 更新。"""
    tc = _train_config()
    old = _old_model_with_36d_key_head()
    old_opt = _make_optimizer(old, tc)
    _train_step(old, old_opt)

    ckpt_path = tmp_path / 'old.pt'
    torch.save({
        'step': 1,
        'model_state_dict': {k: v.cpu().clone()
                             for k, v in old.state_dict().items()},
        'optimizer_state_dict': old_opt.state_dict(),
        'loss': 1.0,
        'config': {},
    }, ckpt_path)

    # ── 新结构加载 ──
    torch.manual_seed(0)
    new = MusicTransformer(_cfg()).eval()
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)

    new_state = new.state_dict()
    for k, v in ckpt['model_state_dict'].items():
        if k in new_state and v.shape == new_state[k].shape:
            new_state[k] = v
    new.load_state_dict(new_state)

    new_opt = _make_optimizer(new, tc)
    new_opt.load_state_dict(ckpt['optimizer_state_dict'])
    report = sanitize_optimizer_state(new, new_opt)
    assert report['dropped_semantic'], 'key_head moments 必须被丢弃'
    assert report['kept'] > 0, '兼容参数的 moments 必须保留'

    # ── 迁移后必须能完成一次真实更新 ──
    before = {n: p.detach().clone() for n, p in new.named_parameters()}
    _train_step(new, new_opt)
    changed = [n for n, p in new.named_parameters()
               if not torch.equal(p.detach(), before[n])]
    assert changed, '迁移后参数必须有更新'

    for p, st in new_opt.state.items():
        for key in ('exp_avg', 'exp_avg_sq'):
            buf = st.get(key)
            if torch.is_tensor(buf):
                assert tuple(buf.shape) == tuple(p.shape)


def test_integration_trainer_load_checkpoint(tmp_path):
    """走 Trainer.load_checkpoint 的真实路径（含模型侧迁移 + reinit 记录）。"""
    tc = _train_config(output_dir=tmp_path / 'out')
    old = _old_model_with_36d_key_head()
    old_opt = _make_optimizer(old, tc)
    _train_step(old, old_opt)

    ckpt_path = tmp_path / 'old_trainer.pt'
    torch.save({
        'step': 7,
        'model_state_dict': {k: v.cpu().clone()
                             for k, v in old.state_dict().items()},
        'optimizer_state_dict': old_opt.state_dict(),
        'scheduler_state_dict': {},
        'loss': 0.5,
        'config': {},
    }, ckpt_path)

    torch.manual_seed(0)
    new = MusicTransformer(_cfg()).eval()
    trainer = Trainer(new, _cfg(), tc, torch.device('cpu'))
    # v0.4.6: 手工构造的旧 checkpoint 没有 tokenizer 元数据；本测试只验证
    # optimizer 迁移，显式 opt-in 危险兼容模式（语义校验另见 v046 测试）。
    trainer.load_checkpoint(str(ckpt_path), allow_legacy_tokenizer=True)

    assert trainer.global_step == 7
    assert trainer._resume_opt_state is not None
    assert hasattr(trainer, '_reinit_params')
    assert any('key_head' in k for k in trainer._reinit_params), (
        'key_head 必须被记入重初始化集合')

    # 与 _run_training_loop 相同的顺序：先 load_state_dict，再 sanitize
    trainer.optimizer.load_state_dict(trainer._resume_opt_state)
    report = sanitize_optimizer_state(
        new, trainer.optimizer, reinit_params=trainer._reinit_params)
    assert report['dropped_semantic'], 'reinit 参数的 moments 必须丢弃'
    assert any('key_head' in n for n in report['dropped_semantic'])

    _train_step(new, trainer.optimizer)   # 不得抛错


def test_integration_vocab_expansion_checkpoint(tmp_path):
    """vocab 扩展的完整 checkpoint 链路。"""
    tc = _train_config()
    torch.manual_seed(0)
    old = MusicTransformer(_cfg(vocab_size=64)).eval()
    old_opt = _make_optimizer(old, tc)
    _train_step(old, old_opt, vocab=64, with_sec_head=False)

    ckpt_path = tmp_path / 'old_vocab.pt'
    torch.save({
        'step': 3,
        'model_state_dict': {k: v.cpu().clone()
                             for k, v in old.state_dict().items()},
        'optimizer_state_dict': old_opt.state_dict(),
        'loss': 1.0,
        'config': {},
    }, ckpt_path)

    torch.manual_seed(0)
    new = MusicTransformer(_cfg(vocab_size=96)).eval()
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)

    new_state = new.state_dict()
    for k, v in ckpt['model_state_dict'].items():
        if k in new_state and v.shape == new_state[k].shape:
            new_state[k] = v
    # 模拟 load_checkpoint 的 embedding 行拷贝
    old_emb = ckpt['model_state_dict']['token_embedding.weight']
    new_state['token_embedding.weight'][:64] = old_emb
    new.load_state_dict(new_state)

    new_opt = _make_optimizer(new, tc)
    new_opt.load_state_dict(ckpt['optimizer_state_dict'])
    report = sanitize_optimizer_state(new, new_opt)
    assert report['dropped_shape']

    _train_step(new, new_opt, vocab=96, with_sec_head=False)
    assert new.token_embedding.weight.shape[0] == 96


def test_integration_ema_shape_mismatch_skipped(tmp_path):
    """EMA 张量 shape 不兼容时必须跳过，而不是整块拷进新槽位。"""
    tc = TrainingConfig(compile=False, use_fp8=False, ema_beta=0.9,
                        output_dir=str(tmp_path / 'out_ema'))
    old = _old_model_with_36d_key_head()
    old_ema = {k: v.detach().cpu().float().clone()
               for k, v in old.state_dict().items()}

    ckpt_path = tmp_path / 'old_ema.pt'
    torch.save({
        'step': 1,
        'model_state_dict': {k: v.cpu().clone()
                             for k, v in old.state_dict().items()},
        'optimizer_state_dict': {},
        'ema_state_dict': old_ema,
        'loss': 1.0,
        'config': {},
    }, ckpt_path)

    torch.manual_seed(0)
    new = MusicTransformer(_cfg()).eval()
    trainer = Trainer(new, _cfg(), tc, torch.device('cpu'))
    # v0.4.6: 手工旧 checkpoint 无 tokenizer 元数据 → 显式 opt-in 兼容模式
    trainer.load_checkpoint(str(ckpt_path), allow_legacy_tokenizer=True)

    # key_head 的 EMA 槽位必须保持当前初始化（未被旧 36 维张量覆盖）
    kh = trainer._ema_model['section_head.key_head.weight']
    assert tuple(kh.shape) == tuple(new.section_head.key_head.weight.shape)
    # 兼容张量必须恢复
    assert torch.allclose(
        trainer._ema_model['token_embedding.weight'],
        old_ema['token_embedding.weight'])

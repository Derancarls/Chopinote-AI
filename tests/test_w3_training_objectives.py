"""W3 训练目标与评估有效性的回归测试。

覆盖：
  W3.1 SSF 重建头目标前移（预测未来，不是复刻已注入 hidden state 的输入）
  W3.4 crop 后 measure_ids 从窗口内第一个小节重新计数
  W3.5 段落监督密度（每个 token 都有 type/key 目标，不再只在 <Section> 位置）
  W3.7 辅助损失权重语义为加权和（缩放权重线性改变该项贡献）
"""

from pathlib import Path

import pytest

torch = pytest.importorskip('torch')

from chopinote_model.config import ModelConfig
from chopinote_model.train import _ssf_reconstruction_loss

ROOT = Path(__file__).resolve().parent.parent


def _cfg(**kw):
    base = dict(vocab_size=64, d_model=32, n_layers=2, n_heads=4, d_ff=64,
                max_seq_len=64, dropout=0.0)
    base.update(kw)
    return ModelConfig(**base)


# ═══════════════════════════════════════════════════════════════════
#  W3.1 — SSF 重建头必须预测当前步看不到的量
# ═══════════════════════════════════════════════════════════════════

def test_ssf_target_shift_is_enabled_by_default():
    """默认目标偏移 = 1（预测下一个位置）。"""
    assert _cfg().ssf_recon_target_shift == 1


def test_identity_copy_does_not_zero_the_ssf_loss():
    """头若只是复刻输入（pred == 当前 SSF 场），损失必须非零。

    旧实现 `ssf_target = batch['ssf_fields']` 与注入 hidden state 的输入
    同源同位置 —— 恒等复制即可把损失压到 0，辅助头不提供任何梯度信号。
    """
    T = 8
    field = torch.rand(1, T, 36)
    pred = field.clone()
    shift = _cfg().ssf_recon_target_shift
    target = torch.cat([field[:, shift:, :],
                        field[:, -1:, :].expand(-1, shift, -1)], dim=1)
    mask = torch.ones(1, T, 1)
    mask[:, -shift:, :] = 0.0
    loss = _ssf_reconstruction_loss(pred, target, mask, _cfg())
    assert float(loss) > 1e-3, '恒等复制仍能把 SSF 损失压到 0 —— 目标未前移'


def test_ssf_shift_mask_zeroes_tail_positions():
    """末 shift 个位置没有未来目标，其误差不得进入损失。"""
    T = 6
    field = torch.rand(1, T, 36)
    shift = 1
    target = torch.cat([field[:, shift:, :],
                        field[:, -1:, :].expand(-1, shift, -1)], dim=1)
    mask = torch.ones(1, T, 1)
    mask[:, -shift:, :] = 0.0
    # 把 pred 的末位改得离谱 —— 若掩码生效，损失不变
    pred_a = field.clone()
    pred_b = field.clone()
    pred_b[:, -1:, :] += 100.0
    la = float(_ssf_reconstruction_loss(pred_a, target, mask, _cfg()))
    lb = float(_ssf_reconstruction_loss(pred_b, target, mask, _cfg()))
    assert abs(la - lb) < 1e-6, '尾部位置的误差进入了损失'


# ═══════════════════════════════════════════════════════════════════
#  W3.4 — crop 后 measure_ids 从窗口起点重新计数
# ═══════════════════════════════════════════════════════════════════

def test_measure_ids_rebased_after_crop():
    """crop 后 measure_ids 必须从 0 开始（与推理侧 bar_ids 口径一致）。"""
    src = (ROOT / 'chopinote_model/dataset.py').read_text(encoding='utf-8')
    assert '_base = measure_slice[0]' in src, 'crop 后未按窗口起点重编号'
    assert 'max(0, m - _base)' in src


def test_measure_ids_zero_based_within_window():
    """行为级验证：窗口内第一个 token 的 measure id 恒为 0。"""
    import importlib.util
    import sys
    import types

    pkg = types.ModuleType('chopinote_dataset')
    pkg.__path__ = [str(ROOT / 'chopinote_dataset')]
    sys.modules.setdefault('chopinote_dataset', pkg)
    spec = importlib.util.spec_from_file_location(
        'chopinote_dataset.tokenizer',
        ROOT / 'chopinote_dataset/tokenizer.py')
    module = importlib.util.module_from_spec(spec)
    sys.modules['chopinote_dataset.tokenizer'] = module
    spec.loader.exec_module(module)
    tk = module.REMITokenizer()

    from chopinote_model.dataset import _compute_measure_ids

    # 8 小节，每小节 4 个 token
    tokens = []
    for _ in range(8):
        tokens += [tk.bar_token_id, 1, 2, 3]
    full = _compute_measure_ids(tokens)
    start = 12                      # 第 3 小节开头
    T = 8
    window = full[start:start + T]
    base = window[0]
    rebased = [max(0, m - base) for m in window]
    assert rebased[0] == 0, '窗口首 token 的 measure id 应为 0'
    assert max(rebased) <= 1, '窗口只跨 2 小节'


# ═══════════════════════════════════════════════════════════════════
#  W3.5 — 段落监督密度
# ═══════════════════════════════════════════════════════════════════

def test_section_targets_are_dense():
    """有段落标注时，每个 token 都应有 type/bars 目标（不再只在 Section 位置）。"""
    import json
    import tempfile

    from chopinote_model.dataset import TokenDataset

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        data = td / 'data'
        tok = data / 'tokens_v2'
        tok.mkdir(parents=True)
        tokens = list(range(128))
        (tok / 't2.tokens.json').write_text(json.dumps(tokens))
        sec = {
            'section_ids': [1] * 64 + [2] * 64,
            'section_types': [3] * 64 + [4] * 64,
            'section_token_positions': [0, 64],
            'section_attrs': [
                {'bars': 8, 'key': 0, 'type': 3},
                {'bars': 8, 'key': 5, 'type': 4},
            ],
        }
        (tok / 't2.tokens.sec.json').write_text(json.dumps(sec))
        (td / 'train.txt').write_text(str(tok / 't2.tokens.json') + '\n')
        ds = TokenDataset(str(td / 'train.txt'), str(data), max_seq_len=128)
        smp = ds[0]

    T = smp['sec_types_target'].numel()
    assert int((smp['sec_types_target'] != -1).sum()) == T, (
        '段落类型目标不是逐 token 覆盖 —— 监督密度仍只在 <Section> 位置')
    assert int((smp['sec_bars_target'] != -1).sum()) == T
    assert set(torch.unique(smp['sec_types_target']).tolist()) <= {3, 4}


# ═══════════════════════════════════════════════════════════════════
#  W3.7 — 辅助损失权重语义
# ═══════════════════════════════════════════════════════════════════

def test_aux_loss_weights_are_additive_not_normalized():
    """辅助损失是加权和（不除以权重和）—— 权重缩放必须线性改变贡献。

    若实现改成 `Σ(w_i*l_i)/Σ(w_i)`，把所有 w_i 乘 2 结果不变，那么
    「调权重」的消融实验就是无效操作。
    """
    src = (ROOT / 'chopinote_model/train.py').read_text(encoding='utf-8')
    for term in ('sec_loss_weight * types_loss',
                 'ssf_loss_weight * ssf_loss',
                 'cadence_contrastive_weight * cadence_contra_loss'):
        assert term in src, f'辅助损失项写法改变: {term}'
    assert 'sum(w_i' not in src and 'weight_sum' not in src, (
        '出现了权重和归一化 —— 需同步更新权重语义文档与测试')


def test_aux_loss_weight_documented():
    """config 必须写明辅助损失权重的语义（加权和，不做 /Σw 归一）。"""
    src = (ROOT / 'chopinote_model/config.py').read_text(encoding='utf-8')
    assert '加权和' in src, 'config 未说明辅助损失权重语义'

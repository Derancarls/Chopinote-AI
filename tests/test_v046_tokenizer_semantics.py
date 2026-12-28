"""v0.4.6 — Checkpoint Tokenizer 语义分级、迁移与拒绝策略测试。

覆盖：
- 四种 tokenizer 元数据等级：new / old / legacy / inconsistent
- 同规模重排、增 token、删 token、尾部追加（按 token 名迁移，而非行号）
- legacy（无映射）默认拒绝；显式 opt-in 危险兼容模式仅允许形状相同
- 迁移后 embedding 与输出投影（lm_head，tied）语义逐 token 一致
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip('torch')

from chopinote_model.checkpoint import (
    LEGACY_TOKENIZER_ENV,
    classify_tokenizer_metadata,
    migrate_tokenizer_state,
    token_migration_kind,
    vocab_map_hash,
)
from chopinote_model.config import ModelConfig, TrainingConfig
from chopinote_model.model import MusicTransformer
from chopinote_model.train import Trainer


class FakeTokenizer:
    """最小 tokenizer 替身：只提供语义校验/迁移所需的映射与指纹。"""

    def __init__(self, mapping: dict[int, str]):
        self.mapping = {int(k): v for k, v in mapping.items()}

    def id_to_token_map(self):
        return dict(self.mapping)

    def vocab_hash(self):
        return vocab_map_hash(self.mapping)

    def vocab_fingerprint(self):
        return {'vocab_size': len(self.mapping),
                'vocab_hash': self.vocab_hash()}


def _cfg(vocab: int):
    return ModelConfig(vocab_size=vocab, d_model=16, n_layers=1, n_heads=2,
                       d_ff=32, max_seq_len=32, dropout=0.0)


def _trainer(tmp_path, vocab_map, *, name='t'):
    cfg = _cfg(len(vocab_map))
    tc = TrainingConfig(compile=False, use_fp8=False, ema_beta=0.0,
                        output_dir=str(tmp_path / f'out_{name}'),
                        log_dir=str(tmp_path / f'logs_{name}'),
                        logging_steps=1, eval_steps=0, save_steps=0)
    torch.manual_seed(0)
    model = MusicTransformer(cfg)
    return Trainer(model, cfg, tc, torch.device('cpu'),
                   tokenizer=FakeTokenizer(vocab_map))


def _ckpt(trainer, vocab_map, *, with_vocab=True, with_fp=True):
    state = {k: v.detach().cpu().clone()
             for k, v in trainer.model.state_dict().items()}
    ckpt = {
        'step': 1,
        'model_state_dict': state,
        'optimizer_state_dict': {},
        'scheduler_state_dict': {},
        'loss': 1.0,
        'config': {},
    }
    if with_vocab:
        ckpt['tokenizer_vocab'] = {int(k): v for k, v in vocab_map.items()}
    if with_fp:
        ckpt['tokenizer_fingerprint'] = {
            'vocab_size': len(vocab_map),
            'vocab_hash': vocab_map_hash(vocab_map),
        }
    return ckpt


def _save(tmp_path, ckpt, name):
    p = tmp_path / f'{name}.pt'
    torch.save(ckpt, p)
    return p


# ═══════════════════════════════════════════════════════════════════
#  1. 元数据分级
# ═══════════════════════════════════════════════════════════════════

def test_classify_new_old_legacy_inconsistent():
    cur = {0: 'A', 1: 'B', 2: 'C'}
    cur_hash = vocab_map_hash(cur)

    new = {'tokenizer_vocab': dict(cur),
           'tokenizer_fingerprint': {'vocab_size': 3, 'vocab_hash': cur_hash}}
    cls = classify_tokenizer_metadata(new, cur, current_vocab_hash=cur_hash,
                                      old_rows=3, new_rows=3)
    assert cls['status'] == 'new' and cls['kind'] == 'identical'

    old_vocab_only = {'tokenizer_vocab': dict(cur)}
    cls = classify_tokenizer_metadata(old_vocab_only, cur,
                                      current_vocab_hash=cur_hash,
                                      old_rows=3, new_rows=3)
    assert cls['status'] == 'old' and cls['kind'] == 'identical'

    fp_only = {'tokenizer_fingerprint': {'vocab_hash': cur_hash}}
    cls = classify_tokenizer_metadata(fp_only, cur, current_vocab_hash=cur_hash,
                                      old_rows=3, new_rows=3)
    assert cls['status'] == 'old' and cls['kind'] == 'identical'

    legacy = {}
    cls = classify_tokenizer_metadata(legacy, cur, current_vocab_hash=cur_hash,
                                      old_rows=3, new_rows=3)
    assert cls['status'] == 'legacy' and cls['kind'] == 'unknown'

    inconsistent = {
        'tokenizer_vocab': dict(cur),
        'tokenizer_fingerprint': {'vocab_size': 3, 'vocab_hash': 'deadbeef'},
    }
    cls = classify_tokenizer_metadata(inconsistent, cur,
                                      current_vocab_hash=cur_hash,
                                      old_rows=3, new_rows=3)
    assert cls['status'] == 'inconsistent'


def test_token_migration_kinds_add_delete_reorder():
    old = {0: 'A', 1: 'B', 2: 'C'}
    # 同规模重排
    assert token_migration_kind(old, {0: 'A', 1: 'C', 2: 'B'}, 3, 3)['kind'] == 'reorder'
    # 尾部追加
    assert token_migration_kind(old, {**old, 3: 'D'}, 3, 4)['kind'] == 'append'
    # 中间插入（新增 token 且后续 ID 偏移）
    assert token_migration_kind(old, {0: 'A', 1: 'X', 2: 'B', 3: 'C'},
                                3, 4)['kind'] == 'reorder'
    # 删除 token
    assert token_migration_kind(old, {0: 'A', 1: 'C'}, 3, 2)['kind'] == 'reorder'


# ═══════════════════════════════════════════════════════════════════
#  2. 迁移后的语义一致性（embedding 与 lm_head 逐 token 校验）
# ═══════════════════════════════════════════════════════════════════

def _row_by_token(weight, vocab, token):
    for tid, name in vocab.items():
        if name == token:
            return weight[tid]
    raise AssertionError(f'token {token!r} 不在词表中')


def test_reorder_same_size_migrates_by_token_name(tmp_path):
    old_map = {0: 'A', 1: 'B', 2: 'C', 3: 'D'}
    new_map = {0: 'A', 1: 'C', 2: 'B', 3: 'D'}
    src = _trainer(tmp_path, old_map, name='src')
    ckpt = _ckpt(src, old_map)
    old_state = {k: v.clone() for k, v in ckpt['model_state_dict'].items()}
    path = _save(tmp_path, ckpt, 'reorder')

    dst = _trainer(tmp_path, new_map, name='dst')
    dst.load_checkpoint(str(path))
    emb = dst.model.token_embedding.weight
    head = dst.model.lm_head.weight
    for tok in ('A', 'B', 'C', 'D'):
        old_row = _row_by_token(old_state['token_embedding.weight'], old_map, tok)
        new_row = _row_by_token(emb, new_map, tok)
        assert torch.allclose(new_row, old_row), f'token {tok} embedding 语义错位'
        head_row = _row_by_token(head, new_map, tok)
        assert torch.allclose(head_row, old_row), f'token {tok} lm_head 语义错位'
    assert emb.data_ptr() == head.data_ptr(), 'tied 权重不再共享存储'


def test_added_token_keeps_new_init_not_old_row(tmp_path):
    old_map = {0: 'A', 1: 'B', 2: 'C'}
    new_map = {0: 'A', 1: 'X', 2: 'B', 3: 'C'}  # 中间插入 X
    src = _trainer(tmp_path, old_map, name='src')
    ckpt = _ckpt(src, old_map)
    old_state = {k: v.clone() for k, v in ckpt['model_state_dict'].items()}
    path = _save(tmp_path, ckpt, 'insert')

    dst = _trainer(tmp_path, new_map, name='dst')
    init_new = dst.model.token_embedding.weight.detach().clone()
    dst.load_checkpoint(str(path))
    emb = dst.model.token_embedding.weight

    for tok in ('A', 'B', 'C'):
        assert torch.allclose(_row_by_token(emb, new_map, tok),
                              _row_by_token(old_state['token_embedding.weight'],
                                            old_map, tok))
    # 新 token X 必须是模型当前初始化，而不是旧词表某一行（行号复制会塞入 B）
    assert torch.allclose(emb[1], init_new[1])
    assert not torch.allclose(emb[1], old_state['token_embedding.weight'][1])


def test_deleted_token_and_vocab_shrink(tmp_path):
    old_map = {0: 'A', 1: 'B', 2: 'C', 3: 'D'}
    new_map = {0: 'A', 1: 'C'}
    src = _trainer(tmp_path, old_map, name='src')
    ckpt = _ckpt(src, old_map)
    old_state = {k: v.clone() for k, v in ckpt['model_state_dict'].items()}
    path = _save(tmp_path, ckpt, 'shrink')

    dst = _trainer(tmp_path, new_map, name='dst')
    dst.load_checkpoint(str(path))
    emb = dst.model.token_embedding.weight
    for tok in ('A', 'C'):
        assert torch.allclose(_row_by_token(emb, new_map, tok),
                              _row_by_token(old_state['token_embedding.weight'],
                                            old_map, tok))


def test_vocab_expansion_append(tmp_path):
    old_map = {0: 'A', 1: 'B'}
    new_map = {0: 'A', 1: 'B', 2: 'C', 3: 'D'}
    src = _trainer(tmp_path, old_map, name='src')
    ckpt = _ckpt(src, old_map)
    old_state = {k: v.clone() for k, v in ckpt['model_state_dict'].items()}
    path = _save(tmp_path, ckpt, 'append')

    dst = _trainer(tmp_path, new_map, name='dst')
    init_new = dst.model.token_embedding.weight.detach().clone()
    dst.load_checkpoint(str(path))
    emb = dst.model.token_embedding.weight
    assert torch.allclose(emb[:2], old_state['token_embedding.weight'])
    assert torch.allclose(emb[2:], init_new[2:])


def test_identical_tokenizer_roundtrip(tmp_path):
    m = {0: 'A', 1: 'B', 2: 'C'}
    src = _trainer(tmp_path, m, name='src')
    ckpt = _ckpt(src, m)
    path = _save(tmp_path, ckpt, 'same')
    dst = _trainer(tmp_path, m, name='dst')
    dst.load_checkpoint(str(path))
    assert torch.allclose(dst.model.token_embedding.weight,
                          src.model.token_embedding.weight)


def test_mtp_heads_are_migrated_too(tmp_path):
    old_map = {0: 'A', 1: 'B', 2: 'C'}
    new_map = {0: 'A', 2: 'B', 1: 'C'}  # B <-> C 交换
    cfg_old = ModelConfig(vocab_size=3, d_model=16, n_layers=1, n_heads=2,
                          d_ff=32, max_seq_len=32, dropout=0.0, num_mtp_heads=1)
    tc = TrainingConfig(compile=False, use_fp8=False, ema_beta=0.0,
                        output_dir=str(tmp_path / 'o1'),
                        log_dir=str(tmp_path / 'l1'))
    torch.manual_seed(0)
    old_model = MusicTransformer(cfg_old)
    with torch.no_grad():
        old_model.mtp_heads[0].weight.copy_(
            torch.arange(3 * 16, dtype=torch.float32).reshape(3, 16))
    ckpt = {
        'step': 1,
        'model_state_dict': {k: v.detach().cpu().clone()
                             for k, v in old_model.state_dict().items()},
        'optimizer_state_dict': {}, 'scheduler_state_dict': {},
        'loss': 1.0, 'config': {},
        'tokenizer_vocab': old_map,
        'tokenizer_fingerprint': {'vocab_size': 3,
                                  'vocab_hash': vocab_map_hash(old_map)},
    }
    path = _save(tmp_path, ckpt, 'mtp')
    cfg_new = ModelConfig(vocab_size=3, d_model=16, n_layers=1, n_heads=2,
                          d_ff=32, max_seq_len=32, dropout=0.0, num_mtp_heads=1)
    torch.manual_seed(1)
    new_model = MusicTransformer(cfg_new)
    trainer = Trainer(new_model, cfg_new, tc, torch.device('cpu'),
                      tokenizer=FakeTokenizer(new_map))
    trainer.load_checkpoint(str(path))
    w = trainer.model.mtp_heads[0].weight
    # old id 1 = B, old id 2 = C；new id 2 = B, new id 1 = C
    assert torch.allclose(w[2], ckpt['model_state_dict']['mtp_heads.0.weight'][1])
    assert torch.allclose(w[1], ckpt['model_state_dict']['mtp_heads.0.weight'][2])


# ═══════════════════════════════════════════════════════════════════
#  3. legacy 拒绝 / opt-in / inconsistent
# ═══════════════════════════════════════════════════════════════════

def test_legacy_missing_vocab_refuses_silent_load(tmp_path, monkeypatch):
    m = {0: 'A', 1: 'B'}
    src = _trainer(tmp_path, m, name='src')
    ckpt = _ckpt(src, m, with_vocab=False, with_fp=False)
    path = _save(tmp_path, ckpt, 'legacy')
    monkeypatch.delenv(LEGACY_TOKENIZER_ENV, raising=False)

    dst = _trainer(tmp_path, m, name='dst')
    with pytest.raises(RuntimeError, match='拒绝加载'):
        dst.load_checkpoint(str(path))


def test_legacy_opt_in_warns_and_loads_same_shape(tmp_path):
    m = {0: 'A', 1: 'B'}
    src = _trainer(tmp_path, m, name='src')
    ckpt = _ckpt(src, m, with_vocab=False, with_fp=False)
    path = _save(tmp_path, ckpt, 'legacy')
    dst = _trainer(tmp_path, m, name='dst')
    dst.load_checkpoint(str(path), allow_legacy_tokenizer=True)
    assert dst._tokenizer_migration_report['legacy_opt_in'] is True
    assert dst._tokenizer_migration_report['status'] == 'legacy'
    assert torch.allclose(dst.model.token_embedding.weight,
                          src.model.token_embedding.weight)


def test_legacy_opt_in_still_rejects_shape_change(tmp_path):
    old_map = {0: 'A', 1: 'B'}
    new_map = {0: 'A', 1: 'B', 2: 'C'}
    src = _trainer(tmp_path, old_map, name='src')
    ckpt = _ckpt(src, old_map, with_vocab=False, with_fp=False)
    path = _save(tmp_path, ckpt, 'legacy_shape')
    dst = _trainer(tmp_path, new_map, name='dst')
    with pytest.raises(RuntimeError, match='拒绝加载'):
        dst.load_checkpoint(str(path), allow_legacy_tokenizer=True)


def test_inconsistent_metadata_rejected_even_with_opt_in(tmp_path):
    m = {0: 'A', 1: 'B'}
    src = _trainer(tmp_path, m, name='src')
    ckpt = _ckpt(src, m)
    ckpt['tokenizer_fingerprint'] = {'vocab_size': 2, 'vocab_hash': '0000'}
    path = _save(tmp_path, ckpt, 'inconsistent')
    dst = _trainer(tmp_path, m, name='dst')
    with pytest.raises(RuntimeError, match='拒绝加载'):
        dst.load_checkpoint(str(path), allow_legacy_tokenizer=True)


def test_fingerprint_only_mismatch_is_not_trusted(tmp_path):
    """只有指纹且与当前不一致（没有 token 映射）→ 不能验证语义，默认拒绝。"""
    m = {0: 'A', 1: 'B'}
    src = _trainer(tmp_path, m, name='src')
    ckpt = _ckpt(src, m, with_vocab=False, with_fp=False)
    ckpt['tokenizer_fingerprint'] = {'vocab_hash': 'otherhash'}
    path = _save(tmp_path, ckpt, 'fp_mismatch')
    dst = _trainer(tmp_path, m, name='dst')
    with pytest.raises(RuntimeError, match='拒绝加载'):
        dst.load_checkpoint(str(path))


def test_tied_weights_disagreement_rejected(tmp_path):
    m = {0: 'A', 1: 'B'}
    src = _trainer(tmp_path, m, name='src')
    ckpt = _ckpt(src, m)
    ckpt['model_state_dict']['lm_head.weight'] = (
        ckpt['model_state_dict']['lm_head.weight'] + 1.0)
    path = _save(tmp_path, ckpt, 'tied_bad')
    dst = _trainer(tmp_path, m, name='dst')
    with pytest.raises(RuntimeError, match='拒绝加载'):
        dst.load_checkpoint(str(path))


def test_migrate_tokenizer_state_directly_reports_semantics(tmp_path):
    """直接调用 migrate_tokenizer_state：返回迁移统计与语义状态。"""
    old_map = {0: 'A', 1: 'B', 2: 'C'}
    new_map = {0: 'C', 1: 'A', 2: 'B'}
    ckpt = {
        'tokenizer_vocab': old_map,
        'tokenizer_fingerprint': {'vocab_size': 3,
                                  'vocab_hash': vocab_map_hash(old_map)},
    }
    old_w = torch.tensor([[1.0], [2.0], [3.0]])
    model_state = {
        'token_embedding.weight': torch.zeros(3, 1),
        'lm_head.weight': torch.zeros(3, 1),
    }
    rep = migrate_tokenizer_state(
        {'token_embedding.weight': old_w, 'lm_head.weight': old_w.clone()},
        model_state, ckpt, FakeTokenizer(new_map))
    assert rep['status'] == 'new'
    assert rep['kind'] == 'reorder'
    assert rep['keys']['token_embedding.weight']['migrated'] == 3
    # new id 0 = C(旧 2), 1 = A(旧 0), 2 = B(旧 1)
    emb = model_state['token_embedding.weight']
    assert emb[0, 0].item() == 3.0
    assert emb[1, 0].item() == 1.0
    assert emb[2, 0].item() == 2.0
    # lm_head 与 embedding 指向同一份迁移结果
    assert torch.equal(model_state['lm_head.weight'], emb)

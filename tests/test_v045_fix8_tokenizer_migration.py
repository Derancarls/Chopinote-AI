"""v0.4.5-fix8 P1-01: Checkpoint Token ID 语义迁移。

## 修复的问题

`Trainer.load_checkpoint` 在 embedding / lm_head 形状不同时按「行号前缀」
复制：

    new_emb[:copy_rows] = old_emb[:copy_rows]

但词表变动**不一定是尾部追加**。v0.4.5 把声部槽 4→8，`<Voice N>` 与紧随
其后的 `<Note_ON ...>` 等 token 的 ID 整体后移 —— 旧 ID 与新 ID 语义不同，
按行复制等于把 A token 的向量塞给 B token，而且**静默成功**。

现在：
  - checkpoint 保存完整 `tokenizer_vocab`（id→token 映射）与
    `tokenizer_fingerprint`（含 `vocab_hash`）；
  - 加载时先判定迁移类型（identical / append / reorder）；
  - reorder 时按 **token 名**逐行搬运，不再按行号；
  - 没有映射且形状不同 → 拒绝加载（`RuntimeError`），不再侥幸复制。
"""

import pytest

torch = pytest.importorskip('torch')

from chopinote_model.config import ModelConfig, TrainingConfig
from chopinote_model.model import MusicTransformer
from chopinote_model.train import Trainer

from chopinote_dataset.tokenizer import REMITokenizer

# checkpoint 词表用**真实** tokenizer 的词表（前 N 项）—— 加载路径会拿当前
# tokenizer 的映射逐 token 匹配，合成假词表一行都匹配不上（那本身也是一种
# 保护：no_overlap 会被判为失败）。
_REAL_MAP = None


def _real_vocab(n: int) -> dict:
    global _REAL_MAP
    if _REAL_MAP is None:
        _REAL_MAP = REMITokenizer().id_to_token_map()
    return {i: _REAL_MAP[i] for i in range(n)}


def _cfg(**kw):
    base = dict(vocab_size=64, d_model=32, n_layers=2, n_heads=4, d_ff=64,
                max_seq_len=64, dropout=0.0)
    base.update(kw)
    return ModelConfig(**base)


def _train_config(tmp_path):
    return TrainingConfig(compile=False, use_fp8=False, ema_beta=0.0,
                          output_dir=str(tmp_path))


def _trainer(tmp_path, vocab_size=64, tokenizer=None):
    cfg = _cfg(vocab_size=vocab_size)
    tc = _train_config(tmp_path)
    torch.manual_seed(0)
    model = MusicTransformer(cfg).eval()
    return Trainer(model, cfg, tc, torch.device('cpu'), tokenizer=tokenizer)


def _save_ckpt(path, trainer, vocab=None, extra=None):
    ckpt = {
        'step': 1,
        'model_state_dict': {k: v.detach().cpu().clone()
                             for k, v in trainer.model.state_dict().items()},
        'optimizer_state_dict': {},
        'scheduler_state_dict': {},
        'loss': 1.0,
        'config': {},
    }
    if vocab is not None:
        ckpt['tokenizer_vocab'] = vocab
        ckpt['tokenizer_fingerprint'] = {'vocab_hash': 'testhash'}
    if extra:
        ckpt.update(extra)
    torch.save(ckpt, path)
    return path


# ═══════════════════════════════════════════════════════════════════
#  1. 相同 tokenizer 正常加载
# ═══════════════════════════════════════════════════════════════════

def test_same_tokenizer_checkpoint_loads(tmp_path):
    """词表完全一致时 checkpoint 正常加载，权重逐元素一致。"""
    src = _trainer(tmp_path / 'a', vocab_size=64)
    vocab = _real_vocab(64)
    path = _save_ckpt(tmp_path / 'same.pt', src, vocab=vocab,
                      extra={'tokenizer_fingerprint': {'vocab_hash': 'h1'}})

    dst = _trainer(tmp_path / 'b', vocab_size=64)
    dst.load_checkpoint(str(path))
    assert torch.allclose(dst.model.token_embedding.weight,
                          src.model.token_embedding.weight)


def test_identical_vocab_kind(tmp_path):
    """token_migration_kind 对完全一致的词表返回 identical。"""
    from chopinote_model.checkpoint import token_migration_kind

    vocab = {i: f'tok{i}' for i in range(10)}
    kind = token_migration_kind(vocab, vocab, 10, 10)
    assert kind['kind'] == 'identical'


# ═══════════════════════════════════════════════════════════════════
#  2. 尾部追加（token 数量变化但旧 ID 保持一致）
# ═══════════════════════════════════════════════════════════════════

def test_append_vocab_kind(tmp_path):
    """纯尾部追加时 kind == append（旧 ID 语义未变）。"""
    from chopinote_model.checkpoint import token_migration_kind

    old = {i: f'tok{i}' for i in range(10)}
    new = {i: f'tok{i}' for i in range(20)}
    kind = token_migration_kind(old, new, 10, 20)
    assert kind['kind'] == 'append'


def test_append_keeps_old_rows(tmp_path):
    """尾部追加：旧行按原 ID 位置迁移，新行保持初始化。"""
    from chopinote_model.checkpoint import migrate_embedding_rows

    torch.manual_seed(0)
    old_w = torch.randn(10, 8)
    new_w = torch.zeros(20, 8)
    old_vocab = {i: f'tok{i}' for i in range(10)}
    new_vocab = {i: f'tok{i}' for i in range(20)}

    res = migrate_embedding_rows(old_w, new_w, old_vocab, new_vocab)
    assert res['kind'] == 'append'
    assert res['migrated'] == 10
    assert torch.allclose(new_w[:10], old_w), '旧行必须按原位置保留'


# ═══════════════════════════════════════════════════════════════════
#  3. 中间插入导致 ID 偏移（核心风险场景）
# ═══════════════════════════════════════════════════════════════════

def test_reorder_vocab_kind(tmp_path):
    """中间插入 token → kind == reorder（必须按 token 名迁移）。"""
    from chopinote_model.checkpoint import token_migration_kind

    old = {0: 'A', 1: 'B', 2: 'C'}
    new = {0: 'A', 1: 'X', 2: 'B', 3: 'C'}
    kind = token_migration_kind(old, new, 3, 4)
    assert kind['kind'] == 'reorder'


def test_reorder_migrates_by_token_name(tmp_path):
    """中间插入导致 ID 偏移时，权重必须按 token 名而非行号迁移。"""
    from chopinote_model.checkpoint import migrate_embedding_rows

    old_vocab = {0: 'A', 1: 'B', 2: 'C'}
    new_vocab = {0: 'A', 1: 'X', 2: 'B', 3: 'C'}

    old_w = torch.tensor([[1.0], [2.0], [3.0]])      # A, B, C
    new_w = torch.zeros(4, 1)
    res = migrate_embedding_rows(old_w, new_w, old_vocab, new_vocab)

    assert res['kind'] == 'reorder'
    assert res['migrated'] == 3
    # A 保持第 0 行；B 从旧 1 → 新 2；C 从旧 2 → 新 3
    assert float(new_w[0]) == 1.0, 'token A 权重错位'
    assert float(new_w[2]) == 2.0, 'token B 未按 token 名迁到第 2 行'
    assert float(new_w[3]) == 3.0, 'token C 未按 token 名迁到第 3 行'
    assert float(new_w[1]) == 0.0, '新插入的 X 行应为新初始化（0）'


def test_reorder_does_not_copy_by_row_index(tmp_path):
    """回归锁：按行号复制会把 B 的权重留在第 1 行 —— 必须是新初始化的 X。"""
    from chopinote_model.checkpoint import migrate_embedding_rows

    old_vocab = {0: 'A', 1: 'B', 2: 'C'}
    new_vocab = {0: 'A', 1: 'X', 2: 'B', 3: 'C'}
    old_w = torch.tensor([[1.0], [2.0], [3.0]])
    new_w = torch.zeros(4, 1)
    migrate_embedding_rows(old_w, new_w, old_vocab, new_vocab)
    assert float(new_w[1]) != 2.0, '仍在按行号复制（B 权重出现在 X 行）'


# ═══════════════════════════════════════════════════════════════════
#  4. 缺少旧 Token Map 时必须拒绝危险迁移
# ═══════════════════════════════════════════════════════════════════

def test_unknown_vocab_rejects_unsafe_migration(tmp_path):
    """无 token 映射且形状不同 → 加载必须抛错，不得静默复制。"""
    src = _trainer(tmp_path / 'a', vocab_size=64)
    path = _save_ckpt(tmp_path / 'no_vocab.pt', src, vocab=None)

    dst = _trainer(tmp_path / 'b', vocab_size=96)
    with pytest.raises(RuntimeError, match='拒绝加载'):
        dst.load_checkpoint(str(path))


def test_unknown_vocab_same_shape_requires_opt_in(tmp_path):
    """v0.4.6: 无 token 映射即使形状相同也默认拒绝加载。

    旧行为「形状相同就静默按行加载」无法验证 Token ID 语义（同一词表规模
    但 token 顺序不同时完全静默错配）。现在必须显式 opt-in 危险兼容模式
    （allow_legacy_tokenizer=True 或环境变量
    CHOPINOTE_ALLOW_LEGACY_TOKENIZER_MISMATCH=1）才按行加载。
    """
    src = _trainer(tmp_path / 'a', vocab_size=64)
    path = _save_ckpt(tmp_path / 'no_vocab_same.pt', src, vocab=None)

    dst = _trainer(tmp_path / 'b', vocab_size=64)
    with pytest.raises(RuntimeError, match='拒绝加载'):
        dst.load_checkpoint(str(path))

    # 显式 opt-in：形状相同才允许按行兼容，权重与旧 checkpoint 一致
    dst2 = _trainer(tmp_path / 'c', vocab_size=64)
    dst2.load_checkpoint(str(path), allow_legacy_tokenizer=True)
    assert dst2._tokenizer_migration_report['legacy_opt_in'] is True
    assert torch.allclose(dst2.model.token_embedding.weight,
                          src.model.token_embedding.weight)

    # 环境变量 opt-in 同样生效
    dst3 = _trainer(tmp_path / 'd', vocab_size=64)
    old_env = __import__('os').environ.get(
        'CHOPINOTE_ALLOW_LEGACY_TOKENIZER_MISMATCH')
    __import__('os').environ['CHOPINOTE_ALLOW_LEGACY_TOKENIZER_MISMATCH'] = '1'
    try:
        dst3.load_checkpoint(str(path))
    finally:
        if old_env is None:
            __import__('os').environ.pop(
                'CHOPINOTE_ALLOW_LEGACY_TOKENIZER_MISMATCH', None)
        else:
            __import__('os').environ[
                'CHOPINOTE_ALLOW_LEGACY_TOKENIZER_MISMATCH'] = old_env
    assert dst3._tokenizer_migration_report['legacy_opt_in'] is True
    assert torch.allclose(dst3.model.token_embedding.weight,
                          src.model.token_embedding.weight)


def test_no_overlap_vocab_is_rejected(tmp_path):
    """新旧词表没有任何同名 token 时不得继续（会把 embedding 清零）。"""
    from chopinote_model.checkpoint import migrate_embedding_rows

    old_w = torch.ones(4, 8)
    new_w = torch.zeros(4, 8)
    old_vocab = {0: 'A', 1: 'B', 2: 'C', 3: 'D'}
    new_vocab = {0: 'W', 1: 'X', 2: 'Y', 3: 'Z'}
    res = migrate_embedding_rows(old_w, new_w, old_vocab, new_vocab)
    assert res['kind'] == 'no_overlap', '无交集必须被识别为失败而不是静默清零'


def test_unknown_vocab_different_shape_returns_zero(tmp_path):
    """无映射 + 形状不同 → migrate 返回 kind=unknown 且不写任何行。"""
    from chopinote_model.checkpoint import migrate_embedding_rows

    old_w = torch.ones(4, 8)
    new_w = torch.zeros(6, 8)
    res = migrate_embedding_rows(old_w, new_w, None, {i: f't{i}' for i in range(6)})
    assert res['kind'] == 'unknown'
    assert res['migrated'] == 0
    assert torch.all(new_w == 0), '未知语义时不得写入任何权重'


# ═══════════════════════════════════════════════════════════════════
#  5. Embedding 与 LM Head 迁移结果一致（weight tying）
# ═══════════════════════════════════════════════════════════════════

def test_embedding_and_lm_head_stay_consistent(tmp_path):
    """迁移后 token_embedding 与 lm_head 必须仍是同一份权重。"""
    src = _trainer(tmp_path / 'a', vocab_size=64)
    path = _save_ckpt(tmp_path / 'tied.pt', src, vocab=_real_vocab(64))

    dst = _trainer(tmp_path / 'b', vocab_size=64)
    dst.load_checkpoint(str(path))

    emb = dst.model.token_embedding.weight
    head = dst.model.lm_head.weight
    assert torch.allclose(emb, head), 'weight tying 被破坏'
    assert emb.data_ptr() == head.data_ptr(), '不再共享同一存储'


# ═══════════════════════════════════════════════════════════════════
#  6. checkpoint 保存时必须写入词表元数据
# ═══════════════════════════════════════════════════════════════════

def test_save_checkpoint_writes_tokenizer_metadata(tmp_path):
    """save_checkpoint 必须写出 tokenizer_vocab 与 fingerprint。"""
    tr = _trainer(tmp_path / 'out', vocab_size=64)
    tr.global_step = 1
    tr.save_checkpoint(1.0)
    tr._join_save_thread()

    ckpts = sorted((tmp_path / 'out').glob('step_*.pt'))
    assert ckpts, 'checkpoint 未写出'
    ckpt = torch.load(ckpts[-1], map_location='cpu', weights_only=False)
    assert 'tokenizer_vocab' in ckpt, '缺少 tokenizer_vocab'
    assert 'tokenizer_fingerprint' in ckpt, '缺少 tokenizer_fingerprint'
    fp = ckpt['tokenizer_fingerprint']
    assert 'vocab_hash' in fp, 'fingerprint 缺少 vocab_hash'
    assert len(ckpt['tokenizer_vocab']) > 0


def test_tokenizer_vocab_hash_is_stable_and_distinct():
    """vocab_hash 对同一词表稳定；插入 token 后必须变化。"""
    from chopinote_dataset.tokenizer import REMITokenizer

    tk = REMITokenizer()
    h1 = tk.vocab_hash()
    h2 = REMITokenizer().vocab_hash()
    assert h1 == h2, '同一词表的 vocab_hash 必须稳定'
    assert len(h1) == 16

    # 词表规模相同但映射不同 → 哈希必须不同（这里改内部映射模拟）
    import copy
    tk2 = REMITokenizer()
    m = tk2.id_to_token_map()
    # 交换两个 token 的 id
    a, b = 209, 217
    m[a], m[b] = m[b], m[a]
    tk2._id_to_token = m
    assert tk2.vocab_hash() != h1, 'vocab_hash 未覆盖实际 id→token 映射'


def test_id_to_token_map_returns_copy():
    """id_to_token_map 返回副本，改动不影响 tokenizer。"""
    from chopinote_dataset.tokenizer import REMITokenizer

    tk = REMITokenizer()
    m = tk.id_to_token_map()
    m[0] = 'MUTATED'
    assert tk.id_to_token_map()[0] != 'MUTATED'

"""Safe checkpoint loading helpers."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import torch

from .config import ModelConfig, PhaseConfig, TokenLossMask, TrainingConfig


def _register_safe_config_globals() -> None:
    add_safe_globals = getattr(torch.serialization, 'add_safe_globals', None)
    if add_safe_globals is None:
        return
    globals_to_allow: list = [
        ModelConfig,
        TokenLossMask,
        PhaseConfig,
        TrainingConfig,
    ]
    # v0.4.4-fix17: `save_checkpoint` 把 `np.random.get_state()` 写进
    # `rng_state`，而 `weights_only=True` 的默认白名单不含 numpy 类型 ——
    # 于是**自己刚存的 checkpoint 用 `load_checkpoint()` 加载会被拒**，
    # 报「包含未信任的 Python pickle 对象」。这些是纯数据容器（ndarray /
    # dtype / scalar），不含可执行代码，加入白名单不降低安全性。
    try:
        import numpy as np
        globals_to_allow.extend([np.ndarray, np.dtype])
        # numpy 2.x 的 dtype 是子类（如 UInt32DType），`np.dtype` 本身不够。
        try:
            import numpy.dtypes as np_dtypes
            for _name in dir(np_dtypes):
                _obj = getattr(np_dtypes, _name)
                if isinstance(_obj, type) and issubclass(_obj, np.dtype):
                    globals_to_allow.append(_obj)
        except Exception:
            pass
        # numpy 2.x 把 multiarray 挪到了 numpy._core，旧版仍是 numpy.core。
        for mod_name in ('numpy._core.multiarray', 'numpy.core.multiarray'):
            try:
                mod = __import__(mod_name, fromlist=['_reconstruct'])
            except Exception:
                continue
            for attr in ('_reconstruct', 'scalar'):
                fn = getattr(mod, attr, None)
                if fn is not None:
                    globals_to_allow.append(fn)
    except Exception:
        pass
    try:
        add_safe_globals(globals_to_allow)
    except Exception:
        # Older torch versions either lack safe globals or accept a different
        # registration path. The weights_only=True call below remains safe.
        pass


def load_checkpoint(
    checkpoint_path: str | Path,
    map_location: str | torch.device = 'cpu',
    *,
    allow_unsafe: bool | None = None,
) -> dict[str, Any]:
    """Load a checkpoint without silently enabling pickle code execution.

    Legacy checkpoints may contain a ``ModelConfig`` dataclass. Those classes
    are explicitly allowlisted. If an old checkpoint contains any other custom
    pickle global, loading fails unless the caller deliberately opts in with
    ``allow_unsafe=True`` or CHOPINOTE_ALLOW_INSECURE_CHECKPOINT=1.
    """
    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(f'checkpoint 文件不存在: {path}')

    if allow_unsafe is None:
        allow_unsafe = os.environ.get(
            'CHOPINOTE_ALLOW_INSECURE_CHECKPOINT', ''
        ).strip().lower() in {'1', 'true', 'yes'}

    _register_safe_config_globals()
    try:
        checkpoint = torch.load(
            path,
            map_location=map_location,
            weights_only=True,
        )
    except Exception as safe_error:
        if not allow_unsafe:
            raise RuntimeError(
                'checkpoint 包含未信任的 Python pickle 对象，已拒绝加载。'
                ' 若确认文件来源可信，可设置 '
                'CHOPINOTE_ALLOW_INSECURE_CHECKPOINT=1 后重试。'
            ) from safe_error
        checkpoint = torch.load(
            path,
            map_location=map_location,
            weights_only=False,
        )

    if not isinstance(checkpoint, dict):
        raise ValueError(f'checkpoint 顶层必须是 dict，实际为 {type(checkpoint).__name__}')
    return checkpoint


# ═══════════════════════════════════════════════════════════════════
#  Tokenizer 词表语义迁移（v0.4.5-fix8）
# ═══════════════════════════════════════════════════════════════════
#
# 背景：旧代码在 embedding / lm_head 形状不同时按「行号前缀」复制
#   new_emb[:copy_rows] = old_emb[:copy_rows]
# 但词表变化不一定是**尾部追加**。v0.4.5 把声部槽 4→8，`<Voice N>` 与
# 紧随其后的 `<Note_ON ...>` 等 token 的 ID 整体后移 —— 旧 ID 与新 ID
# 语义不同，按行复制等于把 A token 的向量塞给 B token，且**静默成功**。
#
# 现在 checkpoint 记录完整 id→token 映射；加载时逐 token 名迁移。
# 没有映射的旧 checkpoint 只能确认「形状相同」时安全加载，形状不同则
# 拒绝（除非调用方显式接受风险）。


def tokenizer_metadata(tk) -> dict[str, Any]:
    """要写进 checkpoint 的 tokenizer 语义信息（纯容器，weights_only 可读）。"""
    return {
        'tokenizer_vocab': tk.id_to_token_map(),
        'tokenizer_fingerprint': tk.vocab_fingerprint(),
    }


def token_migration_kind(old_vocab: dict[int, str] | None,
                         new_vocab: dict[int, str],
                         old_size: int, new_size: int) -> dict[str, Any]:
    """判定旧→新词表能否安全迁移。

    Returns dict:
      ``kind``: 'identical' | 'append' | 'reorder' | 'unknown'
      ``detail``: 人类可读说明
    """
    if old_vocab is None or not old_vocab:
        if old_size == new_size:
            return {'kind': 'unknown', 'detail':
                    f'旧 checkpoint 未记录 token 映射，但形状相同（{new_size} 行）'}
        return {'kind': 'unknown', 'detail':
                f'旧 checkpoint 未记录 token 映射，且形状不同'
                f'（旧 {old_size} → 新 {new_size} 行）'}

    # id→token 完全一致？
    if all(old_vocab.get(i) == new_vocab.get(i) for i in range(new_size)) \
            and len(old_vocab) == len(new_vocab):
        return {'kind': 'identical', 'detail': '新旧 token→id 映射完全一致'}

    # 旧映射是新映射的前缀（纯尾部追加）？
    prefix_ok = all(old_vocab.get(i) == new_vocab.get(i)
                    for i in range(len(old_vocab)))
    if prefix_ok and new_size >= len(old_vocab):
        return {'kind': 'append', 'detail':
                f'旧词表是新词表的前缀（{len(old_vocab)} → {new_size} 行），'
                f'ID 语义未变'}

    return {'kind': 'reorder', 'detail':
            '新旧词表的 ID 语义不一致（存在插入/重排），需按 token 名迁移'}


def migrate_embedding_rows(old_weight, new_weight,
                           old_vocab: dict[int, str] | None,
                           new_vocab: dict[int, str],
                           ) -> dict[str, Any]:
    """按 token 名把旧 embedding 行迁到新矩阵（原地写 ``new_weight``）。

    返回统计数据：``migrated`` / ``skipped`` / ``kind``。
    """
    import torch

    old_rows = int(old_weight.shape[0])
    new_rows = int(new_weight.shape[0])
    kind = token_migration_kind(old_vocab, new_vocab, old_rows, new_rows)
    migrated = skipped = 0

    if kind['kind'] == 'unknown':
        # 没有映射且形状相同：可按行号安全复制
        if old_rows == new_rows:
            new_weight[:old_rows].copy_(old_weight)
            migrated = old_rows
            return {'migrated': migrated, 'skipped': 0, 'kind': 'identical_rows'}
        return {'migrated': 0, 'skipped': new_rows,
                'kind': 'unknown',
                'detail': kind['detail']}

    if kind['kind'] in ('identical', 'append'):
        # ID 语义一致：前缀复制即正确
        copy_rows = min(old_rows, new_rows)
        new_weight[:copy_rows].copy_(old_weight[:copy_rows])
        migrated = copy_rows
        skipped = new_rows - copy_rows
        return {'migrated': migrated, 'skipped': skipped, 'kind': kind['kind']}

    # reorder: 按 token 名逐行搬运
    new_by_token: dict[str, int] = {t: i for i, t in new_vocab.items()}
    rows = torch.zeros(new_rows, old_weight.shape[1],
                       dtype=new_weight.dtype, device=new_weight.device)
    moved_dst: set[int] = set()
    for old_id, tok in (old_vocab or {}).items():
        new_id = new_by_token.get(tok)
        if new_id is None or old_id >= old_rows or new_id >= new_rows:
            continue
        if new_id in moved_dst:
            continue
        rows[new_id] = old_weight[old_id].to(rows.dtype)
        moved_dst.add(new_id)
        migrated += 1
    new_weight.copy_(rows)
    skipped = new_rows - migrated
    # 一行都没匹配上说明新旧词表根本无交集（例如 checkpoint 的映射来自
    # 另一个 tokenizer）—— 这等于把 embedding 全部清零，必须当失败处理。
    if migrated == 0 and old_rows > 0:
        return {'migrated': 0, 'skipped': skipped, 'kind': 'no_overlap',
                'detail': '新旧词表没有任何同名 token，无法迁移'}
    return {'migrated': migrated, 'skipped': skipped, 'kind': 'reorder'}

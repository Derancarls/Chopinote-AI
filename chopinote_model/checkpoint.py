"""Safe checkpoint loading helpers."""
from __future__ import annotations

import hashlib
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


LEGACY_TOKENIZER_ENV = 'CHOPINOTE_ALLOW_LEGACY_TOKENIZER_MISMATCH'

# 词表行数由 vocab_size 决定的参数（当前架构 lm_head 无 bias，mtp_heads 为
# 附加输出投影；token_embedding 与 lm_head 共享权重 storage）。
_VOCAB_TIED_GROUP = ('token_embedding.weight', 'lm_head.weight')


def _allow_legacy_tokenizer_default() -> bool:
    return os.environ.get(LEGACY_TOKENIZER_ENV, '').strip().lower() in {
        '1', 'true', 'yes'}


def vocab_map_hash(vocab: dict[int, str] | dict[str, str]) -> str:
    """与 REMITokenizer.vocab_hash 相同的算法（纯函数，供校验使用）。"""
    h = hashlib.sha256()
    for tid in sorted(int(k) for k in vocab):
        h.update(f'{tid}\t{vocab[_lookup_key(vocab, tid)]}\n'.encode('utf-8'))
    return h.hexdigest()[:16]


def _lookup_key(vocab, tid: int):
    if tid in vocab:
        return tid
    for k in vocab:
        try:
            if int(k) == tid:
                return k
        except (TypeError, ValueError):
            continue
    return tid


def _normalize_vocab(raw) -> tuple[dict[int, str] | None, str | None]:
    """把 checkpoint 里的 tokenizer_vocab 归一化为 {int: str}。

    返回 ``(vocab, reason)``：无效时 vocab=None 并给出原因。
    """
    if raw is None:
        return None, 'checkpoint 未记录 tokenizer_vocab'
    if not isinstance(raw, dict):
        return None, f'tokenizer_vocab 类型异常: {type(raw).__name__}'
    out: dict[int, str] = {}
    for k, v in raw.items():
        try:
            tid = int(k)
        except (TypeError, ValueError):
            return None, f'tokenizer_vocab 含非整数 id: {k!r}'
        if not isinstance(v, str) or not v:
            return None, f'tokenizer_vocab 含无效 token: {v!r}'
        if tid in out:
            return None, f'tokenizer_vocab 含重复 id: {tid}'
        out[tid] = v
    if not out:
        return None, 'tokenizer_vocab 为空'
    return out, None


def classify_tokenizer_metadata(checkpoint: dict[str, Any],
                                current_vocab: dict[int, str],
                                *, current_vocab_hash: str | None = None,
                                old_rows: int | None = None,
                                new_rows: int | None = None) -> dict[str, Any]:
    """判定 checkpoint 的 tokenizer 语义信息等级与可迁移类型（v0.4.6）。

    等级：
      * ``new``         — tokenizer_vocab 覆盖全部保存行，且 tokenizer_fingerprint
                          自洽（vocab_hash 与词表映射一致）；可按 token 名验证/迁移。
      * ``old``         — 可验证的旧格式：有覆盖保存行的 tokenizer_vocab（无
                          fingerprint 或 fingerprint 不可自检），或仅有与当前
                          一致的 vocab_hash 指纹（可证明 ID 语义相同）。
      * ``legacy``      — 信息不足：没有可用 token 映射，也没有能证明与当前
                          tokenizer 相同的指纹；无法验证 Token ID 语义。
      * ``inconsistent``— 元数据自相矛盾（fingerprint 与词表映射不一致等），
                          任何情况下都拒绝加载。

    ``kind`` ∈ {'identical','append','reorder','unknown'}：旧权重行 → 新权重行
    的映射方式；``unknown`` 表示无法确定，必须显式 opt-in 才能按行号加载。
    """
    current_vocab = {int(k): v for k, v in (current_vocab or {}).items()}
    cur_hash = current_vocab_hash or (vocab_map_hash(current_vocab)
                                      if current_vocab else None)
    raw_vocab = checkpoint.get('tokenizer_vocab')
    raw_fp = checkpoint.get('tokenizer_fingerprint')
    has_fp = isinstance(raw_fp, dict) and bool(raw_fp.get('vocab_hash'))
    fp_hash = raw_fp.get('vocab_hash') if has_fp else None
    fp_vocab_size = None
    if has_fp and isinstance(raw_fp.get('vocab_size'), int):
        fp_vocab_size = int(raw_fp['vocab_size'])
    vocab, vocab_reason = _normalize_vocab(raw_vocab)

    result: dict[str, Any] = {
        'status': 'legacy',
        'kind': 'unknown',
        'has_vocab': vocab is not None,
        'has_fingerprint': has_fp,
        'fingerprint_matches_current': None,
        'fingerprint_self_consistent': None,
        'checkpoint_vocab_hash': fp_hash,
        'current_vocab_hash': cur_hash,
        'saved_vocab': vocab,
        'usable_vocab': None,
        'detail': '',
    }

    usable: dict[int, str] | None = None
    if vocab is not None:
        if old_rows is not None:
            usable = {i: vocab[i] for i in range(old_rows) if i in vocab}
            if len(usable) != old_rows:
                usable = None
                vocab_reason = (f'tokenizer_vocab 只覆盖 {len(vocab)} 个 id，'
                                f'旧权重有 {old_rows} 行')
        else:
            usable = dict(vocab)

    if usable is not None:
        # 自洽性检查（仅在 fingerprint 声明了 vocab_size 且词表完整时可行）
        self_consistent: bool | None = None
        if has_fp and fp_vocab_size is not None and len(vocab) == fp_vocab_size:
            self_consistent = (vocab_map_hash(vocab) == fp_hash)
        result['fingerprint_self_consistent'] = self_consistent
        if self_consistent is False:
            result.update({
                'status': 'inconsistent', 'kind': 'unknown',
                'detail': (f'tokenizer_fingerprint.vocab_hash={fp_hash!r} 与 '
                           f'tokenizer_vocab 实际哈希 {vocab_map_hash(vocab)!r} '
                           f'不一致，checkpoint tokenizer 元数据损坏'),
            })
            return result
        if has_fp and fp_hash is not None and cur_hash is not None:
            result['fingerprint_matches_current'] = (fp_hash == cur_hash)
        if len(vocab) == len(current_vocab) and vocab_map_hash(vocab) == (cur_hash or ''):
            result['fingerprint_matches_current'] = True
        if self_consistent is True:
            result['status'] = 'new'
        else:
            result['status'] = 'old'
        result['usable_vocab'] = usable
        old_n = old_rows if old_rows is not None else len(usable)
        new_n = new_rows if new_rows is not None else len(current_vocab)
        kind = token_migration_kind(usable, current_vocab, old_n, new_n)
        result['kind'] = kind['kind']
        result['detail'] = kind['detail']
        return result

    # 没有可用 token 映射：只能依靠指纹判断是否与当前 tokenizer 一致
    result['detail'] = vocab_reason or '缺少 tokenizer 词表映射'
    if has_fp and fp_hash is not None and cur_hash is not None:
        matches = (fp_hash == cur_hash)
        result['fingerprint_matches_current'] = matches
        if matches:
            result['status'] = 'old'
            result['kind'] = 'identical'
            result['detail'] = ('仅有 tokenizer 指纹且与当前 tokenizer 一致，'
                                'ID 语义可验证相同')
            return result
        result['detail'] += '；且 tokenizer 指纹与当前 tokenizer 不一致'
    result['status'] = 'legacy'
    result['kind'] = 'unknown'
    return result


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

    - ``identical`` / ``append``：按 ID 前缀复制（ID 语义一致）。
    - ``reorder``：按 token 名搬运；旧词表里没有的新 token 行保留
      ``new_weight`` 原有内容（新初始化），不会被清零。
    - ``unknown``：不写任何行（没有映射就无法验证语义）。

    返回统计数据：``migrated`` / ``skipped`` / ``kind``。
    """
    import torch

    old_rows = int(old_weight.shape[0])
    new_rows = int(new_weight.shape[0])
    kind = token_migration_kind(old_vocab, new_vocab, old_rows, new_rows)
    migrated = skipped = 0

    if kind['kind'] == 'unknown':
        # 没有映射：不得按行号静默复制（v0.4.6）。是否按行加载由调用方
        # 通过显式 opt-in 的 legacy 兼容模式决定。
        return {'migrated': 0, 'skipped': new_rows,
                'kind': 'unknown',
                'detail': kind['detail']}

    if kind['kind'] in ('identical', 'append'):
        # ID 语义一致：前缀复制即正确；新行保留 new_weight 原内容
        copy_rows = min(old_rows, new_rows)
        new_weight[:copy_rows].copy_(old_weight[:copy_rows])
        migrated = copy_rows
        skipped = new_rows - copy_rows
        return {'migrated': migrated, 'skipped': skipped, 'kind': kind['kind']}

    # reorder: 按 token 名逐行搬运；未映射的新 token 行保留原有初始化
    new_by_token: dict[str, int] = {t: i for i, t in new_vocab.items()}
    rows = new_weight.clone()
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
    skipped = new_rows - migrated
    # 一行都没匹配上说明新旧词表根本无交集（例如 checkpoint 的映射来自
    # 另一个 tokenizer）—— 这等于把 embedding 全部清零，必须当失败处理。
    if migrated == 0 and old_rows > 0:
        return {'migrated': 0, 'skipped': skipped, 'kind': 'no_overlap',
                'detail': '新旧词表没有任何同名 token，无法迁移'}
    new_weight.copy_(rows)
    return {'migrated': migrated, 'skipped': skipped, 'kind': 'reorder'}


def vocab_key_groups(model_state: dict) -> list[tuple[str, ...]]:
    """vocab_size 维度的参数分组（tied group 共享同一份权重语义）。"""
    groups: list[tuple[str, ...]] = []
    tied = tuple(k for k in _VOCAB_TIED_GROUP if k in model_state)
    if tied:
        groups.append(tied)
    for k in model_state:
        if k.startswith('mtp_heads.') and k.endswith('.weight'):
            groups.append((k,))
    return groups


def migrate_tokenizer_state(state_dict: dict, model_state: dict,
                            checkpoint: dict[str, Any],
                            current_tokenizer, *,
                            allow_legacy_tokenizer: bool | None = None,
                            log=None) -> dict[str, Any]:
    """校验 tokenizer 语义并把词表权重迁移进 ``model_state``（v0.4.6）。

    调用方需先做普通参数的 shape 匹配；这里接管 vocab 相关的参数
    （``token_embedding.weight`` / ``lm_head.weight``（tied）与
    ``mtp_heads.*.weight``），保证：

    - 新旧 ID 映射一致 / 尾部追加 → 按 ID 前缀复制，新 token 行保留新初始化；
    - ID 重排（插入/删除/交换）→ 按 **token 名**迁移，未映射的新行保留新初始化；
    - 无 token 映射（legacy）或仅有不一致指纹 → 默认 **拒绝加载**；
      必须显式 opt-in（``allow_legacy_tokenizer=True`` 或环境变量
      ``CHOPINOTE_ALLOW_LEGACY_TOKENIZER_MISMATCH=1``）才按行号兼容，
      且打印显著警告；形状不同时即使 opt-in 也拒绝；
    - checkpoint 里 tied 的两个权重必须逐元素一致，否则拒绝（语义矛盾）；
    - 迁移后 tied 的两个键指向同一份迁移结果。

    Returns dict: ``status`` / ``kind`` / ``legacy_opt_in`` /
    ``allowed_legacy`` / ``keys`` / ``reinit_keys`` / ``detail``。
    """
    import torch

    current_vocab = {int(k): v
                     for k, v in current_tokenizer.id_to_token_map().items()}
    current_fp = (current_tokenizer.vocab_fingerprint()
                  if hasattr(current_tokenizer, 'vocab_fingerprint') else None)
    current_hash = (current_fp or {}).get('vocab_hash') or (
        current_tokenizer.vocab_hash()
        if hasattr(current_tokenizer, 'vocab_hash') else None)
    groups = vocab_key_groups(model_state)
    if not groups:
        return {'status': 'not_applicable', 'kind': 'unknown',
                'legacy_opt_in': False, 'allowed_legacy': False,
                'keys': {}, 'reinit_keys': [], 'detail': 'no vocab params'}

    present_groups = []
    for group in groups:
        present = [k for k in group if k in state_dict and k in model_state]
        if present:
            present_groups.append((group, present))
    if not present_groups:
        return {'status': 'not_applicable', 'kind': 'unknown',
                'legacy_opt_in': False, 'allowed_legacy': False,
                'keys': {}, 'reinit_keys': [], 'detail': 'no vocab params'}

    first_present = present_groups[0][1]
    old_rows = int(state_dict[first_present[0]].shape[0])
    new_rows = int(model_state[first_present[0]].shape[0])
    cls = classify_tokenizer_metadata(
        checkpoint, current_vocab, current_vocab_hash=current_hash,
        old_rows=old_rows, new_rows=new_rows)

    if cls['status'] == 'inconsistent':
        raise RuntimeError(
            f'拒绝加载: checkpoint tokenizer 元数据自相矛盾：{cls["detail"]}。'
            '请检查 checkpoint 是否被修改/损坏。')

    allow = (allow_legacy_tokenizer
             if allow_legacy_tokenizer is not None
             else _allow_legacy_tokenizer_default())
    if cls['status'] == 'legacy' and not allow:
        raise RuntimeError(
            '拒绝加载: checkpoint 未记录可用的 tokenizer 词表映射'
            f'（{cls["detail"]}），无法验证 Token ID 语义；按行号复制可能把'
            '权重挂到错误的 token 上。若确认该 checkpoint 与当前 tokenizer'
            '使用同一套词表且几何形状一致，可显式启用危险兼容模式：'
            f'设置环境变量 {LEGACY_TOKENIZER_ENV}=1 或传 '
            'allow_legacy_tokenizer=True（会打印警告）。')

    saved_vocab = cls.get('saved_vocab')
    keys_stats: dict[str, dict[str, Any]] = {}
    reinit_keys: list[str] = []
    legacy_opt_in = False
    for group, present in present_groups:
        old_tensors = [state_dict[k] for k in present]
        old_shape = tuple(old_tensors[0].shape)
        for k, t in zip(present[1:], old_tensors[1:]):
            if tuple(t.shape) != old_shape:
                raise RuntimeError(
                    f'拒绝加载: tied weights {present[0]}/{k} 形状不一致 '
                    f'（{old_shape} vs {tuple(t.shape)}）')
            if not torch.equal(t, old_tensors[0]):
                raise RuntimeError(
                    f'拒绝加载: tied weights {present[0]} 与 {k} 数值不一致；'
                    'checkpoint 语义自相矛盾，无法确定 token 嵌入与输出投影'
                    '应按哪一份迁移。')
        old_w = old_tensors[0]
        old_n = int(old_w.shape[0])
        new_base = model_state[present[0]]
        new_n = int(new_base.shape[0])
        base = new_base.clone()

        if cls['status'] == 'legacy':
            if old_n != new_n:
                raise RuntimeError(
                    f'拒绝加载: legacy checkpoint 词表权重形状不同'
                    f'（旧 {old_n} 行 → 新 {new_n} 行），没有 token 映射'
                    '无法迁移；危险兼容模式也只允许形状相同的情况。')
            base.copy_(old_w)
            kind = 'legacy_row_copy'
            migrated, skipped = old_n, 0
            legacy_opt_in = True
        elif cls.get('kind') == 'identical' and not cls.get('usable_vocab'):
            copy_rows = min(old_n, new_n)
            base[:copy_rows].copy_(old_w[:copy_rows])
            kind = 'identical'
            migrated, skipped = copy_rows, new_n - copy_rows
        else:
            usable = cls.get('usable_vocab')
            if usable is None and saved_vocab is not None:
                usable = {i: saved_vocab[i] for i in range(old_n) if i in saved_vocab}
            if not usable:
                raise RuntimeError(
                    '拒绝加载: checkpoint 的 tokenizer_vocab 覆盖不足，无法迁移 '
                    f'{present[0]}（旧 {old_n} 行，映射 {len(saved_vocab or {})} 条）')
            res = migrate_embedding_rows(old_w, base, usable, current_vocab)
            kind = res['kind']
            migrated, skipped = res['migrated'], res['skipped']
            if kind in ('unknown', 'no_overlap'):
                raise RuntimeError(
                    f'拒绝加载: {present[0]} 无法按 token 语义迁移'
                    f'（kind={kind}，{res.get("detail", "")}）。'
                    f'旧 {old_n} 行 → 新 {new_n} 行。')
            if kind == 'reorder':
                reinit_keys.extend(present)
        # tied group 的所有新键都指向同一份迁移结果
        for k in group:
            if k in model_state:
                model_state[k] = base
        for k in present:
            keys_stats[k] = {'kind': kind, 'migrated': migrated,
                             'skipped': skipped,
                             'old_rows': old_n, 'new_rows': new_n}

    if legacy_opt_in and log is not None:
        log.warning(
            '!!! 危险兼容模式已启用: checkpoint 没有可验证的 tokenizer 语义，'
            '已按行号直接复制 embedding/lm_head 权重 (%s)。仅当你确信该 '
            'checkpoint 与当前 tokenizer 的 ID 映射完全一致时才是正确的；'
            '否则后续训练/推理的 token 语义会静默错位。', list(keys_stats))
    return {
        'status': cls['status'],
        'kind': cls.get('kind'),
        'allowed_legacy': bool(allow),
        'legacy_opt_in': legacy_opt_in,
        'keys': keys_stats,
        'reinit_keys': reinit_keys,
        'detail': cls.get('detail', ''),
    }


def load_model_state_with_tokenizer(model_state: dict, checkpoint: dict,
                                    current_tokenizer, *,
                                    allow_legacy_tokenizer: bool | None = None,
                                    log=None) -> dict[str, Any]:
    """把 checkpoint 的 ``model_state_dict`` 语义安全地载入 ``model_state``。

    - 非词表参数：shape 完全一致才复制，否则跳过并记录；
    - 词表参数：交给 ``migrate_tokenizer_state``（token 名迁移 / 拒绝无映射）；
    - 返回 ``loaded`` / ``skipped`` / ``missing`` / ``reinit_params`` 与
      tokenizer 报告，供 CLI、batch_evaluate、DPO 与 Trainer 共用同一口径。
    """
    state_dict = checkpoint.get('model_state_dict') or {}
    vocab_keys = {
        k for k in model_state
        if k in _VOCAB_TIED_GROUP
        or (k.startswith('mtp_heads.') and k.endswith('.weight'))
    }
    loaded = 0
    skipped: list[str] = []
    reinit: set[str] = set()
    for k, v in state_dict.items():
        if k in vocab_keys:
            continue
        if k in model_state and tuple(v.shape) == tuple(model_state[k].shape):
            model_state[k] = v
            loaded += 1
        else:
            skipped.append(k)
            if k in model_state:
                reinit.add(k)
    tok_report = migrate_tokenizer_state(
        state_dict, model_state, checkpoint, current_tokenizer,
        allow_legacy_tokenizer=allow_legacy_tokenizer, log=log)
    reinit |= set(tok_report.get('reinit_keys') or [])
    for k, st in (tok_report.get('keys') or {}).items():
        loaded += 1
        skipped = [x for x in skipped if x != k]
        reinit.discard(k)
        if log is not None:
            log.info(
                'Tokenizer 词表权重 %s: status=%s kind=%s 迁移 %d 行 / 新矩阵 %d 行',
                k, tok_report.get('status'), st.get('kind'),
                st.get('migrated', 0), st.get('new_rows', 0))
    missing = sorted(set(model_state) - set(state_dict)) if state_dict else []
    return {
        'loaded': loaded,
        'skipped': skipped,
        'missing': missing,
        'reinit_params': reinit,
        'tokenizer': tok_report,
    }

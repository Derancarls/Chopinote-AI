"""SSF 磁盘缓存的内容级校验（v0.4.5-fix8 P1-02）。

## 为什么需要

`TokenDataset._load_ssf_cache` 原先只校验 `arr.shape == (len(tokens), 36)`。
形状相同不代表内容对得上：

  * token 内容变了但长度没变；
  * section boundaries 变了（TonicField 按段重置，SSF 会不同）；
  * 拍号或 grid_size 变了；
  * SSF 算法更新了（同一 token 序列算出的场不同）；
  * 旧缓存没及时失效。

这些情况都会让 Dataset 拿新 token 配旧 SSF —— 静默的数据污染。

## 规则

每个 `<file_id>.npy` 旁边有一个 `<file_id>.json` manifest，记录：

    manifest_version / algo_version / grid_size / time_signature /
    section_start_bars / token_hash / n_tokens / shape

**只有全部字段完全匹配才复用缓存**；否则视为未命中，调用方重新计算。

`chopinote_model/dataset.py` 与 `scripts/precompute_ssf.py` 共用本模块，
保证两边判定规则完全一致 —— 两套独立实现迟早会分叉。
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

# manifest 结构版本：字段增删改时递增（与 SSF 算法无关）
SSF_CACHE_MANIFEST_VERSION = 1

# SSF 输出维度（Tonic × 12 + Local × 12 + Beat × 12）
SSF_DIM = 36


def token_digest(tokens) -> str:
    """token 序列的稳定内容摘要（与长度和顺序都相关）。

    用数组的原始字节做 sha256：比 `str(tokens)` 快一倍多，且不受
    字符串格式化差异影响。
    """
    import array
    h = hashlib.sha256()
    h.update(array.array('q', tokens).tobytes())
    return h.hexdigest()[:16]


def section_digest(section_start_bars) -> str:
    """段落边界的摘要（顺序与内容都相关）。"""
    import array
    h = hashlib.sha256()
    h.update(array.array('q', [int(b) for b in (section_start_bars or [])]).tobytes())
    return h.hexdigest()[:16]


def build_manifest(tokens, section_start_bars, time_signature: str,
                   grid_size: int, algo_version: int) -> dict:
    """构造缓存 manifest（纯容器；写入 JSON 后可安全读回比较）。"""
    return {
        'manifest_version': SSF_CACHE_MANIFEST_VERSION,
        'algo_version': int(algo_version),
        'grid_size': int(grid_size),
        'time_signature': str(time_signature),
        'n_tokens': len(tokens),
        'token_hash': token_digest(tokens),
        'section_start_bars': [int(b) for b in (section_start_bars or [])],
        'section_hash': section_digest(section_start_bars),
        'shape': [len(tokens), SSF_DIM],
    }


def manifest_path(cache_dir, file_id: str) -> Path:
    return Path(cache_dir) / f'{file_id}.json'


def write_manifest_atomic(cache_dir, file_id: str, manifest: dict) -> None:
    """原子写 manifest（先写临时文件再 rename，避免半截 JSON）。"""
    out = manifest_path(cache_dir, file_id)
    tmp = out.with_suffix('.json.tmp')
    with open(tmp, 'w', encoding='utf-8') as fh:
        json.dump(manifest, fh, ensure_ascii=False)
    os.replace(tmp, out)


def read_manifest(cache_dir, file_id: str) -> dict | None:
    """读 manifest；缺失或损坏返回 None（视为缓存未命中）。"""
    p = manifest_path(cache_dir, file_id)
    if not p.is_file():
        return None
    try:
        with open(p, 'r', encoding='utf-8') as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else None
    except Exception:  # noqa: BLE001
        return None


def manifest_matches(actual: dict | None, expected: dict) -> tuple[bool, str]:
    """比较实际 manifest 与期望 manifest。

    Returns:
        (ok, reason) —— ok 为 False 时 reason 说明不匹配的字段。
    """
    if actual is None:
        return False, '缺少 manifest（旧版缓存或未写入）'
    for key in ('manifest_version', 'algo_version', 'grid_size',
                'time_signature', 'token_hash', 'section_hash', 'n_tokens'):
        if key not in actual:
            return False, f'manifest 缺少字段 {key}'
        if actual[key] != expected[key]:
            return False, (f'{key} 不匹配: 缓存={actual[key]!r} '
                           f'当前={expected[key]!r}')
    # shape 也要对（缓存文件被截断/替换的情况）
    if list(actual.get('shape') or []) != list(expected['shape']):
        return False, 'shape 不匹配'
    return True, ''


def npy_header_shape(path) -> tuple | None:
    """只读 .npy 头部拿 shape（不加载数组本体）；损坏返回 None。"""
    try:
        import numpy as np
        with open(path, 'rb') as fh:
            version = np.lib.format.read_magic(fh)
            if version == (1, 0):
                shape, _, _ = np.lib.format.read_array_header_1_0(fh)
            elif version == (2, 0):
                shape, _, _ = np.lib.format.read_array_header_2_0(fh)
            else:
                return None
        return tuple(shape)
    except Exception:  # noqa: BLE001
        return None


def cache_valid(cache_dir, file_id: str, tokens, section_start_bars,
                time_signature: str, grid_size: int,
                algo_version: int) -> tuple[bool, str]:
    """判断 `<file_id>.npy` 的缓存是否仍然有效。

    Returns:
        (ok, reason)。ok 为 True 时调用方可直接复用缓存。
    """
    npy = Path(cache_dir) / f'{file_id}.npy'
    if not npy.is_file():
        return False, '缓存文件不存在'
    expected = build_manifest(tokens, section_start_bars, time_signature,
                             grid_size, algo_version)
    actual = read_manifest(cache_dir, file_id)
    ok, reason = manifest_matches(actual, expected)
    if not ok:
        return False, reason
    # manifest 对得上还要确认 npy 本身没被截断/损坏（只读头部，O(1)）
    shape = npy_header_shape(npy)
    if shape is None:
        return False, '缓存文件损坏（npy 头部不可读）'
    if tuple(shape) != tuple(expected['shape']):
        return False, f'npy shape {shape} 与 manifest 不一致'
    return True, ''


def save_array_and_manifest(cache_dir, file_id: str, arr, tokens,
                           section_start_bars, time_signature: str,
                           grid_size: int, algo_version: int) -> None:
    """原子写 npy + manifest（先 npy 后 manifest，manifest 是有效性盖戳）。"""
    import numpy as np

    out = Path(cache_dir) / f'{file_id}.npy'
    tmp = out.with_suffix('.npy.tmp')
    # np.save 对不含 .npy 后缀的路径会自己补一个 .npy，导致 os.replace
    # 找不到临时文件 —— 传文件句柄避免这个行为。
    with open(tmp, 'wb') as fh:
        np.save(fh, arr)
    os.replace(tmp, out)

    manifest = build_manifest(tokens, section_start_bars, time_signature,
                              grid_size, algo_version)
    write_manifest_atomic(cache_dir, file_id, manifest)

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

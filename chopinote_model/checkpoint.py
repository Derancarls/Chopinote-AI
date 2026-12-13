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
    try:
        add_safe_globals([
            ModelConfig,
            TokenLossMask,
            PhaseConfig,
            TrainingConfig,
        ])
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

"""Chopinote-AI 模型包

`model.py` 在模块顶层导入 torch；`config.py` 与 `ssf.py` 是纯 Python。
包级导出采用 PEP 562 惰性导入，避免只导入 `chopinote_model.ssf` /
`chopinote_model.config` 时被 `MusicTransformer` 连带拉入 torch。
"""

__all__ = ['ModelConfig', 'TrainingConfig', 'MusicTransformer', 'FP8Linear']

_LAZY = {
    'ModelConfig': ('.config', 'ModelConfig'),
    'TrainingConfig': ('.config', 'TrainingConfig'),
    'MusicTransformer': ('.model', 'MusicTransformer'),
    'FP8Linear': ('.fp8_linear', 'FP8Linear'),
}


def __getattr__(name: str):
    target = _LAZY.get(name)
    if target is None:
        raise AttributeError(
            f'module {__name__!r} has no attribute {name!r}')
    import importlib

    module = importlib.import_module(target[0], __name__)
    value = getattr(module, target[1])
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(__all__))

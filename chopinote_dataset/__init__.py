"""Chopinote-AI 数据集处理包

## 为什么用惰性导入

`converter.py` 与 `processor.py` 在模块顶层 `from music21 import ...`，而
`tokenizer.py` 是纯 Python、零重依赖。

原先本文件在包初始化时直接 `from .converter import ...`，导致任何
`from chopinote_dataset.tokenizer import REMITokenizer` 都会连带拉起
music21。CI 的 contracts job 只装 pytest/pyyaml（设计上就是"轻量、秒级"），
于是从 v0.4.2-fix6 起连续三次红，全部死在：

    ModuleNotFoundError: No module named 'music21'

改成 PEP 562 模块级 `__getattr__` 惰性导入后：

- `from chopinote_dataset.tokenizer import REMITokenizer` 不再触发 music21
- `from chopinote_dataset import MusicXMLToREMI` 仍然照旧可用
- 真正用到 converter/processor 时才付出 music21 的导入代价
"""

from .tokenizer import REMITokenizer

__all__ = [
    'REMITokenizer',
    'MusicXMLToREMI', 'PDMXToREMI', 'MIDIToREMI',
    'MusicXMLPreprocessor', 'PDMXPreprocessor', 'MIDIPreprocessor',
]

# 这些名字来自重依赖模块（music21），按需导入
_LAZY = {
    'MusicXMLToREMI': ('.converter', 'MusicXMLToREMI'),
    'PDMXToREMI': ('.converter', 'PDMXToREMI'),
    'MIDIToREMI': ('.converter', 'MIDIToREMI'),
    'MusicXMLPreprocessor': ('.processor', 'MusicXMLPreprocessor'),
    'PDMXPreprocessor': ('.processor', 'PDMXPreprocessor'),
    'MIDIPreprocessor': ('.processor', 'MIDIPreprocessor'),
}


def __getattr__(name: str):
    """PEP 562：按需导入重依赖符号。"""
    target = _LAZY.get(name)
    if target is None:
        raise AttributeError(
            f'module {__name__!r} has no attribute {name!r}')
    import importlib

    module_name, attr = target
    module = importlib.import_module(module_name, __name__)
    value = getattr(module, attr)
    globals()[name] = value          # 缓存，后续访问不再走 __getattr__
    return value


def __dir__():
    return sorted(set(__all__))

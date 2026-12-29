"""空槽不得凭空生成 Rest 的回归测试。

W1.2 起框架不再为每个 position × 每个声部预插 Voice 槽，小节体由模型按
grammar 状态机采样（`generate._sample_bar_body`）。旧的「槽入口 fallback」
代码块随之删除，其行为契约收敛到 `generate._complete_dangling_note`：

  * 采样预算耗尽时**停在半路**的 Note_ON / Note_ON+Velocity 才补三元组；
  * 什么都没采样到的槽什么都不产出（绝不凭空造 Rest —— 语料里空槽就是空的）；
  * 补的时值不超过该位置剩余容量。

测试直接调用真实实现，不重写一份模拟逻辑。
"""

import importlib.util
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
GRID = 16


@pytest.fixture(scope="module")
def tokenizer():
    pkg = types.ModuleType('chopinote_dataset')
    pkg.__path__ = [str(ROOT / 'chopinote_dataset')]
    sys.modules.setdefault('chopinote_dataset', pkg)
    spec = importlib.util.spec_from_file_location(
        'chopinote_dataset.tokenizer', ROOT / 'chopinote_dataset/tokenizer.py')
    module = importlib.util.module_from_spec(spec)
    sys.modules['chopinote_dataset.tokenizer'] = module
    spec.loader.exec_module(module)
    return module.REMITokenizer(grid_size=GRID, velocity_levels=8)


def _decode(tk, ids):
    return [tk.decode_token(t) for t in ids]


def test_incomplete_note_gets_velocity_and_duration(tokenizer):
    """模型出了 Note_ON 但没出 Duration：补齐，不能丢音符。"""
    from chopinote_dataset import grammar as G
    from chopinote_model.generate import _complete_dangling_note

    out = _decode(tokenizer, _complete_dangling_note(
        G.ST_NOTE, GRID, tokenizer))
    assert out == ['<Velocity 4>', '<Duration 4>']


def test_note_with_velocity_gets_duration_only(tokenizer):
    from chopinote_dataset import grammar as G
    from chopinote_model.generate import _complete_dangling_note

    out = _decode(tokenizer, _complete_dangling_note(
        G.ST_VEL, GRID, tokenizer))
    assert out == ['<Duration 4>']


def test_fallback_duration_respects_remaining(tokenizer):
    """补齐的时值不得超过该位置剩余容量。"""
    from chopinote_dataset import grammar as G
    from chopinote_model.generate import _complete_dangling_note

    out = _decode(tokenizer, _complete_dangling_note(
        G.ST_NOTE, 2, tokenizer))
    assert out == ['<Velocity 4>', '<Duration 2>']


def test_completed_states_emit_nothing(tokenizer):
    """已经落到 Duration / 休止之后的状态不再补任何 token。"""
    from chopinote_dataset import grammar as G
    from chopinote_model.generate import _complete_dangling_note

    for state in (G.ST_DUR, G.ST_REST, G.ST_VOICE, G.ST_POS, G.ST_BEAT):
        assert _complete_dangling_note(state, GRID, tokenizer) == []


def test_fallback_never_invents_rest(tokenizer):
    """补齐路径不得产出 <Rest> —— 语料里空槽就是空的。"""
    from chopinote_dataset import grammar as G
    from chopinote_model.generate import _complete_dangling_note

    for state in (G.ST_NOTE, G.ST_VEL, G.ST_DUR, G.ST_VOICE):
        out = _decode(tokenizer, _complete_dangling_note(
            state, GRID, tokenizer))
        assert tokenizer.REST not in out, f'{state} 补齐路径凭空造了 Rest'


def test_bar_body_sampler_has_no_invented_rest():
    """小节体采样器里不得出现「补 Rest」的逻辑。"""
    src = (ROOT / 'chopinote_model/generate.py').read_text(encoding='utf-8')
    assert '_complete_dangling_note' in src
    # 旧的 fallback 块已随框架槽位一起删除
    assert 'saw_duration' not in src, '旧槽位 fallback 块仍残留'

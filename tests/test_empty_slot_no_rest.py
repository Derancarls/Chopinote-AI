"""空槽不得凭空生成 Rest 的回归测试。

generate.py 的框架在每个 position 为每个声部预留 Voice 槽，但 converter 只在
声部实际发声处产出 token（converter.py: "不填 Rest——声部按需出现"）。凭空补
Rest 既偏离训练分布，又会吃掉该声部的时值预算：fallback_dur 最多 4 个 grid
单位，四个凭空的 Rest 就填满 16 格的小节，后续 position 全部无法发声。

测试直接提取 generate.py 里的 fallback 代码块执行，而不是重写一份模拟逻辑，
这样测到的是实际代码。
"""

import re
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
GRID = 16


@pytest.fixture(scope="module")
def fallback_block():
    """提取 `if not aborted and not saw_duration:` 整块并去缩进。"""
    src = (ROOT / 'chopinote_model/generate.py').read_text(encoding='utf-8')
    m = re.search(
        r'^                if not aborted and not saw_duration:\n'
        r'(?:^(?:                    .*|\s*)\n)*?'
        r'(?=^                fw_idx \+= 1)',
        src, re.M)
    assert m, 'fallback 代码块未找到'
    return textwrap.dedent(m.group(0))


def _run_block(block, tokenizer, *, saw_note=False, saw_rest=False,
               saw_velocity=False, remaining=GRID, cum=0, pos=0, voice=0,
               aborted=False, saw_duration=False):
    """在受控环境里执行真实 fallback 块，返回产出的 token 与新的 cum_dur。"""
    all_tokens: list[int] = []
    bar_cum_dur = [cum, 0, 0, 0]
    env = {
        'tokenizer': tokenizer,
        'all_tokens': all_tokens,
        'uncached_tokens': [],
        'current_bar_tokens': [],
        'section_token_buffer': [],
        'bar_cum_dur': bar_cum_dur,
        'current_voice': voice,
        'current_position_value': pos,
        'remaining': remaining,
        'aborted': aborted,
        'saw_duration': saw_duration,
        'saw_note': saw_note,
        'saw_rest': saw_rest,
        'saw_velocity': saw_velocity,
    }
    exec(block, env)  # noqa: S102
    return (
        [tokenizer.decode_token(t) for t in all_tokens],
        bar_cum_dur[voice],
    )


@pytest.fixture(scope="module")
def tokenizer():
    import importlib.util
    import sys
    import types

    pkg = types.ModuleType('chopinote_dataset')
    pkg.__path__ = [str(ROOT / 'chopinote_dataset')]
    sys.modules.setdefault('chopinote_dataset', pkg)
    spec = importlib.util.spec_from_file_location(
        'chopinote_dataset.tokenizer', ROOT / 'chopinote_dataset/tokenizer.py')
    module = importlib.util.module_from_spec(spec)
    sys.modules['chopinote_dataset.tokenizer'] = module
    spec.loader.exec_module(module)
    return module.REMITokenizer(grid_size=GRID, velocity_levels=8)


def test_empty_slot_emits_nothing(fallback_block, tokenizer):
    """模型什么都没输出的槽必须完全跳过。

    这是核心修复：凭空补 Rest 会占掉 4 个 grid 单位，四个这样的 Rest 就把
    16 格小节填满，让后续所有 position 无法发声。
    """
    tokens, cum = _run_block(fallback_block, tokenizer)
    assert tokens == []
    assert cum == 0, '空槽不得消耗该声部的时值预算'


def test_incomplete_note_gets_velocity_and_duration(fallback_block, tokenizer):
    """模型出了 Note_ON 但没出 Duration：补齐，不能丢音符。"""
    tokens, cum = _run_block(fallback_block, tokenizer, saw_note=True)
    assert tokens == ['<Velocity 4>', '<Duration 4>']
    assert cum == 4


def test_note_with_velocity_gets_duration_only(fallback_block, tokenizer):
    tokens, cum = _run_block(
        fallback_block, tokenizer, saw_note=True, saw_velocity=True)
    assert tokens == ['<Duration 4>']
    assert cum == 4


def test_model_sampled_rest_is_kept(fallback_block, tokenizer):
    """模型主动采样的 Rest 必须保留。

    converter 对 MusicXML 里显式的休止符也产出 <Rest><Duration n>，所以这种
    形态在训练分布内；被删掉的只是"模型没输出时凭空造 Rest"。
    """
    tokens, cum = _run_block(fallback_block, tokenizer, saw_rest=True)
    assert tokens == ['<Duration 4>']
    assert cum == 4


def test_fallback_duration_respects_remaining(fallback_block, tokenizer):
    """补齐的时值不得超过该声部剩余容量。"""
    tokens, cum = _run_block(
        fallback_block, tokenizer, saw_note=True, remaining=2, pos=14, cum=14)
    assert tokens == ['<Velocity 4>', '<Duration 2>']
    assert cum == 16


def test_aborted_slot_emits_nothing(fallback_block, tokenizer):
    tokens, cum = _run_block(
        fallback_block, tokenizer, saw_note=True, aborted=True)
    assert tokens == []
    assert cum == 0


def test_completed_slot_emits_nothing(fallback_block, tokenizer):
    """已出 Duration 的槽走 break，不应再补。"""
    tokens, cum = _run_block(
        fallback_block, tokenizer, saw_note=True, saw_duration=True)
    assert tokens == []
    assert cum == 0


def test_empty_slots_do_not_block_later_positions(fallback_block, tokenizer):
    """整小节模拟：空槽不占时值，后续 position 的音符才能生成。

    用真实 seed 第 0 小节的发声分布（pos0 三声部八分音符，pos4/8/10/15 短音）。
    修复前只有 3/7 个音符能生成，其余被凭空 Rest 挤掉。
    """
    note_events = {
        (0, 0): 8, (0, 1): 8, (0, 3): 8,
        (4, 0): 2, (8, 2): 8, (10, 0): 2, (15, 0): 2,
    }
    cum = [0, 0, 0, 0]
    generated = 0
    invented_rests = 0

    for pos in range(GRID):
        for voice in range(4):
            remaining = GRID - max(pos, cum[voice])
            if remaining <= 0:
                continue
            if (pos, voice) in note_events:
                cum[voice] = max(cum[voice], pos) + note_events[(pos, voice)]
                generated += 1
                continue
            tokens, new_cum = _run_block(
                fallback_block, tokenizer, remaining=remaining,
                pos=pos, voice=voice, cum=cum[voice])
            cum[voice] = new_cum
            invented_rests += sum(1 for t in tokens if t == '<Rest>')

    assert invented_rests == 0
    assert generated == len(note_events), (
        f'只有 {generated}/{len(note_events)} 个音符生成成功，'
        '空槽仍在抢占时值预算')

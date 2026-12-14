"""VoicePitchTracker 单元测试 — 纯 Python，无需 torch/music21。

generate.py 顶层 import torch，因此这里按路径提取类来测，避免依赖。
"""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def tokenizer():
    import importlib.util
    import sys
    import types

    # chopinote_dataset/__init__ 会 import converter（需 music21），绕过它
    pkg = types.ModuleType('chopinote_dataset')
    pkg.__path__ = [str(ROOT / 'chopinote_dataset')]
    sys.modules.setdefault('chopinote_dataset', pkg)

    spec = importlib.util.spec_from_file_location(
        'chopinote_dataset.tokenizer', ROOT / 'chopinote_dataset/tokenizer.py')
    module = importlib.util.module_from_spec(spec)
    sys.modules['chopinote_dataset.tokenizer'] = module
    spec.loader.exec_module(module)
    return module.REMITokenizer(grid_size=16, velocity_levels=8)


@pytest.fixture(scope="module")
def tracker_cls():
    """从 generate.py 提取 VoicePitchTracker 类（该模块顶层需要 torch）。"""
    src = (ROOT / 'chopinote_model/generate.py').read_text(encoding='utf-8')
    m = re.search(r'class VoicePitchTracker:.*?(?=\n\ndef |\n\nclass )', src, re.S)
    assert m, 'VoicePitchTracker 未找到'
    ns: dict = {}
    exec(m.group(0), ns)  # noqa: S102
    return ns['VoicePitchTracker']


def _ids(tk):
    return {
        'bar': tk.bar_token_id,
        'v0': tk.encode_token('<Voice 0>'),
        'v1': tk.encode_token('<Voice 1>'),
        'p0': tk.encode_token('<Position 0>'),
        'p4': tk.encode_token('<Position 4>'),
        'n0': tk.encode_token('<Note_ON 0>'),
        'n7': tk.encode_token('<Note_ON 7>'),
        'n12': tk.encode_token('<Note_ON 12>'),
        'vel': tk.encode_token('<Velocity 4>'),
        'd2': tk.encode_token('<Duration 2>'),
        'd4': tk.encode_token('<Duration 4>'),
    }


def test_tracks_prev_and_prev_prev_per_voice(tokenizer, tracker_cls):
    """ContourBias 需要每声部最近两个音。"""
    t = tracker_cls(tokenizer)
    i = _ids(tokenizer)
    for tid in (i['bar'], i['v0'], i['p0'], i['n0'], i['vel'], i['d4'],
                i['v0'], i['p4'], i['n7'], i['vel'], i['d2'],
                i['v1'], i['p0'], i['n12'], i['vel'], i['d4']):
        t.feed(tid)

    assert t.prev_notes() == {0: 7, 1: 12}
    # V0 有两个音 → prev_prev 可得；V1 只有一个 → 不出现
    assert t.prev_prev_notes() == {0: 0}


def test_bar_summary_feeds_affect_calculator(tokenizer, tracker_cls):
    """AffectCalculator 需要 (intervals, beat_positions, durations) 三元组。"""
    t = tracker_cls(tokenizer)
    i = _ids(tokenizer)
    for tid in (i['bar'], i['v0'], i['p0'], i['n0'], i['vel'], i['d4'],
                i['v0'], i['p4'], i['n7'], i['vel'], i['d2'],
                i['v1'], i['p0'], i['n12'], i['vel'], i['d4']):
        t.feed(tid)

    intervals, positions, durations = t.bar_summary()
    assert intervals == [0, 7, 12]
    assert positions == [0, 4, 0]
    assert durations == [4, 2, 4]


def test_bar_resets_summary_but_keeps_history(tokenizer, tracker_cls):
    """跨小节：bar_summary 清空，prev_notes 保留（对位判断跨小节有效）。"""
    t = tracker_cls(tokenizer)
    i = _ids(tokenizer)
    for tid in (i['bar'], i['v0'], i['p0'], i['n0'], i['vel'], i['d4']):
        t.feed(tid)
    assert t.prev_notes() == {0: 0}

    t.feed(i['bar'])
    assert t.bar_summary() == ([], [], [])
    assert t.prev_notes() == {0: 0}


def test_note_without_duration_is_not_recorded(tokenizer, tracker_cls):
    """没有 Duration 的悬空 Note_ON 不进 bar_summary。"""
    t = tracker_cls(tokenizer)
    i = _ids(tokenizer)
    for tid in (i['bar'], i['v0'], i['p0'], i['n0']):
        t.feed(tid)
    assert t.bar_summary() == ([], [], [])

    # 下一个 Note_ON 会顶掉悬空的那个
    for tid in (i['n7'], i['vel'], i['d4']):
        t.feed(tid)
    intervals, _, durations = t.bar_summary()
    assert intervals == [7]
    assert durations == [4]


def test_out_of_range_voice_is_ignored(tokenizer, tracker_cls):
    """越界 Voice token 不应把 current_voice 改成非法值。"""
    t = tracker_cls(tokenizer)
    i = _ids(tokenizer)
    t.feed(i['bar'])
    t.feed(tokenizer.encode_token('<Voice 9>'))
    assert t.current_voice == 0

    # Note 归到 voice 0
    for tid in (i['p0'], i['n7'], i['vel'], i['d4']):
        t.feed(tid)
    assert t.prev_notes() == {0: 7}


def test_reset_clears_all_state(tokenizer, tracker_cls):
    t = tracker_cls(tokenizer)
    i = _ids(tokenizer)
    for tid in (i['bar'], i['v0'], i['p0'], i['n7'], i['vel'], i['d4']):
        t.feed(tid)
    assert t.prev_notes()

    t.reset()
    assert t.prev_notes() == {}
    assert t.prev_prev_notes() == {}
    assert t.bar_summary() == ([], [], [])
    assert t.current_voice == 0


def test_empty_tracker_returns_empty_dicts(tokenizer, tracker_cls):
    """ContourBias 对空 prev_notes 需返回空偏置，不能 KeyError。"""
    t = tracker_cls(tokenizer)
    assert t.prev_notes() == {}
    assert t.prev_prev_notes() == {}
    assert t.bar_summary() == ([], [], [])

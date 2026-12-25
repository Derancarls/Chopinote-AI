"""v0.4.5-fix5: 端到端复验中逐项核对音乐信息时发现的五个问题。

1. 转换器 tuplet 作用域跨 part 泄漏 —— `<TupletStart>` 会把同一小节里
   其它声部的音符也标上 tuplet，渲染时按 6:4 缩放到 2/3。
2. `lock_key` / `lock_time` / `lock_tempo` 只存在于 GenerationParams，
   A1 planner 从未读取 → 「调性锁定」只在日志打印。
3. 生成器 `_content_ids_for_state('note_pending')` 放行 Note_ON，模型能写出
   语料中不存在的「连续 Note_ON」语法（157 Note_ON 只配 59 Duration）。
4. 转换器每 4 小节独立 analyze('key')，把局部调性游移当成正式转调
   （BWV856 全曲 F 大调被判成 11 次转调、6.5 种 Tonic）。
5. 渲染器完全丢弃 `<Voice>` 信息 —— 多声部音符被压成一个和弦并串行写出
   （3/8 小节容量 15120，实测写到 209160），roundtrip 保真度 0.60。

另附一个连带发现：`chopinote_abc.parser` 拆和弦时把成员对象传给
`_extract_note_data`，而成员不在 stream 里 → `offset` 恒为 0.0，
onset 全部退化成 0.0。
"""

import pytest

torch = pytest.importorskip('torch')

from chopinote_dataset.tokenizer import REMITokenizer


@pytest.fixture(scope='module')
def tk():
    return REMITokenizer()


# ═══════════════════════════════════════════════════════════════════
#  1. tuplet 作用域按声部隔离
# ═══════════════════════════════════════════════════════════════════

def test_tuplet_state_is_per_voice():
    """`tuplet_by_voice` 必须按 (prog, sub) 隔离，不能是单个全局值。

    回归现象：一个 part 的 `<TupletStart>` 把中间穿插的其它声部音符也标上
    tuplet，渲染时按 6:4 缩放成 2/3（实测 1.5→1.0、0.5→0.333）。
    """
    from pathlib import Path

    src = (Path(__file__).resolve().parent.parent / 'chopinote_dataset' /
           'renderer.py').read_text(encoding='utf-8')
    assert 'tuplet_by_voice' in src, '缺少按声部的 tuplet 状态表'
    assert "tuplet_by_voice.get((current_prog, current_sub))" in src, \
        '取 tuplet 时没有按 (prog, sub) 查表'


def test_tuplet_does_not_leak_to_other_voice(tk):
    """一个声部的 TupletStart 不得影响另一声部的音符时值。"""
    from chopinote_dataset.renderer import REMIToMusicXML

    bar = tk.bar_token_id
    # Voice 2 的 tuplet 开始 → Voice 2 的音符（4:2 → 缩放），
    # 之后 Voice 0 的音符也在同一小节，必须不受缩放影响。
    toks = [
        tk.bos_token_id, bar,
        tk.encode_token('<Tonic C>'), tk.encode_token('<TimeSig 4/4>'),
        tk.encode_token('<Position 0>'),
        tk.encode_token('<Voice 2>'),
        tk.encode_token('<TupletStart 3:2>'),
        tk.encode_token('<Note_ON 0>'), tk.encode_token('<Velocity 4>'),
        tk.encode_token('<Duration 1>'),
        tk.encode_token('<Voice 0>'),
        tk.encode_token('<Note_ON 7>'), tk.encode_token('<Velocity 4>'),
        tk.encode_token('<Duration 4>'),
        tk.encode_token('<TupletEnd>'),
        tk.eos_token_id,
    ]
    r = REMIToMusicXML()
    parsed = r._parse_events(tk.detokenize(toks))
    voices = {}
    for part_data in parsed['parts'].values():
        for pos_map in part_data.values():
            for items in pos_map.values():
                for it in items:
                    if it['type'] == 'note':
                        voices[it['pitch']] = it.get('tuplet')
    # 音高 60 (interval 0 + tonic C) 在 Voice 2 里 → 有 tuplet
    # 音高 67 (interval 7) 在 Voice 0 里 → 必须没有
    assert voices.get(60) is not None, 'Voice 2 的音符应带 tuplet'
    assert voices.get(67) is None, \
        'Voice 0 的音符被 Voice 2 的 TupletStart 污染了（tuplet 作用域泄漏）'


# ═══════════════════════════════════════════════════════════════════
#  2. lock_key 接到 A1 规划层
# ═══════════════════════════════════════════════════════════════════

def test_lock_key_disables_modulation():
    """lock_key=True → modulation_allowance=0.0（全曲留在主调）。"""
    from chopinote_model.generate import _affect_planning_params

    class _GP:
        lock_key = True
        use_affect_bias = False
        affect_target = None

    params = _affect_planning_params(_GP())
    assert params['modulation_allowance'] == 0.0, \
        'lock_key=True 没有关掉转调'


def test_unlock_key_allows_modulation():
    """lock_key=False → modulation_allowance 交给 planner 的曲式默认。"""
    from chopinote_model.generate import _affect_planning_params

    class _GP:
        lock_key = False
        use_affect_bias = False
        affect_target = None

    params = _affect_planning_params(_GP())
    assert params['modulation_allowance'] is None


def test_lock_key_planner_stays_in_key(tk):
    """端到端：modulation_allowance=0.0 时所有段落同调。"""
    from chopinote_abc.planner import plan_structure

    seed = [
        tk.bos_token_id, tk.bar_token_id, tk.encode_token('<Tonic F>'),
        tk.encode_token('<TimeSig 3/8>'), tk.encode_token('<Position 0>'),
        tk.encode_token('<Voice 0>'), tk.encode_token('<Note_ON 0>'),
        tk.encode_token('<Velocity 4>'), tk.encode_token('<Duration 2>'),
        tk.eos_token_id,
    ]
    locked = plan_structure(seed, tk, 12, 'sonata', 1,
                            modulation_allowance=0.0)
    free = plan_structure(seed, tk, 12, 'sonata', 1,
                          modulation_allowance=None)
    assert {s.key for s in locked} == {'F'}, \
        f'lock_key 未生效，出现转调: {[s.key for s in locked]}'
    assert any(s.key != 'F' for s in free), \
        '未锁定调性时发展段应转关系调（对照组失效）'


# ═══════════════════════════════════════════════════════════════════
#  3. note_pending 不再放行 Note_ON
# ═══════════════════════════════════════════════════════════════════

def test_note_pending_does_not_allow_note_on(tk):
    """`note_pending` 只允许 Velocity + 演奏法标记。

    全量语料 176 首 197,748 个 Note_ON 之后 100% 是 Velocity，0 例外。
    旧实现放行 Note_ON → 生成 157 个 Note_ON 只配到 59 个 Duration。
    """
    from chopinote_model.generate import _content_ids_for_state

    allowed = _content_ids_for_state(tk, 'note_pending')
    note_on = tk.encode_token('<Note_ON 0>')
    velocity = tk.encode_token('<Velocity 4>')
    duration = tk.encode_token('<Duration 4>')

    assert note_on not in allowed, 'note_pending 仍放行 Note_ON（语法违规）'
    assert velocity in allowed, 'note_pending 必须允许 Velocity'
    assert duration not in allowed


def test_start_state_still_allows_note_on(tk):
    """收紧 note_pending 不得影响 start 状态。"""
    from chopinote_model.generate import _content_ids_for_state

    allowed = _content_ids_for_state(tk, 'start')
    assert tk.encode_token('<Note_ON 0>') in allowed
    assert tk.encode_token('<Rest>') in allowed


# ═══════════════════════════════════════════════════════════════════
#  4. 调性变化用显式调号，不做局部统计
# ═══════════════════════════════════════════════════════════════════

def test_key_changes_prefers_explicit_keysignature():
    """转换器不再按 4 小节做统计式调性分段。"""
    from pathlib import Path

    src = (Path(__file__).resolve().parent.parent / 'chopinote_dataset' /
           'converter.py').read_text(encoding='utf-8')
    i = src.find('def _key_changes_by_measure')
    assert i > 0
    body = src[i:i + 3000]
    assert 'KeySignature' in body, \
        '调性变化检测没有优先读显式调号'
    assert 'explicit' in body


def test_key_changes_returns_anchor_first():
    """`key_changes[0]` 必须是全曲初始调锚点（`_assemble_events` 跳过 index 0）。"""
    from pathlib import Path

    src = (Path(__file__).resolve().parent.parent / 'chopinote_dataset' /
           'converter.py').read_text(encoding='utf-8')
    i = src.find('def _key_changes_by_measure')
    body = src[i:i + 2500]
    # 锚点约定：第一个调号不在第 0 小节时补一条 (0, 初始调) 占位
    assert 'explicit[0][0] != 0' in body or 'explicit = [(0,' in body, \
        '没有保证 key_changes[0] 是初始调锚点'


# ═══════════════════════════════════════════════════════════════════
#  5. 渲染器按声部写谱（保留 <voice>）
# ═══════════════════════════════════════════════════════════════════

def test_renderer_writes_voices_for_multi_voice(tk, tmp_path):
    """同一 position 有多个声部时，输出必须带 <voice> 标签。

    旧实现把多声部音符压成一个和弦并串行写出 —— 渲染出的 MusicXML 里
    一个 `<voice>` 都没有，小节时值因此超容量（3/8 的 15120 写到了 209160）。
    """
    from chopinote_dataset.renderer import REMIToMusicXML

    bar = tk.bar_token_id
    # 3 个活跃槽：右手指 (0,1)、左手 (2)。同一个谱表里有两条声部线才会
    # 写 <voice>/<backup> —— 2 个槽时每手只有一条线，不需要。
    toks = [
        tk.bos_token_id, bar,
        tk.encode_token('<Tonic C>'), tk.encode_token('<TimeSig 4/4>'),
        tk.encode_token('<Position 0>'),
        tk.encode_token('<Voice 0>'),
        tk.encode_token('<Note_ON 0>'), tk.encode_token('<Velocity 4>'),
        tk.encode_token('<Duration 4>'),
        tk.encode_token('<Voice 1>'),
        tk.encode_token('<Note_ON -7>'), tk.encode_token('<Velocity 4>'),
        tk.encode_token('<Duration 4>'),
        tk.encode_token('<Voice 2>'),
        tk.encode_token('<Note_ON -14>'), tk.encode_token('<Velocity 4>'),
        tk.encode_token('<Duration 4>'),
        tk.eos_token_id,
    ]
    out = tmp_path / 'voices.musicxml'
    REMIToMusicXML().render_from_tokens(toks, str(out))
    src = out.read_text(encoding='utf-8')
    assert '<voice>' in src, '多声部渲染没有写出 <voice> 标签'
    assert '<backup' in src, '多声部渲染缺少 <backup> 回退标签'


def test_renderer_groups_same_voice_notes_into_chord(tk, tmp_path):
    """同一声部同一 position 的多个音 → 和弦；不同声部不能压在一起。"""
    from chopinote_dataset.renderer import REMIToMusicXML

    bar = tk.bar_token_id
    # 槽 0 在 pos 0 有两个音（和弦），槽 1 在 pos 0 有一个音，槽 2 一个音。
    # 槽 0/1 同属右手 —— 必须各自成声部：0 是 2 音和弦、1 是单音，
    # 绝不能合成一个 3 音和弦。
    toks = [
        tk.bos_token_id, bar,
        tk.encode_token('<Tonic C>'), tk.encode_token('<TimeSig 4/4>'),
        tk.encode_token('<Position 0>'),
        tk.encode_token('<Voice 0>'),
        tk.encode_token('<Note_ON 0>'), tk.encode_token('<Velocity 4>'),
        tk.encode_token('<Duration 4>'),
        tk.encode_token('<Note_ON 4>'), tk.encode_token('<Velocity 4>'),
        tk.encode_token('<Duration 4>'),
        tk.encode_token('<Voice 1>'),
        tk.encode_token('<Note_ON -7>'), tk.encode_token('<Velocity 4>'),
        tk.encode_token('<Duration 4>'),
        tk.encode_token('<Voice 2>'),
        tk.encode_token('<Note_ON -14>'), tk.encode_token('<Velocity 4>'),
        tk.encode_token('<Duration 4>'),
        tk.eos_token_id,
    ]
    out = tmp_path / 'chord.musicxml'
    REMIToMusicXML().render_from_tokens(toks, str(out))
    src = out.read_text(encoding='utf-8')
    assert '<chord' in src, '同声部同 position 的两个音没有组成和弦'
    # 右手（槽 0 + 槽 1）必须有两条声部线，而不是一个 3 音和弦
    assert src.count('<voice>') >= 3


def test_abc_parser_chord_members_get_chord_onset(tk, tmp_path):
    """和弦成员必须继承和弦的 onset/duration（成员自身 offset 恒为 0）。"""
    from music21 import stream, note, meter, chord
    from chopinote_abc.parser import parse_musicxml

    m = stream.Measure(number=1)
    m.timeSignature = meter.TimeSignature('4/4')
    c = chord.Chord([72, 76], quarterLength=1.0)
    m.insert(2.0, c)
    s = stream.Score()
    p = stream.Part()
    p.append(m)
    s.insert(0, p)
    path = tmp_path / 'chord_onset.musicxml'
    s.write('musicxml', fp=str(path))

    parsed = parse_musicxml(str(path))
    onsets = [n.onset for n in parsed.measures[0].notes
              if not n.is_rest and n.pitch in (72, 76)]
    assert onsets, '解析没有取到和弦音'
    assert all(abs(o - 2.0) < 1e-6 for o in onsets), \
        f'和弦成员 onset 退化成 0.0: {onsets}'


# ═══════════════════════════════════════════════════════════════════
#  6. 极端 tuplet 不得让整次渲染崩掉
# ═══════════════════════════════════════════════════════════════════

def test_extreme_tuplet_does_not_crash_render(tk):
    """`TupletStart 19:8` 这类比例不得让写 MusicXML 抛异常。

    实测模型（40 步欠训练）采出 `<TupletStart 19:8>`，把音符缩成 2/19 拍
    → music21 的 duration.type 变 complex，写盘抛
    `Cannot convert "2048th" duration to MusicXML`，整次生成的 token
    都来不及保存。渲染器应拒绝这种不可表达的 tuplet 而不是崩掉。
    """
    from chopinote_dataset.renderer import REMIToMusicXML

    bar = tk.bar_token_id
    toks = [
        tk.bos_token_id, bar,
        tk.encode_token('<Tonic C>'), tk.encode_token('<TimeSig 4/4>'),
        tk.encode_token('<Position 0>'),
        tk.encode_token('<Voice 0>'),
        tk.encode_token('<TupletStart 19:8>'),
        tk.encode_token('<Note_ON 0>'), tk.encode_token('<Velocity 4>'),
        tk.encode_token('<Duration 2>'),
        tk.encode_token('<TupletEnd>'),
        tk.eos_token_id,
    ]
    r = REMIToMusicXML()
    # 不得抛异常
    score = r.render_from_tokens(toks, None)
    assert score is not None


def test_normal_tuplet_still_applied(tk):
    """合法 tuplet（3:2 / 6:4）必须保留 —— 不能一刀切全禁。"""
    from chopinote_dataset.renderer import REMIToMusicXML

    bar = tk.bar_token_id
    toks = [
        tk.bos_token_id, bar,
        tk.encode_token('<Tonic C>'), tk.encode_token('<TimeSig 6/8>'),
        tk.encode_token('<Position 0>'),
        tk.encode_token('<Voice 0>'),
        tk.encode_token('<TupletStart 3:2>'),
        tk.encode_token('<Note_ON 0>'), tk.encode_token('<Velocity 4>'),
        tk.encode_token('<Duration 1>'),
        tk.encode_token('<TupletEnd>'),
        tk.eos_token_id,
    ]
    parsed = REMIToMusicXML()._parse_events(tk.detokenize(toks))
    found = []
    for part_data in parsed['parts'].values():
        for pos_map in part_data.values():
            for items in pos_map.values():
                for it in items:
                    if it['type'] == 'note':
                        found.append(it.get('tuplet'))
    assert any(t is not None for t in found), '合法 3:2 tuplet 被误删'

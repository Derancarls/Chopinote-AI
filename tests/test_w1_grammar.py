"""W1.1: REMI 语法单一真源（chopinote_dataset/grammar.py）的回归测试。

覆盖：
  1. 类别分类与状态转移表的基本形状
  2. 允许集合不含框架 token（除非该状态确实允许）
  3. 和弦三元组重复（after_duration → Note_ON）合法
  4. validate_token_stream 对已知非法形态报 error
  5. 语料实测的关键不变量（(program, voice) 槽身份、装饰透明）
"""
import pytest

from chopinote_dataset import grammar as G
from chopinote_dataset.tokenizer import REMITokenizer


@pytest.fixture(scope='module')
def tk():
    return REMITokenizer()


def _ids(tk, *texts):
    return [tk.encode_token(t) for t in texts]


def test_categories_basic(tk):
    assert G.category_of(tk.bar_token_id, tk) == G.CAT_BAR
    assert G.category_of(tk.encode_token('<Tonic C>'), tk) == G.CAT_TONIC
    assert G.category_of(tk.encode_token('<Position 0>'), tk) == G.CAT_POSITION
    assert G.category_of(tk.encode_token('<Voice 3>'), tk) == G.CAT_VOICE
    assert G.category_of(tk.encode_token('<Note_ON 0>'), tk) == G.CAT_NOTE_ON
    assert G.category_of(tk.encode_token('<Velocity 4>'), tk) == G.CAT_VELOCITY
    assert G.category_of(tk.encode_token('<Duration 4>'), tk) == G.CAT_DURATION
    assert G.category_of(tk.encode_token('<Rest>'), tk) == G.CAT_REST
    assert G.category_of(tk.encode_token('<Slur start>'), tk) == G.CAT_DECOR
    assert G.category_of(tk.encode_token('<Cad PAC>'), tk) == G.CAT_ANNOTATION


def test_note_requires_velocity_then_duration(tk):
    """Note_ON → Velocity → Duration 是语料里 100% 的三元组。"""
    note = tk.encode_token('<Note_ON 0>')
    vel = tk.encode_token('<Velocity 4>')
    dur = tk.encode_token('<Duration 4>')
    assert G.next_state(G.ST_VOICE, G.CAT_NOTE_ON) == G.ST_NOTE
    assert G.state_allows(G.ST_NOTE, G.CAT_NOTE_ON) is False
    assert G.state_allows(G.ST_NOTE, G.CAT_VELOCITY) is True
    assert G.next_state(G.ST_NOTE, G.CAT_VELOCITY) == G.ST_VEL
    assert G.state_allows(G.ST_VEL, G.CAT_DURATION) is True
    assert G.state_allows(G.ST_VEL, G.CAT_NOTE_ON) is False
    assert G.next_state(G.ST_VEL, G.CAT_DURATION) == G.ST_DUR
    for t in (note, vel, dur):
        assert t > 0


def test_chord_triplet_repetition_allowed_after_duration(tk):
    """和弦 = 同一槽内三元组重复；after_duration 必须允许 Note_ON。"""
    assert G.state_allows(G.ST_DUR, G.CAT_NOTE_ON) is True
    assert G.state_allows(G.ST_DUR, G.CAT_REST) is True
    assert G.next_state(G.ST_DUR, G.CAT_NOTE_ON) == G.ST_NOTE


def test_allowed_token_ids_have_no_framework_leak(tk):
    """内容状态（voice/note/vel/dur/rest）不得放行小节头框架 token。

    W1.2 起 Position/Voice/Beat/Bass 是**小节体**内容（由模型采样），
    只有小节头框架（Bar/Tonic/Cad/FigV/Section）永不进入内容允许集合。
    """
    header_only = {
        *[tk.encode_token(f'<Tonic {n}>') for n in tk.TONIC_NAMES],
        *[tk.encode_token(f'<Cad {c}>') for c in tk.CADENCE_NAMES],
        *[tk.encode_token(f'<FigV{v} block>') for v in range(len(tk.VOICE_NAMES))],
        *[tk.encode_token(f'<Section {n}>') for n in tk.SECTION_NAMES],
    }
    # <Bar> 是小节体语法里的合法结束符（dur/beat 状态），但不出现在
    # 槽内状态（voice/note/vel/rest）。
    bar_outside_body = {tk.bar_token_id}
    for state in (G.ST_VOICE, G.ST_NOTE, G.ST_VEL, G.ST_REST):
        allowed = G.allowed_token_ids(state, tk)
        assert allowed, f'{state} 允许集合为空'
        bad = allowed & (header_only | bar_outside_body)
        assert not bad, (
            f'{state} 放行框架 token: '
            f'{[tk.decode_token(t) for t in sorted(bad)][:5]}')
    for state in (G.ST_DUR,):
        allowed = G.allowed_token_ids(state, tk)
        bad = allowed & header_only
        assert not bad, (
            f'{state} 放行小节头框架 token: '
            f'{[tk.decode_token(t) for t in sorted(bad)][:5]}')


def test_bar_body_states_allow_position_voice_beat(tk):
    """小节体内容：after_duration 允许 Position/Voice/Beat/Program/Rest。"""
    allowed = G.allowed_token_ids(G.ST_DUR, tk)
    for text in ('<Position 0>', '<Voice 0>', '<Beat 1>',
                 '<Program 0>', '<Rest>', '<Note_ON 0>'):
        assert tk.encode_token(text) in allowed, f'after_duration 缺少 {text}'


def test_allowed_token_ids_respect_vocab_bound(tk):
    """vocab_size 上界必须裁剪允许集合（W1.6 越界保护）。"""
    state = G.ST_VOICE
    full = G.allowed_token_ids(state, tk)
    small = G.allowed_token_ids(state, tk, vocab_size=200)
    assert small <= full
    assert all(t < 200 for t in small)


def test_validate_flags_illegal_transition(tk):
    tokens = _ids(tk, '<BOS>', '<Bar>', '<Tonic C>', '<Position 0>',
                  '<Voice 0>', '<Velocity 4>')
    violations = G.validate_token_stream(tokens, tk)
    assert any('illegal transition' in v['reason'] for v in violations)


def test_validate_flags_position_not_increasing(tk):
    tokens = _ids(tk, '<BOS>', '<Bar>', '<Tonic C>', '<TimeSig 4/4>',
                  '<Position 4>', '<Voice 0>', '<Note_ON 0>',
                  '<Velocity 4>', '<Duration 1>',
                  '<Position 2>', '<Voice 0>', '<Note_ON 0>',
                  '<Velocity 4>', '<Duration 1>')
    violations = G.validate_token_stream(tokens, tk)
    assert any('not increasing' in v['reason'] for v in violations)


def test_validate_flags_repeated_slot(tk):
    tokens = _ids(tk, '<BOS>', '<Bar>', '<Tonic C>', '<TimeSig 4/4>',
                  '<Position 0>', '<Voice 0>', '<Note_ON 0>',
                  '<Velocity 4>', '<Duration 1>',
                  '<Voice 0>', '<Note_ON 2>', '<Velocity 4>', '<Duration 1>')
    violations = G.validate_token_stream(tokens, tk)
    assert any('repeated' in v['reason'] for v in violations)


def test_validate_allows_same_voice_with_different_program(tk):
    """槽身份是 (program, voice)：换 Program 后同 voice 是合法新槽。"""
    tokens = _ids(tk, '<BOS>', '<Bar>', '<Tonic C>', '<TimeSig 4/4>',
                  '<Position 0>', '<Program 0>', '<Voice 0>',
                  '<Note_ON 0>', '<Velocity 4>', '<Duration 1>',
                  '<Program 40>', '<Voice 0>', '<Note_ON 4>',
                  '<Velocity 4>', '<Duration 1>')
    violations = G.validate_token_stream(tokens, tk)
    assert not [v for v in violations
                if 'repeated' in v['reason']]


def test_validate_accepts_corpus_shaped_bar(tk):
    """一条语料形态的小节（含装饰、Beat、Bass、重复和弦）应 0 error。"""
    tokens = _ids(tk,
                  '<BOS>', '<Bar>', '<Tonic C>', '<TimeSig 4/4>',
                  '<Clef treble>', '<Position 0>', '<Bass 0>',
                  '<Program 0>', '<Voice 0>', '<Beat 1>',
                  '<Note_ON 0>', '<Velocity 4>', '<Duration 2>',
                  '<Note_ON 4>', '<Velocity 4>', '<Duration 2>',
                  '<Voice 1>', '<Rest>', '<Duration 4>',
                  '<Position 4>', '<Bass 4>', '<Voice 0>',
                  '<Slur start>', '<Note_ON 4>', '<Velocity 4>',
                  '<Duration 4>', '<Bar>')
    violations = G.validate_token_stream(tokens, tk)
    assert [v for v in violations if v['severity'] == G.SEVERITY_ERROR] == []


def test_validate_warns_but_not_errors_on_capacity_overflow(tk):
    """转换器自产的容量超限是 warning，不是 error。"""
    tokens = _ids(tk, '<BOS>', '<Bar>', '<Tonic C>', '<TimeSig 4/4>',
                  '<Position 0>', '<Voice 0>', '<Note_ON 0>',
                  '<Velocity 4>', '<Duration 32>')
    violations = G.validate_token_stream(tokens, tk)
    assert [v for v in violations if v['severity'] == G.SEVERITY_ERROR] == []
    assert any(v['severity'] == G.SEVERITY_WARNING for v in violations)


def test_validate_rejects_special_tokens(tk):
    tokens = _ids(tk, '<BOS>', '<Bar>', '<Tonic C>', '<Position 0>',
                  '<Voice 0>', '<PAD>')
    violations = G.validate_token_stream(tokens, tk)
    assert any('special token' in v['reason'] for v in violations)


def test_decor_is_transparent(tk):
    """装饰 token 不改变状态，且只允许在内容/元数据状态。"""
    assert G.next_state(G.ST_VOICE, G.CAT_DECOR) == G.ST_VOICE
    assert G.next_state(G.ST_DUR, G.CAT_DECOR) == G.ST_DUR
    assert G.state_allows(G.ST_NOTE, G.CAT_DECOR) is False
    assert G.state_allows(G.ST_VEL, G.CAT_DECOR) is False


def test_state_aliases_preserve_legacy_names(tk):
    """generate._content_ids_for_state 的旧状态名映射到新状态机。"""
    assert G.resolve_state('start') == G.ST_VOICE
    assert G.resolve_state('note_pending') == G.ST_NOTE
    assert G.resolve_state('velocity_seen') == G.ST_VEL
    assert G.resolve_state('rest_pending') == G.ST_REST
    assert G.resolve_state('after_duration') == G.ST_DUR

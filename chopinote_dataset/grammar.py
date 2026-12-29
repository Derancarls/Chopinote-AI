"""REMI token 语法单一真源（W1.1）。

训练语料（converter 输出）与推理采样（generate.py 的小节体采样）共用这一套
状态机，避免「训练分布」与「推理合法集合」各写一份、互相漂移：

  - ``category_of`` / ``token_categories``：token → 语法类别
  - ``allowed_next(state)``：某状态下合法的后继类别集合
  - ``allowed_token_ids(state, tokenizer, vocab_size=...)``：合法 token id 集合
  - ``validate_token_stream(tokens, tokenizer)``：整条流校验，返回违规列表

状态机描述**类别级**转移，由 176 首真实语料（1,187,631 token）的转移统计
得出；结构性约束（Position 单调递增、同位置不重复 (program, voice)、
时值/位置不超小节容量）在 ``validate_token_stream`` 里单独检查。

装饰/表情类 token（Slur / Dynamic / Hairpin / Artic / Ornament / Pedal /
Octave / Tuplet* / Arpeggio / Repeat / Jump）是**透明**的：它们不改变状态，
只允许出现在内容/元数据状态里。``<FigV>`` / ``<Cad>`` / ``<Section>`` /
``<SecSum>`` 是侧信道标注 token，同样透明。

小节内的槽身份是 ``(program, voice)``，不是单独的 voice：同一 position 上
可以出现多个 ``<Voice 0>``，只要它们的 Program 不同（实测语料 11,507 次
重复 voice，按 (program, voice) 判重为 0 次）。
"""
from __future__ import annotations

from typing import Sequence

# ── 类别 ────────────────────────────────────────────────────────────
CAT_SPECIAL = 'special'
CAT_BAR = 'bar'
CAT_TONIC = 'tonic'
CAT_TIMESIG = 'timesig'
CAT_TEMPO = 'tempo'
CAT_CLEF = 'clef'
CAT_PROGRAM = 'program'
CAT_POSITION = 'position'
CAT_BASS = 'bass'
CAT_BEAT = 'beat'
CAT_VOICE = 'voice'
CAT_NOTE_ON = 'note_on'
CAT_VELOCITY = 'velocity'
CAT_DURATION = 'duration'
CAT_REST = 'rest'
CAT_GRACE = 'grace'
CAT_DECOR = 'decor'
CAT_ANNOTATION = 'annotation'
CAT_UNKNOWN = 'unknown'

# ── 状态 ────────────────────────────────────────────────────────────
ST_BOS = 'bos'
ST_BAR = 'bar'
ST_TONIC = 'tonic'
ST_META = 'meta'        # 小节头元数据之后（TimeSig/Tempo/Clef）
ST_POS = 'pos'          # 刚发 <Position p>
ST_BASS = 'bass'
ST_PROG = 'prog'
ST_VOICE = 'voice'
ST_NOTE = 'note'        # 刚发 <Note_ON>
ST_VEL = 'vel'          # 刚发 <Velocity>
ST_DUR = 'dur'          # 刚发 <Duration>
ST_REST = 'rest'        # 刚发 <Rest>
ST_GRACE = 'grace'      # 刚发 <GraceNote>
ST_BEAT = 'beat'

# 兼容旧调用方的状态别名（generate._content_ids_for_state）
STATE_ALIASES = {
    'start': ST_VOICE,
    'note_pending': ST_NOTE,
    'velocity_seen': ST_VEL,
    'rest_pending': ST_REST,
    'after_duration': ST_DUR,
}

# 装饰 token 允许出现的状态（透明：不改变状态）
_DECOR_STATES = frozenset({
    ST_META, ST_POS, ST_BASS, ST_PROG, ST_VOICE, ST_DUR, ST_BEAT, ST_TONIC,
})

# 状态 → 合法后继类别。语料实测（176 首）：
#   bar→tonic；tonic→timesig|clef|position
#   timesig→clef|tempo|beat|voice|rest|note_on|position
#   tempo→clef|tempo|beat|position|rest
#   clef→clef|position|voice|note_on|rest|beat|tempo|grace
#   position→bass|beat|voice|program|rest
#   bass→program|voice|note_on|beat|rest|clef|grace
#   program→voice|rest|note_on|beat|clef
#   voice→note_on|beat|rest|clef|grace|timesig|tempo
#   note_on→velocity；velocity→duration；rest→duration；grace→note_on
#   duration→position|note_on|voice|program|bar|rest|grace
#   beat→voice|note_on|position|rest|bar|program|grace
_TRANSITIONS: dict[str, frozenset[str]] = {
    ST_BOS: frozenset({CAT_BAR}),
    ST_BAR: frozenset({CAT_TONIC}),
    ST_TONIC: frozenset({CAT_TIMESIG, CAT_CLEF, CAT_POSITION}),
    ST_META: frozenset({
        CAT_TIMESIG, CAT_TEMPO, CAT_CLEF, CAT_POSITION,
        CAT_VOICE, CAT_NOTE_ON, CAT_REST, CAT_BEAT, CAT_GRACE,
    }),
    ST_POS: frozenset({
        CAT_BASS, CAT_VOICE, CAT_PROGRAM, CAT_BEAT, CAT_REST,
        CAT_POSITION,
    }),
    ST_BASS: frozenset({
        CAT_VOICE, CAT_PROGRAM, CAT_NOTE_ON, CAT_BEAT, CAT_REST,
        CAT_CLEF, CAT_GRACE,
    }),
    ST_PROG: frozenset({
        CAT_VOICE, CAT_NOTE_ON, CAT_REST, CAT_BEAT, CAT_CLEF,
        CAT_POSITION, CAT_GRACE,
    }),
    ST_VOICE: frozenset({
        CAT_NOTE_ON, CAT_REST, CAT_BEAT, CAT_GRACE, CAT_CLEF,
        CAT_TIMESIG, CAT_TEMPO, CAT_VOICE, CAT_POSITION,
    }),
    ST_NOTE: frozenset({CAT_VELOCITY}),
    ST_VEL: frozenset({CAT_DURATION}),
    ST_DUR: frozenset({
        CAT_POSITION, CAT_VOICE, CAT_PROGRAM, CAT_NOTE_ON, CAT_REST,
        CAT_GRACE, CAT_BEAT, CAT_BAR,
    }),
    ST_REST: frozenset({CAT_DURATION}),
    ST_GRACE: frozenset({CAT_NOTE_ON}),
    ST_BEAT: frozenset({
        CAT_VOICE, CAT_NOTE_ON, CAT_REST, CAT_POSITION, CAT_BAR,
        CAT_PROGRAM, CAT_GRACE,
    }),
}

# 类别 → (旧状态 → 新状态)
_NEXT_STATE: dict[str, dict[str, str]] = {
    CAT_BAR: {ST_BOS: ST_BAR, ST_DUR: ST_BAR, ST_BEAT: ST_BAR},
    CAT_TONIC: {ST_BAR: ST_TONIC},
    CAT_TIMESIG: {ST_TONIC: ST_META, ST_META: ST_META, ST_VOICE: ST_META},
    CAT_TEMPO: {ST_META: ST_META, ST_VOICE: ST_META},
    CAT_CLEF: {ST_TONIC: ST_META, ST_META: ST_META, ST_BASS: ST_META,
               ST_PROG: ST_META, ST_VOICE: ST_META},
    CAT_PROGRAM: {ST_POS: ST_PROG, ST_BASS: ST_PROG, ST_DUR: ST_PROG,
                  ST_BEAT: ST_PROG},
    CAT_POSITION: {ST_TONIC: ST_POS, ST_META: ST_POS, ST_DUR: ST_POS,
                   ST_BEAT: ST_POS, ST_POS: ST_POS, ST_PROG: ST_POS,
                   ST_VOICE: ST_POS},
    CAT_BASS: {ST_POS: ST_BASS},
    CAT_BEAT: {ST_META: ST_BEAT, ST_POS: ST_BEAT, ST_BASS: ST_BEAT,
               ST_PROG: ST_BEAT, ST_VOICE: ST_BEAT, ST_DUR: ST_BEAT},
    CAT_VOICE: {ST_META: ST_VOICE, ST_POS: ST_VOICE, ST_BASS: ST_VOICE,
                ST_PROG: ST_VOICE, ST_DUR: ST_VOICE, ST_BEAT: ST_VOICE,
                ST_VOICE: ST_VOICE},
    CAT_NOTE_ON: {ST_META: ST_NOTE, ST_BASS: ST_NOTE, ST_PROG: ST_NOTE,
                  ST_VOICE: ST_NOTE, ST_DUR: ST_NOTE, ST_BEAT: ST_NOTE,
                  ST_GRACE: ST_NOTE},
    CAT_VELOCITY: {ST_NOTE: ST_VEL},
    CAT_DURATION: {ST_VEL: ST_DUR, ST_REST: ST_DUR},
    CAT_REST: {ST_META: ST_REST, ST_POS: ST_REST, ST_BASS: ST_REST,
               ST_PROG: ST_REST, ST_VOICE: ST_REST, ST_DUR: ST_REST,
               ST_BEAT: ST_REST},
    CAT_GRACE: {ST_META: ST_GRACE, ST_BASS: ST_GRACE, ST_VOICE: ST_GRACE,
                ST_DUR: ST_GRACE, ST_BEAT: ST_GRACE, ST_PROG: ST_GRACE},
}


# 内容类别：小节体里由模型自由采样的「音符/休止/装饰」部分（不含结构 token）。
CONTENT_CATEGORIES = frozenset({
    CAT_NOTE_ON, CAT_VELOCITY, CAT_DURATION, CAT_REST, CAT_GRACE, CAT_DECOR,
})


def resolve_state(state: str) -> str:
    return STATE_ALIASES.get(state, state)


def states_allowing(category: str) -> frozenset[str]:
    """哪些状态允许出现某类别（用于判断「此刻能否采样 Note_ON」等）。"""
    return frozenset(
        st for st, cats in _TRANSITIONS.items() if category in cats)


def allowed_next(state: str) -> frozenset[str]:
    """某状态下合法的后继类别（含透明装饰/标注类）。"""
    state = resolve_state(state)
    cats = set(_TRANSITIONS.get(state, frozenset()))
    if state in _DECOR_STATES:
        cats.add(CAT_DECOR)
    cats.add(CAT_ANNOTATION)
    return frozenset(cats)


def next_state(state: str, category: str) -> str | None:
    """按类别推进状态；非法转移返回 None。"""
    state = resolve_state(state)
    if category == CAT_ANNOTATION:
        return state
    if category == CAT_DECOR:
        return state if state in _DECOR_STATES else None
    if category not in _TRANSITIONS.get(state, frozenset()):
        return None
    return _NEXT_STATE.get(category, {}).get(state)


def state_allows(state: str, category: str) -> bool:
    state = resolve_state(state)
    if category in (CAT_DECOR, CAT_ANNOTATION):
        return category == CAT_ANNOTATION or state in _DECOR_STATES
    return category in _TRANSITIONS.get(state, frozenset())


# ── token → 类别 ────────────────────────────────────────────────────

_CACHE: dict[tuple[int, int, int], dict[int, str]] = {}


def _tk_key(tokenizer) -> tuple[int, int, int]:
    """稳定缓存键：不能用 id()，实例回收后地址会复用 → 命中旧缓存。"""
    return (
        int(getattr(tokenizer, 'vocab_size', 0)),
        int(getattr(tokenizer, 'grid_size', 0)),
        int(getattr(tokenizer, 'velocity_levels', 0)),
    )


def token_categories(tokenizer) -> dict[int, str]:
    """整张词表的 token id → 类别（按 tokenizer 缓存）。"""
    key = _tk_key(tokenizer)
    cached = _CACHE.get(key)
    if cached is not None:
        return cached
    cats: dict[int, str] = {}
    for tid, text in tokenizer._id_to_token.items():
        cats[tid] = _classify_text(text, tokenizer)
    _CACHE[key] = cats
    return cats


def _classify_text(text: str, tokenizer) -> str:
    if text in ('<PAD>', '<BOS>', '<EOS>', '<MASK>'):
        return CAT_SPECIAL
    if text == tokenizer.BAR:
        return CAT_BAR
    if text.startswith(tokenizer.TONIC):
        return CAT_TONIC
    if text.startswith(tokenizer.TIMESIG):
        return CAT_TIMESIG
    if text.startswith(tokenizer.TEMPO):
        return CAT_TEMPO
    if text.startswith(tokenizer.CLEF):
        return CAT_CLEF
    if text.startswith(tokenizer.PROGRAM):
        return CAT_PROGRAM
    if text.startswith(tokenizer.POSITION):
        return CAT_POSITION
    if text.startswith(tokenizer.BASS):
        return CAT_BASS
    if text.startswith(tokenizer.BEAT):
        return CAT_BEAT
    if text.startswith(tokenizer.VOICE):
        return CAT_VOICE
    if text.startswith(tokenizer.NOTE_ON):
        return CAT_NOTE_ON
    if text.startswith(tokenizer.VELOCITY):
        return CAT_VELOCITY
    if text.startswith(tokenizer.DURATION):
        return CAT_DURATION
    if text == tokenizer.REST:
        return CAT_REST
    if text.startswith(tokenizer.GRACE_NOTE):
        return CAT_GRACE
    if text.startswith((tokenizer.FIGV, tokenizer.CADENCE,
                        tokenizer.SECTION)) or text == tokenizer.SEC_SUM:
        return CAT_ANNOTATION
    if text.startswith((
            tokenizer.SLUR, tokenizer.DYNAMIC, tokenizer.HAIRPIN,
            tokenizer.ARTIC, tokenizer.ORNAMENT, tokenizer.PEDAL,
            tokenizer.OCTAVE, tokenizer.TUPLET_START, tokenizer.TUPLET_END,
            tokenizer.ARPEGGIO, tokenizer.REPEAT, tokenizer.JUMP)):
        return CAT_DECOR
    return CAT_UNKNOWN


def category_of(tid: int, tokenizer) -> str:
    return token_categories(tokenizer).get(tid, CAT_UNKNOWN)


# ── 状态 → 合法 token id 集合 ────────────────────────────────────────

_ID_CACHE: dict[tuple[tuple[int, int, int], str, int], frozenset[int]] = {}


def allowed_token_ids(state: str, tokenizer, *,
                      vocab_size: int | None = None) -> frozenset[int]:
    """某状态下合法的 token id 集合（采样用，按 tokenizer/状态/vocab 上界缓存）。

    标注类 token（FigV/Cad/Section/SecSum）**不在**采样允许集合内：它们由
    生成侧框架预插入，训练语料里也不出现（实测 FigV/Cad/Section 计数均为 0）。
    校验侧仍把它们当透明 token 接受。
    """
    state = resolve_state(state)
    if vocab_size is None:
        vocab_size = tokenizer.vocab_size
    key = (_tk_key(tokenizer), state, int(vocab_size))
    cached = _ID_CACHE.get(key)
    if cached is not None:
        return cached
    cats = allowed_next(state) - {CAT_ANNOTATION}
    cat_map = token_categories(tokenizer)
    ids = {
        tid for tid, cat in cat_map.items()
        if cat in cats and 0 <= tid < vocab_size
    }
    # EOS 只在可结束小节的状态合法；PAD/BOS/MASK 永不合法
    if state in (ST_DUR, ST_BEAT):
        eos = tokenizer.eos_token_id
        if 0 <= eos < vocab_size:
            ids.add(eos)
    ids.difference_update({
        tokenizer.pad_token_id, tokenizer.bos_token_id,
        tokenizer._token_to_id.get(tokenizer.MASK, -1),
    })
    result = frozenset(ids)
    _ID_CACHE[key] = result
    return result


# ── 整条流校验 ──────────────────────────────────────────────────────

SEVERITY_ERROR = 'error'
SEVERITY_WARNING = 'warning'


def validate_token_stream(tokens: Sequence[int], tokenizer,
                          *, check_structure: bool = True) -> list[dict]:
    """校验整条 token 流，返回违规列表。

    每条违规：``{'index', 'token', 'text', 'reason', 'severity'}``。
    硬违规（error）是语料里 0 出现的形态：非法类别转移、未知 token、
    Position 非单调、同 position 重复 (program, voice)、特殊 token 误用。
    软违规（warning）是转换器自身会产出的已知瑕疵：Position/时值超出小节
    容量（语料 176 首里 18 个 Position、71 个时值超限）。

    ``check_structure=False`` 只校验类别级转移。
    """
    cat_map = token_categories(tokenizer)
    pos_to_val = {tokenizer.encode_token(f'<Position {i}>'): i
                  for i in range(tokenizer.grid_size)}
    ts_to_name = {tokenizer.encode_token(f'<TimeSig {name}>'): name
                  for name in tokenizer.TIME_SIGNATURES}
    voice_ids = {tokenizer.encode_token(f'<Voice {v}>'): v
                 for v in range(len(tokenizer.VOICE_NAMES))}

    violations: list[dict] = []
    state = ST_BOS
    cur_pos = 0
    last_pos = -1
    capacity = tokenizer.bar_capacity('4/4', tokenizer.grid_size)
    program = 0
    slots_this_pos: set[tuple[int, int]] = set()

    def _viol(i: int, tid: int, reason: str,
              severity: str = SEVERITY_ERROR) -> None:
        try:
            text = tokenizer.decode_token(tid)
        except Exception:  # noqa: BLE001
            text = str(tid)
        violations.append({'index': i, 'token': tid, 'text': text,
                           'reason': reason, 'severity': severity})

    for i, tid in enumerate(tokens):
        cat = cat_map.get(tid, CAT_UNKNOWN)
        if cat == CAT_UNKNOWN:
            _viol(i, tid, 'unknown token')
            continue
        if cat == CAT_ANNOTATION:
            continue
        if cat == CAT_DECOR:
            if state not in _DECOR_STATES:
                _viol(i, tid, f'decoration not allowed in state {state}')
            continue
        if cat == CAT_SPECIAL:
            text = tokenizer.decode_token(tid)
            if text == '<EOS>' and state in (ST_DUR, ST_BEAT):
                continue
            if i == 0 and text == '<BOS>':
                state = ST_BOS
                continue
            _viol(i, tid, f'special token in state {state}')
            continue

        nxt = next_state(state, cat)
        if nxt is None:
            _viol(i, tid, f'illegal transition {state} -> {cat}')
            nxt = _fallback_state(cat, state)
            if nxt is None:
                continue

        if check_structure:
            if cat == CAT_BAR:
                cur_pos = 0
                last_pos = -1
                slots_this_pos = set()
                program = 0
            elif cat == CAT_POSITION:
                val = pos_to_val.get(tid)
                if val is not None:
                    if val <= last_pos:
                        _viol(i, tid,
                              f'Position {val} not increasing '
                              f'(last {last_pos})')
                    if val >= capacity:
                        _viol(i, tid,
                              f'Position {val} exceeds capacity {capacity}',
                              SEVERITY_WARNING)
                    last_pos = val
                    cur_pos = val
                    slots_this_pos = set()
            elif cat == CAT_TIMESIG:
                name = ts_to_name.get(tid)
                if name:
                    capacity = tokenizer.bar_capacity(name,
                                                      tokenizer.grid_size)
            elif cat == CAT_PROGRAM:
                program = _program_value(tid, tokenizer)
            elif cat == CAT_VOICE:
                v = voice_ids.get(tid)
                if v is not None:
                    if (program, v) in slots_this_pos:
                        _viol(i, tid,
                              f'slot (program={program}, voice={v}) repeated '
                              f'at Position {cur_pos}')
                    slots_this_pos.add((program, v))
            elif cat == CAT_DURATION:
                dur = _duration_value(tid, tokenizer)
                if dur > 0 and cur_pos + dur > capacity:
                    _viol(i, tid,
                          f'Duration {dur} at Position {cur_pos} exceeds '
                          f'capacity {capacity}', SEVERITY_WARNING)
        state = nxt

    return violations


def _fallback_state(cat: str, prev: str) -> str | None:
    for st, cats in _TRANSITIONS.items():
        if cat in cats:
            return _NEXT_STATE.get(cat, {}).get(st, prev)
    return None


def _duration_value(tid: int, tokenizer) -> int:
    text = tokenizer.decode_token(tid)
    prefix = tokenizer.DURATION
    if text.startswith(prefix) and text.endswith('>'):
        try:
            return int(text[len(prefix) + 1:-1])
        except ValueError:
            return 0
    return 0


def _program_value(tid: int, tokenizer) -> int:
    text = tokenizer.decode_token(tid)
    prefix = tokenizer.PROGRAM
    if text.startswith(prefix) and text.endswith('>'):
        try:
            return int(text[len(prefix) + 1:-1].split('_')[0])
        except ValueError:
            return 0
    return 0

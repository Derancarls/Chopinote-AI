"""推理生成模块：框架-内容分离自回归采样 → MusicXML 导出。

v0.3.2: 框架-内容分离架构。
  - A1 预插入所有框架 token (Bar/Tonic/TimeSig/Tempo/Clef/Position/Voice/Cadence)
  - 模型只在内容槽 (Voice token 之后) 采样 Note_ON/Rest/Velocity/Duration 等
  - B1 禁令从 ~570 暴降到 ~6 条规则

"""
from __future__ import annotations

import logging
import os
import tempfile
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

from .model import MusicTransformer
from .func_conditions import (
    NO_FUNC_ID,
    annotation_bar_func_ids,
    bar_index_per_token,
    build_func_ids,
    dominant_func_id,
    func_id_from_roman,
    position_per_token,
)
from chopinote_dataset import grammar as G
from chopinote_dataset.tokenizer import REMITokenizer, key_name_to_tonic_midi


@dataclass
class GenerationParams:
    """生成参数，A 设定初值，B 实时调整。"""
    temperature: float = 1.0
    top_k: int = 20
    rest_penalty: float = 0.0
    key_bias_strength: float = 2.0
    max_polyphony: int = 10
    complexity: float = 5.0
    lock_key: bool = True
    lock_time: bool = True
    lock_tempo: bool = True
    lock_program: bool = True
    prog_switch_strength: float = 1.0
    prog_switch_interval: int = 12

    # ── ABC 模块开关（v0.4.1 接线，默认 off）──────────────────────
    # 全部默认关闭：打开任何一个都会改变生成行为，使结果无法与历史
    # checkpoint 对比。消融时逐个打开（experiments/suites/abc.yaml）。
    use_contour_bias: bool = False      # ContourBias 对位方向偏置
    use_motif_guidance: bool = False    # apply_motif_guidance 动机引导
    use_note_on_range: bool = False     # build_note_on_range 音域禁令
    use_dramatic_curve: bool = False    # build_dramatic_curve + apply_dramatic_params
    use_affect_bias: bool = False       # AffectCalculator + apply_affect_bias
    # 显式的情感目标（AffectVector）。None = 没有目标：A1 规划层用曲式默认，
    # 采样层仍按每小节实测值计算偏置。不做推断。
    affect_target: object | None = None
    use_theory_bans: bool = True        # B1 乐理硬约束（平行五/八度、声部交叉、极端跳跃）
    use_range_bans: bool = True         # B1 音域硬约束（GM_INSTRUMENT_RANGES）
    use_motif_transform: bool = False   # MotifTransform 段首动机变形
    use_cadence_boost: bool = False     # cadence_ssf_boost 终止区 SSF 增强
    # chord_func_to_ssf 是 0/1 二值和弦音，与训练用的 _ssf_from_func_id
    # 带强度模板数值不兼容，故作为并列选项而非替换。
    ssf_template: str = 'weighted'      # 'weighted' | 'binary'
    enable_a3: bool = True              # A3 record_bar（现有行为）
    enable_c_feedback: bool = True      # C→B 禁令回灌（现有行为）

    def copy(self) -> GenerationParams:
        return GenerationParams(**self.__dict__)

    def apply_adjustments(self, adjustments: dict[str, float]) -> GenerationParams:
        """应用参数调整，按边界裁剪。"""
        CLAMPS = {
            'temperature': (0.55, 2.5),
            'rest_penalty': (0.0, 10.0),
            'key_bias_strength': (0.0, 5.0),
            'complexity': (1.0, 10.0),
            'top_k': (1, 100),
            'prog_switch_strength': (0.0, 5.0),
        }
        for k, delta in adjustments.items():
            if hasattr(self, k):
                old = getattr(self, k)
                new = old + delta
                if k in CLAMPS:
                    lo, hi = CLAMPS[k]
                    new = max(lo, min(hi, new))
                setattr(self, k, new)
        return self

logger = logging.getLogger(__name__)

# GM (General MIDI) 乐器名称映射
GM_INSTRUMENT_NAMES: dict[int, str] = {
    # Piano
    0: 'Acoustic Grand Piano', 1: 'Bright Acoustic Piano', 2: 'Electric Grand Piano',
    3: 'Honky-tonk Piano', 4: 'Electric Piano 1', 5: 'Electric Piano 2',
    6: 'Harpsichord', 7: 'Clavinet',
    # Chromatic Percussion
    8: 'Celesta', 9: 'Glockenspiel', 10: 'Music Box', 11: 'Vibraphone',
    12: 'Marimba', 13: 'Xylophone', 14: 'Tubular Bells', 15: 'Dulcimer',
    # Organ
    16: 'Drawbar Organ', 17: 'Percussive Organ', 18: 'Rock Organ',
    19: 'Church Organ', 20: 'Reed Organ', 21: 'Accordion', 22: 'Harmonica',
    23: 'Tango Accordion',
    # Guitar
    24: 'Acoustic Guitar (nylon)', 25: 'Acoustic Guitar (steel)',
    26: 'Electric Guitar (jazz)', 27: 'Electric Guitar (clean)',
    28: 'Electric Guitar (muted)', 29: 'Overdriven Guitar',
    30: 'Distortion Guitar', 31: 'Guitar Harmonics',
    # Bass
    32: 'Acoustic Bass', 33: 'Electric Bass (finger)', 34: 'Electric Bass (pick)',
    35: 'Fretless Bass', 36: 'Slap Bass 1', 37: 'Slap Bass 2',
    38: 'Synth Bass 1', 39: 'Synth Bass 2',
    # Strings
    40: 'Violin', 41: 'Viola', 42: 'Cello', 43: 'Contrabass',
    44: 'Tremolo Strings', 45: 'Pizzicato Strings', 46: 'Orchestral Harp',
    47: 'Timpani',
    # Ensemble
    48: 'String Ensemble 1', 49: 'String Ensemble 2',
    50: 'Synth Strings 1', 51: 'Synth Strings 2', 52: 'Choir Aahs',
    53: 'Voice Oohs', 54: 'Synth Choir', 55: 'Orchestral Hit',
    # Brass
    56: 'Trumpet', 57: 'Trombone', 58: 'Tuba', 59: 'Muted Trumpet',
    60: 'French Horn', 61: 'Brass Section', 62: 'Synth Brass 1',
    63: 'Synth Brass 2',
    # Reed
    64: 'Soprano Sax', 65: 'Alto Sax', 66: 'Tenor Sax', 67: 'Baritone Sax',
    68: 'Oboe', 69: 'English Horn', 70: 'Bassoon', 71: 'Clarinet',
    # Pipe
    72: 'Piccolo', 73: 'Flute', 74: 'Recorder', 75: 'Pan Flute',
    76: 'Blown Bottle', 77: 'Shakuhachi', 78: 'Whistle', 79: 'Ocarina',
    # Synth Lead
    80: 'Lead 1 (square)', 81: 'Lead 2 (sawtooth)', 82: 'Lead 3 (calliope)',
    83: 'Lead 4 (chiff)', 84: 'Lead 5 (charang)', 85: 'Lead 6 (voice)',
    86: 'Lead 7 (fifths)', 87: 'Lead 8 (bass + lead)',
    # Synth Pad
    88: 'Pad 1 (new age)', 89: 'Pad 2 (warm)', 90: 'Pad 3 (polysynth)',
    91: 'Pad 4 (choir)', 92: 'Pad 5 (bowed)', 93: 'Pad 6 (metallic)',
    94: 'Pad 7 (halo)', 95: 'Pad 8 (sweep)',
    # Synth Effects
    96: 'FX 1 (rain)', 97: 'FX 2 (soundtrack)', 98: 'FX 3 (crystal)',
    99: 'FX 4 (atmosphere)', 100: 'FX 5 (brightness)', 101: 'FX 6 (goblins)',
    102: 'FX 7 (echoes)', 103: 'FX 8 (sci-fi)',
    # Ethnic
    104: 'Sitar', 105: 'Banjo', 106: 'Shamisen', 107: 'Koto',
    108: 'Kalimba', 109: 'Bagpipe', 110: 'Fiddle', 111: 'Shanai',
    # Percussive
    112: 'Tinkle Bell', 113: 'Agogo', 114: 'Steel Drums',
    115: 'Woodblock', 116: 'Taiko Drum', 117: 'Melodic Tom',
    118: 'Synth Drum', 119: 'Reverse Cymbal',
    # Sound Effects
    120: 'Guitar Fret Noise', 121: 'Breath Noise', 122: 'Seashore',
    123: 'Bird Tweet', 124: 'Telephone Ring', 125: 'Helicopter',
    126: 'Applause', 127: 'Gunshot',
}

# 鼓组通常使用 program 114-119 以外的通道 10（GM 标准）
DRUM_KIT_NAME = 'Drums'

# GM 乐器音高范围 (MIDI note min, max)
# Program 112-127（打击乐/效果器）不受限制，MIDI note number 指代鼓件/音色而非音高
# 按 subtrack 细分音域（hand 分离用）
# 对钢琴类乐器：subtrack 0 = 右手（中高音区），subtrack 1 = 左手（低音区）
SUBTRACK_RANGES: dict[int, dict[int, tuple[int, int]]] = {
    p: {0: (48, 96), 1: (28, 72)} for p in range(8)  # piano 0-7
}
# ── 弦乐器 subtrack 级音域 — subtrack 0 = 一提/高音区, subtrack 1 = 二提/低音区
SUBTRACK_RANGES.update({
    40: {0: (62, 103), 1: (55, 88)},   # Violin
    41: {0: (55, 96), 1: (48, 84)},     # Viola
    42: {0: (42, 76), 1: (36, 67)},     # Cello
    43: {0: (32, 64), 1: (28, 55)},     # Contrabass
    44: {0: (62, 103), 1: (55, 88)},    # Tremolo Strings
    45: {0: (62, 103), 1: (55, 88)},    # Pizzicato Strings
})
# ── 弦乐合奏
for p in range(48, 52):
    SUBTRACK_RANGES[p] = {0: (55, 96), 1: (48, 84)}

# 30 个调名 → 7 个自然音级 (pitch class 0-11) 的映射
# 大调 = Ionian, 小调 = Aeolian (自然小调)
# key 格式与 REMITokenizer.KEY_NAMES 一致
KEY_TO_DIATONIC_PITCHES: dict[str, frozenset[int]] = {
    # ── 大调 ──
    'C':   frozenset({0, 2, 4, 5, 7, 9, 11}),
    'G':   frozenset({0, 2, 4, 6, 7, 9, 11}),
    'D':   frozenset({1, 2, 4, 6, 7, 9, 11}),
    'A':   frozenset({1, 2, 4, 6, 8, 9, 11}),
    'E':   frozenset({1, 3, 4, 6, 8, 9, 11}),
    'B':   frozenset({1, 3, 4, 6, 8, 10, 11}),
    'F#':  frozenset({1, 3, 5, 6, 8, 10, 11}),
    'C#':  frozenset({0, 1, 3, 5, 6, 8, 10}),
    'F':   frozenset({0, 2, 4, 5, 7, 9, 10}),
    'Bb':  frozenset({0, 2, 3, 5, 7, 9, 10}),
    'Eb':  frozenset({0, 2, 3, 5, 7, 8, 10}),
    'Ab':  frozenset({0, 1, 3, 5, 7, 8, 10}),
    'Db':  frozenset({0, 1, 3, 5, 6, 8, 10}),
    'Gb':  frozenset({1, 3, 5, 6, 8, 10, 11}),
    'Cb':  frozenset({1, 3, 4, 6, 8, 10, 11}),
    # 词表 Tonic 名是升号（A#/D#/G#），但上面的五度圈表用等音降号名；
    # 补别名，避免 `_detect_seed_key` / `_relative_key` 返回升号名时查表落空。
    'A#':  frozenset({0, 2, 3, 5, 7, 9, 10}),
    'D#':  frozenset({0, 2, 3, 5, 7, 8, 10}),
    'G#':  frozenset({0, 1, 3, 5, 7, 8, 10}),
    # ── 小调（自然小调） ──
    'Am':  frozenset({0, 2, 4, 5, 7, 9, 11}),
    'Em':  frozenset({0, 2, 4, 6, 7, 9, 11}),
    'Bm':  frozenset({1, 2, 4, 6, 7, 9, 11}),
    'F#m': frozenset({1, 2, 4, 6, 8, 9, 11}),
    'C#m': frozenset({1, 3, 4, 6, 8, 9, 11}),
    'G#m': frozenset({1, 3, 4, 6, 8, 10, 11}),
    'D#m': frozenset({1, 3, 5, 6, 8, 10, 11}),
    'A#m': frozenset({0, 1, 3, 5, 6, 8, 10}),
    'Dm':  frozenset({0, 2, 4, 5, 7, 9, 10}),
    'Gm':  frozenset({0, 2, 3, 5, 7, 9, 10}),
    'Cm':  frozenset({0, 2, 3, 5, 7, 8, 10}),
    'Fm':  frozenset({0, 1, 3, 5, 7, 8, 10}),
    'Bbm': frozenset({0, 1, 3, 5, 6, 8, 10}),
    'Ebm': frozenset({1, 3, 5, 6, 8, 10, 11}),
    'Abm': frozenset({1, 3, 4, 6, 8, 10, 11}),
}

GM_INSTRUMENT_RANGES: dict[int, tuple[int, int]] = {
    # ── Piano ──
    0: (21, 108), 1: (21, 108), 2: (21, 108), 3: (21, 108),
    4: (21, 108), 5: (21, 108), 6: (21, 108), 7: (21, 108),
    # ── Chromatic Percussion ──
    8: (60, 108), 9: (79, 108), 10: (60, 108), 11: (53, 108),
    12: (45, 99), 13: (65, 108), 14: (55, 79), 15: (48, 96),
    # ── Organ ──
    16: (36, 96), 17: (36, 96), 18: (36, 96), 19: (36, 96),
    20: (36, 96), 21: (48, 108), 22: (60, 84), 23: (48, 96),
    # ── Guitar ──
    24: (40, 88), 25: (40, 88), 26: (40, 88), 27: (40, 88),
    28: (40, 88), 29: (40, 88), 30: (40, 88), 31: (40, 88),
    # ── Bass ──
    32: (28, 60), 33: (28, 60), 34: (28, 60), 35: (28, 60),
    36: (28, 60), 37: (28, 60), 38: (24, 72), 39: (24, 72),
    # ── Strings ──
    40: (55, 103), 41: (48, 96), 42: (36, 76), 43: (28, 64),
    44: (55, 103), 45: (55, 103), 46: (35, 104), 47: (36, 62),
    # ── Ensemble ──
    48: (48, 96), 49: (48, 96), 50: (36, 96), 51: (36, 96),
    52: (48, 84), 53: (48, 84), 54: (36, 96), 55: (48, 96),
    # ── Brass ──
    56: (54, 89), 57: (40, 72), 58: (25, 52), 59: (54, 89),
    60: (48, 77), 61: (40, 89), 62: (36, 96), 63: (36, 96),
    # ── Reed ──
    64: (52, 82), 65: (49, 76), 66: (42, 69), 67: (34, 58),
    68: (58, 89), 69: (52, 77), 70: (34, 72), 71: (50, 96),
    # ── Pipe ──
    72: (74, 108), 73: (59, 96), 74: (60, 96), 75: (60, 96),
    76: (60, 96), 77: (60, 96), 78: (72, 100), 79: (60, 84),
    # ── Synth Lead ──
    80: (36, 96), 81: (36, 96), 82: (48, 96), 83: (48, 96),
    84: (48, 96), 85: (48, 96), 86: (48, 96), 87: (36, 96),
    # ── Synth Pad ──
    88: (36, 96), 89: (36, 96), 90: (36, 96), 91: (36, 96),
    92: (36, 96), 93: (36, 96), 94: (36, 96), 95: (36, 96),
    # ── Synth Effects ──
    96: (24, 96), 97: (24, 96), 98: (24, 96), 99: (24, 96),
    100: (24, 96), 101: (24, 96), 102: (24, 96), 103: (24, 96),
    # ── Ethnic ──
    104: (55, 96), 105: (55, 96), 106: (55, 96), 107: (48, 96),
    108: (48, 84), 109: (58, 79), 110: (55, 103), 111: (55, 96),
    # ── Percussive (112-119) + Sound Effects (120-127): 无音高限制 ──
}


# ── 乐器级复音上限 ─────────────────────────────────────────────
# 同 position 每 track 最大同时发音数，key = (program_start, program_end)
INSTRUMENT_POLYPHONY_CAP: dict[tuple[int, int], int] = {
    (0, 7): 10,      # Piano — full chords
    (8, 15): 6,      # Chromatic Percussion
    (16, 23): 6,     # Organ
    (24, 31): 4,     # Guitar
    (32, 39): 2,     # Bass — monophonic
    (40, 47): 2,     # Strings — monophonic
    (48, 51): 4,     # Ensemble strings
    (52, 55): 3,     # Vocal
    (56, 63): 2,     # Brass — monophonic
    (64, 71): 2,     # Reed/Woodwind — monophonic
    (72, 79): 2,     # Pipe/Flute — monophonic
    (80, 103): 6,    # Synth
    (104, 111): 2,   # Ethnic
    (112, 127): 8,   # Percussion/Effects
}


# 语料实测（v7 LMDB / 42,000 个 <Position>）：每个 Position 上**跨声部合计**
# 的音符数分布 —— 1 音 38.1%、2 音 24.8%、3 音 14.6%、4 音 8.8%、5 音 6.6%、
# 6 音 3.7%、≥7 音合计 3.6%。p99=8、p99.9=10。
#
# W4.2 只按 (prog, voice) 槽位限压（每槽 10），但同一 Position 上可以叠多个
# 声部：实测生成里 `<Position 14>` voice1 叠 10 个、voice0 叠 11 个，合计
# 21 个音全挤在同一个起音点上（-> 所有音挤在一起）。这里补一个**跨声部**的
# 每位置总音数上限。
#
# 取 6（而不是 p99.9 的 10）：改成 Position 顺序强制后仍有 69 个位置叠到 5 音
# （跨两个声部各 5 个），10 的上限正好卡在边界上、等于没拦住。降到 6 等价于
# 按 p96.4 截断，把 ≥7 音的 3.6% 挡在外面。
POSITION_NOTE_CAP = 6

# 语料实测（v7 LMDB / 73,713 个 (小节, 位置, 声部) 槽）：单槽和弦音数
# 1 音 72.07%、2 音 17.53%、3 音 7.13%、4 音 2.72%、5 音 0.43%，
# 6 音及以上合计只有 0.12%。
#
# `INSTRUMENT_POLYPHONY_CAP` 给钢琴的是 10（乐器级上限，覆盖多声部叠加），
# 单独用它挡不住「单声部在一个位置上叠 10 个音」—— 实测修复后仍有 12 个
# 位置是单声部叠满 10 个（全部落在每小节最后一个 Position，因为那里没有
# 下一个 Position 可推进）。这里给单槽和弦封顶。
#
# 取 4（覆盖语料 96.7% 的槽）：上一版取 5 时仍有 78 个位置叠到 5 音，
# 且**全部是单槽 5 音**（不是两声部叠加）—— 实测 5 音位置的槽分布形态
# 只有 `(5,)` 一种。降到 4 正好消掉这批。
SLOT_CHORD_CAP = 4


def get_polyphony_cap(program: int) -> int:
    """根据 program 返回乐器级复音上限。"""
    for (start, end), cap in INSTRUMENT_POLYPHONY_CAP.items():
        if start <= program <= end:
            return cap
    return 10  # fallback


def _parse_program(token_str: str) -> int:
    """从 '<Program N_M>' 或 '<Program N>' 提取 program number N。"""
    # token_str 形如 '<Program 0>' 或 '<Program 0_1>'
    val = token_str[len('<Program') + 1:-1]  # 去掉 '<Program ' 和 '>'
    return int(val.split('_')[0])


def _parse_subtrack(token_str: str) -> int:
    """从 '<Program N_M>' 提取 subtrack M，无后缀时返回 0。"""
    val = token_str[len('<Program') + 1:-1]
    parts = val.split('_')
    return int(parts[1]) if len(parts) > 1 else 0


def _parse_tonic_token(token_str: str, tokenizer) -> str | None:
    """Extract a tonic from v0.3 <Tonic> or legacy <Key>."""
    if token_str.startswith(tokenizer.TONIC):
        value = token_str[len(tokenizer.TONIC) + 1:-1]
    elif token_str.startswith('<Key'):
        value = token_str[len('<Key') + 1:-1]
    else:
        return None
    return value[:-1] if value.endswith('m') else value


# W2.4: 段落类型编号的单一真源在 tokenizer（`REMITokenizer.SECTION_TYPE_IDS`）。
# 旧表自带一份语义编号，与训练标注写出的编号不一致 —— 模型侧
# `section_type_embedding` 的「类型 4」和标注的「类型 4」不是同一种段落。
_SECTION_TYPE_IDS: dict[str, int] = dict(REMITokenizer.SECTION_TYPE_IDS)
for _alias, _target in REMITokenizer.SECTION_TYPE_ALIASES.items():
    _SECTION_TYPE_IDS[_alias] = REMITokenizer.section_type_id(_target)


def _func_category(func: str | None) -> int:
    """Map Roman-numeral harmony to 0=unknown, 1=T, 2=SD, 3=D, 4=SDom.

    Matching is by exact Roman numeral, never by prefix: `startswith('ii')`
    also matches `iii`, which silently classified the mediant as subdominant
    (and disagreed with `III`, which matched the tonic branch).

    v0.4.4: 判定表移进 `func_conditions`（与训练侧标注共用同一张
    `FUNC_NAME_TO_ID`），本函数只做转发，避免两处各写一份而漂移。
    """
    return func_id_from_roman(func)


def _bar_note_intervals(tokens: list[int], tokenizer) -> dict[int, list[int]]:
    """Collect tonic-relative Note_ON intervals for each bar."""
    result: dict[int, list[int]] = {}
    bar = -1
    for tid in tokens:
        if tid == tokenizer.bar_token_id:
            bar += 1
            result.setdefault(max(0, bar), [])
            continue
        ts = tokenizer.decode_token(tid)
        if ts.startswith(tokenizer.NOTE_ON):
            try:
                interval = int(ts[len(tokenizer.NOTE_ON) + 1:-1])
            except ValueError:
                continue
            result.setdefault(max(0, bar), []).append(interval)
    return result


class VoicePitchTracker:
    """Per-voice pitch history for the ABC modules that need it.

    ContourBias wants the previous two notes of every voice;
    AffectCalculator wants a bar's note intervals, beat positions and
    durations. Generation had neither, which is why those modules could not
    be wired. The tracker is fed one token at a time as the sampler emits
    them, and exposes a per-bar summary when a bar closes.

    State is deliberately explicit rather than derived by re-parsing
    all_tokens: the sampler needs the previous note of the *other* voices
    while it is still inside a bar, before that bar is complete.
    """

    def __init__(self, tokenizer, max_voices: int | None = None):
        self._tk = tokenizer
        self._max_voices = (max_voices if max_voices is not None
                            else len(tokenizer.VOICE_NAMES))
        self._note_prefix = tokenizer.NOTE_ON
        self._dur_prefix = tokenizer.DURATION
        self._pos_prefix = tokenizer.POSITION
        self._voice_prefix = tokenizer.VOICE
        self.reset()

    def reset(self) -> None:
        self._current_voice = 0
        self._current_position = 0
        self._pending: list[tuple[int, int, int]] = []  # (interval, pos, dur)
        self._pending_interval: int | None = None
        self._pending_position = 0
        # voice -> (prev_interval, prev_prev_interval)
        self._history: dict[int, tuple[int, int | None]] = {}
        self._bar_notes: list[tuple[int, int, int]] = []

    def feed(self, tid: int) -> None:
        """Consume one generated or framework token."""
        if tid == self._tk.bar_token_id:
            self._flush_pending()
            self._bar_notes = []
            self._current_position = 0
            return

        ts = self._tk.decode_token(tid)
        if ts.startswith(self._voice_prefix):
            try:
                v = int(ts[len(self._voice_prefix) + 1:-1])
            except ValueError:
                return
            if 0 <= v < self._max_voices:
                self._current_voice = v
            return
        if ts.startswith(self._pos_prefix):
            try:
                self._current_position = int(ts[len(self._pos_prefix) + 1:-1])
            except ValueError:
                self._current_position = 0
            return
        if ts.startswith(self._note_prefix):
            try:
                self._pending_interval = int(ts[len(self._note_prefix) + 1:-1])
            except ValueError:
                self._pending_interval = None
            self._pending_position = self._current_position
            return
        if ts.startswith(self._dur_prefix):
            try:
                dur = int(ts[len(self._dur_prefix) + 1:-1])
            except ValueError:
                dur = 1
            self._flush_pending(dur)

    def _flush_pending(self, duration: int = 0) -> None:
        if self._pending_interval is None:
            return
        interval = self._pending_interval
        self._pending_interval = None
        voice = self._current_voice
        prev = self._history.get(voice, (None, None))[0]
        self._history[voice] = (interval, prev)
        if duration > 0:
            self._bar_notes.append((interval, self._pending_position, duration))

    def prev_notes(self) -> dict[int, int]:
        """{voice: most recent interval} for ContourBias."""
        return {v: h[0] for v, h in self._history.items()}

    def prev_prev_notes(self) -> dict[int, int]:
        """{voice: second most recent interval} for ContourBias."""
        return {v: h[1] for v, h in self._history.items() if h[1] is not None}

    def bar_summary(self) -> tuple[list[int], list[int], list[int]]:
        """(note_intervals, beat_positions, durations) for AffectCalculator."""
        return (
            [n[0] for n in self._bar_notes],
            [n[1] for n in self._bar_notes],
            [n[2] for n in self._bar_notes],
        )

    @property
    def current_voice(self) -> int:
        return self._current_voice


def _build_inference_conditioning(
    tokens: list[int],
    tokenizer,
    model: MusicTransformer,
    a1,
    seed_bar_count: int,
    voice_plan: list[int],          # 未使用（保留位置参数以兼容调用方）
    gen_params: GenerationParams | None = None,
    seed_annotation: dict | None = None,
    ssf_state: dict | None = None,
) -> dict[str, torch.Tensor]:
    """Build training-aligned side channels for autoregressive inference.

    The model consumes several side channels in training. During KV-cache
    decoding only one new token is passed to forward(), so these fields must
    be reconstructed from the full token history on every step.

    gen_params selects the SSF variant (v0.4.1): 'weighted' uses the training
    templates, 'binary' uses chord_func_to_ssf, and use_cadence_boost
    strengthens the SSF inside a cadence zone.

    seed_annotation carries func / fig / cadence labels for the seed bars,
    computed by chopinote_model.seed_annotation with the same pure functions
    the training-side annotation pipeline uses. Without it the seed bars fall
    back to scanning tokens, which yields zeros for fig and cadence because a
    seed carries no <FigV> / <Cad> tokens — the mismatch this argument fixes.
    """
    from chopinote_model.dataset import _compute_voice_counts, _ssf_from_func_id

    if gen_params is None:
        gen_params = GenerationParams()

    n = len(tokens)
    if n == 0:
        empty_long = torch.empty(0, dtype=torch.long, device=next(model.parameters()).device)
        return {
            'measure_ids': empty_long,
            'section_ids': empty_long,
            'section_types': empty_long,
            'measure_in_section_ids': empty_long,
            'voice_count_ids': empty_long,
            'voice_ids': empty_long,
            'position_ids': empty_long,
            'dur_sat_ids': empty_long,
            'fig_ids': empty_long,
            'cadence_ids': empty_long,
            'func_sec_ids': empty_long,
            'func_bar_ids': empty_long,
            'func_beat_ids': empty_long,
            'ssf_fields': torch.empty(
                (0, model.config.ssf_dim),
                dtype=torch.float32,
                device=next(model.parameters()).device,
            ),
        }

    # token → (bar, position) 用 `func_conditions` 的扫描器，训练/推理共用同一
    # 份边界定义（`<Bar>` 复位 position、`<Position p>` 更新、其后的 token 归
    # 属该 position）。旧实现自己重扫一遍，与 func 通道的扫描可能漂移。
    _bar_scan = bar_index_per_token(tokens, tokenizer.bar_token_id)
    # model 的 position 映射可能缺（use_dur_sat/use_voice_bias 都关时），
    # 回退到 tokenizer 的默认表。
    _pos_map = getattr(model, 'position_tid_to_value', None)
    position_vals = position_per_token(
        tokens, tokenizer.bar_token_id, _pos_map)
    bar_ids = [max(0, b) for b in _bar_scan]

    bar_count = max(bar_ids) + 1

    # bar 号 → 该 bar 首个 token 的下标（`<Bar>` 自身）。seed 段落条件按
    # token 位置取值，需要这个映射。
    _bar_first_token: dict[int, int] = {}
    for _i, _b in enumerate(bar_ids):
        _bar_first_token.setdefault(_b, _i)

    def _first_token_of_bar(b: int):
        return _bar_first_token.get(b)

    # ── Seed 段 Section 标注（v0.4.4-fix14）──────────────────────
    #
    # `_section_info` 旧实现对 seed 区恒返回 (0, 0, min(bar_idx, max))：
    # 训练侧 dataset 用真实 sec 标注产出 section_ids / section_types /
    # measure_in_section，推理侧 seed 区却全是 0 —— 模型训练时见过真实段落
    # 条件，推理时整个 seed 被当成「无 Section」。而 `seed_annotation['sec']`
    # 早已用与训练侧同源的 `structure_annotator._analyze_tokens` 算好标注，
    # 只是此前只被 func 通道使用。
    #
    # 这里复用该标注，用 dataset 的同一套展开函数生成 per-bar 条件，不重复
    # 实现 Section 分析算法。
    #
    # ## ID namespace
    #
    # 训练侧的 section_id 是「段落序号（1-based）」，生成区是「A1 段序号 + 1」，
    # 两者都从 1 开始 —— 直接混用会让 `same_instance` 把 seed 第 1 段与生成区
    # 第 1 段判成同一实例（sec_bias 的 α 项），破坏 same-instance bias。
    # 因此生成区的 ID 从 seed 段数之后接着编，保持全局唯一。
    # seed 段的 per-token 段落条件（v0.4.4-fix14）。
    #
    # 必须**逐 token** 映射，不能按 bar 查表：标注是 per-token 的
    # （`structure_annotator` 产出），段首 token 可能落在某个 bar 的中间
    # （`<Bar>` 之后、首个内容 token 之前），按 bar 取值会在段边界上差
    # 一两个 token —— 训练侧 `dataset` 是逐 token 的，推理侧必须同样逐 token。
    seed_sec_per_token: dict[int, tuple[int, int, int]] = {}
    n_seed_sections = 0
    if seed_annotation and seed_bar_count > 0:
        _sec_ann = seed_annotation.get('sec') or {}
        if _sec_ann:
            try:
                from chopinote_model.dataset import (
                    _compute_measure_in_section,
                    _expand_section_arrays,
                )
                # 标注只覆盖 seed 前缀（`annotate_seed_tokens` 对 seed tokens
                # 算），长度是 `len(sec['section_ids'])`，不是含生成区的 `n`。
                # `_expand_section_arrays` 会校验长度一致，因此必须按标注自身
                # 的长度展开。
                _ann_len = len(_sec_ann.get('section_ids') or [])
                if _ann_len == 0:
                    raise ValueError('seed sec 标注缺少 per-token section_ids')
                _ids_t, _types_t = _expand_section_arrays(
                    _sec_ann, _ann_len, 0, _ann_len)
                _ms_full = _compute_measure_in_section(
                    tokens[:_ann_len], _sec_ann)
                _max_ms = model.config.max_measures_in_section
                for i in range(_ann_len):
                    seed_sec_per_token[i] = (
                        int(_ids_t[i]),
                        int(_types_t[i]),
                        min(max(_ms_full[i], 0), _max_ms),
                    )
                # seed 段数 = 标注里的最大 section_id（1-based 段落序号）
                n_seed_sections = max(
                    (v[0] for v in seed_sec_per_token.values()), default=0)
            except Exception as e:  # noqa: BLE001
                # 不静默吞掉：失败会让 seed 段落条件退化成 0，与旧行为一致
                # 但必须可见。
                logger.warning(
                    'seed 段落条件展开失败，seed 区退化为无 Section: %r', e)
                seed_sec_per_token = {}
                n_seed_sections = 0

    def _section_info(bar_idx: int) -> tuple[int, int, int]:
        """按 **bar** 取段落条件（生成区用；seed 区走 per-token 映射）。"""
        if bar_idx < seed_bar_count or not getattr(a1, 'sections', None):
            return 0, 0, min(bar_idx, model.config.max_measures_in_section)
        relative_bar = bar_idx - seed_bar_count
        for sec_idx, sec in enumerate(a1.sections):
            if sec.start_bar <= relative_bar < sec.start_bar + sec.bars:
                # ID 从 seed 段数之后接着编，避免与 seed 段撞 same_instance。
                # 上界保护：section_embedding 只有 max_sections+1 行，
                # 超界会索引越界 —— 超出的段落退化到 NO_SECTION_ID。
                sid = n_seed_sections + sec_idx + 1
                if sid > model.config.max_sections:
                    return (0, 0,
                            min(relative_bar - sec.start_bar,
                                model.config.max_measures_in_section))
                return (
                    sid,
                    _SECTION_TYPE_IDS.get(sec.type, 0),
                    min(
                        relative_bar - sec.start_bar,
                        model.config.max_measures_in_section,
                    ),
                )
        return 0, 0, min(relative_bar, model.config.max_measures_in_section)

    section_info = [_section_info(b) for b in range(bar_count)]
    _max_sid = max((s[0] for s in section_info), default=0)
    if _max_sid > model.config.max_sections:
        logger.warning(
            'section_id 最大值 %d 超过 max_sections=%d，超界段落已退化为 '
            'NO_SECTION_ID（same-instance bias 对这些段落不生效）',
            _max_sid, model.config.max_sections)
    note_intervals = _bar_note_intervals(tokens, tokenizer)

    # ── Seed 标注（v0.4.1）：与训练侧同源 ─────────────────────────
    # func / fig / cadence labels for seed bars, computed with the same pure
    # functions the training annotation pipeline runs. A seed carries no
    # <FigV> / <Cad> tokens, so scanning tokens would leave those channels at
    # zero while training fills them from LMDB labels.
    seed_side: dict[str, list[int]] = {}
    seed_bar_func_ids: dict[int, int] = {}
    if seed_annotation:
        # 同一张映射表 + 同一个 schema 门禁（v1 标注视为无标注），与训练侧
        # `dataset.__getitem__` 完全同源；不再就地 `_FUNC_NAME_TO_ID.get`。
        seed_bar_func_ids = annotation_bar_func_ids(
            seed_annotation.get('func'))
        try:
            from chopinote_model.seed_annotation import (
                side_channels_from_annotation)
            seed_side = side_channels_from_annotation(
                seed_annotation, n, tokenizer.bar_token_id, tokens)
        except Exception as e:  # noqa: BLE001
            # 不静默吞掉：side_channels 是纯函数，失败说明标注结构有问题，
            # 继续跑会让 seed 的 fig/cadence 侧信道悄悄退化成 0。
            logger.warning('seed side channels 展开失败，seed 区 fig/cadence '
                           '回退到 token 扫描: %r', e)
            seed_side = {}

    def _ssf_for_bar(bar_idx: int) -> list[float]:
        # Training builds the SSF field from the bar-level functional label
        # for every bar, seed bars included (_build_ssf_from_func_ids). A note
        # histogram is a different distribution, so it would only be used
        # when no func label is available for that bar.
        if bar_idx < seed_bar_count and bar_idx in seed_bar_func_ids:
            return _ssf_from_func_id(
                seed_bar_func_ids[bar_idx], model.config.ssf_dim)

        intervals = (
            note_intervals.get(bar_idx, [])
            if bar_idx < seed_bar_count else []
        )
        if intervals:
            counts = [0] * model.config.ssf_dim
            for interval in intervals:
                if 0 <= interval % 12 < len(counts):
                    counts[interval % 12] += 1
            peak = max(counts)
            if peak > 0:
                return [count / peak for count in counts]

        if bar_idx >= seed_bar_count and getattr(a1, 'harmony', None):
            chord = a1.get_chord(bar_idx - seed_bar_count)
            if chord is not None:
                field = None
                if gen_params.ssf_template == 'binary':
                    # chord_func_to_ssf emits 0/1 chord tones, which is
                    # numerically incompatible with the weighted training
                    # templates — hence an explicit opt-in rather than a
                    # replacement.
                    from chopinote_abc.planner import chord_func_to_ssf
                    try:
                        field = chord_func_to_ssf(
                            chord.func, getattr(a1.seed_context, 'final_key', 'C')
                            if a1.seed_context else 'C')
                    except Exception:  # noqa: BLE001
                        field = None
                if field is None:
                    field = _ssf_from_func_id(
                        _func_category(chord.func), model.config.ssf_dim)

                if gen_params.use_cadence_boost:
                    sec_id, _, _ = _section_info(bar_idx)
                    cadence = None
                    for sec in getattr(a1, 'sections', []) or []:
                        if sec_id and sec.type and bar_idx - seed_bar_count >= (
                                sec.start_bar + sec.bars - 2):
                            cadence = getattr(sec, 'cadence', None)
                    if cadence and cadence != 'none':
                        from chopinote_abc.planner import cadence_ssf_boost
                        try:
                            field = cadence_ssf_boost(cadence, field)
                        except Exception:  # noqa: BLE001
                            pass
                return field

        return _ssf_from_func_id(0, model.config.ssf_dim)

    ssf_by_bar = [_ssf_for_bar(b) for b in range(bar_count)]

    # ── Functional Harmony 三粒度（v0.4.4：与训练侧同源）────────────
    #
    # 训练侧 `dataset.__getitem__` 从 LMDB 的 func 标注展开三路条件；推理侧
    # 必须产出**同语义**的条件。两者共用 `func_conditions` 的编码表与展开
    # 函数，分歧只可能出现在「数据来源」上：
    #
    #   * seed 区 —— 标注（`seed_annotation`）与训练侧 LMDB 标注同源，
    #     三路都走 `build_func_ids`；
    #   * 生成区 —— A1 只规划到 bar 级，因此只有 bar 通道有真实数据。
    #     beat 通道在生成区**没有** beat 级规划，不得用 bar 值伪装（见下方
    #     `func_beat_ids`）。
    #
    # 标注在整条前缀上展开（`tokens` 含已生成部分），取值只取决于每个 token
    # 自身的 (bar, position)，因此在生成区切片使用不会改变 seed 区的结果；
    # 反过来只喂 seed 前缀会让「同一个 seed 在不同生成长度下条件不同」。
    seed_func_full: dict[str, list[int]] | None = None
    if seed_annotation:
        # 段落序号必须与**产出该 func 标注的 SSF** 一致：`annotate_from_ssf`
        # 的 section_funcs[i] 与 `tonic_fields[i]` 下标对齐，而后者与
        # `ssf['section_start_bars']` 下标对齐。优先直接用标注里的
        # section_start_bars；缺失时按同一算法从 sec / ssf 的 token offset
        # 重新推导（与训练侧 dataset 的推导完全同构）。
        _ssf_ann = seed_annotation.get('ssf') or {}
        _sec_ann = seed_annotation.get('sec') or {}
        seed_func_full = build_func_ids(
            tokens, seed_annotation.get('func'),
            bar_token_id=tokenizer.bar_token_id,
            position_tid_to_value=getattr(
                model, 'position_tid_to_value', None),
            section_start_bars_override=_ssf_ann.get('section_start_bars'),
            section_token_positions=(
                _sec_ann.get('section_token_positions')
                or _ssf_ann.get('section_boundaries')),
            warn_missing_beat=True,
        )

    def _seed_func(channel: str, token_idx: int) -> int:
        if seed_func_full is None:
            return NO_FUNC_ID
        values = (seed_func_full or {}).get(channel)
        if values is None or token_idx >= len(values):
            return NO_FUNC_ID
        return values[token_idx]

    def _planned_func_for_bar(bar_idx: int) -> int:
        """生成区 bar 级功能：罗马数字 → 与标注侧同一张 ID 表。"""
        if not getattr(a1, 'harmony', None):
            return 0
        chord = a1.get_chord(bar_idx - seed_bar_count)
        return func_id_from_roman(chord.func if chord else None)

    def _func_for_bar(bar_idx: int) -> int:
        if bar_idx < seed_bar_count:
            return seed_bar_func_ids.get(bar_idx, 0)
        return _planned_func_for_bar(bar_idx)

    func_by_bar = [_func_for_bar(b) for b in range(bar_count)]

    # 段落级：训练侧的 `section_funcs` 来自整段 TonicField 场分类，推理侧
    # 只有 bar 级规划，因此取「该段内规划和弦的主导功能」（忽略 0，平局取
    # 先出现者）。旧实现用 `setdefault` 取**段首和弦**，与段落级语义无关。
    planned_by_section: dict[int, list[int]] = {}
    for rel_bar in range(max(0, bar_count - seed_bar_count)):
        sec_id = section_info[seed_bar_count + rel_bar][0]
        planned_by_section.setdefault(sec_id, []).append(
            _planned_func_for_bar(seed_bar_count + rel_bar))
    func_by_section: dict[int, int] = {
        sec_id: dominant_func_id(values)
        for sec_id, values in planned_by_section.items()
    }

    voice_counts = _compute_voice_counts(tokens)
    device = next(model.parameters()).device
    input_tensor = torch.tensor([tokens], dtype=torch.long, device=device)
    zeros = torch.zeros(n, dtype=torch.long, device=device)
    voice_ids = (
        model._build_voice_ids(input_tensor)[0]
        if model.config.use_voice_identity else zeros
    )
    dur_sat_ids = (
        model._build_dur_sat_ids(input_tensor)[0]
        if model.config.use_dur_sat else zeros
    )
    fig_ids = (
        model._build_voicefig_ids(input_tensor)[0]
        if model.config.use_figuration else zeros
    )
    cadence_ids = (
        model._build_cadence_ids(input_tensor)[0]
        if model.config.use_cadence else zeros
    )

    # Seed bars: prefer the annotation over token scanning. A seed carries no
    # <FigV> / <Cad> tokens, so _build_voicefig_ids / _build_cadence_ids
    # return 0 for the whole seed region while training fills it from LMDB
    # labels. Only the seed region is overridden; generated bars keep using
    # the framework tokens A1 injects.
    if seed_side and seed_bar_count > 0:
        seed_idx = [i for i in range(n) if bar_ids[i] < seed_bar_count]
        for name, target in (('fig_ids', fig_ids), ('cadence_ids', cadence_ids)):
            values = seed_side.get(name)
            if not values:
                continue
            for i in seed_idx:
                if i < len(values):
                    target[i] = values[i]

    # ── SSF: causal sliding field (v0.4.2-fix9~fix11) ──────────────────────
    #
    # 旧实现按小节平铺（`ssf_by_bar[bar_ids[i]]`），与本轮修掉的训练侧
    # 泄露同源：整小节一个值。v0.4.2-fix11 改为对当前完整前缀调用与训练完全相同的
    # compute_ssf_causal，保证训练/推理口径一致。
    #
    # 推理侧天然的因果性：all_tokens 就是 x[0..t]，所以现场累积必然只看
    # 过去，不需要额外做 mask。
    if model.config.ssf_dim == 36:
        try:
            from chopinote_model.ssf import compute_ssf_causal
            _ts = '4/4'
            try:
                for _i, _tid in enumerate(tokens[:64]):
                    _nm = tokenizer.decode_token(_tid)
                    if isinstance(_nm, str) and _nm.startswith(tokenizer.TIMESIG):
                        _ts = _nm[len(tokenizer.TIMESIG):].strip().rstrip('>').strip()
                        break
            except Exception:  # noqa: BLE001
                pass
            # v0.4.2-fix21: 传段落边界，否则 TonicField 永不按段重置。
            #
            # 注意：不能直接用 SectionPlan.start_bar —— 该字段虽然声明了，
            # 但 A1 里没有任何地方给它赋值（恒为 0），是个死字段。
            # 这里按各段 bars 自己累加，与 get_section_tension_range 的
            # 算法保持一致。
            _sec_starts = None
            try:
                _secs = getattr(a1, 'sections', None) or []
                if len(_secs) > 1:
                    # v0.4.2-fix35: 必须加 seed_bar_count 换成**绝对** bar 号。
                    #
                    # `a1.sections` 描述的是**生成区**的段落，从 0 累加得到的是
                    # 「生成区相对 bar 号」。但下面传给 compute_ssf_causal 的
                    # `tokens` 是**含 seed 的完整前缀**，而 sec_starts 在
                    # SSF 实现里是**绝对 bar 号**。
                    #
                    # 实测（3 seed bar + 4 生成 bar 分 2 段）：绝对起点
                    # [3,5] → TonicField 0.615；相对起点 [0,2] → 0.541。
                    # 训练侧 `dataset.py` 用 `_section_start_bars_for()` 从
                    # token 流算的是绝对 bar 号 → 训练/推理口径不一致。
                    _acc = int(seed_bar_count)
                    _starts = []
                    for _s in _secs:
                        _starts.append(_acc)
                        _acc += max(1, int(getattr(_s, 'bars', 0) or 0))
                    _sec_starts = _starts
            except Exception:  # noqa: BLE001
                _sec_starts = None
            # v0.4.2-fix23: 增量计算。
            #
            # 旧实现每一步都对**完整前缀**调用 compute_ssf_causal，却只取
            # 最后 n 个 —— 生成第 t 个 token 要重算前 t 个 token，全程 O(T²)。
            # 实测 2048 token 的完整生成要 199 秒，其中绝大部分是这个浪费。
            #
            # 增量版只处理新增 token，整体 O(T)。实测同为 2048 token：
            # 199.5s → 0.60s（334x）。
            _rows = None
            if ssf_state is not None:
                _inc = ssf_state.get('inc')
                _seen = ssf_state.get('seen', 0)
                try:
                    if _inc is None:
                        from chopinote_model.ssf import IncrementalSSF
                        _inc = IncrementalSSF(
                            tokenizer, section_start_bars=_sec_starts,
                            time_signature=_ts,
                            grid_size=getattr(tokenizer, 'grid_size', 32))
                        ssf_state['inc'] = _inc
                        _seen = 0
                    # 前缀只可能追加，不会回退；若变了（如重试回滚）则重建
                    if len(tokens) < _seen:
                        _inc.reset(_sec_starts, _ts)
                        _seen = 0
                    if len(tokens) > _seen:
                        _inc.feed_many(tokens[_seen:])
                        ssf_state['seen'] = len(tokens)
                    _rows = _inc.last_rows(n)
                except Exception:  # noqa: BLE001
                    ssf_state.pop('inc', None)
                    _rows = None
            if _rows is None:
                _rows = compute_ssf_causal(
                    tokens, section_start_bars=_sec_starts,
                    time_signature=_ts,
                    grid_size=getattr(tokenizer, 'grid_size', 32))
            ssf_fields = torch.tensor(
                _rows[-n:], dtype=torch.float32, device=device)
            # W4.3: `ssf_template` / `use_cadence_boost` 此前在 36 维分支
            # **不可达** —— 它们只在 `_ssf_for_bar` 里生效，而 ssf_dim 恒为 36
            # 时走的是 `compute_ssf_causal` 那条路，`_ssf_for_bar` 的结果被
            # 丢弃。这两个开关因此是死参数（ablation 里设了也没效果）。
            # 现在作为**显式 opt-in 覆盖**接到 LocalField（dim 12:24）上：
            # 只对生成区（bar >= seed_bar_count）生效，默认关闭时行为不变。
            if (gen_params.ssf_template == 'binary'
                    or gen_params.use_cadence_boost):
                for _i in range(n):
                    if bar_ids[_i] < seed_bar_count:
                        continue
                    _bar_field = _ssf_for_bar(bar_ids[_i])[:12]
                    ssf_fields[_i, 12:24] = torch.tensor(
                        _bar_field, dtype=torch.float32, device=device)
        except Exception as _e:  # noqa: BLE001
            # 兜底：退化为「中性均匀分布」，保证生成不中断。
            #
            # 不能用旧的 ssf_by_bar 兜底：那是 12 维 func 模板，而
            # ssf_dim=36 时 _ssf_from_func_id 会在尾部补 24 个 0.5，于是
            # Local/Beat 两路永远是常数 0.5 —— 训练时模型看到的是三个真实
            # 概率分布，推理时看到两个常数通道，条件分布完全错配。
            # 均匀分布 [1/12]*12 × 3 至少与「空窗口」的语义一致。
            #
            # W4.4: **必须出声**。此前这条 fallback 完全静默 —— 一旦
            # `compute_ssf_causal` 抛异常（旧版本是 scripts/ 打包路径失败），
            # 整个生成过程的 SSF 条件退化成均匀分布而无人知晓，输出看起来
            # 「正常」但条件分布与训练完全错配。
            logger.warning(
                'SSF 因果场计算失败，退化为均匀分布（条件错配，结果不可与'
                '训练口径比较）: %r', _e)
            _uniform = [1.0 / 12.0] * 12
            ssf_fields = torch.tensor(
                [_uniform + _uniform + _uniform for _ in range(n)],
                dtype=torch.float32, device=device)
    else:
        ssf_fields = torch.tensor(
            [ssf_by_bar[bar_ids[i]] for i in range(n)],
            dtype=torch.float32, device=device,
        )

    # ── section 三通道（v0.4.4-fix14）────────────────────────────
    #
    # seed 区走 **per-token** 标注映射（与训练侧 `dataset` 逐 token 同源）；
    # 生成区走 A1 段落规划（按 bar）。旧实现对 seed 区恒用 `_section_info`
    # 的 (0, 0, min(bar_idx, max))，整个 seed 被当成「无 Section」。
    def _sec_channel(i: int, col: int) -> int:
        if bar_ids[i] < seed_bar_count:
            hit = seed_sec_per_token.get(i)
            return hit[col] if hit is not None else 0
        return section_info[bar_ids[i]][col]

    return {
        'measure_ids': torch.tensor(bar_ids, dtype=torch.long, device=device),
        'section_ids': torch.tensor(
            [_sec_channel(i, 0) for i in range(n)],
            dtype=torch.long, device=device),
        'section_types': torch.tensor(
            [_sec_channel(i, 1) for i in range(n)],
            dtype=torch.long, device=device),
        'measure_in_section_ids': torch.tensor(
            [_sec_channel(i, 2) for i in range(n)],
            dtype=torch.long, device=device),
        'voice_count_ids': torch.tensor(voice_counts, dtype=torch.long, device=device),
        'voice_ids': voice_ids,
        'position_ids': torch.tensor(position_vals, dtype=torch.long, device=device),
        'dur_sat_ids': dur_sat_ids,
        'fig_ids': fig_ids,
        'cadence_ids': cadence_ids,
        # ── func_sec_ids ──
        # seed 区走标注展开（与训练侧逐 token 同源）；生成区走 A1 段落规划。
        # `_section_info` 对 seed 区恒返回 0，因此旧实现在整个 seed 区把
        # `func_sec_ids` 填成 0，训练侧的 section_funcs 条件在推理时丢失。
        'func_sec_ids': torch.tensor(
            [
                _seed_func('func_sec_ids', i) if bar_ids[i] < seed_bar_count
                else func_by_section.get(section_info[bar_ids[i]][0],
                                         NO_FUNC_ID)
                for i in range(n)
            ],
            dtype=torch.long,
            device=device,
        ),
        # ── func_bar_ids ──
        # seed 区同样走标注展开（旧实现用 `seed_bar_func_ids` 按 bar 查表，
        # 与标注展开在「第一个 <Bar> 之前」等边界上不同）；生成区走规划。
        'func_bar_ids': torch.tensor(
            [
                _seed_func('func_bar_ids', i) if bar_ids[i] < seed_bar_count
                else func_by_bar[bar_ids[i]]
                for i in range(n)
            ],
            dtype=torch.long,
            device=device,
        ),
        # ── func_beat_ids ──
        # 训练侧的 beat 通道是真正的 (bar, position) 级标注，缺标注处为 0。
        # A1 只规划到 bar 级 —— **不得**把 bar 值复制到 beat 通道（那是把
        # bar 级条件伪装成 beat 级条件，模型在推理时看到的分布训练时从未
        # 出现过）。生成区没有 beat 级规划，因此恒为 0（PAD/未知），与
        # 训练侧「该 position 无 beat 标注」的语义一致。
        'func_beat_ids': torch.tensor(
            [
                _seed_func('func_beat_ids', i) if bar_ids[i] < seed_bar_count
                else NO_FUNC_ID
                for i in range(n)
            ],
            dtype=torch.long,
            device=device,
        ),
        'ssf_fields': ssf_fields,
    }


def _split_token_bars(tokens: list[int], tokenizer) -> list[list[int]]:
    """Split a token stream into complete Bar-leading segments."""
    bars: list[list[int]] = []
    current: list[int] = []
    for tid in tokens:
        if tid == tokenizer.bar_token_id:
            if current:
                bars.append(current)
            current = []
        if current or tid == tokenizer.bar_token_id:
            current.append(tid)
    if current and current[0] == tokenizer.bar_token_id:
        bars.append(current)
    return bars


# ═══════════════════════════════════════════════════════════════
#  Stage 3 — 逐段迭代生成 (ABC Engine v2, v0.3.2 框架-内容分离)
# ═══════════════════════════════════════════════════════════════

# ── v0.3.2: 框架-内容分离常量 ──────────────────────────────────
_MAX_CONTENT_TOKENS_PER_SLOT = 12  # 每个内容槽最多生成的 token 数
_FRAMEWORK_FORWARD_BATCH = 16       # 框架 token 批量 forward 大小

# ── v0.3.2: 终止区参数 ─────────────────────────────────────────
CADENCE_ZONE_LENGTH: dict[str, int] = {
    'PAC': 2, 'IAC': 2, 'HC': 1, 'DC': 1, 'PC': 2,
}
CADENCE_TEMPERATURE_DELTA: dict[str, float] = {
    'PAC': -0.2, 'IAC': -0.1, 'HC': 0.0, 'DC': 0.0, 'PC': -0.15,
}


@torch.no_grad()
def stage3_iterative_generate(
    model: MusicTransformer,
    tokenizer,
    seed_tokens: list[int],
    max_bars: int = 64,
    form: str = 'free',
    max_retries: int = 2,
    base_temperature: float = 1.0,
    top_k: int = 20,
    voice_plan: list[int] | None = None,  # v0.3.2: 活跃声部, None=全开
    abc_logger=None,
    gen_params: GenerationParams | None = None,
    seed_annotation: dict | None = None,
    model_vocab_size: int | None = None,
) -> tuple[list[int], dict | None]:
    """Stage 3 逐段迭代生成 + ABC Engine 闭环 (框架-内容分离版)。

    v0.3.2 核心改动:
      - A1.build_framework() 预插入全部框架 token
      - 模型只填内容槽 (Voice token 之后的 content slot)
      - B1 禁令从 ~570 暴降到 ~6 条规则

    gen_params 控制 v0.4.1 接线的 ABC 模块，全部默认关闭。

    seed_annotation 为 seed 的 func / fig / cadence 标注。省略时现场用
    chopinote_model.seed_annotation 计算，与训练侧标注管线同源。
    """
    from chopinote_abc.database import A1DB, A2DB, A3DB, SeedContext
    from chopinote_abc.planner import (plan_structure, plan_harmony,
                                         detect_active_voices)

    if gen_params is None:
        gen_params = GenerationParams()

    if seed_annotation is None:
        try:
            from chopinote_model.seed_annotation import annotate_seed_tokens
            seed_annotation = annotate_seed_tokens(seed_tokens, tokenizer)
        except Exception:  # noqa: BLE001
            seed_annotation = None

    # Dropout must be off: callers that do not call model.eval() themselves
    # (any third-party caller of this public entry point) would otherwise
    # sample with dropout active and produce different output for the same
    # seed. Restore the previous mode so a caller that was mid-training is
    # not silently switched.
    was_training = model.training
    model.eval()
    try:
        return _stage3_iterative_generate_impl(
            model, tokenizer, seed_tokens, max_bars, form, max_retries,
            base_temperature, top_k, voice_plan, abc_logger, gen_params,
            seed_annotation, model_vocab_size)
    finally:
        if was_training:
            model.train()


def _stage3_iterative_generate_impl(
    model: MusicTransformer,
    tokenizer,
    seed_tokens: list[int],
    max_bars: int,
    form: str,
    max_retries: int,
    base_temperature: float,
    top_k: int,
    voice_plan: list[int] | None,
    abc_logger,
    gen_params: GenerationParams,
    seed_annotation: dict | None = None,
    model_vocab_size: int | None = None,
) -> tuple[list[int], dict | None]:
    from chopinote_abc.database import A1DB, A2DB, A3DB, SeedContext
    from chopinote_abc.planner import (plan_structure, plan_harmony,
                                         detect_active_voices)

    device = next(model.parameters()).device
    bar_id = tokenizer.bar_token_id
    seed_bar_count = sum(1 for t in seed_tokens if t == bar_id)

    # ── v0.3.2: VoicePlan 自动检测 ──
    if voice_plan is None:
        voice_plan = detect_active_voices(seed_tokens, tokenizer)
        if abc_logger:
            abc_logger.info('A1', f'VoicePlan auto-detect: {voice_plan} '
                            f'({len(voice_plan)} voices)')

    # ── 日志 ──
    if abc_logger:
        seed_name = getattr(abc_logger, 'seed_name', '')
        ckpt_step = getattr(model, '_ckpt_step', 0)
        ckpt_loss = getattr(model, '_ckpt_loss', 0.0)
        abc_logger.session_start(
            seed_tokens_count=len(seed_tokens),
            seed_bars=seed_bar_count,
            checkpoint_step=ckpt_step,
            checkpoint_loss=ckpt_loss,
        )

    # v0.4.4-fix7: modulation_allowance / cadence_strength / harmonic_rhythm
    # 作用在 A1 规划层（调性变化、终止式、和声节奏），不再是 Stage3 的表面
    # 偏置。没有显式 affect 目标时全为 None → planner 用曲式默认。
    _affect_plan = _affect_planning_params(gen_params)

    a1 = A1DB(sections=plan_structure(
        seed_tokens, tokenizer, seed_bar_count + max_bars,
        form, seed_bar_count,
        modulation_allowance=_affect_plan['modulation_allowance'],
        cadence_strength=_affect_plan['cadence_strength']))
    seed_programs: list[int] = []
    for tid in seed_tokens:
        ts = tokenizer.decode_token(tid)
        if ts.startswith(tokenizer.PROGRAM):
            prog = _parse_program(ts)
            if prog not in seed_programs:
                seed_programs.append(prog)
    a1.seed_context = SeedContext(
        final_key=_detect_seed_key(seed_tokens, tokenizer),
        bar_count=seed_bar_count,
        programs=seed_programs,
    )
    a1.harmony = plan_harmony(a1, seed_tokens, tokenizer,
                              harmonic_rhythm=_affect_plan['harmonic_rhythm'])

    # ── v0.3.2: 乐句层规划 ──
    from chopinote_abc.planner import plan_phrases_for_section
    from chopinote_abc.database import PhraseState
    for sec in a1.sections:
        sec.phrases = plan_phrases_for_section(
            sec.type, sec.bars, sec.cadence)
    phrase_state = PhraseState()

    if abc_logger:
        abc_logger.a1_structure(a1.sections)
        abc_logger.a1_harmony(a1.harmony, len(a1.harmony))

    def _fresh_seed_databases():
        attempt_a3 = A3DB()
        attempt_a3.set_baseline(seed_tokens, tokenizer)
        for seed_bar, seed_bar_tokens in enumerate(
            _split_token_bars(seed_tokens, tokenizer)
        ):
            if gen_params.enable_a3:
                attempt_a3.record_bar(seed_bar, seed_bar_tokens, tokenizer)
        attempt_a2 = A2DB()
        attempt_a2.from_seed(seed_tokens, attempt_a3, tokenizer)
        return attempt_a3, attempt_a2

    a3, a2 = _fresh_seed_databases()
    if abc_logger:
        abc_logger.a3_baseline(a3.baselines)

    # v0.4.2-fix35: 保存 gen_params 初始快照。
    #
    # `_stage3_generate_once` 会**原地修改** gen_params：
    # `apply_adjustments(decision['adjustments'])`（B2 反馈）与
    # `apply_c_feedback_to_bans`（直接写 temperature/complexity）。
    # retry 时复用同一个对象 → 重试的 temperature/complexity 是上一轮漂移
    # 后的值，且 B2 的 clamp（0.55~2.5 / 1~10）会让多次 retry 单调收敛到
    # 边界 —— 「重试」失去「从同一起点重掷」的语义，结果不可复现。
    _initial_gen_params = gen_params.copy() if gen_params is not None else None

    all_tokens, report = _stage3_generate_once(
        model, tokenizer, seed_tokens, a1, a2, a3,
        bar_id, base_temperature, top_k, voice_plan,
        phrase_state, abc_logger=abc_logger, gen_params=gen_params,
        seed_annotation=seed_annotation, form=form,
        model_vocab_size=model_vocab_size,
    )

    def _apply_c_fatal_to_retry(attempt_report):
        fatal = (attempt_report.get('c_feedback') or {}).get('fatal')
        if fatal == 'reset_section':
            attempt_report['retry_requested'] = True
            attempt_report['generation_fatal'] = 'reset_section'
        elif fatal == 'abort':
            attempt_report['generation_fatal'] = 'abort'

    for retry_idx in range(max_retries):
        _apply_c_fatal_to_retry(report)
        if report.get('generation_fatal') == 'abort':
            break
        if not report.get('structural_fixes') and not report.get('retry_requested'):
            break
        if abc_logger:
            abc_logger.info('SYS', f'重试 {retry_idx+1}/{max_retries}: '
                            f'{len(report["structural_fixes"])}条修复')
        for fix in report['structural_fixes']:
            a1.apply_fix(fix)
        a1.reset_overrides()
        # Structural changes alter section boundaries, so both harmony and
        # phrase plans must be rebuilt before serializing the new framework.
        # harmonic_rhythm 必须与首次规划一致，否则重试后的和声节奏会漂移。
        a1.harmony = plan_harmony(
            a1, seed_tokens, tokenizer,
            harmonic_rhythm=_affect_plan['harmonic_rhythm'])
        for sec in a1.sections:
            sec.phrases = plan_phrases_for_section(
                sec.type, sec.bars, sec.cadence)
        a3, a2 = _fresh_seed_databases()
        # v0.3.2-gen4: 重置 PhraseState（retry 时 phrase identity 不变，必须显式重建）
        phrase_state = PhraseState()
        # v0.4.2-fix35: 还原 gen_params（见上方 _initial_gen_params 的说明）
        if _initial_gen_params is not None:
            gen_params = _initial_gen_params.copy()
        all_tokens, report = _stage3_generate_once(
            model, tokenizer, seed_tokens, a1, a2, a3,
            bar_id, base_temperature, top_k, voice_plan,
            phrase_state, abc_logger=abc_logger, gen_params=gen_params,
            seed_annotation=seed_annotation, form=form,
            model_vocab_size=model_vocab_size,
        )

    _apply_c_fatal_to_retry(report)

    if abc_logger:
        total_bars = all_tokens.count(bar_id) if all_tokens else 0
        abc_logger.session_end(
            all_tokens_count=len(all_tokens) if all_tokens else 0,
            total_bars=total_bars,
        )

    return all_tokens, report


@torch.no_grad()
def _stage3_generate_once(
    model, tokenizer, seed_tokens, a1, a2, a3,
    bar_id, base_temperature, top_k,
    voice_plan: list[int],
    phrase_state=None,
    abc_logger=None,
    gen_params: GenerationParams | None = None,
    seed_annotation: dict | None = None,
    form: str = 'free',
    model_vocab_size: int | None = None,
) -> tuple[list[int], dict]:
    """单次逐段生成，保持完整 KV 上下文与训练侧信道。"""
    from chopinote_abc.decision import BHardBans, BFeedback, apply_zone_temperature
    from chopinote_abc.planner import reharmonize_from_bar

    # Callers may omit gen_params; the defaults keep every v0.4.1 ABC module
    # off, which preserves the pre-wiring behaviour exactly.
    if gen_params is None:
        gen_params = GenerationParams(
            temperature=base_temperature, top_k=top_k)

    # This function is also called directly by tests and scripts; keep the
    # eval-mode guarantee local rather than relying on the outer wrapper.
    was_training = model.training
    model.eval()

    try:
        device = next(model.parameters()).device
        eos_id = tokenizer.eos_token_id
        seed_bar_count = a1.seed_context.bar_count if a1.seed_context else 0

        framework_tokens = a1.build_framework(
            tokenizer, voice_plan=voice_plan, seed_bar_count=seed_bar_count)

        _REST_TOKEN_ID = tokenizer.encode_token('<Rest>')
        _LONG_DUR_IDS: set[int] = set()
        for d in range(4, tokenizer.grid_size + 1):
            _LONG_DUR_IDS.add(tokenizer.encode_token(f'<Duration {d}>'))

        _voice_prefix = tokenizer.VOICE
        all_tokens = list(seed_tokens)

        cumulative_bar_count = seed_bar_count
        b_feedback = BFeedback()
        # v0.4.2-fix17: 上一小节的 {voice: 末音 interval}，供跨小节乐理约束使用
        prev_bar_note_map: dict[int, int] | None = None
        # v0.4.2-fix31: 本小节各声部已采出的音程（候选级约束用）
        _cur_bar_voice_notes: dict[int, int] = {}
        hard_bans = BHardBans()
        hard_bans.ban_inactive_voices(voice_plan, tokenizer)

        # ── v0.4.1 ABC 模块（全部默认 off）─────────────────────────
        pitch_tracker = VoicePitchTracker(tokenizer)
        for tid in seed_tokens:
            pitch_tracker.feed(tid)

        contour_bias = None
        note_on_range = None
        if gen_params.use_contour_bias:
            from chopinote_abc.decision import ContourBias
            contour_bias = ContourBias(tokenizer)
        if gen_params.use_note_on_range:
            from chopinote_abc.decision import build_note_on_range
            note_on_range = build_note_on_range(tokenizer)

        dramatic_curve = None
        if gen_params.use_dramatic_curve:
            from chopinote_abc.planner import (
                DRAMATIC_TEMPLATES, build_dramatic_curve)
            template = DRAMATIC_TEMPLATES.get(form) or DRAMATIC_TEMPLATES.get('free')
            if template:
                dramatic_curve = build_dramatic_curve(a1.sections, template)

        affect_target = None
        affect_bias_obj = None      # v0.4.2-fix13: 12 参数接线用
        # harmonic_rhythm 属于 A1 规划层；B 触发 reharmonize 时必须沿用同一个值，
        # 否则回退后的和声节奏会与已生成的小节脱节。
        _affect_harmonic_rhythm = _affect_planning_params(
            gen_params)['harmonic_rhythm']
        if gen_params.use_affect_bias:
            from chopinote_abc.affect import AffectVector
            # 显式目标优先；没有目标时从中性起步，每小节被实测值替换。
            affect_target = (getattr(gen_params, 'affect_target', None)
                             or AffectVector.neutral())
        # 段落级 depth 的真实素材：本段已完成小节的调性场 / 调性变化数。
        # 段落切换时重置（见 bar 分支）。
        _sec_tonic_fields: list = []
        _sec_key_changes = 0
        _sec_last_key: str | None = None
        _sec_bars_done = 0
        # in_cadence 此前只在「有段落且有终止式」时赋值，首个 bar 若走 affect
        # 分支会 UnboundLocalError；这里显式初始化。
        in_cadence = False

        motif_dna = None
        if gen_params.use_motif_transform or gen_params.use_motif_guidance:
            # a2.from_seed stores labels from identify_landmarks:
            # seed_statement / seed_climax / seed_distinctive.
            for label in ('seed_statement', 'seed_climax', 'seed_distinctive'):
                motif_dna = a2.get_dna(label)
                if motif_dna is not None:
                    break

        motif_target_tokens: list[int] = []
        motif_position = 0
        _motif_phase_now = 0        # v0.4.2-fix14: 当前段内阶段（0首/1中/2末）
        # v0.4.2-fix14: 按段落规划动机变形，而不是整曲只算一次。
        #
        # 修复前的三个缺陷：
        #   1. bar_in_section 写死 0 → select_development_action 恒返回
        #      transform=None（progress=0 < 0.1 恒选 'statement'），
        #      DEVELOPMENT_STRATEGIES 那张 5 策略表被完全绕过；
        #   2. 整首曲子只在开篇算一次，段落切换后不更新；
        #   3. action.transpose 取到了但从未使用。
        #
        # 现在按 A1 的段落规划逐段选策略：每段用它自己的 type / 段内位置 /
        # 段长度。策略在选择前就要能区分「呈示部保持原形」与「发展部变形」。
        # v0.4.2-fix14: 动机变形按「段 × 段内阶段」规划。
        #
        # 修复前的三个缺陷：
        #   1. bar_in_section 写死 0 → select_development_action 恒返回
        #      transform=None（progress=0 < 0.1 恒选 'statement'），
        #      DEVELOPMENT_STRATEGIES 那张策略表被完全绕过；
        #   2. 整首曲子只在开篇算一次，段落切换后不更新；
        #   3. action.transpose 取到了但从未使用。
        #
        # 现在按 A1 的段落 + 段内阶段（首/中/近尾）逐格选策略：
        #   段首 → statement（原形呈示）
        #   段中 → 非发展段 restatement（属调重申）；发展段按权重抽变形算子
        #   段末 → closing（片段化收束）；发展段在 0.75~0.9 走 climax（扩展）
        #
        # 每个格子渲染成一份 Note_ON 引导序列，段内切换时替换。
        motif_plan: dict[tuple[int, int], list[int]] = {}   # (段,阶段) → tokens
        motif_phase_schedule: dict[int, list[int]] = {}      # 段 → 阶段边界(bar)

        def _plan_phase(sec_idx, sec, phase_key, bar_in_sec, total_bars):
            """渲染一个（段, 阶段）格的动机引导序列。"""
            from chopinote_abc.motif import MotifTransform, render_dna_to_tokens
            from chopinote_abc.decision import select_development_action
            action = select_development_action(
                sec.type, phrase_type=None,
                bar_in_section=bar_in_sec, total_bars=max(1, total_bars))
            if action.transform is None:
                transformed = motif_dna          # 原形（statement/restatement）
            else:
                tf = getattr(MotifTransform, action.transform, None)
                transformed = tf(motif_dna) if tf else motif_dna
            # v0.4.2-fix14: 让 action.transpose 真正生效（此前取到即丢弃）。
            tonic_midi = key_name_to_tonic_midi(sec.key or 'C')
            tonic_midi = max(0, min(127, tonic_midi + action.transpose))
            rendered = render_dna_to_tokens(
                transformed, tokenizer,
                tonic_midi=tonic_midi,
                voice=action.voice if 0 <= action.voice < 4 else 0)
            # 只保留 Note_ON：apply_motif_guidance 只增强 target_tokens[0]，
            # 喂原始列表会增强 Voice/Duration 而不是音高。
            prefix = tokenizer.NOTE_ON
            motif_plan[(sec_idx, phase_key)] = [
                t for t in rendered
                if tokenizer.decode_token(t).startswith(prefix)
            ]

        if motif_dna is not None and gen_params.use_motif_transform:
            sections = getattr(a1, 'sections', None) or []
            # 段内三个阶段：0=首（呈示）1=中（发展/重申）2=末（收束）
            phase_points = ((0, 0.05), (1, 0.50), (2, 0.95))
            for sec_idx, sec in enumerate(sections):
                total = max(1, sec.bars)
                bounds = []
                for phase_key, ratio in phase_points:
                    bar_in_sec = min(total - 1, int(total * ratio))
                    bounds.append(max(0, bar_in_sec))
                    try:
                        _plan_phase(sec_idx, sec, phase_key,
                                    bar_in_sec, total)
                    except Exception as e:  # noqa: BLE001
                        if abc_logger:
                            abc_logger.warning(
                                'SYS',
                                f'motif transform 失败(段{sec_idx}'
                                f'/阶段{phase_key}): {e}')
                motif_phase_schedule[sec_idx] = bounds
            # 开篇用第 0 段的首阶段
            motif_target_tokens = motif_plan.get((0, 0), [])

        def _motif_for(sec_idx: int, bar_in_sec: int) -> list[int]:
            """取 (段, 段内 bar) 对应的动机引导 token。

            按段内阶段边界选择：越过某阶段起点就用该阶段的规划。
            """
            bounds = motif_phase_schedule.get(sec_idx)
            if not bounds:
                return motif_plan.get((sec_idx, 0), [])
            phase_key = 0
            for k, start in enumerate(bounds):
                if bar_in_sec >= start:
                    phase_key = k
            return motif_plan.get((sec_idx, phase_key), [])

        kv_caches = [[None, None] for _ in range(model.config.n_layers)]
        # v0.4.2-fix23: 增量 SSF 状态（跨 _flush_pending 调用保持）。
        # 每步只处理新增 token，避免 O(T²) 重算完整前缀。
        ssf_state: dict = {}
        uncached_tokens = list(seed_tokens)

        def _flush_pending() -> torch.Tensor:
            """Feed every pending seed/framework/content token, returning logits."""
            nonlocal uncached_tokens
            if not uncached_tokens:
                raise RuntimeError('No pending token to feed into the model')

            last_logits = None
            while uncached_tokens:
                chunk = uncached_tokens[:model.config.max_seq_len]
                # kv_cache[2] stores the absolute number of processed tokens and
                # survives rolling-window truncation. Use it instead of the
                # physical cache length when rebuilding side channels.
                processed_len = (
                    kv_caches[0][2]
                    if kv_caches and kv_caches[0] and kv_caches[0][0] is not None
                    else 0
                )
                prefix_len = processed_len + len(chunk)
                prefix = all_tokens[:prefix_len]
                conditioning = _build_inference_conditioning(
                    prefix, tokenizer, model, a1, seed_bar_count, voice_plan,
                    gen_params, seed_annotation, ssf_state)
                chunk_tensor = torch.tensor([chunk], dtype=torch.long, device=device)
                output = model.forward(
                    chunk_tensor,
                    kv_caches=kv_caches,
                    **conditioning,
                )
                if isinstance(output, tuple):
                    output = output[0]
                last_logits = output[:, -1, :]
                del uncached_tokens[:len(chunk)]
            return last_logits

        section_idx = 0
        current_section = a1.sections[0] if a1.sections else None
        bar_in_section = 0
        current_bar_tokens: list[int] = []
        section_token_buffer: list[int] = []
        bar_cum_dur = [0] * len(tokenizer.VOICE_NAMES)
        current_position_value = 0
        # Bar capacity follows the meter (v0.4.2): 4/4 → 16, 6/4 → 24, 4/2 → 32.
        # Updated when a TimeSig framework token passes; seed bars use the
        # seed's own meter.
        bar_capacity = tokenizer.bar_capacity(
            getattr(current_section, 'time_signature', None) or '4/4',
            tokenizer.grid_size)
        temperature = gen_params.temperature
        aborted = False
        retry_requested = False
        generation_fatal = None
        generation_fatal_reason = ''
        current_tonic_midi = key_name_to_tonic_midi(
            current_section.key if current_section else _detect_seed_key(
                seed_tokens, tokenizer))
        # v0.4.2-fix31: 当前 GM 音色，供音域硬约束查表。
        #
        # 修复前这里引用了 `seed_programs`，但那是外层
        # `_stage3_iterative_generate_impl` 的局部变量，本函数
        # (`_stage3_generate_once`) 里不存在 → NameError。
        # 这里就地扫描 seed 取第一个音色。
        _current_program: int | None = None
        for _tid in seed_tokens:
            try:
                _ts = tokenizer.decode_token(_tid)
            except Exception:  # noqa: BLE001
                continue
            if _ts.startswith(tokenizer.PROGRAM):
                try:
                    _current_program = _parse_program(_ts)
                except Exception:  # noqa: BLE001
                    pass
                break
        # v0.4.2-fix27: 音域禁令缓存 {(tonic_midi, program): set[int]}
        _range_ban_cache: dict = {}
        # v0.4.2-fix27: 待填的乐理禁令（bar 边界记录，clear() 之后填充）
        _pending_theory = None
        # v0.4.2-fix27: _apply_c_octave_bans 的缓存
        _c_octave_cache: dict = {}

        fw_idx = 0
        total_fw = len(framework_tokens)
        current_voice = voice_plan[0] if voice_plan else 0
        # W1.4: 「实际占用」—— 每个声部最后一个音的结束位置（与 position 取
        # max）。约束（溢出/满槽/占位）用它；纯累加的 `bar_cum_dur` 只留给
        # DurSat 特征，保持与训练侧 `_build_dur_sat_ids` 同口径。
        _voice_end = [0] * len(tokenizer.VOICE_NAMES)
        _cur_timesig = (getattr(current_section, 'time_signature', None)
                        or '4/4')
        _bar_body_pending = False

        # ── W1.2: 小节体采样用的 token 表（只依赖 tokenizer，建一次）──
        _pos_tids = [tokenizer.encode_token(f'{tokenizer.POSITION} {i}>')
                     for i in range(tokenizer.grid_size)]
        _voice_tids = [tokenizer.encode_token(f'{tokenizer.VOICE} {v}>')
                       for v in range(len(tokenizer.VOICE_NAMES))]
        _beat_tids = {b: tokenizer.encode_token(f'{tokenizer.BEAT} {b}>')
                      for b in range(1, tokenizer.MAX_BEATS + 1)}
        _prog_tids: dict[int, int] = {}
        _subtrack_prog_ids: set[int] = set()
        for _p in tokenizer.PROGRAM_NAMES:
            _prog_tids[tokenizer.encode_token(
                f'{tokenizer.PROGRAM} {_p}>')] = _p
            # 语料里 `<Program N_M>`（旧式 sub-track 形式）出现 0 次 ——
            # v0.4.5 起声部槽由 `<Voice N>` 承担。这些 id 一律禁采样。
            for _sub in range(1, tokenizer.MAX_SUBTRACKS):
                _subtrack_prog_ids.add(tokenizer.encode_token(
                    f'{tokenizer.PROGRAM} {_p}_{_sub}>'))
        _cat_ids: dict[str, set[int]] = {}
        for _tid_c, _cat_c in G.token_categories(tokenizer).items():
            _cat_ids.setdefault(_cat_c, set()).add(_tid_c)
        _grace_ids = _cat_ids.get(G.CAT_GRACE, set())
        _note_on_ids = _cat_ids.get(G.CAT_NOTE_ON, set())
        _rest_ids = _cat_ids.get(G.CAT_REST, set())
        _pos0_tid = _pos_tids[0]
        # W1.6: 采样词表上界。模型词表可能小于 tokenizer（旧 checkpoint），
        # 越界 token 的 logits 必须屏蔽，否则 multinomial 采出模型从未
        # 训练过的 id。
        _vocab_bound = int(model_vocab_size or tokenizer.vocab_size)

        def _sample_bar_body() -> None:
            """采样当前小节的**小节体**（W1.2）。

            框架只预插小节头（``<Bar> <Tonic> <TimeSig> <Tempo> <Clef>…``
            与侧信道标注）；``<Position>`` / ``<Bass>`` / ``<Program>`` /
            ``<Voice>`` / ``<Beat>`` 与音符、休止、装饰全部在这里由模型按
            ``chopinote_dataset.grammar`` 的状态机采样。

            与语料对齐的关键不变量（176 首 / 11,621 小节实测）：
              * Position 严格递增、≤ ``bar_capacity``；
              * 同一 Position 内 ``(program, voice)`` 槽不重复，和弦靠
                ``Duration → Note_ON`` 三元组重复；
              * 声部仍在发声（``_voice_end[v] > pos``）时不能再起音；
              * ``<Bar>`` 只在最长声部到达小节末尾后才允许采样。
            """
            nonlocal aborted, generation_fatal, generation_fatal_reason
            nonlocal current_position_value, current_voice
            nonlocal _current_program, motif_position
            nonlocal motif_target_tokens, contour_bias

            # 小节头已写入 current_bar_tokens：回放它得到 grammar 状态。
            _state = G.ST_BOS
            for _t in current_bar_tokens:
                _cat = G.category_of(_t, tokenizer)
                if _cat in (G.CAT_DECOR, G.CAT_ANNOTATION, G.CAT_SPECIAL):
                    continue
                _nxt = G.next_state(_state, _cat)
                if _nxt is not None:
                    _state = _nxt

            _last_pos = -1
            # W1.9: Position **顺序强制**（等价于框架预插 Position）。
            #
            # W1.2 把 <Position> 交给模型自由采样后，cpu-tiny（145,502 参数 /
            # 2000 步）学不会「先铺开 Position 再填音」：实测每小节只采出
            # 4.5 个 Position（语料 7.6 个），然后在这几个位置上反复出
            # Note_ON —— 每 Position 叠到 20 音（`all-(-inf)` 兜底时甚至更多）。
            # 对照实验：旧代码预插 Position 时每 Position 最多 2 音。
            #
            # 这里不改动 framework（预插会让 Position 全部排在内容之前，
            # 与「整小节一次性采样」的主循环冲突），而是在采样器里强制：
            # 只放行 `_last_pos + 1`，位置必须逐个出现、不得跳过。位置内仍由
            # 模型决定出不出声（空位置合法），Voice 也仍由模型采样。
            #
            # W1.15: 本 Position 已出过 Rest 的声部（防 Rest→Duration→Rest 循环）
            _rest_done: set[int] = set()
            _slots_this_pos: set[tuple[int, int]] = set()
            _seen_prog = False
            _seen_voice = False
            # 语料：装饰连跑 p50=1/p90=2/p99=4/max=10；每小节装饰 p99=18；
            # Clef 每小节 p99=5/max=7。未训练的模型会一直采样装饰而不落到
            # 音符，按语料分位数设上限。
            _decor_run = 0
            _decor_count = 0
            _clef_count = 0
            _timesig_count = 0
            _tempo_count = 0
            _bass_this_pos = False
            _beat_this_pos = False
            # W4.2: max_polyphony —— 同一 (program, voice) 槽在当前 Position
            # 已发出的音数（和弦音数）。到达上限后禁止继续 Note_ON。
            _slot_note_count: dict[tuple[int, int], int] = {}
            # W1.12: 本 Position 各槽第一个音的时值。和弦续音必须与它相同
            # —— 语料实测同槽多音时值全同占 88.4%（17,546 / 19,857）。
            # 时值不同的和弦渲染器无法表达：`_build_score` 把同槽的音合成
            # 一个 chord.Chord，只取 `_grp[0]['duration']`，其余音的时值被
            # 静默丢弃 → Token↔XML 内容不匹配，保真度掉到 0.29，C 层判
            # reset_section 把生成中止在 7 小节（实测 G 组）。
            _slot_first_dur: dict[tuple[int, int], int] = {}
            # W1.8: 每个声部最近一次起音的 Position（区分「同位置和弦续音」
            # 与「跨位置重叠」）。见下方 voice overlap 约束。
            _voice_start_pos: dict[int, int] = {}
            # W1.7: 本 Position 上**跨声部合计**的音符数。语料 p99.9=10
            # （见 POSITION_NOTE_CAP）——超过就禁 Note_ON，避免把几十个音
            # 叠在同一个起音点上（实测生成出现过 Position 上 21 个音）。
            _pos_note_count = 0
            # W4.2: prog_switch_* —— 音色切换促进（此前只在 legacy 路径生效）。
            _prog_note_counts: dict[int, int] = {}
            _notes_since_switch = 0
            _cur_prog = 0 if _current_program is None else int(_current_program)
            _allowed_programs = {0, _cur_prog}
            for _p in (getattr(current_section, 'programs', None) or [0]):
                try:
                    _allowed_programs.add(int(_p))
                except (TypeError, ValueError):
                    continue
            # 语料平均 101 token/小节、p99 247、最长 656。预算取 10×容量
            # （4/4 → 160），既覆盖绝大多数语料小节，又给采样器一个硬上界
            # 防止空转。
            _budget = max(48, 10 * int(bar_capacity))
            _remaining = bar_capacity - max(
                current_position_value, _voice_end[current_voice])
            _rest_bias, _long_dur_bias = (0.0, 0.0)
            if phrase_state:
                _rest_bias, _long_dur_bias = phrase_state.breathing_bias()

            for _step in range(_budget):
                if aborted:
                    return
                logits = _flush_pending() / max(temperature, 1e-8)
                if _vocab_bound < logits.size(-1):
                    logits[0, _vocab_bound:] = float('-inf')

                # EOS 属于整条流级别，不属于小节体：框架已经决定了小节数，
                # 采样出 EOS 只会把曲子提前截断（语料里 EOS 也只在整个文件
                # 末尾出现一次）。这里从白名单里剔除。
                allowed_ids = G.allowed_token_ids(
                    _state, tokenizer, vocab_size=_vocab_bound) - {eos_id}
                content_mask = torch.full_like(logits, float('-inf'))
                if allowed_ids:
                    _ids_t = torch.tensor(
                        sorted(allowed_ids), dtype=torch.long, device=device)
                    content_mask[:, _ids_t] = 0.0
                logits = logits + content_mask

                # ── 结构约束：grammar 管不到的「位置/槽/容量」部分 ──
                _bans: set[int] = set()
                # 只在 grammar 允许出 Position 的状态强制推进 —— ST_NOTE /
                # ST_VEL（Note_ON/Velocity 刚发出、时值未补齐）必须先补完
                # 三元组，否则会把悬空音符的时值禁掉。
                # W1.9: Position **严格顺序推进**，等价于框架预插 0..capacity-1。
                #
                # 旧实现只禁「已用过的位置」（`_p <= _last_pos`），允许**跳过**：
                # 实测生成里 Position 0 直接跳到 13 —— 每小节只出现 4.5 个位置
                # （语料 7.6 个），音符全堆在这几个位置上（每 Position 叠到 20 音）。
                # 旧框架预插全部 Position 时，每 Position 最多 2 音。
                #
                # 现在只放行 `_last_pos + 1`，位置必须逐个出现、不得跳过。
                # 位置内仍由模型决定出不出声（空位置合法），Voice 也仍由模型
                # 采样 —— 这两点保留了 W1.2 让模型自主织体的初衷。
                for _p in range(tokenizer.grid_size):
                    if _p != _last_pos + 1:
                        _bans.add(_pos_tids[_p])
                # 语料：小节体第一个 token 恒为 <Position 0>（11,445/11,445）
                if _last_pos < 0:
                    _bans |= (allowed_ids - {_pos0_tid})
                # 语料：Note_ON/Rest 必在 <Voice> 之后（0 例外），
                # Note_ON 还必在 <Program> 之后（0 例外）。
                if not _seen_voice:
                    _bans |= _note_on_ids | _rest_ids
                if not _seen_prog:
                    _bans |= _note_on_ids
                for _v in range(len(tokenizer.VOICE_NAMES)):
                    if _v not in voice_plan:
                        _bans.add(_voice_tids[_v])
                for _tid_p, _prog in _prog_tids.items():
                    if _prog not in _allowed_programs:
                        _bans.add(_tid_p)
                # W4.2: lock_* 系列此前只写在 GenerationParams 上、stage3 从不
                # 读取（静默忽略）。现在接到采样器的结构约束里。
                # lock_program=True（默认）→ 只允许 seed/段落规划里的音色；
                # False → 放开到全部 PROGRAM_NAMES。
                if not getattr(gen_params, 'lock_program', True):
                    for _tid_p, _prog in _prog_tids.items():
                        if _prog in _allowed_programs:
                            _bans.discard(_tid_p)
                if getattr(gen_params, 'lock_time', True):
                    _bans |= _cat_ids.get(G.CAT_TIMESIG, set())
                if getattr(gen_params, 'lock_tempo', True):
                    _bans |= _cat_ids.get(G.CAT_TEMPO, set())
                for _v in range(len(tokenizer.VOICE_NAMES)):
                    if (_cur_prog, _v) in _slots_this_pos:
                        _bans.add(_voice_tids[_v])
                # Beat 必须落在当前 Position 对应的拍位（语料 39,204/39,226）
                _beat_ok: set[int] = set()
                try:
                    _num, _den = (int(x) for x in _cur_timesig.split('/', 1))
                    _spacing = max(1, int(round(4.0 / _den / 0.25)))
                    for _b in range(1, min(_num, tokenizer.MAX_BEATS) + 1):
                        if (_b - 1) * _spacing == current_position_value:
                            _beat_ok.add(_b)
                except (ValueError, AttributeError, ZeroDivisionError):
                    _beat_ok = set(_beat_tids)
                for _b, _tid_b in _beat_tids.items():
                    if _b not in _beat_ok:
                        _bans.add(_tid_b)

                # W1.4: 约束用「实际占用」，不用纯累加的 DurSat 口径 ——
                # 语料里 pos+dur 超容量只有 0.03%（71/217,282），而纯累加口径
                # 把 28.3% 的时值误判为溢出。
                #
                # 占位检查（voice_occupied）看的是「该声部是否仍在发声」，
                # 用 _voice_end；时值/满槽检查看的是「本位置还能放多长」，
                # 语料的规则是 pos+dur <= capacity，所以基准是 position。
                # 和弦（ST_DUR 里再出 Note_ON）本来就复用同一个 position，
                # 若这里也用 _voice_end，第一个音占满后剩下的和弦音全部拿不到
                # 合法时值。
                _voice_full = hard_bans.ban_note_on_if_full(
                    current_voice, current_position_value, tokenizer,
                    tokenizer.grid_size, None,
                    bar_capacity=bar_capacity)
                for _v in voice_plan:
                    if hard_bans.voice_occupied(_v, current_position_value,
                                                _voice_end):
                        _bans.add(_voice_tids[_v])
                # W1.8: 声部**跨位置**重叠时禁 Note_ON/Rest。
                #
                # 只禁 `<Voice>` 不够 —— grammar 在 meta/pos/bass/prog 状态
                # 下都允许直接出 Note_ON（不经过 Voice），模型于是能在已发声
                # 的槽里接着叠音：实测 bar 7 的 P0 `<Duration 16>` 已填满
                # 4/4 小节，P2/P8/P10/P14 又各出新音 → music21 把同 voice 的
                # 事件顺序拼接（无 backup），整小节渲染成 7.25 拍（容量 4.0）。
                # 语料实测「同声部跨位置重叠」只有 1.09%。
                #
                # 注意**不能**一刀切：同一 position 上和弦续音（ST_DUR 里再
                # 出 Note_ON）是合法的（语料 25.9% 的槽是多音和弦），那种
                # 情况 `current_position_value == 该声部最近起音位置`。
                if _voice_start_pos.get(current_voice) is not None:
                    _overlap = (current_position_value
                                > _voice_start_pos[current_voice]
                                and _voice_end[current_voice]
                                    > current_position_value)
                    if _overlap and _state != G.ST_DUR:
                        _bans |= _note_on_ids
                        _bans |= _rest_ids
                _remaining = bar_capacity - current_position_value
                hard_bans.ban_overflow_durations(
                    current_voice, current_position_value, tokenizer,
                    tokenizer.grid_size, None,
                    bar_capacity=bar_capacity)
                # 和弦：ST_DUR 里允许继续 Note_ON（语料 197,748 个音符里和弦
                # 是同一槽的 Note_ON/Velocity/Duration 三元组重复），所以
                # 「槽已满」不能连和弦一起禁掉。
                if (_voice_full or _remaining <= 0) and _state != G.ST_DUR:
                    _bans |= _all_note_on_ids(tokenizer)
                    _bans.add(_REST_TOKEN_ID)
                    _bans |= _grace_ids

                if _decor_run >= 4 or _decor_count >= 18:
                    _bans |= _cat_ids.get(G.CAT_DECOR, set())
                if _clef_count >= 5:
                    _bans |= _cat_ids.get(G.CAT_CLEF, set())
                # 语料实测（11,445 小节的小节体内）：变拍号 p99=1/max=3、
                # 变速度 p99=0/max=16；Bass 与 Beat 每 Position 至多一次。
                if _timesig_count >= 1:
                    _bans |= _cat_ids.get(G.CAT_TIMESIG, set())
                if _tempo_count >= 2:
                    _bans |= _cat_ids.get(G.CAT_TEMPO, set())
                if _bass_this_pos:
                    _bans |= _cat_ids.get(G.CAT_BASS, set())
                if _beat_this_pos:
                    _bans |= _cat_ids.get(G.CAT_BEAT, set())
                _bans |= _subtrack_prog_ids
                # W1.7: 每 Position **跨声部合计** 音符数上限（语料 p99.9=10）。
                # 按槽位 (prog, voice) 的上限挡不住「多声部各自叠和弦」——
                # 实测生成里 voice1 叠 10 个 + voice0 叠 11 个 = 同一 <Position>
                # 上 21 个音，全部挤在一个起音点（听感/记谱都崩）。
                # 必须进 `_bans` 而不是只改 logits：`all-(-inf)` 兜底会用
                # `allowed_ids - _bans` 重建候选，只改 logits 的约束会在那一
                # 步被绕过（实测 v2 兜底后仍叠出 21 音）。
                if _pos_note_count >= POSITION_NOTE_CAP:
                    _bans |= _note_on_ids
                    _bans |= _grace_ids
                # W1.10: 单槽和弦封顶（语料 p99=5，见 SLOT_CHORD_CAP）。
                # 与 max_polyphony 不同，这条**默认生效**：max_polyphony 默认
                # 是 0（关闭），而单声部叠 10 个音在语料里只占 0.12%。
                #
                # 必须放在**本轮** `_bans` 应用之前 —— 上一版把它写在
                # `for _bid in _bans: logits[...] = -inf` 之后，禁令要等下一
                # 步才生效，实测产物与不加这条时逐字节相同（10 音位置仍在）。
                if _slot_note_count.get((_cur_prog, current_voice), 0) >= SLOT_CHORD_CAP:
                    _bans |= _note_on_ids
                    _bans |= _grace_ids

                # <Bar> 只在最长声部到达小节末尾后才允许采样（Rule 3）
                if _state in (G.ST_DUR, G.ST_BEAT):
                    _fullest = max(
                        (_voice_end[v] for v in voice_plan), default=0)
                    if _fullest < bar_capacity - 1:
                        _bans.add(bar_id)

                # W1.15: 同一 (position, voice) 槽已出过 Rest → 禁 Rest。
                #
                # grammar 里 `ST_REST` 只有 `ST_DUR` 一个后继，而 `ST_DUR`
                # 又允许再出 `<Rest>` —— 「Rest → Duration → Rest → ...」是个
                # 闭环，采样器一路循环下去。实测生成里同一槽连出 3 个
                # `<Rest Duration 4>`（bar 19 的 Position 0/Voice 0），渲染器
                # 依次排开 → 该槽的 onset 从 token 的 pos 1 跑到 XML 的 pos 4，
                # 保真度被拖低。语料实测 96.31% 的槽只有 1 个 Rest（2 个 3.39%、
                # 3 个以上 0.31%），所以这个循环基本不合法。
                if (current_voice in _rest_done
                        and G.state_allows(_state, G.CAT_REST)):
                    _bans |= _rest_ids

                # W1.12: 和弦续音（ST_DUR 里再出 Note_ON）必须复用本槽
                # 第一个音的时值。语料实测同槽多音时值全同占 88.4%；时值
                # 不同的和弦渲染器表达不了（`_build_score` 合成 chord.Chord
                # 时只取第一个音的 duration），会静默丢时值 → 保真度崩。
                _fd = _slot_first_dur.get((_cur_prog, current_voice))
                if _fd is not None and G.state_allows(_state, G.CAT_DURATION):
                    for _d in range(1, tokenizer.grid_size + 1):
                        if _d == _fd:
                            continue
                        _tid_d = tokenizer.encode_token(
                            f'{tokenizer.DURATION} {_d}>')
                        if 0 <= _tid_d < logits.size(-1):
                            _bans.add(_tid_d)

                # W1.11: 不变量 —— Note_ON 全部被禁时必须同步禁 GraceNote。
                #
                # grammar 里 `grace` 状态的**唯一**后继是 Note_ON（实测
                # allowed=121 = Note_ON 总数）。若 Note_ON 已被禁（还没出
                # <Voice>/<Program>、槽已满、每位置音数触顶……）却仍允许进
                # grace，就进入「只允许 Note_ON 而 Note_ON 已被禁」的死局：
                # 三层回退逐层落空，最后一层把 121 个 Note_ON 整批放回，
                # 结构禁令与 max_polyphony 全部失效（探针实测 fallback=121）。
                # 禁掉 GraceNote 后状态留在 meta/bass/prog，仍有合法 token。
                if _note_on_ids <= _bans:
                    _bans |= _grace_ids

                for _bid in _bans:
                    if 0 <= _bid < logits.size(-1):
                        logits[0, _bid] = float('-inf')

                _allows_note = G.state_allows(_state, G.CAT_NOTE_ON)
                # W4.2: prog_switch_* —— 长时间不换音色时抬高「被冷落」音色的
                # Program logits（legacy 路径的同一策略，接到小节体采样器）。
                _ps_strength = float(
                    getattr(gen_params, 'prog_switch_strength', 0.0) or 0.0)
                _ps_interval = int(
                    getattr(gen_params, 'prog_switch_interval', 12) or 12)
                if (_ps_strength > 0.0 and G.state_allows(_state, G.CAT_PROGRAM)
                        and len(_allowed_programs) > 1
                        and _notes_since_switch >= _ps_interval):
                    _total = sum(_prog_note_counts.values())
                    _avg = _total / max(1, len(_allowed_programs))
                    _urge_ratio = min(
                        1.0,
                        (_notes_since_switch - _ps_interval)
                        / max(1, _ps_interval))
                    _urgency = _urge_ratio * _ps_strength * 3.0
                    for _tid_p, _prog in _prog_tids.items():
                        if _prog not in _allowed_programs:
                            continue
                        if not (0 <= _tid_p < logits.size(-1)):
                            continue
                        if float(logits[0, _tid_p]) == float('-inf'):
                            continue
                        _neglect = 0.0
                        if _total > 0 and _avg > 0:
                            _this = _prog_note_counts.get(_prog, 0)
                            _neglect = max(
                                0.0, (_avg - _this) / _avg) * _ps_strength
                        _boost = _urgency * (0.3 if _prog == _cur_prog else 1.0) + _neglect
                        if _boost > 0:
                            logits[0, _tid_p] += _boost
                # W4.2: max_polyphony —— 到达乐器级复音上限后禁止再出 Note_ON
                _max_poly = int(getattr(gen_params, 'max_polyphony', 0) or 0)
                if _max_poly > 0 and _allows_note:
                    _inst_cap = min(get_polyphony_cap(_cur_prog), _max_poly)
                    if _slot_note_count.get((_cur_prog, current_voice), 0) >= _inst_cap:
                        for _nid in _note_on_ids:
                            if 0 <= _nid < logits.size(-1):
                                logits[0, _nid] = float('-inf')
                        # 同时进 `_bans`：只改 logits 的话，`all-(-inf)` 兜底
                        # 会用 `allowed_ids - _bans` 重建候选，把刚禁掉的
                        # Note_ON 放回来 —— 实测 max_polyphony=1 与 =8 产出
                        # 逐 token 相同（tests/test_w4_wiring.py 两项失败）。
                        _bans |= _note_on_ids

                # W4.2: key_bias_strength —— 调内音 +strength、调外音 -0.5*strength
                _kb = float(getattr(gen_params, 'key_bias_strength', 0.0) or 0.0)
                if _kb > 0.0 and _allows_note:
                    _diatonic = KEY_TO_DIATONIC_PITCHES.get(
                        (getattr(current_section, 'key', None) or 'C'))
                    if _diatonic is not None:
                        _tonic_pc = current_tonic_midi % 12
                        for _iv in range(-60, 61):
                            _abs_pc = (_tonic_pc + _iv) % 12
                            _tid_k = tokenizer.encode_token(f'<Note_ON {_iv}>')
                            if not (0 <= _tid_k < logits.size(-1)):
                                continue
                            if float(logits[0, _tid_k]) == float('-inf'):
                                continue
                            logits[0, _tid_k] += (
                                _kb if _abs_pc in _diatonic else -0.5 * _kb)
                if gen_params.use_range_bans:
                    _apply_range_bans(
                        hard_bans, tokenizer, current_tonic_midi,
                        _current_program, _range_ban_cache)
                if (gen_params.use_theory_bans
                        and prev_bar_note_map is not None
                        and _allows_note):
                    _cand_banned = _candidate_theory_bans(
                        hard_bans, current_voice, prev_bar_note_map,
                        _cur_bar_voice_notes, tokenizer)
                    if _cand_banned:
                        _cand_tids = [t for t in _cand_banned
                                      if 0 <= t < logits.size(-1)]
                        if _cand_tids:
                            logits[0, _cand_tids] = float('-inf')
                if hard_bans.has_bans():
                    for _bid in hard_bans.merge_all():
                        if 0 <= _bid < logits.size(-1):
                            logits[0, _bid] = float('-inf')
                if gen_params.use_theory_bans and _allows_note:
                    _apply_leap_bans(
                        logits,
                        _cur_bar_voice_notes.get(
                            current_voice,
                            prev_bar_note_map.get(current_voice)
                            if prev_bar_note_map else None),
                        tokenizer)
                    _apply_crossing_bans(
                        logits, current_voice, _cur_bar_voice_notes,
                        tokenizer, prev_notes=prev_bar_note_map)

                _apply_c_octave_bans(
                    logits, tokenizer, current_tonic_midi, hard_bans,
                    _c_octave_cache)

                if _allows_note:
                    if contour_bias is not None:
                        try:
                            bias = contour_bias.compute_bias(
                                current_voice,
                                pitch_tracker.prev_notes(),
                                pitch_tracker.prev_prev_notes(),
                                list(voice_plan) if voice_plan
                                else list(range(len(tokenizer.VOICE_NAMES))),
                            )
                            for tid_b, val in bias.items():
                                if 0 <= tid_b < logits.size(-1):
                                    logits[0, tid_b] += val
                        except Exception as e:  # noqa: BLE001
                            if abc_logger:
                                abc_logger.warning(
                                    'SYS', f'contour bias 失败: {e}')
                            contour_bias = None
                    if motif_target_tokens and gen_params.use_motif_guidance:
                        from chopinote_abc.decision import apply_motif_guidance
                        try:
                            apply_motif_guidance(
                                motif_target_tokens[motif_position:],
                                logits[0],
                                guidance_strength=0.5,
                                note_on_range=note_on_range,
                            )
                        except Exception as e:  # noqa: BLE001
                            if abc_logger:
                                abc_logger.warning(
                                    'SYS', f'motif guidance 失败: {e}')
                            motif_target_tokens = []

                if _rest_bias > 0.0 and 0 <= _REST_TOKEN_ID < logits.size(-1):
                    logits[0, _REST_TOKEN_ID] += _rest_bias
                if _long_dur_bias > 0.0:
                    for did in _LONG_DUR_IDS:
                        if 0 <= did < logits.size(-1):
                            logits[0, did] += _long_dur_bias

                # rest_penalty / complexity：Rest 只在允许 Rest 的状态有意义。
                # W1.2: 惩罚按**温度归一**施加。logits 已经除过 temperature，
                # 固定 -penalty 在低温时会被原始 logit 放大抵消（实测
                # temperature=0.49、原始 rest logit 5.0 → 10.2，减 10 仍排第一）。
                # 除以 temperature 后 penalty 的量纲回到「未缩放 logit」，
                # 与调用方（B2 clamp 0..10）的语义一致。
                if (gen_params.rest_penalty > 0
                        and G.state_allows(_state, G.CAT_REST)
                        and 0 <= _REST_TOKEN_ID < logits.size(-1)):
                    logits[0, _REST_TOKEN_ID] -= (
                        gen_params.rest_penalty / max(temperature, 1e-8))
                # complexity 直接控制**节奏密度**（结构性约束）：候选池在
                # grammar 状态机下已有 ~300 个 token，top-k=20 时 ±0.8 的
                # logit 微调根本排不进前 20，等于参数无效。所以低复杂度
                # 只留长时值、禁休止；高复杂度只留短时值、禁长休止。
                if gen_params.complexity != 5.0:
                    _c = max(1.0, min(10.0, float(gen_params.complexity)))
                    _c_delta = (_c - 5.0) / 5.0        # [-0.8, 1.0]
                    if G.state_allows(_state, G.CAT_DURATION):
                        if _c <= 3.0:
                            for _d in range(1, 3):
                                _tid_d = tokenizer.encode_token(
                                    f'{tokenizer.DURATION} {_d}>')
                                if 0 <= _tid_d < logits.size(-1):
                                    logits[0, _tid_d] = float('-inf')
                        elif _c >= 8.0:
                            for _d in _LONG_DUR_IDS:
                                if 0 <= _d < logits.size(-1):
                                    logits[0, _d] = float('-inf')
                    if G.state_allows(_state, G.CAT_REST):
                        if _c >= 8.0 and 0 <= _REST_TOKEN_ID < logits.size(-1):
                            logits[0, _REST_TOKEN_ID] = float('-inf')
                        elif 0 <= _REST_TOKEN_ID < logits.size(-1):
                            logits[0, _REST_TOKEN_ID] += -0.8 * _c_delta
                    if G.state_allows(_state, G.CAT_DURATION):
                        for did in _LONG_DUR_IDS:
                            if 0 <= did < logits.size(-1):
                                logits[0, did] += -0.5 * _c_delta

                if (affect_bias_obj is not None and _allows_note):
                    from chopinote_abc.affect_wiring import (
                        apply_affect_to_logits)
                    _prev_iv = pitch_tracker.prev_notes().get(current_voice)
                    apply_affect_to_logits(
                        logits,
                        affect_bias_obj,
                        tokenizer,
                        current_interval=_prev_iv,
                        notes_in_bar=sum(
                            1 for _t in current_bar_tokens
                            if tokenizer.decode_token(_t).startswith(
                                tokenizer.NOTE_ON)),
                        bar_capacity=bar_capacity,
                        in_cadence_zone=in_cadence,
                    )

                # all-(-inf) 守卫：宁可违反硬禁令也不能让 softmax 出 NaN。
                # 回退必须**只**落在状态白名单上 —— 早先写成全词表零向量，
                # 等于把标注 token（Section/FigV/Cad）也放进了候选池。
                _fallback_ids: set[int] = set()
                if not bool(torch.isfinite(logits).any()):
                    if abc_logger:
                        abc_logger.warning(
                            'SYS', 'all-(-inf) 检测到，回退到状态白名单')
                    logits = torch.full_like(logits, float('-inf'))
                    # 回退集合 = 状态白名单 − 本轮结构禁令 − B1 硬禁令。
                    # 只回退到状态白名单会绕过「必须先有 Voice/Program 才能
                    # 出音符」等硬约束；而只减 `_bans` 会绕过 `hard_bans`
                    # （实测回退后放出了 `<Duration 17/31/32>` —— 超过 4/4 的
                    # 16 格容量，把整小节撑爆，渲染时 music21 直接抛
                    # `Measure 13 is already found in this Stream`）。
                    _hard_ids = hard_bans.merge_all() if hard_bans.has_bans() else set()
                    # 分层回退，但**每一层都必须保留 `_hard_ids`**（音域、
                    # 时值溢出等安全硬禁令）。早先只给第一层减 `_hard_ids`，
                    # 后两层直接 `- _bans` / 原样回退 —— 实测 bar 9 位置音符
                    # 数触顶（`_bans |= _note_on_ids`）后 `allowed - _bans`
                    # 为空，一路落到「全白名单」，121 个 Note_ON 全被放出来，
                    # 采到 `<Note_ON 59>`（C4+59=C2→MIDI 119，超出 21-108），
                    # 合法性检查直接判失败、整首综合分 0。
                    _fb_pool = set(allowed_ids)
                    # 第 2 层起**绝不重新放回 Note_ON/GraceNote**：结构禁令
                    # （和弦封顶 SLOT_CHORD_CAP、跨位置重叠、每位置音数上限）
                    # 与 max_polyphony 都靠禁 Note_ON 生效，放回等于全部失效。
                    # 实测：max_polyphony=1 与 =8 产出逐 token 相同 —— 禁令
                    # 只改 logits，兜底第 2 层丢掉 `_bans` 后 Note_ON 又回来了
                    # （tests/test_w4_wiring.py 两项因此失败）。
                    _fb_no_note = _fb_pool - _note_on_ids - _grace_ids - _hard_ids
                    _fallback_ids = ((_fb_pool - _bans - _hard_ids)
                                     or _fb_no_note
                                     or (_fb_pool - _hard_ids))
                    if _fallback_ids:
                        _t = torch.tensor(sorted(_fallback_ids),
                                          dtype=torch.long, device=logits.device)
                        logits[:, _t] = 0.0
                    else:
                        logits[0, _pos0_tid if _last_pos < 0 else _REST_TOKEN_ID] = 0.0

                if top_k > 0:
                    vals, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                    logits[logits < vals[:, -1:]] = float('-inf')

                probs = torch.softmax(logits, dim=-1)
                if not bool(torch.isfinite(probs).all()):
                    probs = torch.nan_to_num(probs, nan=0.0)
                    if float(probs.sum()) <= 0:
                        # 均匀回退同样限制在白名单内，不能铺满整张词表
                        _fallback = torch.zeros_like(probs)
                        if _fallback_ids:
                            _t = torch.tensor(sorted(_fallback_ids),
                                              dtype=torch.long,
                                              device=probs.device)
                            _fallback[:, _t] = 1.0
                        else:
                            _fallback[0, _REST_TOKEN_ID] = 1.0
                        probs = _fallback / _fallback.sum()
                tid = torch.multinomial(probs, num_samples=1).item()

                if tid == eos_id:
                    aborted = True
                    return
                if tid == bar_id:
                    # 模型判定本小节结束：不写这个 <Bar>，由框架的下一小节
                    # 头接手（否则会出现连续两个 <Bar> = 一个空小节）。
                    return

                all_tokens.append(tid)
                uncached_tokens.append(tid)
                current_bar_tokens.append(tid)
                section_token_buffer.append(tid)
                pitch_tracker.feed(tid)

                ts = tokenizer.decode_token(tid)
                _cat = G.category_of(tid, tokenizer)
                if ts.startswith(tokenizer.NOTE_ON):
                    _slot_key = (_cur_prog, current_voice)
                    _slot_note_count[_slot_key] = (
                        _slot_note_count.get(_slot_key, 0) + 1)
                    _pos_note_count += 1
                    _prog_note_counts[_cur_prog] = (
                        _prog_note_counts.get(_cur_prog, 0) + 1)
                    _notes_since_switch += 1
                    try:
                        _cur_bar_voice_notes[current_voice] = int(
                            ts[len(tokenizer.NOTE_ON) + 1:-1])
                    except ValueError:
                        pass
                    if motif_target_tokens:
                        motif_position = min(
                            motif_position + 1, len(motif_target_tokens))
                    if phrase_state and current_voice == 0:
                        try:
                            phrase_state.record_pitch(
                                current_tonic_midi + int(
                                    ts.split(' ')[1].rstrip('>')))
                        except (IndexError, ValueError):
                            pass
                elif _cat == G.CAT_POSITION:
                    try:
                        _val = int(ts[len(tokenizer.POSITION) + 1:-1])
                    except ValueError:
                        _val = 0
                    _last_pos = _val
                    current_position_value = _val
                    _slots_this_pos = set()
                    _bass_this_pos = False
                    _beat_this_pos = False
                    _slot_note_count = {}
                    _slot_first_dur = {}
                    _pos_note_count = 0
                    _rest_done = set()
                elif _cat == G.CAT_PROGRAM:
                    _new_prog = _prog_tids.get(tid, _cur_prog)
                    if _new_prog != _cur_prog:
                        _notes_since_switch = 0
                    _cur_prog = _new_prog
                    _current_program = _cur_prog
                    _seen_prog = True
                elif _cat == G.CAT_VOICE:
                    try:
                        current_voice = int(ts[len(tokenizer.VOICE) + 1:-1])
                    except ValueError:
                        pass
                    _slots_this_pos.add((_cur_prog, current_voice))
                    _seen_voice = True
                elif _cat == G.CAT_REST:
                    _rest_done.add(current_voice)
                elif _cat == G.CAT_DURATION:
                    # 时值补齐 = 本槽的一次发声完成（音符或休止都走这里）。
                    # 标记在 Note_ON 上会让第一个音之后就强制推进，和弦续音
                    # 被彻底禁掉（max_polyphony / key_bias 因此失效）。
                    try:
                        dur_val = int(ts[len(tokenizer.DURATION) + 1:-1])
                    except ValueError:
                        dur_val = 1
                    # W1.12: 记录本 Position 本槽**第一个**音的时值。
                    # 和弦续音必须复用同一个时值（见采样循环里的约束）。
                    _slot_key_d = (_cur_prog, current_voice)
                    if _slot_key_d not in _slot_first_dur:
                        _slot_first_dur[_slot_key_d] = dur_val
                    # W1.4: 实际占用（与 pos 取 max），供占位约束使用。
                    _voice_end[current_voice] = max(
                        _voice_end[current_voice],
                        current_position_value + dur_val)
                    _voice_start_pos[current_voice] = current_position_value
                    # 纯累加口径只留给 DurSat 特征，与训练侧
                    # `_build_dur_sat_ids` 同源（不与 position 取 max）。
                    bar_cum_dur[current_voice] += dur_val

                if abc_logger and abc_logger.file_level <= 10:
                    _ttype = ts.split(' ')[0] if ' ' in ts else ts
                    abc_logger.log_token_sample(
                        cumulative_bar_count, _step, tid,
                        ts, _ttype, temperature,
                        vals[:, -1:].item() if top_k > 0 else 0.0,
                        probs[0, tid].item(),
                        logits[logits > float('-inf')].min().item(),
                        logits[logits > float('-inf')].max().item())

                if _cat == G.CAT_DECOR:
                    _decor_run += 1
                    _decor_count += 1
                else:
                    _decor_run = 0
                if _cat == G.CAT_CLEF:
                    _clef_count += 1
                elif _cat == G.CAT_TIMESIG:
                    _timesig_count += 1
                elif _cat == G.CAT_TEMPO:
                    _tempo_count += 1
                elif _cat == G.CAT_BASS:
                    _bass_this_pos = True
                elif _cat == G.CAT_BEAT:
                    _beat_this_pos = True

                _nxt = G.next_state(_state, _cat)
                if _nxt is not None:
                    _state = _nxt

            # 预算耗尽时若停在 Note_ON/Velocity 之后，补齐三元组，避免
            # 产出悬空音符（不补 Rest —— 语料里空槽就是空的）。
            if not aborted and _state in (G.ST_NOTE, G.ST_VEL):
                for _mt in _complete_dangling_note(
                        _state, _remaining, tokenizer):
                    all_tokens.append(_mt)
                    uncached_tokens.append(_mt)
                    current_bar_tokens.append(_mt)
                    section_token_buffer.append(_mt)
                    pitch_tracker.feed(_mt)

        while fw_idx < total_fw and not aborted:
            ftok = framework_tokens[fw_idx]
            fw_ts = tokenizer.decode_token(ftok)

            if ftok == bar_id:
                # W1.2: 上一小节只有头部进了框架 —— 在推进小节边界之前先
                # 让模型采样它的小节体（Position/Bass/Program/Voice/Beat
                # 与音符）。这样 a3.record_bar / B 反馈 / C 快照看到的都是
                # 完整小节。
                if _bar_body_pending and current_bar_tokens:
                    _sample_bar_body()
                    _bar_body_pending = False
                if aborted:
                    break
                # ── v0.4.2-fix27: 乐理约束改到 clear() 之后填充 ──────
                #
                # fix17 把 _apply_theory_bans 放在这里（bar 边界），但 bar 分支
                # 末尾的 `hard_bans.clear()` 会立刻把它清空 —— 填了等于没填。
                # 实测：填充后 parallel_fifths=2、has_bans()=True；clear() 之后
                # 变回 0。B1 乐理约束因此**实际从未生效**。
                #
                # 现在这里只记录本小节的声部音符，真正的填充放到 clear()
                # 之后（下面 `_pending_theory` 变量携带）。
                if prev_bar_note_map is not None and current_bar_tokens:
                    _pending_theory = (list(current_bar_tokens),
                                       prev_bar_note_map)
                else:
                    _pending_theory = None
                # 记录本小节的声部音符，供下一小节做跨小节检查
                prev_bar_note_map = _extract_voice_last_notes(
                    current_bar_tokens, tokenizer)

                # Finalize the preceding generated bar before advancing sections.
                if current_bar_tokens and gen_params.enable_a3:
                    a3.record_bar(
                        cumulative_bar_count - 1, current_bar_tokens, tokenizer)
                    last_stats = a3.get_last_bar()
                    b1_score = _compute_b1_proxy(current_bar_tokens, tokenizer)
                    decision = b_feedback.on_bar_complete(
                        last_stats, b1_score, current_section)
                    if decision.get('adjustments'):
                        gen_params.apply_adjustments(decision['adjustments'])
                    if decision.get('admit_innovation'):
                        surprise = _compute_deviation_surprise(
                            last_stats, a3.baselines)
                        a3.record_innovation(
                            cumulative_bar_count - 1,
                            {'type': 'surprising_but_coherent',
                             'surprise': surprise,
                             'tokens': list(current_bar_tokens)},
                        )
                    fatal = decision.get('fatal')
                    if fatal == 'abort':
                        generation_fatal = 'abort'
                        generation_fatal_reason = 'B feedback aborted generation'
                        aborted = True
                        break
                    if fatal == 'reharmonize':
                        new_chords = reharmonize_from_bar(
                            a1, cumulative_bar_count - 1, seed_bar_count,
                            harmonic_rhythm=_affect_harmonic_rhythm)
                        if new_chords:
                            a1.override_harmony(cumulative_bar_count - 1, new_chords)

                if current_section and bar_in_section >= current_section.bars:
                    a3.snapshot_section(
                        section_idx, section_token_buffer, tokenizer, a1)
                    if current_section.type.startswith('theme') or current_section.type == 'exposition':
                        a2.from_section(
                            section_idx, section_token_buffer, a3, tokenizer, a1)
                    section_idx += 1
                    # v0.4.2-fix35: C 反馈调用与**结构状态更新**必须分开。
                    #
                    # 修复前 `section_idx += 1` 在门控外，而
                    # `current_section` / `bar_in_section` /
                    # `section_token_buffer` / 八度禁令复位**全在**
                    # `enable_c_feedback` 门控内。关掉 C 反馈做消融时，
                    # section_idx 已指向下一段而 current_section 仍是上一段：
                    #   - bar_in_section 持续累加越过 current_section.bars
                    #   - in_cadence 恒为真 → 整段被当终止区，温度永久被压
                    #   - apply_zone_temperature / 动机阶段用错段
                    #   - section_token_buffer 永不重置 → a3 段快照混段
                    #
                    # 这些是**结构状态**，不属于 C 反馈，必须无条件更新。
                    # W4.1: 复位上一段的八度禁令**必须排在 C 反馈之前**。
                    #
                    # `_apply_section_c_feedback` → `apply_c_feedback_to_bans`
                    # 会把本段审查结论写成 `c_ban_octave_above/below`（作用于
                    # 下一段）；旧实现把复位放在它后面的「结构状态」块里，
                    # 于是刚写进去的禁令**同一段切换内就被清成 None** ——
                    # C→B 的八度禁令从未生效。复位只该清掉**上一段**留下的
                    # 结论，所以放在反馈应用之前。
                    if section_idx < len(a1.sections):
                        hard_bans.c_ban_octave_above = None
                        hard_bans.c_ban_octave_below = None

                    if section_idx < len(a1.sections) and gen_params.enable_c_feedback:
                        try:
                            feedback_result = _apply_section_c_feedback(
                                all_tokens, section_token_buffer, section_idx - 1,
                                a1, tokenizer, gen_params, hard_bans,
                                seed_bar_count, abc_logger=abc_logger)
                            feedback_fatal = (
                                feedback_result or {}).get('fatal')
                            if feedback_fatal == 'abort':
                                generation_fatal = 'abort'
                                generation_fatal_reason = 'C feedback aborted generation'
                                aborted = True
                            elif feedback_fatal == 'reset_section':
                                generation_fatal = 'reset_section'
                                generation_fatal_reason = 'C roundtrip requested section reset'
                                retry_requested = True
                                aborted = True
                        except Exception:
                            logger.debug('section feedback failed', exc_info=True)
                    # 结构状态：无论 C 反馈是否开启都要更新
                    if section_idx < len(a1.sections):
                        current_section = a1.sections[section_idx]
                        current_tonic_midi = key_name_to_tonic_midi(
                            current_section.key)
                        bar_in_section = 0
                        section_token_buffer = []
                        b_feedback.reset_per_section()
                        b_feedback.innovations_used = 0
                        temperature = gen_params.temperature
                        # 八度禁令的复位已移到 C 反馈**之前**（W4.1），
                        # 否则会清掉本轮刚写入的结论。
                        # v0.4.2-fix14: 段落切换时换用该段的动机变形规划。
                        # 修复「整曲只算一次」——段落之间本就该用不同的
                        # 发展策略（呈示原形 / 发展变形 / 再现回归）。
                        if motif_plan:
                            _sec_tokens = _motif_for(section_idx, 0)
                            if _sec_tokens:
                                motif_target_tokens = _sec_tokens
                                motif_position = 0
                        _motif_phase_now = 0
                        # 段落级 depth 的素材按段累积：换段即重置，否则会把
                        # 上一段的调性场算进本段的深度。
                        _sec_tonic_fields = []
                        _sec_key_changes = 0
                        _sec_last_key = getattr(current_section, 'key', None)
                        _sec_bars_done = 0

                    if aborted:
                        break

                all_tokens.append(ftok)
                uncached_tokens.append(ftok)
                current_bar_tokens = [ftok]
                section_token_buffer.append(ftok)
                cumulative_bar_count += 1
                bar_in_section += 1
                bar_cum_dur = [0] * len(tokenizer.VOICE_NAMES)
                current_position_value = 0
                # W1.2: 本小节只有头部进框架，小节体交给 _sample_bar_body()。
                _bar_body_pending = True
                _voice_end = [0] * len(tokenizer.VOICE_NAMES)
                _voice_start_pos = {}
                _cur_timesig = (
                    getattr(current_section, 'time_signature', None) or '4/4')

                # v0.4.2-fix14: 段内阶段切换（呈示 → 发展/重申 → 收束）时替换
                # 动机引导序列。这修掉了「整曲只算一次」的第二层含义——
                # 不仅段落之间要变，段内推进到发展/收束阶段也该换策略。
                if motif_plan and current_section is not None:
                    _bounds = motif_phase_schedule.get(section_idx, [])
                    _new_phase = 0
                    for _k, _start in enumerate(_bounds):
                        if bar_in_section - 1 >= _start:
                            _new_phase = _k
                    if _new_phase != _motif_phase_now:
                        _toks = _motif_for(section_idx, bar_in_section - 1)
                        if _toks:
                            motif_target_tokens = _toks
                            motif_position = 0
                        _motif_phase_now = _new_phase

                temperature = apply_zone_temperature(
                    current_section, bar_in_section - 1, gen_params.temperature
                ) if current_section else gen_params.temperature

                if current_section and current_section.cadence:
                    cadence_bars = CADENCE_ZONE_LENGTH.get(current_section.cadence, 2)
                    in_cadence = bar_in_section > current_section.bars - cadence_bars
                    if in_cadence:
                        delta = CADENCE_TEMPERATURE_DELTA.get(current_section.cadence, 0.0)
                        temperature += delta

                if phrase_state and current_section and current_section.phrases:
                    new_phrase = current_section.get_phrase_at_bar(bar_in_section - 1)
                    if new_phrase and new_phrase is not phrase_state.plan:
                        phrase_state.plan = new_phrase
                        phrase_state.bars_generated = 0
                        phrase_state.contour_so_far = []
                    if phrase_state.plan:
                        phrase_state.bars_generated += 1
                        progress = phrase_state.progress()
                        if progress < 0.2:
                            temperature *= 0.9
                        elif progress > 0.7:
                            temperature *= 0.85

                # ── v0.4.1: DramaticCurve 连续调参（默认 off）──────
                if dramatic_curve is not None:
                    from chopinote_abc.decision import apply_dramatic_params
                    try:
                        t_bar = cumulative_bar_count - 1
                        tension = dramatic_curve.get_tension(t_bar)
                        deriv = dramatic_curve.get_derivative(t_bar)
                        dp = apply_dramatic_params(
                            tension, deriv, base_temperature=gen_params.temperature)
                        temperature = dp.temperature
                    except Exception as e:  # noqa: BLE001
                        if abc_logger:
                            abc_logger.warning('SYS', f'dramatic curve 失败: {e}')
                        dramatic_curve = None

                # ── v0.4.1: AffectBias 参数偏置（默认 off）─────────
                if affect_target is not None:
                    from chopinote_abc.decision import apply_affect_bias
                    try:
                        intervals, positions, durations = pitch_tracker.bar_summary()
                        if intervals:
                            from chopinote_abc.affect import AffectCalculator
                            # v0.4.2-fix13: tonic_field 不再硬编码 [0.5]*12。
                            # stability 维度依赖它，传中性值会让该维度恒定。
                            # 用本 bar 的音级直方图作为真实调性场。
                            tonic_field = _tonic_field_from_intervals(
                                intervals, 12)
                            # 上下文全部来自 A1 Planner / 当前生成状态，
                            # 不可用时为 None（由 compute 记入 fallbacks）。
                            # 修复前 tonic_name 默认 'C'、cadence_type 默认 None、
                            # depth 硬编码 0.5 —— 不同调性被静默按 C 调计算。
                            _tonic_name, _cad_type, _sec_depth = (
                                _affect_context_for_bar(
                                    a1, current_section,
                                    cumulative_bar_count - 1, in_cadence,
                                    _sec_tonic_fields, _sec_key_changes,
                                    _sec_bars_done))
                            vec = AffectCalculator.compute(
                                intervals, positions, durations, tonic_field,
                                tonic_name=_tonic_name,
                                cadence_type=_cad_type,
                                section_depth=_sec_depth)
                            affect_target = vec
                            # 累积本段真实素材供 compute_section_depth 使用。
                            _sec_tonic_fields.append(list(tonic_field))
                            _sec_bars_done += 1
                            _sec_key = getattr(current_section, 'key', None)
                            if _sec_last_key is not None and _sec_key != _sec_last_key:
                                _sec_key_changes += 1
                            _sec_last_key = _sec_key
                            if vec.fallbacks and abc_logger:
                                abc_logger.info(
                                    'A1', f'affect 上下文缺失，中性回退: '
                                          f'{vec.fallbacks}')
                        affect_bias_obj = apply_affect_bias(affect_target)
                        temperature *= max(0.5, min(2.0, affect_bias_obj.temperature))
                    except Exception as e:  # noqa: BLE001
                        if abc_logger:
                            abc_logger.warning('SYS', f'affect bias 失败: {e}')
                        affect_target = None

                pitch_tracker.feed(ftok)
                _cur_bar_voice_notes = {}      # v0.4.2-fix31
                hard_bans.clear()
                hard_bans.ban_inactive_voices(voice_plan, tokenizer)
                # v0.4.2-fix27: clear() 之后再填乐理禁令，否则立刻被清掉。
                if (gen_params.use_theory_bans and _pending_theory):
                    _tb_toks, _tb_prev = _pending_theory
                    _apply_theory_bans(
                        hard_bans, _tb_toks, _tb_prev, tokenizer, abc_logger)

                fw_idx += 1
                continue

            if (fw_ts.startswith(tokenizer.TONIC) or
                fw_ts.startswith(tokenizer.TIMESIG) or
                fw_ts.startswith(tokenizer.TEMPO) or
                fw_ts.startswith(tokenizer.CLEF) or
                fw_ts.startswith(tokenizer.PROGRAM) or
                fw_ts.startswith(tokenizer.POSITION) or
                fw_ts.startswith(tokenizer.CADENCE) or
                fw_ts.startswith(tokenizer.FIGV) or
                fw_ts.startswith(tokenizer.SECTION)):
                all_tokens.append(ftok)
                uncached_tokens.append(ftok)
                current_bar_tokens.append(ftok)
                section_token_buffer.append(ftok)
                # v0.4.2-fix27: 遇到新的 <Program> 时更新音域约束用的音色。
                # 此前 _current_program 只在循环外初始化一次，生成过程中
                # 换音色不会更新 —— 音域约束会一直按初始音色算。
                if fw_ts.startswith(tokenizer.PROGRAM):
                    try:
                        _current_program = _parse_program(fw_ts)
                    except Exception:  # noqa: BLE001
                        pass
                if fw_ts.startswith(tokenizer.POSITION):
                    try:
                        current_position_value = int(fw_ts.split(' ')[1].rstrip('>'))
                    except (IndexError, ValueError):
                        current_position_value = 0
                elif fw_ts.startswith(tokenizer.TIMESIG):
                    # Meter change: recompute the bar's position capacity.
                    bar_capacity = tokenizer.bar_capacity(
                        fw_ts[len(tokenizer.TIMESIG) + 1:-1],
                        tokenizer.grid_size)
                    _cur_timesig = fw_ts[len(tokenizer.TIMESIG) + 1:-1]
                fw_idx += 1
                continue


            all_tokens.append(ftok)
            uncached_tokens.append(ftok)
            if current_bar_tokens:
                current_bar_tokens.append(ftok)
            section_token_buffer.append(ftok)
            fw_idx += 1

        # 最后一个框架小节没有后继 <Bar> 触发采样，循环结束后补采它的
        # 小节体（否则末小节只有一个头部）。
        if not aborted and _bar_body_pending and current_bar_tokens:
            _sample_bar_body()
            _bar_body_pending = False

        if not aborted and current_bar_tokens:
            if gen_params.enable_a3:
                a3.record_bar(cumulative_bar_count - 1, current_bar_tokens, tokenizer)
            if current_section:
                a3.snapshot_section(
                    min(section_idx, len(a1.sections) - 1),
                    section_token_buffer, tokenizer, a1)

        sbc = a1.seed_context.bar_count if a1.seed_context else 0
        report = _c_evaluate(all_tokens, a1, a2, a3, tokenizer,
                             seed_tokens, sbc, abc_logger=abc_logger)
        if retry_requested:
            report['retry_requested'] = True
        if generation_fatal:
            report['generation_fatal'] = generation_fatal
            report['generation_fatal_reason'] = generation_fatal_reason
        return all_tokens, report
    finally:
        if was_training:
            model.train()


def _all_note_on_ids(tokenizer) -> set[int]:
    """返回所有 Note_ON token ID (缓存，避免每 slot 重算)。"""
    if not hasattr(_all_note_on_ids, '_cache'):
        ids = set()
        for interval in range(-60, 61):
            ids.add(tokenizer.encode_token(f'<Note_ON {interval}>'))
        _all_note_on_ids._cache = ids
    return _all_note_on_ids._cache


def _tonic_field_from_intervals(intervals: list[int],
                                dim: int = 12) -> list[float]:
    """把当前 bar 的音级直方图转成 SSF 风格的 12 维调性场。

    v0.4.2-fix13: 之前 AffectCalculator.compute 收到的是硬编码 [0.5]*12，
    导致 stability 维度恒定不变、信息为零。这里用真实音级分布替代。

    归一化与 scripts/generate_ssf.py 保持一致：max 归一化（不是概率分布），
    因为 AffectCalculator._compute_stability 的语义是按「相对强度」比较
    各音级，而非概率质量。
    """
    counts = [0.0] * dim
    for iv in intervals:
        if isinstance(iv, int):
            counts[iv % dim] += 1.0
    peak = max(counts) if counts else 0.0
    if peak <= 0:
        return [0.5] * dim
    return [c / peak for c in counts]


def _affect_planning_params(gen_params) -> dict:
    """从显式 affect 目标取 A1 规划层参数。

    ``modulation_allowance`` / ``cadence_strength`` / ``harmonic_rhythm`` 作用在
    A1 Planner（调性变化、终止式、和声节奏），**不是** Stage3 采样偏置：
    `<Tonic>` / `<Cad>` 由框架预插入、不在 `_content_ids_for_state()` 的允许
    集合内，content_mask 之后加有限偏置仍是 -inf。

    没有显式目标（``use_affect_bias`` 关或 ``affect_target`` 为 None）时全部
    返回 None → planner 用曲式默认，不改变既有规划结果。
    """
    out = {'modulation_allowance': None, 'cadence_strength': None,
           'harmonic_rhythm': None}
    if gen_params is None:
        return out

    # v0.4.5-fix5: `lock_key` 以前只是 GenerationParams 上的字段、CLI 也传了，
    # 但 A1 规划层从没读过它 —— planner 一律在发展/变奏段转关系调，
    # 「调性锁定」只在日志里显示。这里把它接到 modulation_allowance：
    # lock_key=True（默认）→ 0.0，全曲留在主调；False → 允许按曲式转调。
    if getattr(gen_params, 'lock_key', True):
        out['modulation_allowance'] = 0.0

    if not getattr(gen_params, 'use_affect_bias', False):
        return out
    target = getattr(gen_params, 'affect_target', None)
    if target is None:
        return out
    from chopinote_abc.decision import apply_affect_bias
    bias = apply_affect_bias(target)
    # 显式 affect 目标给出的调制许可，与 lock_key 取更严格的一侧：
    # 锁调时不允许被 affect 打开转调。
    _mod = float(bias.modulation_allowance)
    out['modulation_allowance'] = (
        min(_mod, out['modulation_allowance'])
        if out['modulation_allowance'] is not None else _mod)
    out['cadence_strength'] = float(bias.cadence_strength)
    out['harmonic_rhythm'] = float(bias.harmonic_rhythm)
    return out


def _affect_context_for_bar(a1, current_section, global_bar: int,
                            in_cadence: bool,
                            section_tonic_fields: list,
                            section_key_changes: int,
                            section_bars_done: int):
    """AffectCalculator 的上下文，全部取自 A1 Planner 与当前生成状态。

    返回 ``(tonic_name, cadence_type, section_depth)``，不可用时为 None ——
    由 ``AffectCalculator.compute`` 记入 ``fallbacks``，这里不做任何推断：

    - ``tonic_name``：当前段规划调性；没有段落 → None（此前默认 'C'，会把
      所有调性静默按 C 调算）。
    - ``cadence_type``：仅当本小节处于终止区时取该小节的生效终止式
      （``a1.cadence_markers`` 优先，与 ``build_framework`` 同源）；非终止区
      → None（closure 退回中性并标记）。
    - ``section_depth``：由本段已完成小节的真实调性场经
      ``compute_section_depth`` 算出；本段还没有已完成小节 → None（此前
      硬编码 0.5）。
    """
    from chopinote_abc.affect import AffectCalculator

    tonic_name = getattr(current_section, 'key', None) if current_section else None

    cadence_type = None
    if current_section is not None and in_cadence:
        effective = current_section.cadence
        markers = getattr(a1, 'cadence_markers', None) if a1 is not None else None
        if markers:
            effective = markers.get(global_bar, effective)
        if effective and effective != 'none':
            cadence_type = effective

    section_depth = None
    if section_tonic_fields:
        section_depth = AffectCalculator.compute_section_depth(
            list(section_tonic_fields),
            n_tonic_changes=int(section_key_changes),
            n_bars=max(1, int(section_bars_done)))

    return tonic_name, cadence_type, section_depth


def _content_ids_for_state(tokenizer, state: str) -> set[int]:
    """某状态下合法的**内容** token id（W1.3：由 grammar 单一真源派生）。

    ``state`` 接受旧的四状态名（``start`` / ``note_pending`` /
    ``velocity_seen`` / ``rest_pending``），经 ``grammar.STATE_ALIASES``
    解析到新状态机，所以旧调用方与测试的语义保持不变。

    只返回内容类别（音符/休止/装饰），结构 token（Position/Voice/Program/
    Beat/Bass/Clef/TimeSig/Tempo/Bar/Tonic）与标注 token 不在其中 —— 它们由
    小节体采样器在 ``generate._sample_bar_body`` 里按结构约束单独放行。

    ``<Duration>`` 之后允许 ``<Note_ON>``：语料里的和弦就是同一
    ``(program, voice)`` 槽内 Note_ON/Velocity/Duration 三元组的重复
    （W1.3）。
    """
    caches = getattr(_content_ids_for_state, '_caches', None)
    if caches is None:
        caches = {}
        _content_ids_for_state._caches = caches
    resolved = G.resolve_state(state)
    cache_key = (
        tokenizer.vocab_size, tokenizer.grid_size,
        tokenizer.velocity_levels, resolved,
    )
    cached = caches.get(cache_key)
    if cached is not None:
        return cached
    cats = G.token_categories(tokenizer)
    allowed = G.allowed_token_ids(resolved, tokenizer)
    ids = {
        tid for tid in allowed
        if cats.get(tid) in G.CONTENT_CATEGORIES
    }
    caches[cache_key] = ids
    return ids


def _apply_c_octave_bans(logits, tokenizer, tonic_midi: int, hard_bans,
                         cache: dict | None = None):
    """Mask Note_ON intervals outside persistent C-layer octave limits.

    v0.4.2-fix27: 加缓存。原实现每次采样都遍历 121 个音程并 encode ——
    实测 0.090ms/次，4096 token 累计 370 秒。结果只依赖
    (tonic_midi, high, low)，可以缓存。
    """
    high = getattr(hard_bans, 'c_ban_octave_above', None)
    low = getattr(hard_bans, 'c_ban_octave_below', None)
    if high is None and low is None:
        return

    ck = (tonic_midi, high, low)
    banned_tids = cache.get(ck) if cache is not None else None
    if banned_tids is None:
        banned_tids = []
        for interval in range(-60, 61):
            midi = tonic_midi + interval
            octave = midi // 12 - 1
            banned = (
                (high is not None and octave >= high)
                or (low is not None and octave <= low)
            )
            if not banned:
                continue
            tid = tokenizer.encode_token(f'<Note_ON {interval}>')
            if 0 <= tid < logits.size(-1):
                banned_tids.append(tid)
        if cache is not None:
            cache[ck] = banned_tids

    # 索引赋值比逐元素快 ~10x（实测 100 个 token：25.3ms → 2.6ms）
    if banned_tids:
        logits[0, banned_tids] = float('-inf')


def _extract_voice_last_notes(bar_tokens: list[int],
                              tokenizer) -> dict[int, int] | None:
    """从一小节的 token 里提取每个声部的最后一个音（interval）。

    v0.4.2-fix17: 跨小节乐理约束（平行五/八度、极端跳跃）需要知道
    上一小节各声部落在什么音上，而 HardBans 之前完全没保留这个信息。
    """
    out: dict[int, int] = {}
    cur_voice = None
    for t in bar_tokens:
        try:
            s = tokenizer.decode_token(t)
        except Exception:  # noqa: BLE001
            continue
        if s.startswith(tokenizer.VOICE):
            try:
                cur_voice = int(s[len(tokenizer.VOICE) + 1:-1])
            except ValueError:
                cur_voice = None
        elif s.startswith(tokenizer.NOTE_ON) and cur_voice is not None:
            try:
                out[cur_voice] = int(s[len(tokenizer.NOTE_ON) + 1:-1])
            except ValueError:
                continue
    return out or None


def _apply_range_bans(hard_bans, tokenizer, tonic_midi: int = 60,
                      program: int | None = None,
                      cache: dict | None = None) -> None:
    """把超出乐器音域的 Note_ON 加进 HardBans.out_of_range（v0.4.2-fix26）。

    `HardBans.out_of_range` 之前一直是死字段：字段声明了、`add_out_of_range()`
    setter 也写了，但**没有任何调用点**。而 AGENTS.md 声称 B1 负责
    「声部音域 (VOICE_RANGE)」，`VOICE_RANGE` 这个常量在代码里根本不存在。

    音域表 GM_INSTRUMENT_RANGES 早已存在，但只在**已弃用**的
    `section_aware_generate` 里用过 —— 现役 Stage3 生成路径完全没有音域约束。

    Args:
        hard_bans: BHardBans 实例
        tokenizer: REMITokenizer
        tonic_midi: 当前主音的 MIDI 号（`<Note_ON N>` 是相对它的音程）
        program: GM 音色号；None 时按大钢琴 (0) 处理
    """
    prog = 0 if program is None else program
    rmin, rmax = GM_INSTRUMENT_RANGES.get(prog, (0, 127))
    if rmin <= 0 and rmax >= 127:
        return                              # 无约束

    # v0.4.2-fix27: 结果只依赖 (tonic_midi, program)，缓存起来。
    # 此前每次采样都重新遍历 121 个音程并 encode —— 实测 0.013ms/次，
    # 4096 token 的曲子累计 52.7 秒，纯浪费。
    ck = (tonic_midi, prog)
    banned = cache.get(ck) if cache is not None else None
    if banned is None:
        # 允许的相对音程区间 = [rmin - tonic, rmax - tonic]，再与词表求交
        lo_iv = max(-60, rmin - tonic_midi)
        hi_iv = min(60, rmax - tonic_midi)
        banned = set()
        for iv in range(-60, 61):
            if iv < lo_iv or iv > hi_iv:
                try:
                    banned.add(tokenizer.encode_token(f'<Note_ON {iv}>'))
                except Exception:  # noqa: BLE001
                    continue
        if cache is not None:
            cache[ck] = banned
    if banned:
        hard_bans.add_out_of_range(banned)


# 极端跳进阈值：相邻两音超过 19 个半音（八度+纯五度）视为极端跳进。
# 钢琴文献里超过两个八度的单次跳进在单声部内极罕见。
#
# v0.4.2-fix34: 改为可配置。实测在未训练的 tiny 随机模型上这个阈值会把
# 音符数从 61 压到 37（随机初始化的 logits 本就集中在极端音程）。对真实
# 训练模型预期影响小，但保留参数便于调参与消融。
_MAX_LEAP_SEMITONES = 19


def _candidate_theory_bans(hard_bans, current_voice: int,
                           prev_notes: dict[int, int],
                           cur_bar_notes: dict[int, int],
                           tokenizer) -> set[int]:
    """候选级乐理约束：返回**当前声部**应屏蔽的候选 token 集合。

    v0.4.2-fix31 / v0.4.2-fix35。

    ## v0.4.2-fix35：不写 hard_bans

    原先写 `hard_bans.parallel_fifths` —— 四个声部共用的 set，只在 bar
    边界 clear。每个声部每个 slot 都按自己的 (pv, pw, iw_now) 塞候选，
    实测 4 声部 × 16 position 单小节：
        union 中位数 69/121，p90 109/121，18% 的 trial > 100
    本小节后段大量 Note_ON 被 -inf，分布退化 —— 与已修的 `extreme_leap`
    （118/121）完全同型。现在返回集合，由调用方施加到当前步 logits。

    ## 为什么需要它

    `_apply_theory_bans` 走 `constraints.py` 的**事后检测**：拿本小节已经
    采出的 token 比对，返回的 `banned_token_ids` 是 `[ca[0][0], cb[0][0]]`
    —— 那是**已生成**的 token id。事后才知道违规，已经无法屏蔽。

    真正的 B1 硬约束必须在采样前回答：「当前声部若采出音程 X，会不会和
    另一声部形成平行五/八度？」是则屏蔽 X。

    ## 判据

    当前声部 v 即将采样。上一小节末音 pv。另一声部 w 本小节已采出 iw_now
    （上一小节末音 pw）。若：

      1. |pv - pw| mod 12 ∈ {7, 0}   上一小节两者是五度/八度
      2. w 确实移动了（iw_now ≠ pw）
      3. |iv_cand - iw_now| mod 12 等于同一音程类

    则 iv_cand 会与 w 形成平行五/八度 → 屏蔽 `<Note_ON iv_cand>`。

    条件 2 是关键：w 保持不动时，v 无论怎么走都不构成平行进行。

    Args:
        current_voice: 正在采样的声部号
        prev_notes:    上一小节各声部末音 {voice: interval}
        cur_bar_notes: 本小节已采出的 {voice: interval}
    """
    pv = prev_notes.get(current_voice)
    if pv is None:
        return set()
    banned: set[int] = set()
    for w, iw_now in cur_bar_notes.items():
        if w == current_voice:
            continue
        pw = prev_notes.get(w)
        if pw is None or iw_now == pw:
            continue                      # w 未移动 → 不构成平行
        iv_prev = abs(pv - pw) % 12
        if iv_prev not in (0, 7):
            continue                      # 上一小节不是五度/八度
        move_w = iw_now - pw
        sign = 1 if move_w > 0 else -1
        # v0.4.2-fix33: 逐候选判定，不能反推移动量。
        #
        # 修复前用 `move_mod == iv_prev` 反推候选，等价于要求「另一声部的
        # 移动量恰好等于 7 或 12 半音」—— 级进平行（移动 1/2/5 半音）全部
        # 漏检。实测：prev={0:0, 3:-7}、cur={3:-5} 时应屏蔽 <Note_ON 2>
        # （0→2 后与 -5 仍是五度），旧实现返回空集。
        #
        # 正确判据：对每个候选 iv_cand，同时满足
        #   1. |iv_cand - iw_now| mod 12 == iv_prev   （与 w 仍构成同种音程）
        #   2. iv_cand != pv                          （v 自己也移动了）
        #   3. iv_cand - pv 与 move_w 同号            （同向；反向是 contrary）
        for iv_cand in range(-60, 61):
            if iv_cand == pv:
                continue
            if abs(iv_cand - iw_now) % 12 != iv_prev:
                continue
            if (iv_cand - pv) * move_w <= 0:
                continue                  # 同向才构成平行进行
            try:
                banned.add(tokenizer.encode_token(f'<Note_ON {iv_cand}>'))
            except Exception:  # noqa: BLE001
                continue
    return banned


def _infer_voice_registers(note_maps) -> dict[int, float]:
    """从已观测的 {voice: interval} 推出各声部的音区中位音高。

    W1.5: v0.4.5 的 ``<Voice 0..7>`` 是**源声部线槽位**，不是音高排序 ——
    语料里 V0 完全可以低于 V3。所以「编号越大音域越低」这个假设不成立。
    用实际观测到的音高（本小节 + 上一小节）来定音区，观测不到的声部
    不参与交叉约束。
    """
    seen: dict[int, list[int]] = {}
    for m in note_maps:
        if not m:
            continue
        for v, iv in m.items():
            if isinstance(iv, int):
                seen.setdefault(v, []).append(iv)
    out: dict[int, float] = {}
    for v, ivs in seen.items():
        ivs = sorted(ivs)
        out[v] = float(ivs[len(ivs) // 2])
    return out


def _apply_crossing_bans(logits, current_voice: int,
                         cur_bar_notes: dict[int, int],
                         tokenizer, prev_notes: dict[int, int] | None = None,
                         voice_registers: dict[int, float] | None = None) -> None:
    """对当前声部施加声部交叉禁令（候选级）。

    ## 为什么需要

    `constraints.py:check_voice_crossing_tokens` 只比较各声部**本小节第一个
    音**（`first[v] = notes[0]`），且只查相邻声部对 —— 实测 V0=[12,11]、
    V3=[-12,20] 时 V3 的第 2 个音 20 远高于 V0 的 12，真实交叉却检出 0 个。

    加上它现在只记日志不写 hard_bans（返回的是已生成的 token），所以
    B1 的声部交叉约束实际零约束力。

    ## 判据（W1.5 修正）

    旧实现假设「声部号越大音域越低」，但 v0.4.5 的 ``<Voice N>`` 是源声部线
    槽位（``(part, voice)``），槽号与音高没有排序关系 —— 该假设会系统性地
    屏蔽正确的音。现在改用**实际观测到的音区**：每个声部取本小节与上一小节
    已发声音的中位音高，按音区排序比较；没有观测音的声部不参与约束。
    """
    if not cur_bar_notes:
        return
    regs = voice_registers
    if regs is None:
        regs = _infer_voice_registers([cur_bar_notes, prev_notes or {}])
    if current_voice not in regs:
        return
    cur_reg = regs[current_voice]
    lo, hi = -60, 60
    for w, iw in cur_bar_notes.items():
        if w == current_voice or w not in regs:
            continue
        if regs[w] < cur_reg:
            # w 音区更低 → 当前声部必须**高于**它
            lo = max(lo, iw + 1)
        elif regs[w] > cur_reg:
            # w 音区更高 → 当前声部必须**低于**它
            hi = min(hi, iw - 1)
    if lo > hi:
        return                     # 已有交叉，无法约束（不额外屏蔽）
    banned = []
    for iv in range(-60, 61):
        if iv < lo or iv > hi:
            try:
                tid = tokenizer.encode_token(f'<Note_ON {iv}>')
            except Exception:  # noqa: BLE001
                continue
            if 0 <= tid < logits.size(-1):
                banned.append(tid)
    if banned:
        logits[0, banned] = float('-inf')


def _complete_dangling_note(state: str, remaining: int, tokenizer) -> list[int]:
    """补齐采样预算耗尽时停在半路的 Note_ON/Velocity 三元组。

    小节体按 token 预算截断时，末尾可能只剩 ``Note_ON`` 或
    ``Note_ON Velocity`` —— 渲染器会丢弃没有 Duration 的挂起音符，等于
    白花预算；这里补上 Velocity（若缺）与一个合法 Duration。不补 ``<Rest>``
    —— 语料里空槽就是空的。
    """
    if state not in (G.ST_NOTE, G.ST_VEL):
        return []
    out: list[int] = []
    if state == G.ST_NOTE:
        out.append(tokenizer.encode_token('<Velocity 4>'))
    dur = max(1, min(4, int(remaining) if remaining else 1))
    out.append(tokenizer.encode_token(f'<Duration {dur}>'))
    return out


def _apply_leap_bans(logits, last_interval: int | None, tokenizer,
                     max_leap: int = _MAX_LEAP_SEMITONES) -> None:
    """对**当前声部**施加极端跳进禁令（直接改 logits）。

    v0.4.2-fix34: 修复跨声部污染。

    原先把跳进禁令写进 `hard_bans.extreme_leap`（所有声部共用的 set），
    而每个声部每个 slot 都按**自己**的上一音往里塞 ~82 个 token，且只在
    bar 边界清空。四个声部 union 后覆盖 118/121 个 `<Note_ON>` ——
    采样分布退化成几乎全屏蔽。实测 A/B（tiny 模型）：
        use_theory_bans=False → Note_ON 118 个
        use_theory_bans=True  → Note_ON  62 个（腰斩），且出现全 -inf 步

    现在直接改当前步的 logits，不留跨声部状态。
    """
    if last_interval is None:
        return
    banned = []
    for iv_cand in range(-60, 61):
        if abs(iv_cand - last_interval) > max_leap:
            try:
                tid = tokenizer.encode_token(f'<Note_ON {iv_cand}>')
            except Exception:  # noqa: BLE001
                continue
            if 0 <= tid < logits.size(-1):
                banned.append(tid)
    if banned:
        logits[0, banned] = float('-inf')


def _apply_theory_bans(hard_bans, bar_tokens: list[int],
                       prev_notes: dict[int, int] | None,
                       tokenizer, logger=None) -> None:
    """跑三个 Token 级乐理约束，把禁令合并进 HardBans（v0.4.2-fix17）。

    这些字段此前恒为空：constraints.py 实现了检查、文档写明"B1 层使用"，
    但生产代码从未调用。

    v0.4.2-fix31: 另加候选级约束（`_candidate_theory_bans`），在采样前
    屏蔽会形成平行五/八度的候选音程 —— 事后检测只能记录、无法阻止。
    """
    try:
        from chopinote_abc import constraints as _cons
    except Exception:  # noqa: BLE001
        return

    checks = (
        ('parallel', _cons.check_parallel_fifths_octaves_tokens,
         (bar_tokens, prev_notes or {}, tokenizer)),
        ('crossing', _cons.check_voice_crossing_tokens,
         (bar_tokens, prev_notes, tokenizer)),
        ('jump', _cons.check_extreme_jump_tokens,
         (bar_tokens, prev_notes, tokenizer)),
    )
    # v0.4.2-fix33: 这里**只做统计记录，不写 hard_bans**。
    #
    # `constraints.py` 的三个检查返回的 `banned_token_ids` 是本小节**已经
    # 采出**的 token id（`[ca[0][0], cb[0][0]]`）。把已生成的 token 当禁令
    # 写进 hard_bans，会在下一小节被 merge_all() 施加 `-inf` —— 等于随机
    # 禁掉下一小节的某些音高，与平行五度/声部交叉毫无关系，纯粹是噪声。
    #
    # 真正的约束力由 `_candidate_theory_bans` 在采样前提供（它屏蔽的是
    # **会导致**违规的候选音程）。
    for label, fn, args in checks:
        try:
            for c in fn(*args):
                ids = getattr(c, 'banned_token_ids', None) or []
                if not ids:
                    continue
                rule = getattr(c, 'rule', '')
                if logger:
                    logger.warning(
                        'B1', f'{label}/{rule} 检出违规（已生成，不追溯屏蔽）: '
                              f'{len(ids)} token')
        except Exception as e:  # noqa: BLE001
            if logger:
                logger.warning('SYS', f'theory ban {label} 失败: {e}')


def _compute_b1_proxy(bar_tokens: list[int], tokenizer) -> float:
    """Phase 2 B1 代理分 — 纯规则快速计算，不依赖模型。

    检查 bar 内的基本合法性（非空、有音符、有结束标记）。
    这个 proxy 用于 BFeedback 的 fatal signal 检测。
    """
    if not bar_tokens:
        return 0.0

    note_count = sum(1 for t in bar_tokens
                     if tokenizer.decode_token(t).startswith(tokenizer.NOTE_ON))
    rest_count = sum(1 for t in bar_tokens
                     if tokenizer.decode_token(t).startswith(tokenizer.REST))

    if note_count == 0:
        return 0.1  # 全空 bar → 很低但不是 0

    # 密度在上限附近 → 扣分
    density = note_count / max(1, len(bar_tokens))
    if density > 0.5:
        density_score = 0.6
    elif density < 0.05:
        density_score = 0.3
    else:
        density_score = 0.8

    # rest 比例
    rest_ratio = rest_count / max(1, note_count + rest_count)
    if rest_ratio > 0.7:
        rest_score = 0.4
    else:
        rest_score = 0.7

    # 综合
    return (density_score + rest_score) / 2.0


def _compute_deviation_surprise(bar_stats, baselines: dict) -> float:
    """Phase 2 创新判定：KL(token_type_dist || baseline)。"""
    from chopinote_abc.decision import _compute_deviation_surprise as _cds
    return _cds(bar_stats, baselines)


def _c_evaluate(all_tokens, a1, a2, a3, tokenizer,
                 seed_tokens: list[int] | None = None,
                 seed_bar_count: int = 0,
                 abc_logger=None) -> dict:
    """C 复盘 — Phase 3: A2 自检 + PC 漂移 + 密度塌缩 + MusicXML 审查 + 对比。"""
    from chopinote_abc.database import (StructuralFix,
                                          compute_novelty_bonus,
                                          compute_diversity_bonus)
    from chopinote_abc.motif import contour_similarity

    fixes: list[StructuralFix] = []
    archive_cmds: list[dict] = []

    # ── 计算每个段落在 bar_log 中的实际起止 bar 号 ──
    # A1._reindex() 从 0 编号，但 a3.bar_log 使用包含 seed 偏移的绝对 bar 号
    if seed_bar_count == 0:
        seed_bar_count = a1.seed_context.bar_count if a1.seed_context else 0

    def _sec_bar_range(sec_idx: int) -> tuple[int, int]:
        """返回段落 sec_idx 在 bar_log 中的 [start_bar, end_bar)。"""
        start = seed_bar_count
        for k in range(sec_idx):
            start += a1.sections[k].bars
        return start, start + a1.sections[sec_idx].bars

    # ── Phase 2: A2 再现部自检 ──
    recap_idx = a1.find_section('recapitulation')
    theme_idx = a1.find_section('theme1')
    if recap_idx is not None and theme_idx is not None:
        # A3 段级统计对比
        sim = a3.compare_sections(theme_idx, recap_idx)
        pc_similarity = sim.get('pitch_class_dist', 1.0)
        density_similarity = sim.get('density', 1.0)

        if abc_logger:
            abc_logger.c_section_compare(
                theme_idx, recap_idx, pc_similarity, density_similarity)

        if pc_similarity < 0.7:
            fixes.append(StructuralFix(
                type='tighten_recap', section=recap_idx,
                target_similarity=0.75))

        # Phase 2: A2 动机级对比（contour 相似度）
        theme_dna = a2.get_dna('theme1_statement') or a2.get_dna('seed_statement')
        recap_dna = a2.get_dna(
            f'recap_statement_{recap_idx}') if a2.records else None
        if theme_dna and recap_dna:
            motif_sim = contour_similarity(
                theme_dna.contour, recap_dna.contour)
            if motif_sim < 0.4:
                fixes.append(StructuralFix(
                    type='tighten_recap', section=recap_idx,
                    reference_label='theme1_statement'))

    # ── Phase 2: PC 漂移检测（A3 趋势）──
    for i, sec in enumerate(a1.sections):
        if sec.type in ('development', 'variation'):
            trend = a3.get_trend('density', window=min(sec.bars, 8))
            if trend is not None and trend > 2.0:
                fixes.append(StructuralFix(
                    type='tighten_recap', section=i,
                    target_similarity=0.8))

    # ── 密度塌缩检测 ──
    for i, sec in enumerate(a1.sections):
        sec_start, sec_end = _sec_bar_range(i)
        section_bars = [b for b in a3.bar_log
                        if sec_start <= b.bar < sec_end]
        if len(section_bars) < sec.bars * 0.6:
            fixes.append(StructuralFix(
                type='extend_section', section=i,
                target_bars=int(sec.bars * 0.8),
            ))
        # Phase 2: 检测密度塌缩（某段 density < 基线 30%）
        if section_bars and a3.baselines:
            bl_density = a3.baselines.get('density', 0.0)
            sec_density = sum(b.density for b in section_bars) / len(section_bars)
            if isinstance(bl_density, (int, float)) and bl_density > 0:
                if sec_density < bl_density * 0.3:
                    fixes.append(StructuralFix(
                        type='tighten_recap', section=i,
                        target_similarity=0.6))

    # ── 终止式缺失检测 ──
    for i, sec in enumerate(a1.sections):
        _, sec_end_bar = _sec_bar_range(i)
        end_bar = sec_end_bar - 1  # 段的最后一个 bar 号
        if end_bar not in a1.cadence_markers:
            fixes.append(StructuralFix(
                type='add_cadence', bar=end_bar,
                cadence=sec.cadence,
            ))

    # ── C 手动归档：发展部产生值得保留的新动机 ──
    for i, sec in enumerate(a1.sections):
        if sec.type == 'development':
            sec_start, sec_end = _sec_bar_range(i)
            bars = [b for b in a3.bar_log
                    if sec_start <= b.bar < sec_end]
            if bars and any(b.density > 3 for b in bars):
                archive_cmds.append(
                    {'section_idx': i, 'label': 'development_motif'})

        # Phase 2: 变奏段密度异常的 bar 也可归档为"突变动机"
        if sec.type == 'variation':
            sec_start, sec_end = _sec_bar_range(i)
            bars = [b for b in a3.bar_log
                    if sec_start <= b.bar < sec_end]
            if len(bars) >= 2:
                densities = [b.density for b in bars]
                if max(densities) - min(densities) > 2.0:
                    archive_cmds.append(
                        {'section_idx': i, 'label': f'variation_motif_{i}'})

    # ── Phase 2: 新颖性加分 + 多样性奖励 ──
    novelty = compute_novelty_bonus(a3, legality_violation_rate=0.05)
    # diversity: 与「种子」对比而不是传空列表。
    #
    # 原来固定传 []，而 compute_diversity_bonus 在 previous_generations 为空
    # 时直接 `return 0.3`，导致 diversity_score 恒为 0.3 —— 这个指标实际上
    # 从来没有提供过任何信息（注释写着 "use A3 baselines for comparison"
    # 但代码没这么做）。
    #
    # 现在用 seed_tokens 作为参照：生成结果与种子的 token 类型分布差异越大，
    # 说明越不像是简单复制种子，多样性得分越高。没有种子时才退回中性值。
    if seed_tokens:
        diversity = compute_diversity_bonus(
            all_tokens, [list(seed_tokens)], tokenizer)
    else:
        diversity = compute_diversity_bonus(all_tokens, [], tokenizer)

    # ── Phase 3: MusicXML 审查 + Token↔XML 对比 ──
    xml_review: list = []
    xml_comparison: dict = {}
    c_feedback_dict: dict = {}

    try:
        from chopinote_cli.main import save_to_musicxml
        total_bars = all_tokens.count(tokenizer.bar_token_id)
        with tempfile.NamedTemporaryFile(suffix='.musicxml', delete=False) as tf:
            tmp_xml = tf.name
        save_to_musicxml(all_tokens, tokenizer, tmp_xml, total_bars,
                         save_tokens=False, export_midi=False, fast_path=True)
        if os.path.exists(tmp_xml) and os.path.getsize(tmp_xml) > 100:
            # 审查
            from chopinote_abc.scoring import (
                review_musicxml, compare_tokens_to_xml,
                c_review_to_feedback,
            )
            xml_review_raw = review_musicxml(
                tmp_xml, seed_bar_count=seed_bar_count)
            xml_review = [
                {
                    'bar': r.bar, 'score': r.score,
                    'part_notes': r.part_notes, 'part_silent': r.part_silent,
                    'range_violations': r.range_violations,
                    'voice_crossing': r.voice_crossing,
                    'parallel_perfect': r.parallel_perfect,
                    'warnings': r.warnings,
                }
                for r in xml_review_raw
            ]
            # 对比
            xml_comparison = compare_tokens_to_xml(
                all_tokens, tokenizer, tmp_xml, seed_bar_count=seed_bar_count)

            if abc_logger:
                issues_by_type = {}
                for r in xml_review_raw:
                    for w in r.warnings:
                        key = w.split(':')[0] if ':' in w else w
                        issues_by_type[key] = issues_by_type.get(key, 0) + 1
                abc_logger.c_xml_review(len(xml_review_raw), issues_by_type)
                abc_logger.c_xml_comparison(
                    xml_comparison.get('fidelity', 1.0),
                    xml_comparison.get('ok', True),
                    xml_comparison.get('part_mismatches', []))

            # → CFeedback
            c_fb = c_review_to_feedback(
                xml_review_raw, xml_comparison,
                num_parts=(
                    2 if a1.seed_context
                    and a1.seed_context.programs == [0]
                    else max(2, len(a1.seed_context.programs or []))
                ))
            c_feedback_dict = {
                'ban_pitches': list(c_fb.ban_pitches),
                'ban_intervals': list(c_fb.ban_intervals),
                'ban_octave_above': c_fb.ban_octave_above,
                'ban_octave_below': c_fb.ban_octave_below,
                'silence_alert': list(c_fb.silence_alert),
                'part_bias': dict(c_fb.part_bias),
                'temperature_delta': c_fb.temperature_delta,
                'complexity_delta': c_fb.complexity_delta,
                'fatal': c_fb.fatal,
                'fatal_reason': c_fb.fatal_reason,
                'section_alerts': c_fb.section_alerts,
            }
        try:
            os.unlink(tmp_xml)
        except OSError:
            pass
    except Exception as e:
        xml_review = [{'error': str(e)}]

    # ═══════════════════════════════════════════════════════════
    #  v0.3.2 gen4: C 层乐句评估
    # ═══════════════════════════════════════════════════════════
    phrase_scores: list[dict] = []
    for sec_idx, sec in enumerate(a1.sections):
        if not sec.phrases:
            continue
        sec_start, sec_end = _sec_bar_range(sec_idx)
        sec_bars = [b for b in a3.bar_log if sec_start <= b.bar < sec_end]
        if len(sec_bars) < 2:
            continue

        for phrase in sec.phrases:
            p_start = sec_start + phrase.bar_start
            p_end = sec_start + phrase.bar_end
            p_bars = [b for b in a3.bar_log if p_start <= b.bar < p_end]

            if not p_bars:
                continue

            # ── 终止式强度 ──
            # 检查乐句末尾 bar 的密度是否自然 (不应空洞也不应过密)
            cadence_strength = 1.0
            if len(p_bars) >= 1:
                last_bar = p_bars[-1]
                if last_bar.density < 0.5:
                    cadence_strength *= 0.5   # 终止 bar 太空 → 弱终止
                elif last_bar.density > 8:
                    cadence_strength *= 0.7   # 终止 bar 太密 → 不自然
                if last_bar.rest_ratio < 0.1:
                    cadence_strength *= 0.8   # 终止 bar 无休止 → 缺呼吸

            # ── 乐句连贯性 ──
            # density 的 CV 越低越连贯 (乐句内不应忽密忽疏)
            densities = [b.density for b in p_bars]
            if len(densities) >= 2:
                mean_d = sum(densities) / len(densities)
                if mean_d > 0:
                    std_d = (sum((d - mean_d) ** 2 for d in densities) / len(densities)) ** 0.5
                    cv = std_d / mean_d
                    coherence = max(0.0, 1.0 - cv)  # CV < 1 → OK, CV > 2 → bad
                else:
                    coherence = 0.0
            else:
                coherence = 0.8

            # ── 呼吸自然度 ──
            # 乐句末尾应有一定比例的休止/长音
            breathing = 0.5
            if len(p_bars) >= 2:
                # 后 1/3 的 rest_ratio 应高于前 2/3
                split = max(1, len(p_bars) * 2 // 3)
                front_rest = sum(b.rest_ratio for b in p_bars[:split]) / max(split, 1)
                back_rest = sum(b.rest_ratio for b in p_bars[split:]) / max(len(p_bars) - split, 1)
                if back_rest > front_rest + 0.05:
                    breathing = 0.9   # 好的呼吸: 结尾更松
                elif back_rest > front_rest:
                    breathing = 0.7
                else:
                    breathing = 0.3   # 结尾反而更密 → 不自然

            phrase_scores.append({
                'section_idx': sec_idx,
                'phrase_idx': phrase.phrase_idx,
                'phrase_type': phrase.phrase_type,
                'cadence_target': phrase.cadence_target,
                'bars': f'{phrase.bar_start}-{phrase.bar_end}',
                'cadence_strength': round(cadence_strength, 3),
                'coherence': round(coherence, 3),
                'breathing': round(breathing, 3),
                'overall': round((cadence_strength + coherence + breathing) / 3, 3),
            })

    # ── 前后句匹配 (antecedent-consequent) ──
    phrase_matching = 1.0
    for ps in phrase_scores:
        if ps['phrase_type'] == 'consequent':
            # 找同一段内的前一个 antecedent
            prev = None
            for ps2 in phrase_scores:
                if (ps2['section_idx'] == ps['section_idx'] and
                    ps2['phrase_type'] == 'antecedent' and
                    ps2['phrase_idx'] == ps['phrase_idx'] - 1):
                    prev = ps2
                    break
            if prev:
                # coherence 相近 = 前后句匹配好
                match = 1.0 - abs(ps['coherence'] - prev['coherence'])
                phrase_matching = min(phrase_matching, match)
                ps['match_with_prev'] = round(match, 3)

    # ── 短语评估汇总 ──
    if phrase_scores:
        avg_phrase = sum(p['overall'] for p in phrase_scores) / len(phrase_scores)
    else:
        avg_phrase = 0.0

    # W4.8: reward log 的 `total_score` 此前恒为 0 —— stage3 report 里没有
    # 这个字段，`write_reward_log` 只能取默认 0.0（实测 1583/1599 条记录
    # 为 0）。这里用 C 层自己的 `evaluate_generation` 算出真实综合分。
    _total_score = 0.0
    try:
        from chopinote_abc.scoring import evaluate_generation
        _eval = evaluate_generation(
            all_tokens, tokenizer,
            seed_tokens=seed_tokens,
            novelty_bonus=novelty, diversity_bonus=diversity,
            structural_fixes=fixes, archive_commands=archive_cmds)
        _total_score = float(getattr(_eval, 'total_score', 0.0) or 0.0)
    except Exception:  # noqa: BLE001
        _total_score = 0.0

    report = {
        'structural_fixes': fixes,
        'archive_commands': archive_cmds,
        'total_bars_generated': max(0, len(a3.bar_log) - seed_bar_count),
        'total_score': round(_total_score, 4),
        'novelty_score': novelty,
        'diversity_score': diversity,
        # Phase 3: MusicXML 级评价
        'xml_review': xml_review,
        'xml_comparison': xml_comparison,
        'c_feedback': c_feedback_dict,
        # v0.3.2 gen4: 乐句评估
        'phrase_scores': phrase_scores,
        'phrase_matching': round(phrase_matching, 3),
        'avg_phrase_score': round(avg_phrase, 3),
    }

    if abc_logger:
        for fix in fixes:
            abc_logger.c_structural_fix(
                fix.type, fix.section,
                getattr(fix, 'target_similarity', '') or
                getattr(fix, 'cadence', '') or '')
        abc_logger.c_scores(novelty, diversity, 0.0)
        if archive_cmds:
            abc_logger.c_archive(archive_cmds)
        # v0.3.2 gen4: 乐句评估日志
        if phrase_scores:
            abc_logger.info('C', f'乐句评估: avg={avg_phrase:.3f} matching={phrase_matching:.3f} '
                            f'({len(phrase_scores)} phrases)')
            for ps in phrase_scores:
                abc_logger.info('C', f'  phrase[{ps["phrase_idx"]}] {ps["phrase_type"]} '
                                f'bars={ps["bars"]} cad={ps["cadence_strength"]:.2f} '
                                f'coh={ps["coherence"]:.2f} breath={ps["breathing"]:.2f} '
                                f'→ {ps["overall"]:.3f}')

    # ── Phase 2: DPO reward log ──
    reward_path = os.environ.get(
        'CHOPINOTE_REWARD_LOG',
        os.path.join(os.getcwd(), 'rewards', 'reward_log.jsonl'),
    )
    try:
        from chopinote_abc.database import write_reward_log
        # W4.8: report 现在带 `total_score`（由 evaluate_generation 算出），
        # 显式传入以免 write_reward_log 再退回默认 0.0。
        write_reward_log(reward_path, report, novelty, diversity,
                         total_score=float(report.get('total_score', 0.0) or 0.0),
                         seed_bars=seed_bar_count)
    except Exception:
        pass  # reward log 失败不阻塞生成

    return report


def _detect_seed_key(tokens, tokenizer) -> str:
    # 前缀条件（CLI --condition-key / --preset，位于第一个 <Bar> 之前）优先，
    # 与 planner.plan_structure 的前缀条件覆盖保持一致；否则取末尾 Tonic。
    bar_id = tokenizer.bar_token_id
    prefix_key = None
    for tid in tokens:
        if tid == bar_id:
            break
        ts = tokenizer.decode_token(tid)
        tonic = _parse_tonic_token(ts, tokenizer)
        if tonic is not None and ts.endswith('>'):
            prefix_key = tonic
    if prefix_key is not None:
        return prefix_key
    for tid in reversed(tokens):
        ts = tokenizer.decode_token(tid)
        tonic = _parse_tonic_token(ts, tokenizer)
        if tonic is not None and ts.endswith('>'):
            return tonic
    return 'C'


def _apply_section_c_feedback(
    all_tokens: list[int],
    section_tokens: list[int],
    section_idx: int,
    a1,  # A1DB
    tokenizer,
    gen_params,  # GenerationParams
    hard_bans=None,  # BHardBans
    seed_bar_count: int = 0,
    abc_logger=None,
) -> dict:
    """段间 C→B 反馈：将刚完成的段落渲染为 MusicXML，审查后调整下一段参数。

    轻量级 — 只做快速审查，不影响生成主循环性能。
    失败时静默跳过，不阻塞生成。
    """
    from chopinote_cli.main import save_to_musicxml
    from chopinote_abc.scoring import (
        review_musicxml, compare_tokens_to_xml,
        c_review_to_feedback, apply_c_feedback_to_bans,
    )

    # 只渲染当前已累积的 token（seed + 已完成段落）
    total_bars = all_tokens.count(tokenizer.bar_token_id)

    tmp_xml = None
    result = {'actions': [], 'fatal': None}
    try:
        fd, tmp_xml = tempfile.mkstemp(suffix='.musicxml')
        os.close(fd)
        save_to_musicxml(all_tokens, tokenizer, tmp_xml, total_bars,
                         save_tokens=False, export_midi=False, fast_path=True)

        if not os.path.exists(tmp_xml) or os.path.getsize(tmp_xml) < 100:
            return result

        # 快速审查
        inspections = review_musicxml(tmp_xml, seed_bar_count=seed_bar_count)
        if not inspections:
            return result

        # 只关注最新的段落（最近 section_tokens 对应的 bar）
        comparison = compare_tokens_to_xml(
            all_tokens, tokenizer, tmp_xml, seed_bar_count=seed_bar_count)

        programs = a1.seed_context.programs if a1.seed_context else []
        num_parts = 2 if programs == [0] else max(2, len(programs or []))
        fb = c_review_to_feedback(inspections, comparison, num_parts=num_parts)

        if abc_logger:
            abc_logger.c_feedback_to_b(
                section_idx, fb.section_alerts,
                fb.temperature_delta, fb.complexity_delta,
                fb.fatal)

        # 应用反馈到下一段的持续硬约束和 gen_params。
        #
        # tonic 必须用**下一段**的：`ban_pitches` 是绝对 MIDI 音高，而禁令
        # 会被下一段消费，下一段的 `<Note_ON iv>` 对应绝对音高
        # `next_tonic + iv`。要禁掉绝对音高 P，就需要 iv = P - next_tonic。
        next_idx = min(section_idx + 1, len(a1.sections) - 1)
        next_tonic = key_name_to_tonic_midi(a1.sections[next_idx].key)
        result = apply_c_feedback_to_bans(
            fb, hard_bans, gen_params,
            tokenizer=tokenizer, tonic_midi=next_tonic)
        if abc_logger and result.get('actions'):
            abc_logger.b2_parameter_adjustment(
                {'actions': result['actions']})

    except Exception:
        logger.debug('section C feedback failed', exc_info=True)
    finally:
        if tmp_xml and os.path.exists(tmp_xml):
            try:
                os.unlink(tmp_xml)
            except OSError:
                pass
    return result

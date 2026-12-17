"""推理生成模块：框架-内容分离自回归采样 → MusicXML 导出。

v0.3.2: 框架-内容分离架构。
  - A1 预插入所有框架 token (Bar/Tonic/TimeSig/Tempo/Clef/Position/Voice/Cadence)
  - 模型只在内容槽 (Voice token 之后) 采样 Note_ON/Rest/Velocity/Duration 等
  - B1 禁令从 ~570 暴降到 ~6 条规则

v0.2.x 旧函数 (generate, generate_structure_plan, etc.) 仅作参考，请勿使用。
"""
from __future__ import annotations

import logging
import os
import tempfile
import time
from dataclasses import dataclass, field
from typing import Optional, Tuple

import torch
import torch.nn.functional as F

from .model import MusicTransformer
from .config import ModelConfig, NO_SECTION_ID, NO_SECTION_TYPE_ID
from chopinote_dataset.tokenizer import REMITokenizer, key_name_to_tonic_midi


@dataclass
class SeedProfile:
    """A1 感知输出：seed 的结构画像（⚠ deprecated, v0.3.1 重写）。"""
    n_bars: int
    bar_density: float
    tonic_key: str | None = None
    tonic_midi: int = 60
    key_pitch_classes: frozenset | None = None
    tempo: int = 120
    programs: list = field(default_factory=list)
    pitch_class_dist: list = field(default_factory=lambda: [1/12]*12)
    interval_dist: list = field(default_factory=lambda: [0.04]*25)
    velocity_mean: float = 64.0
    rest_ratio: float = 0.1
    density_series: list = field(default_factory=list)
    voice_count: int = 1
    time_sig: str = '4/4'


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


_SECTION_TYPE_IDS: dict[str, int] = {
    'exposition': 1,
    'development': 2,
    'recapitulation': 3,
    'intro': 4,
    'coda': 5,
    'bridge': 6,
    'cadenza': 7,
    'transition': 8,
    'theme1': 9,
    'theme2': 10,
    'themen': 11,
    'variation': 12,
    'episode': 13,
    '0': 14,
    '1': 15,
    '2': 16,
    '3': 17,
    '4': 18,
    '5': 19,
    '6': 20,
    '7': 21,
    'section_a': 14,
    'section_b': 15,
    'section_c': 16,
}


_FUNC_T = frozenset({'I', 'i', 'vi', 'VI', 'iii', 'III'})
_FUNC_SD = frozenset({'IV', 'iv', 'ii', 'II', 'ii°', 'N', 'It6', 'Fr6', 'Ger6'})
_FUNC_D = frozenset({'V', 'v', 'V7', 'vii', 'VII', 'vii°', 'vii°7'})


def _func_category(func: str | None) -> int:
    """Map Roman-numeral harmony to 0=unknown, 1=T, 2=SD, 3=D, 4=SDom.

    Matching is by exact Roman numeral, never by prefix: `startswith('ii')`
    also matches `iii`, which silently classified the mediant as subdominant
    (and disagreed with `III`, which matched the tonic branch).
    """
    if not func:
        return 0
    # Applied chords (e.g. V/V) have no dedicated class in training labels.
    if '/' in func:
        return 0
    if func in _FUNC_D:
        return 3
    # iv (minor subdominant) is the only SDom spelling the planner emits.
    if func.startswith('iv'):
        return 4
    if func in _FUNC_SD:
        return 2
    if func in _FUNC_T:
        return 1
    return 0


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

    def __init__(self, tokenizer, max_voices: int = 4):
        self._tk = tokenizer
        self._max_voices = max_voices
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
    voice_plan: list[int],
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

    bar_ids: list[int] = []
    position_vals: list[int] = []
    current_bar = -1
    current_position = 0
    position_tids = getattr(model, 'position_tids', set())
    for tid in tokens:
        if tid == tokenizer.bar_token_id:
            current_bar += 1
            current_position = 0
        elif tid in position_tids:
            ts = tokenizer.decode_token(tid)
            try:
                current_position = int(ts[len(tokenizer.POSITION) + 1:-1])
            except ValueError:
                current_position = 0
        bar_ids.append(max(0, current_bar))
        position_vals.append(current_position)

    bar_count = max(bar_ids) + 1

    def _section_info(bar_idx: int) -> tuple[int, int, int]:
        if bar_idx < seed_bar_count or not getattr(a1, 'sections', None):
            return 0, 0, min(bar_idx, model.config.max_measures_in_section)
        relative_bar = bar_idx - seed_bar_count
        for sec_idx, sec in enumerate(a1.sections):
            if sec.start_bar <= relative_bar < sec.start_bar + sec.bars:
                return (
                    sec_idx + 1,
                    _SECTION_TYPE_IDS.get(sec.type, 0),
                    min(
                        relative_bar - sec.start_bar,
                        model.config.max_measures_in_section,
                    ),
                )
        return 0, 0, min(relative_bar, model.config.max_measures_in_section)

    section_info = [_section_info(b) for b in range(bar_count)]
    note_intervals = _bar_note_intervals(tokens, tokenizer)

    # ── Seed 标注（v0.4.1）：与训练侧同源 ─────────────────────────
    # func / fig / cadence labels for seed bars, computed with the same pure
    # functions the training annotation pipeline runs. A seed carries no
    # <FigV> / <Cad> tokens, so scanning tokens would leave those channels at
    # zero while training fills them from LMDB labels.
    seed_side: dict[str, list[int]] = {}
    seed_bar_func_ids: dict[int, int] = {}
    if seed_annotation:
        from chopinote_model.dataset import _FUNC_NAME_TO_ID
        for b in seed_annotation.get('func', {}).get('bar_funcs', []) or []:
            seed_bar_func_ids[b.get('bar', -1)] = _FUNC_NAME_TO_ID.get(
                b.get('func', ''), 0)
        if seed_bar_count > 0:
            try:
                from chopinote_model.seed_annotation import (
                    side_channels_from_annotation)
                seed_side = side_channels_from_annotation(
                    seed_annotation, n, tokenizer.bar_token_id, tokens)
            except Exception:  # noqa: BLE001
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

    def _func_for_bar(bar_idx: int) -> int:
        if bar_idx < seed_bar_count:
            return seed_bar_func_ids.get(bar_idx, 0)
        if not getattr(a1, 'harmony', None):
            return 0
        chord = a1.get_chord(bar_idx - seed_bar_count)
        return _func_category(chord.func if chord else None)

    func_by_bar = [_func_for_bar(b) for b in range(bar_count)]
    func_by_section: dict[int, int] = {}
    for rel_bar, chord in enumerate(getattr(a1, 'harmony', []) or []):
        sec_id, _, _ = _section_info(seed_bar_count + rel_bar)
        func_by_section.setdefault(sec_id, _func_category(chord.func))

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
            from scripts.generate_ssf import compute_ssf_causal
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
                        from scripts.generate_ssf import IncrementalSSF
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
        except Exception:  # noqa: BLE001
            # 兜底：退化为「中性均匀分布」，保证生成不中断。
            #
            # 不能用旧的 ssf_by_bar 兜底：那是 12 维 func 模板，而
            # ssf_dim=36 时 _ssf_from_func_id 会在尾部补 24 个 0.5，于是
            # Local/Beat 两路永远是常数 0.5 —— 训练时模型看到的是三个真实
            # 概率分布，推理时看到两个常数通道，条件分布完全错配。
            # 均匀分布 [1/12]*12 × 3 至少与「空窗口」的语义一致。
            _uniform = [1.0 / 12.0] * 12
            ssf_fields = torch.tensor(
                [_uniform + _uniform + _uniform for _ in range(n)],
                dtype=torch.float32, device=device)
    else:
        ssf_fields = torch.tensor(
            [ssf_by_bar[bar_ids[i]] for i in range(n)],
            dtype=torch.float32, device=device,
        )

    return {
        'measure_ids': torch.tensor(bar_ids, dtype=torch.long, device=device),
        'section_ids': torch.tensor(
            [section_info[b][0] for b in bar_ids], dtype=torch.long, device=device),
        'section_types': torch.tensor(
            [section_info[b][1] for b in bar_ids], dtype=torch.long, device=device),
        'measure_in_section_ids': torch.tensor(
            [section_info[b][2] for b in bar_ids], dtype=torch.long, device=device),
        'voice_count_ids': torch.tensor(voice_counts, dtype=torch.long, device=device),
        'voice_ids': voice_ids,
        'position_ids': torch.tensor(position_vals, dtype=torch.long, device=device),
        'dur_sat_ids': dur_sat_ids,
        'fig_ids': fig_ids,
        'cadence_ids': cadence_ids,
        'func_sec_ids': torch.tensor(
            [func_by_section.get(section_info[b][0], 0) for b in bar_ids],
            dtype=torch.long,
            device=device,
        ),
        'func_bar_ids': torch.tensor(
            [func_by_bar[b] for b in bar_ids], dtype=torch.long, device=device),
        # A1 currently exposes bar-level harmony only. Keep the beat field
        # explicitly synchronized to that source until beat planning exists.
        'func_beat_ids': torch.tensor(
            [func_by_bar[b] for b in bar_ids], dtype=torch.long, device=device),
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


@torch.no_grad()
def generate(model: MusicTransformer, tokenizer: REMITokenizer,
             seed_tokens: list[int], max_bars: int = 32,
             max_new_tokens: int = 4096, temperature: float = 1.0,
             top_k: int = 20) -> list[int]:
    """自回归生成 token 序列 (使用 KV cache)。

    Args:
        model: 训练好的模型
        tokenizer: REMI tokenizer
        seed_tokens: 种子 token ID 列表（前缀）
        max_bars: 最多生成多少个小节
        max_new_tokens: 最多生成多少新 token
        temperature: 采样温度
        top_k: top-k 采样

    Returns:
        完整的 token ID 序列（seed + generated）
    """
    model.eval()
    device = next(model.parameters()).device

    seed = torch.tensor([seed_tokens], dtype=torch.long, device=device)
    bar_id = tokenizer.bar_token_id
    eos_id = tokenizer.eos_token_id

    # ── 音高限制准备 ──────────────────────────────────────────
    _OFFSET = 60
    # 预计算每个半音程的 NOTE_ON token ID（-60 .. +60）
    note_on_ids = [tokenizer.encode_token(f'<Note_ON {i - _OFFSET}>')
                   for i in range(121)]
    # Program token 前缀（不含末尾 >，匹配用 startswith）
    _prog_prefix = '<Program'
    _key_prefix = tokenizer.TONIC
    # 从 seed 中查找当前 program 和 key
    cur_program: int | None = None
    current_key: str | None = None
    for tid in reversed(seed_tokens):
        ts = tokenizer.decode_token(tid)
        if ts.startswith(_prog_prefix):
            cur_program = _parse_program(ts)
            break
    for tid in reversed(seed_tokens):
        ts = tokenizer.decode_token(tid)
        if ts.startswith(_key_prefix) or ts.startswith('<Key'):
            current_key = _parse_tonic_token(ts, tokenizer)
            break
    tonic_midi = key_name_to_tonic_midi(current_key)
    # ──────────────────────────────────────────────────────────

    # 初始化 KV cache
    kv_caches = [[None, None] for _ in range(model.config.n_layers)]

    generated = seed.clone()
    bar_count = seed_tokens.count(bar_id)
    generated_bars = 0  # 仅计数新生成的小节（不含 seed）

    # measure_ids 追踪（KV cache 模式下只有最新 token 输入模型，需外部维护）
    cached_measure_ids = torch.cumsum((seed[0] == bar_id).int(), dim=0)  # (T_seed,)
    seed_measure_count = cached_measure_ids[-1].item()  # 累计小节数

    # 首轮 forward 处理全部 seed
    next_token = seed
    ctx_len = seed.size(1)

    for _ in range(max_new_tokens):
        if ctx_len > model.config.max_seq_len:
            next_token = generated[:, -1:]

        conditioning = _build_inference_conditioning(
            generated[0].tolist(), tokenizer, model,
            None, seed_measure_count, [0, 1, 2, 3],
        )
        logits = model.forward(
            next_token, kv_caches=kv_caches, **conditioning)  # (1, T', V)
        logits = logits[:, -1, :] / max(temperature, 1e-8)  # (1, V)

        # ── 音高限制：遮盖当前乐器音域外的 NOTE_ON token ──
        if cur_program is not None and cur_program < 112:
            rmin, rmax = GM_INSTRUMENT_RANGES.get(cur_program, (0, 127))
            for i in range(121):
                midi_pitch = tonic_midi + (i - _OFFSET)
                if midi_pitch < rmin or midi_pitch > rmax:
                    logits[0, note_on_ids[i]] = float('-inf')
        # ──────────────────────────────────────────────────

        # top-k
        if top_k > 0:
            vals, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < vals[:, -1:]] = float('-inf')

        probs = F.softmax(logits, dim=-1)
        next_token = torch.multinomial(probs, num_samples=1)  # (1, 1)

        generated = torch.cat([generated, next_token], dim=1)
        ctx_len = generated.size(1)
        token_id = next_token.item()

        # 更新 measure_ids 追踪
        is_bar = (token_id == bar_id)
        new_measure = seed_measure_count + generated_bars + (1 if is_bar else 0)
        cached_measure_ids = torch.cat(
            [cached_measure_ids, torch.tensor([new_measure], device=device)]
        )

        # 追踪 Program / Key 变化
        ts = tokenizer.decode_token(token_id)
        if ts.startswith(_prog_prefix):
            cur_program = _parse_program(ts)
        elif ts.startswith(_key_prefix) or ts.startswith('<Key'):
            current_key = _parse_tonic_token(ts, tokenizer)
            tonic_midi = key_name_to_tonic_midi(current_key)

        if token_id == bar_id:
            bar_count += 1
            generated_bars += 1
            if bar_count >= max_bars:
                break

        if token_id == eos_id:
            break

    return generated[0].tolist()


def generate_to_musicxml(model: MusicTransformer, tokenizer: REMITokenizer,
                         seed_tokens: list[int], output_path: str,
                         max_bars: int = 32, temperature: float = 1.0,
                         top_k: int = 20) -> str:
    """生成并导出为 MusicXML 文件。"""
    from chopinote_dataset.renderer import REMIToMusicXML

    full_tokens = generate(
        model, tokenizer, seed_tokens,
        max_bars=max_bars, temperature=temperature, top_k=top_k,
    )
    renderer = REMIToMusicXML(grid_size=tokenizer.grid_size,
                               velocity_levels=tokenizer.velocity_levels)
    renderer.render_from_tokens(full_tokens, output_path)
    logger.info(f'生成完成: {output_path}')
    return output_path


# ═══════════════════════════════════════════════════════════════════
#  段落感知生成（两层生成：结构规划 → 细节填充）
# ═══════════════════════════════════════════════════════════════════

SECTION_PARAMS: dict[str, dict] = {
    'theme1':       {'temperature': 0.9,  'key_bias_strength': 2.0, 'complexity': 5.0},
    'theme2':       {'temperature': 1.0,  'key_bias_strength': 1.5, 'complexity': 4.0},
    'development':  {'temperature': 1.3,  'key_bias_strength': 0.5, 'complexity': 7.0},
    'bridge':       {'temperature': 1.1,  'key_bias_strength': 1.0, 'complexity': 3.0},
    'cadenza':      {'temperature': 1.4,  'key_bias_strength': 0.0, 'complexity': 8.0},
    'recapitulation': {'temperature': 0.8, 'key_bias_strength': 2.5, 'complexity': 5.0},
    'coda':         {'temperature': 0.9,  'key_bias_strength': 2.0, 'complexity': 4.0},
    'exposition':   {'temperature': 0.9,  'key_bias_strength': 2.0, 'complexity': 5.0},
    'development_s': {'temperature': 1.3, 'key_bias_strength': 0.5, 'complexity': 7.0},
    'intro':        {'temperature': 0.8,  'key_bias_strength': 1.5, 'complexity': 3.0},
    'transition':   {'temperature': 1.0,  'key_bias_strength': 0.5, 'complexity': 4.0},
    'variation':    {'temperature': 1.1,  'key_bias_strength': 1.5, 'complexity': 5.0},
    'episode':      {'temperature': 1.2,  'key_bias_strength': 0.0, 'complexity': 6.0},
}

# ── 段落-和弦参数联动（13 种） ─────────────────────────────────
SECTION_HARMONY_PARAMS: dict[str, dict] = {
    'exposition':       {'complexity': 5.0, 'cadence_strength': 2.0, 'density': 0.5},
    'development':      {'complexity': 7.0, 'cadence_strength': 0.5, 'density': 0.8},
    'development_s':    {'complexity': 7.0, 'cadence_strength': 0.5, 'density': 0.8},
    'recapitulation':   {'complexity': 5.0, 'cadence_strength': 2.5, 'density': 0.5},
    'theme1':           {'complexity': 5.0, 'cadence_strength': 2.0, 'density': 0.5},
    'theme2':           {'complexity': 4.0, 'cadence_strength': 1.5, 'density': 0.4},
    'bridge':           {'complexity': 4.0, 'cadence_strength': 0.8, 'density': 0.3},
    'transition':       {'complexity': 4.0, 'cadence_strength': 0.5, 'density': 0.3},
    'intro':            {'complexity': 3.0, 'cadence_strength': 1.0, 'density': 0.3},
    'coda':             {'complexity': 3.0, 'cadence_strength': 3.0, 'density': 0.2},
    'cadenza':          {'complexity': 8.0, 'cadence_strength': 0.0, 'density': 0.9},
    'variation':        {'complexity': 5.0, 'cadence_strength': 1.5, 'density': 0.5},
    'episode':          {'complexity': 6.0, 'cadence_strength': 0.0, 'density': 0.7},
}


# Section 名 → token 前缀字符串（从 tokenizer SECTION_NAMES 自动生成，消除手工同步）
def _build_section_token_map(tokenizer):
    return {name: f'Section {name}' for name in tokenizer.SECTION_NAMES}


@torch.no_grad()
def generate_structure_plan(model: MusicTransformer, tokenizer: REMITokenizer,
                            seed_tokens: list[int],
                            form_constraint: Optional[dict] = None,
                            max_new_tokens: int = 32,
                            temperature: float = 1.0,
                            top_k: int = 20) -> list[int]:
    """Stage 1: 结构规划 — 只生成结构 token 的段落规划。

    Args:
        model: MusicTransformer
        tokenizer: REMI tokenizer
        seed_tokens: 种子 token 序列（前缀）
        form_constraint: 可选，如 {"form": "sonata", "total_bars": 64}
        max_new_tokens: 最多生成 token 数
        temperature: 采样温度
        top_k: top-k 采样

    Returns:
        结构 token 序列（包含 Section / Key / Anticipate 等结构 token）
    """
    model.eval()
    device = next(model.parameters()).device
    eos_id = tokenizer.eos_token_id

    # 从 tokenizer 动态构建 section token 名→字符串映射（零手工同步）
    section_token_map = _build_section_token_map(tokenizer)

    # 计算结构 token 的 ID 集合（Section, Key, Bar, Anticipate, Tempo, TimeSig 等）
    section_ids_set = set()
    for name in section_token_map.values():
        tid = tokenizer.encode_token(f'<{name}>')
        if tid != tokenizer.encode_token('<MASK>'):
            section_ids_set.add(tid)

    # 额外允许的结构 token
    structure_prefixes = [
        tokenizer.TONIC, tokenizer.BAR, tokenizer.TEMPO,
        tokenizer.TIMESIG, tokenizer.SEC_SUM, tokenizer.SECTION,
        tokenizer.CADENCE,
    ]
    for tid in range(tokenizer.vocab_size):
        ts = tokenizer.decode_token(tid)
        if any(ts.startswith(p) for p in structure_prefixes):
            section_ids_set.add(tid)

    structure_vocab = torch.tensor(list(section_ids_set), device=device)

    # 确保 EOS 始终在结构词表中（避免永不终止）
    if eos_id not in section_ids_set:
        structure_vocab = torch.cat([
            structure_vocab, torch.tensor([eos_id], device=device)
        ])

    seed = torch.tensor([seed_tokens], dtype=torch.long, device=device)

    kv_caches = [[None, None] for _ in range(model.config.n_layers)]
    generated = seed.clone()
    next_token = seed
    ctx_len = seed.size(1)

    for _ in range(max_new_tokens):
        if ctx_len > model.config.max_seq_len:
            next_token = generated[:, -1:]

        logits = model.forward(next_token, kv_caches=kv_caches)
        logits = logits[:, -1, :] / max(temperature, 1e-8)

        # 只允许结构 token
        structure_mask = torch.full_like(logits, float('-inf'))
        structure_mask[:, structure_vocab] = 0.0
        logits = logits + structure_mask

        # top-k
        if top_k > 0:
            vals, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < vals[:, -1:]] = float('-inf')

        probs = torch.softmax(logits, dim=-1)
        next_token = torch.multinomial(probs, num_samples=1)
        generated = torch.cat([generated, next_token], dim=1)
        ctx_len = generated.size(1)

        if next_token.item() == eos_id:
            break

    # 移除 seed 部分，只返回结构 token
    return generated[0, len(seed_tokens):].tolist()


@torch.no_grad()
def generate_harmony_skeleton(model: MusicTransformer, tokenizer: REMITokenizer,
                               seed_tokens: list[int],
                               structure_plan_tokens: list[int],
                               harmony_constraint: Optional[dict] = None,
                               max_new_tokens: int = 512,
                               temperature: float = 1.0,
                               top_k: int = 20) -> list[int]:
    """Stage 2: 和声骨架生成 — 在结构规划基础上生成和弦进行。

    使用 Chord→Inv 状态机强制 token 配对。

    Args:
        model: MusicTransformer
        tokenizer: REMI tokenizer
        seed_tokens: 原始种子 token 序列
        structure_plan_tokens: Stage 1 生成的结构 token
        harmony_constraint: 可选和声约束
        max_new_tokens: 最多生成 token 数
        temperature: 采样温度
        top_k: top-k 采样

    Returns:
        完整的 token 序列（seed + structure + harmony skeleton）
    """
    raise NotImplementedError(
        'Chord/Inv harmony skeletons were removed in v0.3. '
        'Use chopinote_abc.planner.plan_harmony() + harmony_to_ssf() instead.'
    )


@torch.no_grad()
def section_aware_generate(model: MusicTransformer, tokenizer: REMITokenizer,
                            seed_tokens: list[int],
                            section_plan: Optional[list[dict]] = None,
                            harmony_skeleton: Optional[list[int]] = None,
                            max_bars: int = 64,
                            max_new_tokens: int = 4096,
                            temperature: float = 1.0,
                            top_k: int = 20) -> list[int]:
    """Stage 3: 段落条件生成 — 按段落规划生成完整曲谱。

    支持段落感知注意力 + 和弦偏置（如果提供 harmony_skeleton）。

    Args:
        model: MusicTransformer
        tokenizer: REMI tokenizer
        seed_tokens: 种子 token 序列（前缀含结构规划）
        section_plan: 段落规划
        harmony_skeleton: Stage 2 生成的和声骨架 token 列表
        max_bars: 最多生成多少个小节
        max_new_tokens: 最多生成多少新 token
        temperature: 采样温度
        top_k: top-k 采样

    Returns:
        完整的 token ID 序列（seed + generated）
    """
    model.eval()
    if harmony_skeleton is not None:
        import warnings
        warnings.warn(
            'harmony_skeleton is deprecated in v0.3+; use the ABC SSF '
            'harmony planner instead.',
            DeprecationWarning,
            stacklevel=2,
        )
    device = next(model.parameters()).device

    seed = torch.tensor([seed_tokens], dtype=torch.long, device=device)
    bar_id = tokenizer.bar_token_id
    eos_id = tokenizer.eos_token_id

    # ── 初始化 KV cache ──
    kv_caches = [[None, None] for _ in range(model.config.n_layers)]

    generated = seed.clone()
    bar_count = seed_tokens.count(bar_id)
    generated_bars = 0

    # 追踪 measure_ids (KV cache 模式下需外部维护)
    cached_measure_ids = torch.cumsum((seed[0] == bar_id).int(), dim=0)
    seed_measure_count = cached_measure_ids[-1].item() if cached_measure_ids.numel() else 0

    # ── 段落追踪 ──
    # 根据 section_plan 预构建段落时间线
    section_token_map = _build_section_token_map(tokenizer)
    # section type name → section type index (0-based, used for section_type_embedding)
    _sec_name_to_type_idx = dict(_SECTION_TYPE_IDS)
    section_schedule = []  # [(start_bars, type_idx, type_token_id, key), ...]
    if section_plan:
        planned_bars = 0
        for sec in section_plan:
            sec_type_name = sec.get('type', 'theme1')
            n_bars = sec.get('bars', 8)
            sec_key = sec.get('key', 'C')
            sec_type_idx = _sec_name_to_type_idx.get(sec_type_name, 0)
            sec_token_str = section_token_map.get(sec_type_name, 'Section 0')
            sec_type_token_id = tokenizer.encode_token(f'<{sec_token_str}>')
            section_schedule.append((planned_bars, sec_type_idx, sec_type_token_id, sec_key))
            planned_bars += n_bars

    def _get_section_id(bar_idx: int) -> int:
        """返回给定 bar 位置的 section instance ID。"""
        if not section_schedule:
            return NO_SECTION_ID
        for i, (start_bar, _, _, _) in enumerate(section_schedule):
            if i + 1 < len(section_schedule):
                if start_bar <= bar_idx < section_schedule[i + 1][0]:
                    return i + 1
            else:
                if bar_idx >= start_bar:
                    return i + 1
        return NO_SECTION_ID

    def _get_section_type_id(bar_idx: int) -> int:
        """返回给定 bar 位置的 section type index (0-based, for section_type_embedding)。"""
        if not section_schedule:
            return NO_SECTION_TYPE_ID
        for i, (start_bar, type_idx, _, _) in enumerate(section_schedule):
            if i + 1 < len(section_schedule):
                if start_bar <= bar_idx < section_schedule[i + 1][0]:
                    return type_idx
            else:
                if bar_idx >= start_bar:
                    return type_idx
        return NO_SECTION_TYPE_ID

    cur_params = GenerationParams()
    cur_params.temperature = temperature
    cur_params.top_k = top_k

    next_token = seed
    ctx_len = seed.size(1)

    # 构建 seed 段的 section_ids 和 section_types（完整列表）
    section_ids_list = []
    section_types_list = []
    current_bar_idx = 0
    section_name_map = {v: k for k, v in section_token_map.items()} if section_plan else {}

    for tid in seed_tokens:
        if section_plan is not None:
            sec_id = _get_section_id(current_bar_idx)
            sec_type_id = _get_section_type_id(current_bar_idx)
        else:
            sec_id = NO_SECTION_ID
            sec_type_id = NO_SECTION_TYPE_ID
        section_ids_list.append(sec_id)
        section_types_list.append(sec_type_id)
        if tid == bar_id:
            current_bar_idx += 1

    for _ in range(max_new_tokens):
        if ctx_len > model.config.max_seq_len:
            next_token = generated[:, -1:]

        # ── 动态段落参数切换（P5） ──
        if section_plan is not None and section_schedule:
            current_section_idx = _get_section_id(current_bar_idx) - 1
            if 0 <= current_section_idx < len(section_schedule):
                sec_type_token_id = section_schedule[current_section_idx][2]
                sec_type_str = tokenizer.decode_token(sec_type_token_id)
                sec_name = sec_type_str.split(' ')[-1].rstrip('>') if ' ' in sec_type_str else ''
                sec_params = SECTION_PARAMS.get(sec_name)
                if sec_params:
                    changed = False
                    if sec_params.get('temperature') is not None:
                        cur_params.temperature = sec_params['temperature']
                        changed = True
                    if sec_params.get('key_bias_strength') is not None:
                        cur_params.key_bias_strength = sec_params['key_bias_strength']
                        changed = True
                    if sec_params.get('complexity') is not None:
                        cur_params.complexity = sec_params['complexity']
                        changed = True
        # ───────────────────────────────────────────────

        # ── 构建 section/chord 输入（传递完整历史，P0） ──
        sec_kwargs = {}
        if model.config.use_section_attention and section_plan is not None:
            sec_ids_tensor = torch.tensor([section_ids_list], dtype=torch.long, device=device)
            sec_types_tensor = torch.tensor([section_types_list], dtype=torch.long, device=device)
            sec_kwargs['section_ids'] = sec_ids_tensor
            sec_kwargs['section_types'] = sec_types_tensor

        conditioning = _build_inference_conditioning(
            generated[0].tolist(), tokenizer, model,
            None, seed_measure_count, [0, 1, 2, 3],
        )
        conditioning.pop('section_ids', None)
        conditioning.pop('section_types', None)
        logits = model.forward(
            next_token, kv_caches=kv_caches,
            **conditioning, **sec_kwargs,
        )
        logits = logits[:, -1, :] / cur_params.temperature

        # top-k
        if cur_params.top_k > 0:
            vals, _ = torch.topk(logits, min(cur_params.top_k, logits.size(-1)))
            logits[logits < vals[:, -1:]] = float('-inf')

        probs = torch.softmax(logits, dim=-1)
        next_token = torch.multinomial(probs, num_samples=1)
        generated = torch.cat([generated, next_token], dim=1)
        ctx_len = generated.size(1)
        token_id = next_token.item()

        # 更新 measure_ids
        is_bar = (token_id == bar_id)
        new_measure = seed_measure_count + generated_bars + (1 if is_bar else 0)
        cached_measure_ids = torch.cat(
            [cached_measure_ids, torch.tensor([new_measure], device=device)]
        )

        # 更新段落追踪
        if section_plan is not None:
            if is_bar:
                current_bar_idx += 1
            sec_id = _get_section_id(current_bar_idx)
            sec_type_id = _get_section_type_id(current_bar_idx)
            section_ids_list.append(sec_id)
            section_types_list.append(sec_type_id)
        else:
            section_ids_list.append(NO_SECTION_ID)
            section_types_list.append(NO_SECTION_TYPE_ID)

        if token_id == bar_id:
            bar_count += 1
            generated_bars += 1
            if bar_count >= max_bars:
                break

        if token_id == eos_id:
            break

    return generated[0].tolist()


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
            seed_annotation)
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

    a1 = A1DB(sections=plan_structure(
        seed_tokens, tokenizer, seed_bar_count + max_bars,
        form, seed_bar_count))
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
    a1.harmony = plan_harmony(a1, seed_tokens, tokenizer)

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
        a1.harmony = plan_harmony(a1, seed_tokens, tokenizer)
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
        if gen_params.use_affect_bias:
            from chopinote_abc.affect import AffectVector
            affect_target = AffectVector.neutral()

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
        bar_cum_dur = [0, 0, 0, 0]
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

        while fw_idx < total_fw and not aborted:
            ftok = framework_tokens[fw_idx]
            fw_ts = tokenizer.decode_token(ftok)

            if ftok == bar_id:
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
                            a1, cumulative_bar_count - 1, seed_bar_count)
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
                        # v0.4.2-fix33: 段落切换时复位 C 层的八度禁令。
                        #
                        # `c_ban_octave_above/below` 写入 hard_bans 后，
                        # `clear()` 不清它，全仓库也没有任何复位点 —— 一旦
                        # C 层给出一次错误结论（如 fix33 修掉的声部交叉误判），
                        # 整首曲子**剩余所有段落**都会受影响：低八度全部
                        # 被 -inf 屏蔽。
                        #
                        # 禁令只应约束「得出该结论的那一段」，所以每段重置。
                        hard_bans.c_ban_octave_above = None
                        hard_bans.c_ban_octave_below = None
                        # v0.4.2-fix14: 段落切换时换用该段的动机变形规划。
                        # 修复「整曲只算一次」——段落之间本就该用不同的
                        # 发展策略（呈示原形 / 发展变形 / 再现回归）。
                        if motif_plan:
                            _sec_tokens = _motif_for(section_idx, 0)
                            if _sec_tokens:
                                motif_target_tokens = _sec_tokens
                                motif_position = 0
                        _motif_phase_now = 0

                    if aborted:
                        break

                all_tokens.append(ftok)
                uncached_tokens.append(ftok)
                current_bar_tokens = [ftok]
                section_token_buffer.append(ftok)
                cumulative_bar_count += 1
                bar_in_section += 1
                bar_cum_dur = [0, 0, 0, 0]
                current_position_value = 0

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
                            vec = AffectCalculator.compute(
                                intervals, positions, durations, tonic_field)
                            affect_target = vec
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
                fw_idx += 1
                continue

            if fw_ts.startswith(_voice_prefix):
                all_tokens.append(ftok)
                uncached_tokens.append(ftok)
                current_bar_tokens.append(ftok)
                section_token_buffer.append(ftok)

                try:
                    current_voice = int(fw_ts.split(' ')[1].rstrip('>'))
                except (IndexError, ValueError):
                    current_voice = 0

                _rest_bias, _long_dur_bias = (0.0, 0.0)
                if phrase_state:
                    _rest_bias, _long_dur_bias = phrase_state.breathing_bias()

                hard_bans.ban_overflow_durations(
                    current_voice, current_position_value, tokenizer,
                    tokenizer.grid_size, bar_cum_dur, bar_capacity=bar_capacity)
                voice_full = hard_bans.ban_note_on_if_full(
                    current_voice, current_position_value, tokenizer,
                    tokenizer.grid_size, bar_cum_dur, bar_capacity=bar_capacity)

                remaining = bar_capacity - max(
                    current_position_value, bar_cum_dur[current_voice])
                if remaining <= 0:
                    # The fixed framework still contains this Voice marker, but
                    # the voice has no legal Duration left. Leave the slot empty
                    # instead of sampling an all-masked distribution.
                    fw_idx += 1
                    continue

                slot_tokens = []
                saw_note = False
                saw_velocity = False
                saw_duration = False
                saw_rest = False
                logits = None
                for _ in range(_MAX_CONTENT_TOKENS_PER_SLOT):
                    logits = _flush_pending() / max(temperature, 1e-8)

                    if saw_rest:
                        state = 'rest_pending'
                    elif saw_velocity:
                        state = 'velocity_seen'
                    elif saw_note:
                        state = 'note_pending'
                    else:
                        state = 'start'
                    allowed_ids = _content_ids_for_state(tokenizer, state)
                    content_mask = torch.full_like(logits, float('-inf'))
                    if allowed_ids:
                        ids_tensor = torch.tensor(
                            sorted(allowed_ids), dtype=torch.long, device=device)
                        content_mask[:, ids_tensor] = 0.0
                    logits = logits + content_mask

                    # ── v0.4.2-fix27: 音域约束必须在 merge_all 之前填充 ──
                    # 修复前这段代码在 merge_all 之后，导致本轮填充的禁令
                    # 要到下一轮才被消费 —— 每个 token 的越界音有 1 步延迟，
                    # 约束实际失效。
                    if gen_params.use_range_bans:
                        _apply_range_bans(
                            hard_bans, tokenizer, current_tonic_midi,
                            _current_program, _range_ban_cache)

                    # ── v0.4.2-fix31: 候选级乐理约束（采样前）──
                    # 屏蔽会与本小节已采出声部形成平行五/八度的候选音程。
                    # 事后检测（_apply_theory_bans）只能记录违规、无法阻止，
                    # 因为那时 token 已经采出来了。
                    if (gen_params.use_theory_bans
                            and prev_bar_note_map is not None
                            and state == 'start'):
                        _cand_banned = _candidate_theory_bans(
                            hard_bans, current_voice, prev_bar_note_map,
                            _cur_bar_voice_notes, tokenizer)
                        if _cand_banned:
                            _cand_tids = [t for t in _cand_banned
                                          if 0 <= t < logits.size(-1)]
                            if _cand_tids:
                                logits[0, _cand_tids] = float('-inf')

                    if hard_bans.has_bans():
                        for bid in hard_bans.merge_all():
                            if 0 <= bid < logits.size(-1):
                                logits[0, bid] = float('-inf')

                    # v0.4.2-fix34: 极端跳进 + 声部交叉按**当前声部**施加，
                    # 不写 hard_bans（共享 set 会被四个声部 union 覆盖到全屏蔽）
                    if gen_params.use_theory_bans and state == 'start':
                        _apply_leap_bans(
                            logits,
                            _cur_bar_voice_notes.get(current_voice,
                                                     prev_bar_note_map.get(current_voice)
                                                     if prev_bar_note_map else None),
                            tokenizer)
                        _apply_crossing_bans(
                            logits, current_voice, _cur_bar_voice_notes,
                            tokenizer)

                    if voice_full:
                        for nid in _all_note_on_ids(tokenizer):
                            if 0 <= nid < logits.size(-1):
                                logits[0, nid] = float('-inf')

                    _apply_c_octave_bans(
                        logits, tokenizer, current_tonic_midi, hard_bans,
                        _c_octave_cache)

                    # ── v0.4.1: ABC 模块 logits 偏置（默认 off）──────
                    # 只在 start / note_pending 状态注入：其余状态的合法
                    # token 集合不含 Note_ON，加偏置没有意义。
                    if state in ('start', 'note_pending'):
                        if contour_bias is not None:
                            try:
                                bias = contour_bias.compute_bias(
                                    current_voice,
                                    pitch_tracker.prev_notes(),
                                    pitch_tracker.prev_prev_notes(),
                                    list(voice_plan) if voice_plan else [0, 1, 2, 3],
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

                    # ── v0.4.2-fix30: complexity 参数接线 ─────────────
                    #
                    # `GenerationParams.complexity` 此前只被
                    # `apply_adjustments()` 修改、**从未被采样路径读取**
                    # —— BFeedback 的 `adjustments['complexity'] = -0.2`
                    # 改了参数值但没有任何效果（GPT 审查发现）。
                    #
                    # 语义：complexity ∈ [1, 10]，5 为中性。
                    #   - 高 → 更密集：降低 Rest 概率、偏好短时值
                    #   - 低 → 更稀疏：提高 Rest 概率、偏好长时值
                    # 只作用于 start 状态（合法集合含 Rest/Duration）。
                    if gen_params.complexity != 5.0 and state == 'start':
                        _c = max(1.0, min(10.0, float(gen_params.complexity)))
                        _c_delta = (_c - 5.0) / 5.0        # [-0.8, 1.0]
                        if 0 <= _REST_TOKEN_ID < logits.size(-1):
                            # 高复杂度 → 压低 Rest（负偏置），低复杂度 → 抬高
                            logits[0, _REST_TOKEN_ID] += -0.8 * _c_delta
                        if _LONG_DUR_IDS:
                            # 高复杂度 → 压低长时值，低复杂度 → 抬高
                            for did in _LONG_DUR_IDS:
                                if 0 <= did < logits.size(-1):
                                    logits[0, did] += -0.5 * _c_delta

                    # ── v0.4.2-fix13: AffectBias 12 参数接线 ────────────
                    # 这些参数此前算完就扔（13 个里只有 temperature 生效）。
                    # 只在 start / note_pending 注入：其余状态的合法集合不含
                    # Note_ON，而大部分参数作用于 Note_ON。
                    if (affect_bias_obj is not None
                            and state in ('start', 'note_pending')):
                        from chopinote_abc.affect_wiring import (
                            apply_affect_to_logits)
                        _prev_iv = pitch_tracker.prev_notes().get(
                            current_voice)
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

                    # v0.4.2-fix35: all-(-inf) 守卫。
                    #
                    # 多路掩码叠加后可能把合法集合全部禁掉：状态白名单 +
                    # hard_bans.merge_all() + voice_full + c_octave + leap +
                    # crossing + 候选级平行。top_k 救不回来（全 -inf 时
                    # vals[:, -1:] 本身是 -inf，`logits < -inf` 为假）。
                    # 此时 softmax 出 NaN → multinomial 抛 RuntimeError，
                    # 整曲崩溃。
                    #
                    # 守卫：若没有任何有限值，回退到「只保留状态白名单」，
                    # 保证至少一个候选（宁可违反硬禁令，也不能崩）。
                    #
                    # 注意：**不能**重新调 `_flush_pending()` —— 那一刻
                    # uncached_tokens 已被消费空，它会抛 RuntimeError。
                    # 直接在当前 logits 上用白名单重建有限值。
                    if not bool(torch.isfinite(logits).any()):
                        if abc_logger:
                            abc_logger.warning(
                                'SYS', 'all-(-inf) 检测到，回退到状态白名单')
                        logits = torch.zeros_like(logits)
                        if allowed_ids:
                            _t = torch.tensor(sorted(allowed_ids), dtype=torch.long,
                                              device=logits.device)
                            logits[:, _t] = 0.0
                        else:
                            logits.fill_(0.0)

                    if top_k > 0:
                        vals, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                        logits[logits < vals[:, -1:]] = float('-inf')

                    probs = torch.softmax(logits, dim=-1)
                    # 二次保险：NaN 概率也不能进 multinomial
                    if not bool(torch.isfinite(probs).all()):
                        probs = torch.nan_to_num(probs, nan=0.0)
                        if float(probs.sum()) <= 0:
                            probs = torch.full_like(probs, 1.0 / probs.size(-1))
                    next_tok = torch.multinomial(probs, num_samples=1)
                    tid = next_tok.item()
                    slot_tokens.append(tid)
                    all_tokens.append(tid)
                    uncached_tokens.append(tid)
                    current_bar_tokens.append(tid)
                    section_token_buffer.append(tid)
                    pitch_tracker.feed(tid)

                    ts = tokenizer.decode_token(tid)
                    # v0.4.2-fix31: 记录本小节各声部已采出的音程，
                    # 供候选级约束判断平行进行。
                    if ts.startswith(tokenizer.NOTE_ON):
                        try:
                            _cur_bar_voice_notes[current_voice] = int(
                                ts[len(tokenizer.NOTE_ON) + 1:-1])
                        except ValueError:
                            pass
                    saw_note = saw_note or ts.startswith(tokenizer.NOTE_ON)
                    saw_velocity = saw_velocity or ts.startswith(tokenizer.VELOCITY)
                    saw_rest = saw_rest or ts.startswith(tokenizer.REST)

                    # Advance the motif pointer so the next note is guided
                    # toward the following target pitch.
                    if motif_target_tokens and ts.startswith(tokenizer.NOTE_ON):
                        motif_position = min(
                            motif_position + 1, len(motif_target_tokens))

                    if phrase_state and current_voice == 0 and ts.startswith(tokenizer.NOTE_ON):
                        try:
                            interval = int(ts.split(' ')[1].rstrip('>'))
                            phrase_state.record_pitch(
                                current_tonic_midi + interval)
                        except (IndexError, ValueError):
                            pass

                    if abc_logger and abc_logger.file_level <= 10:
                        _ttype = ts.split(' ')[0] if ' ' in ts else ts
                        abc_logger.log_token_sample(
                            cumulative_bar_count, len(slot_tokens) - 1, tid,
                            ts, _ttype, temperature,
                            vals[:, -1:].item() if top_k > 0 else 0.0,
                            probs[0, tid].item(),
                            logits[logits > float('-inf')].min().item(),
                            logits[logits > float('-inf')].max().item())

                    if ts.startswith(tokenizer.DURATION):
                        if saw_note and not saw_velocity:
                            vel_tid = tokenizer.encode_token('<Velocity 4>')
                            all_tokens.insert(-1, vel_tid)
                            current_bar_tokens.insert(-1, vel_tid)
                            section_token_buffer.insert(-1, vel_tid)
                            # Duration is currently the only pending token.
                            uncached_tokens.insert(max(0, len(uncached_tokens) - 1), vel_tid)
                            saw_velocity = True
                        saw_duration = True
                        try:
                            dur_val = int(ts.split(' ')[1].rstrip('>'))
                        except (IndexError, ValueError):
                            dur_val = 1
                        # v0.4.2-fix35: 与训练侧 `_build_dur_sat_ids` 同口径
                        # （纯累加，不与 position 取 max）。
                        #
                        # 训练侧 `cum_dur[current_voice] += dur_val` 没有
                        # position 信息；推理侧用 max(cum, pos) + dur 会在
                        # 「<Position> 跳进大于该声部已消耗时值」时（稀疏
                        # 织体里常见）算出比训练侧更小的 remaining →
                        # 时长约束偏紧，生成的 dur_sat 分布与训练分布不匹配。
                        bar_cum_dur[current_voice] += dur_val
                        break

                    if tid == eos_id:
                        aborted = True
                        break

                if not aborted and not saw_duration:
                    # An empty slot produces nothing. The fixed framework
                    # reserves a Voice marker at every position for every
                    # voice, but the converter only emits a voice where it
                    # actually sounds (converter.py: "不填 Rest——声部按需出现"),
                    # so inventing a Rest here both diverges from the training
                    # distribution and spends the voice's duration budget:
                    # fallback_dur is up to 4 grid units, so four invented
                    # rests fill a 16-unit bar and block every later position.
                    # A Rest the model itself sampled is kept — the converter
                    # emits <Rest><Duration n> for explicit rests too.
                    if saw_note or saw_rest:
                        if saw_note and not saw_velocity:
                            vel_tid = tokenizer.encode_token('<Velocity 4>')
                            all_tokens.append(vel_tid)
                            uncached_tokens.append(vel_tid)
                            current_bar_tokens.append(vel_tid)
                            section_token_buffer.append(vel_tid)
                        fallback_dur = max(1, min(4, remaining))
                        dur_tid = tokenizer.encode_token(
                            f'<Duration {fallback_dur}>')
                        all_tokens.append(dur_tid)
                        uncached_tokens.append(dur_tid)
                        current_bar_tokens.append(dur_tid)
                        section_token_buffer.append(dur_tid)
                        # v0.4.2-fix35: 同上，与训练侧纯累加同口径
                        bar_cum_dur[current_voice] += fallback_dur

                fw_idx += 1
                continue

            all_tokens.append(ftok)
            uncached_tokens.append(ftok)
            if current_bar_tokens:
                current_bar_tokens.append(ftok)
            section_token_buffer.append(ftok)
            fw_idx += 1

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


def _content_ids_for_state(tokenizer, state: str) -> set[int]:
    """Return legal content-token IDs for one Stage3 slot state."""
    caches = getattr(_content_ids_for_state, '_caches', None)
    if caches is None:
        caches = {}
        _content_ids_for_state._caches = caches
    cache_key = (
        tokenizer.vocab_size, tokenizer.grid_size,
        tokenizer.velocity_levels,
    )
    cache = caches.get(cache_key)
    if cache is None:
        note_ids = {
            tokenizer.encode_token(f'<Note_ON {i}>')
            for i in range(-60, 61)
        }
        velocity_ids = {
            tokenizer.encode_token(f'<Velocity {i}>')
            for i in range(tokenizer.velocity_levels)
        }
        duration_ids = {
            tokenizer.encode_token(f'<Duration {i}>')
            for i in range(1, tokenizer.grid_size + 1)
        }
        rest_ids = {tokenizer.encode_token(tokenizer.REST)}
        prefix_decoration_ids = set()
        note_decoration_ids = set()
        for tid, text in tokenizer._id_to_token.items():
            if text.startswith((
                    tokenizer.DYNAMIC, tokenizer.HAIRPIN, tokenizer.PEDAL,
                    tokenizer.SLUR, tokenizer.OCTAVE, tokenizer.ARPEGGIO,
                    tokenizer.GRACE_NOTE, tokenizer.TUPLET_START,
                    tokenizer.TUPLET_END)):
                prefix_decoration_ids.add(tid)
            if text.startswith((tokenizer.ARTIC, tokenizer.ORNAMENT)):
                note_decoration_ids.add(tid)
        cache = {
            'note': note_ids,
            'velocity': velocity_ids,
            'duration': duration_ids,
            'rest': rest_ids,
            'prefix_decoration': prefix_decoration_ids,
            'note_decoration': note_decoration_ids,
        }
        caches[cache_key] = cache
    if state == 'start':
        return (cache['note'] | cache['rest'] | cache['prefix_decoration']
                | cache['note_decoration'])
    if state == 'note_pending':
        return cache['note'] | cache['velocity'] | cache['note_decoration']
    if state == 'velocity_seen':
        return cache['duration'] | cache['note_decoration']
    if state == 'rest_pending':
        return cache['duration']
    return set()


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


def _extract_current_contour(tokens: list[int], tokenizer) -> list[int] | None:
    """从最近 token 提取旋律 contour（用于 B 发展配方调参）。"""
    pitches = []
    _PREFIX_NOTE = tokenizer.NOTE_ON
    for t in tokens[-128:]:
        ts = tokenizer.decode_token(t)
        if ts.startswith(_PREFIX_NOTE):
            try:
                pitches.append(int(ts.split(' ')[1].rstrip('>')))
            except (IndexError, ValueError):
                pass
    if len(pitches) >= 2:
        return [pitches[i] - pitches[i - 1] for i in range(1, len(pitches))]
    return None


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


def _apply_crossing_bans(logits, current_voice: int,
                         cur_bar_notes: dict[int, int],
                         tokenizer) -> None:
    """对当前声部施加声部交叉禁令（候选级，v0.4.2-fix34）。

    ## 为什么需要

    `constraints.py:check_voice_crossing_tokens` 只比较各声部**本小节第一个
    音**（`first[v] = notes[0]`），且只查相邻声部对 —— 实测 V0=[12,11]、
    V3=[-12,20] 时 V3 的第 2 个音 20 远高于 V0 的 12，真实交叉却检出 0 个。

    加上它现在只记日志不写 hard_bans（返回的是已生成的 token），所以
    B1 的声部交叉约束实际零约束力。

    ## 判据

    REMI 的 `<Note_ON N>` 是相对主音的音程，**声部号越大音域越低**
    （V0 最高、V3 最低）。对当前声部 v 的候选 iv_cand：
    - 编号更大的声部（w > v）必须低于它：iv_cand <= iw_now
    - 编号更小的声部（w < v）必须高于它：iv_cand >= iw_now
    违反即构成交叉 → 屏蔽。
    """
    if not cur_bar_notes:
        return
    lo, hi = -60, 60
    for w, iw in cur_bar_notes.items():
        if w == current_voice:
            continue
        if w > current_voice:
            # w 编号更大 = 音域更低 → 当前声部必须**高于** iw
            lo = max(lo, iw + 1)
        else:
            # w 编号更小 = 音域更高 → 当前声部必须**低于** iw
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

    report = {
        'structural_fixes': fixes,
        'archive_commands': archive_cmds,
        'total_bars_generated': max(0, len(a3.bar_log) - seed_bar_count),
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
        write_reward_log(reward_path, report, novelty, diversity,
                         seed_bars=seed_bar_count)
    except Exception:
        pass  # reward log 失败不阻塞生成

    return report


def _detect_seed_key(tokens, tokenizer) -> str:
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


def _prev_section_tail(all_tokens, tokenizer, last_n_bars=1) -> list[int]:
    bar_id = tokenizer.bar_token_id
    bar_positions = [i for i, t in enumerate(all_tokens) if t == bar_id]
    if len(bar_positions) <= last_n_bars:
        return all_tokens[-64:]
    start = bar_positions[-(last_n_bars + 1)]
    return all_tokens[start:]



"""REMI events → MusicXML renderer (渲染器).

Converts REMI token events back to a music21 Score and writes MusicXML.
Independent from converter and generation — only depends on tokenizer for detokenization.

Usage:
    from chopinote_dataset.renderer import REMIToMusicXML
    renderer = REMIToMusicXML(grid_size=32, velocity_levels=8)
    score = renderer.render(events)
    renderer.write(events, 'output.musicxml')
"""

import re
import sys
import logging
from collections import defaultdict
from pathlib import Path
from typing import Optional, Tuple

from music21 import (
    bar, chord, clef, duration, dynamics, expressions, instrument, key,
    meter, note, spanner, stream, tempo, tie, volume,
)

_project_root = str(Path(__file__).resolve().parent.parent)
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from chopinote_dataset.tokenizer import REMITokenizer, key_name_to_tonic_midi

logger = logging.getLogger(__name__)

# ── Articulation map ────────────────────────────────────────────
_ARTIC_MAP = {
    'staccato': 'Staccato', 'accent': 'Accent', 'tenuto': 'Tenuto',
    'marcato': 'StrongAccent', 'pizzicato': 'Pizzicato', 'fermata': 'Fermata',
}

# ── Ornament map (music21 expressions) ──────────────────────────
_ORN_MAP = {
    'trill': 'Trill', 'mordent': 'Mordent', 'turn': 'Turn', 'tremolo': 'Tremolo',
}

# ── 升号调名 → 等音的降号调名（渲染调号用）────────────────────
# 词表 TONIC_NAMES 只有升号名，但 music21 对 A#/D#/G# 这类会算出 10/9/8 个
# 升号的非法调号（A# 大调实际写作 Bb，fifths=-2）。渲染前统一归一化。
_SHARP_TO_FLAT_KEYS = {
    'A#': 'Bb', 'D#': 'Eb', 'G#': 'Ab', 'Fb': 'F',
}

# ── Key fifths → default alter per step (for accidental cleanup) ─
_KEY_SIG_ALTER: dict[int, dict[str, int]] = {
    -7: {'C':-1,'D':-1,'E':-1,'F':-1,'G':-1,'A':-1,'B':-1},
    -6: {'C':-1,'D':-1,'E':-1,'F':-1,'G':-1,'A':-1,'B': 0},
    -5: {'C':-1,'D': 0,'E':-1,'F':-1,'G':-1,'A':-1,'B': 0},
    -4: {'C':-1,'D': 0,'E':-1,'F':-1,'G': 0,'A':-1,'B': 0},
    -3: {'C': 0,'D': 0,'E':-1,'F':-1,'G': 0,'A': 0,'B': 0},
    -2: {'C': 0,'D': 0,'E':-1,'F': 0,'G': 0,'A': 0,'B': 0},
    -1: {'C': 0,'D': 0,'E': 0,'F':-1,'G': 0,'A': 0,'B': 0},
     0: {'C': 0,'D': 0,'E': 0,'F': 0,'G': 0,'A': 0,'B': 0},
     1: {'C': 0,'D': 0,'E': 0,'F': 1,'G': 0,'A': 0,'B': 0},
     2: {'C': 0,'D': 0,'E': 0,'F': 1,'G': 1,'A': 0,'B': 0},
     3: {'C': 0,'D': 0,'E': 0,'F': 1,'G': 1,'A': 1,'B': 0},
     4: {'C': 0,'D': 0,'E': 1,'F': 1,'G': 1,'A': 1,'B': 0},
     5: {'C': 0,'D': 1,'E': 1,'F': 1,'G': 1,'A': 1,'B': 0},
     6: {'C': 0,'D': 1,'E': 1,'F': 1,'G': 1,'A': 1,'B': 1},
     7: {'C': 1,'D': 1,'E': 1,'F': 1,'G': 1,'A': 1,'B': 1},
}


class REMIToMusicXML:
    """REMI token events → music21 Score → MusicXML."""

    def __init__(self, grid_size: int = 32, velocity_levels: int = 8):
        self.grid_size = grid_size
        self.velocity_levels = velocity_levels
        # v0.4.2: one position is a fixed sixteenth note, matching the
        # converter. grid_size only bounds the Position/Duration vocabulary.
        self.quarter_per_position = 0.25
        self.tokenizer = REMITokenizer(grid_size, velocity_levels)
        # Divisions per quarter note for raw MusicXML output:
        # 4 divisions/quarter, so each position step = 1 division.
        self.raw_divisions = int(1.0 / self.quarter_per_position)

    # ── Public API ──────────────────────────────────────────────

    def render_from_tokens(self, token_ids: list[int],
                           output_path: str | None = None,
                           fast_path: bool = False):
        """Detokenize then render to music21 Score. Optionally write to file.

        Args:
            fast_path: If True, write MusicXML directly without music21.
                       ~100x faster, suitable for C evaluation review.
                       Does NOT support MIDI export or advanced features.
        """
        events = self.tokenizer.detokenize(token_ids)
        return self.render(events, output_path, fast_path=fast_path)

    def render(self, events: list, output_path: str | None = None,
               fast_path: bool = False):
        """Convert REMI events to music21 Score. Optionally write MusicXML."""
        parsed = self._parse_events(events)
        parsed = self._merge_piano_parts(parsed)  # 声部槽 → 2 行谱表
        if fast_path and output_path:
            self._render_raw_xml(parsed, output_path)
            return None  # No music21 Score in fast path
        score = self._build_score(parsed)
        if output_path:
            score.write('musicxml', fp=output_path)
            self._inject_directions(output_path, parsed)
            self._cleanup_accidentals(output_path)
        return score

    def _render_raw_xml(self, parsed: dict, output_path: str):
        """Write MusicXML directly from parsed events — no music21.

        ~100x faster than building a music21 Score. Generates valid
        MusicXML 4.0 suitable for C evaluation review (review_musicxml,
        compare_tokens_to_xml).

        Does NOT handle: MIDI export, grace notes, tuplets, slurs.
        """
        import xml.etree.ElementTree as ET

        root = ET.Element('score-partwise', version='4.0')
        tree = ET.ElementTree(root)

        part_keys = sorted(parsed['parts'].keys())
        total_measures = parsed['total_measures']
        divisions = self.raw_divisions  # e.g. 4 for grid_size=32

        # ── Part list ──
        part_list = ET.SubElement(root, 'part-list')
        for prog, sub in part_keys:
            score_part = ET.SubElement(part_list, 'score-part', id=f'P{prog}_{sub}')
            part_name = ET.SubElement(score_part, 'part-name')
            part_name.text = f'Program {prog}' + (f'_{sub}' if sub else '')

        # ── Key fifths mapping (avoid music21 import) ──
        # v0.4.5-fix4: 词表 TONIC_NAMES 只有升号名（A#/D#/G# 等），旧表只列了
        # 降号名与 7 个升号名，于是 `<Tonic A#>` 这类合法 token 查不到 →
        # `.get(..., 0)` 落回 0，更糟的是 music21 路径会把 A# 当 A# 大调
        # 算出 fifths=10（非法调号）。别名映射到等音的降号调号。
        # 升号别名（A#/D#/G#/Fb）不在这里重复列出 —— 查表前一律先过
        # `_SHARP_TO_FLAT_KEYS` 归一化，重复写两处只会漏改一处。
        _KEY_TO_FIFTHS = {
            'C': 0, 'G': 1, 'D': 2, 'A': 3, 'E': 4, 'B': 5, 'F#': 6, 'C#': 7,
            'F': -1, 'Bb': -2, 'Eb': -3, 'Ab': -4, 'Db': -5, 'Gb': -6, 'Cb': -7,
        }

        # ── Clef name → (sign, line) mapping ──
        _CLEF_TO_SIGN_LINE = {
            'treble': ('G', '2'), 'bass': ('F', '4'),
            'alto': ('C', '3'), 'tenor': ('C', '4'),
        }

        # ── Parts ──
        for prog, sub in part_keys:
            part_data = parsed['parts'][(prog, sub)]
            part_el = ET.SubElement(root, 'part', id=f'P{prog}_{sub}')

            last_key_name = None
            for m in range(total_measures):
                measure_el = ET.SubElement(part_el, 'measure', number=str(m + 1))

                # Attributes
                ts_str = parsed['timesig_per_measure'].get(m)
                key_name = parsed['key_per_measure'].get(m)
                clefs = parsed['clef_per_measure'].get(m, [])

                if m == 0 or ts_str or (key_name and key_name != last_key_name) or clefs:
                    attr_el = ET.SubElement(measure_el, 'attributes')
                    div_el = ET.SubElement(attr_el, 'divisions')
                    div_el.text = str(divisions)

                    if ts_str and ts_str in REMITokenizer.TIME_SIGNATURES:
                        num, den = ts_str.split('/')
                        time_el = ET.SubElement(attr_el, 'time')
                        b_el = ET.SubElement(time_el, 'beats')
                        b_el.text = num
                        bt_el = ET.SubElement(time_el, 'beat-type')
                        bt_el.text = den

                    if key_name and key_name != last_key_name:
                        _kn = key_name.replace(' minor', '').replace(' major', '')
                        # 词表用升号名（A#/D#/G#），直接交给 music21 会得到
                        # fifths=10 这类非法调号；先归一化到等音的降号名。
                        _kn = _SHARP_TO_FLAT_KEYS.get(_kn, _kn)
                        fifths = _KEY_TO_FIFTHS.get(_kn, 0)
                        key_el = ET.SubElement(attr_el, 'key')
                        f_el = ET.SubElement(key_el, 'fifths')
                        f_el.text = str(fifths)
                        last_key_name = key_name

                    for c_prog, c_sub, clef_name in clefs:
                        if (c_prog, c_sub) == (prog, sub):
                            cl_sign, cl_line = _CLEF_TO_SIGN_LINE.get(
                                clef_name, ('G', '2'))
                            clef_el = ET.SubElement(attr_el, 'clef')
                            ET.SubElement(clef_el, 'sign').text = cl_sign
                            ET.SubElement(clef_el, 'line').text = cl_line

                # ── Notes / Rests (with chord support for merged piano parts) ──
                positions = sorted(part_data.get(m, {}).keys())
                timeline = 0
                for pos in positions:
                    items = part_data[m][pos]
                    # 如果既有 note 又有 rest → 去掉 rest（合并后可能引入冲突）
                    has_note = any(ni['type'] == 'note' for ni in items)
                    active_items = (
                        [ni for ni in items if ni['type'] == 'note']
                        if has_note
                        else [ni for ni in items if ni['type'] == 'rest']
                    )
                    if not active_items:
                        continue

                    # MusicXML is sequential: rewind for overlaps and advance
                    # for gaps. Without this, every note collapses onto the
                    # preceding note's end and the original rhythm is lost.
                    if pos > timeline:
                        forward_el = ET.SubElement(measure_el, 'forward')
                        ET.SubElement(forward_el, 'duration').text = str(int(pos - timeline))
                    elif pos < timeline:
                        backup_el = ET.SubElement(measure_el, 'backup')
                        ET.SubElement(backup_el, 'duration').text = str(int(timeline - pos))
                    timeline = pos

                    if has_note:
                        advance = max(int(ni.get('duration', 1)) for ni in active_items)
                        for note_idx, ni in enumerate(active_items):
                            note_el = ET.SubElement(measure_el, 'note')
                            if note_idx > 0:
                                ET.SubElement(note_el, 'chord')
                            midi_pitch = ni.get('pitch')
                            if midi_pitch is not None:
                                step_str, octave, alter = _midi_to_step_octave(midi_pitch)
                                pitch_el = ET.SubElement(note_el, 'pitch')
                                ET.SubElement(pitch_el, 'step').text = step_str
                                ET.SubElement(pitch_el, 'octave').text = str(octave)
                                if alter != 0:
                                    ET.SubElement(pitch_el, 'alter').text = str(alter)
                            ET.SubElement(note_el, 'duration').text = str(advance)
                        timeline += advance
                    else:
                        rest_dur = max(int(ni.get('duration', 1)) for ni in active_items)
                        note_el = ET.SubElement(measure_el, 'note')
                        ET.SubElement(note_el, 'rest')
                        ET.SubElement(note_el, 'duration').text = str(rest_dur)
                        timeline += rest_dur

                # Pad the measure to its nominal length when possible.
                if ts_str and '/' in ts_str:
                    num, den = (int(v) for v in ts_str.split('/', 1))
                    measure_len = int(round(num * divisions * 4 / den))
                    if timeline < measure_len:
                        forward_el = ET.SubElement(measure_el, 'forward')
                        ET.SubElement(forward_el, 'duration').text = str(measure_len - timeline)

        tree.write(output_path, xml_declaration=True, encoding='utf-8')

    def write(self, events: list, output_path: str):
        """Shortcut: render events and write to MusicXML file."""
        return self.render(events, output_path)

    # ── Core ────────────────────────────────────────────────────

    def _events_to_score(self, events):
        """Build a music21 Score from REMI events."""
        parsed = self._parse_events(events)
        return self._build_score(parsed)

    def _parse_events(self, events):
        """Parse REMI events into structured per-measure-per-position data.

        Returns a dict with all information needed to build a Score.
        """
        parts: dict = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
        key_per_measure: dict = {}
        timesig_per_measure: dict = {}
        tempo_per_measure: dict = {}
        clef_per_measure: dict = defaultdict(list)

        # ── Performance events ──
        dynamics_events: list = []
        pedal_events: list = []
        hairpin_events: list = []
        octave_events: list = []
        slur_events: list = []
        arpeggio_events: list = []

        cur_measure = -1
        cur_position = 0
        current_key_name: Optional[str] = None
        current_timesig: Optional[str] = None
        current_tempo: Optional[int] = None
        current_prog: int = 0
        current_sub: int = 0

        # ── Pending note accumulation (list for chord support) ──
        pending_notes: list[dict] = []  # [{interval, vel, prog, sub, articulations, ornaments, tuplet}]
        pending_rest: bool = False
        pending_rest_prog: int = 0
        pending_rest_sub: int = 0
        pending_grace_type: Optional[str] = None

        # ── Position-level accumulators (cleared on position change) ──
        pos_articulations: list = []
        pos_ornaments: list = []

        # ── Tuplet tracking (spans multiple notes) ──
        # v0.4.5-fix5: 按声部 (prog, sub) 分别跟踪。转换侧一个 <TupletStart>
        # 只对**它所属的那条声部线**有效（同一小节里其它 part/voice 的音符不在
        # 三连音里）。旧实现用单个全局值：一个 part 的 <TupletStart> 会把
        # 中间穿插进来的其它声部的音符也标上 tuplet，渲染时按 6:4 缩放到 2/3
        # （实测 lieder 的 1.5→1.0、0.5→0.333，roundtrip 时值全错）。
        tuplet_by_voice: dict[tuple[int, int], Optional[tuple]] = {}

        for token_type, value in events:
            # ── Skip special tokens ──
            if token_type in ('<PAD>', '<BOS>', '<EOS>', '<MASK>'):
                continue

            # ── Measure boundary ──
            if token_type == '<Bar>':
                if cur_measure >= 0:
                    key_per_measure[cur_measure] = current_key_name
                    timesig_per_measure[cur_measure] = current_timesig
                    tempo_per_measure[cur_measure] = current_tempo
                cur_measure += 1
                cur_position = 0

            # ── Position ──
            elif token_type == '<Position':
                cur_position = int(value)
                pos_articulations.clear()
                pos_ornaments.clear()

            # ── Context tokens ──
            elif token_type in (self.tokenizer.TONIC, '<Key'):
                # <Tonic> is the v0.3+ token. Keep <Key> as a read-only
                # compatibility path for old token files.
                current_key_name = value[:-1] if str(value).endswith('m') else value

            elif token_type == '<TimeSig':
                current_timesig = value

            elif token_type == '<Tempo':
                current_tempo = value

            elif token_type == '<Clef':
                clef_per_measure[cur_measure].append((current_prog, current_sub, value))

            elif token_type == '<Program':
                s = str(value)
                if '_' in s:
                    parts_l = s.split('_')
                    current_prog = int(parts_l[0])
                    current_sub = int(parts_l[1])
                else:
                    current_prog = int(s)
                    current_sub = 0  # reset; Voice token (next in stream) overrides

            # ── Voice token (v0.3.4: separate from Program) ──
            elif token_type == '<Voice':
                current_sub = int(value)

            # ── Old-style <Program 0_3> format: Voice encoded in sub ──

            # ── Tuplet context (per voice) ──
            elif token_type == '<TupletStart':
                tuplet_by_voice[(current_prog, current_sub)] = \
                    _parse_tuplet_ratio(value)
            elif token_type == '<TupletEnd>':
                tuplet_by_voice[(current_prog, current_sub)] = None

            # ── Grace note context (applies to NEXT note only) ──
            elif token_type == '<GraceNote':
                pending_grace_type = value

            # ── Note events ──
            elif token_type == '<Note_ON':
                # Chord support: accumulate multiple Note_ON before Duration
                pending_notes.append({
                    'interval': int(value),
                    'vel': 0,
                    'prog': current_prog,
                    'sub': current_sub,
                    'articulations': list(pos_articulations),
                    'ornaments': list(pos_ornaments),
                    'tuplet': tuplet_by_voice.get((current_prog, current_sub)),
                })
                pending_rest = False

            elif token_type == '<Velocity':
                # Apply velocity to ALL pending notes
                for pn in pending_notes:
                    pn['vel'] = int(value)

            elif token_type == '<Duration':
                dur_val = int(value)
                if pending_notes:
                    tonic = key_name_to_tonic_midi(current_key_name)
                    for pn in pending_notes:
                        midi_pitch = tonic + pn['interval']
                        midi_pitch = max(0, min(127, midi_pitch))
                        parts[(pn['prog'], pn['sub'])][cur_measure][cur_position].append({
                            'type': 'note',
                            'pitch': midi_pitch,
                            'velocity': pn['vel'],
                            'duration': dur_val,
                            'articulations': list(pn['articulations']),
                            'ornaments': list(pn['ornaments']),
                            'grace_type': pending_grace_type,
                            'tuplet': pn['tuplet'],
                            # v0.4.5-fix5: 记下**原始声部槽**。`_merge_piano_parts`
                            # 会把 8 个槽合并成左右手两行，若只留 (prog, sub) 就
                            # 再也分不清各音符原来属于哪条声部线，写谱时只能把
                            # 同一 position 的多个声部压成一个和弦（节奏/时值
                            # 全被改写）。
                            'voice': pn['sub'],
                        })
                    pending_notes.clear()
                    pending_grace_type = None
                elif pending_rest:
                    parts[(pending_rest_prog, pending_rest_sub)][cur_measure][cur_position].append({
                        'type': 'rest',
                        'duration': dur_val,
                        'voice': pending_rest_sub,
                    })
                    pending_rest = False

            elif token_type == '<Rest>':
                pending_rest = True
                pending_rest_prog = current_prog
                pending_rest_sub = current_sub
                pending_notes.clear()

            # ── Expressive markings (position-level + pending) ──
            elif token_type == '<Artic':
                pos_articulations.append(value)
                for pn in pending_notes:
                    pn['articulations'].append(value)
            elif token_type == '<Ornament':
                pos_ornaments.append(value)
                for pn in pending_notes:
                    pn['ornaments'].append(value)

            # ── Performance events (position-based) ──
            elif token_type == '<Dynamic':
                dynamics_events.append((cur_measure, cur_position,
                                        current_prog, current_sub, value))
            elif token_type == '<Pedal':
                pedal_events.append((cur_measure, cur_position,
                                     current_prog, current_sub, value))
            elif token_type == '<Hairpin':
                hairpin_events.append((cur_measure, cur_position,
                                       current_prog, current_sub, value))
            elif token_type == '<Octave':
                octave_events.append((cur_measure, cur_position,
                                      current_prog, current_sub, value))
            elif token_type == '<Slur':
                slur_events.append((cur_measure, cur_position,
                                    current_prog, current_sub, value))
            elif token_type == '<Arpeggio>':
                arpeggio_events.append((cur_measure, cur_position,
                                        current_prog, current_sub))

            # ── Informational tokens (skip for rendering) ──
            elif token_type in ('<Beat', '<Bass', '<Anticipate',
                                '<Repeat', '<Jump'):
                pass

        # Last measure context
        if cur_measure >= 0:
            key_per_measure[cur_measure] = current_key_name
            timesig_per_measure[cur_measure] = current_timesig
            tempo_per_measure[cur_measure] = current_tempo

        total_measures = cur_measure + 1 if cur_measure >= 0 else 0

        return {
            'parts': dict(parts),
            'key_per_measure': key_per_measure,
            'timesig_per_measure': timesig_per_measure,
            'tempo_per_measure': tempo_per_measure,
            'clef_per_measure': dict(clef_per_measure),
            'dynamics': dynamics_events,
            'pedal_events': pedal_events,
            'hairpin_events': hairpin_events,
            'octave_events': octave_events,
            'slur_events': slur_events,
            'arpeggio_events': arpeggio_events,
            'total_measures': total_measures,
        }

    def _merge_piano_parts(self, parsed: dict) -> dict:
        """将钢琴多声部槽 (prog=0) 合并为 2 行谱表。

        v0.4.5: 槽位不再是固定 SATB —— 声部槽按源谱声部线分配，
        一首曲子可能只用了槽 0..1 或 0..7。合并时**按实际活跃槽位分半**：
        较高的前一半槽 → 右手（sub=0, 高音谱号），较低的后一半槽 → 左手
        （sub=1, 低音谱号）。旧实现写死 V0+V1=右手 / V2+V3=左手，会把
        只用槽 0..3 的钢琴曲的「内声部」全部塞进左手。

        非钢琴乐器保持不变；同时 remap performance events 中的 sub。
        """
        parts = parsed['parts']
        piano_subs = sorted({s for (p, s) in parts if p == 0})
        if not piano_subs:
            return parsed  # 没有钢琴声部，无需合并

        n_hand_slots = len(piano_subs)
        split_i = max(1, (n_hand_slots + 1) // 2)
        right_subs = set(piano_subs[:split_i])
        left_subs = set(piano_subs[split_i:])

        right_hand: dict = defaultdict(lambda: defaultdict(list))
        left_hand: dict = defaultdict(lambda: defaultdict(list))
        new_parts: dict = {}

        for (prog, sub), part_data in parts.items():
            if prog != 0:
                new_parts[(prog, sub)] = part_data
                continue
            target = right_hand if sub in right_subs else left_hand
            for m, positions in part_data.items():
                for pos, items in positions.items():
                    # v0.4.5-fix5: 合并的是**谱表**（右手/左手），不是声部线。
                    # 每个 item 的 'voice' 保留原始槽号，写谱时按它拆回
                    # stream.Voice，避免同一 position 的多个声部被压成和弦。
                    target[m][pos].extend(items)

        new_parts[(0, 0)] = {m: dict(ps) for m, ps in right_hand.items()}
        new_parts[(0, 1)] = {m: dict(ps) for m, ps in left_hand.items()}
        parsed['parts'] = new_parts

        # ── Remap clefs: 右手→高音, 左手→低音 ──
        new_clefs: dict = defaultdict(list)
        for m, clef_list in parsed.get('clef_per_measure', {}).items():
            has_rh = any(p == 0 and s in right_subs for p, s, _ in clef_list)
            has_lh = any(p == 0 and s in left_subs for p, s, _ in clef_list)
            for prog, sub, clef_name in clef_list:
                if prog != 0:
                    new_clefs[m].append((prog, sub, clef_name))
            if has_rh:
                new_clefs[m].append((0, 0, 'treble'))
            if has_lh:
                new_clefs[m].append((0, 1, 'bass'))

        # Ensure each piano hand has the expected clef even when the token
        # stream declared clefs before any Voice/Program context.
        for m in range(parsed.get('total_measures', 0)):
            if right_hand.get(m) and not any(
                p == 0 and s == 0 for p, s, _ in new_clefs.get(m, [])
            ):
                new_clefs[m].append((0, 0, 'treble'))
            if left_hand.get(m) and not any(
                p == 0 and s == 1 for p, s, _ in new_clefs.get(m, [])
            ):
                new_clefs[m].append((0, 1, 'bass'))
        parsed['clef_per_measure'] = dict(new_clefs)

        # ── Remap performance events ──
        def _remap_sub(prog: int, sub: int) -> int:
            if prog == 0:
                return 0 if sub in right_subs else 1
            return sub

        for ev_key in ('dynamics', 'pedal_events', 'hairpin_events',
                        'octave_events'):
            if ev_key not in parsed:
                continue
            parsed[ev_key] = [
                (m, pos, prog, _remap_sub(prog, sub), val)
                for (m, pos, prog, sub, val) in parsed[ev_key]
            ]

        if 'slur_events' in parsed:
            parsed['slur_events'] = [
                (m, pos, prog, _remap_sub(prog, sub), val)
                for (m, pos, prog, sub, val) in parsed['slur_events']
            ]

        if 'arpeggio_events' in parsed:
            parsed['arpeggio_events'] = [
                (m, pos, prog, _remap_sub(prog, sub))
                for (m, pos, prog, sub) in parsed['arpeggio_events']
            ]

        return parsed

    def _build_score(self, parsed: dict):
        """Build music21 Score from parsed data."""
        score = stream.Score()
        part_keys = sorted(parsed['parts'].keys())
        if not part_keys:
            return score

        total_measures = parsed['total_measures']
        if total_measures == 0:
            return score

        last_key_name = None
        last_timesig_str = None

        # ── Index performance events by (measure, position, prog, sub) ──
        dyn_index = _index_events(parsed['dynamics'])
        arp_index = _index_events(parsed['arpeggio_events'], has_value=False)

        # ── Slur pairing ──
        slur_spans = _pair_slurs(parsed['slur_events'])

        for prog, sub in part_keys:
            part_data = parsed['parts'][(prog, sub)]
            part_stream = stream.Part()
            part_stream.id = f'P{prog}_{sub}'

            try:
                inst = instrument.fromMidiProgram(prog)
                part_stream.append(inst)
            except Exception:
                pass

            # ── Track open slurs for this part ──
            part_slur_spans = [
                (sm, sp, em, ep) for (sm, sp, em, ep, p, sb) in slur_spans
                if (p, sb) == (prog, sub)
            ]
            # Position-keyed lookup for start/end
            slur_starts: dict = defaultdict(list)
            slur_ends: dict = defaultdict(list)
            for sm, sp, em, ep in part_slur_spans:
                slur_starts[(sm, sp)].append((em, ep))
                slur_ends[(em, ep)].append((sm, sp))
            pending_slurs: list = []  # [(end_m, end_pos, accumulated_notes), ...]

            for m in range(total_measures):
                measure_obj = stream.Measure(number=m + 1)

                # ── Time signature ──
                ts_str = parsed['timesig_per_measure'].get(m)
                if ts_str and ts_str in REMITokenizer.TIME_SIGNATURES:
                    num, den = ts_str.split('/')
                    ts = meter.TimeSignature(f'{num}/{den}')
                    measure_obj.timeSignature = ts
                    last_timesig_str = ts_str

                # ── Key signature ──
                key_name = parsed['key_per_measure'].get(m)
                if key_name and key_name != last_key_name:
                    try:
                        k = key.Key(_SHARP_TO_FLAT_KEYS.get(key_name, key_name))
                        ks = key.KeySignature(k.sharps)
                        measure_obj.append(ks)
                        last_key_name = key_name
                    except Exception:
                        pass

                # ── Clef ──
                for c_prog, c_sub, clef_name in parsed['clef_per_measure'].get(m, []):
                    if (c_prog, c_sub) == (prog, sub):
                        _append_clef(measure_obj, clef_name)

                # ── Notes / Rests / Dynamics ──
                positions = sorted(part_data.get(m, {}).keys())

                # v0.4.5-fix5: 一个谱表（右手/左手）合并了多条原始声部线。
                # 之前不管有多少条，都把同一 position 的音符塞进 measure_obj，
                # music21 遇到重叠音符会把后一个**顺延**到前一个结束之后
                # （实测 bar 时值从 1.5 涨到 2.0、整小节超容量 14 倍），
                # 声部关系彻底丢失（渲染出的 MusicXML 一个 <voice> 都没有）。
                # 现在按原始声部槽写进 stream.Voice —— music21 会用
                # <backup>/<voice> 保住各自的 offset。
                _voice_slots = sorted({
                    ni.get('voice') for p_ in positions
                    for ni in part_data[m][p_]
                    if ni.get('voice') is not None
                })
                _use_voices = len(_voice_slots) > 1
                _voice_streams: dict = {}
                if _use_voices:
                    for _v in _voice_slots:
                        _voice_streams[_v] = stream.Voice(id=str(_v))

                def _slot_target(ni):
                    if not _use_voices:
                        return measure_obj
                    return _voice_streams.get(ni.get('voice'), measure_obj)

                for pos in positions:
                    note_items = part_data[m][pos]
                    offset = pos * self.quarter_per_position

                    # Dynamics at this position
                    for d_prog, d_sub, d_val in dyn_index.get((m, pos), []):
                        if (d_prog, d_sub) == (prog, sub):
                            measure_obj.insert(offset, dynamics.Dynamic(d_val))

                    # Separate notes and rests
                    notes_at_pos = [ni for ni in note_items if ni['type'] == 'note']
                    rests_at_pos = [ni for ni in note_items if ni['type'] == 'rest']

                    notes_created: list = []  # note objects for slur accumulation
                    if notes_at_pos:
                        # Grace notes first
                        grace_notes = [n for n in notes_at_pos if n.get('grace_type')]
                        regular_notes = [n for n in notes_at_pos if not n.get('grace_type')]

                        for gn in grace_notes:
                            g_note = self._make_grace_note(gn)
                            _slot_target(gn).insert(offset, g_note)

                        # v0.4.5-fix5: 同一 (bar, pos) 的 regular notes 要**先按
                        # 声部槽分组**，组内多个音就是和弦（转换器把和弦拆成了
                        # 多个 Note_ON/Velocity/Duration 三元组，它们仍在同一个
                        # 声部槽里）。旧实现把整个 position 的音都当成一个和弦
                        # → 不同声部被压在一起；而只按声部插入不分组又会让同声部
                        # 的两个音落在同一 offset，music21 会把后一个顺延。
                        _by_voice: dict = {}
                        for ni in regular_notes:
                            _by_voice.setdefault(ni.get('voice'), []).append(ni)

                        for _vkey, _grp in _by_voice.items():
                            # W1.13: 同一 (bar, pos, voice) 槽内的音还要**再按时值
                            # 分组** —— 和弦的所有成员天然共享同一个时值，时值不同
                            # 的只能是多个先后独立的事件被写在了同一槽里。
                            # 旧实现把整个槽合成一个 chord 并只取 `_grp[0]` 的
                            # 时值，其余音的时值被静默丢弃：实测渲染 2/2/6 三个音
                            # 只写出 duration=2 的和弦，Token↔XML 内容匹配度因此
                            # 掉到 0.436（127/178 个音符的时值对不上）。
                            _by_dur: dict = {}
                            for ni in _grp:
                                _by_dur.setdefault(ni['duration'], []).append(ni)

                            for _dkey, _dgrp in sorted(_by_dur.items()):
                                if len(_dgrp) == 1:
                                    ni = _dgrp[0]
                                    n = self._make_note(ni, offset)
                                    # insert(), not append(): Stream.append() places
                                    # the element at highestTime and discards the
                                    # offset already set on it, which collapsed
                                    # every gap between notes.
                                    _slot_target(ni).insert(offset, n)
                                    notes_created.append(n)
                                    if ni.get('tuplet'):
                                        _apply_tuplet(n, ni['tuplet'])
                                else:
                                    c = chord.Chord(
                                        [ni['pitch'] for ni in _dgrp],
                                        quarterLength=_dkey * self.quarter_per_position,
                                    )
                                    c.offset = offset
                                    c.volume.velocity = self._vel_to_midi(
                                        _dgrp[0]['velocity'])
                                    for ni in _dgrp:
                                        for art_name in ni.get('articulations', []):
                                            _attach_articulation(c, art_name)
                                        for orn_name in ni.get('ornaments', []):
                                            _attach_ornament(c, orn_name)
                                    if _dgrp[0].get('tuplet'):
                                        _apply_tuplet(c, _dgrp[0]['tuplet'])
                                    # Arpeggio
                                    if (prog, sub) in arp_index.get((m, pos), []):
                                        try:
                                            c.expressions.append(expressions.ArpeggioMark())
                                        except Exception:
                                            pass
                                    _slot_target(_dgrp[0]).insert(offset, c)
                                    notes_created.append(c)

                    # Slur starts
                    for em, ep in slur_starts.get((m, pos), []):
                        pending_slurs.append((em, ep, []))
                    # Accumulate note objects into all pending slurs
                    for n_obj in notes_created:
                        for _, _, acc in pending_slurs:
                            acc.append(n_obj)
                    # Slur ends
                    for sm, sp in slur_ends.get((m, pos), []):
                        for i, (em2, ep2, acc) in enumerate(pending_slurs):
                            if (em2, ep2) == (m, pos):
                                if len(acc) >= 2:
                                    s = spanner.Slur(acc)
                                    measure_obj.insert(offset, s)
                                pending_slurs.pop(i)
                                break

                    if rests_at_pos and not notes_at_pos:
                        ri = rests_at_pos[0]
                        r = note.Rest(
                            quarterLength=ri.get('duration', 1) * self.quarter_per_position)
                        r.offset = offset
                        _slot_target(ri).insert(offset, r)

                # 把各声部流挂回小节（<backup> + <voice> 由 music21 生成）。
                if _use_voices:
                    for _v in _voice_slots:
                        measure_obj.insert(0, _voice_streams[_v])

                part_stream.append(measure_obj)

            score.append(part_stream)

        # ── Tempo marks ──
        for m, bpm in parsed['tempo_per_measure'].items():
            if bpm is not None and m < total_measures:
                mm = tempo.MetronomeMark(number=bpm)
                parts_list = list(score.parts)
                if parts_list:
                    measures = list(parts_list[0].getElementsByClass('Measure'))
                    if m < len(measures):
                        measures[m].insert(0, mm)

        return score

    def _make_note(self, ni: dict, offset: float) -> note.Note:
        """Create a music21 Note from parsed note info."""
        dur = ni['duration'] * self.quarter_per_position
        n = note.Note(ni['pitch'], quarterLength=dur)
        n.offset = offset
        vel = self._vel_to_midi(ni['velocity'])
        n.volume.velocity = vel

        for art_name in ni.get('articulations', []):
            _attach_articulation(n, art_name)
        for orn_name in ni.get('ornaments', []):
            _attach_ornament(n, orn_name)

        return n

    def _make_grace_note(self, ni: dict) -> note.Note:
        """Create a grace note from parsed note info."""
        gn = note.Note(ni['pitch'])
        gt = ni.get('grace_type', 'grace')
        gn.duration = duration.GraceDuration('eighth')
        gn.duration.slash = (gt == 'acciaccatura')
        gn.volume.velocity = self._vel_to_midi(ni['velocity'])
        return gn

    def _vel_to_midi(self, velocity_level: int) -> int:
        """Convert velocity level (0~7) back to MIDI velocity (0~127)."""
        bucket_size = 128 // self.velocity_levels
        return velocity_level * bucket_size + bucket_size // 2

    # ── XML Post-processing ─────────────────────────────────────

    def _inject_directions(self, filepath: str, parsed: dict):
        """Inject pedal, hairpin, and octave directions into MusicXML.

        music21 Spanner subclasses (PedalMark, Crescendo, Ottava) don't serialize
        correctly, so we inject them directly into the written XML.

        Uses ElementTree for DOM-level manipulation — O(S + E×log M) instead of
        the old O(E×S) regex+string-rebuild approach.
        """
        import xml.etree.ElementTree as ET

        part_keys = sorted(parsed['parts'].keys())
        key_to_occurrence = {k: i + 1 for i, k in enumerate(part_keys)}

        tree = ET.parse(filepath)
        root = tree.getroot()
        ns = root.tag.split('}')[0] + '}' if '}' in root.tag else ''

        def _ns(local: str) -> str:
            return f'{ns}{local}'

        parts = root.findall(_ns('part'))
        if not parts:
            return

        def _inject_into_part(part_el, bar_num: int, xml_snippet: str):
            for measure in part_el.findall(_ns('measure')):
                if measure.get('number') == str(bar_num):
                    direction_el = ET.fromstring(xml_snippet)
                    # Insert before the first note or at the end
                    first_note = measure.find(_ns('note'))
                    if first_note is not None:
                        # Insert before first note
                        note_idx = list(measure).index(first_note)
                        measure.insert(note_idx, direction_el)
                    else:
                        measure.append(direction_el)
                    return

        def _inject(ev_list, xml_tmpl_fn):
            for ev in ev_list:
                m_num, pos, prog, sub, val = ev
                target = key_to_occurrence.get((prog, sub), 1)
                if target <= len(parts):
                    _inject_into_part(
                        parts[target - 1], m_num + 1, xml_tmpl_fn(val))

        # Pedal
        _inject(parsed['pedal_events'],
                lambda v: (
                    '<direction placement="below">'
                    '<direction-type>'
                    f'<pedal type="{"stop" if v == "end" else v}" line="yes" sign="yes"/>'
                    '</direction-type>'
                    '</direction>'
                ))

        # Hairpin (crescendo/diminuendo)
        _inject(parsed['hairpin_events'],
                lambda v: (
                    '<direction placement="below">'
                    '<direction-type>'
                    f'<wedge type="{"crescendo" if v == "cresc" else "diminuendo"}"'
                    ' number="1" spread="0"/>'
                    '</direction-type>'
                    '</direction>'
                ))

        # Octave shifts
        open_octave_size: dict = {}
        for ev in parsed['octave_events']:
            m_num, pos, prog, sub, val = ev
            target = key_to_occurrence.get((prog, sub), 1)
            if target > len(parts):
                continue
            if val == 'end':
                size = open_octave_size.pop((prog, sub), 8)
                snippet = (
                    '<direction placement="below">'
                    '<direction-type>'
                    f'<octave-shift type="stop" size="{size}" number="1"/>'
                    '</direction-type>'
                    '</direction>'
                )
            else:
                # MusicXML octave-shift directions are the reverse of
                # music21's Ottava naming: a music21 '8va' (sounds an octave
                # up) exports as type="down". The converter stores
                # REMITokenizer.OCTAVE values '8va'/'8vb' (music21 naming), so
                # invert here to round-trip the source XML direction.
                is_down = 'b' in val
                shift_type = 'up' if is_down else 'down'
                size = 15 if val.startswith('15') else 8
                open_octave_size[(prog, sub)] = size
                snippet = (
                    '<direction placement="below">'
                    '<direction-type>'
                    f'<octave-shift type="{shift_type}" size="{size}" number="1"/>'
                    '</direction-type>'
                    '</direction>'
                )
            _inject_into_part(parts[target - 1], m_num + 1, snippet)

        tree.write(filepath, xml_declaration=True, encoding='utf-8')

    def _cleanup_accidentals(self, filepath: str):
        """Remove unnecessary natural signs from MusicXML.

        Per measure: only keep natural signs that actually cancel a preceding
        accidental or override the key signature default.

        Uses ElementTree for DOM-level manipulation — O(M×N) instead of the
        old O(M×N²) regex+str.replace approach.
        """
        import xml.etree.ElementTree as ET

        tree = ET.parse(filepath)
        root = tree.getroot()
        ns = root.tag.split('}')[0] + '}' if '}' in root.tag else ''

        def _ns(local: str) -> str:
            return f'{ns}{local}'

        changed = False

        for part_el in root.findall(_ns('part')):
            for measure in part_el.findall(_ns('measure')):
                fifths = 0
                # Parse key signature for this measure
                attr_el = measure.find(_ns('attributes'))
                if attr_el is not None:
                    key_el = attr_el.find(_ns('key'))
                    if key_el is not None:
                        fifths_el = key_el.find(_ns('fifths'))
                        if fifths_el is not None and fifths_el.text:
                            try:
                                fifths = int(fifths_el.text)
                            except ValueError:
                                pass

                altered_steps: set[str] = set()

                # First pass: track altered steps
                for note_el in measure.findall(_ns('note')):
                    step_el = note_el.find(_ns('pitch'))
                    if step_el is None:
                        continue
                    step_name_el = step_el.find(_ns('step'))
                    if step_name_el is None:
                        continue
                    step = step_name_el.text
                    alter_el = step_el.find(_ns('alter'))
                    alter_val = int(alter_el.text) if alter_el is not None and alter_el.text else 0
                    default = _KEY_SIG_ALTER.get(fifths, {}).get(step, 0)

                    if alter_val != default:
                        altered_steps.add(step)

                # Second pass: remove unnecessary naturals
                for note_el in list(measure.findall(_ns('note'))):
                    step_el = note_el.find(_ns('pitch'))
                    if step_el is None:
                        continue
                    step_name_el = step_el.find(_ns('step'))
                    if step_name_el is None:
                        continue
                    step = step_name_el.text
                    alter_el = step_el.find(_ns('alter'))
                    alter_val = int(alter_el.text) if alter_el is not None and alter_el.text else 0
                    default = _KEY_SIG_ALTER.get(fifths, {}).get(step, 0)

                    accidental_el = note_el.find(_ns('accidental'))
                    if accidental_el is not None and accidental_el.text == 'natural':
                        needed = (step in altered_steps) or (default != 0 and alter_val == 0)
                        if not needed:
                            note_el.remove(accidental_el)
                            changed = True

        if changed:
            tree.write(filepath, xml_declaration=True, encoding='utf-8')


# ── Module-level helpers ────────────────────────────────────────

def _parse_tuplet_ratio(val: str) -> tuple:
    """Parse '3:2' → (3, 2)."""
    parts = val.split(':')
    return (int(parts[0]), int(parts[1]))


def _index_events(ev_list: list, has_value: bool = True) -> dict:
    """Index events by (measure, position, prog, sub)."""
    idx = defaultdict(list)
    for ev in ev_list:
        if has_value:
            m, pos, prog, sub, val = ev
            idx[(m, pos)].append((prog, sub, val))
        else:
            m, pos, prog, sub = ev
            idx[(m, pos)].append((prog, sub))
    return dict(idx)


def _pair_slurs(slur_events: list) -> list:
    """Pair slur start/end events into (start_m, start_pos, end_m, end_pos, prog, sub).

    Slurs overlap freely within a part, so keep a stack per (prog, sub)
    instead of a single open entry (which overwrote earlier starts).
    """
    open_slurs: dict[Tuple, list] = defaultdict(list)  # (prog, sub) → [(m, pos)]
    spans = []
    for ev in slur_events:
        m, pos, prog, sub, val = ev
        key = (prog, sub)
        if val == 'start':
            open_slurs[key].append((m, pos))
        elif val == 'end':
            if open_slurs[key]:
                sm, sp = open_slurs[key].pop()
                spans.append((sm, sp, m, pos, prog, sub))
    return spans


def _append_clef(measure_obj, clef_name: str):
    """Append a clef object to a measure."""
    clef_map = {
        'treble': clef.TrebleClef, 'bass': clef.BassClef,
        'alto': clef.AltoClef, 'tenor': clef.TenorClef,
    }
    cls = clef_map.get(clef_name)
    if cls:
        measure_obj.append(cls())


def _attach_articulation(target, art_name: str):
    """Attach an articulation to a Note or Chord."""
    from music21 import articulations as art21
    art_map = {
        'staccato': art21.Staccato, 'accent': art21.Accent,
        'tenuto': art21.Tenuto, 'marcato': art21.StrongAccent,
        'pizzicato': art21.Pizzicato,
    }
    cls = art_map.get(art_name.lower() if isinstance(art_name, str) else '')
    if cls:
        target.articulations.append(cls())
    elif art_name == 'fermata':
        from music21 import expressions as ex
        target.expressions.append(ex.Fermata())


def _attach_ornament(target, orn_name: str):
    """Attach an ornament to a Note or Chord."""
    from music21 import expressions as ex
    orn_map = {
        'trill': ex.Trill, 'mordent': ex.Mordent,
        'turn': ex.Turn, 'tremolo': ex.Tremolo,
    }
    cls = orn_map.get(orn_name.lower() if isinstance(orn_name, str) else '')
    if cls:
        target.expressions.append(cls())


def _midi_to_step_octave(midi_pitch: int) -> tuple[str, int, int]:
    """Convert MIDI pitch number to (step, octave, alter).
    e.g. 60 → ('C', 4, 0), 61 → ('C', 4, 1), 70 → ('A', 4, 1)
    """
    _STEP_NAMES = ['C', 'C', 'D', 'D', 'E', 'F', 'F', 'G', 'G', 'A', 'A', 'B']
    _ALTERS =      [ 0,   1,   0,   1,   0,   0,   1,   0,   1,   0,   1,   0]
    octave = (midi_pitch // 12) - 1
    pc = midi_pitch % 12
    return _STEP_NAMES[pc], octave, _ALTERS[pc]


# music21 的 typeToMusicXMLType 会拒绝这些时值类型（写盘抛
# MusicXMLExportException）。
_UNWRITABLE_TYPES = frozenset({
    '2048th', 'complex', 'inexpressible', 'zero', 'duplex-maxima',
})

# MusicXML 能表达的最短时值是 1024th。实测 actual > 16 的连音（17:8 / 19:8 /
# 21:8 ...）会让 music21 导出时补出的休止符派生 `2048th` 的 durationNormal，
# 写盘抛 MusicXMLExportException。语料实际只用到 3:2 / 5:4 / 6:4 / 9:8 /
# 7:4 / 11:8 / 2:3 / 4:3（最大 actual=11），按 16 截断不影响任何真实连音。
_MAX_TUPLET_ACTUAL = 16


def _apply_tuplet(note_or_chord, tuplet_ratio: tuple):
    """Apply tuplet duration scaling to a Note or Chord.

    v0.4.5-fix7: **不能**用「时值分母是 2 的幂」判定可写性 —— 连音时值本来
    就不是二进制有理数（三连音 = 1/3 拍、五连音 = 1/5 拍），那样会把语料
    2847 个连音里的 2805 个（98.5%）静默丢掉，三连音也不例外。

    真正会让 music21 写盘失败的有两类，都在这里挡住：

    1. `actual > 16` 的极端比例（17:8 / 19:8 / 21:8）—— 导出时 music21 给
       缺音符的小节补休止符，会派生 `durationNormal` 为 2048th 的 tuplet。
    2. 基础时值本身是**复合时值**（如 2.5 拍 = 二分 + 八分，`duration.type`
       为 'complex'）—— 挂上 tuplet 后仍不可表达，写盘抛
       `Cannot convert complex durations to MusicXML`。语料里的音符时值
       都是单一可表达类型（16th / eighth / quarter ...），不受影响。
    """
    actual, normal = tuplet_ratio
    if not normal or actual <= 0:
        return
    if actual > _MAX_TUPLET_ACTUAL:
        return
    if note_or_chord.duration.type in _UNWRITABLE_TYPES:
        return
    t = duration.Tuplet()
    t.numberNotesActual = actual
    t.numberNotesNormal = normal
    note_or_chord.duration.tuplets = (t,)

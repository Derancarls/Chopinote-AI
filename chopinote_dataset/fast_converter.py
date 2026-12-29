"""
Fast MIDI → REMI converter using mido (up to 80x faster than music21-based version).

Reads MIDI files directly with mido and produces identical REMI token format
as the original MIDIToREMI, but without the music21 overhead.
"""
import os
import json
import hashlib
import time
import logging
from pathlib import Path
from typing import List, Tuple, Optional, Dict, Any
from dataclasses import dataclass, asdict

import mido
import numpy as np

from .tokenizer import (
    REMITokenizer, key_name_to_tonic_midi, write_token_file,
)

logger = logging.getLogger(__name__)
_NO_KEY_WARNED = False

# ── 调号 MIDI 映射 ──────────────────────────────────────────
_DRUM_CHANNEL = 9

# Supported time signatures in REMI (synced with REMITokenizer.TIME_SIGNATURES)
REMI_TIME_SIGS = set(REMITokenizer.TIME_SIGNATURES)


class FastMIDIToREMI:
    """Fast MIDI → REMI converter using mido (no music21 dependency).

    Produces the same REMI event format as the original MIDIToREMI:
    list of (event_type, value) tuples ready for tokenization.
    """

    def __init__(self, grid_size: int = 32, velocity_levels: int = 8):
        self.grid_size = grid_size
        self.velocity_levels = velocity_levels
        # v0.4.2: fixed sixteenth-note positions; grid_size only bounds the
        # Position/Duration vocabulary (see converter._BaseREMI).
        self.quarter_per_position = 0.25

        # Token type constants (matching REMITokenizer)
        self.BAR = '<Bar>'
        self.POSITION = '<Position'
        self.PROGRAM = '<Program'
        self.NOTE_ON = '<Note_ON'
        self.VELOCITY = '<Velocity'
        self.DURATION = '<Duration'
        self.TEMPO = '<Tempo'
        self.TIMESIG = '<TimeSig'
        self.KEY = '<Tonic'  # v0.3.0: Key→Tonic
        # v0.3.0: ANTICIPATE removed — replaced by SSF LocalField
        self.BEAT = '<Beat'
        self.BASS = '<Bass'
        self.GRACE_NOTE = '<GraceNote'
        self.VOICE = '<Voice'
        self.REST = '<Rest>'
        self.PEDAL = '<Pedal'
        self.BOS = '<BOS>'
        self.EOS = '<EOS>'

    def convert(self, file_path: str, collect_metadata: bool = False
                ) -> Tuple[List[int], dict]:
        """Parse MIDI file and convert to REMI token IDs.

        Returns:
            (token_ids, metadata)
        """
        if not os.path.exists(file_path):
            logger.error(f"File not found: {file_path}")
            return [], {}

        try:
            mid = mido.MidiFile(file_path)
        except Exception as e:
            logger.error(f"Failed to parse MIDI {file_path}: {e}")
            return [], {}

        events = self._mid_to_events(mid)
        if not events:
            return [], {}

        full_events = [(self.BOS, None)] + events + [(self.EOS, None)]

        # Tokenize events
        # We need the REMITokenizer for this, so import here
        from .tokenizer import REMITokenizer
        tokenizer = REMITokenizer(self.grid_size, self.velocity_levels)
        token_ids = tokenizer.tokenize(full_events)

        if collect_metadata:
            metadata = {
                'grid_size': self.grid_size,
                'velocity_levels': self.velocity_levels,
                'num_events': len(events) - 2,  # minus BOS/EOS
                'num_measures': sum(1 for e in events if e[0] == self.BAR),
                'num_notes': sum(1 for e in events if e[0] == self.NOTE_ON),
                'source_format': 'midi_fast',
            }
            return token_ids, metadata
        return token_ids

    def _mid_to_events(self, mid: mido.MidiFile) -> List[Tuple[str, Optional[Any]]]:
        """Convert mido MidiFile → REMI event list."""
        ticks_per_beat = mid.ticks_per_beat
        if ticks_per_beat <= 0:
            return []

        # ── 1. Merge all tracks into a single event stream ──────────
        # Collect (absolute_tick, channel, track_idx, msg) events
        raw_events: List[Tuple[int, int, int, mido.Message]] = []
        for track_idx, track in enumerate(mid.tracks):
            abs_tick = 0
            for msg in track:
                abs_tick += msg.time
                if msg.type == 'note_on' or msg.type == 'note_off':
                    raw_events.append((abs_tick, msg.channel if hasattr(msg, 'channel') else 0,
                                       track_idx, msg))
                elif msg.type in ('program_change',):
                    raw_events.append((abs_tick, msg.channel if hasattr(msg, 'channel') else 0,
                                       track_idx, msg))
                elif msg.type == 'set_tempo':
                    raw_events.append((abs_tick, 0, track_idx, msg))
                elif msg.type == 'time_signature':
                    raw_events.append((abs_tick, 0, track_idx, msg))
                elif msg.type == 'key_signature':
                    raw_events.append((abs_tick, 0, track_idx, msg))
                elif msg.type == 'control_change' and hasattr(msg, 'control') and msg.control == 64:
                    raw_events.append((abs_tick, msg.channel if hasattr(msg, 'channel') else 0,
                                       track_idx, msg))

        if not raw_events:
            return []

        # Sort by tick, then channel, then track
        raw_events.sort(key=lambda x: (x[0], x[1], x[2]))

        # ── 2. Build tempo + time signature maps ────────────────────
        # Default tempo: 500000 μs/beat = 120 BPM
        tempo_map: List[Tuple[int, float]] = [(0, 500000.0)]
        time_sig_map: List[Tuple[int, int, int]] = []  # (tick, numerator, denominator)
        key_sig_map: List[Tuple[int, int, bool]] = []  # (tick, sharps_flats, minor)
        program_map: Dict[int, int] = {}  # channel → program
        pedal_events: List[Tuple[int, bool]] = []  # (tick, is_down)

        for tick, channel, track_idx, msg in raw_events:
            if msg.type == 'set_tempo':
                tempo_map.append((tick, msg.tempo))
            elif msg.type == 'time_signature':
                time_sig_map.append((tick, msg.numerator, msg.denominator))
            elif msg.type == 'key_signature':
                # mido key_signature natively provides key names as strings (e.g. 'C', 'Am')
                key_str = msg.key
                minor = key_str.endswith('m')
                key_sig_map.append((tick, key_str, minor))
            elif msg.type == 'program_change':
                program_map[channel] = msg.program
            elif msg.type == 'control_change' and msg.control == 64:
                pedal_events.append((tick, msg.value >= 64))

        # Sort tempo/time_sig/key maps by tick
        tempo_map.sort(key=lambda x: x[0])
        time_sig_map.sort(key=lambda x: x[0])
        key_sig_map.sort(key=lambda x: x[0])

        # ── 3. Build tick → time (quarter note) conversion ──────────
        # Using tempo map to compute cumulative time
        def _tick_to_quarter(tick: int) -> float:
            """Convert absolute tick to quarter note position.

            At 4/4 time, 1 beat = 1 quarter note.
            quarter_notes = ticks / ticks_per_beat
            Tempo doesn't affect quarter note position (it affects absolute time).
            """
            return tick / ticks_per_beat

        # ── 4. Convert to quarter note positions and build notes ────
        # Track note_on/note_off pairs
        pending_notes: Dict[Tuple[int, int, int], Tuple[int, int, float]] = {}
        # (channel, pitch, track) → (tick_on, velocity, start_quarter)
        notes: List[Tuple[float, int, int, int, int, float]] = []
        # (start_quarter, channel, pitch, velocity, duration_quarter, track)

        meta_at_beat: Dict[int, List[Tuple[str, Any]]] = {}  # quarter position → meta events
        programs_used: Dict[int, int] = {}  # channel → program
        key_signatures: Dict[float, str] = {}

        for tick, channel, track_idx, msg in raw_events:
            qn = _tick_to_quarter(tick)

            if msg.type == 'note_on' and msg.velocity > 0:
                key = (channel, msg.note, track_idx)
                pending_notes[key] = (tick, msg.velocity, qn)
                programs_used[channel] = programs_used.get(channel, 0)

            elif msg.type == 'note_off' or (msg.type == 'note_on' and msg.velocity == 0):
                key = (channel, msg.note, track_idx)
                if key in pending_notes:
                    tick_on, vel, start_qn = pending_notes.pop(key)
                    dur_qn = qn - start_qn
                    if dur_qn > 0:
                        notes.append((start_qn, channel, msg.note, vel, dur_qn, track_idx))

        # Handle remaining hanging notes (use a default duration)
        for key, (tick_on, vel, start_qn) in pending_notes.items():
            channel, pitch, track_idx = key
            dur_qn = 0.25  # default: 1/16 note
            notes.append((start_qn, channel, pitch, vel, dur_qn, track_idx))

        if not notes:
            return []

        notes.sort(key=lambda x: x[0])

        # ── 5. Build measure boundaries ────────────────────────────
        # (start_quarter, quarter_notes_per_bar)。
        #
        # W2.2: 旧实现先塞一条 `(0, 4.0)` 的默认拍号，再把文件里真实的
        # time_sig_map 追加进去并排序。3/4 的 MIDI 文件在 tick 0 有
        # `<TimeSig 3/4>` 时，列表变成 [(0, 4.0), (0.0, 3.0)] —— 第 0 小节
        # 按 4/4 算（4.0 拍），直到 bar_end 才切换到 3/4，于是整首曲子的
        # 小节边界、position、时值全部错位。
        #
        # 现在只从真实拍号构建，并保证 tick 0 处一定有一条（没有拍号事件时
        # 才回落到 4/4）。
        beats_per_bar: List[Tuple[float, float]] = []
        for tick, num, den in time_sig_map:
            beats_per_bar.append((_tick_to_quarter(tick), 4.0 * num / den))
        beats_per_bar.sort(key=lambda x: x[0])
        # 同一 tick 上重复的拍号只留最后一条（后出现的生效）
        _deduped: List[Tuple[float, float]] = []
        for start_qn, qn_per_bar in beats_per_bar:
            if _deduped and abs(_deduped[-1][0] - start_qn) < 1e-9:
                _deduped[-1] = (start_qn, qn_per_bar)
            else:
                _deduped.append((start_qn, qn_per_bar))
        beats_per_bar = _deduped
        if not beats_per_bar or beats_per_bar[0][0] > 1e-9:
            # tick 0 之前没有拍号事件 → 默认 4/4（与 MIDI 惯例一致）
            beats_per_bar.insert(0, (0.0, 4.0))

        def _get_measure(qn: float) -> Tuple[int, float]:
            """Get (measure_number, position_in_measure_in_quarter_notes) for a quarter note time."""
            total_qn = 0.0
            meas = 0
            bb_idx = 0
            cur_qn_per_bar = beats_per_bar[0][1]
            eps = 1e-9

            while True:
                bar_end = total_qn + cur_qn_per_bar
                if qn < bar_end - eps:
                    return meas, max(0.0, qn - total_qn)
                if qn <= bar_end + eps:
                    # qn at bar boundary → next measure, pos 0
                    for next_idx in range(bb_idx + 1, len(beats_per_bar)):
                        if abs(beats_per_bar[next_idx][0] - bar_end) < 0.01 or beats_per_bar[next_idx][0] <= bar_end + 1e-6:
                            cur_qn_per_bar = beats_per_bar[next_idx][1]
                            bb_idx = next_idx
                            break
                    return meas + 1, 0.0
                meas += 1
                total_qn = bar_end
                for next_idx in range(bb_idx + 1, len(beats_per_bar)):
                    if abs(beats_per_bar[next_idx][0] - bar_end) < 0.01 or beats_per_bar[next_idx][0] <= bar_end:
                        cur_qn_per_bar = beats_per_bar[next_idx][1]
                        bb_idx = next_idx
                        break

        # Get tempo and time sig at a quarter note time
        def _get_tempo_bpm(qn: float) -> Optional[int]:
            bpm = None
            for tempo_tick, tempo_us in reversed(tempo_map):
                tempo_qn = _tick_to_quarter(tempo_tick)
                if tempo_qn <= qn:
                    bpm = int(round(60000000.0 / tempo_us))
                    break
            if bpm is None:
                bpm = 120
            bpm = max(30, min(240, bpm))
            return (bpm // 10) * 10

        def _get_time_sig(qn: float) -> Optional[Tuple[int, int]]:
            ts = None
            for ts_tick, num, den in reversed(time_sig_map):
                ts_qn = _tick_to_quarter(ts_tick)
                if ts_qn <= qn:
                    ts = (num, den)
                    break
            return ts

        def _get_key_name(qn: float) -> Optional[str]:
            key = None
            for ks_tick, ks_str, minor in reversed(key_sig_map):
                ks_qn = _tick_to_quarter(ks_tick)
                if ks_qn <= qn:
                    key = ks_str
                    break
            return key

        # ── 6. Group notes into measures ────────────────────────────────
        program_counts: Dict[int, int] = {}
        channel_program_map: Dict[int, Tuple[int, int]] = {}

        used_channels = set(ch for _, ch, _, _, _, _ in notes)
        for ch in used_channels:
            prog = program_map.get(ch, 0)
            if ch == _DRUM_CHANNEL or prog >= 112:  # Drum channel / drum programs
                continue
            sub_cnt = program_counts.get(prog, 0)
            sub = sub_cnt if sub_cnt < 4 else 0
            channel_program_map[ch] = (prog, sub)
            program_counts[prog] = sub_cnt + 1

        if not channel_program_map:
            return []

        first_qn = notes[0][0]
        master_ts = _get_time_sig(first_qn) or (4, 4)
        master_num, master_den = master_ts
        first_key = _get_key_name(first_qn)
        if first_key is None:
            global _NO_KEY_WARNED
            if not _NO_KEY_WARNED:
                logger.info("MIDI 无调号信息，默认 C 大调")
                _NO_KEY_WARNED = True

        measure_notes: Dict[int, List] = {}
        measure_tempos: Dict[int, int] = {}
        measure_ts: Dict[int, Tuple[int, int]] = {}

        for start_qn, channel, pitch, vel, dur_qn, track_idx in notes:
            meas, pos_qn = _get_measure(start_qn)
            if meas not in measure_notes:
                measure_notes[meas] = []
                bpm = _get_tempo_bpm(start_qn)
                if bpm:
                    measure_tempos[meas] = bpm
                ts_info = _get_time_sig(start_qn)
                if ts_info:
                    measure_ts[meas] = ts_info

            pos = min(self.grid_size - 1,
                      int(round(pos_qn / self.quarter_per_position)))
            vel_level = min(self.velocity_levels - 1,
                            vel // (128 // self.velocity_levels))
            dur_positions = max(1, min(self.grid_size,
                                       int(round(dur_qn / self.quarter_per_position))))

            GRACE_DURATION_THRESHOLD_QN = 0.25 * self.quarter_per_position
            is_grace = dur_qn < GRACE_DURATION_THRESHOLD_QN

            if channel in channel_program_map:
                prog, sub = channel_program_map[channel]
                measure_notes[meas].append((pos, prog, sub, pitch, vel_level, dur_positions, is_grace))

        # ── 7. Precompute measure start quarter positions ────────────────
        all_measures = sorted(set(list(measure_notes.keys()) +
                                  list(measure_tempos.keys()) +
                                  list(measure_ts.keys())))
        if not all_measures:
            return []

        def _build_measure_starts(max_measure: int) -> List[float]:
            starts = [0.0]
            cur_bar_len = beats_per_bar[0][1]
            bb_idx = 0
            for m in range(max_measure):
                next_start = starts[-1] + cur_bar_len
                for next_idx in range(bb_idx + 1, len(beats_per_bar)):
                    ts_qn = beats_per_bar[next_idx][0]
                    if abs(ts_qn - next_start) < 0.01 or ts_qn <= next_start + 0.001:
                        cur_bar_len = beats_per_bar[next_idx][1]
                        bb_idx = next_idx
                        break
                starts.append(next_start)
            return starts

        measure_starts = _build_measure_starts(all_measures[-1])

        # ── 8. Precompute beat positions per measure ────────────────────
        measure_beats: Dict[int, List[Tuple[int, int]]] = {}
        for m in all_measures:
            ts = _get_time_sig(measure_starts[m])
            if ts:
                num, den = ts
            else:
                num, den = master_num, master_den
            beat_interval_qn = 4.0 / den
            beat_spacing = max(1, int(round(beat_interval_qn / self.quarter_per_position)))
            beats = []
            for beat_num in range(num):
                bp = beat_num * beat_spacing
                if bp < self.grid_size and beat_num < 16:
                    beats.append((bp, beat_num + 1))
            measure_beats[m] = beats

        # ── 9. Pre-scan bass notes ──────────────────────────────────────
        pos_bass: Dict[Tuple[int, int], int] = {}
        for m, notes_in_m in measure_notes.items():
            for pos, prog, sub, pitch, vel_level, dur_pos, *_ in notes_in_m:
                key = (m, pos)
                if key not in pos_bass or pitch < pos_bass[key]:
                    pos_bass[key] = pitch

        # ── 10. Convert pedal events to (measure, pos) ──────────────────
        pedal_at_pos: Dict[Tuple[int, int], List[str]] = {}
        for tick, is_down in pedal_events:
            qn = _tick_to_quarter(tick)
            meas, pos_qn = _get_measure(qn)
            pos = min(self.grid_size - 1, int(round(pos_qn / self.quarter_per_position)))
            action = 'start' if is_down else 'end'
            pedal_at_pos.setdefault((meas, pos), []).append(action)

        # Also include pedal measures in all_measures
        if pedal_at_pos:
            for m, _ in pedal_at_pos:
                if m not in all_measures:
                    all_measures.append(m)
            all_measures.sort()
        if all_measures[-1] > len(measure_starts) - 1:
            measure_starts = _build_measure_starts(all_measures[-1])

        # ── 11. Build event sequence ────────────────────────────────────
        events: List[Tuple[str, Optional[Any]]] = []
        initial_key = first_key or 'C'
        last_key_name: Optional[str] = None
        # v0.4.5-fix8 (P2-02): 跨小节槽位追踪表 —— 记录上一小节每个槽位的
        # 最后音高与平均音高，供 `_voice_split_piano_notes` 接续槽号。
        voice_state: dict = {}

        for m in all_measures:
            key_at_m = _get_key_name(measure_starts[m])

            # v0.3.0: ANTICIPATE removed — SSF LocalField handles key changes

            events.append((self.BAR, None))

            # ── 每小节起始注入继承的上下文 ──────────────────────
            # 调号（每小节必发，确保采样窗口能命中调性信息）
            if m == 0:
                current_key = initial_key
            elif key_at_m:
                current_key = key_at_m
            else:
                current_key = last_key_name or initial_key
            # v0.3.0: extract tonic from key name (Dm→D, Bb→Bb)
            tonic_name = current_key[:-1] if current_key.endswith('m') else current_key
            events.append((self.KEY, tonic_name))
            last_key_name = current_key  # keep full key for next-iteration comparison

            # 拍号（每小节必发）
            ts = measure_ts.get(m) or _get_time_sig(measure_starts[m])
            if ts:
                ts_str = f'{ts[0]}/{ts[1]}'
                if ts_str in REMI_TIME_SIGS:
                    events.append((self.TIMESIG, ts_str))
            else:
                events.append((self.TIMESIG, '4/4'))

            # 速度（每小节必发）
            bpm = measure_tempos.get(m) or _get_tempo_bpm(measure_starts[m]) or 120
            events.append((self.TEMPO, bpm))
            # ─────────────────────────────────────────────────────

            notes_in_m = measure_notes.get(m, [])
            beats_in_m = measure_beats.get(m, [])

            # Group notes by position
            pos_notes: Dict[int, List] = {}
            for pos, prog, sub, pitch, vel_level, dur_pos, is_grace in notes_in_m:
                if pos not in pos_notes:
                    pos_notes[pos] = []
                pos_notes[pos].append((prog, sub, pitch, vel_level, dur_pos, is_grace))

            for pos in pos_notes:
                pos_notes[pos].sort(key=lambda x: (x[0], x[1]))

            # ── v0.4.5: 按声部线装配（启发式，MIDI 无原谱 <voice>）──
            # 同一 (prog, sub) 内同一 onset 同时值的音算一个和弦 = 一条线，
            # 线按最近空闲复用；空槽不产生 token。
            pos_notes = self._voice_split_piano_notes(pos_notes, voice_state)
            # ───────────────────────────────────────────────────────

            all_positions = sorted(set(list(pos_notes.keys()) +
                                       [b[0] for b in beats_in_m]))

            cur_prog = -1
            # Force explicit Voice declaration on the first note/rest event
            # of each measure; default Voice 0 must not be implicit.
            cur_sub = -1

            for pos in all_positions:
                events.append((self.POSITION, pos))

                # Beat token
                for bp, beat_num in beats_in_m:
                    if bp == pos:
                        events.append((self.BEAT, beat_num))
                        break

                # Rest token: beat position with no notes from any channel
                if not pos_notes.get(pos):
                    if cur_prog != 0:
                        events.append((self.PROGRAM, '0'))
                        cur_prog = 0
                    if cur_sub != 0:
                        events.append((self.VOICE, '0'))
                        cur_sub = 0
                    events.append((self.REST, None))
                    events.append((self.DURATION, 1))

                # Sustained pedal events at this position
                for action in pedal_at_pos.get((m, pos), []):
                    events.append((self.PEDAL, action))

                # Bass token
                bass_pc = pos_bass.get((m, pos))
                if bass_pc is not None:
                    events.append((self.BASS, bass_pc % 12))

                # Notes at this position
                for prog, sub, pitch, vel_level, dur_pos, is_grace in pos_notes.get(pos, []):
                    # v0.3.4: Program 和 Voice 分开发射，delta 编码（只在变化时发射）
                    if prog != cur_prog:
                        events.append((self.PROGRAM, str(prog)))
                        cur_prog = prog
                    if sub != cur_sub:
                        events.append((self.VOICE, str(sub)))
                        cur_sub = sub

                    key_name = last_key_name or initial_key
                    tonic_name = key_name[:-1] if key_name.endswith('m') else key_name
                    tonic = key_name_to_tonic_midi(tonic_name)
                    interval = max(-60, min(60, pitch - tonic))

                    if is_grace:
                        events.append((self.GRACE_NOTE, 'grace'))
                        events.append((self.NOTE_ON, interval))
                        events.append((self.VELOCITY, vel_level))
                        events.append((self.DURATION, 1))  # grace note fixed 1 grid
                    else:
                        events.append((self.NOTE_ON, interval))
                        events.append((self.VELOCITY, vel_level))
                        events.append((self.DURATION, dur_pos))

        return events

    @staticmethod
    def _voice_split_piano_notes(pos_notes: dict, voice_state: dict | None = None) -> dict:
        """v0.4.5: 声部线装配 —— 与 converter.py `_split_to_four_voices` 语义一致。

        fast_converter 只看得到 MIDI（没有原谱 `<voice>` 标签），所以走与
        converter 相同的启发式：同一 (prog, sub) 内，同一 onset 上**时值相同**
        的一组音算一个和弦 → 同一条线；线按「最近空闲」复用，没有空闲才开新线。

        v0.4.5-fix8 (P2-02): **跨小节槽位连续性**。
        旧实现每小节独立按「平均音高降序」重新编号槽位 —— 一旦两小节间声部
        音域交叉（两条线相互越过），槽号就会互换，同一条旋律线在不同小节被
        写成不同 Voice ID。现在传入 `voice_state`（跨小节累积的槽位追踪表），
        用「上一小节该槽的最后音高 + 平均音高」做匹配代价，把本小节的线接续
        到上一小节的槽位；新出现的线分空闲槽，消失的线槽位释放供后续复用。

        `voice_state` 为 None（或空）时行为与旧实现完全一致（首小节按音高排序），
        因此现有单小节语义不变。

        线数 > MAX_VOICE_SLOTS 时按音符数保留前 N 条，其余并入平均音高最近的槽。
        """
        max_slots = len(REMITokenizer.VOICE_NAMES)

        # 1. 结构化：每个音符一个记录 (gid, prog, sub, pitch, pos, dur)
        recs: list = []
        for pos in sorted(pos_notes):
            for (prog, sub, pitch, vl, dur, gr) in pos_notes[pos]:
                recs.append((len(recs), prog, sub, pitch, pos, dur))

        # 2. 启发式线条（按 (prog, sub) 分 part）
        from collections import defaultdict
        by_part: dict = defaultdict(list)
        for r in recs:
            by_part[(r[1], r[2])].append(r)

        line_of: dict = {}
        for (prog, sub), items in by_part.items():
            onsets: dict = defaultdict(list)
            for r in items:
                onsets[(r[4], r[5])].append(r)
            lines: list = []          # [next_free_pos, avg_pitch]
            for (on, dur) in sorted(onsets):
                chord = onsets[(on, dur)]
                avg = sum(c[3] for c in chord) / len(chord)
                free = [i for i, L in enumerate(lines) if L[0] <= on]
                if free:
                    li = min(free, key=lambda i: abs(lines[i][1] - avg))
                else:
                    li = len(lines)
                    lines.append([None, avg])
                lines[li][0] = on + max(1, dur)
                lines[li][1] = avg
                for c in chord:
                    line_of[c[0]] = (prog, sub, li)

        if not line_of:
            # 没有音符：保持原样（只重排 (prog, sub)）
            return {pos: sorted(notes, key=lambda x: (x[0], x[1]))
                    for pos, notes in pos_notes.items()}

        # 3. 线 → 槽位
        pitches_by_line: dict = defaultdict(list)
        last_pitch_of: dict = {}
        for gid, key in line_of.items():
            pitches_by_line[key].append(recs[gid][3])
        # 每条线取「最后一个音符」的音高（gid 随 pos 递增 → 顺序即时间序）
        for gid in sorted(line_of):
            key = line_of[gid]
            last_pitch_of[key] = recs[gid][3]

        stat = {k: (len(v), sum(v) / len(v)) for k, v in pitches_by_line.items()}
        ordered = sorted(stat, key=lambda k: (-stat[k][1], -stat[k][0]))

        slot_of: dict = {}
        prev_tracks = []
        if voice_state:
            prev_tracks = list(voice_state.get('tracks', []))

        if prev_tracks and stat:
            # ── 跨小节匹配：按「上一小节该槽的最后音高」接续 ──
            # 代价 = |本线平均音高 - 上一槽最后音高|，再加一点平均音高的
            # 权重，避免长线条的均值漂移把槽号带偏。
            # 同一条上一槽只匹配一次（消耗式），保证一对一的稳定接续。
            used_slots: set = set()
            # 参与匹配的上一槽按 part 分组，避免跨乐器抢槽
            prev_by_part: dict = defaultdict(list)
            for tr in prev_tracks:
                prev_by_part[(tr['prog'], tr['sub'])].append(tr)

            # v0.4.5-fix8: **按代价全局排序**再做一对一指派，而不是按音高顺序
            # 贪心。按音高贪心会让高音线先挑走槽位，把原本属于低音线的槽
            # 占掉（实测新增一条线时旧线槽位被挤走）。
            # 代价 = |本线平均音高 - 上一槽最后音高| + 0.5×|本线 - 上一槽均值|
            pairs = []
            for key in ordered:
                prog, sub, _li = key
                for tr in prev_by_part.get((prog, sub), []):
                    cost = (abs(stat[key][1] - tr['last_pitch'])
                            + 0.5 * abs(stat[key][1] - tr['avg_pitch']))
                    pairs.append((cost, key, tr['slot']))
            pairs.sort(key=lambda x: (x[0], x[1]))
            matched_line: set = set()
            for cost, key, slot in pairs:
                if key in matched_line or slot in used_slots:
                    continue
                slot_of[key] = slot
                used_slots.add(slot)
                matched_line.add(key)

            unmatched = [k for k in ordered if k not in slot_of]

            # 新出现的线：分配尚未占用的最小槽号（全局不冲突）
            free_slots = [i for i in range(max_slots) if i not in used_slots]
            for key in unmatched:
                if free_slots:
                    slot_of[key] = free_slots.pop(0)
                else:
                    # 没有空闲槽：并入当前已分配中音高最近的槽
                    if slot_of:
                        nearest = min(
                            slot_of,
                            key=lambda kk: abs(stat.get(kk, (0, 0.0))[1]
                                               - stat[key][1]))
                        slot_of[key] = slot_of[nearest]
                    else:
                        slot_of[key] = 0
        else:
            # 首小节（或没有历史）：沿用旧行为 —— 按平均音高降序编号
            if len(ordered) > max_slots:
                keep = sorted(ordered, key=lambda k: -stat[k][0])[:max_slots]
                keep_by_pitch = sorted(keep, key=lambda k: -stat[k][1])
                slot_of = {k: i for i, k in enumerate(keep_by_pitch)}
                for k in ordered:
                    if k in slot_of:
                        continue
                    target = min(keep_by_pitch,
                                 key=lambda kk: abs(stat[kk][1] - stat[k][1]))
                    slot_of[k] = slot_of[target]
            else:
                slot_of = {k: i for i, k in enumerate(ordered)}

        # 4. 回写 pos_notes（保持每个 pos 内按 (prog, slot) 排序）
        slot_by_rec = {gid: slot_of[key] for gid, key in line_of.items()}
        out: dict = {}
        idx = 0
        for pos in sorted(pos_notes):
            new_notes = []
            for (prog, sub, pitch, vl, dur, gr) in pos_notes[pos]:
                v = slot_by_rec.get(idx, 0)
                new_notes.append((prog, v, pitch, vl, dur, gr))
                idx += 1
            new_notes.sort(key=lambda x: (x[0], x[1]))
            out[pos] = new_notes

        # 5. 更新跨小节状态：记录每个已用槽位的最后音高与平均音高
        if voice_state is not None:
            tracks = []
            for key, slot in slot_of.items():
                prog, sub, _li = key
                tracks.append({
                    'prog': prog, 'sub': sub, 'slot': slot,
                    'last_pitch': last_pitch_of[key],
                    'avg_pitch': stat[key][1],
                })
            voice_state['tracks'] = tracks
        return out


# ── Fast file processing helper ──────────────────────────────

@dataclass
class FastMusicMetadata:
    """Minimal metadata for fast MIDI processing."""
    file_id: str
    file_path: str
    composer: str
    title: str
    genre: str
    duration_seconds: float
    num_measures: int
    num_notes: int
    num_tokens: int
    time_signature: str
    key_signature: str
    tempo: Optional[float]
    instruments: List[str]
    has_chords: bool
    has_polyphony: bool
    processing_time: float
    hash_md5: str


# W5.3: 去掉 `.hash` sidecar。
#
# 旧实现把 md5 写到源文件旁边的 `<file>.hash`，只要 sidecar 在就不再重算：
#   * 文件被替换/改写后仍返回**旧哈希** —— 去重与 file_id 全部跟着错
#     （内容变了、id 没变）；
#   * 它往**只读的原始语料目录**里写文件。
# 现在一律现算。不做进程内缓存：按 (path, size, mtime_ns) 缓存在
# mtime 粒度粗的文件系统上同样会返回旧值（实测 /tmp 上同尺寸改写后
# mtime_ns 不变），正确性优先于省这几次读盘。
def compute_file_hash(file_path: str) -> str:
    """Compute MD5 hash of a file, derived purely from its content."""
    return _compute_file_hash_raw(file_path)


def _compute_file_hash_raw(file_path: str) -> str:
    """Compute MD5 hash from file content (no sidecar, always reads file)."""
    h = hashlib.md5()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(4096), b""):
            h.update(chunk)
    return h.hexdigest()


def generate_file_id(file_path: str) -> str:
    """内容派生的 file_id（W5.3）。

    旧实现拼了 `uuid.uuid4().hex[:8]`：同一个文件每次转换都得到**不同
    file_id**，于是
      * 重跑预处理 → 旧 token 文件留在盘上，同一首曲子出现两份；
      * 去重（`curate_corpus`）只能靠源路径映射间接绕开；
      * 训练日志里的 file_id 无法回溯到某次确定的语料快照。
    file_id 现在完全由「文件名 + 内容哈希」决定：同一内容 → 同一 id。
    """
    stem = Path(file_path).stem
    # Truncate stem to avoid excessively long filenames
    if len(stem) > 60:
        stem = stem[:60]
    h = compute_file_hash(file_path)[:8]
    return f"{stem}_{h}"


# W5.2: 转换错误清单。
#
# 旧实现 `process_midi_file_fast` 里每个 `except Exception: return None`
# 都把异常吞成「返回 None」，而调用方把 None 一律记成 `quality_skip`。
# 于是：
#   * 真正的解析错误（mido 抛异常、tokenizer 崩）被当成「质量不合格」，
#     统计上看是正常过滤，实际是失败；
#   * 没有任何异常类型/计数，无法发现「某个批次全挂了」。
# 现在所有异常都进 `_CONVERSION_ERRORS`（类型 → 次数）与 `_LAST_REASON`
# （路径 → 原因），调用方据此区分 quality_skip / error 并汇总报告。
_CONVERSION_ERRORS: dict[str, int] = {}
_LAST_REASON: dict[str, str] = {}


def record_conversion_error(file_path: str, reason: str) -> None:
    """记录一次转换失败（类型 + 每个文件的最后原因）。"""
    _CONVERSION_ERRORS[reason] = _CONVERSION_ERRORS.get(reason, 0) + 1
    _LAST_REASON[file_path] = reason


def conversion_error_report() -> dict:
    """当前进程内的转换错误汇总（供预处理脚本写 per-file 报告）。"""
    return {
        'counts': dict(sorted(_CONVERSION_ERRORS.items())),
        'files': dict(_LAST_REASON),
        'total': sum(_CONVERSION_ERRORS.values()),
    }


def reset_conversion_errors() -> None:
    _CONVERSION_ERRORS.clear()
    _LAST_REASON.clear()


def last_conversion_reason(file_path: str) -> str | None:
    return _LAST_REASON.get(file_path)


def _conversion_failure(file_path: str, reason: str) -> None:
    record_conversion_error(file_path, reason)
    logger.debug('MIDI 转换失败 %s: %s', file_path, reason)


def process_midi_file_fast(file_path: str, output_dir: str,
                           grid_size: int = 32, velocity_levels: int = 8,
                           min_notes: int = 10, max_notes: int = 50000,
                           min_tokens: int = 50, max_tokens: int = 16384,
                           min_size_kb: int = 1, max_size_mb: int = 50) -> Optional[Dict]:
    """Fast single MIDI file processing.

    Returns result dict or None if file fails checks.
    W5.2: 失败时通过 `last_conversion_reason(file_path)` 给出原因，
    异常类型同时计入 `conversion_error_report()`。
    """
    # Quick size check (avoid parsing tiny/huge files)
    try:
        fsize = os.path.getsize(file_path) / 1024
    except OSError as e:
        _conversion_failure(file_path, f'io_error: {type(e).__name__}')
        return None
    if fsize < min_size_kb or fsize > max_size_mb * 1024:
        _conversion_failure(file_path, 'quality_skip:size')
        return None

    t0 = time.time()

    # Parse with mido
    try:
        mid = mido.MidiFile(file_path)
    except Exception as e:  # noqa: BLE001
        _conversion_failure(file_path, f'parse_error: {type(e).__name__}')
        return None

    # Quick note count check (fast scan without full conversion)
    note_on_count = 0
    ticks_per_beat = mid.ticks_per_beat
    has_tempo = False
    total_ticks = 0
    program_set = set()
    drum_ch = False

    for track in mid.tracks:
        for msg in track:
            total_ticks += msg.time
            if msg.type == 'note_on' and msg.velocity > 0:
                note_on_count += 1
            if msg.type == 'set_tempo':
                has_tempo = True
            if msg.type == 'program_change':
                program_set.add(msg.program)
            if hasattr(msg, 'channel') and msg.channel == 9:
                drum_ch = True

    if note_on_count < min_notes or note_on_count > max_notes:
        _conversion_failure(file_path, 'quality_skip:note_count')
        return None

    # Convert
    converter = FastMIDIToREMI(grid_size, velocity_levels)
    try:
        token_ids, metadata = converter.convert(file_path, collect_metadata=True)
    except Exception as e:  # noqa: BLE001
        _conversion_failure(file_path, f'convert_error: {type(e).__name__}')
        return None

    if not token_ids or len(token_ids) < min_tokens + 2 or len(token_ids) > max_tokens:
        _conversion_failure(file_path, 'quality_skip:token_count')
        return None

    # Generate file paths
    fid = generate_file_id(file_path)
    token_path = os.path.join(output_dir, "tokens_v0.3.4", f"{fid}.tokens")
    meta_path = os.path.join(output_dir, "metadata_v0.3.4", f"{fid}.meta.json")
    os.makedirs(os.path.dirname(token_path), exist_ok=True)
    os.makedirs(os.path.dirname(meta_path), exist_ok=True)

    # Duration estimate
    dur_seconds = total_ticks / (ticks_per_beat * (120.0 / 60)) if ticks_per_beat > 0 else 0

    meta = {
        'file_id': fid,
        'file_path': file_path,
        'num_tokens': len(token_ids),
        'num_notes': note_on_count,
        'num_measures': metadata.get('num_measures', 0),
        'duration_seconds': dur_seconds,
        'processing_time': time.time() - t0,
        'hash_md5': compute_file_hash(file_path),
        'has_tempo': has_tempo,
        'has_drum': drum_ch,
        'programs': list(program_set),
    }

    # Write token file
    write_token_file(token_path, token_ids)

    # Write metadata
    with open(meta_path, 'w', encoding='utf-8') as f:
        json.dump(meta, f, indent=2)

    return {
        'file_id': fid,
        'original_path': file_path,
        'token_path': token_path,
        'metadata_path': meta_path,
        'num_tokens': len(token_ids),
    }

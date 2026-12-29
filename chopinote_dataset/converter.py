"""
MusicXML / PDMX → REMI 序列转换器
将乐谱解析、按 grid 对齐、转换为 REMI token 序列
"""
import os
import re
import json
from typing import List, Tuple, Optional, Dict, Any, Union
from collections import defaultdict
import logging

from music21 import (
    converter, stream, note, chord, clef, meter,
    dynamics, tempo, bar, expressions, spanner, repeat,
    instrument,
)

from .tokenizer import REMITokenizer, tonic_name_to_midi


def _key_name_to_tonic(key_name: str | None) -> str | None:
    """从旧 Key 名提取主音名 (e.g. 'C'→'C', 'Am'→'A', 'F#m'→'F#').

    三个调用点的 key_name 都是 Optional[str]，没有 KeySignature 时为 None；
    直接 .endswith 会 AttributeError。返回 None 让 tonic_name_to_midi 走它
    自己的缺省分支（C），与「无调号信息」的语义一致。
    """
    if key_name is None:
        return None
    return key_name[:-1] if key_name.endswith('m') else key_name

logger = logging.getLogger(__name__)


def _locate_measure_pos(elem, part, quarter_per_position: float, grid_size: int,
                        measures: list | None = None):
    """Find (measure_idx, position) for a spanner anchor or marking.

    Anchor measures may belong to a different PartStaff (e.g. a slur read
    from staff 1 whose notes live on staff 2), so fall back to matching the
    measure number within the part being converted.

    v0.4.5-fix2: `measures` may be passed in as a precomputed
    `list(part.getElementsByClass('Measure'))`. Calling that inside this
    function made it O(n_measures) **per anchor**, and a spanner-heavy
    score (e.g. a string quartet with hundreds of slurs) is O(n^2) —
    one 0.56MB Schubert quartet did not finish in 7+ minutes.
    """
    if elem is None:
        return None
    ctx = elem.getContextByClass('Measure')
    if isinstance(ctx, list):
        ctx = ctx[0] if ctx else None
    if ctx is None:
        return None
    if measures is None:
        measures = list(part.getElementsByClass('Measure'))
    match_idx = None
    chosen = None
    for mi, m in enumerate(measures):
        if m is ctx:
            match_idx = mi
            chosen = m
            break
    if match_idx is None:
        num = getattr(ctx, 'number', None)
        if num is not None:
            for mi, m in enumerate(measures):
                if getattr(m, 'number', None) == num:
                    match_idx = mi
                    chosen = m
                    break
    if match_idx is None:
        return None
    measure_dur = chosen.duration.quarterLength
    if measure_dur <= 0:
        return None
    try:
        rel_offset = elem.getOffsetInHierarchy(ctx)
    except Exception:
        rel_offset = elem.offset
    positions_in_measure = max(1, int(measure_dur / quarter_per_position))
    pos = min(grid_size - 1, min(positions_in_measure - 1,
              int(round(rel_offset / quarter_per_position))))
    return (match_idx, pos)


def _collect_pedal_events(part, part_idx: int, quarter_per_position: float,
                          grid_size: int) -> list:
    """Emit pedal start/end events from PedalMark spanners.

    PedalMark is a spanner without a ``type`` attribute (it has ``pedalType``
    and ``pedalForm``); its down/up moments are the first and last spanned
    notes. A bare mark with no spanned elements only gives a start event.
    """
    events = []
    for p_mark in part.flatten().getElementsByClass(expressions.PedalMark):
        first = p_mark.getFirst()
        last = p_mark.getLast()
        if first is None and last is None:
            mp = _locate_measure_pos(p_mark, part, quarter_per_position, grid_size)
            if mp:
                events.append((mp[0], mp[1], part_idx,
                               REMITokenizer.PEDAL, 'start'))
            continue
        for anchor, ped_event in ((first, 'start'), (last, 'end')):
            if anchor is None:
                continue
            mp = _locate_measure_pos(anchor, part, quarter_per_position, grid_size)
            if mp:
                events.append((mp[0], mp[1], part_idx,
                               REMITokenizer.PEDAL, ped_event))
    return events


def _analyze_key_safe(score):
    """Analyze key on a note-only probe so the source score is not mutated.

    score.analyze('key') flattens the score, which rewrites spanner anchor
    offsets (a slur start at 0.5 becomes an absolute offset). The pitch-class
    content of the probe is identical, so the analysis result is unchanged.
    """
    probe = stream.Stream()
    for elem in score.recurse().notes:
        if isinstance(elem, chord.Chord):
            obj = chord.Chord([p.nameWithOctave for p in elem.pitches])
        elif isinstance(elem, note.Note):
            obj = note.Note(elem.pitch.nameWithOctave)
        else:
            continue
        obj.quarterLength = elem.quarterLength
        probe.append(obj)
    return probe.analyze('key')


def _key_changes_by_measure(score, block_size: int = 4) -> List[Tuple[int, str]]:
    """Key changes per measure, preferring explicit key-signature changes.

    v0.4.5-fix5: 旧实现把全曲按 4 小节切块、每块独立 `analyze('key')`，
    把**局部调性游移**当成了正式转调。实测巴赫 BWV856（全曲 F 大调，只有
    1 个调号）被判出 11 次转调、开头 4 小节还错判成 Dm；一首曲子平均
    6.5 个不同 Tonic。这既污染训练信号（`<Tonic>` 是模型的条件输入），
    也让「调性锁定」无从谈起。

    现在优先读**谱面显式写出的调号**（`KeySignature`）：乐谱真正换掉调号
    的那一小节才是转调点。只有全曲没有任何调号时才退回按块统计估计。
    第一个调号所在的块沿用全局主音（不把「第一块」也当成一次转调）。
    """
    if not score.parts:
        return []
    measures = list(score.parts[0].getElementsByClass('Measure'))
    if not measures:
        return []

    def _key_name_of(k_obj) -> str:
        return k_obj.tonic.name.replace('-', 'b') + (
            'm' if k_obj.mode == 'minor' else '')

    # ── 1. 显式调号变化 ────────────────────────────────────────
    from music21 import key as m21key
    explicit: List[Tuple[int, str]] = []
    _seen_idx: set[int] = set()
    for ks in score.recurse().getElementsByClass(m21key.KeySignature):
        ctx = ks.getContextByClass('Measure')
        num = getattr(ctx, 'number', None)
        if num is None:
            continue
        idx = max(0, int(num) - 1)
        if idx >= len(measures):
            continue
        # 每个 part 都会带一份调号 —— 同一小节只取一次，不要重复记录。
        if idx in _seen_idx:
            continue
        _seen_idx.add(idx)
        try:
            name = _key_name_of(ks.asKey())
        except Exception:  # noqa: BLE001
            continue
        if not explicit or name != explicit[-1][1]:
            explicit.append((idx, name))
    if explicit:
        # `_assemble_events` 的约定：`key_changes[0]` 是「全曲初始主音」锚点
        # （建 map 时被跳过），index >= 1 的才是真正的转调点。所以这里必须
        # 保证第 0 条是初始调：第一个显式调号不在第 0 小节时，补一条
        # (0, 初始调) 占位，让它在 map 里落到 index 1。
        if explicit[0][0] != 0:
            explicit = [(0, explicit[0][1])] + explicit
        return explicit

    # ── 2. 无任何调号 → 退回按块统计估计 ───────────────────────
    key_changes: List[Tuple[int, str]] = []
    for start in range(0, len(measures), block_size):
        end = min(start + block_size - 1, len(measures) - 1)
        probe = stream.Stream()
        for mi in range(start, end + 1):
            for elem in measures[mi].recurse().notes:
                if isinstance(elem, chord.Chord):
                    obj = chord.Chord([p.nameWithOctave for p in elem.pitches])
                elif isinstance(elem, note.Note):
                    obj = note.Note(elem.pitch.nameWithOctave)
                else:
                    continue
                obj.quarterLength = elem.quarterLength
                probe.append(obj)
        if not probe.notes:
            continue
        try:
            k_obj = probe.analyze('key')
        except Exception:  # noqa: BLE001
            continue
        if k_obj is None:
            continue
        seg_key = _key_name_of(k_obj)
        if not key_changes or seg_key != key_changes[-1][1]:
            key_changes.append((start, seg_key))
    # 第一个块（start=0）就是全曲主调的锚点，保留在 index 0 由
    # `_assemble_events` 跳过；不要删掉它，否则真正的转调点会挪到 index 0
    # 并被一起跳过。
    return key_changes


def _set_voice(merged: list, idx: int, voice: int):
    """更新 merged[idx] 的 sub 字段为声部槽号。"""
    item = merged[idx]
    merged[idx] = (item[0], item[1], item[2], voice, item[4], item[5], item[6])


def _measure_voice_map(measure) -> Dict[int, str]:
    """返回 {id(元素): 原谱 `<voice>` 标签}，覆盖该小节内所有 Voice。

    `measure.flatten()` 会把 Voice 层压平，之后
    `elem.getContextByClass(stream.Voice)` 只会拿到**最后一个** Voice
    （实测同一小节里 voice 1 的音符被误报成 voice 2），所以必须先在
    仍能访问 Voice 容器时建立 `id(elem) → voice.id` 映射，
    按对象身份查表（flatten 后的元素与 Voice 内是同一批对象）。

    voice 标签缺席（导入器把音符直接挂在 Measure 下）时回退到
    `getContextByClass`，再不行退回 '1'（单声部）—— 不能因为拿不到
    voice 就丢音符。
    """
    mapping: Dict[int, str] = {}
    for vc in measure.recurse().getElementsByClass(stream.Voice):
        vid = getattr(vc, 'id', None)
        vid = '1' if vid is None else str(vid)
        for e in vc.flatten():
            if isinstance(e, (note.Note, chord.Chord)):
                mapping[id(e)] = vid

    # v0.4.5-fix2: 有些小节 music21 根本没建 Voice 容器（实测 Bach BWV846
    # 第 19 小节、Schubert 四重奏 24325/24379 个音符都直接挂在 Measure 下）。
    # 那时只能问 `getContextByClass(stream.Voice)` —— 它会 `asTree` 重建整棵
    # stream 树，大谱上单次 ~33ms；对每个音符都调是 O(n^2)，一个 0.56MB 的
    # 四重奏 10 分钟都跑不完。
    #
    # 同一小节内这些音符共享同一个 voice（实测），所以按小节只探一次：
    # 取第一个未命中的音符问一次 context，结果套给本小节其余未命中音符。
    # 仍拿不到就退 '1'（单声部）。
    missing = [e for e in measure.flatten()
               if isinstance(e, (note.Note, chord.Chord)) and id(e) not in mapping]
    if missing:
        probed = None
        try:
            vc = missing[0].getContextByClass(stream.Voice)
            if vc is not None and getattr(vc, 'id', None) is not None:
                probed = str(vc.id)
        except Exception:  # noqa: BLE001
            probed = None
        if probed is not None:
            for e in missing:
                mapping[id(e)] = probed
    return mapping


def _staff_id_of(elem, part=None) -> str:
    """音符所属的谱表标识（v0.4.5-fix8 P2-01）。

    MusicXML 里同一个 Part 可以有多张谱表，且不同谱表可能**复用同一个
    `<voice>` 编号**（MusicXML 的 `<voice>` 只保证在单个 staff 内唯一）。
    只按 `(part_idx, voice_id)` 认声部线，会把两张谱表上的音符并成同一条线。

    取值顺序：
      1. 音符自身的 `staff` 属性（music21 解析 `<staff>` 标签时写入；
         并非所有文件都有）；
      2. `PartStaff` 的 id 后缀（music21 会把多谱表 Part 拆成
         `P1-Staff1` / `P1-Staff2` 这样的 PartStaff）；
      3. 缺省 `'1'` —— 单谱表文件的所有音符都落在同一张谱表上，行为不变。
    """
    st = getattr(elem, 'staff', None)
    if st is not None:
        return str(st)
    if part is not None:
        pid = str(getattr(part, 'id', '') or '')
        m = re.search(r'Staff(\d+)$', pid)
        if m:
            return m.group(1)
    return '1'


def _voice_line_id(elem, voice_map: Dict[int, str] | None = None,
                   part=None) -> str:
    """取音符所属的声部线标识 `f'{staff}:{voice}'`。

    MusicXML 的 `<voice>` 只在**单张谱表内**唯一：同一 Part 的两张谱表可以
    都用 `<voice>1</voice>`。因此声部线必须是 `(staff, voice)` 二元组 ——
    这正是 tokenizer 里「槽 = 原谱一条声部线 (part, staff, voice)」的定义。
    只取 `voice` 会把两张谱表的线并成一条。

    `voice_map` 由 `_measure_voice_map` 预扫描该小节全部 Voice 得到，并对
    「music21 没建 Voice 容器」的音符按小节探一次 context 补齐（见该函数）。
    因此这里命中即返回；仍未命中说明该小节确实没有 voice 信息，退 '1'。

    `part` 用于在缺少 `<staff>` 标签时从 PartStaff id 推断谱表号；单谱表
    文件的所有音符都得到 `'1'`，line id 语义与改动前等价。
    """
    staff = _staff_id_of(elem, part)
    if voice_map is not None:
        vid = voice_map.get(id(elem))
        if vid is not None:
            return f'{staff}:{vid}'
        return f'{staff}:1'
    try:
        vc = elem.getContextByClass(stream.Voice)
        if vc is not None and getattr(vc, 'id', None) is not None:
            return f'{staff}:{vc.id}'
    except Exception:  # noqa: BLE001
        pass
    return f'{staff}:1'


def _auto_voice_lines(notes):
    """没有原谱 voice 时的启发式声部线（MIDI / PDMX）。

    notes: [(merged_idx, prog, sub, pitch, measure, pos, dur), ...]

    规则（v0.4.5）：
      - 按 (prog, sub) 分 part（乐器身份 + 手别）；
      - 同一 (measure, pos) 上**时值相同**的一组音视为一个和弦 → 同一条线
        （不再把一个和弦按音高拆到多个声部）；
      - 和弦依次落入「最近空闲」的线：优先复用已经结束的线（音高最近者），
        没有空闲线才开新线。

    返回 {merged_index: line_key}。
    """
    from collections import defaultdict

    out: dict = {}
    by_part: dict = defaultdict(list)
    for n in notes:
        by_part[(n[1], n[2])].append(n)

    for (prog, sub), items in by_part.items():
        onsets: dict = defaultdict(list)
        for n in items:
            onsets[(n[4], n[5])].append(n)
        # lines: [next_free_onset, last_avg_pitch]
        lines: list = []
        for onset in sorted(onsets):
            by_dur: dict = defaultdict(list)
            for n in onsets[onset]:
                by_dur[n[6]].append(n)
            for dur, chord in sorted(by_dur.items(), key=lambda kv: kv[0]):
                pitches = [c[3] for c in chord]
                avg = sum(pitches) / max(1, len(pitches))
                free = [i for i, L in enumerate(lines) if L[0] <= onset]
                if free:
                    li = min(free, key=lambda i: abs(lines[i][1] - avg))
                else:
                    li = len(lines)
                    lines.append([None, avg])
                lines[li][0] = (onset[0], onset[1] + max(1, dur))
                lines[li][1] = avg
                for c in chord:
                    out[c[0]] = ('auto', prog, sub, li)
    return out


class _BaseREMI:
    """三个转换器共享的基类：__init__ + tokenize 包装 + 事件组装。"""

    def __init__(self, grid_size: int = 32, velocity_levels: int = 8):
        self.grid_size = grid_size
        self.velocity_levels = velocity_levels
        # v0.4.2: one position is a FIXED sixteenth note. The old formula
        # 4.0 / grid_size tied the position duration to the token count and
        # implicitly assumed a 4-quarter bar, so 5/4, 6/4, 9/8, 12/8, 3/2 and
        # 4/2 were truncated at grid_size - 1 no matter how large grid_size
        # was. grid_size now only bounds the Position/Duration vocabulary.
        self.quarter_per_position = 0.25
        self.tokenizer = REMITokenizer(grid_size, velocity_levels)

    def _tokenize_events(self, events: list, collect_metadata: bool = False,
                         **extra_meta) -> Tuple:
        """BOS/EOS 包装 + tokenize，统一 metadata 收集。"""
        if not events:
            return ([], {}) if collect_metadata else []
        full_events = [(REMITokenizer.BOS, None)] + events + [(REMITokenizer.EOS, None)]
        token_ids = self.tokenizer.tokenize(full_events)
        if collect_metadata:
            metadata = {
                'grid_size': self.grid_size,
                'velocity_levels': self.velocity_levels,
                'num_events': len(events),
                'num_measures': sum(1 for e in events if e[0] == REMITokenizer.BAR),
                **extra_meta,
            }
            return token_ids, metadata
        return token_ids

    def _split_to_four_voices(self, merged: list, lines: list | None = None) -> list:
        """v0.4.5: 声部槽分配 —— 按**源谱声部线**装配，不再按音高重排。

        槽位 = 一条声部线（MusicXML 的 `(part, voice)` 三元组；MIDI/PDMX 用
        启发式：同一 (prog, sub) 内、同一 onset 同时值的和弦为一条线）。
        同一条线全程不变，和弦成员永远不会被拆到多个槽。

        排序：按线的平均音高降序 → 槽 0 = 最高线，末槽 = 最低线
        （与 voice_weighted_loss 的「外声部」语义一致）。线数 > MAX_VOICE_SLOTS
        时，按音符数保留前 N 条，其余线合并到平均音高最近的已保留槽。

        lines: 与 merged 等长的并行列表，音符条目给线的 key（None=非音符/
        无原谱信息）。为 None 时用 `_auto_voice_lines` 从 (prog, sub) 推导。
        """
        from collections import defaultdict

        n_slots = getattr(self.tokenizer, 'MAX_VOICE_SLOTS', 8)
        if not merged:
            return merged

        if lines is not None:
            pairs = sorted(
                zip(merged, lines),
                key=lambda pl: (pl[0][0], pl[0][1], pl[0][2], pl[0][3], pl[0][4]))
            merged = [p[0] for p in pairs]
            lines = [p[1] for p in pairs]
        else:
            # 从 merged 建 (idx, prog, sub, pitch, measure, pos, dur) 供启发式
            recs = []
            for i, item in enumerate(merged):
                m, pos, prog, sub, pri, kind, data = item
                if kind == 'n':
                    recs.append((i, prog, sub, data[0], m, pos, data[2]))
                elif kind == 'g':
                    recs.append((i, prog, sub, data[1], m, pos, data[3]))
            auto = _auto_voice_lines(recs)
            lines = [auto.get(i) for i in range(len(merged))]

        # 线 → 条目索引
        line_to_idx: dict = defaultdict(list)
        for i, key in enumerate(lines):
            if key is not None:
                line_to_idx[key].append(i)
        if not line_to_idx:
            return merged

        # 每条线的音符数 + 平均音高
        stat = {}
        for key, idxs in line_to_idx.items():
            pitches = []
            for i in idxs:
                item = merged[i]
                kind, data = item[5], item[6]
                pitches.append(data[0] if kind == 'n' else data[1])
            stat[key] = (len(idxs), sum(pitches) / max(1, len(pitches)))

        ordered = sorted(stat, key=lambda k: (-stat[k][1], -stat[k][0]))
        if len(ordered) > n_slots:
            # 保留音符数最多的 n_slots 条，其余按平均音高就近并入
            keep = sorted(ordered, key=lambda k: -stat[k][0])[:n_slots]
            keep_set = set(keep)
            keep_by_pitch = sorted(keep, key=lambda k: -stat[k][1])
            slot_of = {k: i for i, k in enumerate(keep_by_pitch)}
            for k in ordered:
                if k in keep_set:
                    continue
                target = min(keep_by_pitch,
                             key=lambda kk: abs(stat[kk][1] - stat[k][1]))
                slot_of[k] = slot_of[target]
        else:
            slot_of = {k: i for i, k in enumerate(ordered)}

        for i, key in enumerate(lines):
            if key is not None:
                _set_voice(merged, i, slot_of[key])

        # v0.3.4: 不填 Rest——声部按需出现，空缺声部不出现在 token 序列
        # 重排序: (measure, pos, prog, sub, priority)
        merged.sort(key=lambda x: (x[0], x[1], x[2], x[3], x[4]))
        return merged

    # Backward-compat alias
    def _voice_split_piano(self, merged: list, lines: list | None = None) -> list:
        return self._split_to_four_voices(merged, lines=lines)

    def _assemble_events(self, merged: list, tonic_midi: int,
                         key_changes: list, key_name: str | None
                         ) -> List[Tuple[str, Optional[int]]]:
        """从 merged 条目组装 REMI 事件序列（三转换器共享）。"""
        # key change map
        key_change_map: Dict[int, str] = {}
        for chg_idx, (chg_measure, chg_key) in enumerate(key_changes):
            if chg_idx > 0:
                key_change_map[chg_measure] = chg_key

        # pre-scan bass notes
        pos_bass: Dict[Tuple[int, int], int] = {}
        for _m, _pos, _prog, _sub, _pri, kind, data in merged:
            if kind == 'n':
                pitch = data[0]
                k = (_m, _pos)
                if k not in pos_bass or pitch < pos_bass[k]:
                    pos_bass[k] = pitch

        # Pre-scan: 每个小节有哪些 (prog, sub) 活跃（用于谱号传播）
        parts_in_measure: Dict[int, set] = {}
        for _m, _pos, _prog, _sub, _p, _kind, _data in merged:
            parts_in_measure.setdefault(_m, set()).add((_prog, _sub))

        events: List[Tuple[str, Optional[int]]] = []
        cur_measure = -1
        cur_pos = -1
        cur_program = -1
        # Force the first content event of every measure to declare its voice;
        # Voice state reset at Bar otherwise leaves default Voice 0 implicit.
        cur_subtrack = -1
        current_tonic_midi = tonic_midi
        current_key_name = key_name or 'C'
        current_timesig: Optional[str] = None
        current_tempo: Optional[int] = None
        current_clef: Dict[Tuple[int, int], str] = {}  # {(prog, sub): clef_name}

        for m, pos, prog, sub, _priority, kind, data in merged:
            if m != cur_measure:
                events.append((REMITokenizer.BAR, None))
                cur_measure = m
                cur_pos = -1
                cur_program = -1
                cur_subtrack = -1

                # ── 每小节起始注入继承的上下文 ──────────────
                # 主音 (v0.3.0: Tonic 替代 Key)
                if m in key_change_map:
                    tonic_name = _key_name_to_tonic(key_change_map[m])
                    events.append((REMITokenizer.TONIC, tonic_name))
                    current_tonic_midi = tonic_name_to_midi(tonic_name)
                    current_key_name = key_change_map[m]
                else:
                    tonic_name = _key_name_to_tonic(current_key_name)
                    events.append((REMITokenizer.TONIC, tonic_name))
                # 拍号
                if current_timesig is not None:
                    events.append((REMITokenizer.TIMESIG, current_timesig))
                # 速度
                if current_tempo is not None:
                    events.append((REMITokenizer.TEMPO, current_tempo))
                # 谱号（仅该小节活跃的 (prog, sub)）
                for _key in sorted(current_clef.keys()):
                    if _key in parts_in_measure.get(m, set()):
                        events.append((REMITokenizer.CLEF, current_clef[_key]))
                # ──────────────────────────────────────────────

            if pos != cur_pos:
                pos = max(0, min(pos, self.grid_size - 1))
                events.append((REMITokenizer.POSITION, pos))
                cur_pos = pos
                bass_pc = pos_bass.get((cur_measure, pos))
                if bass_pc is not None:
                    events.append((REMITokenizer.BASS, bass_pc % 12))

            # v0.3.4: 声部在 bar 开头统一声明，bar 内只在 Program 变化时发射
            if prog != cur_program:
                events.append((REMITokenizer.PROGRAM, str(prog)))
                cur_program = prog
            if sub != cur_subtrack:
                events.append((REMITokenizer.VOICE, str(sub)))
                cur_subtrack = sub

            if kind == 'x':
                ttype, val = data
                events.append((ttype, val))
                # 更新上下文跟踪器
                if ttype == REMITokenizer.TIMESIG:
                    current_timesig = val
                elif ttype == REMITokenizer.TEMPO:
                    current_tempo = val
                elif ttype == REMITokenizer.CLEF:
                    current_clef[(prog, sub)] = val
            elif kind == 'g':
                gn_type, pitch, vel_level, dur = data
                interval = max(-60, min(60, pitch - current_tonic_midi))
                events.append((REMITokenizer.GRACE_NOTE, gn_type))
                events.append((REMITokenizer.NOTE_ON, interval))
                events.append((REMITokenizer.VELOCITY, vel_level))
                events.append((REMITokenizer.DURATION, dur))
            elif kind == 'r':
                events.append((REMITokenizer.REST, None))
                if data is not None:
                    (dur,) = data
                    events.append((REMITokenizer.DURATION, dur))
            else:  # 'n'
                pitch, vel_level, dur = data
                interval = max(-60, min(60, pitch - current_tonic_midi))
                events.append((REMITokenizer.NOTE_ON, interval))
                events.append((REMITokenizer.VELOCITY, vel_level))
                events.append((REMITokenizer.DURATION, dur))

        return events


def _ensure_staves_declaration(file_path: str) -> str:
    """确保 MusicXML 声明了 `<staves>`，让 music21 按谱表拆分 Part。

    v0.4.5-fix8 (P2-01): music21 只在 `<attributes><staves>N</staves>` 出现时
    才把多谱表 Part 拆成 `PartStaff`（`maxStaves > 1` → `separateOutPartStaves`）。
    如果文件里只有 `<staff>` 标签而没写 `<staves>`，两张谱表的音会落进同一个
    Part、且 staff 信息被丢弃 —— 两张谱表共用一个 `<voice>` 编号时就会被并成
    同一条声部线。

    这里在原文里补一个 `<staves>` 声明（只在确实缺声明、且音符上出现了多个
    不同 staff 号时才补），之后交给 music21 正常解析即可得到 `P1-Staff1` /
    `P1-Staff2` 两个 PartStaff，staff identity 一路保留到 tokenization。

    Returns:
        可用于解析的文件路径 —— 无需修补时原样返回 `file_path`。
    """
    import tempfile
    import xml.etree.ElementTree as ET

    try:
        tree = ET.parse(file_path)
    except Exception:  # noqa: BLE001
        return file_path

    root = tree.getroot()
    parts = root.findall('part')
    if not parts:
        return file_path

    needs = False
    max_staff = 1
    for part in parts:
        has_staves = any(a.find('staves') is not None
                         for a in part.iter('attributes'))
        staff_nums = set()
        for n in part.iter('note'):
            st = n.find('staff')
            if st is not None and st.text and st.text.strip().isdigit():
                staff_nums.add(int(st.text.strip()))
        if staff_nums:
            max_staff = max(max_staff, max(staff_nums))
            if len(staff_nums) > 1 and not has_staves:
                needs = True

    if not needs:
        return file_path

    # 给缺 <staves> 的 part 补上声明
    for part in parts:
        has_staves = any(a.find('staves') is not None
                         for a in part.iter('attributes'))
        if has_staves:
            continue
        staff_nums = set()
        for n in part.iter('note'):
            st = n.find('staff')
            if st is not None and st.text and st.text.strip().isdigit():
                staff_nums.add(int(st.text.strip()))
        if not staff_nums:
            continue
        attrs = part.find('measure/attributes')
        if attrs is None:
            continue
        el = ET.SubElement(attrs, 'staves')
        el.text = str(max(staff_nums))

    try:
        fd, tmp_path = tempfile.mkstemp(suffix='.musicxml')
        os.close(fd)
        tree.write(tmp_path, xml_declaration=True, encoding='utf-8')
        return tmp_path
    except Exception:  # noqa: BLE001
        return file_path


class MusicXMLToREMI(_BaseREMI):
    """MusicXML → REMI 转换器

    解析双轨钢琴谱（左右手），按 grid 对齐并生成 REMI token 序列。
    """

    def convert(self, file_path: str, collect_metadata: bool = False
                ) -> Tuple[List[int], dict]:
        """转换一个 MusicXML 文件为 token ID 序列。

        Returns:
            (token_ids, metadata)  — token_ids 为空时 metadata 也为空
        """
        if not os.path.exists(file_path):
            logger.error(f"文件不存在: {file_path}")
            return [], {}

        # v0.4.5-fix8 (P2-01): 缺 <staves> 声明时 music21 会把多谱表 Part
        # 合并成一个 Part 并丢掉 staff 信息；先补声明，让标题/声部保持分开。
        _parse_path = _ensure_staves_declaration(file_path)
        try:
            score = converter.parse(_parse_path)
        except Exception as e:
            logger.error(f"解析 MusicXML 失败 {file_path}: {e}")
            return [], {}
        finally:
            if _parse_path != file_path:
                try:
                    os.unlink(_parse_path)
                except OSError:
                    pass

        return self._convert_score(score, file_path, collect_metadata)

    def convert_score(self, score, collect_metadata: bool = False
                      ) -> Tuple[List[int], dict]:
        """直接转换已解析的 music21 Score 对象。"""
        return self._convert_score(score, None, collect_metadata)

    # ── internal ──────────────────────────────────────────────

    def _convert_score(self, score, file_path: str | None = None,
                       collect_metadata: bool = False) -> Tuple[List[int], dict]:
        events = self._score_to_events(score)
        return self._tokenize_events(events, collect_metadata)

    def _clef_name(self, c) -> str:
        """Clef 对象 → 规范名称 (treble/bass/alto/tenor/soprano/c_N/percussion)。"""
        sign = c.sign.lower()
        line = c.line if c.line is not None else 2
        if sign == 'g':
            return 'treble'
        elif sign == 'f':
            return 'bass'
        elif sign == 'c':
            return 'alto' if line == 3 else 'tenor' if line == 4 else f'c_{line}'
        elif sign == 'percussion':
            return 'percussion'
        return 'treble'  # unknown → treble (safest default)

    def _score_to_events(self, score) -> List[Tuple[str, Optional[int]]]:
        """music21 Score → REMI 事件列表。"""
        parts = list(score.parts)
        if not parts:
            return []

        # ── 调号提取 ──────────────────────────────────────────
        from music21 import key as m21key
        key_name: Optional[str] = None
        key_objs = score.flatten().getElementsByClass(m21key.Key)
        if key_objs:
            k = key_objs[0]
            key_name = k.tonic.name.replace('-', 'b') + ('m' if k.mode == 'minor' else '')
        if key_name is None:
            ks_objs = score.flatten().getElementsByClass(m21key.KeySignature)
            if ks_objs:
                k = ks_objs[0].asKey()
                key_name = k.tonic.name.replace('-', 'b') + ('m' if k.mode == 'minor' else '')

        # v0.4.2-fix40: 用 analyze('key') 校正关系大小调。
        #
        # 调号提取（`Key` 对象或 `KeySignature.asKey()`）只看升降号数量，
        # **默认解析为大调**。3 个升号 → A 大调，但升 f 小调同样是 3 个
        # 升号 —— 关系小调被错当成大调。
        #
        # 实测 cpebach/h186：标注主音 A（A 大调），music21 analyze('key')
        # 判为 f# minor，末小节是 F#-A-C#（升 f 小三和弦）→ 确实该是升 f 小调。
        #
        # 修法：只在 analyze 结果与调号**同调号、不同模式**（即关系大小调）
        # 时才采纳，避免统计估计在调性模糊的曲子上判错。
        # 实测其它 5 首 e2e 曲目主音不变。
        if key_name is not None:
            try:
                ks_objs2 = score.flatten().getElementsByClass(m21key.KeySignature)
                sig_sharps = ks_objs2[0].sharps if ks_objs2 else None
                analyzed = _analyze_key_safe(score)
                if (analyzed is not None and sig_sharps is not None
                        and analyzed.sharps == sig_sharps
                        and analyzed.mode != ('minor' if key_name.endswith('m')
                                              else 'major')):
                    key_name = (analyzed.tonic.name.replace('-', 'b')
                                + ('m' if analyzed.mode == 'minor' else ''))
            except Exception:  # noqa: BLE001
                pass
        # tonic_name_to_midi looks up a bare pitch name; a minor key name
        # such as 'Am' misses the table and silently falls back to C (60),
        # transposing the whole piece. Strip the mode first.
        tonic_midi = tonic_name_to_midi(_key_name_to_tonic(key_name))
        # ──────────────────────────────────────────────────────

        # ── 分段调性检测（Anticipate 用）───────────────────
        key_changes: List[Tuple[int, str]] = []
        try:
            key_changes = _key_changes_by_measure(score)
        except Exception as e:  # noqa: BLE001
            logger.warning("分段调性检测失败，仅使用初始调性: %s", e)
        # ──────────────────────────────────────────────────────

        # 构建 part → (program, subtrack) 映射
        program_counts: Dict[int, int] = {}
        part_program_map: Dict[int, Tuple[int, int]] = {}
        for p_idx, part in enumerate(parts):
            instr_objs = list(part.flatten().getElementsByClass(instrument.Instrument))
            prog = (instr_objs[0].midiProgram
                    if instr_objs and instr_objs[0].midiProgram is not None
                    else 0)
            sub_cnt = program_counts.get(prog, 0)
            sub = sub_cnt if sub_cnt < self.tokenizer.MAX_SUBTRACKS else 0
            part_program_map[p_idx] = (prog, sub)
            program_counts[prog] = sub_cnt + 1

        # 收集两类事件:
        #   events: (measure, pos, part_idx, token_type, value) — 非音符标记
        #   notes:  (measure, pos, part_idx, pitch, vel, dur) — 音符
        extra: List[Tuple[int, int, int, str, Optional[int]]] = []
        all_notes: List[Tuple[int, int, int, int, int, int]] = []
        all_rests: List[Tuple[int, int, int, int]] = []       # (m, pos, part, dur)
        all_grace_notes: List[Tuple[int, int, int, str, int, int, int]] = []  # (m, pos, part, gtype, pitch, vel, dur)
        # v0.4.5: 原谱声部线 key，与 all_notes / all_grace_notes 一一对应
        _note_line_of: Dict[int, Any] = {}
        _grace_line_of: Dict[int, Any] = {}
        last_timesig: Optional[str] = None

        # ── 收集 Spanner 类标记（不在 measure.flatten 中）───
        for part_idx, part in enumerate(parts):
            part_flat = part.flatten()
            # v0.4.5-fix2: 每条 spanner 锚点都要查所在小节。之前
            # `_locate_measure_pos` 内部每次都重扫 `part.getElementsByClass
            # ('Measure')`，spanner 多的谱（弦乐四重奏动辄上千 slur）是 O(n^2)，
            # 实测一个 0.56MB 的四重奏 7 分钟都跑不完。这里预取一次复用。
            _measures_cache = list(part.getElementsByClass('Measure'))

            # 连奏线 — emit both start and end
            for sl in part_flat.getElementsByClass(spanner.Slur):
                for anchor, sval in [(sl.getFirst(), 'start'), (sl.getLast(), 'end')]:
                    if anchor is None:
                        continue
                    mp = _locate_measure_pos(anchor, part, self.quarter_per_position, self.grid_size,
                                             measures=_measures_cache)
                    if mp:
                        extra.append((mp[0], mp[1], part_idx,
                                      REMITokenizer.SLUR, sval))

            # 渐强/渐弱 (hairpin)
            for h in part_flat.getElementsByClass(dynamics.Crescendo):
                anchor = h.getFirst()
                if anchor is None:
                    continue
                mp = _locate_measure_pos(anchor, part, self.quarter_per_position, self.grid_size,
                                         measures=_measures_cache)
                if mp:
                    extra.append((mp[0], mp[1], part_idx, REMITokenizer.HAIRPIN, 'cresc'))
            for h in part_flat.getElementsByClass(dynamics.Diminuendo):
                anchor = h.getFirst()
                if anchor is None:
                    continue
                mp = _locate_measure_pos(anchor, part, self.quarter_per_position, self.grid_size,
                                         measures=_measures_cache)
                if mp:
                    extra.append((mp[0], mp[1], part_idx, REMITokenizer.HAIRPIN, 'dim'))

            # 八度记号
            for o in part_flat.getElementsByClass(spanner.Ottava):
                ott_type = o.type  # '8va', '8vb', '15ma', '15mb'
                if ott_type not in ('8va', '8vb', '15ma', '15mb'):
                    ott_type = '8va'  # 罕见类型 (22da/22db) fallback
                for anchor, otype in [(o.getFirst(), ott_type),
                                       (o.getLast(), 'end')]:
                    if anchor is None:
                        continue
                    mp = _locate_measure_pos(anchor, part, self.quarter_per_position, self.grid_size,
                                             measures=_measures_cache)
                    if mp:
                        extra.append((mp[0], mp[1], part_idx,
                                      REMITokenizer.OCTAVE, otype))

            # 踏板：每个 PedalMark 是一次按下到松开的完整区间
            extra.extend(_collect_pedal_events(
                part, part_idx, self.quarter_per_position, self.grid_size))

        # ── 逐小节提取 ────────────────────────────────────────
        for part_idx, part in enumerate(parts):
            for measure_idx, measure in enumerate(part.getElementsByClass('Measure')):
                measure_dur = measure.duration.quarterLength
                if measure_dur <= 0:
                    continue

                positions_in_measure = max(1, int(measure_dur / self.quarter_per_position))
                _voice_map = _measure_voice_map(measure)
                flat = measure.flatten()

                # ── 非音符标记提取 ──────────────────────────
                for elem in flat:
                    pos = min(self.grid_size - 1,
                              min(positions_in_measure - 1,
                                  int(round(elem.offset / self.quarter_per_position))))

                    # 谱号
                    if isinstance(elem, clef.Clef):
                        extra.append((measure_idx, pos, part_idx,
                                      REMITokenizer.CLEF, self._clef_name(elem)))

                    # 力度记号 (pp, ff 等)
                    elif isinstance(elem, dynamics.Dynamic):
                        dyn_val = elem.value if hasattr(elem, 'value') else ''
                        if dyn_val == 'other-dynamics':
                            other = getattr(elem, 'otherDynamic', None)
                            dyn_val = '' if other is None else str(other)
                        if dyn_val and dyn_val != 'r':
                            extra.append((measure_idx, pos, part_idx,
                                          REMITokenizer.DYNAMIC, dyn_val))

                    # 速度标记
                    elif isinstance(elem, tempo.MetronomeMark):
                        if elem.number is None:
                            continue  # 跳过文字型速度标记 (如 "Andante")
                        bpm = int(round(max(30, min(240, elem.number))))
                        bpm = (bpm // 10) * 10  # 量化到 10 的倍数
                        extra.append((measure_idx, 0, part_idx,
                                      REMITokenizer.TEMPO, bpm))

                    # 反复小节线 (bar.Repeat 是 Barline 子类)
                    elif isinstance(elem, bar.Repeat):
                        extra.append((measure_idx, 0, part_idx,
                                      REMITokenizer.REPEAT, elem.direction))

                    # 普通小节线（跳过）
                    elif isinstance(elem, bar.Barline):
                        pass

                    # 跳转标记 (Da Capo / Dal Segno / Segno / Coda / Fine)
                    elif isinstance(elem, repeat.DaCapo):
                        extra.append((measure_idx, 0, part_idx, REMITokenizer.JUMP, 'da_capo'))
                    elif isinstance(elem, repeat.DalSegno):
                        extra.append((measure_idx, 0, part_idx, REMITokenizer.JUMP, 'dal_segno'))
                    elif isinstance(elem, repeat.Segno):
                        extra.append((measure_idx, 0, part_idx, REMITokenizer.JUMP, 'segno'))
                    elif isinstance(elem, repeat.Coda):
                        extra.append((measure_idx, 0, part_idx, REMITokenizer.JUMP, 'coda'))
                    elif isinstance(elem, repeat.Fine):
                        extra.append((measure_idx, 0, part_idx, REMITokenizer.JUMP, 'fine'))

                    # 反复括号 (Volta)
                    elif isinstance(elem, spanner.RepeatBracket):
                        extra.append((measure_idx, 0, part_idx,
                                      REMITokenizer.REPEAT, f'volta_{elem.number}'))

                    # 延长记号
                    elif isinstance(elem, expressions.Fermata):
                        extra.append((measure_idx, pos, part_idx,
                                      REMITokenizer.ARTIC, 'fermata'))

                    # 拍号
                    elif isinstance(elem, meter.TimeSignature):
                        ts_str = f'{elem.numerator}/{elem.denominator}'
                        if ts_str in REMITokenizer.TIME_SIGNATURES and ts_str != last_timesig:
                            extra.append((measure_idx, 0, part_idx,
                                          REMITokenizer.TIMESIG, ts_str))
                            last_timesig = ts_str

                # ── 音符提取 ────────────────────────────────
                current_tuplet: Optional[str] = None
                last_tuplet_pos: int = 0
                for elem in flat.notesAndRests:
                    if isinstance(elem, note.Rest):
                        pos = min(self.grid_size - 1,
                                  min(positions_in_measure - 1,
                                      int(round(elem.offset / self.quarter_per_position))))
                        dur_positions = max(1, min(self.grid_size,
                                                   int(round(elem.quarterLength / self.quarter_per_position))))
                        all_rests.append((measure_idx, pos, part_idx, dur_positions))
                        continue

                    offset = elem.offset
                    pos = min(self.grid_size - 1,
                              min(positions_in_measure - 1,
                                  int(round(offset / self.quarter_per_position))))

                    # 音符上的演奏法标记
                    for art in elem.articulations:
                        art_name = art.__class__.__name__.lower()
                        if art_name in ('staccato', 'accent', 'tenuto', 'marcato', 'pizzicato'):
                            extra.append((measure_idx, pos, part_idx,
                                          REMITokenizer.ARTIC, art_name))

                    # 音符上的装饰音
                    for expr in getattr(elem, 'expressions', []):
                        exp_name = expr.__class__.__name__.lower()
                        if exp_name in ('trill', 'mordent', 'turn', 'tremolo'):
                            extra.append((measure_idx, pos, part_idx,
                                          REMITokenizer.ORNAMENT, exp_name))

                    # 琶音记号
                    has_arpeggio = False
                    for exp in getattr(elem, 'expressions', []):
                        if type(exp).__name__ == 'ArpeggioMark':
                            has_arpeggio = True
                            break
                    if has_arpeggio:
                        extra.append((measure_idx, pos, part_idx,
                                      REMITokenizer.ARPEGGIO, None))

                    # 获取音高
                    if isinstance(elem, note.Note):
                        pitches = [elem.pitch.midi]
                    elif isinstance(elem, chord.Chord):
                        pitches = [n.pitch.midi for n in elem.notes]
                    else:
                        continue

                    vel = int(elem.volume.velocity) if elem.volume.velocity else 64
                    vel_level = min(self.velocity_levels - 1,
                                    vel // (128 // self.velocity_levels))

                    dur_positions = max(1, min(self.grid_size,
                                               int(round(elem.quarterLength / self.quarter_per_position))))

                    # 倚音/装饰音检测：elem.duration.isGrace 为 True
                    is_grace = getattr(elem.duration, 'isGrace', False)
                    if is_grace:
                        gn_type = 'acciaccatura' if getattr(elem.duration, 'slash', False) else 'appoggiatura'
                        _gline = _voice_line_id(elem, _voice_map, part)
                        for p in pitches:
                            all_grace_notes.append((measure_idx, pos, part_idx, gn_type,
                                                    p, vel_level, 1))
                            _grace_line_of[len(all_grace_notes) - 1] = (part_idx, _gline)
                        continue  # 倚音不进入 all_notes

                    _vline = _voice_line_id(elem, _voice_map, part)
                    for p in pitches:
                        all_notes.append((measure_idx, pos, part_idx, p, vel_level, dur_positions))
                        _note_line_of[len(all_notes) - 1] = (part_idx, _vline)

                    # Tuplet 检测
                    tuplet_key = None
                    if elem.duration.tuplets:
                        t = elem.duration.tuplets[0]
                        tuplet_key = f'{t.numberNotesActual}:{t.numberNotesNormal}'
                        if tuplet_key not in REMITokenizer.TUPLET_RATIOS:
                            tuplet_key = None

                    if tuplet_key != current_tuplet:
                        if current_tuplet is not None:
                            extra.append((measure_idx, last_tuplet_pos, part_idx,
                                          REMITokenizer.TUPLET_END, None))
                        if tuplet_key is not None:
                            extra.append((measure_idx, pos, part_idx,
                                          REMITokenizer.TUPLET_START, tuplet_key))
                        current_tuplet = tuplet_key

                    if tuplet_key is not None:
                        last_tuplet_pos = pos

                if current_tuplet is not None:
                    extra.append((measure_idx, last_tuplet_pos, part_idx,
                                  REMITokenizer.TUPLET_END, None))

                # ── 拍位标记（仅 part 0，避免重复）─────────────
                if part_idx == 0:
                    num = den = None
                    ts = measure.timeSignature
                    if ts is not None:
                        num, den = ts.numerator, ts.denominator
                    elif last_timesig is not None:
                        parts_ts = last_timesig.split('/')
                        num, den = int(parts_ts[0]), int(parts_ts[1])
                    if num is not None and den is not None:
                        beat_interval = 4.0 / den  # 每拍 quarter 数
                        beat_spacing = max(1, int(round(beat_interval / self.quarter_per_position)))
                        for beat_num in range(num):
                            beat_pos = beat_num * beat_spacing
                            if beat_pos < positions_in_measure and beat_pos < self.grid_size and beat_num < self.tokenizer.MAX_BEATS:
                                extra.append((measure_idx, beat_pos, part_idx,
                                              REMITokenizer.BEAT, beat_num + 1))

        if not all_notes and not extra and not all_rests and not all_grace_notes:
            return []

        merged: List[Tuple[int, int, int, int, float, str, tuple]] = []
        # v0.4.5: 与 merged 等长的原谱声部线 key（非音符为 None）
        _merged_lines: List[Any] = []

        for m_idx, pos, p_idx, ttype, val in extra:
            if ttype == REMITokenizer.TUPLET_END:
                priority = 3
            elif ttype == REMITokenizer.TIMESIG:
                priority = 0
            else:
                priority = 1
            prog, sub = part_program_map[p_idx]
            merged.append((m_idx, pos, prog, sub, priority, 'x', (ttype, val)))
            _merged_lines.append(None)
        for _i, (m_idx, pos, p_idx, p, vl, dr) in enumerate(all_notes):
            prog, sub = part_program_map[p_idx]
            merged.append((m_idx, pos, prog, sub, 2, 'n', (p, vl, dr)))
            _merged_lines.append(_note_line_of.get(_i))
        for m_idx, pos, p_idx, dr in all_rests:
            prog, sub = part_program_map[p_idx]
            merged.append((m_idx, pos, prog, sub, 2.5, 'r', (dr,)))
            _merged_lines.append(None)
        for _i, (m_idx, pos, p_idx, gn_type, gn_pitch, gn_vel, gn_dur) in enumerate(all_grace_notes):
            prog, sub = part_program_map[p_idx]
            merged.append((m_idx, pos, prog, sub, 1.5, 'g', (gn_type, gn_pitch, gn_vel, gn_dur)))
            _merged_lines.append(_grace_line_of.get(_i))
        merged = self._voice_split_piano(merged, lines=_merged_lines)
        return self._assemble_events(merged, tonic_midi, key_changes, key_name)



class PDMXToREMI(_BaseREMI):
    """PDMX JSON → REMI 转换器

    读取 PDMX (MusicRender) JSON 格式，输出与 MusicXMLToREMI 相同的
    REMI 事件序列，兼容下游 tokenizer 和训练管线。
    """

    def convert(self, file_path: str, collect_metadata: bool = False
                ) -> Union[List[int], Tuple[List[int], dict]]:
        """加载 PDMX JSON 文件并转换为 token ID 序列。"""
        if not os.path.exists(file_path):
            logger.error(f"文件不存在: {file_path}")
            return [], {}

        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                pdmx_data = json.load(f)
        except Exception as e:
            logger.error(f"解析 PDMX JSON 失败 {file_path}: {e}")
            return [], {}

        return self._convert_pdmx(pdmx_data, file_path, collect_metadata)

    def convert_pdmx(self, pdmx_data: dict, collect_metadata: bool = False
                     ) -> Union[List[int], Tuple[List[int], dict]]:
        """直接转换已解析的 PDMX dict 对象。"""
        return self._convert_pdmx(pdmx_data, None, collect_metadata)

    # ── internal ──────────────────────────────────────────────

    def _convert_pdmx(self, data: dict, file_path: str | None = None,
                      collect_metadata: bool = False) -> Union[List[int], Tuple[List[int], dict]]:
        events = self._pdmx_to_events(data)
        if not events:
            return [], {}
        if collect_metadata:
            md = data.get('metadata', {})
            extra_meta = {
                'title': md.get('title', ''),
                'creators': md.get('creators', []),
                'source_format': md.get('source_format', ''),
                'num_tracks': len(data.get('tracks', [])),
            }
            return self._tokenize_events(events, collect_metadata=True, **extra_meta)
        return self._tokenize_events(events, collect_metadata=False)

    def _pdmx_to_events(self, data: dict) -> List[Tuple[str, Optional[int]]]:
        """PDMX MusicRender dict → REMI 事件列表。"""
        resolution = data.get('resolution', 480)
        ticks_per_pos = resolution * self.quarter_per_position  # 120 @ 480/res

        # ── 调号提取 ──────────────────────────────────────────
        key_name: Optional[str] = None
        ks_events = data.get('key_signatures', [])
        if ks_events:
            first = ks_events[0]
            root = first.get('root_str', 'C')
            if not isinstance(root, str):
                root = 'C'
            root = root.replace('-', 'b').replace('♭', 'b').replace('♯', '#')
            key_name = root + ('m' if first.get('mode') == 'minor' else '')
        # tonic_name_to_midi looks up a bare pitch name; a minor key name
        # such as 'Am' misses the table and silently falls back to C (60),
        # transposing the whole piece. Strip the mode first.
        tonic_midi = tonic_name_to_midi(_key_name_to_tonic(key_name))
        # ──────────────────────────────────────────────────────

        # ── 分段调性检测（Anticipate 用）───────────────────
        key_changes: List[Tuple[int, str]] = []
        for ks in ks_events:
            root = ks.get('root_str', 'C')
            if not isinstance(root, str):
                root = 'C'
            root = root.replace('-', 'b').replace('♭', 'b').replace('♯', '#')
            ks_key = root + ('m' if ks.get('mode') == 'minor' else '')
            ks_measure = max(0, ks.get('measure', 1) - 1)
            if not key_changes or ks_key != key_changes[-1][1]:
                key_changes.append((ks_measure, ks_key))
        # ──────────────────────────────────────────────────────

        # ── 1. 构建小节起止映射 ──────────────────────────────
        barlines = data.get('barlines', [])
        if not barlines:
            logger.warning("PDMX 数据缺少 barlines，无法转换")
            return []

        # measure_0based -> start_time
        measure_starts: Dict[int, int] = {}
        for bl in barlines:
            measure_starts[bl['measure'] - 1] = bl['time']

        # ── 2. 构建拍号映射 ──────────────────────────────────
        ts_map: Dict[int, Tuple[int, int]] = {}
        for ts in data.get('time_signatures', []):
            ts_map[ts['measure'] - 1] = (ts['numerator'], ts['denominator'])

        # 确定总小节数
        max_measure = max(
            max(measure_starts.keys(), default=0),
            max((n['measure'] - 1 for t in data.get('tracks', [])
                 for n in t.get('notes', [])), default=0),
        )

        # 向前传播拍号
        measure_ts: Dict[int, str] = {}
        cur_num, cur_den = 4, 4
        for m in range(max_measure + 1):
            if m in ts_map:
                cur_num, cur_den = ts_map[m]
            measure_ts[m] = f'{cur_num}/{cur_den}'

        # ── 3. 收集各声部事件 ────────────────────────────────
        # 构建 part_idx → (program, subtrack) 映射
        program_counts: Dict[int, int] = {}
        part_program_map: Dict[int, Tuple[int, int]] = {}
        for p_idx, trk in enumerate(data.get('tracks', [])):
            prog = trk.get('program', 0)
            prog = min(int(prog), 127)
            sub_cnt = program_counts.get(prog, 0)
            sub = sub_cnt if sub_cnt < self.tokenizer.MAX_SUBTRACKS else 0
            part_program_map[p_idx] = (prog, sub)
            program_counts[prog] = sub_cnt + 1

        # merged: (measure, position, program, subtrack, priority, kind, data)
        merged: List[Tuple[int, int, int, int, float, str, tuple]] = []

        for part_idx, track in enumerate(data.get('tracks', [])):
            prog, sub = part_program_map[part_idx]
            for n in track.get('notes', []):
                m = n['measure'] - 1
                if m not in measure_starts:
                    continue

                start = measure_starts[m]
                pos = max(0, min(self.grid_size - 1,
                          int(round((n['time'] - start) / ticks_per_pos))))

                # 力度量化
                vel = n.get('velocity', 64)
                vel_level = min(self.velocity_levels - 1,
                                vel // (128 // self.velocity_levels))

                is_grace = n.get('is_grace', False)
                if is_grace:
                    dur = 1  # 倚音占 1 格
                    # PDMX 不区分 acciaccatura / appoggiatura，统一标记 grace
                    merged.append((m, pos, prog, sub, 1.5, 'g',
                                   ('grace', n['pitch'], vel_level, dur)))
                else:
                    dur_ticks = n.get('duration', ticks_per_pos)
                    dur = max(1, min(self.grid_size,
                              int(round(dur_ticks / ticks_per_pos))))
                    merged.append((m, pos, prog, sub, 2, 'n',
                                   (n['pitch'], vel_level, dur)))

        # ── 3.5 轨道注解（PDMX annotation → REMI token） ─────
        # PDMX annotations carry articulation, dynamics, pedal, slur, etc.
        _ARTIC_MAP = {
            'articStaccatoAbove': 'staccato', 'articStaccatoBelow': 'staccato',
            'articAccentAbove': 'accent', 'articAccentBelow': 'accent',
            'articMarcatoAbove': 'marcato',
            'articTenutoAbove': 'tenuto',
            'articStaccatissimoAbove': 'staccato',
            'fermata': 'fermata',
        }
        _ORNAM_IN_ARTIC = {
            'ornamentTrill': 'trill', 'ornamentTremblement': 'mordent',
            'trill': 'trill',
        }
        _DYN_MAP = {
            'pppp': 'pppp', 'ppp': 'ppp', 'pp': 'pp', 'p': 'p',
            'mp': 'mp', 'mf': 'mf', 'f': 'f', 'ff': 'ff', 'fff': 'fff', 'ffff': 'ffff',
            'sfz': 'sfz', 'sfp': 'sfp', 'sf': 'sf', 'fz': 'fz',
            'rf': 'rf', 'rfz': 'rfz', 'sffz': 'sffz', 'sfpp': 'sfpp',
            'fp': 'fp',
        }

        def _ann_end_mp(et):
            for em in sorted(measure_starts.keys(), reverse=True):
                if et >= measure_starts[em]:
                    ep = max(0, min(self.grid_size - 1,
                              int(round((et - measure_starts[em]) / ticks_per_pos))))
                    return em, ep
            return 0, 0

        for part_idx, track in enumerate(data.get('tracks', [])):
            prog, sub = part_program_map[part_idx]
            for ann in track.get('annotations', []):
                ad = ann.get('annotation', {})
                aname = ad.get('name', '')
                asub = ad.get('subtype', '')
                am = ann.get('measure', 1) - 1
                if am not in measure_starts:
                    continue
                atime = ann.get('time', 0)
                apos = max(0, min(self.grid_size - 1,
                          int(round((atime - measure_starts[am]) / ticks_per_pos))))

                if aname == 'Articulation':
                    av = _ARTIC_MAP.get(asub)
                    if av:
                        merged.append((am, apos, prog, sub, 1.0, 'x', (REMITokenizer.ARTIC, av)))
                        continue
                    ov = _ORNAM_IN_ARTIC.get(asub)
                    if ov:
                        merged.append((am, apos, prog, sub, 1.0, 'x', (REMITokenizer.ORNAMENT, ov)))
                elif aname == 'Dynamic':
                    dv = _DYN_MAP.get(asub)
                    if dv:
                        merged.append((am, apos, prog, sub, 1.0, 'x', (REMITokenizer.DYNAMIC, dv)))
                elif aname == 'Tremolo':
                    merged.append((am, apos, prog, sub, 1.0, 'x', (REMITokenizer.ORNAMENT, 'tremolo')))
                elif aname == 'Arpeggio':
                    merged.append((am, apos, prog, sub, 1.0, 'x', (REMITokenizer.ARPEGGIO, None)))
                elif aname == 'PedalSpanner':
                    dur = ad.get('duration', 0)
                    merged.append((am, apos, prog, sub, 1.0, 'x', (REMITokenizer.PEDAL, 'start')))
                    if dur > 0:
                        em, ep = _ann_end_mp(atime + dur)
                        merged.append((em, ep, prog, sub, 1.0, 'x', (REMITokenizer.PEDAL, 'end')))
                elif aname == 'SlurSpanner':
                    dur = ad.get('duration', 0)
                    merged.append((am, apos, prog, sub, 1.0, 'x', (REMITokenizer.SLUR, 'start')))
                    if dur > 0:
                        em, ep = _ann_end_mp(atime + dur)
                        merged.append((em, ep, prog, sub, 1.0, 'x', (REMITokenizer.SLUR, 'end')))
                elif aname == 'OttavaSpanner':
                    if asub in ('8va', '8vb', '15ma', '15mb'):
                        dur = ad.get('duration', 0)
                        merged.append((am, apos, prog, sub, 1.0, 'x', (REMITokenizer.OCTAVE, asub)))
                        if dur > 0:
                            em, ep = _ann_end_mp(atime + dur)
                            merged.append((em, ep, prog, sub, 1.0, 'x', (REMITokenizer.OCTAVE, 'end')))
                elif aname == 'HairPinSpanner':
                    hp = 'cresc' if ad.get('hairpin_type', 0) == 0 else 'dim'
                    merged.append((am, apos, prog, sub, 1.0, 'x', (REMITokenizer.HAIRPIN, hp)))

        # ── 4. 拍号事件 ────────────────────────────────────
        last_ts = None
        for m in range(max_measure + 1):
            ts_str = measure_ts[m]
            if ts_str in REMITokenizer.TIME_SIGNATURES and ts_str != last_ts:
                if m in measure_starts:
                    merged.append((m, 0, 0, 0, 0, 'x',
                                   (REMITokenizer.TIMESIG, ts_str)))
                    last_ts = ts_str

        # ── 5. 速度事件 ──────────────────────────────────────
        # 只保留实际变化的非重复 tempo
        last_qpm = None
        for tempo_ev in data.get('tempos', []):
            t = tempo_ev['time']
            qpm_raw = round(tempo_ev['qpm'])
            qpm = max(30, min(240, (qpm_raw // 10) * 10))
            if qpm == last_qpm:
                continue
            last_qpm = qpm

            # 找到该时间对应的小节
            t_measure = 0
            for m_idx in sorted(measure_starts.keys(), reverse=True):
                if t >= measure_starts[m_idx]:
                    t_measure = m_idx
                    break
            merged.append((t_measure, 0, 0, 0, 0.5, 'x',
                           (REMITokenizer.TEMPO, qpm)))

        # ── 5.5 拍位事件 ──────────────────────────────────────
        # 跳过存在反复段（measure 编号重复）的文件，避免 beat 计混乱
        has_dup_measure = False
        seen_m = set()
        for bl in sorted(barlines, key=lambda x: x['time']):
            bm = bl['measure']
            if bm in seen_m:
                has_dup_measure = True
                break
            seen_m.add(bm)

        beats_data = data.get('beats', [])
        if beats_data and not has_dup_measure:
            # 按顺序遍历 barlines 构建顺序小节列表，匹配每一拍的归属小节
            seq_barlines = sorted(
                [(bl['measure'] - 1, bl['time']) for bl in barlines],
                key=lambda x: x[1],
            )
            sorted_beats = sorted(beats_data, key=lambda x: x['time'])
            bar_idx = 0
            beat_count = 0
            for b in sorted_beats:
                b_time = b['time']
                while bar_idx + 1 < len(seq_barlines) and b_time >= seq_barlines[bar_idx + 1][1]:
                    bar_idx += 1
                    beat_count = 0
                if bar_idx >= len(seq_barlines):
                    break
                start = seq_barlines[bar_idx][1]
                if b_time < start:
                    continue
                beat_count += 1
                pos = max(0, min(self.grid_size - 1,
                          int(round((b_time - start) / ticks_per_pos))))
                if beat_count <= self.tokenizer.MAX_BEATS:
                    m = seq_barlines[bar_idx][0]
                    merged.append((m, pos, 0, 0, 0.6, 'x',
                                   (REMITokenizer.BEAT, beat_count)))

        # ── 5.6 反复事件 ──────────────────────────────────────
        for bl in barlines:
            m = bl['measure'] - 1
            if m not in measure_starts:
                continue
            if bl.get('subtype') == 'start-repeat':
                merged.append((m, 0, 0, 0, 0.8, 'x',
                               (REMITokenizer.REPEAT, 'start')))
            elif bl.get('subtype') == 'end-repeat':
                merged.append((m, 0, 0, 0, 0.8, 'x',
                               (REMITokenizer.REPEAT, 'end')))

        # ── 5.7 Rest 生成（拍位无音符的空位） ─────────────────
        occupied_ranges: Dict[int, List[Tuple[int, int]]] = {}
        for item in merged:
            kd = item[5]
            if kd in ('n', 'g'):
                m_idx = item[0]
                start = item[1]
                data = item[6]
                # 'n' data = (pitch, vel, dur), 'g' data = ('grace', pitch, vel, dur)
                dur = data[-1] if data else 1
                occupied_ranges.setdefault(m_idx, []).append((start, start + dur))

        def _pos_occupied(m: int, pos: int, span: int) -> bool:
            for s, e in occupied_ranges.get(m, []):
                if s < pos + span and e > pos:
                    return True
            return False

        for m in range(max_measure + 1):
            ts_str = measure_ts.get(m, '4/4')
            parts_ts = ts_str.split('/')
            num, den = int(parts_ts[0]), int(parts_ts[1])
            beat_int = 4.0 / den
            bspace = max(1, int(round(beat_int / self.quarter_per_position)))
            for bn in range(num):
                bp = bn * bspace
                if bp < self.grid_size:
                    dur = min(bspace, self.grid_size - bp)
                    if not _pos_occupied(m, bp, dur):
                        merged.append((m, bp, 0, 0, 2.5, 'r', (dur,)))

        # ── 6. 排序 ──────────────────────────────────────────
        merged.sort(key=lambda x: (x[0], x[1], x[2], x[3], x[4]))
        merged = self._voice_split_piano(merged)
        return self._assemble_events(merged, tonic_midi, key_changes, key_name)


class MIDIToREMI(_BaseREMI):
    """MIDI → REMI 转换器。

    用 music21 解析 MIDI 文件，提取音符骨架（音高/力度/时值/拍号/调号/
    速度/拍位/乐器），不生成表现力标记。

    支持 Standard MIDI File Type 0（单轨）和 Type 1（多轨）。
    """

    _DRUM_PROGRAMS = set(range(112, 128))

    def convert(self, file_path: str, collect_metadata: bool = False):
        """解析 MIDI 文件并转换为 REMI token ID 列表。

        W4.11: **唯一权威的 MIDI → REMI 实现是 `FastMIDIToREMI`**
        （`chopinote_dataset/fast_converter.py`，生产链路
        `scripts/preprocess/run_fast_preprocess.py` 用的就是它）。
        这道 music21 路径（`_convert_score` / `_score_to_events`）与
        fast 版在同一份 MIDI 上产出的 token 流实测完全不同 —— 同一首
        `rac_op23_5.mid`：music21 路径 19922 token（`<Position>` 1229、
        `<Tempo>` 1431、无 `<Beat>`），fast 路径 15071 token（`<Position>`
        983、`<Beat>` 340、`<Pedal>` 264）。两套 token 分布进了训练语料，
        就是两套互不相容的 REMI 方言。
        这里直接委托给 fast 实现，保证同一个文件只有一种 token 输出。
        `convert_score(score)` 仍保留（PDMX / 内存中的 Score 走那条路，
        不属于 MIDI 文件转换）。
        """
        if not os.path.exists(file_path):
            logger.error(f"File not found: {file_path}")
            return [], {}

        from .fast_converter import FastMIDIToREMI
        return FastMIDIToREMI(
            grid_size=self.grid_size,
            velocity_levels=self.velocity_levels,
        ).convert(file_path, collect_metadata=collect_metadata)

    def convert_music21(self, file_path: str, collect_metadata: bool = False):
        """music21 解析路径（仅作对照/回归用，非权威实现）。"""
        if not os.path.exists(file_path):
            logger.error(f"File not found: {file_path}")
            return [], {}

        try:
            score = converter.parse(file_path)
        except Exception as e:
            logger.error(f"Failed to parse MIDI {file_path}: {e}")
            return [], {}

        return self._convert_score(score, file_path, collect_metadata)

    def convert_score(self, score, collect_metadata: bool = False):
        """转换已解析的 music21 Score 对象。"""
        return self._convert_score(score, None, collect_metadata)

    def _convert_score(self, score, file_path=None, collect_metadata=False):
        events = self._score_to_events(score)
        if collect_metadata:
            extra_meta = {
                'num_notes': sum(1 for e in events if e[0] == REMITokenizer.NOTE_ON),
                'source_format': 'midi',
            }
            return self._tokenize_events(events, collect_metadata=True, **extra_meta)
        return self._tokenize_events(events, collect_metadata=False)

    def _score_to_events(self, score) -> List[Tuple[str, Optional[Any]]]:
        """music21 Score → REMI 事件列表（骨架模式，无表现力标记）。"""
        parts = list(score.parts)
        if not parts:
            return []

        # ── 检测 MIDI 类型 ──────────────────────────────────────
        midi_type = getattr(score, 'midiType', 1)
        if midi_type == 2:
            logger.warning("MIDI Type 2 detected, skipping (unsupported)")
            return []

        # ── 调号提取 ──────────────────────────────────────────
        from music21 import key
        key_name: Optional[str] = None
        key_objs = score.flatten().getElementsByClass(key.Key)
        if key_objs:
            k = key_objs[0]
            key_name = k.tonic.name.replace('-', 'b') + ('m' if k.mode == 'minor' else '')
        # tonic_name_to_midi looks up a bare pitch name; a minor key name
        # such as 'Am' misses the table and silently falls back to C (60),
        # transposing the whole piece. Strip the mode first.
        tonic_midi = tonic_name_to_midi(_key_name_to_tonic(key_name))
        # ──────────────────────────────────────────────────────

        # ── 分段调性检测（Anticipate 用）───────────────────
        key_changes: List[Tuple[int, str]] = []
        try:
            key_changes = _key_changes_by_measure(score)
        except Exception as e:  # noqa: BLE001
            logger.warning("分段调性检测失败，仅使用初始调性: %s", e)
        # ──────────────────────────────────────────────────────

        # 构建 part → (program, subtrack) 映射，跳过鼓轨
        program_counts: Dict[int, int] = {}
        part_program_map: Dict[int, Tuple[int, int]] = {}
        valid_part_indices = set()

        for p_idx, part in enumerate(parts):
            instr_objs = list(part.flatten().getElementsByClass(instrument.Instrument))
            prog = (instr_objs[0].midiProgram
                    if instr_objs and instr_objs[0].midiProgram is not None
                    else 0)
            if prog in self._DRUM_PROGRAMS:
                continue
            sub_cnt = program_counts.get(prog, 0)
            sub = sub_cnt if sub_cnt < self.tokenizer.MAX_SUBTRACKS else 0
            part_program_map[p_idx] = (prog, sub)
            program_counts[prog] = sub_cnt + 1
            valid_part_indices.add(p_idx)

        if not part_program_map:
            return []

        # 收集事件、音符、休止符
        extra: List[Tuple[int, int, int, str, Optional[Any]]] = []
        all_notes: List[Tuple[int, int, int, int, int, int]] = []
        all_rests: List[Tuple[int, int, int, int]] = []
        all_grace_notes: List[Tuple[int, int, int, str, int, int, int]] = []
        last_timesig: Optional[str] = None

        for part_idx, part in enumerate(parts):
            if part_idx not in valid_part_indices:
                continue

            extra.extend(_collect_pedal_events(
                part, part_idx, self.quarter_per_position, self.grid_size))

            for measure_idx, measure in enumerate(part.getElementsByClass('Measure')):
                measure_dur = measure.duration.quarterLength
                if measure_dur <= 0:
                    continue

                positions_in_measure = max(1, int(measure_dur / self.quarter_per_position))
                flat = measure.flatten()

                # ── 非音符标记 ──────────────────────────────────
                for elem in flat:
                    pos = min(self.grid_size - 1,
                              min(positions_in_measure - 1,
                                  int(round(elem.offset / self.quarter_per_position))))

                    if isinstance(elem, tempo.MetronomeMark):
                        if elem.number is None:
                            continue
                        bpm = int(round(max(30, min(240, elem.number))))
                        bpm = (bpm // 10) * 10
                        extra.append((measure_idx, 0, part_idx,
                                      REMITokenizer.TEMPO, bpm))

                    elif isinstance(elem, meter.TimeSignature):
                        ts_str = f'{elem.numerator}/{elem.denominator}'
                        if ts_str in REMITokenizer.TIME_SIGNATURES and ts_str != last_timesig:
                            extra.append((measure_idx, 0, part_idx,
                                          REMITokenizer.TIMESIG, ts_str))
                            last_timesig = ts_str

                # ── 音符提取 ────────────────────────────────────
                for elem in flat.notesAndRests:
                    offset = elem.offset
                    pos = min(self.grid_size - 1,
                              min(positions_in_measure - 1,
                                  int(round(offset / self.quarter_per_position))))

                    if isinstance(elem, note.Rest):
                        dur_positions = max(1, min(self.grid_size,
                                                   int(round(elem.quarterLength / self.quarter_per_position))))
                        all_rests.append((measure_idx, pos, part_idx, dur_positions))
                        continue

                    if isinstance(elem, note.Note):
                        pitches = [elem.pitch.midi]
                    elif isinstance(elem, chord.Chord):
                        pitches = [n.pitch.midi for n in elem.notes]
                    else:
                        continue

                    vel = int(elem.volume.velocity) if elem.volume.velocity else 64
                    vel_level = min(self.velocity_levels - 1,
                                    vel // (128 // self.velocity_levels))

                    dur_positions = max(1, min(self.grid_size,
                                               int(round(elem.quarterLength / self.quarter_per_position))))

                    # Grace note detection (short-note heuristic)
                    is_grace = getattr(elem.duration, 'isGrace', False) or \
                        elem.quarterLength < 0.25 * self.quarter_per_position
                    if is_grace:
                        for p in pitches:
                            all_grace_notes.append((measure_idx, pos, part_idx, 'grace',
                                                    p, vel_level, 1))
                        continue

                    for p in pitches:
                        all_notes.append((measure_idx, pos, part_idx, p, vel_level, dur_positions))

                # ── 拍位标记（仅第一个有效 part，避免重复）─────
                if part_idx == min(valid_part_indices):
                    num = den = None
                    ts = measure.timeSignature
                    if ts is not None:
                        num, den = ts.numerator, ts.denominator
                    elif last_timesig is not None:
                        parts_ts = last_timesig.split('/')
                        num, den = int(parts_ts[0]), int(parts_ts[1])
                    if num is not None and den is not None:
                        beat_interval = 4.0 / den
                        beat_spacing = max(1, int(round(beat_interval / self.quarter_per_position)))
                        for beat_num in range(num):
                            beat_pos = beat_num * beat_spacing
                            if beat_pos < positions_in_measure and beat_pos < self.grid_size and beat_num < self.tokenizer.MAX_BEATS:
                                extra.append((measure_idx, beat_pos, part_idx,
                                              REMITokenizer.BEAT, beat_num + 1))

        if not all_notes and not extra:
            return []

        merged: List[Tuple[int, int, int, int, float, str, tuple]] = []

        for m_idx, pos, p_idx, ttype, val in extra:
            priority = 0 if ttype == REMITokenizer.TIMESIG else 1
            prog, sub = part_program_map[p_idx]
            merged.append((m_idx, pos, prog, sub, priority, 'x', (ttype, val)))
        for m_idx, pos, p_idx, p, vl, dr in all_notes:
            prog, sub = part_program_map[p_idx]
            merged.append((m_idx, pos, prog, sub, 2, 'n', (p, vl, dr)))
        for m_idx, pos, p_idx, dr in all_rests:
            prog, sub = part_program_map[p_idx]
            merged.append((m_idx, pos, prog, sub, 2.5, 'r', (dr,)))
        for m_idx, pos, p_idx, gn_type, gn_pitch, gn_vel, gn_dur in all_grace_notes:
            prog, sub = part_program_map[p_idx]
            merged.append((m_idx, pos, prog, sub, 1.5, 'g',
                           (gn_type, gn_pitch, gn_vel, gn_dur)))

        merged.sort(key=lambda x: (x[0], x[1], x[2], x[3], x[4]))
        merged = self._voice_split_piano(merged)
        return self._assemble_events(merged, tonic_midi, key_changes, key_name)

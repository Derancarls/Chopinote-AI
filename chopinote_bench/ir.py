"""Chopinote Bench 自有乐谱 IR 与 MusicXML 解析（**自包含**）。

为什么 bench 要有自己的 IR 而不是 import ``chopinote_abc.parser``：

- bench 是**公开评测标准**，必须能独立安装/运行，不依赖仓库内其他包；
- 主体的 parser 随模型迭代，一旦语义变化就会悄悄改变 bench 分数
  （v0.4.3 修拍号/调号提取 bug 时，bench 的 L4 ``key_match`` 就从「恒为真」
  变成真的在比较）——bench 的指标定义必须由 bench 自己冻结。

本模块仍用 music21 做底层 MusicXML 解析（music21 是第三方通用库，不是本仓库
代码），但输出的是 bench 自己的 ``Score/Measure/Note`` dataclass。

字段与 ``chopinote_abc.parser`` 的同名结构保持**数值语义一致**（这样历史
评测结果的含义不变），但 bench 自己维护这份实现，主体改动不影响它。

数值约定（与 ``chopinote_abc.parser`` 一致，勿改）：
- ``pitch``：MIDI 音高，``None`` = 休止
- ``onset`` / ``duration``：**以四分音符为单位**（4/4 的 1 拍 = 1.0）
  *怎么算出来的*：music21 的 offset/quarterLength 先除以 ``beat_unit
  = denominator / 4`` 归一化，再乘回来？看实现——实际结果是四分音符单位
  （详见 ``_extract_note_data`` 与 ``_convert_score`` 两处相消）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


# ── 数据结构（bench 自有，字段与主体 parser 同名同义）──────────


@dataclass
class Note:
    """一个音符或休止符。"""
    pitch: int | None
    onset: float
    duration: float
    duration_ticks: int
    velocity: int
    voice: int
    staff: int
    is_rest: bool
    is_tie_start: bool
    is_tie_stop: bool
    articulation: list[str] = field(default_factory=list)
    tuplet_start: bool = False
    tuplet_stop: bool = False
    grace: str | None = None


@dataclass
class Measure:
    """一个小节。"""
    number: int
    time_signature: tuple[int, int]
    key_signature: str
    key_fifths: int
    mode: str
    notes: list[Note] = field(default_factory=list)
    duration_ticks: int = 0
    has_pickup: bool = False


@dataclass
class Score:
    """一份乐谱。"""
    measures: list[Measure]
    title: str = ""
    composer: str = ""
    tempo: int | None = None
    programs: list[int] = field(default_factory=list)


# ── 解析入口（music21 延迟导入：IR dataclass 纯 Python，可在无 music21 环境使用）──


def _m21():
    """延迟导入 music21（只有真正解析乐谱时才需要）。"""
    import music21
    return music21


def parse_musicxml(path: str | Path) -> Score:

    """解析 MusicXML 文件，返回 bench 自己的 ``Score``。

    Raises:
        FileNotFoundError: 文件不存在
        ValueError: music21 解析失败
    """
    m21 = _m21()
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"文件不存在: {path}")
    try:
        m21_score = m21.converter.parse(str(path))
    except Exception as e:  # noqa: BLE001
        raise ValueError(f"music21 解析失败: {e}") from e
    return _convert_score(m21_score)


def parse_musicxml_string(xml_str: str) -> Score:

    """从 MusicXML 字符串解析（测试/调试用）。"""
    m21 = _m21()
    try:
        m21_score = m21.converter.parse(xml_str)
    except Exception as e:  # noqa: BLE001
        raise ValueError(f"music21 解析失败: {e}") from e
    return _convert_score(m21_score)


# ── 内部实现 ─────────────────────────────────────────────────


def _convert_score(m21_score: music21.stream.Score) -> Score:

    """m21.Score → bench Score。

    与 ``chopinote_abc.parser._convert_score`` 的行为保持一致：
    逐 part、逐小节收集音符；拍号/调号按小节号继承当前值。
    """
    m21 = _m21()
    parts = list(m21_score.parts)
    if not parts:
        return Score(measures=[])

    title = _get_metadata(m21_score, "movementName") or _get_metadata(
        m21_score, "title") or ""
    composer = _get_metadata(m21_score, "composer") or ""
    tempo = _extract_tempo(m21_score)
    programs = _extract_programs(parts)

    all_parts_notes: dict[int, list] = {}
    measure_keys: dict[int, dict] = {}

    for part_idx, part in enumerate(parts):
        staff_idx = part_idx + 1  # 1-based

        time_sigs = _get_time_signatures(part)
        key_sigs = _get_key_signatures(part)

        current_time_sig = (4, 4)
        current_key_sig = "C"
        current_key_fifths = 0
        current_mode = "major"

        for m21_measure in part.getElementsByClass(m21.stream.Measure):
            mn = m21_measure.number or 0
            if mn <= 0 and m21_measure.duration.quarterLength == 0:
                continue  # 跳过隐式小节

            if mn in time_sigs:
                current_time_sig = time_sigs[mn]
            if mn in key_sigs:
                current_key_sig, current_key_fifths, current_mode = key_sigs[mn]

            if mn not in measure_keys:
                measure_keys[mn] = {
                    "time_sig": current_time_sig,
                    "key_sig": current_key_sig,
                    "key_fifths": current_key_fifths,
                    "mode": current_mode,
                    "has_pickup": _is_pickup_measure(m21_measure),
                }

            offset_map = _build_offset_map(m21_measure)

            for m21_note in m21_measure.flatten().notesAndRests:
                if m21_note.isChord:
                    for chord_note in m21_note.notes:
                        note_data = _extract_note_data(
                            chord_note, staff_idx, current_time_sig, offset_map)
                        if note_data:
                            all_parts_notes.setdefault(mn, []).append(note_data)
                else:
                    note_data = _extract_note_data(
                        m21_note, staff_idx, current_time_sig, offset_map)
                    if note_data:
                        all_parts_notes.setdefault(mn, []).append(note_data)

    measures = []
    for mn in sorted(measure_keys.keys()):
        mk = measure_keys[mn]
        ts = mk["time_sig"]
        beat_unit = ts[1] / 4.0  # 4/4 → 1.0, 6/8 → 0.75

        measure_notes = []
        for note_data in all_parts_notes.get(mn, []):
            measure_notes.append(Note(
                pitch=note_data["pitch"],
                onset=note_data["onset"] * beat_unit,
                duration=note_data["duration"] * beat_unit,
                duration_ticks=note_data["duration_ticks"],
                velocity=note_data["velocity"],
                voice=note_data["voice"],
                staff=note_data["staff"],
                is_rest=note_data["is_rest"],
                is_tie_start=note_data["is_tie_start"],
                is_tie_stop=note_data["is_tie_stop"],
                articulation=note_data["articulation"],
                tuplet_start=note_data["tuplet_start"],
                tuplet_stop=note_data["tuplet_stop"],
                grace=note_data["grace"],
            ))

        # 小节总 tick 数：取任一小节（原实现用循环最后一个的 m21_measure）
        duration_ticks = 0
        for part in parts:
            found = False
            for mm in part.getElementsByClass(m21.stream.Measure):
                if (mm.number or 0) == mn:
                    duration_ticks = _measure_duration_ticks(mm)
                    found = True
                    break
            if found:
                break

        measures.append(Measure(
            number=mn,
            time_signature=ts,
            key_signature=mk["key_sig"],
            key_fifths=mk["key_fifths"],
            mode=mk["mode"],
            notes=measure_notes,
            duration_ticks=duration_ticks,
            has_pickup=mk["has_pickup"],
        ))

    return Score(
        measures=measures,
        title=title,
        composer=composer,
        tempo=tempo,
        programs=programs,
    )


# ── 辅助函数 ─────────────────────────────────────────────────


def _midi_pitch(n: music21.note.Note) -> int:
    return n.pitch.midi


def _extract_tempo(m21_score: music21.stream.Score) -> int | None:

    m21 = _m21()
    for el in m21_score.flatten().getElementsByClass(
            m21.tempo.MetronomeMark):
        if el.number:
            return int(round(el.number))
    return None


def _extract_programs(parts: list) -> list[int]:

    m21 = _m21()
    programs = []
    for part in parts:
        for instr in part.getElementsByClass(m21.instrument.Instrument):
            if instr.midiProgram is not None:
                programs.append(instr.midiProgram)
            elif instr.midiChannel is not None:
                programs.append(instr.midiChannel)
    return programs


def _get_time_signatures(part: music21.stream.Part) -> dict[int, tuple]:

    """小节号 → 拍号。

    必须用 ``flatten()`` 递归取 —— music21 10.x 的 ``getElementsByClass``
    不递归，而 TimeSignature 在 Measure 内部，直接查会返回 0 个、拍号恒为
    (4,4)。
    """
    m21 = _m21()
    result = {}
    for ts in part.flatten().getElementsByClass(m21.meter.TimeSignature):
        m = ts.measureNumber
        if m is not None:
            result[m] = (ts.numerator, ts.denominator)
    return result


def _get_key_signatures(part: music21.stream.Part) -> dict[int, tuple]:

    """小节号 → (调性名称, fifths, mode)。

    同样要 ``flatten()``。music21 10.x 的 ``KeySignature.asKey()`` 对 0 个
    升号永远返回 C major（关系小调丢失），且 ``Key`` 没有 ``tonicPitchName``；
    解析带 ``<mode>minor</mode>`` 的文件时返回的是 ``Key`` 对象，优先取它的
    ``tonic``/``mode``。
    """
    m21 = _m21()
    result = {}
    for ks in part.flatten().getElementsByClass(m21.key.KeySignature):
        m = ks.measureNumber
        if m is not None:
            if isinstance(ks, m21.key.Key):
                key_obj = ks
            else:
                key_obj = ks.asKey()
            tonic_obj = getattr(key_obj, "tonic", None)
            name = (getattr(tonic_obj, "name", None)
                    or str(tonic_obj) or "C")
            mode = ("major"
                    if getattr(key_obj, "mode", "major") == "major"
                    else "minor")
            result[m] = (f"{name}_{mode}", ks.sharps, mode)
    return result


def _build_offset_map(m21_measure: music21.stream.Measure) -> dict:
    offset_map = {}
    for el in m21_measure.flatten().notesAndRests:
        offset_map[el] = el.offset
    return offset_map


def _extract_note_data(m21_el, staff_idx: int, time_sig: tuple[int, int],
                       offset_map: dict) -> dict | None:
    """music21 音符/和弦音 → bench Note 的原始数据。

    注意 ``onset``/``duration`` 的归一化：music21 的 offset 以四分音符计，
    这里除以 ``beat_unit = denominator / 4`` 先「变成拍」，上层再乘回
    ``beat_unit`` —— 两处相消，最终仍是四分音符单位（与主体 parser 一致）。
    """
    m21 = _m21()
    is_rest = isinstance(m21_el, m21.note.Rest)
    if is_rest and hasattr(m21_el, "style") and m21_el.style.hideObjectOnPrint:
        return None

    voice = getattr(m21_el, "voice", None) or 1
    if not isinstance(voice, int):
        try:
            voice = int(voice)
        except (ValueError, TypeError):
            voice = 1

    staff_info = getattr(m21_el, "staff", None)
    if staff_info is not None:
        staff = int(staff_info)
    else:
        staff = staff_idx

    pitch = None
    if not is_rest:
        try:
            pitch = _midi_pitch(m21_el)
        except Exception:  # noqa: BLE001
            pitch = None

    qtr_duration = m21_el.duration.quarterLength
    onset = offset_map.get(m21_el, 0.0)

    velocity = 64
    if not is_rest:
        try:
            velocity = m21_el.volume.velocity
            velocity = 64 if velocity is None else int(velocity)
        except Exception:  # noqa: BLE001
            velocity = 64

    articulations = []
    if not is_rest:
        try:
            for art in m21_el.articulations:
                art_name = type(art).__name__.lower()
                name_map = {
                    "staccato": "staccato", "accent": "accent",
                    "tenuto": "tenuto", "marcato": "marcato",
                    "strongaccent": "accent",
                    "staccatissimo": "staccato",
                    "spiccato": "spiccato",
                    "articulation": "articulation",
                }
                articulations.append(name_map.get(art_name, art_name))
        except Exception:  # noqa: BLE001
            pass

    is_tie_start = False
    is_tie_stop = False
    if not is_rest:
        tie_attr = m21_el.tie
        if tie_attr is not None:
            ties = tie_attr if isinstance(tie_attr, (list, tuple)) else [tie_attr]
            for tie in ties:
                if tie.type == "start":
                    is_tie_start = True
                elif tie.type == "stop":
                    is_tie_stop = True

    tuplet_start = False
    tuplet_stop = False
    if hasattr(m21_el, "duration"):
        dur = m21_el.duration
        if dur.tuplets:
            for tup in dur.tuplets:
                if tup.type == "start":
                    tuplet_start = True
                elif tup.type == "stop":
                    tuplet_stop = True

    grace = None
    if hasattr(m21_el, "duration") and m21_el.duration.isGrace:
        grace = ("acciaccatura" if getattr(m21_el, "slash", False)
                 else "appoggiatura")

    beat_unit = time_sig[1] / 4.0

    return {
        "pitch": pitch,
        "onset": onset / beat_unit,
        "duration": qtr_duration / beat_unit,
        "duration_ticks": int(qtr_duration * 480 * beat_unit),
        "velocity": velocity,
        "voice": voice,
        "staff": staff,
        "is_rest": is_rest,
        "is_tie_start": is_tie_start,
        "is_tie_stop": is_tie_stop,
        "articulation": articulations,
        "tuplet_start": tuplet_start,
        "tuplet_stop": tuplet_stop,
        "grace": grace,
    }


def _is_pickup_measure(m21_measure: music21.stream.Measure) -> bool:
    return getattr(m21_measure, "isPickup", False) or (
        m21_measure.duration.quarterLength > 0
        and m21_measure.paddingLeft is not None)


def _measure_duration_ticks(m21_measure: music21.stream.Measure) -> int:
    return int(m21_measure.duration.quarterLength * 480)


def _get_metadata(m21_score: music21.stream.Score, key: str) -> str:
    try:
        md = m21_score.metadata
        if md is None:
            return ""
        val = getattr(md, key, None)
        if callable(val):
            val = val()
        return str(val) if val else ""
    except Exception:  # noqa: BLE001
        return ""

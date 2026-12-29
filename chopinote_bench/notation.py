"""Score → ABC 文本（给 LLM 裁判的输入）。

为什么用 ABC 而不是原始 MusicXML：
- ABC 紧凑、可读、token 少 —— LLM 能真正「读」它
- MusicXML 的 XML 标签会吃掉大量 token，且容易让模型迷失在结构里

**有损**（明确记录）：
- 丢弃 velocity / articulation / grace / dynamics / 连音线
- 时值按十六分音符量化（最小 1 个单位）
- 多声部用 ``V:1`` / ``V:2`` 分声部（每个 (staff, voice) 一个 V 声部）

格式：``X:1`` / ``T:`` / ``M:`` / ``K:`` / ``L:1/16``，每小节以 ``|`` 分隔，
最后以 ``|]`` 结束。八度规则：``C`` = C4、``c`` = C5、``C,`` = C3。
"""

from __future__ import annotations

_EPS = 1e-6
_LETTERS = ("C", "C", "D", "D", "E", "F", "F", "G", "G", "A", "A", "B")
# 音级 → (字母, 变音号)  0=C, 1=C#, 2=D, 3=Eb, 4=E, 5=F, 6=F#, 7=G, 8=Ab, 9=A, 10=Bb, 11=B
_PC_TO_ABC = {
    0: ("C", ""), 1: ("C", "^"), 2: ("D", ""), 3: ("E", "_"),
    4: ("E", ""), 5: ("F", ""), 6: ("F", "^"), 7: ("G", ""),
    8: ("A", "_"), 9: ("A", ""), 10: ("B", "_"), 11: ("B", ""),
}


def midi_to_abc_pitch(midi: int) -> str:
    """MIDI 音高 → ABC 记谱（含八度记号）。

    ABC 八度规则：C4 = ``C``；C5 = ``c``；C3 = ``C,``；C6 = ``c'``。
    实现按 C 的基准：``C`` 表示 C4（midi 60）。
    """
    midi = int(midi)
    pc = midi % 12
    letter, accidental = _PC_TO_ABC[pc]
    octave = midi // 12 - 1          # C4 = 60 → octave 4

    # 八度记号：octave 4 → 大写无后缀；5 → 小写；3 → 大写加 ,
    if octave == 4:
        base = letter
    elif octave == 5:
        base = letter.lower()
    elif octave > 5:
        base = letter.lower() + "'" * (octave - 5)
    else:
        base = letter + "," * (4 - octave)
    return accidental + base


def _duration_to_abc(units: int) -> str:
    """时值（十六分单位）→ ABC 记谱。

    ABC 里 ``L:1/16`` 表示默认单位是十六分音符：unit=1 省略数字，
    unit=2 为 ``2``，unit=4 为 ``4`` ... 更短（0.5）用除法记号。
    """
    units = max(1, int(units))
    if units == 1:
        return ""
    return str(units)


def _bar_notes(measure) -> list[tuple[float, int, float, int, int]]:
    """(onset, pitch, duration, staff, voice) 列表（仅非休止）。"""
    out = []
    for n in getattr(measure, "notes", []) or []:
        if n.is_rest or n.pitch is None:
            continue
        out.append((float(n.onset), int(n.pitch), float(n.duration),
                    int(getattr(n, "staff", 1) or 1),
                    int(getattr(n, "voice", 1) or 1)))
    return out


def score_to_abc(score, max_bars: int | None = None,
                 title: str = "Chopinote Bench") -> str:
    """把 bench 的 ``Score``（``chopinote_bench.ir``）渲染成 ABC 文本（有损）。"""
    measures = list(getattr(score, "measures", []) or [])
    if max_bars is not None:
        measures = measures[:max_bars]

    lines: list[str] = ["X:1", f"T:{title}"]
    if measures:
        ts = getattr(measures[0], "time_signature", (4, 4))
        lines.append(f"M:{ts[0]}/{ts[1]}")
        ks = str(getattr(measures[0], "key_signature", "C_major") or "C_major")
        tonic = ks.split("_")[0]
        mode = "m" if (getattr(measures[0], "mode", "major") == "minor"
                       or ks.endswith("m")) else ""
        lines.append(f"K:{tonic}{mode}")
    lines.append("L:1/16")
    lines.append("")

    # 所有出现过的 (staff, voice)
    keys = sorted({(int(getattr(n, "staff", 1) or 1),
                    int(getattr(n, "voice", 1) or 1))
                   for m in measures for n in m.notes
                   if not n.is_rest and n.pitch is not None})
    if not keys:
        # 整首无音符 → 仍然输出每小节整小节休止（Z），不要只留一个空行
        for _m in measures:
            lines.append("Z |")
        lines.append("|]")
        return "\n".join(lines) + "\n"

    # 量化到十六分单位（quarterLength=0.25 → 1 unit）
    def _units(q: float) -> int:
        return max(1, int(round(float(q) * 4.0)))

    for idx, (staff, voice) in enumerate(keys, start=1):
        lines.append(f"V:{idx}  {staff}/{voice}")
        for m in measures:
            notes = _bar_notes(m)
            items = [(o, p, d) for (o, p, d, st, v) in notes
                     if (st, v) == (staff, voice)]
            if not items:
                lines.append("Z |")       # 整小节休止
                continue
            items.sort(key=lambda t: (t[0], t[1]))
            parts: list[str] = []
            cursor = 0.0
            i = 0
            while i < len(items):
                onset, pitch, dur = items[i]
                if onset > cursor + _EPS:
                    gap_units = _units(onset - cursor)
                    parts.append(f"z{_duration_to_abc(gap_units)}")
                # W4.10: 同一 onset 的多个音是**和弦**，必须写成 `[CEG]`。
                # 旧实现逐个顺序写出 → ABC 里读成琶音，L5 judge 看到的是
                # 分散的音符而不是和弦，评分失真。
                j = i
                chord_pitches: list[int] = []
                while j < len(items) and abs(items[j][0] - onset) <= _EPS:
                    chord_pitches.append(items[j][1])
                    j += 1
                units = _units(dur)
                dur_str = _duration_to_abc(units)
                if len(chord_pitches) == 1:
                    parts.append(midi_to_abc_pitch(chord_pitches[0]) + dur_str)
                else:
                    chord_pitches.sort()
                    parts.append(
                        '[' + ''.join(midi_to_abc_pitch(p)
                                      for p in chord_pitches) + ']' + dur_str)
                cursor = max(cursor, onset + dur)
                i = j
            parts.append("|")
            lines.append(" ".join(parts))
        lines.append("|]")
    return "\n".join(lines) + "\n"


def score_to_summary(score) -> str:
    """纯文本摘要（ABC 失败时的 fallback，也给 LLM 补充上下文）。"""
    measures = list(getattr(score, "measures", []) or [])
    if not measures:
        return "empty score"
    first = measures[0]
    n_notes = sum(1 for m in measures for n in m.notes
                  if not n.is_rest and n.pitch is not None)
    pitches = [int(n.pitch) for m in measures for n in m.notes
               if not n.is_rest and n.pitch is not None]
    ts = getattr(first, "time_signature", (4, 4))
    return (
        f"bars={len(measures)} key={getattr(first, 'key_signature', '?')} "
        f"time={ts[0]}/{ts[1]} notes={n_notes} "
        f"pitch_range={min(pitches) if pitches else '-'}..{max(pitches) if pitches else '-'}"
    )

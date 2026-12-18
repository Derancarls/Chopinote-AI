"""规则合成 seed / 参考续写（demo 与测试用，无版权问题）。

用途
----
- **demo 与测试**：在没有真实 seed 库时，跑通全流程（seed → 基线 → 评测）
- **可分发性**：合成内容无版权问题，可随仓库分发
- **对照**：合成 seed 分布是人工的，所以风格连续性等指标只作**方向性参考**

设计：确定性（同一 ``seed_id`` 生成同一内容）。和声进行用固定模板
（大调 I–IV–V–I，小调 i–iv–v–i），织体按 ``texture`` 参数分三类，
密度按 ``density`` 控制。全部落在合法音域与拍容量内。
"""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass
from pathlib import Path

from .seeds import file_sha256
from .version import SEED_BARS

# ── 音阶与和弦模板（音级，0=C）────────────────────────────────
MAJOR_SCALE = (0, 2, 4, 5, 7, 9, 11)
MINOR_SCALE = (0, 2, 3, 5, 7, 8, 10)
# 大调 I–IV–V–I / 小调 i–iv–v–i（根音音级 + 三和弦音程）
MAJOR_PROG = ((0, "maj"), (5, "maj"), (7, "maj"), (0, "maj"))
MINOR_PROG = ((0, "min"), (5, "min"), (7, "min"), (0, "min"))
TRIAD = {"maj": (0, 4, 7), "min": (0, 3, 7)}

# 声部/声部音域（钢琴中音区）
_BASE_MIDI = 60   # C4
_LOW_MIDI = 48    # C3（左手）
_HIGH_MIDI = 72   # C5（右手）


@dataclass
class SeedSpec:
    key: str = "C"
    mode: str = "major"
    time_signature: str = "4/4"
    texture: str = "arpeggio"
    density: str = "medium"

    def strata(self) -> dict:
        return {
            "key": self.key, "mode": self.mode,
            "time_signature": self.time_signature,
            "texture": self.texture, "density": self.density,
        }


def _ts_tuple(time_signature: str) -> tuple[int, int]:
    num, den = time_signature.split("/")
    return int(num), int(den)


def _measure_length_quarters(ts: tuple[int, int]) -> float:
    return ts[0] * 4.0 / ts[1]


def _key_tonic_pc(key: str) -> int:
    names = {"C": 0, "C#": 1, "D": 2, "D#": 3, "E": 4, "F": 5,
             "F#": 6, "G": 7, "G#": 8, "A": 9, "A#": 10, "B": 11}
    return names[key]


def _rng_for(seed_id: str, salt: str = "") -> random.Random:
    h = hashlib.sha256(f"{salt}|{seed_id}".encode("utf-8")).hexdigest()
    return random.Random(int(h[:16], 16))


def _scale_for(mode: str) -> tuple[int, ...]:
    return MAJOR_SCALE if mode == "major" else MINOR_SCALE


def _prog_for(mode: str):
    return MAJOR_PROG if mode == "major" else MINOR_PROG


def _triad_pitches(tonic_pc: int, degree: int, quality: str,
                   base_octave_midi: int) -> list[int]:
    """在给定基准八度生成一个三和弦（MIDI 音高，根音在低位）。"""
    root_pc = (tonic_pc + degree) % 12
    # 找最接近 base 的 root 音高
    root = base_octave_midi + ((root_pc - base_octave_midi) % 12)
    return [root + iv for iv in TRIAD[quality]]


def _notes_for_bar(tonic_pc: int, mode: str, bar_idx: int, spec: SeedSpec,
                   rng: random.Random) -> list[tuple[int, float, float, int, int]]:
    """生成一个小节的 (pitch, onset, duration, staff, voice) 列表。"""
    ts = _ts_tuple(spec.time_signature)
    cap = _measure_length_quarters(ts)
    degree, quality = _prog_for(mode)[bar_idx % 4]
    tri = _triad_pitches(tonic_pc, degree, quality, _BASE_MIDI)
    out: list[tuple[int, float, float, int, int]] = []

    if spec.density == "dense":
        step = 0.5
    elif spec.density == "sparse":
        step = 2.0 if cap >= 2.0 else 1.0
    else:
        step = 1.0
    n_steps = max(1, int(cap / step))

    if spec.texture == "monophonic":
        # 单声部：右手的旋律（和弦音 + 音阶邻近音）
        scale = _scale_for(mode)
        for i in range(n_steps):
            if rng.random() < 0.15 and n_steps > 2:
                continue  # 偶尔休止
            pick = rng.choice(tri) if rng.random() < 0.7 else (
                _BASE_MIDI + tonic_pc + rng.choice(scale))
            out.append((pick + 12, i * step, step, 1, 1))
        return out

    if spec.texture == "chordal":
        # 柱式和弦：每 step 一个三和弦
        for i in range(n_steps):
            for j, p in enumerate(tri):
                out.append((p, i * step, step, 1, 1 + j))
        return out

    # arpeggio：分解和弦（左右手交替，低音+上方分解）
    low_tri = [p - 12 for p in tri]
    if n_steps >= 4:
        for i in range(n_steps):
            if i % 4 == 0:
                out.append((low_tri[0], i * step, step, 2, 1))
            else:
                p = tri[(i - 1) % len(tri)]
                out.append((p, i * step, step, 1, 1))
    else:
        for i in range(n_steps):
            for j, p in enumerate(tri):
                out.append((p, i * step, step, 1, 1 + j))
    return out


def _build_music21_score(spec: SeedSpec, bars: int, seed_id: str,
                         salt: str = "synthetic"):
    """构造 music21 Score（导出 MusicXML 用）。

    按 (staff, voice) 建 Part；每小节一次性建好 Measure 再插入到 Part 的
    正确位置（不走「先插入再替换」那套容易出错的写法）。
    """
    from music21 import (clef, key as m21key, meter, note as m21note,
                         stream)

    rng = _rng_for(seed_id, salt)
    tonic_pc = _key_tonic_pc(spec.key)
    ts = _ts_tuple(spec.time_signature)

    # 每小节按 (staff, voice) 收集 (onset, pitch, dur)
    per_bar: dict[int, dict[tuple[int, int], list[tuple[float, int, float]]]] = {}
    for bar_idx in range(bars):
        notes = _notes_for_bar(tonic_pc, spec.mode, bar_idx, spec, rng)
        grouped: dict[tuple[int, int], list[tuple[float, int, float]]] = {}
        for p, onset, dur, staff, voice in notes:
            grouped.setdefault((staff, voice), []).append((onset, p, dur))
        per_bar[bar_idx + 1] = grouped

    # 所有出现过的 (staff, voice) 组合
    keys = sorted({k for g in per_bar.values() for k in g})

    score = stream.Score()
    for (staff, voice) in keys:
        part = stream.Part()
        part.partName = "Piano"
        part.insert(0, clef.TrebleClef() if staff == 1 else clef.BassClef())
        part.insert(0, m21key.Key(spec.key, spec.mode))
        part.insert(0, meter.TimeSignature(spec.time_signature))
        for bar_no in range(1, bars + 1):
            m = stream.Measure(number=bar_no)
            items = sorted(per_bar[bar_no].get((staff, voice), []),
                           key=lambda t: t[0])
            for onset, pitch, dur in items:
                m.insert(onset, m21note.Note(pitch, quarterLength=dur))
            part.append(m)
        score.insert(0, part)
    return score


def generate_seed(seed_id: str, spec: SeedSpec, bars: int = SEED_BARS):
    """生成一个 seed 乐章（music21 Score，4 小节）。"""
    return _build_music21_score(spec, bars, seed_id, salt="seed")


def generate_continuation(seed_id: str, spec: SeedSpec, bars: int = 32):
    """生成 demo 用的「合成参考续写」（真实续写位置）。"""
    return _build_music21_score(spec, bars, seed_id, salt="reference")


def ir_to_music21(score):
    """把 ``chopinote_abc.parser.Score``（乐谱 IR）转成 music21 流对象。

    基线生成器产生的是 IR（Score/Measure/Note），写出 MusicXML 需要 music21
    流。这里按 ``(staff, voice)`` 建 Part，每小节一个 Measure，``onset`` 作为
    插入偏移。保持拍号/调号、音高、时值。
    """
    from music21 import (clef, key as m21key, meter, note as m21note,
                         stream)

    measures = list(getattr(score, "measures", []) or [])
    if not measures:
        return stream.Score()

    # 每小节按 (staff, voice) 分组
    per_bar: dict[int, dict[tuple[int, int], list[tuple[float, int, float]]]] = {}
    meta_bar: dict[int, tuple] = {}
    for m in measures:
        ts = tuple(getattr(m, "time_signature", (4, 4)) or (4, 4))
        ks = getattr(m, "key_signature", "C_major") or "C_major"
        mode = str(getattr(m, "mode", "major") or "major")
        meta_bar[m.number] = (ts, ks, mode)
        grouped: dict[tuple[int, int], list[tuple[float, int, float]]] = {}
        for n in m.notes:
            if n.is_rest or n.pitch is None:
                continue
            vkey = (int(getattr(n, "staff", 1) or 1),
                    int(getattr(n, "voice", 1) or 1))
            grouped.setdefault(vkey, []).append(
                (float(n.onset), int(n.pitch), float(n.duration)))
        per_bar[m.number] = grouped

    keys = sorted({k for g in per_bar.values() for k in g})
    m21_score = stream.Score()
    for (staff, voice) in keys:
        part = stream.Part()
        part.partName = "Piano"
        part.insert(0, clef.TrebleClef() if staff == 1 else clef.BassClef())
        for m in measures:
            ts, ks, mode = meta_bar[m.number]
            part_measure = stream.Measure(number=m.number)
            # 首小节写拍号/调号（后续小节沿用）
            if m.number == measures[0].number:
                tonic = str(ks).split("_")[0] if ks else "C"
                try:
                    part_measure.insert(0, m21key.Key(tonic, mode))
                except Exception:  # noqa: BLE001
                    pass
                part_measure.insert(0, meter.TimeSignature(f"{ts[0]}/{ts[1]}"))
            items = sorted(per_bar[m.number].get((staff, voice), []),
                           key=lambda t: t[0])
            for onset, pitch, dur in items:
                if onset < 0:
                    onset = 0.0
                if dur <= 0:
                    continue
                part_measure.insert(onset, m21note.Note(pitch, quarterLength=dur))
            part.append(part_measure)
        m21_score.insert(0, part)
    return m21_score


def write_musicxml(score, path: str | Path) -> Path:
    """把乐谱写为 MusicXML 文件（自动建父目录）。

    接受 music21 流对象，或 ``chopinote_abc.parser.Score``（自动转换）。
    """
    from music21 import musicxml, stream

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if not isinstance(score, stream.Stream):
        score = ir_to_music21(score)
    xml = musicxml.m21ToXml.GeneralObjectExporter(score).parse()
    if isinstance(xml, bytes):
        p.write_bytes(xml)
    else:
        p.write_text(str(xml), encoding="utf-8")
    return p


def build_synthetic_library(out_dir: str | Path, n: int = 16,
                            seed: str = "v1.0") -> list[dict]:
    """生成一批合成 seed + manifest.jsonl（+ 隐藏参考，见下）。

    生成的结构::

        out_dir/
        ├── manifest.jsonl          # 公开 seed
        └── synthetic/<seed_id>.musicxml

    Returns: manifest 条目列表。
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    seed_dir = out / "synthetic"
    seed_dir.mkdir(parents=True, exist_ok=True)

    keys = ("C", "G", "D", "A", "F", "Bb".replace("Bb", "A#"),
            "C#", "F#")[:4]
    modes = ("major", "minor")
    times = ("4/4", "3/4", "2/4", "6/8")
    textures = ("arpeggio", "chordal", "monophonic")
    densities = ("medium", "sparse", "dense")

    entries: list[dict] = []
    for i in range(n):
        key = keys[i % len(keys)]
        spec = SeedSpec(
            key=key, mode=modes[(i // len(keys)) % len(modes)],
            time_signature=times[i % len(times)],
            texture=textures[i % len(textures)],
            density=densities[i % len(densities)],
        )
        seed_id = f"syn_{i:04d}"
        score = generate_seed(seed_id, spec)
        path = write_musicxml(score, seed_dir / f"{seed_id}.musicxml")
        entries.append({
            "seed_id": seed_id,
            "source": "synthetic",
            "file": f"synthetic/{seed_id}.musicxml",
            "bars": SEED_BARS,
            "strata": spec.strata(),
            "license": "CC0",
            "attribution": "Chopinote Bench synthetic generator",
            "sha256": file_sha256(path),
            "reference_file": None,
        })

    manifest = out / "manifest.jsonl"
    with open(manifest, "w", encoding="utf-8") as f:
        for e in entries:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    return entries

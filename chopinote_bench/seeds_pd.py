"""从公开领域（PD/CC0）MusicXML 导入 seed（依赖 music21）。

用法::

    python -m chopinote_bench seeds import-pd \\
        --dir <PD 乐谱目录> --out <输出目录> \\
        --license PD --attribution "composer / encoder / source"

只接受**钢琴独奏**（1–2 谱表），逐文件截取前 4 小节作为 seed，写出
``<out>/pd_real/<seed_id>.musicxml`` 与 ``<out>/manifest.jsonl``。

**许可**：本工具不做许可判断 —— 调用方必须确保传入的乐谱是公开领域 /
CC0 / CC-BY，并在 ``--attribution`` 写清来源。``license`` 只能是
``PD`` / ``CC0`` / ``CC-BY-4.0``（与 manifest 校验一致）。
"""

from __future__ import annotations

import json
from pathlib import Path

from .seeds import ALLOWED_LICENSES, file_sha256
from .version import SEED_BARS

_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")


def _strip_4_bars(m21_score, bars: int = SEED_BARS):
    """取前 bars 小节，返回新的 music21 Score。"""
    from music21 import stream

    out = stream.Score()
    for part in m21_score.parts:
        new_part = stream.Part()
        measures = list(part.getElementsByClass("Measure"))[:bars]
        for m in measures:
            new_part.append(m)
        out.insert(0, new_part)
    return out


def _is_piano_solo(m21_score) -> bool:
    """1–2 谱表，且曲目名/声部名像钢琴（键盘）。"""
    parts = list(m21_score.parts)
    if not parts or len(parts) > 2:
        return False
    names = " ".join(
        str(getattr(p, "partName", "") or "") for p in parts).lower()
    # 无 partName 时（很多 MusicXML 没有）允许通过，由调用方负责筛选
    if not names.strip():
        return True
    return any(k in names for k in ("piano", "pianoforte", "keyboard", "klavier"))


def _describe(score) -> dict:
    """从 chopinote_abc.parser.Score 抽 strata（key/mode/ts）。"""
    from .metrics.theory import _is_minor_key, _tonic_pc_of
    ts = getattr(score.measures[0], "time_signature", (4, 4)) if score.measures else (4, 4)
    key = "C"
    mode = "major"
    for m in score.measures:
        ks = getattr(m, "key_signature", None)
        if ks:
            key = _NAMES[_tonic_pc_of(ks)]
            mode = "minor" if _is_minor_key(ks, getattr(m, "mode", None)) else "major"
            break
    # texture / density 不在乐谱里直接可得 —— 用空占位（导入后可由人工补）
    return {
        "key": key, "mode": mode,
        "time_signature": f"{int(ts[0])}/{int(ts[1])}",
        "texture": "monophonic",
        "density": "medium",
    }


def make_seed_from_pd(path: str | Path, *, seed_id: str, license: str,
                      attribution: str, out_dir: str | Path,
                      bars: int = SEED_BARS) -> dict:
    """把一个 MusicXML 转成 seed 文件 + manifest 条目。

    Raises:
        ValueError: 非钢琴独奏 / 小节数不足 / license 非法
    """
    from music21 import converter

    if license not in ALLOWED_LICENSES:
        raise ValueError(f"license 非法: {license}，应为 {ALLOWED_LICENSES}")

    m21_score = converter.parse(str(path))
    if not _is_piano_solo(m21_score):
        raise ValueError(f"非钢琴独奏（parts={len(m21_score.parts)}）: {path}")

    from music21 import stream  # noqa: F401
    measures = list(m21_score.parts[0].getElementsByClass("Measure"))
    if len(measures) < bars:
        raise ValueError(f"小节数不足 {bars}（实际 {len(measures)}）: {path}")

    cut = _strip_4_bars(m21_score, bars=bars)

    out = Path(out_dir)
    seed_dir = out / "pd_real"
    seed_dir.mkdir(parents=True, exist_ok=True)
    dst = seed_dir / f"{seed_id}.musicxml"

    from .synthetic import write_musicxml
    write_musicxml(cut, dst)

    # 解析回 IR 以取 strata
    from .score import load_score
    parsed = load_score(dst)
    strata = _describe(parsed)

    return {
        "seed_id": seed_id,
        "source": "pd_real",
        "file": f"pd_real/{seed_id}.musicxml",
        "bars": bars,
        "strata": strata,
        "license": license,
        "attribution": attribution,
        "sha256": file_sha256(dst),
        "reference_file": None,
    }


def import_pd_folder(src_dir: str | Path, *, out_dir: str | Path,
                     license: str = "PD",
                     attribution: str = "public domain",
                     prefix: str = "pd",
                     max_files: int = 200) -> tuple[list[dict], list[str]]:
    """批量导入一个目录下的 MusicXML。

    Returns: (entries, errors)。errors 是逐文件的拒绝原因（不中断批量）。
    """
    from music21 import converter

    src = Path(src_dir)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    files = sorted(p for p in src.glob("**/*.musicxml"))
    if not files:
        files = sorted(p for p in src.glob("**/*.mxl"))
    files = files[:max_files]

    entries: list[dict] = []
    errors: list[str] = []
    for idx, p in enumerate(files):
        seed_id = f"{prefix}_{idx:04d}"
        try:
            entry = make_seed_from_pd(
                p, seed_id=seed_id, license=license,
                attribution=attribution, out_dir=out)
            entries.append(entry)
        except Exception as e:  # noqa: BLE001
            errors.append(f"{p.name}: {type(e).__name__}: {e}")

    manifest = out / "manifest.jsonl"
    with open(manifest, "w", encoding="utf-8") as f:
        for e in entries:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    return entries, errors

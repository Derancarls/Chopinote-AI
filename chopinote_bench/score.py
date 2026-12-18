"""乐谱读取与小工具（**自包含**，只用 ``chopinote_bench.ir`` 的 IR）。

bench 的指标全部作用在 **MusicXML 乐谱层**（``Score``），与模型/tokenizer
无关。这里把解析异常统一成 ``ScoreParseError``，runner 用它统计失败率，
而不是让整个评测崩掉。
"""

from __future__ import annotations

from pathlib import Path

from .version import CONTINUATION_BARS


class ScoreParseError(Exception):
    """MusicXML 解析失败（记入失败率，不计入均值）。"""


def load_score(path: str | Path):
    """解析 MusicXML → ``chopinote_bench.ir.Score``。

    解析失败抛 ``ScoreParseError``（含原始异常信息，便于定位）。
    """
    p = Path(path)
    if not p.exists():
        raise ScoreParseError(f"文件不存在: {p}")
    if p.suffix.lower() != ".musicxml":
        raise ScoreParseError(f"不是 .musicxml 文件: {p.name}")
    try:
        from .ir import parse_musicxml
    except Exception as e:  # noqa: BLE001  (缺 music21 等)
        raise ScoreParseError(f"无法导入 bench 解析器: {e}") from e
    try:
        return parse_musicxml(p)
    except Exception as e:  # noqa: BLE001
        raise ScoreParseError(f"{type(e).__name__}: {e}") from e


def bar_count(score) -> int:
    return len(getattr(score, "measures", []) or [])


def measure_length_quarters(measure) -> float:
    """小节长度（四分音符数）。由拍号 ``(num, den)`` 计算：``num * 4 / den``。"""
    ts = getattr(measure, "time_signature", None)
    try:
        num, den = ts
        return float(num) * 4.0 / float(den)
    except (TypeError, ValueError, ZeroDivisionError):
        return 4.0


def iter_notes(score, include_rest: bool = False):
    """遍历所有音符（可跳过休止符）。"""
    for m in getattr(score, "measures", []) or []:
        for n in m.notes:
            if not include_rest and n.is_rest:
                continue
            yield m, n


def expected_bars() -> int:
    return CONTINUATION_BARS

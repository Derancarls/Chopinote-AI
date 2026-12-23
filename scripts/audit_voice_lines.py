#!/usr/bin/env python3
"""声部线装配审计 —— 量化「原谱声部线 → 声部槽」的映射质量。

v0.4.5 把声部从「音高排名的固定四声部 SATB」改成「源谱声部线
（MusicXML 的 (part, voice)）装配到 8 个槽」。这个脚本抽样真实曲目逐曲统计：

  n_lines      原谱声部线数（与 converter 同一套 key）
  n_slots      转换后实际用到的声部槽数
  line_purity  每条线的「最大单一槽占比」的平均（1.0 = 每条线全程同槽）
  slot_cap_hit 线数 > MAX_VOICE_SLOTS、需要合并的曲目数

用法：
    python scripts/audit_voice_lines.py --raw-root data/raw --sample 40
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _iter_musicxml(raw_root: Path):
    for pat in ('*.musicxml', '*.xml', '*.mxl'):
        yield from raw_root.rglob(pat)


class _Recorder:
    """调用真实转换器，并抓下「原谱线 key ↔ 分配后的槽」。"""

    def __init__(self):
        from chopinote_dataset.converter import MusicXMLToREMI

        self.conv = MusicXMLToREMI()
        self.line_to_slot: dict = defaultdict(Counter)
        self._original = self.conv._voice_split_piano
        self.conv._voice_split_piano = self._wrapped  # type: ignore[method-assign]

    def _wrapped(self, merged, lines=None):
        out = self._original(merged, lines=lines)
        if lines is None or len(lines) != len(merged):
            return out

        # 输出已按 (measure, pos, prog, **新槽号**, priority) 重排，所以不能
        # 按位置与 lines 一一对应。改用 (measure, pos, prog, pitch, kind)
        # 做多重集合配对 —— 槽号分配不改变这些字段，因此配对是稳定的。
        def _key(row):
            item = row[6]
            pitch = item[0] if row[5] == 'n' else (item[1] if row[5] == 'g' else None)
            return (row[0], row[1], row[2], pitch, row[5])

        buckets: dict = defaultdict(Counter)
        for row, line_key in zip(merged, lines):
            if line_key is not None:
                buckets[_key(row)][line_key] += 1

        for row in out:
            bucket = buckets.get(_key(row))
            if not bucket:
                continue
            line_key = next(iter(bucket))
            bucket[line_key] -= 1
            if bucket[line_key] <= 0:
                del bucket[line_key]
            if row[5] in ('n', 'g'):
                self.line_to_slot[line_key][row[3]] += 1
        return out

    def convert(self, path: str):
        return self.conv.convert(path)


def _analyze_file(path: Path) -> dict | None:
    from music21 import chord, converter as m21conv, note

    from chopinote_dataset.converter import _measure_voice_map, _voice_line_id
    from chopinote_dataset.tokenizer import REMITokenizer

    try:
        score = m21conv.parse(str(path))
    except Exception:  # noqa: BLE001
        return None

    lines: set = set()
    try:
        for pi, part in enumerate(score.parts):
            for meas in part.getElementsByClass('Measure'):
                vm = _measure_voice_map(meas)
                for e in meas.flatten():
                    if isinstance(e, (note.Note, chord.Chord)):
                        lines.add((pi, _voice_line_id(e, vm)))
    except Exception:  # noqa: BLE001
        return None
    if not lines:
        return None

    rec = _Recorder()
    try:
        tokens = rec.convert(str(path))
    except Exception:  # noqa: BLE001
        return None
    if not tokens:
        return None

    tk = REMITokenizer()
    purity = None
    if rec.line_to_slot:
        purity = sum(max(c.values()) / sum(c.values())
                     for c in rec.line_to_slot.values()) / len(rec.line_to_slot)
    slots = {s for c in rec.line_to_slot.values() for s in c}

    return {
        'file': str(path),
        'n_lines': len(lines),
        'n_slots': len(slots),
        'n_tokens': len(tokens),
        'line_purity': round(purity, 4) if purity is not None else None,
        'slot_cap_hit': len(lines) > tk.MAX_VOICE_SLOTS,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description='声部线装配审计')
    ap.add_argument('--raw-root', default='data/raw')
    ap.add_argument('--sample', type=int, default=40)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--json', default=None)
    args = ap.parse_args()

    files = sorted(_iter_musicxml(Path(args.raw_root)))
    if not files:
        print(f'未找到 MusicXML: {args.raw_root}', file=sys.stderr)
        return 1
    if len(files) > args.sample:
        files = random.Random(args.seed).sample(files, args.sample)

    rows = []
    for f in files:
        r = _analyze_file(f)
        if not r:
            continue
        rows.append(r)
        purity = r['line_purity']
        purity_s = f"{purity:.3f}" if purity is not None else "  n/a"
        print(f"{r['n_lines']:>2} lines / {r['n_slots']:>2} slots / "
              f"purity {purity_s} / {r['n_tokens']:>6} tok  {f.name}")

    if not rows:
        print('没有可分析的曲目', file=sys.stderr)
        return 1

    line_counts = sorted(r['n_lines'] for r in rows)
    purities = [r['line_purity'] for r in rows if r['line_purity'] is not None]
    print(f"\n样本 {len(rows)} 首 | 线数 p50={line_counts[len(line_counts) // 2]} "
          f"max={max(line_counts)} | 槽数 max={max(r['n_slots'] for r in rows)}"
          f" | 线纯度均值={sum(purities) / len(purities):.4f}"
          if purities else
          f"\n样本 {len(rows)} 首 | 线数 p50={line_counts[len(line_counts) // 2]} "
          f"max={max(line_counts)}")
    print(f"触顶合并={sum(1 for r in rows if r['slot_cap_hit'])} 首")
    if args.json:
        Path(args.json).write_text(
            json.dumps(rows, ensure_ascii=False, indent=2), encoding='utf-8')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

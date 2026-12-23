#!/usr/bin/env python3
"""源文件级筛选 + 分类（不转换 token）。

只读 `data/raw/` 下的原始 MusicXML / MIDI 文件，直接解析源格式提取特征：

    python scripts/data/classify_sources.py scan  --raw-root data/raw \\
        --out data/processed/source_classification.json

为什么不用 `classify_complexity.py`：那个脚本读的是 `.tokens` 文件，必须先
跑一遍 music21 转换（全量约 2.5 小时）。这里的目标只是「把源文件分好类」，
用纯 XML/MIDI 解析，每个文件 0.01–0.1 秒，全量 6000 个文件几分钟内完成。

## 过滤规则（第一层，源语料级）

  * 路径黑名单：`Textbooks/`、`Tests/` —— 乐理教材习题 / 测试样例，不是曲子
  * 解析失败：XML/MIDI 打不开，或解析出的音符数为 0
  * 空曲目：小节数 = 0 或音符数 < 10

## 分类（四指标 → L1-L5，与 classify_complexity.py 同一套定义）

  Texture(1-3)  = 平均每位置音符密度 + 声部节奏独立性
  Structure(1-5)= 小节数分段
  Rhythm(1-3)   = 时值熵
  Instr(1-4)    = 乐器（Program）数

## 注意

这里的 L1–L5 是**课程训练**用的难度分级，与 `chopinote_bench` 的评测维度
L1–L5 同名但无关。
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

SOURCE_BLACKLIST = ('/Textbooks/', '/Tests/')

# 各库的源标签（用于按库统计）
MUSICXML_EXTS = ('.musicxml', '.xml', '.mxl')
MIDI_EXTS = ('.mid', '.midi')


# ═══════════════════════════════════════════════════════════════
#  MusicXML 解析（纯 XML，不用 music21）
# ═══════════════════════════════════════════════════════════════


def _load_musicxml_bytes(path: Path) -> bytes | None:
    """读 .mxl（zip）或普通 .musicxml/.xml 的 XML 字节。"""
    if path.suffix.lower() == '.mxl':
        try:
            with zipfile.ZipFile(path) as z:
                names = [n for n in z.namelist()
                         if n.endswith('.xml') and 'META-INF' not in n]
                if not names:
                    return None
                return z.read(names[0])
        except Exception:
            return None
    try:
        return path.read_bytes()
    except Exception:
        return None


def _scan_musicxml(path: Path) -> dict:
    """解析一个 MusicXML，返回原始特征（不做判定）。"""
    data = _load_musicxml_bytes(path)
    if data is None:
        return {'error': 'unreadable'}

    try:
        root = ET.fromstring(data)
    except ET.ParseError as e:
        return {'error': f'xml_parse: {e}'}
    except Exception as e:  # noqa: BLE001
        return {'error': f'xml: {e}'}

    # score-partwise: <part> 下 <measure> 下 <note>
    # score-timewise: <measure> 下 <part>
    #
    # n_measures 必须取**单个 part 的**小节数（各 part 同步，最大者即可），
    # 不能数 `.//measure` —— 那会把 4 个 part 各算一遍（4 重奏 ×4 膨胀）。
    parts = root.findall('part')
    if parts:
        n_measures = max(len(pt.findall('measure')) for pt in parts)
    else:
        n_measures = len(root.findall('.//measure'))
    notes_el = root.findall('.//note')

    n_notes = 0
    n_rests = 0
    n_chords = 0
    dur_values = []
    voices = set()
    programs = set()
    timesigs = set()
    keys = set()

    for n in notes_el:
        is_chord = n.find('chord') is not None
        rest = n.find('rest') is not None
        if rest:
            n_rests += 1
            continue
        if is_chord:
            n_chords += 1
        n_notes += 1
        d = n.find('duration')
        if d is not None and d.text:
            try:
                dur_values.append(int(d.text))
            except ValueError:
                pass
        v = n.find('voice')
        if v is not None and v.text:
            voices.add(v.text)

    # 乐器编码在 `<midi-instrument><midi-program>` 下（MusicXML 4.0），
    # 不是 `<program>`；部分导出器两处都用，所以都收。
    for p in root.findall('.//program'):
        if p.text:
            programs.add(p.text.strip())
    for mi in root.findall('.//midi-instrument'):
        mp = mi.find('midi-program')
        if mp is not None and mp.text:
            programs.add(mp.text.strip())

    for t in root.findall('.//time'):
        b = t.find('beats')
        bt = t.find('beat-type')
        if b is not None and bt is not None and b.text and bt.text:
            timesigs.add(f'{b.text}/{bt.text}')

    for k in root.findall('.//key'):
        f = k.find('fifths')
        if f is not None and f.text:
            keys.add(f.text)

    return {
        'format': 'musicxml',
        'n_parts': len(parts),
        'n_measures': n_measures,
        'n_notes': n_notes,
        'n_rests': n_rests,
        'n_chords': n_chords,
        'durations': dur_values,
        'n_voices': len(voices),
        'n_programs': len(programs) if programs else 1,
        'timesigs': sorted(timesigs),
        'keys': sorted(keys),
    }


# ═══════════════════════════════════════════════════════════════
#  MIDI 解析（mido）
# ═══════════════════════════════════════════════════════════════


def _scan_midi(path: Path) -> dict:
    try:
        import mido
    except Exception as e:  # noqa: BLE001
        return {'error': f'mido: {e}'}

    try:
        mid = mido.MidiFile(str(path))
    except Exception as e:  # noqa: BLE001
        return {'error': f'midi_parse: {e}'}

    programs = set()
    notes = 0
    channels = set()
    timesigs = set()
    sustains = 0
    for track in mid.tracks:
        for msg in track:
            if msg.type == 'program_change':
                programs.add(msg.program)
            elif msg.type == 'note_on' and getattr(msg, 'velocity', 0) > 0:
                notes += 1
                channels.add(getattr(msg, 'channel', 0))
            elif msg.type == 'time_signature':
                timesigs.add(f'{msg.numerator}/{msg.denominator}')
            elif msg.type == 'control_change' and msg.control == 64:
                sustains += 1

    # 粗略的小节数：按 4/4 换算（MIDI 没有 MusicXML 那么明确的小节边界）
    ticks_per_beat = mid.ticks_per_beat or 480
    total_ticks = sum(
        getattr(m, 'time', 0) for tr in mid.tracks for m in tr)
    beats = total_ticks / ticks_per_beat if ticks_per_beat else 0
    n_measures = max(1, int(beats / 4)) if beats else 0

    return {
        'format': 'midi',
        'midi_type': mid.type,
        'n_tracks': len(mid.tracks),
        'n_measures': n_measures,
        'n_notes': notes,
        'n_rests': 0,
        'n_chords': 0,
        'durations': [],
        'n_voices': len(channels) or 1,
        'n_programs': len(programs) if programs else 1,
        'timesigs': sorted(timesigs),
        'keys': [],
        'sustain_events': sustains,
    }


# ═══════════════════════════════════════════════════════════════
#  四指标分类（与 classify_complexity.py 同一套阈值定义）
# ═══════════════════════════════════════════════════════════════


def _entropy(values: list[int]) -> float:
    if not values:
        return 0.0
    n = len(values)
    c = Counter(values)
    return -sum((v / n) * math.log2(v / n) for v in c.values())


def _texture_score(f: dict) -> int:
    n_notes = f.get('n_notes', 0)
    n_measures = f.get('n_measures', 0)
    if not n_notes or not n_measures:
        return 1
    avg_density = n_notes / max(n_measures, 1)
    if avg_density <= 1.5:
        return 1
    if f.get('n_voices', 1) >= 2:
        return 3
    return 2


def _structure_score(n_bars: int) -> int:
    if n_bars <= 8:
        return 1
    if n_bars <= 32:
        return 2
    if n_bars <= 96:
        return 3
    if n_bars <= 256:
        return 4
    return 5


def _rhythm_score(f: dict) -> int:
    durs = f.get('durations') or []
    if not durs:
        # MIDI 没有 duration 列表：用音符数粗略代替
        return 2 if f.get('n_notes', 0) > 100 else 1
    ent = _entropy(durs)
    if ent < 1.5 and max(durs) <= 8:
        return 1
    if ent < 2.5:
        return 2
    return 3


def _instr_score(n_programs: int) -> int:
    if n_programs <= 1:
        return 1
    if n_programs <= 3:
        return 2
    if n_programs <= 8:
        return 3
    return 4


def _level(texture: int, structure: int, rhythm: int, instr: int) -> int:
    for lv, t, s, r, i in [
            (1, 1, 2, 1, 1),
            (2, 2, 2, 1, 1),
            (3, 2, 3, 2, 2),
            (4, 3, 3, 2, 3),
            (5, 3, 5, 3, 4)]:
        if texture <= t and structure <= s and rhythm <= r and instr <= i:
            return lv
    return 5


def _classify(f: dict) -> dict:
    texture = _texture_score(f)
    structure = _structure_score(f.get('n_measures', 0))
    rhythm = _rhythm_score(f)
    instr = _instr_score(f.get('n_programs', 1))
    return {
        'texture': texture, 'structure': structure,
        'rhythm': rhythm, 'instr': instr,
        'level': _level(texture, structure, rhythm, instr),
    }


# ═══════════════════════════════════════════════════════════════
#  源文件遍历与筛选
# ═══════════════════════════════════════════════════════════════


def _iter_files(raw_root: Path) -> list[Path]:
    files = []
    for ext in MUSICXML_EXTS + MIDI_EXTS:
        files.extend(raw_root.rglob(f'*{ext}'))
    keep = []
    for p in files:
        if 'verify' in p.parts:
            continue
        keep.append(p)
    return sorted(set(keep))


def _source_label(path: Path, raw_root: Path) -> str:
    rel = path.relative_to(raw_root)
    parts = rel.parts
    if len(parts) >= 2:
        return f'{parts[0]}/{parts[1]}'
    return parts[0] if parts else 'unknown'


def _is_blacklisted(rel: str) -> bool:
    norm = rel.replace('\\', '/')
    return any(pat in norm for pat in SOURCE_BLACKLIST)


def cmd_scan(args) -> int:
    raw_root = Path(args.raw_root)
    if not raw_root.is_dir():
        sys.exit(f'raw 目录不存在: {raw_root}')

    files = _iter_files(raw_root)
    print(f'扫描 {raw_root}：{len(files)} 个源文件')
    started = time.time()

    passed = []
    rejected = []
    by_source = defaultdict(Counter)
    by_level = Counter()
    errors = Counter()

    for i, path in enumerate(files):
        rel = str(path.relative_to(raw_root))
        src = _source_label(path, raw_root)
        is_midi = path.suffix.lower() in MIDI_EXTS

        # 第一层：源语料黑名单
        if _is_blacklisted(rel):
            rejected.append({'file': rel, 'source': src,
                             'filter': 'source_blacklist'})
            by_source[src]['source_blacklist'] += 1
            continue

        f = _scan_midi(path) if is_midi else _scan_musicxml(path)
        if 'error' in f:
            rejected.append({'file': rel, 'source': src,
                             'filter': f['error']})
            errors[f['error']] += 1
            by_source[src]['error'] += 1
            continue

        if f.get('n_notes', 0) == 0:
            rejected.append({'file': rel, 'source': src,
                             'filter': 'no_notes'})
            by_source[src]['no_notes'] += 1
            continue
        if f.get('n_measures', 0) == 0:
            rejected.append({'file': rel, 'source': src,
                             'filter': 'no_measures'})
            by_source[src]['no_measures'] += 1
            continue
        if f.get('n_notes', 0) < 10:
            rejected.append({'file': rel, 'source': src,
                             'filter': 'too_short'})
            by_source[src]['too_short'] += 1
            continue

        cls = _classify(f)
        entry = {
            'file': rel,
            'source': src,
            'format': f.get('format'),
            'n_measures': f.get('n_measures', 0),
            'n_notes': f.get('n_notes', 0),
            'n_parts': f.get('n_parts'),
            'n_voices': f.get('n_voices'),
            'n_programs': f.get('n_programs'),
            'timesigs': f.get('timesigs', []),
            'keys': f.get('keys', []),
            'metrics': cls,
        }
        passed.append(entry)
        by_source[src]['pass'] += 1
        by_level[cls['level']] += 1

        if (i + 1) % 500 == 0:
            print(f'  进度 {i + 1}/{len(files)} '
                  f'{time.time() - started:.0f}s', flush=True)

    total_time = time.time() - started
    print(f'\n=== 结果（{total_time:.0f}s）===')
    print(f'  源文件总数: {len(files)}')
    print(f'  通过筛选: {len(passed)}')
    print(f'  被拒: {len(rejected)}')

    print('\n=== 按源语料 ===')
    for src in sorted(by_source, key=lambda s: -by_source[s]['pass']
                      - sum(by_source[s].values())):
        c = by_source[src]
        print(f'  {src:32s} pass={c["pass"]:5d} '
              f'blacklist={c["source_blacklist"]:4d} '
              f'error={c["error"]:3d} '
              f'no_notes={c["no_notes"]:4d} '
              f'too_short={c["too_short"]:4d}')

    print('\n=== L1-L5 分布（通过筛选的）===')
    for lv in range(1, 6):
        print(f'  L{lv}: {by_level.get(lv, 0)}')

    out = {
        'raw_root': str(raw_root),
        'n_files': len(files),
        'n_passed': len(passed),
        'n_rejected': len(rejected),
        'by_source': {k: dict(v) for k, v in by_source.items()},
        'by_level': {str(k): v for k, v in sorted(by_level.items())},
        'errors': dict(errors),
        'passed': passed,
        'rejected': rejected,
        'generated_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'elapsed_seconds': round(total_time, 1),
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2),
                        encoding='utf-8')
    print(f'\n已写入 {out_path}')
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(
        description='源文件级筛选 + 分类（不转换 token）')
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('scan', help='扫描 raw 源文件并分类')
    p.add_argument('--raw-root', default='data/raw')
    p.add_argument('--out',
                   default='data/processed/source_classification.json')
    args = ap.parse_args()
    return {'scan': cmd_scan}[args.cmd](args)


if __name__ == '__main__':
    sys.exit(main())

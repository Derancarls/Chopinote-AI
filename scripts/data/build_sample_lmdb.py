#!/usr/bin/env python3
"""抽样 MusicXML → token → LMDB → 五类标注 的一站式构建脚本。

用途：从源语料分级结果里抽样 N 首 MusicXML，走完整转换 + 标注管线并写入
LMDB（`v<LMDBStore.VERSION>:<file_id>:<dtype>`）。

流程（与 scripts/run_e2e_pipeline.py 同源，但数据来自真实语料而非 music21 corpus）：
  1. 按 `data/processed/source_classification.json` 的 passed 列表 stratified 抽样
  2. MusicXMLToREMI 转 token → LMDB（tokens/len）
  3. SSF → func → cadence → section → fig 五类标注，写回同一 LMDB

用法：
    python scripts/data/build_sample_lmdb.py --n 200 --seed 42 \
        --lmdb-path data/processed/lmdb/chopinote_sample200.lmdb
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

_MX_EXTS = ('.musicxml', '.mxl', '.xml')

# 全钢琴筛选（--only-piano）。
#
# 原语料混了 openscore-lieder（人声+钢琴的声乐作品）、when-in-rome 的四重奏
# 与管弦乐子集 —— 实测 v7 sample200 的 195 首里只有 28 首是**纯钢琴**
# （只出现 `<Program 0>`），其余 149 首混有 `<Program 68>` 等音色，模型学到
# 的织体/音色分布与「钢琴续写」的目标不一致。
#
# 真正的钢琴语料 = asap 全部 + when-in-rome 的三个键盘子集。
_PIANO_MARKERS = ('MusicXML/asap/', '/Piano_Sonatas/', '/Keyboard_Other/',
                  '/Variations_and_Grounds/')


def _is_piano(file_rel: str) -> bool:
    return any(m in file_rel for m in _PIANO_MARKERS)


def _stratified_sample(passed: list[dict], n: int, seed: int) -> list[dict]:
    """按源语料 + 难度等级分层抽样。"""
    rng = random.Random(seed)
    by_src: dict[str, list[dict]] = {}
    for x in passed:
        by_src.setdefault(x['source'], []).append(x)
    total = len(passed)
    sample: list[dict] = []
    for src, items in sorted(by_src.items()):
        want = max(1, round(n * len(items) / total))
        by_lv: dict[int, list[dict]] = {}
        for x in items:
            by_lv.setdefault(x['metrics']['level'], []).append(x)
        picked: list[dict] = []
        for lv, lst in sorted(by_lv.items()):
            k = max(0, round(want * len(lst) / len(items)))
            picked += rng.sample(lst, min(k, len(lst)))
        if len(picked) < want:
            rest = [x for x in items if x not in picked]
            picked += rng.sample(rest, min(want - len(picked), len(rest)))
        # 去重（同一文件可能被 level 层补进来两次）
        seen = set()
        dedup = []
        for x in picked:
            if x['file'] in seen:
                continue
            seen.add(x['file'])
            dedup.append(x)
        sample += dedup[:want]
    return sample[:n]


def _file_id_of(rel: str) -> str:
    """源相对路径 → 稳定 file_id（与 token 文件名同一约定）。"""
    return rel.replace('/', '_').replace(' ', '_').replace('.', '_')


def main() -> int:
    ap = argparse.ArgumentParser(description='抽样 200 首 MusicXML → LMDB')
    ap.add_argument('--n', type=int, default=200)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--raw-root', default='data/raw')
    ap.add_argument('--classification',
                    default='data/processed/source_classification.json')
    ap.add_argument('--lmdb-path',
                    default='data/processed/lmdb/chopinote_sample200.lmdb')
    ap.add_argument('--map-size-gb', type=float, default=4.0)
    ap.add_argument('--exclude-sources', default='',
                    help='逗号分隔的源语料前缀，命中即排除（如 openscore-quartets）。'
                         '弦乐四重奏 music21 不建 Voice 容器、转换极慢且非钢琴，'
                         '默认排除。')
    ap.add_argument('--resume', action='store_true',
                    help='复用已有 LMDB：已存在 tokens 的 file_id 跳过转换，'
                         '仍会对全部条目补跑标注')
    ap.add_argument('--only-piano', action='store_true',
                    help='只保留钢琴语料（asap + when-in-rome 的键盘子集）。'
                         '排除艺术歌曲（人声+钢琴）、四重奏与管弦乐。')
    args = ap.parse_args()

    exclude = [x.strip() for x in args.exclude_sources.split(',') if x.strip()]

    from chopinote_dataset.converter import MusicXMLToREMI
    from chopinote_dataset.lmdb_store import LMDBStore
    from chopinote_dataset.tokenizer import REMITokenizer

    raw_root = Path(args.raw_root)
    cls = json.loads(Path(args.classification).read_text(encoding='utf-8'))
    # 只要扩展名是 MusicXML 的（asap 目录里同时有 .mid）
    passed = [x for x in cls['passed']
              if x['file'].lower().endswith(_MX_EXTS)
              and (raw_root / x['file']).is_file()
              and not any(ex in x['source'] for ex in exclude)]
    if args.only_piano:
        _before = len(passed)
        passed = [x for x in passed if _is_piano(x['file'])]
        print(f'[sample] 全钢琴筛选: {_before} → {len(passed)}')
    print(f'[sample] 候选 MusicXML: {len(passed)}'
          + (f'（已排除 {exclude}）' if exclude else ''))
    sample = _stratified_sample(passed, args.n, args.seed)
    print(f'[sample] 抽中 {len(sample)} 首: '
          f'{dict(Counter(x["source"] for x in sample))}')
    print(f'[sample] 难度分布: '
          f'{dict(Counter(x["metrics"]["level"] for x in sample))}')

    lmdb_path = Path(args.lmdb_path)
    lmdb_path.parent.mkdir(parents=True, exist_ok=True)
    if args.resume and lmdb_path.exists():
        store = LMDBStore.open(str(lmdb_path), readonly=False,
                               map_size=int(args.map_size_gb * 1024 ** 3))
        print(f'[resume] 复用已有 LMDB: {lmdb_path}')
    else:
        store = LMDBStore.create(str(lmdb_path),
                                 map_size=int(args.map_size_gb * 1024 ** 3))
    conv = MusicXMLToREMI()
    tk = REMITokenizer()

    file_ids: list[str] = []
    source_map: dict[str, str] = {}
    converted = 0
    t0 = time.time()
    for i, item in enumerate(sample):
        rel = item['file']
        path = raw_root / rel
        fid = _file_id_of(rel)
        if args.resume and store.has(fid, 'tokens'):
            file_ids.append(fid)
            source_map[fid] = rel
            converted += 1
            continue
        try:
            toks = conv.convert(str(path))
        except Exception as e:  # noqa: BLE001
            print(f'  [{i+1}/{len(sample)}] SKIP {rel}: {e}')
            continue
        # 解析失败时 convert() 返回 `([], {})`（tuple 为真）——必须拆开判断，
        # 否则会把 tuple 当 token 列表传给 put_tokens。
        if isinstance(toks, tuple):
            toks = toks[0]
        if not toks:
            print(f'  [{i+1}/{len(sample)}] SKIP {rel}: 空 token')
            continue
        store.put_tokens(fid, toks)
        store.put_length(fid, len(toks))
        file_ids.append(fid)
        source_map[fid] = rel
        converted += 1
        if (i + 1) % 20 == 0:
            print(f'  [{i+1}/{len(sample)}] converted={converted} '
                  f'elapsed={time.time()-t0:.0f}s')
    print(f'[convert] 成功 {converted} 首，用时 {time.time()-t0:.0f}s')

    # 记录源映射，便于回溯
    (lmdb_path.parent / f'{lmdb_path.stem}.file_ids.txt').write_text(
        '\n'.join(file_ids), encoding='utf-8')
    (lmdb_path.parent / f'{lmdb_path.stem}.source_map.json').write_text(
        json.dumps(source_map, ensure_ascii=False, indent=1), encoding='utf-8')

    # ── 标注 ─────────────────────────────────────────────────────
    import scripts.generate_ssf as G
    import scripts.annotate_function as F
    import scripts.generate_fig as FG

    print('[annotate] SSF')
    G._init_note_on_range()
    G._get_tonic_ids()
    G._get_position_ids()
    G._worker_store = store
    ssf_ok = 0
    for fid in file_ids:
        r = G._process_one(fid)
        if r.get('status') == 'ok':
            store.put_ssf(fid, r['data'])
            ssf_ok += 1
    print(f'  SSF ok={ssf_ok}/{len(file_ids)}')

    print('[annotate] func')
    F._worker_store = store
    func_ok = 0
    for fid in file_ids:
        r = F._process_one(fid)
        if r.get('status') == 'ok':
            store.put_func(fid, r['data'])
            func_ok += 1
    print(f'  func ok={func_ok}/{len(file_ids)}')

    print('[annotate] cadence')
    import scripts.annotate_cadence as C
    cad_ok = 0
    for fid in file_ids:
        d = C.annotate_file(store, fid)
        if d:
            store.put_cadence(fid, d)
            cad_ok += 1
    print(f'  cadence ok={cad_ok}/{len(file_ids)}')

    print('[annotate] section')
    import scripts.annotate_sections_v2 as S
    sec_ok = 0
    for fid in file_ids:
        d = S.annotate_file(fid, store)
        if d:
            store.put_sec(fid, d)
            sec_ok += 1
    print(f'  section ok={sec_ok}/{len(file_ids)}')

    print('[annotate] fig')
    FG._init_constants()
    FG._worker_store = store
    fig_ok = 0
    for fid in file_ids:
        r = FG._process_one(fid)
        if r.get('status') == 'ok':
            store.put_fig(fid, r['data'])
            fig_ok += 1
    print(f'  fig ok={fig_ok}/{len(file_ids)}')

    store.close()
    print(f'\n[done] LMDB: {lmdb_path}')
    print(f'  files={len(file_ids)} ssf={ssf_ok} func={func_ok} '
          f'cadence={cad_ok} section={sec_ok} fig={fig_ok}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

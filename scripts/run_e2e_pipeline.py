"""全流程验证脚本：MusicXML → token → 标注 → 渲染 → 往返检查。

用法:
    python scripts/run_e2e_pipeline.py --workdir /tmp/e2e

流程:
  1. 从 music21 自带的 MusicXML corpus 取若干真实钢琴曲
  2. MusicXMLToREMI 转成 REMI token → 写入 LMDB
  3. 依次跑五个标注脚本：SSF / func / cadence / section / fig
  4. 渲染回 MusicXML（save_to_musicxml）
  5. 往返检查：渲染后的音符数必须等于原始 NOTE_ON 数
  6. 复杂度分类（classify_complexity）
  7. 输出汇总报告

注意:
  - 全部串行执行。本环境受限无法创建 multiprocessing 的 semaphore，
    所以不走 --num-workers 的并行路径，直接调各脚本的内部函数。
  - 训练不在本脚本范围（需要 GPU）。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

# scripts/ 不是包；从仓库根或任意 CWD 直接运行脚本时，仓库根必须可 import。
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def _corpus_dir() -> str:
    """music21 自带的 corpus 根目录。

    注意 `corpus.__file__` 就在 `.../music21/corpus/` 下，不要再拼一层
    'corpus'（否则会得到 .../corpus/corpus）。
    """
    from music21 import corpus
    return os.path.dirname(corpus.__file__)


# 真实钢琴曲（music21 corpus）
DEFAULT_SOURCES = {
    'joplin_maple_leaf': 'joplin/maple_leaf_rag.mxl',
    'bach_bwv846': 'bach/bwv846.mxl',
    'clara_polonaise1': 'schumann_clara/polonaise_op1n1.mxl',
    'clara_opus17_mv3': 'schumann_clara/opus17/movement3.xml',
    'cpebach_h186': 'cpebach/h186.mxl',
    'clara_polonaise3': 'schumann_clara/polonaise_op1n3.mxl',
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--workdir', default='/tmp/e2e')
    ap.add_argument('--lmdb-name', default='e2e.lmdb')
    args = ap.parse_args()
    work = args.workdir
    os.makedirs(work, exist_ok=True)
    lmdb_path = os.path.join(work, args.lmdb_name)

    from chopinote_dataset.converter import MusicXMLToREMI
    from chopinote_dataset.lmdb_store import LMDBStore
    from chopinote_dataset.tokenizer import REMITokenizer

    tk = REMITokenizer()
    base = _corpus_dir()

    # ── 1. 转换 + 写 LMDB ────────────────────────────────────────
    print('=' * 70)
    print('[1/6] MusicXML → REMI token → LMDB')
    store = LMDBStore.create(lmdb_path, map_size=2 * 1024 ** 3)
    conv = MusicXMLToREMI()
    ids = []
    for name, rel in DEFAULT_SOURCES.items():
        path = os.path.join(base, rel)
        toks = conv.convert(path)
        store.put_tokens(name, toks)
        store.put_length(name, len(toks))
        ids.append(name)
        print(f'  {name:<22} {len(toks):>6} tokens, '
              f'{toks.count(tk.bar_token_id)} bars')
    open(os.path.join(work, 'file_ids.txt'), 'w').write('\n'.join(ids))

    # ── 2. SSF ───────────────────────────────────────────────────
    print(f'\n[2/6] SSF 标注')
    import scripts.generate_ssf as G
    G._init_note_on_range()
    G._get_tonic_ids()
    G._get_position_ids()
    G._worker_store = store
    for fid in ids:
        r = G._process_one(fid)
        if r.get('status') == 'ok':
            store.put_ssf(fid, r['data'])
            print(f'  ✓ {fid}')
        else:
            print(f'  ✗ {fid}: {r.get("reason", "?")[:60]}')

    # ── 3. func ──────────────────────────────────────────────────
    print(f'\n[3/6] 功能和声标注（func）')
    import scripts.annotate_function as F
    F._worker_store = store
    for fid in ids:
        r = F._process_one(fid)
        if r.get('status') == 'ok':
            store.put_func(fid, r['data'])
            d = r['data']
            print(f'  ✓ {fid}: bars={len(d.get("bar_funcs", []))}')

    # ── 4. cadence ───────────────────────────────────────────────
    print(f'\n[4/6] 终止式标注（cadence）')
    import scripts.annotate_cadence as C
    for fid in ids:
        d = C.annotate_file(store, fid)
        if d:
            store.put_cadence(fid, d)
            print(f'  ✓ {fid}: {len(d.get("cadences", []))} 个终止式')

    # ── 5. section ───────────────────────────────────────────────
    print(f'\n[5/6] 段落标注（section）')
    import scripts.annotate_sections_v2 as S
    for fid in ids:
        d = S.annotate_file(fid, store)
        if d:
            store.put_sec(fid, d)
            bars = [a['bars'] for a in d.get('section_attrs', [])]
            print(f'  ✓ {fid}: {len(bars)} 段, 最小 {min(bars)} 小节')

    # ── 6. fig ───────────────────────────────────────────────────
    print(f'\n[6/6] 织体标注（fig）')
    import scripts.generate_fig as FG
    FG._init_constants()
    FG._worker_store = store
    for fid in ids:
        r = FG._process_one(fid)
        if r.get('status') == 'ok':
            store.put_fig(fid, r['data'])
            print(f'  ✓ {fid}: {len(r["data"].get("bar_figs", {}))} bars')

    store.close()

    # ── 渲染 + 往返检查 ───────────────────────────────────────────
    print('\n[渲染] token → MusicXML')
    from chopinote_cli.main import save_to_musicxml
    ro = LMDBStore.open(lmdb_path, readonly=True, map_size=2 * 1024 ** 3)
    outdir = os.path.join(work, 'render')
    os.makedirs(outdir, exist_ok=True)
    for fid in ids:
        toks = ro.get_tokens(fid)
        out = os.path.join(outdir, f'{fid}.musicxml')
        save_to_musicxml(toks, tk, out, max_bars=toks.count(tk.bar_token_id),
                         save_tokens=False, export_midi=False)
        print(f'  ✓ {fid}')

    # ── 往返一致性 ───────────────────────────────────────────────
    print('\n[往返检查] 渲染后的音符数 vs 原始 NOTE_ON 数')
    from music21 import converter as m21
    roundtrip_ok = True
    for fid in ids:
        toks = ro.get_tokens(fid)
        orig = sum(1 for t in toks
                   if tk.decode_token(t).startswith(tk.NOTE_ON))
        s = m21.parse(os.path.join(outdir, f'{fid}.musicxml'))
        # 注意：music21 把和弦算作 1 个 Note 对象，必须按**实际音高**计数
        pitches = sum(len(n.pitches) if hasattr(n, 'pitches') else 1
                      for pt in s.parts for n in pt.flatten().notes)
        ok = pitches == orig
        roundtrip_ok &= ok
        print(f'  {"✓" if ok else "✗"} {fid:<22} {orig:>5} → {pitches:>5}')

    # ── 复杂度分类 ───────────────────────────────────────────────
    print('\n[复杂度分类]')
    import scripts.classify_complexity as CC
    CC._init_lookups()
    tok_dir = os.path.join(work, 'tokens_v0.3.4')
    os.makedirs(tok_dir, exist_ok=True)
    for fid in ids:
        json.dump(ro.get_tokens(fid),
                  open(os.path.join(tok_dir, f'{fid}.tokens.json'), 'w'))
    for fid in ids:
        r = CC.process_file(os.path.join(tok_dir, f'{fid}.tokens.json'))
        m = r.get('metrics', {})
        print(f'  {fid:<22} {r.get("status"):<5} level={m.get("level")}')

    # ── 汇总 ─────────────────────────────────────────────────────
    print('\n' + '=' * 70)
    print('汇总')
    print('=' * 70)
    tot = Counter()
    for fid in ids:
        toks = ro.get_tokens(fid)
        sec = ro.get_sec(fid) or {}
        cad = ro.get_cadence(fid) or {}
        fig = ro.get_fig(fid) or {}
        bars = toks.count(tk.bar_token_id)
        tot['bars'] += bars
        tot['tokens'] += len(toks)
        tot['sections'] += len(sec.get('section_bar_boundaries', []))
        tot['cadences'] += len(cad.get('cadences', []))
        tot['fig_bars'] += len(fig.get('bar_figs', {}))
    print(f'  曲目数: {len(ids)}')
    print(f'  总小节: {tot["bars"]}')
    print(f'  总 token: {tot["tokens"]}')
    print(f'  总段落: {tot["sections"]}')
    print(f'  总终止式: {tot["cadences"]}')
    print(f'  往返一致: {"✓" if roundtrip_ok else "✗"}')
    ro.close()
    return 0 if roundtrip_ok else 1


if __name__ == '__main__':
    raise SystemExit(main())

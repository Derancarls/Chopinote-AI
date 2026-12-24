"""
从 music21 内置语料库和本地 MusicXML 文件准备训练数据。

用法:
    python scripts/generate/prepare_corpus.py                          # 只处理 corpus
    python scripts/generate/prepare_corpus.py --include-local           # 也处理 data/raw/ 下的本地文件
"""
import json
import os
import sys
from pathlib import Path
import argparse

# scripts/generate/ 距仓库根 3 层；parent.parent 指向 scripts/，会让
# `import chopinote_dataset` 只在 CWD 恰好是仓库根时可用。
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from music21 import corpus, converter
from tqdm import tqdm

from chopinote_dataset.converter import MusicXMLToREMI


KEYBOARD_KEYWORDS = [
    'bach', 'chorale', 'bwv', 'wtc', 'invention', 'sinfonia',
    'chopin', 'ballade', 'nocturne', 'etude', 'prelude', 'mazurka',
    'scarlatti', 'sonata', 'beethoven', 'mozart', 'haydn',
    'schubert', 'schumann', 'brahms', 'debussy', 'ravel',
]


def find_pieces():
    paths = corpus.getPaths()
    suitable = []
    for p in paths:
        name = str(p).lower()
        if any(kw in name for kw in KEYBOARD_KEYWORDS):
            suitable.append(p)
    if not suitable:
        suitable = paths
    return sorted(set(suitable))


def safe_filename(name):
    return ''.join(c if c.isalnum() or c in '_-' else '_' for c in name)


def main():
    parser = argparse.ArgumentParser(description='准备训练数据')
    parser.add_argument('--include-local', action='store_true')
    parser.add_argument('--include-midi', action='store_true',
                        help='也处理 data/raw/ 下的 MIDI (.mid/.midi) 文件')
    parser.add_argument('--skip-corpus', action='store_true',
                        help='跳过 music21 内置 corpus，只处理 data/raw/ 下的本地文件')
    parser.add_argument('--output-dir', default='data/processed')
    parser.add_argument('--augment-transpose', action='store_true',
                        help='对每首曲子做移调增强（默认 ±5 semitones）')
    parser.add_argument('--transpose-range', type=int, default=5,
                        help='移调范围 ±N semitones（默认 5）')
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    # v0.4.4-fix18: 输出目录与扩展名必须与下游约定一致。
    #
    # 旧实现写 `<out>/tokens/<name>.json`，但：
    #   - `classify_complexity.py::cmd_classify` 只扫 `.tokens` 文件
    #   - `TokenDataset._resolve_path` 找的是 `<data_dir>/tokens_v0.3.4/`
    #   - `fast_converter` / `processor` 写的也是 `tokens_v0.3.4/*.tokens`
    # 三处约定不一致，导致 prepare→classify 直接接不上。
    token_dir = output_dir / 'tokens_v0.3.4'
    meta_dir = output_dir / 'metadata_v0.3.4'
    token_dir.mkdir(parents=True, exist_ok=True)
    meta_dir.mkdir(parents=True, exist_ok=True)

    conv = MusicXMLToREMI(grid_size=32, velocity_levels=8)
    all_files = []
    converted = 0
    skipped = 0

    # ── 0. 词表指纹校验（v0.4.5）───────────────────────────
    # 词表变更（如 606→654 的声部槽扩容）后，旧 token 文件里的 ID 在新词表里
    # 会**静默错位**。下面「文件存在就跳过」的逻辑必须知道这一点，否则会
    # 悄悄复用旧词表的 token 去训练新模型。指纹不匹配时拒绝跳过、强制重转。
    from chopinote_dataset.tokenizer import REMITokenizer as _RT
    _tk_fp = _RT()
    _cur_fp = _tk_fp.vocab_fingerprint()
    _fp_path = output_dir / 'vocab_fingerprint.json'
    _stale_tokens = False
    if _fp_path.is_file():
        try:
            import json as _json
            _old_fp = _json.loads(_fp_path.read_text(encoding='utf-8'))
            if _old_fp != _cur_fp:
                _stale_tokens = True
                print(f"[!] 词表指纹不匹配：已有 token 文件可能来自旧词表 "
                      f"({_old_fp.get('vocab_size')} → {_cur_fp.get('vocab_size')})，"
                      f"将强制重新转换。")
        except Exception as _e:  # noqa: BLE001
            print(f"[!] 词表指纹文件无法解析（{_e}），按旧词表处理。")
            _stale_tokens = True
    # token 文件名 → 原始 raw 源路径，供 curate_corpus 做源语料级过滤
    token_source: dict[str, str] = {}

    # ── 1. Corpus ──────────────────────────────────────────
    pieces = [] if args.skip_corpus else find_pieces()
    print(f"候选曲目: {len(pieces)}")

    for corpus_path in tqdm(pieces, desc="转换"):
        try:
            parsed = converter.parse(corpus_path)
        except Exception:
            skipped += 1
            continue

        # 提取所有 Score
        if hasattr(parsed, 'scores') and parsed.scores:
            scores = list(parsed.scores)
        elif hasattr(parsed, 'parts'):
            scores = [parsed]
        else:
            skipped += 1
            continue

        base_name = safe_filename(Path(str(corpus_path)).stem)

        for idx, score in enumerate(scores):
            try:
                tokens, meta = conv.convert_score(score, collect_metadata=True)
            except Exception:
                skipped += 1
                continue
            if not tokens:
                skipped += 1
                continue

            suffix = f'_{idx}' if len(scores) > 1 else ''
            safe = f'{base_name}{suffix}'
            token_path = token_dir / f'{safe}.tokens'

            with open(token_path, 'w', encoding='utf-8') as f:
                json.dump(tokens, f)
            if meta:
                with open(meta_dir / f'{safe}.meta.json', 'w', encoding='utf-8') as f:
                    json.dump(meta, f)

            all_files.append(str(token_path))
            token_source[token_path.name] = f'music21_corpus:{corpus_path}'
            converted += 1

            # ── 移调增强 ─────────────────────────────────
            if args.augment_transpose:
                for semitone in range(-args.transpose_range, args.transpose_range + 1):
                    if semitone == 0:
                        continue
                    try:
                        ts = score.transpose(semitone, inPlace=False)
                        # 检查所有 MIDI 音高是否仍在 0-127 范围内
                        all_pitches = []
                        for n in ts.flatten().notes:
                            if n.isNote:
                                all_pitches.append(n.pitch.midi)
                            elif n.isChord:
                                all_pitches.extend(c.pitch.midi for c in n.notes)
                        if all_pitches:
                            if min(all_pitches) < 0 or max(all_pitches) > 127:
                                skipped += 1
                                continue
                        tokens_t, meta_t = conv.convert_score(ts, collect_metadata=True)
                        if not tokens_t:
                            skipped += 1
                            continue
                        sign = '+' if semitone > 0 else ''
                        safe_t = f'{safe}_t{sign}{semitone}'
                        token_path_t = token_dir / f'{safe_t}.tokens'
                        with open(token_path_t, 'w', encoding='utf-8') as f:
                            json.dump(tokens_t, f)
                        if meta_t:
                            with open(meta_dir / f'{safe_t}.meta.json', 'w', encoding='utf-8') as f:
                                json.dump(meta_t, f)
                        all_files.append(str(token_path_t))
                        token_source[token_path_t.name] = f'music21_corpus:{corpus_path}'
                        converted += 1
                    except Exception:
                        skipped += 1
                        continue
            # ────────────────────────────────────────────────

    # ── 2. 本地文件 ───────────────────────────────────────
    if args.include_local:
        raw_dir = Path('data/raw')
        if raw_dir.exists():
            # v0.4.4-fix18: 加上 `*.mxl`。下载的 MusicXML 主体（openscore-lieder
            # 1462 + openscore-quartets 196 + when-in-rome 765）全是压缩 MusicXML
            # `.mxl`，旧 glob 只认 `*.musicxml` / `*.xml`，会把这 2422 个文件
            # 全部漏掉。
            # 排除 `verify/render` —— 那是往返校验的产物，不是训练语料。
            local_files = sorted(
                p for p in (set(raw_dir.rglob('*.musicxml'))
                            | set(raw_dir.rglob('*.xml'))
                            | set(raw_dir.rglob('*.mxl')))
                if 'verify' not in p.parts
            )
            print(f"本地文件: {len(local_files)}")
            # 全量转换约 2.5 小时（music21 解析慢）。增量落盘 token_source 并
            # 跳过已转换的文件，中断后重跑不必从头开始。
            _src_path = output_dir / 'token_source.json'
            _existing_src = {}
            if _src_path.is_file():
                try:
                    _existing_src = json.loads(
                        _src_path.read_text(encoding='utf-8'))
                except Exception:
                    _existing_src = {}
            token_source.update(_existing_src)

            def _flush_source():
                tmp = _src_path.with_suffix('.json.tmp')
                tmp.write_text(
                    json.dumps(token_source, ensure_ascii=False, indent=2),
                    encoding='utf-8')
                tmp.replace(_src_path)

            for path in tqdm(local_files, desc="本地文件"):
                rel = path.relative_to(raw_dir)
                safe = ('_'.join(rel.parts)).replace(' ', '_').replace('.', '_')
                token_path = token_dir / f'{safe}.tokens'
                if (token_path.is_file() and token_path.stat().st_size > 0
                        and not _stale_tokens):
                    # 已转换过：补回源路径映射并跳过（上次可能中断在写映射之前）
                    token_source.setdefault(token_path.name, str(rel))
                    all_files.append(str(token_path))
                    continue
                try:
                    tokens, meta = conv.convert(str(path), collect_metadata=True)
                except Exception:
                    skipped += 1
                    continue
                if not tokens:
                    skipped += 1
                    continue
                with open(token_path, 'w', encoding='utf-8') as f:
                    json.dump(tokens, f)
                meta_path = meta_dir / f'{safe}.meta.json'
                with open(meta_path, 'w', encoding='utf-8') as f:
                    json.dump(meta, f)
                all_files.append(str(token_path))
                token_source[token_path.name] = str(rel)
                converted += 1
                if converted % 20 == 0:
                    _flush_source()
            _flush_source()

    # ── 3. MIDI 文件 ───────────────────────────────────────
    if args.include_midi:
        from chopinote_dataset.processor import MIDIPreprocessor
        mp = MIDIPreprocessor()
        raw_dir = Path('data/raw')
        midi_files = []
        for ext in ('*.mid', '*.midi'):
            midi_files.extend(raw_dir.rglob(ext))
        print(f"MIDI 文件: {len(midi_files)}")
        # MIDI 的 token 文件名带 uuid（`_generate_file_id`），重跑会换名，
        # 所以按「源路径是否已出现在 token_source 里」跳过，而不是按文件名。
        done_rels = set(token_source.values())
        _src_path = output_dir / 'token_source.json'
        midi_since_flush = 0
        for path in tqdm(midi_files, desc="MIDI 文件"):
            rel = str(path.relative_to(raw_dir))
            if rel in done_rels and not _stale_tokens:
                skipped += 1
                continue
            try:
                result = mp.process_file(str(path), str(output_dir))
                if result:
                    all_files.append(result['token_path'])
                    token_source[Path(result['token_path']).name] = rel
                    done_rels.add(rel)
                    converted += 1
                    midi_since_flush += 1
                    if midi_since_flush >= 20:
                        _src_path.write_text(
                            json.dumps(token_source, ensure_ascii=False,
                                       indent=2), encoding='utf-8')
                        midi_since_flush = 0
                else:
                    skipped += 1
            except Exception:
                skipped += 1
        _src_path.write_text(
            json.dumps(token_source, ensure_ascii=False, indent=2),
            encoding='utf-8')

    # ── 4. 文件列表 ───────────────────────────────────────
    with open(output_dir / 'all_files.txt', 'w', encoding='utf-8') as f:
        for fp in all_files:
            f.write(fp + '\n')

    # ── 5. 源路径映射（供 curate_corpus 做源语料级过滤）──────
    with open(output_dir / 'token_source.json', 'w', encoding='utf-8') as f:
        json.dump(token_source, f, ensure_ascii=False, indent=2)

    # ── 6. 词表指纹（v0.4.5）─────────────────────────
    # 声部槽 4→8 让 vocab 606→654，旧 token 文件与旧 checkpoint 都不再兼容。
    # 把指纹写进输出目录，下游加载前可比对，避免拿旧词表的 token 训练新模型
    # （那会静默错位，而不是报错）。
    try:
        from chopinote_dataset.tokenizer import REMITokenizer as _RT
        _tk = _RT()
        with open(output_dir / 'vocab_fingerprint.json', 'w', encoding='utf-8') as f:
            json.dump(_tk.vocab_fingerprint(), f, ensure_ascii=False, indent=2)
        print(f"词表指纹: {output_dir / 'vocab_fingerprint.json'} "
              f"(vocab={_tk.vocab_size}, voice_slots={_tk.MAX_VOICE_SLOTS})")
    except Exception as _e:  # noqa: BLE001
        print(f"警告: 未能写出 vocab_fingerprint.json: {_e}")

    print(f"\n成功: {converted} | 跳过: {skipped}")
    print(f"token: {token_dir}")
    print(f"源路径映射: {output_dir / 'token_source.json'} ({len(token_source)} 条)")


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""语料筛选过滤 + 难度分类 + 长曲切分。

在 `data/processed/tokens_v0.3.4/` 之上做四件事：

    stats   统计分布（按源语料 / 长度分位 / 过滤预览 / L1-L5 初步分布）
    filter  源语料黑名单 + 内容去重 + F1-F5 质量过滤
    split   超长曲目按小节边界切成多段（每段带 BOS/EOS，重新过 F1-F5）
    levels  四指标分级 → L1-L5 标签 + train/val 拆分

## 为什么分两层

`classify_complexity.py` 的 F1-F5 是对 **token 序列** 的质量过滤，它分不清
「乐理教材的 2 小节练习」和「一首短小序曲」——两者都可能是 2 小节。所以先在
**源语料层**按路径排除明显的非曲目（`Textbooks/`、`Tests/`），剩下的再走 F1-F5。
这样 `too_short` 统计才不会被教材残片污染。

## 长曲切分

模型 `max_seq_len=4096`，训练时超长序列会被随机裁剪成无关联碎片。所以：
`n_tokens > max_tokens` 的曲子按 `<Bar>` 边界切成多段，每段独立可训练
（带自己的 `<BOS>` / `<EOS>`，小节完整）。

切分是**自适应**的：逐小节累加，超过 `max_tokens` 就在上一个 `<Bar>` 处切开；
`--bar-chunk` 再叠加一个「最多 N 小节一段」的上限。单小节本身超过 `max_tokens`
时不再切（切开会破坏小节完整性），记为超限段。

切完的段**重新过 F1-F5** —— 碎片可能调性不完整。

## L1-L5 说明

这里的 L1-L5 是 `classify_complexity.py` 的四指标（Texture/Structure/Rhythm/Instr）
启发式分级，用于**课程训练**；与 `chopinote_bench` 的 L1-L5 评测维度**同名但无关**。

注意：`train_L*.txt` 目前**没有**训练脚本消费（`run_curriculum_training.py` 用
`--midi-train-list` / `--musicxml-train-list`）。本脚本只负责把产物做好。

## 用法

    python scripts/data/curate_corpus.py stats  --tokens-dir data/processed/tokens_v0.3.4
    python scripts/data/curate_corpus.py filter --tokens-dir data/processed/tokens_v0.3.4 \\
        --out data/processed/curated.json
    python scripts/data/curate_corpus.py split  --manifest data/processed/curated.json
    python scripts/data/curate_corpus.py levels --manifest data/processed/split_manifest.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

# ── 源语料黑名单（v0.4.4-fix18）────────────────────────────────
# 这些是「不是曲子」的源目录，按 raw 源路径判定：
#   Textbooks/ —— when-in-rome 里的乐理教材习题（201 个几小节的练习）
#   Tests/     —— when-in-rome 的测试样例（含与某首曲子内容相同的副本）
# 用户确认：Textbooks 全删，不保留任何 min_bars 例外。
SOURCE_BLACKLIST = (
    '/Textbooks/',
    '/Tests/',
    '/_meta/',
)

DEFAULT_MAX_TOKENS = 4096
DEFAULT_BAR_CHUNK = 32
DEFAULT_MIN_TOKENS = 50
DEFAULT_MIN_BARS = 8


# ═══════════════════════════════════════════════════════════════
#  辅助
# ═══════════════════════════════════════════════════════════════


def _read_tokens(path: str) -> list[int]:
    from chopinote_dataset.tokenizer import read_token_file
    return read_token_file(path)


def _write_tokens(path: Path, tokens: list[int]) -> None:
    from chopinote_dataset.tokenizer import write_token_file
    path.parent.mkdir(parents=True, exist_ok=True)
    write_token_file(str(path), tokens)


def _token_hash(tokens: list[int]) -> str:
    """token 序列内容的 md5（用于去重）。"""
    import struct
    h = hashlib.md5()
    h.update(struct.pack('<I', len(tokens)))
    h.update(struct.pack(f'<{len(tokens)}I', *tokens))
    return h.hexdigest()


def _source_of(fname: str, token_source: dict) -> str:
    """token 文件名 → 源语料标签（如 `MusicXML/openscore-lieder`）。

    优先取 `token_source.json` 里的原始 raw 相对路径；没有时返回
    `unknown/<stem 前的目录>` 之类可读的兜底。
    """
    rel = token_source.get(fname)
    if rel is None:
        return 'unknown'
    rel = str(rel)
    if rel.startswith('music21_corpus:'):
        return 'music21_corpus'
    parts = Path(rel).parts
    # `MusicXML/openscore-lieder/...` → `MusicXML/openscore-lieder`
    if len(parts) >= 2:
        return f'{parts[0]}/{parts[1]}'
    return parts[0] if parts else 'unknown'


def _is_blacklisted_source(rel: str) -> bool:
    if not rel:
        return False
    norm = str(rel).replace('\\', '/')
    return any(pat in norm for pat in SOURCE_BLACKLIST)


def _quantiles(values: list[int], qs=(0.5, 0.9, 0.95, 0.99)) -> dict:
    if not values:
        return {}
    s = sorted(values)
    out = {}
    for q in qs:
        i = min(len(s) - 1, int(len(s) * q))
        out[f'p{int(q * 100)}'] = int(s[i])
    out['min'] = int(s[0])
    out['max'] = int(s[-1])
    return out


def _init_classify():
    """初始化 classify_complexity 的 token ID 查找表。"""
    import scripts.classify_complexity as CC
    CC._init_lookups()
    return CC


# ═══════════════════════════════════════════════════════════════
#  stats
# ═══════════════════════════════════════════════════════════════


def cmd_stats(args) -> int:
    from chopinote_dataset.tokenizer import REMITokenizer
    tk = REMITokenizer()
    bar_id = tk.bar_token_id

    tokens_dir = Path(args.tokens_dir)
    tokens_dir.exists() or sys.exit(f'tokens 目录不存在: {tokens_dir}')
    token_source = _load_token_source(tokens_dir)

    files = _iter_source_tokens(tokens_dir)
    if not files:
        print(f'在 {tokens_dir} 下没有找到 .tokens 文件')
        return 1

    examples = files[:args.sample] if args.sample else files
    by_source: dict[str, list[int]] = defaultdict(list)   # source → [n_tokens]
    by_source_bars: dict[str, list[int]] = defaultdict(list)
    blacklisted_sources: set[str] = set()
    n_total = 0
    n_blacklisted = 0
    n_missing_source = 0

    for p in examples:
        rel = token_source.get(p.name)
        src = _source_of(p.name, token_source)
        if _is_blacklisted_source(rel or ''):
            n_blacklisted += 1
            blacklisted_sources.add(src)
        if rel is None:
            n_missing_source += 1
        try:
            toks = _read_tokens(str(p))
        except Exception:
            continue
        n_total += 1
        n_bars = sum(1 for t in toks if t == bar_id)
        by_source[src].append(len(toks))
        by_source_bars[src].append(n_bars)

    print(f'扫描 {tokens_dir}')
    print(f'  token 文件总数: {len(files)}（抽样 {n_total}）')
    if n_missing_source:
        print(f'  ⚠ {n_missing_source} 个文件缺 token_source 映射'
              f'（token_source.json 不存在或已过期）')

    print('\n=== 按源语料 ===')
    all_tokens: list[int] = []
    for src in sorted(by_source, key=lambda s: -len(by_source[s])):
        ls = by_source[src]
        bs = by_source_bars[src]
        all_tokens.extend(ls)
        q = _quantiles(ls, (0.5, 0.9, 0.99))
        print(f'  {src:44s} n={len(ls):5d}  '
              f'tokens p50={q.get("p50", 0):6d} p90={q.get("p90", 0):6d} '
              f'p99={q.get("p99", 0):6d} max={q.get("max", 0):7d}  '
              f'bars p50={_quantiles(bs, (0.5,)).get("p50", 0):4d}')
        if src in blacklisted_sources:
            print('    (源语料黑名单 → 会被排除)')

    print(f'\n  黑名单源文件: {n_blacklisted}/{n_total}')
    print(f'  长度分位: {_quantiles(all_tokens, (0.5, 0.9, 0.95, 0.99))}')
    over = sum(1 for v in all_tokens if v > args.max_tokens)
    print(f'  > max_tokens({args.max_tokens}): {over}/{n_total}')

    if args.out:
        report = {
            'tokens_dir': str(tokens_dir),
            'n_files': len(files), 'n_sampled': n_total,
            'n_blacklisted': n_blacklisted,
            'n_missing_source': n_missing_source,
            'by_source': {
                src: {
                    'n': len(by_source[src]),
                    'tokens': _quantiles(by_source[src]),
                    'bars': _quantiles(by_source_bars[src]),
                }
                for src in by_source
            },
            'over_max_tokens': over,
            'max_tokens': args.max_tokens,
            'generated_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        }
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
        print(f'\n统计已写入 {args.out}')
    return 0


# 切分产出的段文件名形如 `<stem>__part000.tokens`。它们派生自原始文件，
# 不能再被 stats/filter 当作原始曲目（否则重跑会把段当新曲目重复计数）。
_PART_SUFFIX = '__part'


def _is_derived_part(name: str) -> bool:
    return _PART_SUFFIX in name


def _iter_source_tokens(tokens_dir: Path) -> list[Path]:
    """列出 `tokens_dir` 下的**原始** token 文件（排除切分段）。"""
    return sorted(p for p in tokens_dir.glob('*.tokens')
                  if not _is_derived_part(p.name))


def _load_token_source(tokens_dir: Path) -> dict:
    """读 `<tokens_dir>/../token_source.json`（prepare_corpus 写出）。"""
    for cand in (tokens_dir / 'token_source.json',
                 tokens_dir.parent / 'token_source.json'):
        if cand.is_file():
            try:
                return json.loads(cand.read_text(encoding='utf-8'))
            except Exception:
                return {}
    return {}


# ═══════════════════════════════════════════════════════════════
#  filter
# ═══════════════════════════════════════════════════════════════


def cmd_filter(args) -> int:
    """源语料黑名单 + 内容去重 + F1-F5 → curated.json。"""
    CC = _init_classify()
    tokens_dir = Path(args.tokens_dir)
    token_source = _load_token_source(tokens_dir)

    files = _iter_source_tokens(tokens_dir)
    if args.sample:
        files = files[:args.sample]
    if not files:
        print(f'在 {tokens_dir} 下没有找到 .tokens 文件')
        return 1

    passed = []
    rejected = []
    seen_hash: dict[str, str] = {}
    stats = Counter()
    started = time.time()

    for i, p in enumerate(files):
        rel = token_source.get(p.name)
        src = _source_of(p.name, token_source)

        # ── 第一层：源语料黑名单 ──────────────────────────
        if _is_blacklisted_source(rel or ''):
            rejected.append({
                'file': p.name, 'source': src,
                'filter': 'source_blacklist',
                'detail': {'source_path': rel},
            })
            stats['source_blacklist'] += 1
            continue

        # ── 内容去重（先读 token）─────────────────────────
        try:
            toks = _read_tokens(str(p))
        except Exception as e:  # noqa: BLE001
            rejected.append({'file': p.name, 'source': src,
                             'filter': 'read_error', 'detail': {'error': str(e)}})
            stats['read_error'] += 1
            continue
        h = _token_hash(toks)
        if h in seen_hash:
            rejected.append({
                'file': p.name, 'source': src,
                'filter': 'duplicate',
                'detail': {'same_as': seen_hash[h]},
            })
            stats['duplicate'] += 1
            continue
        seen_hash[h] = p.name

        # ── 第二层：复用 classify_complexity 的 F1-F5 ──────
        result = CC.process_file(str(p))
        status = result.get('status')
        if status == 'pass':
            m = result['metrics']
            passed.append({
                'file': p.name, 'source': src,
                'metrics': m,
            })
            stats['pass'] += 1
        elif status == 'reject':
            rejected.append({
                'file': p.name, 'source': src,
                'filter': result.get('filter', 'unknown'),
                'detail': result.get('detail', {}),
            })
            stats[f'reject:{result.get("filter", "unknown")}'] += 1
        else:
            rejected.append({
                'file': p.name, 'source': src,
                'filter': 'error',
                'detail': {'reason': result.get('reason', '')},
            })
            stats['error'] += 1

        if (i + 1) % 200 == 0:
            print(f'  进度 {i + 1}/{len(files)}  '
                  f'{time.time() - started:.0f}s  {dict(stats)}', flush=True)

    print(f'\n=== 过滤结果（{len(files)} 文件，{time.time() - started:.0f}s）===')
    print(f'  通过: {stats["pass"]}')
    for k in sorted(stats):
        if k != 'pass':
            print(f'  {k}: {stats[k]}')

    out = {
        'tokens_dir': str(tokens_dir),
        'n_files': len(files),
        'n_passed': len(passed),
        'n_rejected': len(rejected),
        'stats': dict(stats),
        'passed': passed,
        'rejected': rejected,
        'generated_at': time.strftime('%Y-%m-%d %H:%M:%S'),
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2),
                        encoding='utf-8')
    print(f'\n已写入 {out_path}')
    return 0


# ═══════════════════════════════════════════════════════════════
#  split
# ═══════════════════════════════════════════════════════════════


def _split_tokens_at_bars(tokens: list[int], bar_id: int,
                          max_tokens: int, bar_chunk: int) -> list[list[int]]:
    """把超长 token 序列按 `<Bar>` 边界切成多段。

    每条输出段都自带 `<BOS>` / `<EOS>`。切点是**自适应**的：逐小节累加，
    在「再加一个小节就会超过 max_tokens」或「已满 bar_chunk 小节」时切开。

    单小节本身超过 max_tokens 时不再切（切开破坏小节完整性），该小节独占一段。
    """
    from chopinote_dataset.tokenizer import REMITokenizer
    tk = REMITokenizer()
    bos, eos = tk.bos_token_id, tk.eos_token_id

    # 去掉首尾的 BOS/EOS（如果存在）
    core = tokens
    if core and core[0] == bos:
        core = core[1:]
    if core and core[-1] == eos:
        core = core[:-1]

    bar_pos = [i for i, t in enumerate(core) if t == bar_id]
    if not bar_pos:
        # 没有小节标记：整段作为一段（无法按小节切）
        return [[bos] + core + [eos]]

    # 小节区间: [bar_pos[k], bar_pos[k+1])，最后一段到 core 末尾
    spans = []
    for k, start in enumerate(bar_pos):
        end = bar_pos[k + 1] if k + 1 < len(bar_pos) else len(core)
        spans.append((start, end))

    # 第一个 `<Bar>` 之前的引导内容（如开头的 Tonic/TimeSig）并入第一段
    lead = bar_pos[0]
    out: list[list[int]] = []
    cur_start = 0
    cur_len = lead
    cur_bars = 0
    for k, (start, end) in enumerate(spans):
        seg_len = end - start
        # 加入当前小节后是否超限？超则先结算当前段
        if cur_bars > 0 and (cur_len + seg_len > max_tokens
                             or cur_bars >= bar_chunk):
            out.append([bos] + core[cur_start:start] + [eos])
            cur_start = start
            cur_len = 0
            cur_bars = 0
        cur_len += seg_len
        cur_bars += 1
    out.append([bos] + core[cur_start:] + [eos])
    return out


def cmd_split(args) -> int:
    """把 curated 里的超长曲目按小节边界切段，每段重新过 F1-F5。"""
    CC = _init_classify()
    from chopinote_dataset.tokenizer import REMITokenizer
    tk = REMITokenizer()
    bar_id = tk.bar_token_id

    manifest = Path(args.manifest)
    data = json.loads(manifest.read_text(encoding='utf-8'))
    tokens_dir = Path(data.get('tokens_dir', 'data/processed/tokens_v0.3.4'))
    token_source = _load_token_source(tokens_dir)

    # v0.4.4-fix18: 切分段必须落在 `tokens_v0.3.4/` 里。
    # `TokenDataset._resolve_path` 只按 `data_dir/tokens_v0.3.4/<basename>` 找，
    # 写到兄弟目录 `tokens_v0.3.4_parts/` 会让 split 产物在训练时全部解析失败。
    parts_dir = Path(args.parts_dir) if args.parts_dir else tokens_dir
    parts_dir.mkdir(parents=True, exist_ok=True)

    pieces = []
    n_split = 0
    n_parts = 0
    n_part_rejected = 0
    n_part_keep = 0
    split_log = []

    for item in data.get('passed', []):
        fname = item['file']
        p = tokens_dir / fname
        m = item.get('metrics', {})
        n_tokens = m.get('n_tokens', 0)

        if n_tokens <= args.max_tokens:
            pieces.append({
                'file': str(p), 'source': item.get('source', 'unknown'),
                'metrics': m, 'split': False,
            })
            continue

        # ── 超长 → 切分 ────────────────────────────────────
        toks = _read_tokens(str(p))
        chunks = _split_tokens_at_bars(toks, bar_id,
                                       args.max_tokens, args.bar_chunk)
        if len(chunks) <= 1:
            # 切不开（单小节超限或没有 Bar）→ 原样保留
            pieces.append({
                'file': str(p), 'source': item.get('source', 'unknown'),
                'metrics': m, 'split': False,
            })
            continue

        n_split += 1
        stem = Path(fname).stem
        kept = 0
        rejected_here = 0
        for ei, chunk in enumerate(chunks):
            part_name = f'{stem}__part{ei:03d}.tokens'
            part_path = parts_dir / part_name
            _write_tokens(part_path, chunk)

            # 每段重新过 F1-F5
            r = CC.process_file(str(part_path))
            if r.get('status') == 'pass':
                pm = r['metrics']
                pieces.append({
                    'file': str(part_path),
                    'source': item.get('source', 'unknown'),
                    'metrics': pm, 'split': True,
                    'source_file': fname,
                    'part_index': ei,
                    'total_parts': len(chunks),
                })
                n_parts += 1
                n_part_keep += 1
                kept += 1
            else:
                n_part_rejected += 1
                rejected_here += 1
                # 段不合格：删除已写出的文件，避免游离
                try:
                    part_path.unlink()
                except OSError:
                    pass
            # 记日志（前 3 个样例）
            if len(split_log) < 5:
                split_log.append({
                    'source_file': fname, 'part_index': ei,
                    'total_parts': len(chunks),
                    'n_tokens': len(chunk),
                    'status': r.get('status'),
                    'filter': r.get('filter'),
                })
        split_log and None
        print(f'  切分 {fname}: {len(chunks)} 段 → 保留 {kept}, '
              f'丢弃 {rejected_here}', flush=True)

    print(f'\n=== 切分结果 ===')
    print(f'  超长切分曲目: {n_split}')
    print(f'  产出独立段: {n_parts}（通过 F1-F5）')
    print(f'  段被 F1-F5 拒绝: {n_part_rejected}')
    print(f'  最终 pieces: {len(pieces)}')

    out = {
        'tokens_dir': str(tokens_dir),
        'parts_dir': str(parts_dir),
        'max_tokens': args.max_tokens,
        'bar_chunk': args.bar_chunk,
        'n_split_pieces': n_split,
        'n_parts': n_parts,
        'n_part_rejected': n_part_rejected,
        'pieces': pieces,
        'split_log': split_log,
        'generated_at': time.strftime('%Y-%m-%d %H:%M:%S'),
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2),
                        encoding='utf-8')
    print(f'\n已写入 {out_path}')
    return 0


# ═══════════════════════════════════════════════════════════════
#  levels
# ═══════════════════════════════════════════════════════════════


def cmd_levels(args) -> int:
    """四指标 → L1-L5 + train/val 拆分。

    切分段与其源曲目共享 `source_file`；拆分必须**按源曲目分组**，
    否则同一首曲子的不同段会分别落进 train 和 val，造成数据泄漏。
    """
    CC = _init_classify()

    manifest = Path(args.manifest)
    data = json.loads(manifest.read_text(encoding='utf-8'))
    pieces = data.get('pieces', [])
    if not pieces:
        print('manifest 里没有 pieces')
        return 1

    import random
    rng = random.Random(args.seed)

    def _group_key(item: dict) -> str:
        sf = item.get('source_file')
        if sf:
            return sf
        return Path(item.get('file', '')).name

    by_level: dict[int, list[dict]] = defaultdict(list)
    for item in pieces:
        m = item.get('metrics', {})
        level = m.get('level')
        if level is None:
            level = CC.compute_level(
                m.get('texture', 3), m.get('structure', 3),
                m.get('rhythm', 3), m.get('instr', 2))
        by_level[level].append(item)

    # 按源曲目分组，整组进同一个 split
    groups: dict[str, list[dict]] = defaultdict(list)
    for item in pieces:
        groups[_group_key(item)].append(item)
    group_keys = sorted(groups)
    rng.shuffle(group_keys)
    total = len(pieces)
    n_train_target = int(total * args.train_ratio)
    # 至少留一个组给 val，否则整组分配会把 val 挤空（组数少时尤其明显）
    if len(group_keys) > 1:
        n_train_target = min(n_train_target,
                             total - len(groups[group_keys[-1]]))
    train_groups: set[str] = set()
    n_train_items = 0
    for k in group_keys:
        if train_groups and n_train_items >= n_train_target:
            break
        train_groups.add(k)
        n_train_items += len(groups[k])
    # 兜底：若把全部组都划进 train，退回一个组到 val
    if len(train_groups) == len(group_keys) and len(group_keys) > 1:
        train_groups.discard(group_keys[-1])

    print(f'总 pieces: {len(pieces)} | 源曲目分组: {len(groups)}')
    for lv in sorted(by_level):
        print(f'  Level {lv}: {len(by_level[lv])}')

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    labels = {'pieces': [], 'by_level': {}, 'split_unit': 'source_file'}
    for lv in sorted(by_level):
        items = by_level[lv]
        train = sorted((x for x in items if _group_key(x) in train_groups),
                       key=lambda x: x['file'])
        val = sorted((x for x in items if _group_key(x) not in train_groups),
                     key=lambda x: x['file'])

        train_path = out_dir / f'train_L{lv}.txt'
        val_path = out_dir / f'val_L{lv}.txt'
        train_path.write_text('\n'.join(x['file'] for x in train)
                              + ('\n' if train else ''), encoding='utf-8')
        val_path.write_text('\n'.join(x['file'] for x in val)
                            + ('\n' if val else ''), encoding='utf-8')

        labels['by_level'][str(lv)] = {
            'n': len(items), 'train': len(train), 'val': len(val),
        }
        labels['pieces'].extend(
            {'file': x['file'], 'level': lv,
             'source_file': x.get('source_file'),
             'group': _group_key(x)}
            for x in items)

    labels['generated_at'] = time.strftime('%Y-%m-%d %H:%M:%S')
    labels['seed'] = args.seed
    labels['train_ratio'] = args.train_ratio

    lab_path = out_dir / 'complexity_labels.json'
    lab_path.write_text(json.dumps(labels, ensure_ascii=False, indent=2),
                        encoding='utf-8')

    print(f'\ntrain_L*.txt / val_L*.txt 已写入 {out_dir}')
    print(f'标签已写入 {lab_path}')
    return 0


# ═══════════════════════════════════════════════════════════════
#  CLI
# ═══════════════════════════════════════════════════════════════


def main() -> int:
    ap = argparse.ArgumentParser(
        description='语料筛选过滤 + 难度分类 + 长曲切分',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__)
    sub = ap.add_subparsers(dest='cmd', required=True)

    # stats
    p = sub.add_parser('stats', help='统计分布')
    p.add_argument('--tokens-dir', default='data/processed/tokens_v0.3.4')
    p.add_argument('--out', default=None, help='统计 JSON 输出路径')
    p.add_argument('--max-tokens', type=int, default=DEFAULT_MAX_TOKENS)
    p.add_argument('--sample', type=int, default=0,
                   help='只抽样前 N 个文件（0=全部）')

    # filter
    p = sub.add_parser('filter', help='源语料过滤 + 去重 + F1-F5')
    p.add_argument('--tokens-dir', default='data/processed/tokens_v0.3.4')
    p.add_argument('--out', default='data/processed/curated.json')
    p.add_argument('--sample', type=int, default=0)

    # split
    p = sub.add_parser('split', help='超长曲目按小节边界切分')
    p.add_argument('--manifest', default='data/processed/curated.json')
    p.add_argument('--parts-dir', default=None)
    p.add_argument('--out', default='data/processed/split_manifest.json')
    p.add_argument('--max-tokens', type=int, default=DEFAULT_MAX_TOKENS)
    p.add_argument('--bar-chunk', type=int, default=DEFAULT_BAR_CHUNK)

    # levels
    p = sub.add_parser('levels', help='L1-L5 分级 + train/val 拆分')
    p.add_argument('--manifest', default='data/processed/split_manifest.json')
    p.add_argument('--out-dir', default='data/processed')
    p.add_argument('--train-ratio', type=float, default=0.9)
    p.add_argument('--seed', type=int, default=42)

    args = ap.parse_args()
    return {
        'stats': cmd_stats,
        'filter': cmd_filter,
        'split': cmd_split,
        'levels': cmd_levels,
    }[args.cmd](args)


if __name__ == '__main__':
    sys.exit(main())

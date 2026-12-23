#!/usr/bin/env python3
"""一键下载 Chopinote 训练用的公开 raw 数据源。

    python scripts/data/download_raw_corpora.py --list
    python scripts/data/download_raw_corpora.py --all
    python scripts/data/download_raw_corpora.py --source maestro --source musicnet

## 数据源与实测可达性（2026-12 探测）

| key            | 格式      | 体积    | 主机          | 速度      |
|----------------|-----------|---------|---------------|-----------|
| `asap`         | MusicXML  | ~80 MB  | GitHub        | 快        |
| `when-in-rome` | MusicXML  | ~33 MB  | GitHub        | 快        |
| `maestro`      | MIDI      | ~58 MB  | Google Cloud  | 快        |
| `musicnet`     | MIDI      | ~2.6 MB | Zenodo        | 慢        |
| `piano-midi`   | MIDI      | ~小     | GitHub        | 快        |
| `pdmx`         | PDMX JSON | 2.2 GB  | Zenodo        | **极慢**  |

`pdmx` 单连接实测 0.13 MB/s，完整下载约需 5 小时，因此默认**不**包含在
`--all` 里，需要显式 `--source pdmx`（或 `--include-slow`）。Zenodo 不支持
HTTP Range 断点续传（返回 200 而非 206），中断后需重下。

## 目录约定

下载内容落在 `data/raw/<key>/`，与现有 `data/raw/MusicXML/asap/` 布局兼容：

    data/raw/
      MusicXML/asap/...            ASAP（已是此布局）
      MusicXML/when-in-rome/...    When-in-Rome
      MIDI/maestro/...             MAESTRO
      MIDI/musicnet/...            MusicNet
      MIDI/piano-midi/...          piano-midi.de 镜像
      PDMX/pdmx/...                PDMX JSON

每个源完成后写 `data/raw/<key>/.download_done` 标记，重复运行时跳过。
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tarfile
import time
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
_RAW_ROOT = _REPO_ROOT / 'data' / 'raw'

_UA = 'Mozilla/5.0 (chopinote-downloader)'


@dataclass
class Source:
    """一个可下载的数据源。

    Attributes:
        key: 命令行用的标识。
        fmt: 落盘格式（MusicXML / MIDI / PDMX）。
        url: 归档下载地址。
        dest: 相对 `data/raw/` 的目标目录。
        license: 许可（仅记录，不做法律判断）。
        slow: 是否为慢速主机（默认不随 `--all` 下载）。
        strip_components: 解压时剥掉的路径层数（0 = 保留归档根目录）。
        note: 额外说明。
    """

    key: str
    fmt: str
    url: str
    dest: str
    license: str
    slow: bool = False
    strip_components: int = 0
    note: str = ''
    # 归档内需要保留的扩展名（None = 全部保留）
    keep_ext: tuple[str, ...] | None = None

    @property
    def dest_path(self) -> Path:
        return _RAW_ROOT / self.dest


SOURCES: dict[str, Source] = {
    'asap': Source(
        key='asap',
        fmt='MusicXML',
        url='https://codeload.github.com/fosfrancesco/asap-dataset/tar.gz/refs/heads/master',
        dest='MusicXML/asap',
        license='CC BY-NC-SA 4.0（非商用）',
        strip_components=1,
        keep_ext=('.musicxml', '.xml', '.mxl', '.mid', '.midi', '.json', '.tsv'),
        note='钢琴独奏，附带演奏 MIDI 与对齐标注',
    ),
    'when-in-rome': Source(
        key='when-in-rome',
        fmt='MusicXML',
        url='https://codeload.github.com/MarkGotham/When-in-Rome/tar.gz/refs/heads/master',
        dest='MusicXML/when-in-rome',
        license='见仓库 LICENSE（各子语料不同）',
        strip_components=1,
        keep_ext=('.musicxml', '.xml', '.mxl', '.krn'),
        note='~765 个 MusicXML：钢琴奏鸣曲 / 艺术歌曲 / 室内乐 / 管弦乐',
    ),
    # ── MusicXML 主力（CC0，可商用）──────────────────────────────
    'openscore-lieder': Source(
        key='openscore-lieder',
        fmt='MusicXML',
        url='https://codeload.github.com/OpenScore/Lieder/tar.gz/refs/heads/main',
        dest='MusicXML/openscore-lieder',
        license='CC0-1.0（公有领域，可商用）',
        strip_components=2,
        keep_ext=('.mxl', '.musicxml', '.xml'),
        note='**1462 个 MusicXML**（艺术歌曲），MusicXML 最大的单一增量',
    ),
    'openscore-quartets': Source(
        key='openscore-quartets',
        fmt='MusicXML',
        url='https://codeload.github.com/OpenScore/StringQuartets/tar.gz/refs/heads/main',
        dest='MusicXML/openscore-quartets',
        license='CC0-1.0（公有领域，可商用）',
        strip_components=2,
        keep_ext=('.mxl', '.musicxml', '.xml'),
        note='196 个 MusicXML（弦乐四重奏）',
    ),
    'pdmx-mxl': Source(
        key='pdmx-mxl',
        fmt='MusicXML',
        url='https://zenodo.org/records/15571083/files/mxl.tar.gz',
        dest='MusicXML/pdmx',
        license='CC BY 4.0',
        slow=True,
        keep_ext=('.mxl', '.musicxml', '.xml'),
        note='PDMX 的 MusicXML 部分（**约 25 万首**）。1.9 GB，Zenodo 实测 '
             '0.43 MB/s ≈ 1.2 小时，不支持断点续传',
    ),
    'maestro': Source(
        key='maestro',
        fmt='MIDI',
        url='https://storage.googleapis.com/magentadata/datasets/maestro/v3.0.0/maestro-v3.0.0-midi.zip',
        dest='MIDI/maestro',
        license='CC BY-NC-SA 4.0（非商用）',
        keep_ext=('.mid', '.midi', '.csv', '.json', '.txt'),
        note='MAESTRO v3.0.0，1184 首钢琴演奏 MIDI',
    ),
    'musicnet': Source(
        key='musicnet',
        fmt='MIDI',
        url='https://zenodo.org/records/5120004/files/musicnet_midis.tar.gz',
        dest='MIDI/musicnet',
        license='CC BY 4.0',
        slow=True,
        keep_ext=('.mid', '.midi', '.csv'),
        note='341 个 MIDI（只取 midis 子集，不下 11 GB 的 musicnet.tar.gz）',
    ),
    'piano-midi': Source(
        key='piano-midi',
        fmt='MIDI',
        url='https://codeload.github.com/cheriell/ClassicalPianoMIDI-dataset/tar.gz/refs/heads/main',
        dest='MIDI/piano-midi',
        license='见仓库 COPYRIGHT（piano-midi.de 镜像）',
        strip_components=1,
        keep_ext=('.mid', '.midi', '.csv'),
        note='piano-midi.de 的 GitHub 镜像',
    ),
    'pdmx': Source(
        key='pdmx',
        fmt='PDMX',
        url='https://zenodo.org/records/15571083/files/data.tar.gz',
        dest='PDMX/pdmx',
        license='见 Zenodo 记录（公有领域 MusicXML 语料）',
        slow=True,
        keep_ext=('.json', '.csv', '.txt'),
        note='PDMX JSON（`PDMXToREMI` 消费的格式）。2.2 GB，Zenodo 极慢'
             '（实测 0.13 MB/s ≈ 5 小时），不支持断点续传',
    ),
}


def _human(n: float) -> str:
    for unit in ('B', 'KB', 'MB', 'GB'):
        if n < 1024:
            return f'{n:.1f}{unit}'
        n /= 1024
    return f'{n:.1f}TB'


def _download(url: str, target: Path, *, timeout: int = 60) -> int:
    """下载 url 到 target，返回字节数。

    写入 `.part` 临时文件，成功后 rename —— 中断不会留下看似完整的文件。
    Zenodo 不支持 Range 续传，因此这里不做断点续传。
    """
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_suffix(target.suffix + '.part')
    req = urllib.request.Request(url, headers={'User-Agent': _UA})

    t0 = time.time()
    n = 0
    last_report = t0
    with urllib.request.urlopen(req, timeout=timeout) as resp, \
            open(part, 'wb') as fh:
        total = int(resp.headers.get('Content-Length') or 0)
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            fh.write(chunk)
            n += len(chunk)
            now = time.time()
            if now - last_report >= 10:
                last_report = now
                rate = n / max(now - t0, 1e-6)
                if total:
                    pct = 100.0 * n / total
                    print(f'    {_human(n)} / {_human(total)} '
                          f'({pct:.1f}%)  {_human(rate)}/s',
                          flush=True)
                else:
                    print(f'    {_human(n)}  {_human(rate)}/s', flush=True)

    part.replace(target)
    elapsed = max(time.time() - t0, 1e-6)
    print(f'    完成 {_human(n)}，用时 {elapsed:.0f}s '
          f'({_human(n / elapsed)}/s)', flush=True)
    return n


def _safe_extract_members(names: list[str], strip: int,
                          keep_ext: tuple[str, ...] | None):
    """过滤归档条目：剥离 strip 层、只保留白名单扩展名、拒绝路径穿越。"""
    out = []
    for name in names:
        if name.endswith('/'):
            continue
        if keep_ext and not name.lower().endswith(keep_ext):
            continue
        parts = Path(name).parts
        if len(parts) <= strip:
            continue
        rel = Path(*parts[strip:])
        if rel.is_absolute() or '..' in rel.parts:
            print(f'    跳过可疑路径: {name}', flush=True)
            continue
        out.append((name, rel))
    return out


def _archive_kind(archive: Path) -> str:
    """按**内容魔数**判定归档格式，不看文件名。

    codeload 的 URL 形如 `.../tar.gz/refs/heads/main`，末段是分支名而非
    扩展名，按文件名判断会失败。
    """
    with open(archive, 'rb') as fh:
        head = fh.read(4)
    if head[:2] == b'PK':
        return 'zip'
    if head[:2] == b'\x1f\x8b':
        return 'tar.gz'
    # 裸 tar 的 magic 在 offset 257
    with open(archive, 'rb') as fh:
        fh.seek(257)
        if fh.read(5) == b'ustar':
            return 'tar'
    return 'unknown'


def _extract(archive: Path, dest: Path, src: Source) -> int:
    """解压归档到 dest，返回写出的文件数。"""
    dest.mkdir(parents=True, exist_ok=True)
    written = 0
    kind = _archive_kind(archive)

    if kind == 'zip':
        with zipfile.ZipFile(archive) as zf:
            pairs = _safe_extract_members(zf.namelist(), src.strip_components,
                                          src.keep_ext)
            for member, rel in pairs:
                target = dest / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(member) as fh, open(target, 'wb') as out:
                    shutil.copyfileobj(fh, out)
                written += 1
    elif kind in ('tar.gz', 'tar'):
        mode = 'r:gz' if kind == 'tar.gz' else 'r'
        with tarfile.open(archive, mode) as tf:
            members = tf.getmembers()
            pairs = _safe_extract_members([m.name for m in members],
                                          src.strip_components, src.keep_ext)
            keep = {n: r for n, r in pairs}
            for m in members:
                rel = keep.get(m.name)
                if rel is None:
                    continue
                if not m.isfile():
                    continue
                target = dest / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                extracted = tf.extractfile(m)
                if extracted is None:
                    continue
                with extracted, open(target, 'wb') as out:
                    shutil.copyfileobj(extracted, out)
                written += 1
    else:
        raise ValueError(f'未知归档格式（魔数不识别）: {archive.name}')
    return written


def _count_files(root: Path, exts: tuple[str, ...]) -> int:
    return sum(1 for p in root.rglob('*')
               if p.is_file() and p.suffix.lower() in exts)


def fetch(src: Source, *, keep_archive: bool = False) -> bool:
    """下载并解压一个数据源。已完成（存在 .download_done）则跳过。"""
    dest = src.dest_path
    marker = dest / '.download_done'
    if marker.exists():
        print(f'[{src.key}] 已完成，跳过（删除 {marker} 可重新下载）')
        return True

    print(f'[{src.key}] {src.fmt} → {dest.relative_to(_RAW_ROOT)}')
    print(f'    许可: {src.license}')
    if src.note:
        print(f'    说明: {src.note}')
    if src.slow:
        print('    ⚠ 慢速主机，完整下载可能需要数小时', flush=True)

    archive = _RAW_ROOT / '_archives' / Path(src.url).name
    try:
        if not archive.exists():
            _download(src.url, archive)
        else:
            print(f'    归档已存在: {archive.name}（删除可重下）')
        written = _extract(archive, dest, src)
    except (urllib.error.URLError, OSError, ValueError, zipfile.BadZipFile,
            tarfile.TarError) as e:
        print(f'    ✗ 失败: {type(e).__name__}: {e}', flush=True)
        return False

    print(f'    解压 {written} 个文件', flush=True)
    if written == 0:
        print('    ✗ 未解出任何文件 —— 归档结构可能与预期不符', flush=True)
        return False

    counts = {}
    for label, exts in (('MusicXML', ('.musicxml', '.xml', '.mxl')),
                        ('MIDI', ('.mid', '.midi')),
                        ('JSON', ('.json',))):
        c = _count_files(dest, exts)
        if c:
            counts[label] = c
    print(f'    文件统计: {counts or "无匹配扩展名"}', flush=True)

    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(json.dumps({
        'key': src.key, 'url': src.url, 'license': src.license,
        'files': written, 'counts': counts,
        'fetched_at': time.strftime('%Y-%m-%d %H:%M:%S'),
    }, ensure_ascii=False, indent=2), encoding='utf-8')

    if not keep_archive:
        try:
            archive.unlink()
        except OSError:
            pass
    print(f'    ✓ 完成', flush=True)
    return True


def main() -> int:
    ap = argparse.ArgumentParser(
        description='下载 Chopinote 训练用的公开 raw 数据源',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__)
    ap.add_argument('--list', action='store_true', help='列出数据源后退出')
    ap.add_argument('--all', action='store_true',
                    help='下载全部快速源（不含 --include-slow）')
    ap.add_argument('--source', action='append', default=[],
                    metavar='KEY', choices=sorted(SOURCES),
                    help='下载指定源，可重复')
    ap.add_argument('--include-slow', action='store_true',
                    help='--all 时也包含慢速源（Zenodo）')
    ap.add_argument('--keep-archive', action='store_true',
                    help='保留下载的压缩包（默认解压后删除）')
    ap.add_argument('--raw-root', default=None,
                    help='覆盖目标根目录（默认 data/raw）')
    args = ap.parse_args()

    global _RAW_ROOT
    if args.raw_root:
        _RAW_ROOT = Path(args.raw_root).resolve()

    if args.list or (not args.all and not args.source):
        print('可用数据源:\n')
        for key in sorted(SOURCES):
            s = SOURCES[key]
            flag = ' [慢速]' if s.slow else ''
            print(f'  {key:14s} {s.fmt:9s} {s.license}{flag}')
            print(f'                 {s.note}')
        print('\n用法: --all  或  --source <key> [--source ...]')
        return 0

    keys = list(args.source)
    if args.all:
        keys += [k for k in SOURCES
                 if not SOURCES[k].slow or args.include_slow]
    keys = list(dict.fromkeys(keys))

    print(f'目标根目录: {_RAW_ROOT}')
    print(f'待下载 {len(keys)} 个源: {", ".join(keys)}\n')

    ok, failed = [], []
    for key in keys:
        if fetch(SOURCES[key], keep_archive=args.keep_archive):
            ok.append(key)
        else:
            failed.append(key)
        print()

    print('=' * 60)
    print(f'成功 {len(ok)}: {", ".join(ok) or "无"}')
    if failed:
        print(f'失败 {len(failed)}: {", ".join(failed)}')
    print(f'数据位于 {_RAW_ROOT}')
    print('下一步: python scripts/generate/prepare_corpus.py --include-local'
          ' --include-midi')
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())

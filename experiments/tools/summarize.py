"""汇总 records/ 生成对比表。

用法:
    python experiments/tools/summarize.py                      # 全部 suite
    python experiments/tools/summarize.py --suite arch         # 单个
    python experiments/tools/summarize.py --csv                # 输出 CSV

Δ 相对同 suite 同 seed 的 baseline。baseline 跑多个 seed 时，
会给出波动范围作为「有差异」的判定门槛。
"""

from __future__ import annotations

import argparse
import csv
import io
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from schema import load_suite  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent.parent
EXPERIMENTS = ROOT / 'experiments'
RECORDS = EXPERIMENTS / 'records'
SUITES = EXPERIMENTS / 'suites'

STATUS_ICON = {'✅': 'done', '❌': 'failed', '⏸': 'pending', '🔍': 'dry-run'}


def parse_record(path: Path) -> dict | None:
    """从 record Markdown 提取状态、seed、档位与指标。"""
    try:
        text = path.read_text(encoding='utf-8')
    except OSError:
        return None

    def field(pattern: str) -> str | None:
        m = re.search(pattern, text)
        return m.group(1).strip() if m else None

    status = field(r'- 状态: (\S+)') or '?'
    tier = field(r'- 档位: `([^`]+)`') or '?'
    seed = field(r'- seed: `([^`]+)`') or '?'

    metrics: dict[str, str] = {}
    in_metrics = False
    for line in text.splitlines():
        if line.startswith('## 指标'):
            in_metrics = True
            continue
        if line.startswith('## ') and in_metrics:
            break
        if in_metrics and line.startswith('|') and '---' not in line:
            cells = [c.strip() for c in line.strip('|').split('|')]
            if len(cells) == 2 and cells[0] != '指标':
                metrics[cells[0]] = cells[1]
    return {'path': path, 'status': status, 'tier': tier,
            'seed': seed, 'metrics': metrics}


def collect(suite_filter: str | None = None) -> dict[str, list[dict]]:
    """按 suite 收集 record，文件名格式 <id>__seed<N>.md。"""
    out: dict[str, list[dict]] = {}
    if not RECORDS.exists():
        return out
    for suite_dir in sorted(RECORDS.iterdir()):
        if not suite_dir.is_dir():
            continue
        if suite_filter and suite_dir.name != suite_filter:
            continue
        rows = []
        for path in sorted(suite_dir.glob('*.md')):
            rec = parse_record(path)
            if rec is None:
                continue
            stem = path.stem
            if '__seed' in stem:
                tid, seed = stem.rsplit('__seed', 1)
            else:
                tid, seed = stem, rec['seed']
            rec['id'] = tid
            rec['seed'] = seed
            rows.append(rec)
        if rows:
            out[suite_dir.name] = rows
    return out


def _to_float(v: str | None) -> float | None:
    if v is None:
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def baseline_stats(rows: list[dict]) -> tuple[dict[str, float], dict[str, tuple[float, float]]]:
    """baseline 的均值与波动范围（多 seed）。"""
    base = [r for r in rows if r['id'] == 'baseline']
    means: dict[str, float] = {}
    spread: dict[str, tuple[float, float]] = {}
    if not base:
        return means, spread
    keys = {k for r in base for k in r['metrics']}
    for k in keys:
        vals = [v for v in (_to_float(r['metrics'].get(k)) for r in base) if v is not None]
        if not vals:
            continue
        means[k] = sum(vals) / len(vals)
        spread[k] = (min(vals), max(vals))
    return means, spread


def render_markdown(data: dict[str, list[dict]]) -> str:
    lines = ['# 消融试验汇总', '',
             '由 `experiments/tools/summarize.py` 生成；Δ 相对同 suite 的 baseline 均值。',
             'baseline 跑多个 seed 时，`波动` 列给出该指标的 seed 间范围。', '']
    for suite, rows in data.items():
        means, spread = baseline_stats(rows)
        lines += [f'## {suite}', '']
        metric_keys = sorted({k for r in rows for k in r['metrics']})
        if not metric_keys:
            lines += ['（无指标）', '']
            continue
        header = ['试验', 'tier', 'seed', '状态']
        for k in metric_keys:
            header += [k, f'Δ {k}']
        header.append('波动')
        lines += ['| ' + ' | '.join(header) + ' |',
                  '|' + '---|' * len(header)]

        for r in sorted(rows, key=lambda x: (x['id'] != 'baseline', x['id'], x['seed'])):
            cells = [r['id'], r['tier'], r['seed'], r['status']]
            notes = []
            for k in metric_keys:
                raw = r['metrics'].get(k)
                val = _to_float(raw)
                cells.append(raw if raw is not None else '—')
                base = means.get(k)
                if val is None or base is None or r['id'] == 'baseline':
                    cells.append('—')
                    continue
                delta = val - base
                cells.append(f'{delta:+.4g}')
                lo, hi = spread.get(k, (base, base))
                width = hi - lo
                if width <= 0:
                    notes.append(f'{k}: baseline 仅 1 个 seed，无法判定显著性')
                elif abs(delta) <= width:
                    notes.append(f'{k}: Δ 在波动内（无差异）')
                else:
                    notes.append(f'{k}: Δ 超出波动 {abs(delta) / width:.1f}x')
            cells.append('；'.join(notes) if notes else '—')
            lines.append('| ' + ' | '.join(str(c) for c in cells) + ' |')
        lines.append('')
    return '\n'.join(lines)


def render_csv(data: dict[str, list[dict]]) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(['suite', 'id', 'tier', 'seed', 'status', 'metric', 'value', 'delta'])
    for suite, rows in data.items():
        means, _ = baseline_stats(rows)
        for r in rows:
            if not r['metrics']:
                writer.writerow([suite, r['id'], r['tier'], r['seed'], r['status'], '', '', ''])
                continue
            for k, raw in sorted(r['metrics'].items()):
                val = _to_float(raw)
                base = means.get(k)
                delta = '' if (val is None or base is None or r['id'] == 'baseline') \
                    else f'{val - base:.6g}'
                writer.writerow([suite, r['id'], r['tier'], r['seed'],
                                 r['status'], k, raw, delta])
    return buf.getvalue()


def main() -> int:
    ap = argparse.ArgumentParser(description='汇总消融试验记录')
    ap.add_argument('--suite', default=None)
    ap.add_argument('--csv', action='store_true', help='输出 CSV 而非 Markdown')
    ap.add_argument('--out', default=None, help='写入文件；省略则打印到 stdout')
    args = ap.parse_args()

    # 先校验 suite 声明，避免 record 与 schema 脱节
    if SUITES.exists():
        for path in sorted(SUITES.glob('*.yaml')):
            try:
                load_suite(path)
            except Exception as e:  # noqa: BLE001
                print(f'[warn] {path.name}: {e}', file=sys.stderr)

    data = collect(args.suite)
    if not data:
        print('没有找到任何 record。先跑 run.py。', file=sys.stderr)
        return 1

    text = render_csv(data) if args.csv else render_markdown(data)
    if args.out:
        Path(args.out).write_text(text, encoding='utf-8')
        print(f'已写入 {args.out}')
    else:
        print(text)
    return 0


if __name__ == '__main__':
    sys.exit(main())

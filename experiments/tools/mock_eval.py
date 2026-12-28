"""Mock 评估入口：模拟 batch_evaluate.py 的产物结构（无 GPU / 无真实模型）。

写 `--output-dir/eval_summary.json` 和占位 `.musicxml`/`.tokens`（内容不是
真实乐谱，只用于测试 run.py 的归档、指标提取与失败路径）。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--seeds', required=True)
    ap.add_argument('--temperatures', default='1.0')
    ap.add_argument('--samples-per-seed', type=int, default=1)
    ap.add_argument('--max-bars', type=int, default=8)
    ap.add_argument('--output-dir', default='')
    ap.add_argument('--reward-log', default='')
    ap.add_argument('--seed', type=int, default=None)
    ap.add_argument('--experiment-id', default='')
    ap.add_argument('--seed-id', default='')
    ap.add_argument('--gen-override', default=None)
    ap.add_argument('--config-override', default=None)
    ap.add_argument('--effective-config-out', default=None)
    args = ap.parse_args()

    out_dir = Path(args.output_dir or '.')
    out_dir.mkdir(parents=True, exist_ok=True)
    seeds = [ln.strip() for ln in Path(args.seeds).read_text().splitlines()
             if ln.strip() and not ln.startswith('#')]
    temps = [float(x) for x in args.temperatures.split(',')]
    fail_all = os.environ.get('CHOPINOTE_MOCK_EVAL_FAIL') == '1'

    results = []
    for seed_path in seeds:
        name = Path(seed_path).stem
        for temp in temps:
            for i in range(args.samples_per_seed):
                base = f'eval_{name}_T{temp:.1f}_s{i}'
                xml = out_dir / f'{base}.musicxml'
                tok = out_dir / f'{base}.tokens'
                if not fail_all:
                    xml.write_text('<?xml version="1.0"?><score-partwise/>',
                                   encoding='utf-8')
                    tok.write_text('[1, 4, 2]', encoding='utf-8')
                results.append({
                    'seed': seed_path,
                    'seed_name': name,
                    'sample_index': i,
                    'temperature': temp,
                    'musicxml': str(xml) if not fail_all else '',
                    'tokens_path': str(tok) if not fail_all else '',
                    'bars': 0 if fail_all else args.max_bars,
                    'gen_bars': 0 if fail_all else args.max_bars,
                    'tokens': 0 if fail_all else 3,
                    'score': 0.0 if fail_all else round(0.5 + 0.01 * (args.seed or 0), 4),
                    'novelty': 0.0,
                    'diversity': 0.1,
                    'elapsed': 0.01,
                    'gen_config': {'temperature': temp, 'max_bars': args.max_bars,
                                   'samples_per_seed': args.samples_per_seed,
                                   'form': 'free', 'top_k': 20},
                    'error': 'mock eval failure' if fail_all else None,
                })
    summary = {
        'checkpoint': args.checkpoint,
        'experiment_id': args.experiment_id or '',
        'seed_id': args.seed_id or '',
        'total': len(results),
        'success': len([r for r in results if r['error'] is None]),
        'failed': len([r for r in results if r['error'] is not None]),
        'results': results,
    }
    (out_dir / 'eval_summary.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    if args.effective_config_out:
        p = Path(args.effective_config_out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({
            'generation': {'temperatures': temps, 'samples_per_seed': args.samples_per_seed,
                           'max_bars': args.max_bars},
            'seed': args.seed, 'experiment_id': args.experiment_id or '',
            'mock': True,
        }, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'[mock_eval] wrote {len(results)} results to {out_dir}', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())

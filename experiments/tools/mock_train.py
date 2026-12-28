"""Mock 训练入口：在无 GPU / 无数据集环境下验证 run.py 全链路。

行为：
- 接受与 run_curriculum_training.py 相同的 CLI（只解析用到的参数）；
- 逐步写 `--metrics-jsonl-path`（train + validation 记录）；
- 写 `--output-dir` 下的 `step_N.pt`（JSON 文本，含 model_state_dict/step）、
  `best.pt`、`final.pt`；
- 写 `--effective-config-out`；
- 按 `CHOPINOTE_MOCK_EXIT` 控制退出码（非 0 = 模拟训练崩溃）；
- 按 `CHOPINOTE_MOCK_SLEEP` 睡眠（模拟长训练，用于中断测试）；
- 按 `CHOPINOTE_MOCK_SIGNAL` 在写出 N 步后打印标记行（测试用）。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--model-scale', default='cpu-tiny')
    ap.add_argument('--seed', type=int, default=None)
    ap.add_argument('--experiment-id', default='')
    ap.add_argument('--metrics-jsonl-path', default=None)
    ap.add_argument('--output-dir', default='./checkpoints')
    ap.add_argument('--log-dir', default='./logs')
    ap.add_argument('--effective-config-out', default=None)
    ap.add_argument('--keep-checkpoints', type=int, default=2)
    ap.add_argument('--phase-mode', default='curriculum')
    ap.add_argument('--phase1-steps', type=int, default=4)
    ap.add_argument('--phase2-steps', type=int, default=4)
    ap.add_argument('--resume', default=None)
    ap.add_argument('--config-override', default=None)
    ap.add_argument('--train-override', default=None)
    args, _unknown = ap.parse_known_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = Path(args.metrics_jsonl_path) if args.metrics_jsonl_path else None
    if metrics_path:
        metrics_path.parent.mkdir(parents=True, exist_ok=True)

    steps = int(args.phase1_steps) + (0 if args.phase_mode == 'single'
                                      else int(args.phase2_steps))
    sleep_s = float(os.environ.get('CHOPINOTE_MOCK_SLEEP', '0') or 0)
    fail_exit = int(os.environ.get('CHOPINOTE_MOCK_EXIT', '0') or 0)
    fail_after = int(os.environ.get('CHOPINOTE_MOCK_FAIL_AFTER', '0') or 0)
    start_step = 0
    if args.resume and Path(args.resume).is_file():
        try:
            ck = json.loads(Path(args.resume).read_text(encoding='utf-8'))
            start_step = int(ck.get('step', 0))
        except Exception:  # noqa: BLE001
            start_step = 0

    print(f'[mock_train] start steps={steps} seed={args.seed} '
          f'experiment_id={args.experiment_id} resume_from={start_step}',
          flush=True)

    if args.phase_mode == 'single':
        phase_plan = [('finetune', int(args.phase1_steps))]
    else:
        phase_plan = [('pretrain', int(args.phase1_steps)),
                      ('finetune', int(args.phase2_steps))]
    written = 0
    phase_steps_this_run: dict[str, int] = {}
    executed_phases: list[str] = []
    phase = phase_plan[-1][0]
    for phase, phase_steps in phase_plan:
        executed_phases.append(phase)
        phase_steps_this_run[phase] = 0
        for j in range(1, phase_steps + 1):
            written += 1
            gstep = start_step + written
            if sleep_s:
                time.sleep(sleep_s)
            metrics = {
                'train_loss': round(3.0 - 0.01 * gstep, 6),
                'token_loss': round(2.95 - 0.01 * gstep, 6),
                'validation_loss': 'not_applicable',
                'section_loss': 'not_applicable',
                'key_loss': 'not_applicable',
                'ssf_reconstruction_loss': 'not_applicable',
                'mtp_loss': 'not_applicable',
                'cadence_contrastive_loss': 'not_applicable',
                'z_loss': 'not_applicable',
                'learning_rate': 3e-4,
                'grad_norm': 1.25,
                'throughput_tokens_per_sec': 1234.5,
                'gpu_memory_allocated_mb': 'not_applicable',
                'gpu_memory_reserved_mb': 'not_applicable',
                'step_time_sec': 0.05,
                'effective_batch_size': 16,
            }
            phase_steps_this_run[phase] = j
            if metrics_path:
                rec = {
                    'experiment_id': args.experiment_id,
                    'global_step': gstep,
                    'phase': phase,
                    'timestamp': _now(),
                    'record_type': 'train',
                    'phase_local_step': j,
                    'metrics': metrics,
                }
                with open(metrics_path, 'a', encoding='utf-8') as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + '\n')
            if j % 2 == 0:
                with open(metrics_path, 'a', encoding='utf-8') as f:
                    f.write(json.dumps({
                        'experiment_id': args.experiment_id,
                        'global_step': gstep,
                        'phase': phase,
                        'timestamp': _now(),
                        'record_type': 'validation',
                        'phase_local_step': j,
                        'metrics': {'validation_loss': round(2.8 - 0.01 * gstep, 6)},
                    }, ensure_ascii=False) + '\n')
            print(f'[mock_train] [{phase}] step {gstep}/{steps} '
                  f'loss={metrics["train_loss"]}', flush=True)
            if fail_after and written >= fail_after:
                print('[mock_train] simulated crash', file=sys.stderr, flush=True)
                return fail_exit or 3

    ckpt = {
        'step': start_step + steps,
        'model_state_dict': {'weight': [0.0]},
        'optimizer_state_dict': {},
        'scheduler_state_dict': {},
        'loss': 2.5,
        'config': {'d_model': 64},
        'phase_name': phase,
        'phase_local_step': phase_steps_this_run.get(phase, 0),
        'completed_phases': list(executed_phases),
        'executed_phases': list(executed_phases),
        'phase_steps_executed': dict(phase_steps_this_run),
        'phase_steps_this_run': dict(phase_steps_this_run),
        'experiment_id': args.experiment_id,
        'rng_state': None,
    }
    keep = args.keep_checkpoints
    if keep == -1:
        keep = steps
    for s in range(max(1, start_step + 1), start_step + steps + 1):
        (out_dir / f'step_{s}.pt').write_text(
            json.dumps({**ckpt, 'step': s}), encoding='utf-8')
    files = sorted(out_dir.glob('step_*.pt'),
                   key=lambda p: int(p.stem.split('_')[1]))
    for f in files[:-max(1, keep)]:
        f.unlink()
    (out_dir / 'best.pt').write_text(json.dumps(ckpt), encoding='utf-8')
    (out_dir / 'final.pt').write_text(json.dumps(ckpt), encoding='utf-8')

    if args.effective_config_out:
        p = Path(args.effective_config_out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({
            'model': {'d_model': 64},
            'train': {'total_steps': steps},
            'phases': [
                {'name': name, 'total_steps': n}
                for name, n in phase_plan
            ],
            'claimed_phase_mode': args.phase_mode,
            'executed_phases': list(executed_phases),
            'phase_steps_executed': dict(phase_steps_this_run),
            'seed': args.seed,
            'experiment_id': args.experiment_id,
            'mock': True,
        }, ensure_ascii=False, indent=2), encoding='utf-8')
    print('[mock_train] done', flush=True)
    return fail_exit


if __name__ == '__main__':
    sys.exit(main())

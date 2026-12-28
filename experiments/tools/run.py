"""消融试验运行器：解析 suite → 建独立实验目录 → 真实执行 → 归档。

用法:
    python experiments/tools/run.py experiments/suites/arch.yaml --trial no_ssf
    python experiments/tools/run.py experiments/suites/abc.yaml --trial abc_no_retry
    python experiments/tools/run.py experiments/suites/arch.yaml --trial no_ssf --seed 42
    python experiments/tools/run.py experiments/suites/arch.yaml --trial no_ssf --dry-run
    python experiments/tools/run.py experiments/suites/arch.yaml --resume <run_dir>
    python experiments/tools/run.py experiments/suites/arch.yaml --rerun <run_dir>

默认按 `baseline.repeat_seeds` 逐个 seed 串行执行（每个 seed 一个独立实验目录）。
`--dry-run` 只解析配置、打印命令并写 manifest 草稿，不执行训练/评测。
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from archive import (  # noqa: E402
    ROOT,
    RECORDS,
    ExperimentPaths,
    StatusStore,
    atomic_write_json,
    build_manifest,
    make_experiment_id,
    manifest_summary,
    read_json,
    read_jsonl,
    runtime_fingerprint,
    utcnow,
)
from experiment_config import (  # noqa: E402
    build_eval_command,
    build_train_command,
    resolve_experiment,
)
from schema import SchemaError, Suite, Trial, load_suite  # noqa: E402

EXPERIMENTS = ROOT / 'experiments'
RUNS_ROOT = EXPERIMENTS / 'runs'
RECORDS_ROOT = RECORDS

STATUS_ICON = {
    'completed': '✅', 'done': '✅', 'failed': '❌', 'pending': '⏸',
    'running': '⏳', 'created': '🆕', 'interrupted': '⚠️', 'cancelled': '🚫',
    'dry-run': '🔍',
}


def _env() -> dict[str, str]:
    env = dict(os.environ)
    env['PYTHONUNBUFFERED'] = '1'
    root_str = str(ROOT)
    env['PYTHONPATH'] = (root_str + os.pathsep + env['PYTHONPATH']) \
        if env.get('PYTHONPATH') else root_str
    return env


def run_subprocess(cmd: list[str], log_path: Path, *, echo: bool = False,
                   status: StatusStore | None = None,
                   stage: str = 'train') -> tuple[int, float]:
    """执行子进程，stdout+stderr 实时写入 log_path。返回 (exit_code, elapsed)。"""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with open(log_path, 'a', encoding='utf-8') as lf:
        lf.write(f'\n$ {" ".join(cmd)}\n')
        lf.flush()
        proc = subprocess.Popen(
            cmd, cwd=str(ROOT), stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, bufsize=1, env=_env())
        assert proc.stdout is not None
        try:
            for line in proc.stdout:
                lf.write(line)
                lf.flush()
                if echo:
                    sys.stdout.write(line)
                    sys.stdout.flush()
        except KeyboardInterrupt:
            proc.send_signal(signal.SIGTERM)
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
            raise
        finally:
            code = proc.wait()
    return code, time.time() - t0


def find_checkpoints(run_dir: Path) -> dict[str, Any]:
    ckpt_dir = Path(run_dir) / 'checkpoints'
    best = ckpt_dir / 'best.pt'
    final = ckpt_dir / 'final.pt'
    steps = sorted(
        ckpt_dir.glob('step_*.pt'),
        key=lambda p: int(p.stem.split('_')[1]) if p.stem.split('_')[1].isdigit() else -1)
    out = {
        'dir': str(ckpt_dir),
        'best': str(best) if best.is_file() else None,
        'final': str(final) if final.is_file() else None,
        'steps': [str(p) for p in steps],
        'latest': None,
    }
    if final.is_file():
        out['latest'] = str(final)
    elif best.is_file():
        out['latest'] = str(best)
    elif steps:
        out['latest'] = str(steps[-1])
    return out


def verify_checkpoint(path: str | Path) -> dict[str, Any]:
    """轻量加载 checkpoint，确认可读且含关键键。

    torch 格式（zip/pickle）用 torch.load 读；测试用 mock 产出的 JSON
    检查点直接按 JSON 读 —— 两种情况都真正校验了内容，而不是只看文件存在。
    """
    path = Path(path)
    if not path.is_file():
        return {'ok': False, 'reason': '文件不存在'}
    if path.stat().st_size == 0:
        return {'ok': False, 'reason': '文件为空'}
    head = path.read_bytes()[:16]
    is_torch = head[:4] == b'PK\x03\x04' or head[:1] == b'\x80'
    if is_torch:
        try:
            import torch
        except Exception as e:  # noqa: BLE001
            return {'ok': None, 'reason': f'torch 不可用: {e}'}
        try:
            ckpt = torch.load(str(path), map_location='cpu', weights_only=False)
        except Exception as e:  # noqa: BLE001
            return {'ok': False,
                    'reason': f'checkpoint 无法加载: {type(e).__name__}: {e}'}
    else:
        try:
            ckpt = json.loads(path.read_text(encoding='utf-8'))
        except Exception as e:  # noqa: BLE001
            return {'ok': False,
                    'reason': f'checkpoint 既非 torch 格式也非 JSON: {type(e).__name__}: {e}'}
    if not isinstance(ckpt, dict):
        return {'ok': False, 'reason': 'checkpoint 不是 dict'}
    keys = ['model_state_dict', 'step']
    missing = [k for k in keys if k not in ckpt]
    if missing:
        return {'ok': False, 'reason': f'checkpoint 缺少键 {missing}'}
    return {
        'ok': True,
        'step': ckpt.get('step'),
        'loss': ckpt.get('loss'),
        'has_config': 'config' in ckpt,
        'has_optimizer': 'optimizer_state_dict' in ckpt,
        'has_rng': 'rng_state' in ckpt,
        'phase_name': ckpt.get('phase_name'),
        'phase_local_step': ckpt.get('phase_local_step'),
        'completed_phases': ckpt.get('completed_phases'),
        'experiment_id': ckpt.get('experiment_id'),
    }


def write_eval_metrics(run_dir: Path, experiment_id: str, seed: int,
                       checkpoint: str) -> list[dict[str, Any]]:
    """把 eval_summary.json 转成逐样本 eval_metrics.jsonl 记录。"""
    paths = ExperimentPaths(run_dir)
    summary_path = paths.eval_summary
    if not summary_path.is_file():
        return []
    try:
        summary = read_json(summary_path)
    except Exception:  # noqa: BLE001
        return []
    rows = []
    for r in summary.get('results') or []:
        row = {
            'experiment_id': experiment_id,
            'seed': seed,
            'seed_id': r.get('seed_name') or Path(r.get('seed') or '').stem,
            'seed_path': r.get('seed'),
            'sample_index': r.get('sample_index'),
            'temperature': r.get('temperature'),
            'checkpoint': checkpoint,
            'musicxml': r.get('musicxml'),
            'tokens_path': r.get('tokens_path'),
            'bars': r.get('bars'),
            'gen_bars': r.get('gen_bars'),
            'tokens': r.get('tokens'),
            'score': r.get('score'),
            'novelty': r.get('novelty'),
            'diversity': r.get('diversity'),
            'elapsed': r.get('elapsed'),
            'gen_config': r.get('gen_config'),
            'error': r.get('error'),
            'timestamp': utcnow(),
        }
        rows.append(row)
    if rows:
        with open(paths.eval_metrics, 'w', encoding='utf-8') as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False, default=str) + '\n')
    return rows


def analyze_generation(run_dir: Path, experiment_id: str) -> dict[str, Any]:
    """从生成的 MusicXML 计算附加分析指标（voice independence / theory）。

    只写 `analysis/`；缺少 music21 或解析失败时明确记录 unavailable。
    """
    paths = ExperimentPaths(run_dir)
    paths.analysis.mkdir(parents=True, exist_ok=True)
    out: dict[str, Any] = {
        'experiment_id': experiment_id,
        'generated_at': utcnow(),
        'voice_independence': {'available': False, 'reason': 'not_run'},
        'theory': {'available': False, 'reason': 'not_run'},
    }
    try:
        from chopinote_abc.parser import parse_musicxml
        from chopinote_abc.constraints import evaluate_theory
        from chopinote_abc.database import compute_voice_independence
        from chopinote_dataset.tokenizer import REMITokenizer
    except Exception as e:  # noqa: BLE001
        out['voice_independence'] = {'available': False,
                                     'reason': f'import_failed: {e}'}
        out['theory'] = {'available': False, 'reason': f'import_failed: {e}'}
        atomic_write_json(paths.analysis / 'analysis.json', out)
        return out

    rows = read_jsonl(paths.eval_metrics) if paths.eval_metrics.is_file() else []
    rows = [r for r in rows if not r.get('error') and r.get('musicxml')]
    if not rows:
        out['voice_independence'] = {'available': False, 'reason': 'no_valid_generations'}
        out['theory'] = {'available': False, 'reason': 'no_valid_generations'}
        atomic_write_json(paths.analysis / 'analysis.json', out)
        return out

    tokenizer = REMITokenizer()
    vi_rows = []
    theory_rows = []
    for r in rows:
        xml = r.get('musicxml')
        if not xml or not Path(xml).is_file():
            continue
        try:
            score = parse_musicxml(xml)
            theory = evaluate_theory(score)
            theory_rows.append({'musicxml': xml, 'score': r.get('score'),
                                'theory': theory})
        except Exception as e:  # noqa: BLE001
            theory_rows.append({'musicxml': xml, 'error': f'{type(e).__name__}: {e}'})
        try:
            toks = []
            tp = r.get('tokens_path')
            if tp and Path(tp).is_file():
                raw = Path(tp).read_text(encoding='utf-8').strip()
                if raw.startswith('['):
                    toks = [int(x) for x in json.loads(raw)]
                else:
                    toks = [int(x) for x in raw.split()]
            if not toks:
                continue
            voice_notes: dict[int, list[int]] = {}
            cur_voice: int | None = None
            for t in toks:
                try:
                    tok_str = tokenizer.decode_token(t)
                except Exception:  # noqa: BLE001
                    continue
                if tok_str.startswith(tokenizer.VOICE):
                    try:
                        cur_voice = int(tok_str[len(tokenizer.VOICE) + 1:-1])
                    except ValueError:
                        cur_voice = None
                elif tok_str.startswith(tokenizer.NOTE_ON) and cur_voice is not None:
                    try:
                        iv = int(tok_str[len(tokenizer.NOTE_ON) + 1:-1])
                    except ValueError:
                        continue
                    voice_notes.setdefault(cur_voice, []).append(iv)
            if not voice_notes:
                vi_rows.append({'musicxml': xml,
                                'voice_independence': {'available': False,
                                                       'reason': 'no_voice_notes'}})
                continue
            vi = compute_voice_independence(voice_notes)
            vi_rows.append({'musicxml': xml, 'voice_independence': vi})
        except Exception as e:  # noqa: BLE001
            vi_rows.append({'musicxml': xml, 'error': f'{type(e).__name__}: {e}'})

    if theory_rows:
        vals = [t['theory'].get('score') for t in theory_rows
                if isinstance(t.get('theory'), dict)
                and isinstance(t['theory'].get('score'), (int, float))]
        out['theory'] = {
            'available': bool(vals),
            'per_sample': theory_rows,
            'mean_score': (sum(vals) / len(vals)) if vals else None,
        }
        if not vals:
            out['theory']['reason'] = 'all_samples_failed_parse'
    if vi_rows:
        per_voice: dict[str, list[float]] = {}
        for row in vi_rows:
            for v, s in (row.get('voice_independence') or {}).items():
                if isinstance(s, (int, float)):
                    per_voice.setdefault(str(v), []).append(float(s))
        out['voice_independence'] = {
            'available': bool(per_voice),
            'per_sample': vi_rows,
            'mean_by_voice': {k: sum(v) / len(v) for k, v in per_voice.items()},
        }
        if not per_voice:
            out['voice_independence']['reason'] = 'no_voice_scores'
    atomic_write_json(paths.analysis / 'analysis.json', out)
    return out


def write_record(suite: Suite, trial: Trial | None, seed: int,
                 status: str, experiment_id: str, tier: str,
                 metrics: dict | None = None, note: str = '',
                 run_dir: str | Path | None = None) -> Path:
    """写 records/<suite>/<experiment_id>.md（每个实验独立文件，不覆盖历史）。"""
    tid = trial.id if trial else 'baseline'
    out_dir = RECORDS_ROOT / suite.suite
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f'{experiment_id}.md'
    icon = STATUS_ICON.get(status, '❔')

    diff = {}
    if trial:
        diff.update({k: f'{v}' for k, v in trial.model.items()})
        diff.update({k: f'{v}' for k, v in trial.train.items()})
        diff.update({k: f'{v}' for k, v in trial.gen.items()})

    lines = [
        f'# {suite.suite} / {tid}',
        '',
        f'- 状态: {icon} {status}',
        f'- 档位: `{tier}`',
        f'- seed: `{seed}`',
        f'- experiment_id: `{experiment_id}`',
        f'- 记录时间: {utcnow()}',
    ]
    if run_dir:
        lines.append(f'- 运行目录: `{run_dir}`')
    if trial and trial.desc:
        lines.append(f'- 目的: {trial.desc}')
    if diff:
        lines.append(f'- config override: `{json.dumps(diff, ensure_ascii=False)}`')
    if trial and trial.expect:
        lines.append(f'- 预期: {trial.expect}')

    lines += ['', '## 指标', '']
    if metrics:
        lines += ['| 指标 | 值 |', '|---|---|']
        for k, v in sorted(metrics.items()):
            lines.append(f'| {k} | {v} |')
    else:
        lines.append('（尚未产出）')
    lines += ['', '## 结论', '', note or '（待填写）', '']
    path.write_text('\n'.join(lines), encoding='utf-8')
    return path


def write_record_from_manifest(run_dir: Path, experiment_id: str,
                               status: str) -> Path:
    """resume/rerun 时按 manifest 重写记录（不依赖 suite YAML）。"""
    manifest = manifest_summary(run_dir)
    suite_name = manifest.get('suite') or 'unknown'
    trial_id = manifest.get('trial') or 'baseline'
    out_dir = RECORDS_ROOT / suite_name
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f'{experiment_id}.md'
    icon = STATUS_ICON.get(status, '❔')
    metrics = {}
    metrics.update(_parse_train_metrics(run_dir))
    metrics.update(_parse_eval_metrics(run_dir))
    metrics.update(_parse_bench_metrics(run_dir))
    lines = [
        f'# {suite_name} / {trial_id}',
        '',
        f'- 状态: {icon} {status}',
        f'- 档位: `{manifest.get("tier") or "?"}`',
        f'- seed: `{manifest.get("random_seed")}`',
        f'- experiment_id: `{experiment_id}`',
        f'- 记录时间: {utcnow()}',
        f'- 运行目录: `{run_dir}`',
        '',
        '## 指标',
        '',
    ]
    if metrics:
        lines += ['| 指标 | 值 |', '|---|---|']
        for k, v in sorted(metrics.items()):
            lines.append(f'| {k} | {v} |')
    else:
        lines.append('（尚未产出）')
    lines += ['', '## 结论', '', '（待填写）', '']
    path.write_text('\n'.join(lines), encoding='utf-8')
    return path


def _parse_train_metrics(run_dir: Path) -> dict[str, Any]:
    p = Path(run_dir) / 'train_metrics.jsonl'
    if not p.is_file():
        return {}
    rows = read_jsonl(p)
    rows = [r for r in rows if r.get('record_type') == 'train'
            and isinstance(r.get('metrics'), dict)]
    if not rows:
        return {}
    last = rows[-1]['metrics']
    out: dict[str, Any] = {}
    for key in ('train_loss', 'token_loss', 'learning_rate', 'grad_norm',
                'throughput_tokens_per_sec', 'step_time_sec',
                'gpu_memory_allocated_mb', 'gpu_memory_reserved_mb'):
        if key in last:
            out[key] = last[key]
    out['train_steps_logged'] = len(rows)
    return out


def _parse_eval_metrics(run_dir: Path) -> dict[str, Any]:
    p = Path(run_dir) / 'eval_metrics.jsonl'
    if not p.is_file():
        return {}
    rows = read_jsonl(p)
    rows = [r for r in rows if isinstance(r, dict) and '_bad_lines' not in r]
    ok = [r for r in rows if not r.get('error')]
    out: dict[str, Any] = {'eval_samples': len(rows), 'eval_success': len(ok)}
    if ok:
        scores = [r['score'] for r in ok if isinstance(r.get('score'), (int, float))]
        if scores:
            out['eval_score_mean'] = sum(scores) / len(scores)
            out['eval_score_min'] = min(scores)
            out['eval_score_max'] = max(scores)
    return out


def _parse_bench_metrics(run_dir: Path) -> dict[str, Any]:
    p = Path(run_dir) / 'benchmark_report.json'
    if not p.is_file():
        return {}
    try:
        rep = read_json(p)
    except Exception:  # noqa: BLE001
        return {}
    out: dict[str, Any] = {}
    counts = rep.get('counts') or {}
    if counts:
        out['bench_n_expected'] = counts.get('n_expected')
        out['bench_n_legal'] = counts.get('n_legal')
        out['bench_failure_rate'] = counts.get('failure_rate')
    l1 = rep.get('L1_legality') or {}
    if isinstance(l1, dict) and l1.get('pass_rate') is not None:
        out['bench_l1_pass_rate'] = l1.get('pass_rate')
    l3 = rep.get('L3_theory') or {}
    if isinstance(l3, dict):
        for k in ('score', 'mean_score', 'overall'):
            if isinstance(l3.get(k), (int, float)):
                out['bench_l3_' + k] = l3[k]
    return out


def run_one(*, suite: Suite, trial: Trial | None, seed: int, tier: str,
            cfg: dict[str, Any], experiment_id: str, run_dir: Path,
            status: StatusStore, checkpoint: str | None,
            keep_checkpoints: int, do_benchmark: bool, echo: bool,
            resume_checkpoint: str | None = None) -> dict[str, Any]:
    """执行一个实验（训练档或 infer 档）。返回结果摘要。"""
    paths = ExperimentPaths(run_dir)
    paths.ensure()
    status.transition('pending', note='实验目录已创建')
    status.transition('running', note='开始执行', stage='prepare')

    result: dict[str, Any] = {
        'experiment_id': experiment_id,
        'run_dir': str(run_dir),
        'status': 'failed',
        'failure_reason': None,
    }

    entry = cfg['entry']
    try:
        if entry == 'batch_evaluate':
            if not checkpoint:
                raise RuntimeError(
                    'infer 档需要 checkpoint：在 suite 的 baseline/data 里配置 '
                    'checkpoint，或传 --checkpoint')
            ckpt_path = Path(checkpoint)
            if not ckpt_path.is_absolute():
                ckpt_path = ROOT / ckpt_path
            if not ckpt_path.is_file():
                raise RuntimeError(f'checkpoint 不存在: {checkpoint}')
            cmd = build_eval_command(
                {**cfg, 'experiment_id': experiment_id, 'keep_checkpoints': keep_checkpoints},
                seed=seed, checkpoint=str(ckpt_path), run_dir=run_dir,
                effective_config_out=paths.effective_config)
            status.set_stage('prepare', command=cmd, checkpoint=str(ckpt_path))
            status.set_stage('evaluate', started_at=utcnow())
            code, elapsed = run_subprocess(
                cmd, paths.stdout_log, echo=echo, status=status, stage='evaluate')
            status.set_stage('evaluate', exit_code=code, elapsed_sec=round(elapsed, 2))
            if code != 0:
                status.transition('failed', note=f'评估进程退出码 {code}',
                                  exit_code=code,
                                  failure_reason=f'评估进程退出码 {code}')
                result['failure_reason'] = f'评估进程退出码 {code}'
                return result
            status.set_stage('evaluate', finished_at=utcnow())
        else:
            cmd = build_train_command(
                {**cfg, 'experiment_id': experiment_id, 'keep_checkpoints': keep_checkpoints},
                seed=seed, run_dir=run_dir,
                effective_config_out=paths.effective_config,
                resume_checkpoint=resume_checkpoint)
            status.set_stage('prepare', command=cmd)
            status.set_stage('train', started_at=utcnow())
            code, elapsed = run_subprocess(
                cmd, paths.stdout_log, echo=echo, status=status, stage='train')
            status.set_stage('train', exit_code=code, elapsed_sec=round(elapsed, 2))
            if code != 0:
                status.transition('failed', note=f'训练进程退出码 {code}',
                                  exit_code=code,
                                  failure_reason=f'训练进程退出码 {code}')
                result['failure_reason'] = f'训练进程退出码 {code}'
                return result

            ckpts = find_checkpoints(run_dir)
            status.set_stage('checkpoints', **ckpts)
            if not ckpts.get('latest'):
                status.transition(
                    'failed', note='训练进程退出 0 但没有产出任何 checkpoint',
                    failure_reason='未产出 checkpoint（best.pt/final.pt/step_*.pt 均缺失）')
                result['failure_reason'] = '未产出 checkpoint'
                return result
            v = verify_checkpoint(ckpts['latest'])
            status.set_stage('checkpoints', verify=v)
            if v.get('ok') is False:
                status.transition('failed', note='checkpoint 校验失败',
                                  failure_reason=f"checkpoint 校验失败: {v.get('reason')}")
                result['failure_reason'] = f"checkpoint 校验失败: {v.get('reason')}"
                return result

            if cfg['data'].get('eval_after_train', True) and cfg['data'].get('eval_seed_list'):
                status.set_stage('eval', started_at=utcnow())
                eval_cmd = build_eval_command(
                    {**cfg, 'experiment_id': experiment_id},
                    seed=seed, checkpoint=ckpts['latest'], run_dir=run_dir,
                    effective_config_out=paths.effective_config.with_name(
                        'effective_eval_config.json'))
                eval_log = paths.generated_scores / 'eval.log'
                code2, elapsed2 = run_subprocess(
                    eval_cmd, eval_log, echo=echo, status=status, stage='eval')
                status.set_stage('eval', exit_code=code2,
                                 elapsed_sec=round(elapsed2, 2),
                                 finished_at=utcnow())
                if code2 != 0:
                    # 生成评测失败不把训练结果判为 failed，但要明确记录
                    status.set_stage('eval', status='failed',
                                     reason=f'评估进程退出码 {code2}')
                    status.data['failure_reason'] = f'训练成功但生成评估失败（退出码 {code2}）'
                    status.save()
            else:
                status.set_stage('eval', status='skipped',
                                 reason='eval_after_train=False 或未配置 eval_seed_list')

        # eval_metrics.jsonl
        if entry == 'batch_evaluate':
            ckpt_ref = str(checkpoint)
        else:
            ckpts = find_checkpoints(run_dir)
            ckpt_ref = ckpts.get('latest') or ''
        rows = write_eval_metrics(run_dir, experiment_id, seed, ckpt_ref)
        status.set_stage('eval_metrics', count=len(rows))

        # analysis
        try:
            analyze_generation(run_dir, experiment_id)
            status.set_stage('analysis', status='ok')
        except Exception as e:  # noqa: BLE001
            status.set_stage('analysis', status='failed',
                             reason=f'{type(e).__name__}: {e}')

        # benchmark
        if do_benchmark:
            from benchmark_runner import run_benchmark
            bench_status = run_benchmark(
                run_dir=run_dir, cfg={**cfg, 'keep_checkpoints': keep_checkpoints},
                experiment_id=experiment_id, seed=seed,
                checkpoint=ckpt_ref, log_path=paths.benchmark_dir / 'generate.log',
                echo=echo)
            atomic_write_json(paths.benchmark_status, bench_status)
            status.set_stage('benchmark', status=bench_status.get('status'),
                             reason=bench_status.get('reason'),
                             report_json=bench_status.get('report_json'),
                             updated_at=bench_status.get('updated_at'))
        else:
            atomic_write_json(paths.benchmark_status, {
                'status': 'skipped', 'reason': '--no-benchmark 或 benchmark_mode=off',
                'updated_at': utcnow()})
            status.set_stage('benchmark', status='skipped')

        status.transition('completed', note='实验完成')
        result['status'] = 'completed'
    except KeyboardInterrupt:
        status.transition('interrupted', note='收到中断信号')
        result['status'] = 'interrupted'
        result['failure_reason'] = 'interrupted'
    except Exception as e:  # noqa: BLE001
        status.transition('failed', note=f'{type(e).__name__}: {e}',
                          failure_reason=f'{type(e).__name__}: {e}')
        result['status'] = 'failed'
        result['failure_reason'] = f'{type(e).__name__}: {e}'
    return result


def _finalize_manifest(run_dir: Path, experiment_id: str, status: str,
                       ckpts: dict[str, Any] | None = None,
                       effective_config: dict | None = None,
                       manifest_extra: dict | None = None) -> None:
    paths = ExperimentPaths(run_dir)
    manifest = {}
    if paths.manifest.is_file():
        try:
            manifest = read_json(paths.manifest)
        except Exception:  # noqa: BLE001
            manifest = {}
    manifest['experiment_id'] = experiment_id
    manifest['end_time'] = utcnow()
    manifest['status'] = status
    if ckpts:
        manifest['checkpoints'] = ckpts
    if effective_config:
        manifest['effective_config'] = effective_config
    # synthetic benchmark 的快照在运行期生成，完成后回填哈希
    snap_path = paths.benchmark_dir / 'snapshot.json'
    if snap_path.is_file():
        try:
            snap = read_json(snap_path)
            snap_sha = snap.get('snapshot_sha256')
            manifest['seed_snapshot_hash'] = snap_sha
            manifest.setdefault('benchmark', {})
            if isinstance(manifest['benchmark'], dict):
                manifest['benchmark']['snapshot'] = {
                    'available': True,
                    'snapshot_path': str(snap_path),
                    'snapshot_sha256': snap_sha,
                    'selection_salt': snap.get('selection_salt'),
                    'n_seeds': snap.get('n'),
                    'benchmark_version': snap.get('benchmark_version'),
                }
        except Exception:  # noqa: BLE001
            pass
    bench_status_path = paths.benchmark_status
    if bench_status_path.is_file():
        try:
            manifest['benchmark_status'] = read_json(bench_status_path)
        except Exception:  # noqa: BLE001
            pass
    if manifest_extra:
        manifest.update(manifest_extra)
    atomic_write_json(paths.manifest, manifest)


def main() -> int:
    ap = argparse.ArgumentParser(description='运行消融试验（真实执行 + 归档）')
    ap.add_argument('suite', nargs='?', help='suite YAML 路径')
    ap.add_argument('--trial', default=None, help='试验 id；省略则跑 baseline')
    ap.add_argument('--seed', type=int, default=None,
                    help='只跑单个 seed；省略则跑 baseline.repeat_seeds 全部')
    ap.add_argument('--tier', default=None, help='覆盖 tier（如 proxy-l 复核）')
    ap.add_argument('--checkpoint', default=None,
                    help='infer 档固定 checkpoint 路径')
    ap.add_argument('--dry-run', action='store_true',
                    help='只解析配置、打印命令并写 manifest 草稿，不执行')
    ap.add_argument('--resume', default=None,
                    help='从已有 run 目录的最近 checkpoint 继续训练')
    ap.add_argument('--rerun', default=None,
                    help='复用已有 run 的配置，新建实验目录重新执行')
    ap.add_argument('--keep-checkpoints', type=int, default=None,
                    help='step checkpoint 保留数；-1=全部保留')
    ap.add_argument('--no-benchmark', action='store_true',
                    help='跳过 Benchmark 阶段')
    ap.add_argument('--echo', action='store_true',
                    help='把子进程输出同时回显到终端')
    ap.add_argument('--json', action='store_true', help='以 JSON 输出结果摘要')
    ap.add_argument('--runs-dir', default=None,
                    help='实验运行根目录（默认 experiments/runs；测试可指向临时目录）')
    ap.add_argument('--records-dir', default=None,
                    help='记录根目录（默认 experiments/records）')
    args = ap.parse_args()
    global RUNS_ROOT, RECORDS_ROOT
    RUNS_ROOT = Path(args.runs_dir) if args.runs_dir else (EXPERIMENTS / 'runs')
    RECORDS_ROOT = Path(args.records_dir) if args.records_dir else RECORDS

    if args.resume:
        return _resume(args)
    if args.rerun:
        return _rerun(args)

    if not args.suite:
        ap.error('需要 suite YAML 路径（或 --resume/--rerun）')

    try:
        suite = load_suite(args.suite)
    except SchemaError as e:
        print(f'[schema] {e}', file=sys.stderr)
        return 2

    trial = None
    if args.trial:
        trial = next((t for t in suite.trials if t.id == args.trial), None)
        if trial is None:
            print(f'未找到试验 {args.trial!r}；可选: '
                  f'{[t.id for t in suite.trials]}', file=sys.stderr)
            return 2

    tier = args.tier or (trial.tier if trial else suite.baseline_tier())
    seeds = [args.seed] if args.seed is not None else suite.repeat_seeds()
    keep = args.keep_checkpoints
    if keep is None:
        raw_keep = suite.options.get('keep_checkpoints', 2)
        if isinstance(raw_keep, str) and raw_keep.lower() == 'all':
            keep = -1
        elif isinstance(raw_keep, int) and not isinstance(raw_keep, bool):
            keep = raw_keep
        else:
            keep = 2
    do_benchmark = not args.no_benchmark

    results = []
    for seed in seeds:
        cfg = resolve_experiment(suite, trial, tier=tier,
                                 checkpoint=args.checkpoint)
        exp_id = make_experiment_id(suite.suite, trial.id if trial else 'baseline',
                                    seed, runs_dir=RUNS_ROOT)
        run_dir = RUNS_ROOT / exp_id
        paths = ExperimentPaths(run_dir)
        paths.ensure()
        cfg['experiment_id'] = exp_id
        cfg['keep_checkpoints'] = keep

        # config.json: 解析后的配置 + 每层来源
        atomic_write_json(paths.config, cfg)
        atomic_write_json(paths.environment, runtime_fingerprint())
        fixed_ckpt = args.checkpoint or cfg.get('checkpoint')
        if fixed_ckpt and not Path(str(fixed_ckpt)).is_absolute():
            fixed_ckpt = str(ROOT / str(fixed_ckpt))
        manifest = build_manifest(
            experiment_id=exp_id, suite=suite.suite,
            trial=trial.id if trial else 'baseline', tier=tier,
            model_scale=cfg['model_scale'], random_seed=seed,
            repeat_seeds=suite.repeat_seeds(), config=cfg,
            checkpoint=fixed_ckpt,
            benchmark_cfg=cfg['data'])
        atomic_write_json(paths.manifest, manifest)
        status = StatusStore(paths.status, exp_id)

        # 预览命令
        if cfg['entry'] == 'batch_evaluate':
            ckpt = args.checkpoint or cfg.get('checkpoint')
            if ckpt and not Path(ckpt).is_absolute():
                ckpt = str(ROOT / ckpt)
            preview_cmd = build_eval_command(
                cfg, seed=seed, checkpoint=ckpt or '<checkpoint>',
                run_dir=run_dir, effective_config_out=paths.effective_config)
        else:
            preview_cmd = build_train_command(
                cfg, seed=seed, run_dir=run_dir,
                effective_config_out=paths.effective_config)

        print(f'\n=== {exp_id} (tier={tier}, seed={seed}) ===')
        print('命令: ' + ' '.join(preview_cmd))

        if args.dry_run:
            status.transition('created', note='dry-run')
            write_record(suite, trial, seed, 'dry-run', exp_id, tier,
                         run_dir=run_dir)
            results.append({'experiment_id': exp_id, 'status': 'dry-run',
                            'run_dir': str(run_dir)})
            continue

        res = run_one(suite=suite, trial=trial, seed=seed, tier=tier, cfg=cfg,
                      experiment_id=exp_id, run_dir=run_dir, status=status,
                      checkpoint=args.checkpoint or cfg.get('checkpoint'),
                      keep_checkpoints=keep, do_benchmark=do_benchmark,
                      echo=args.echo)
        ckpts = find_checkpoints(run_dir)
        effective = read_json(paths.effective_config) \
            if paths.effective_config.is_file() else None
        _finalize_manifest(run_dir, exp_id, res['status'], ckpts=ckpts,
                           effective_config=effective)
        metrics = {}
        metrics.update(_parse_train_metrics(run_dir))
        metrics.update(_parse_eval_metrics(run_dir))
        metrics.update(_parse_bench_metrics(run_dir))
        write_record(suite, trial, seed, res['status'], exp_id, tier,
                     metrics=metrics, note=res.get('failure_reason') or '',
                     run_dir=run_dir)
        results.append(res)
        print(f'[{res["status"]}] {exp_id} → {run_dir}')

    if args.json:
        print(json.dumps(results, ensure_ascii=False, indent=2))
    ok = all(r['status'] in ('completed', 'dry-run') for r in results)
    return 0 if ok else 1


def _resume(args) -> int:
    """从已有 run 目录恢复：读 config.json/manifest.json，用最近 checkpoint 续训。"""
    run_dir = Path(args.resume)
    if not run_dir.is_absolute():
        run_dir = ROOT / run_dir
    if not run_dir.is_dir():
        print(f'run 目录不存在: {run_dir}', file=sys.stderr)
        return 2
    paths = ExperimentPaths(run_dir)
    if not paths.config.is_file():
        print(f'缺少 config.json: {paths.config}', file=sys.stderr)
        return 2
    cfg = read_json(paths.config)
    manifest = manifest_summary(run_dir)
    experiment_id = cfg.get('experiment_id') or manifest.get('experiment_id') \
        or run_dir.name
    ckpts = find_checkpoints(run_dir)
    resume_ckpt = ckpts.get('latest')
    if not resume_ckpt:
        print('没有可用 checkpoint，无法 resume', file=sys.stderr)
        return 2
    status = StatusStore(paths.status, experiment_id)
    prev = status.status
    status.data['attempt'] = int(status.data.get('attempt') or 0) + 1
    status.transition('pending', note=f'从 {prev} 恢复，attempt={status.data["attempt"]}',
                      stage='resume')
    seed = int(manifest.get('random_seed') if manifest.get('random_seed') is not None
               else cfg.get('seed', 42))
    tier = cfg.get('tier', 'proxy-s')
    cfg['experiment_id'] = experiment_id
    keep = int(cfg.get('keep_checkpoints', 2))
    if args.keep_checkpoints is not None:
        keep = args.keep_checkpoints
    res = run_one(suite=None, trial=None, seed=seed, tier=tier, cfg=cfg,
                  experiment_id=experiment_id, run_dir=run_dir, status=status,
                  checkpoint=cfg.get('checkpoint'), keep_checkpoints=keep,
                  do_benchmark=not args.no_benchmark, echo=args.echo,
                  resume_checkpoint=resume_ckpt)
    ckpts = find_checkpoints(run_dir)
    effective = read_json(paths.effective_config) \
        if paths.effective_config.is_file() else None
    _finalize_manifest(run_dir, experiment_id, res['status'], ckpts=ckpts,
                       effective_config=effective)
    write_record_from_manifest(run_dir, experiment_id, res['status'])
    print(f'[{res["status"]}] {experiment_id} → {run_dir}')
    return 0 if res['status'] == 'completed' else 1


def _rerun(args) -> int:
    """复用旧 run 的配置新建实验目录重新执行。"""
    old_dir = Path(args.rerun)
    if not old_dir.is_absolute():
        old_dir = ROOT / old_dir
    if not old_dir.is_dir():
        print(f'run 目录不存在: {old_dir}', file=sys.stderr)
        return 2
    paths = ExperimentPaths(old_dir)
    if not paths.config.is_file():
        print(f'缺少 config.json: {paths.config}', file=sys.stderr)
        return 2
    cfg = read_json(paths.config)
    manifest = manifest_summary(old_dir)
    seed = int(manifest.get('random_seed') if manifest.get('random_seed') is not None
               else cfg.get('seed', 42))
    tier = cfg.get('tier', 'proxy-s')
    suite_name = cfg.get('suite', 'suite')
    trial_id = cfg.get('trial', 'baseline')
    exp_id = make_experiment_id(suite_name, trial_id, seed, runs_dir=RUNS_ROOT)
    run_dir = RUNS_ROOT / exp_id
    paths2 = ExperimentPaths(run_dir)
    paths2.ensure()
    cfg['experiment_id'] = exp_id
    atomic_write_json(paths2.config, cfg)
    atomic_write_json(paths2.environment, runtime_fingerprint())
    manifest2 = build_manifest(
        experiment_id=exp_id, suite=suite_name, trial=trial_id, tier=tier,
        model_scale=cfg.get('model_scale', tier), random_seed=seed,
        repeat_seeds=manifest.get('repeat_seeds') or [seed], config=cfg,
        benchmark_cfg=cfg.get('data', {}))
    atomic_write_json(paths2.manifest, manifest2)
    status = StatusStore(paths2.status, exp_id)
    keep = int(cfg.get('keep_checkpoints', 2))
    if args.keep_checkpoints is not None:
        keep = args.keep_checkpoints
    res = run_one(suite=None, trial=None, seed=seed, tier=tier, cfg=cfg,
                  experiment_id=exp_id, run_dir=run_dir, status=status,
                  checkpoint=args.checkpoint or cfg.get('checkpoint'),
                  keep_checkpoints=keep, do_benchmark=not args.no_benchmark,
                  echo=args.echo)
    ckpts = find_checkpoints(run_dir)
    effective = read_json(paths2.effective_config) \
        if paths2.effective_config.is_file() else None
    _finalize_manifest(run_dir, exp_id, res['status'], ckpts=ckpts,
                       effective_config=effective)
    write_record_from_manifest(run_dir, exp_id, res['status'])
    print(f'[{res["status"]}] {exp_id} → {run_dir}')
    return 0 if res['status'] == 'completed' else 1


if __name__ == '__main__':
    sys.exit(main())

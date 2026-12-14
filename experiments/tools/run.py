"""消融试验运行器：读 suite YAML → 覆盖 config → 跑 → 写 record。

用法:
    python experiments/tools/run.py experiments/suites/arch.yaml --trial no_ssf
    python experiments/tools/run.py experiments/suites/abc.yaml --trial abc_no_retry
    python experiments/tools/run.py experiments/suites/arch.yaml --trial no_ssf --dry-run

--dry-run 只解析配置并打印将要执行的命令，不实际训练。
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from schema import TIER_SCALES, SchemaError, Suite, Trial, load_suite  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent.parent
EXPERIMENTS = ROOT / 'experiments'
RECORDS = EXPERIMENTS / 'records'
RESULTS = EXPERIMENTS / 'results'


def git_fingerprint() -> dict:
    """环境指纹：没有它就无法判断两组结果是否可比。"""
    def run(args: list[str]) -> str:
        try:
            return subprocess.run(
                args, cwd=ROOT, capture_output=True, text=True, timeout=15,
            ).stdout.strip()
        except Exception:  # noqa: BLE001
            return ''

    commit = run(['git', 'rev-parse', '--short=8', 'HEAD'])
    dirty = bool(run(['git', 'status', '--porcelain']))
    branch = run(['git', 'rev-parse', '--abbrev-ref', 'HEAD'])
    return {'commit': commit, 'dirty': dirty, 'branch': branch}


def runtime_fingerprint() -> dict:
    versions = {'python': platform.python_version()}
    for mod in ('torch', 'music21', 'numpy'):
        try:
            versions[mod] = __import__(mod).__version__
        except Exception:  # noqa: BLE001
            versions[mod] = None
    return versions


def build_command(suite: Suite, trial: Trial | None, seed: int) -> list[str]:
    """构造训练/评估命令。

    proxy 档走 run_curriculum_training，infer 档走 batch_evaluate。
    """
    tier = trial.tier if trial else suite.baseline_tier()
    scale = TIER_SCALES[tier]

    model_override = dict(scale.get('model', {}))
    train_override: dict = {}
    gen_override: dict = {}
    if trial:
        model_override.update(trial.model)
        train_override = dict(trial.train)
        gen_override = dict(trial.gen)
    baseline = suite.baseline
    model_override.update(baseline.get('model', {}))
    train_override = {**baseline.get('train', {}), **train_override}

    if scale['entry'] == 'batch_evaluate':
        cmd = [sys.executable, str(ROOT / 'scripts/train/batch_evaluate.py')]
        cmd += ['--seeds', str(ROOT / 'data/eval_seeds.txt')]
        if model_override:
            cmd += ['--config-override', json.dumps(model_override)]
        if gen_override:
            cmd += ['--gen-override', json.dumps(gen_override)]
        cmd += ['--seed', str(seed)]
        return cmd

    cmd = [sys.executable, str(ROOT / 'scripts/train/run_curriculum_training.py')]
    cmd += ['--model-scale', tier]
    if model_override:
        cmd += ['--config-override', json.dumps(model_override)]
    if train_override:
        cmd += ['--train-override', json.dumps(train_override)]
    cmd += ['--seed', str(seed)]
    return cmd


def write_record(suite: Suite, trial: Trial | None, seed: int,
                 status: str, metrics: dict | None = None,
                 note: str = '') -> Path:
    """写 records/<suite>/<id>.md。

    指标与 baseline 的 Δ 由 summarize.py 回填；这里只落原始值和环境指纹。
    """
    tid = trial.id if trial else 'baseline'
    tier = trial.tier if trial else suite.baseline_tier()
    scale = TIER_SCALES[tier]

    out_dir = RECORDS / suite.suite
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f'{tid}__seed{seed}.md'

    git = git_fingerprint()
    rt = runtime_fingerprint()
    icon = {'done': '✅', 'failed': '❌', 'pending': '⏸',
            'dry-run': '🔍'}.get(status, '❔')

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
        f'- git: `{git["commit"]}` (dirty: {git["dirty"]}, branch: {git["branch"]})',
        f'- python: `{rt["python"]}` | torch: `{rt["torch"]}` | '
        f'music21: `{rt["music21"]}`',
        f'- 记录时间: {datetime.now(timezone.utc).isoformat(timespec="seconds")}',
    ]
    share = scale.get('side_channel_share')
    if share is not None:
        lines.append(
            f'- 侧信道参数量占比: {share * 100:.3f}%'
            f'（全量约 0.034%）⚠️ 消融幅度相对全量有失真，仅作方向性参考')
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
        lines.append('（尚未运行）')

    lines += ['', '## 结论', '', note or '（待填写）', '']
    path.write_text('\n'.join(lines), encoding='utf-8')
    return path


def main() -> int:
    ap = argparse.ArgumentParser(description='运行单个消融试验')
    ap.add_argument('suite', help='suite YAML 路径')
    ap.add_argument('--trial', default=None, help='试验 id；省略则跑 baseline')
    ap.add_argument('--seed', type=int, default=None)
    ap.add_argument('--dry-run', action='store_true',
                    help='只打印命令，不执行')
    args = ap.parse_args()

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

    seed = args.seed
    if seed is None:
        seeds = suite.baseline.get('repeat_seeds') or [42]
        seed = seeds[0]

    cmd = build_command(suite, trial, seed)
    print('将执行:')
    print('  ' + ' '.join(cmd))

    if args.dry_run:
        path = write_record(suite, trial, seed, 'dry-run')
        print(f'\n[dry-run] 未执行训练；记录已写: {path}')
        return 0

    path = write_record(suite, trial, seed, 'pending')
    print(f'\n记录已创建: {path}')
    print('注意：实际训练需在有数据与 GPU 的环境执行；'
          '本工具只负责组装命令与落记录。')
    return 0


if __name__ == '__main__':
    sys.exit(main())

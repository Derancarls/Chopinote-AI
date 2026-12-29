"""把一次实验的生成结果接入 Chopinote Bench 并保存原始报告。

bench 指标定义在 `chopinote_bench/`，本模块**只做接线**，不修改任何指标：

1. 准备 seed 快照（`synthetic` 模式用规则合成 seed；`snapshot` 模式用已有快照）。
2. 用实验的 checkpoint 对每个 bench seed 续写 `continuation_bars` 小节。
3. 把续写结果切成 32 小节（bench 协议要求 `expected_bars == 32`）构造提交包。
4. 调 `evaluate_submission()` 生成 `report.json` / `report.md`，复制到运行目录。

任何一步缺资产（无快照、无 music21、无可用生成结果）都返回 `status=unavailable`
或 `failed` 并写明原因 —— 绝不编造报告。
"""

from __future__ import annotations

import copy
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from archive import (  # noqa: E402
    ROOT,
    atomic_write_json,
    atomic_write_text,
    git_fingerprint,
    read_json,
    utcnow,
)

from experiment_config import build_eval_command  # noqa: E402


def _bench_modules():
    """惰性导入 bench 的纯 Python 模块。"""
    from chopinote_bench import protocol, seeds, version
    return protocol, seeds, version


def prepare_seeds(run_dir: str | Path, data_cfg: dict[str, Any],
                  experiment_id: str, seed: int) -> dict[str, Any]:
    """准备 bench seed 快照。返回 {ok, mode, snapshot_path, seed_root, reason}。"""
    run_dir = Path(run_dir)
    mode = data_cfg.get('benchmark_mode', 'off')
    if mode == 'off':
        return {'ok': False, 'mode': 'off', 'reason': 'benchmark_mode=off'}

    if mode == 'snapshot':
        snap_path = data_cfg.get('benchmark_snapshot')
        if not snap_path:
            return {'ok': False, 'mode': mode, 'reason': 'benchmark_snapshot 未配置'}
        p = Path(snap_path)
        if not p.is_absolute():
            p = ROOT / p
        if not p.is_file():
            return {'ok': False, 'mode': mode,
                    'reason': f'benchmark 快照不存在: {snap_path}'}
        try:
            _, seeds_mod, _ = _bench_modules()
            snap = read_json(p)
            errs = seeds_mod.validate_snapshot(snap, root=p.parent)
        except Exception as e:  # noqa: BLE001
            return {'ok': False, 'mode': mode, 'reason': f'快照校验失败: {e}'}
        if errs:
            return {'ok': False, 'mode': mode,
                    'reason': '快照校验失败: ' + '; '.join(errs[:5])}
        return {'ok': True, 'mode': mode, 'snapshot_path': str(p),
                'seed_root': str(p.parent),
                'n_seeds': len(snap.get('selected') or [])}

    if mode == 'synthetic':
        n = int(data_cfg.get('benchmark_synthetic_seeds') or 0)
        if n < 1:
            return {'ok': False, 'mode': mode,
                    'reason': 'benchmark_synthetic_seeds 未配置或 < 1'}
        try:
            from chopinote_bench import synthetic as SYN
            _, seeds_mod, version = _bench_modules()
            bench_dir = run_dir / 'benchmark'
            seed_root = bench_dir / 'seeds'
            entries = SYN.build_synthetic_library(
                seed_root, n=n, seed=str(data_cfg.get('benchmark_seed') or 'chopinote-exp'))
            salt = f'{experiment_id}-seed{seed}'
            snap = seeds_mod.sample_seeds(
                entries, version.BENCHMARK_VERSION, salt, n=n)
            snap_path = bench_dir / 'snapshot.json'
            seeds_mod.write_snapshot(snap, snap_path)
        except Exception as e:  # noqa: BLE001
            return {'ok': False, 'mode': mode,
                    'reason': f'合成 seed 库失败: {type(e).__name__}: {e}'}
        return {'ok': True, 'mode': mode, 'snapshot_path': str(snap_path),
                'seed_root': str(seed_root), 'n_seeds': n,
                'synthetic_seed': data_cfg.get('benchmark_seed')}

    return {'ok': False, 'mode': mode, 'reason': f'未知 benchmark_mode={mode!r}'}


def build_continuation_musicxml(src: str | Path, dest: str | Path,
                                seed_bars: int, n_bars: int) -> dict[str, Any]:
    """从完整生成乐谱切出续写部分（去掉 seed 小节）写成独立 MusicXML。

    生成文件包含 `seed_bars + n_bars` 小节；bench 的 L1 要求续写恰好
    `CONTINUATION_BARS` 小节且自带调号/拍号。

    在 XML 层切片而不是用 music21 重新导出：生成序列里可能出现
    music21 无法回写的时值（如 2048 分音符），重新导出会抛
    `MusicXMLExportException`。这里逐 part 保留
    `measure[seed_bars : seed_bars + n_bars]`，并把首小节的
    `<attributes>`（divisions/key/time/clef）拷到新首小节，重新编号。
    """
    import xml.etree.ElementTree as ET

    src = Path(src)
    dest = Path(dest)
    tree = ET.parse(src)
    root = tree.getroot()
    parts = root.findall('part')
    if not parts:
        return {'ok': False, 'reason': 'MusicXML 没有 part 元素'}
    kept_per_part = []
    for part in parts:
        measures = part.findall('measure')
        sel = measures[seed_bars:seed_bars + n_bars]
        if not sel:
            continue
        first_attrs = None
        for m in measures[:seed_bars + 1]:
            a = m.find('attributes')
            if a is not None:
                first_attrs = a
        for m in measures:
            part.remove(m)
        for i, m in enumerate(sel):
            m.set('number', str(i + 1))
            if i == 0 and first_attrs is not None:
                existing = m.find('attributes')
                if existing is not None:
                    m.remove(existing)
                # 只保留与记谱语义相关的子元素（divisions/key/time/clef）
                attrs = ET.Element('attributes')
                for tag in ('divisions', 'key', 'time', 'clef', 'staff-details'):
                    for el in first_attrs.findall(tag):
                        attrs.append(el)
                if len(attrs):
                    m.insert(0, attrs)
            part.append(m)
        kept_per_part.append(len(sel))
    if not kept_per_part:
        return {'ok': False, 'reason': '生成乐谱没有可切出的小节',
                'measures_per_part': kept_per_part}
    dest.parent.mkdir(parents=True, exist_ok=True)
    tree.write(dest, encoding='utf-8', xml_declaration=True)
    return {'ok': True, 'measures_per_part': kept_per_part, 'path': str(dest)}


def _latest_eval_summary(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        return read_json(path)
    except Exception:  # noqa: BLE001
        return None


def _map_seed_id(seed_name: str, seed_root: Path) -> str | None:
    """把生成文件名里的 seed_name 映射回 bench seed_id。"""
    cand = seed_root / 'synthetic' / f'{seed_name}.musicxml'
    if cand.is_file():
        return seed_name
    for p in seed_root.rglob(f'{seed_name}.musicxml'):
        return p.stem
    return None


def run_benchmark(*, run_dir: str | Path, cfg: dict[str, Any],
                  experiment_id: str, seed: int,
                  checkpoint: str,
                  log_path: str | Path | None = None,
                  echo: bool = False) -> dict[str, Any]:
    """跑完整 bench 流程并保存原始报告。返回 status 字典。"""
    run_dir = Path(run_dir)
    data_cfg = cfg.get('data', {})
    started = utcnow()
    prepared = prepare_seeds(run_dir, data_cfg, experiment_id, seed)
    status: dict[str, Any] = {
        'status': 'unavailable',
        'mode': prepared.get('mode'),
        'started_at': started,
        'updated_at': started,
        'reason': None,
        'snapshot': None,
        'seed_root': prepared.get('seed_root'),
        'n_seeds': prepared.get('n_seeds'),
        'outputs': 0,
        'report_json': None,
        'report_md': None,
    }
    if not prepared.get('ok'):
        status['reason'] = prepared.get('reason')
        if prepared.get('mode') == 'off':
            status['status'] = 'skipped'
        return status

    status['snapshot'] = prepared.get('snapshot_path')
    seed_root = Path(prepared['seed_root'])
    snapshot_path = Path(prepared['snapshot_path'])
    snap = read_json(snapshot_path)
    selected = snap.get('selected') or []
    seed_list = run_dir / 'benchmark' / 'seed_list.txt'
    lines = []
    for s in selected:
        lines.append(str(seed_root / s['file']))
    atomic_write_text(seed_list, '\n'.join(lines) + '\n')

    k_samples = int(data_cfg.get('benchmark_k') or 1)
    bench_max_bars = int(data_cfg.get('benchmark_max_bars') or 32)
    bench_temp = float(data_cfg.get('benchmark_temperature', 1.0))
    bench_top_k = int(data_cfg.get('benchmark_top_k', 20))

    gen_cfg = {
        'data': {**data_cfg, 'eval_seed_list': str(seed_list)},
        'gen': {
            'override': {'top_k': bench_top_k},
            'temperatures': [bench_temp],
            'samples_per_seed': k_samples,
            'max_bars': bench_max_bars,
        },
        'model': {'override': cfg.get('model', {}).get('override', {})},
        'experiment_id': experiment_id,
        'keep_checkpoints': cfg.get('keep_checkpoints', 2),
    }
    gen_dir = run_dir / 'benchmark' / 'generated'
    cmd = build_eval_command(
        gen_cfg, seed=seed, checkpoint=checkpoint, run_dir=run_dir,
        output_dir=gen_dir)
    gen_log = Path(log_path) if log_path else (run_dir / 'benchmark' / 'generate.log')
    gen_log.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env['PYTHONUNBUFFERED'] = '1'
    root_str = str(ROOT)
    env['PYTHONPATH'] = (root_str + os.pathsep + env['PYTHONPATH']) \
        if env.get('PYTHONPATH') else root_str
    try:
        with open(gen_log, 'a', encoding='utf-8') as lf:
            lf.write(f'\n$ {" ".join(cmd)}\n')
            lf.flush()
            code = subprocess.run(cmd, cwd=str(ROOT), stdout=lf,
                                  stderr=subprocess.STDOUT, env=env).returncode
    except Exception as e:  # noqa: BLE001
        status['status'] = 'failed'
        status['reason'] = f'生成阶段异常: {type(e).__name__}: {e}'
        status['updated_at'] = utcnow()
        return status
    if code != 0:
        status['status'] = 'failed'
        status['reason'] = f'生成阶段退出码 {code}（见 {gen_log.name}）'
        status['updated_at'] = utcnow()
        return status

    summary = _latest_eval_summary(gen_dir / 'eval_summary.json')
    if not summary:
        status['status'] = 'failed'
        status['reason'] = '生成阶段未产出 eval_summary.json'
        status['updated_at'] = utcnow()
        return status

    from chopinote_bench import protocol, version
    outputs = []
    cont_dir = run_dir / 'benchmark' / 'continuations'
    for r in summary.get('results') or []:
        if r.get('error'):
            continue
        xml = r.get('musicxml')
        if not xml or not Path(xml).is_file():
            continue
        seed_name = r.get('seed_name') or Path(r.get('seed') or '').stem
        seed_id = _map_seed_id(seed_name, seed_root)
        if not seed_id:
            continue
        dest = cont_dir / f'{seed_id}__k{r.get("sample_index", 0)}.musicxml'
        try:
            built = build_continuation_musicxml(
                xml, dest, int(version.SEED_BARS), bench_max_bars)
        except Exception as e:  # noqa: BLE001
            status.setdefault('slice_errors', []).append(
                f'{seed_id}: {type(e).__name__}: {e}')
            continue
        if not built.get('ok'):
            status.setdefault('slice_errors', []).append(f'{seed_id}: {built.get("reason")}')
            continue
        outputs.append((seed_id, int(r.get('sample_index', 0)), str(dest)))

    status['outputs'] = len(outputs)
    if not outputs:
        status['status'] = 'failed'
        status['reason'] = '没有可提交的续写结果（生成全部失败或无法切片）'
        status['updated_at'] = utcnow()
        return status

    submission_dir = run_dir / 'benchmark' / 'submission'
    # W5.4: 提交包必须带 **真实** 的代码版本 —— 旧实现恒为 None，
    # `chopinote_bench.report` 的 `if sub.get("code_commit")` 于是永远
    # 不打印，bench 报告无法追溯到具体 commit（复现性断链）。
    _commit = None
    _dirty = False
    try:
        _fp = git_fingerprint()
        _commit = _fp.get('commit') or _fp.get('short')
        _dirty = bool(_fp.get('dirty'))
    except Exception:  # noqa: BLE001
        _commit = None
    metadata = {
        'model': f'chopinote {cfg.get("tier")} {experiment_id}',
        'checkpoint': str(checkpoint),
        'code_commit': _commit,
        'code_dirty': _dirty,
        'sample_config': {
            'temperature': bench_temp, 'top_k': bench_top_k,
            'k_samples': k_samples, 'max_bars': bench_max_bars,
        },
    }
    try:
        from chopinote_bench import protocol as proto
        proto.build_submission(outputs, snap, metadata, submission_dir,
                               k_samples=k_samples)
    except Exception as e:  # noqa: BLE001
        status['status'] = 'failed'
        status['reason'] = f'构造提交包失败: {type(e).__name__}: {e}'
        status['updated_at'] = utcnow()
        return status

    report_dir = run_dir / 'benchmark' / 'report'
    try:
        from chopinote_bench import runner as bench_runner
        report = bench_runner.evaluate_submission(
            submission_dir, snapshot_path,
            seed_root=seed_root,
            reference_manifest=data_cfg.get('benchmark_reference_manifest'),
            reference_corpus=data_cfg.get('benchmark_reference_corpus'),
            use_judge=bool(data_cfg.get('benchmark_use_judge', False)),
            out_dir=report_dir,
            k_samples=k_samples,
        )
    except Exception as e:  # noqa: BLE001
        status['status'] = 'failed'
        status['reason'] = f'bench 评测失败: {type(e).__name__}: {e}'
        status['updated_at'] = utcnow()
        return status

    report_json = report_dir / 'report.json'
    report_md = report_dir / 'report.md'
    if report_json.is_file():
        shutil.copy2(report_json, run_dir / 'benchmark_report.json')
        status['report_json'] = str(run_dir / 'benchmark_report.json')
    if report_md.is_file():
        shutil.copy2(report_md, run_dir / 'benchmark_report.md')
        status['report_md'] = str(run_dir / 'benchmark_report.md')
    status['status'] = 'completed'
    status['counts'] = report.get('counts') if isinstance(report, dict) else None
    status['updated_at'] = utcnow()
    status['benchmark_version'] = version.BENCHMARK_VERSION
    status['metrics_version'] = version.METRICS_VERSION
    return status

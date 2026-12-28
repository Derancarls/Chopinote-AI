"""证据注册表校验器（论文写作只能引用注册表里的证据）。

用法:
    python experiments/tools/evidence.py validate
    python experiments/tools/evidence.py validate --registry path/to/registry.json
    python experiments/tools/evidence.py show
    python experiments/tools/evidence.py hash   # 输出各证据文件的 SHA-256

v0.4.6 严格证据链：Claim → Experiment ID → Run Manifest → Checkpoint →
Metric Source → Raw Benchmark Report → Generated MusicXML。

- `support` ∈ {supported, partially_supported, unsupported, not_tested}
- `not_tested` 的 claim 不得带 experiment_ids / benchmark_reports /
  generated_works / analysis / evidence_hashes
- 非 `not_tested` 的 claim 必须能沿证据链追溯到真实产物：
  1. run 目录存在、manifest.json 可解析且字段完整，manifest.experiment_id
     与目录名/status 一致，status 必须为 completed（completed_with_warnings
     等不能作为论文证据）；
  2. benchmark report / generated MusicXML / analysis 都必须落在所列
     experiment 的 run 目录内（拒绝外部路径、.. 逃逸、符号链接逃逸）；
  3. benchmark report 必须是有效 report（meta/counts/L1_legality/...），
     且报告归属该 experiment（submission.model / selection_salt 含实验 ID）；
  4. generated_work 必须是有效 MusicXML（score-partwise + part + 至少一个
     音符），不是空文件或任意 XML；
  5. metric 必须真实存在于对应的原始产物中（eval_metrics.jsonl /
     train_metrics.jsonl / benchmark_report.json / analysis/analysis.json），
     不是凭空的指标名；
  6. 如果登记了 `evidence_hashes`（path → sha256），文件被修改（哈希不一致）
     必须报错；`hash` 子命令可生成建议的哈希表。
- 论文正文（sections/*.tex）里不得出现未在注册表登记的数值结果声明 ——
  这里只做启发式提示，不阻断。
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from archive import ROOT, RUNS, read_json, read_jsonl, sha256_file, status_of  # noqa: E402

PAPER_DIR = ROOT / 'experiments' / 'papers' / 'first_paper'
DEFAULT_REGISTRY = PAPER_DIR / 'evidence' / 'registry.json'

SUPPORT_LEVELS = ('supported', 'partially_supported', 'unsupported', 'not_tested')
RQS = ('RQ1', 'RQ2', 'RQ3', 'RQ4', 'RQ5', 'RQ6')

REQUIRED_FIELDS = (
    'claim_id', 'claim', 'rq', 'experiment_ids', 'metric', 'analysis',
    'benchmark_reports', 'generated_works', 'support',
)

# 允许的 claim 级元数据
OPTIONAL_FIELDS = ('notes', 'rq_title', 'paper_section', 'evidence_hashes')

MANIFEST_REQUIRED_FIELDS = ('experiment_id', 'suite', 'trial', 'random_seed',
                            'status')

# 指标名 → 原始产物来源（用于「metric 必须存在于对应报告」检查）
EVAL_METRICS = ('eval_score_mean', 'eval_score_min', 'eval_score_max',
                'eval_samples', 'eval_success', 'eval_novelty_mean',
                'eval_diversity_mean')
TRAIN_METRICS = ('train_loss', 'token_loss', 'learning_rate', 'grad_norm',
                 'throughput_tokens_per_sec', 'step_time_sec',
                 'gpu_memory_allocated_mb', 'gpu_memory_reserved_mb',
                 'train_steps_logged')
ANALYSIS_METRICS = ('analysis_voice_independence_mean', 'analysis_theory_mean')


def _as_list(v: Any) -> list[str]:
    if v is None:
        return []
    if isinstance(v, str):
        return [v] if v else []
    if isinstance(v, list):
        return [str(x) for x in v]
    return []


def _resolve(path_str: str, runs_dir: Path | None = None) -> Path:
    p = Path(path_str)
    if not p.is_absolute():
        # 相对路径优先按 runs_dir 解析（注册表通常记录 runs/<exp>/... 相对
        # 仓库根的路径；测试用 runs_dir 临时目录时也接受相对 runs_dir）
        base = runs_dir if runs_dir is not None else ROOT
        p = base / p
    return p


def _is_within(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except Exception:  # noqa: BLE001
        return False


def _is_valid_musicxml(path: Path) -> tuple[bool, str]:
    """MusicXML 内容有效性（不只看文件存在）。"""
    try:
        text = path.read_text(encoding='utf-8', errors='replace')
    except Exception as e:  # noqa: BLE001
        return False, f'无法读取: {e}'
    if not text.strip():
        return False, '文件为空'
    try:
        root = ET.fromstring(text)
    except Exception as e:  # noqa: BLE001
        return False, f'XML 解析失败: {e}'

    def _tag(el) -> str:
        return el.tag.rsplit('}', 1)[-1]

    if _tag(root) != 'score-partwise':
        return False, f'根元素不是 score-partwise（实际 {_tag(root)}）'
    parts = [el for el in root.iter() if _tag(el) == 'part']
    if not parts:
        return False, '缺少 <part> 声部'
    n_measures = sum(1 for el in root.iter() if _tag(el) == 'measure')
    if n_measures == 0:
        return False, '缺少 <measure> 小节'
    n_notes = sum(1 for el in root.iter() if _tag(el) == 'note')
    if n_notes == 0:
        return False, '没有任何 <note>（空谱面不能作为生成音乐证据）'
    return True, f'parts={len(parts)} measures={n_measures} notes={n_notes}'


def _is_valid_benchmark_report(path: Path) -> tuple[bool, str, dict | None]:
    """benchmark report 内容有效性。"""
    try:
        rep = read_json(path)
    except Exception as e:  # noqa: BLE001
        return False, f'JSON 解析失败: {e}', None
    if not isinstance(rep, dict):
        return False, 'report 顶层不是 object', None
    for key in ('meta', 'counts', 'L1_legality'):
        if key not in rep:
            return False, f'report 缺少关键字段 {key!r}', rep
    if not isinstance(rep.get('meta'), dict):
        return False, 'report.meta 不是 object', rep
    for key in ('benchmark_version', 'metrics_version'):
        if not rep['meta'].get(key):
            return False, f'report.meta 缺少 {key}', rep
    if not isinstance(rep.get('counts'), dict):
        return False, 'report.counts 不是 object', rep
    return True, 'ok', rep


def _run_artifact_catalog(run_dir: Path, report_paths: list[Path]) -> dict[str, str]:
    """收集该 run 实际存在的指标名 → 来源文件，用于校验 claim.metric。"""
    cat: dict[str, str] = {}
    em = run_dir / 'eval_metrics.jsonl'
    if em.is_file():
        rows = [r for r in read_jsonl(em) if '_bad_lines' not in r]
        ok = [r for r in rows if not r.get('error')]
        if rows:
            cat['eval_samples'] = 'eval_metrics.jsonl'
            cat['eval_success'] = 'eval_metrics.jsonl'
        if ok:
            scores = [r.get('score') for r in ok
                      if isinstance(r.get('score'), (int, float))]
            if scores:
                cat['eval_score_mean'] = 'eval_metrics.jsonl'
                cat['eval_score_min'] = 'eval_metrics.jsonl'
                cat['eval_score_max'] = 'eval_metrics.jsonl'
    tm = run_dir / 'train_metrics.jsonl'
    if tm.is_file():
        rows = [r for r in read_jsonl(tm) if '_bad_lines' not in r]
        if any(r.get('record_type') == 'train' for r in rows):
            for k in TRAIN_METRICS:
                cat[k] = 'train_metrics.jsonl'
    for rp in report_paths:
        try:
            rep = read_json(rp)
        except Exception:  # noqa: BLE001
            continue
        if not isinstance(rep, dict):
            continue
        counts = rep.get('counts') or {}
        for k in ('bench_failure_rate', 'bench_n_expected', 'bench_n_legal'):
            cat[k] = 'benchmark_report.json'
        l1 = rep.get('L1_legality') or {}
        if isinstance(l1, dict) and l1.get('pass_rate') is not None:
            cat['bench_l1_pass_rate'] = 'benchmark_report.json'
        l2 = rep.get('L2_distribution') or {}
        if isinstance(l2, dict) and l2.get('mean_js') is not None:
            cat['bench_l2_mean_js'] = 'benchmark_report.json'
        l3 = rep.get('L3_theory') or {}
        if isinstance(l3, dict):
            for sub in ('parallel_fifths', 'parallel_octaves', 'voice_distance',
                        'voice_crossing', 'leading_tone'):
                block = l3.get(sub)
                if isinstance(block, dict) and block.get('per_100_bars') is not None:
                    cat[f'bench_l3_{sub}_per_100_bars'] = 'benchmark_report.json'
        l4 = rep.get('L4_continuation') or {}
        if isinstance(l4, dict):
            for field in ('key_match_rate', 'time_sig_match_rate',
                          'motif_recurrence_rate', 'contour_recurrence_rate'):
                if l4.get(field) is not None:
                    cat[f'bench_l4_{field}'] = 'benchmark_report.json'
        l5 = rep.get('L5_judge') or {}
        if isinstance(l5, dict) and l5.get('absolute_mean') is not None:
            cat['bench_l5_absolute_mean'] = 'benchmark_report.json'
    an = run_dir / 'analysis' / 'analysis.json'
    if an.is_file():
        try:
            data = read_json(an)
        except Exception:  # noqa: BLE001
            data = None
        if isinstance(data, dict):
            vi = data.get('voice_independence') or {}
            if isinstance(vi, dict) and vi.get('available'):
                if (vi.get('mean_by_voice') or {}):
                    cat['analysis_voice_independence_mean'] = 'analysis/analysis.json'
            th = data.get('theory') or {}
            if isinstance(th, dict) and isinstance(th.get('mean_score'), (int, float)):
                cat['analysis_theory_mean'] = 'analysis/analysis.json'
    return cat


def validate_registry(registry: Any, *, runs_dir: Path = RUNS,
                      paper_dir: Path = PAPER_DIR,
                      check_hashes: bool = True) -> list[str]:
    """返回错误列表（空 = 通过）。"""
    errors: list[str] = []
    runs_dir = Path(runs_dir)
    if not isinstance(registry, dict):
        return ['registry 顶层必须是 object']
    for key in ('schema_version', 'paper', 'claims'):
        if key not in registry:
            errors.append(f'registry 缺少顶层字段 {key!r}')
    claims = registry.get('claims')
    if not isinstance(claims, list):
        return errors + ['registry.claims 必须是数组']

    seen_ids: set[str] = set()
    for i, claim in enumerate(claims):
        where = f'claims[{i}]'
        if not isinstance(claim, dict):
            errors.append(f'{where} 必须是 object')
            continue
        for field in REQUIRED_FIELDS:
            if field not in claim:
                errors.append(f'{where}: 缺少字段 {field!r}')
        cid = claim.get('claim_id')
        if cid:
            where = f'claim {cid}'
            if cid in seen_ids:
                errors.append(f'{where}: claim_id 重复')
            seen_ids.add(cid)
        else:
            errors.append(f'{where}: claim_id 为空')
        rq = claim.get('rq')
        if rq not in RQS:
            errors.append(f'{where}: rq={rq!r} 不在 {RQS}')
        support = claim.get('support')
        if support not in SUPPORT_LEVELS:
            errors.append(f'{where}: support={support!r} 不在 {SUPPORT_LEVELS}')
        text = claim.get('claim')
        if not isinstance(text, str) or not text.strip():
            errors.append(f'{where}: claim 内容为空')

        exp_ids = _as_list(claim.get('experiment_ids'))
        reports = _as_list(claim.get('benchmark_reports'))
        works = _as_list(claim.get('generated_works'))
        analysis = claim.get('analysis')
        metric = claim.get('metric')
        hashes = claim.get('evidence_hashes') if isinstance(
            claim.get('evidence_hashes'), dict) else {}

        if support == 'not_tested':
            if exp_ids or reports or works or analysis or hashes:
                errors.append(
                    f'{where}: support=not_tested 不应带 experiment_ids/'
                    'benchmark_reports/generated_works/analysis/evidence_hashes')
            continue

        # 非 not_tested 的 claim 必须有真实可追溯的证据
        if not exp_ids:
            errors.append(f'{where}: support={support} 需要至少一个 experiment_id')
        if not reports:
            errors.append(f'{where}: support={support} 需要至少一个 benchmark_report')
        if not works:
            errors.append(f'{where}: support={support} 需要至少一个 generated_work')
        if not analysis:
            errors.append(f'{where}: support={support} 需要 analysis 文件')
        if not metric:
            errors.append(f'{where}: support={support} 需要 metric')
        if not exp_ids:
            continue

        # ── 1. Experiment ID → Run Manifest → Checkpoint ───────────
        run_dirs: list[Path] = []
        for eid in exp_ids:
            if '/' in eid or '\\' in eid or eid in ('.', '..'):
                errors.append(f'{where}: experiment_id {eid!r} 含路径分隔符，非法')
                continue
            run_dir = runs_dir / eid
            if not run_dir.is_dir():
                errors.append(f'{where}: experiment_id {eid!r} 的 run 目录不存在')
                continue
            manifest_path = run_dir / 'manifest.json'
            if not manifest_path.is_file():
                errors.append(f'{where}: experiment_id {eid!r} 缺少 manifest.json')
                continue
            try:
                manifest = read_json(manifest_path)
            except Exception as e:  # noqa: BLE001
                errors.append(f'{where}: experiment_id {eid!r} manifest.json 无法解析: {e}')
                continue
            if not isinstance(manifest, dict):
                errors.append(f'{where}: experiment_id {eid!r} manifest 不是 object')
                continue
            missing_m = [k for k in MANIFEST_REQUIRED_FIELDS
                         if k not in manifest or manifest.get(k) in (None, '')]
            if missing_m:
                errors.append(
                    f'{where}: experiment_id {eid!r} manifest 缺少字段 {missing_m}')
            if manifest.get('experiment_id') != eid:
                errors.append(
                    f'{where}: manifest.experiment_id={manifest.get("experiment_id")!r} '
                    f'与目录名 {eid!r} 不一致')
            if manifest.get('status') != 'completed':
                errors.append(
                    f'{where}: manifest.status={manifest.get("status")!r} 不是 completed')
            # 正式论文证据必须来自 research 模式的 run；development/smoke 或
            # synthetic benchmark 的 run 不能作为论文证据。
            run_mode = manifest.get('run_mode')
            if run_mode != 'research':
                errors.append(
                    f'{where}: experiment_id {eid!r} 的 run_mode={run_mode!r} '
                    '不是 research（development/smoke/synthetic 不能作为论文证据）')
            elif manifest.get('formal_research') is not True:
                errors.append(
                    f'{where}: experiment_id {eid!r} 的 formal_research 不是 True'
                    '（缺少真实 benchmark 快照或参考语料）')
            st = status_of(run_dir)
            if st != 'completed':
                errors.append(
                    f'{where}: experiment_id {eid!r} 状态是 {st!r}，不是 completed')
            # checkpoint 必须存在（证据链的一环：训练产物）
            ckpt = manifest.get('checkpoint')
            ckpts = run_dir / 'checkpoints'
            if not ckpt and not any(ckpts.glob('*.pt')):
                errors.append(
                    f'{where}: experiment_id {eid!r} 没有 checkpoint 记录/文件，'
                    '证据链不完整')
            run_dirs.append(run_dir)

        def _locate(path_str: str, label: str) -> Path | None:
            """解析并校验证据路径必须位于某个 experiment 的 run 目录内。"""
            if not path_str or not isinstance(path_str, str):
                errors.append(f'{where}: {label} 路径为空')
                return None
            raw = Path(path_str)
            candidates = [raw] if raw.is_absolute() else [
                runs_dir / raw, ROOT / raw]
            resolved: Path | None = None
            for cand in candidates:
                if cand.exists() or cand.is_symlink():
                    resolved = cand
                    break
            if resolved is None:
                errors.append(f'{where}: {label} 不存在: {path_str}')
                return None
            # `_is_within` 用 resolve() 比较 —— 符号链接指向 run 目录外时
            # resolve 后不在任何 run 目录内，同样按「外部路径」拒绝。
            owner = next((rd for rd in run_dirs if _is_within(resolved, rd)), None)
            if owner is None:
                errors.append(
                    f'{where}: {label} 路径不在所列 experiment 的 run 目录内'
                    f'（外部路径/逃逸）: {path_str}')
                return None
            if not resolved.is_file():
                errors.append(f'{where}: {label} 不存在: {path_str}')
                return None
            if resolved.stat().st_size == 0:
                errors.append(f'{where}: {label} 文件为空: {path_str}')
                return None
            return resolved

        # ── 2. Benchmark report：内容 + 归属 + 与 manifest 一致 ──────
        resolved_reports: list[Path] = []
        for rep in reports:
            p = _locate(rep, 'benchmark_report')
            if p is None:
                continue
            ok, why, data = _is_valid_benchmark_report(p)
            if not ok:
                errors.append(f'{where}: benchmark_report 无效（{why}）: {rep}')
                continue
            resolved_reports.append(p)
            owner = next(rd for rd in run_dirs if _is_within(p, rd))
            try:
                manifest = read_json(owner / 'manifest.json')
            except Exception:  # noqa: BLE001
                manifest = {}
            meta = data.get('meta') if isinstance(data, dict) else {}
            submission = (meta or {}).get('submission') or {}
            model = str(submission.get('model') or '')
            salt = str((meta or {}).get('selection_salt') or '')
            eid = owner.name
            if eid not in model and not salt.startswith(eid):
                errors.append(
                    f'{where}: benchmark_report {rep} 不属于 experiment {eid!r}'
                    f'（meta.submission.model={model!r}, selection_salt={salt!r}'
                    ' 均未记录该实验 ID）')
            # 与 manifest 版本记录一致
            if manifest.get('benchmark_version') and meta.get('benchmark_version')                     and manifest['benchmark_version'] != meta['benchmark_version']:
                errors.append(
                    f'{where}: benchmark_report benchmark_version='
                    f'{meta.get("benchmark_version")!r} 与 manifest='
                    f'{manifest.get("benchmark_version")!r} 不一致')
            if manifest.get('metrics_version') and meta.get('metrics_version')                     and manifest['metrics_version'] != meta['metrics_version']:
                errors.append(
                    f'{where}: benchmark_report metrics_version='
                    f'{meta.get("metrics_version")!r} 与 manifest='
                    f'{manifest.get("metrics_version")!r} 不一致')
            snap = (manifest.get('benchmark') or {}).get('snapshot') or {}
            m_sha = manifest.get('seed_snapshot_hash') or snap.get('snapshot_sha256')
            r_sha = meta.get('seeds_snapshot')
            if isinstance(m_sha, str) and m_sha and isinstance(r_sha, str) and r_sha:
                if m_sha != r_sha:
                    errors.append(
                        f'{where}: benchmark_report seeds_snapshot={r_sha!r} 与 '
                        f'manifest={m_sha!r} 不一致')
            # manifest 记录的 benchmark 状态必须 completed
            bst = manifest.get('benchmark_status') or {}
            if isinstance(bst, dict) and bst:
                if bst.get('status') != 'completed':
                    errors.append(
                        f'{where}: manifest.benchmark_status.status='
                        f'{bst.get("status")!r} 不是 completed')

        # ── 3. Generated MusicXML：真实谱面内容 ─────────────────────
        resolved_works: list[Path] = []
        for work in works:
            p = _locate(work, 'generated_work')
            if p is None:
                continue
            ok, why = _is_valid_musicxml(p)
            if not ok:
                errors.append(f'{where}: generated_work 无效（{why}）: {work}')
                continue
            resolved_works.append(p)

        # ── 4. Analysis：有效 JSON，归属正确 ────────────────────────
        resolved_analysis: Path | None = None
        if analysis and isinstance(analysis, str):
            p = _locate(analysis, 'analysis')
            if p is not None:
                try:
                    an = read_json(p)
                except Exception as e:  # noqa: BLE001
                    errors.append(f'{where}: analysis JSON 解析失败: {e}')
                    an = None
                if isinstance(an, dict):
                    owner = next(rd for rd in run_dirs if _is_within(p, rd))
                    an_exp = an.get('experiment_id')
                    if an_exp and an_exp != owner.name:
                        errors.append(
                            f'{where}: analysis.experiment_id={an_exp!r} 与所属 '
                            f'experiment {owner.name!r} 不一致')
                    if not any(k in an for k in ('voice_independence', 'theory')):
                        errors.append(
                            f'{where}: analysis 缺少 voice_independence/theory 字段')
                    resolved_analysis = p
                elif an is not None:
                    errors.append(f'{where}: analysis 顶层不是 object')
        elif analysis is not None and not isinstance(analysis, str):
            errors.append(f'{where}: analysis 字段必须是路径字符串')

        # ── 5. Metric 必须真实存在于对应原始产物中 ──────────────────
        if metric and isinstance(metric, str):
            catalog: dict[str, str] = {}
            for rd in run_dirs:
                catalog.update(_run_artifact_catalog(rd, resolved_reports
                                                      or []))
            if metric not in catalog:
                errors.append(
                    f'{where}: metric {metric!r} 不存在于任何原始产物中'
                    f'（可用来源: eval_metrics.jsonl / train_metrics.jsonl / '
                    'benchmark_report.json / analysis/analysis.json）')
            else:
                src = catalog[metric]
                if src == 'benchmark_report.json' and not resolved_reports:
                    errors.append(
                        f'{where}: metric {metric!r} 来自 benchmark_report，'
                        '但没有给出有效的 benchmark_reports')
                if src == 'analysis/analysis.json' and resolved_analysis is None:
                    errors.append(
                        f'{where}: metric {metric!r} 来自 analysis，但 analysis 无效')
                if metric.startswith('bench_'):
                    exp_prefix = ('bench_failure_rate', 'bench_n_expected',
                                  'bench_n_legal')
                    if metric not in exp_prefix and 'benchmark' not in src:
                        errors.append(
                            f'{where}: metric {metric!r} 应来自 benchmark_report')

        # ── 6. SHA-256 完整性：登记了哈希就必须匹配 ─────────────────
        if check_hashes and hashes:
            all_artifacts = resolved_reports + resolved_works
            if resolved_analysis is not None:
                all_artifacts.append(resolved_analysis)
            for key, expected in hashes.items():
                # 用 key 匹配已知产物（绝对路径或相对 run 目录的路径）
                key_path = Path(str(key))
                match = None
                for art in all_artifacts:
                    if key_path.is_absolute():
                        if art.resolve() == key_path.resolve():
                            match = art
                            break
                    else:
                        if key_path.name == art.name and str(art).endswith(str(key_path)):
                            match = art
                            break
                if match is None:
                    errors.append(
                        f'{where}: evidence_hashes 中的路径 {key!r} 不是该 claim '
                        '引用的证据文件')
                    continue
                actual = sha256_file(match)
                if str(expected).lower() != actual:
                    errors.append(
                        f'{where}: 证据文件被修改（哈希不一致）: {key} '
                        f'登记={expected} 实际={actual}')

    return errors


def collect_evidence_hashes(registry: dict, *, runs_dir: Path = RUNS) -> dict:
    """为注册表里的每个 claim 计算证据文件 SHA-256（用于固定证据版本）。"""
    out: dict[str, dict[str, str]] = {}
    runs_dir = Path(runs_dir)
    for claim in registry.get('claims') or []:
        if not isinstance(claim, dict) or claim.get('support') == 'not_tested':
            continue
        cid = claim.get('claim_id') or '?'
        exp_ids = _as_list(claim.get('experiment_ids'))
        paths = list(_as_list(claim.get('benchmark_reports'))) + list(
            _as_list(claim.get('generated_works')))
        if isinstance(claim.get('analysis'), str) and claim['analysis']:
            paths.append(claim['analysis'])
        entry: dict[str, str] = {}
        for ps in paths:
            p = Path(ps)
            if not p.is_absolute():
                cand = runs_dir / p
                if not cand.exists():
                    cand = ROOT / p
                p = cand
            if p.is_file():
                # 相对 run 目录记录 key，便于迁移 runs 目录
                owner = next((runs_dir / e for e in exp_ids
                              if _is_within(p, runs_dir / e)), None)
                key = (str(p.resolve().relative_to((owner or runs_dir).resolve()))
                       if owner else ps)
                entry[key] = sha256_file(p)
        out[cid] = entry
    return out


def paper_numbers_warnings(paper_dir: Path = PAPER_DIR,
                           registry: dict | None = None) -> list[str]:
    """启发式检查：结果性章节里的具体数值在注册表无对应 claim 时给出警告。

    只扫结果性章节（abstract/results/discussion/conclusion），方法章节的
    常数（如 gradient clipping at 1.0）不算结果声明。
    """
    warnings: list[str] = []
    sections = paper_dir / 'sections'
    if not sections.is_dir():
        return warnings
    claims = (registry or {}).get('claims') or []
    supported = [c for c in claims if c.get('support') != 'not_tested']
    num_re = re.compile(r'(?<![A-Za-z0-9_])(?:p\s*[=<]\s*|CI\s*\[)?\d+\.\d+')
    for name in ('abstract', 'results', 'discussion', 'conclusion'):
        tex = sections / f'{name}.tex'
        if not tex.is_file():
            continue
        lines = [ln for ln in tex.read_text(encoding='utf-8',
                                            errors='replace').splitlines()
                 if not ln.lstrip().startswith('%')]
        body = '\n'.join(lines)
        if num_re.search(body) and not supported:
            warnings.append(
                f'{tex.name}: 结果性章节出现具体数值，但注册表没有任何 '
                '非 not_tested 的 claim')
    return warnings


def load_registry(path: str | Path = DEFAULT_REGISTRY) -> dict:
    return read_json(path)


def main() -> int:
    ap = argparse.ArgumentParser(description='证据注册表校验')
    ap.add_argument('action', choices=['validate', 'show', 'hash'])
    ap.add_argument('--registry', default=str(DEFAULT_REGISTRY))
    ap.add_argument('--runs-dir', default=None)
    args = ap.parse_args()

    path = Path(args.registry)
    if not path.is_file():
        print(f'注册表不存在: {path}', file=sys.stderr)
        return 2
    registry = load_registry(path)
    if args.action == 'show':
        for c in registry.get('claims') or []:
            print(f"{c.get('claim_id')} [{c.get('support')}] {c.get('rq')}: "
                  f"{c.get('claim')}")
        return 0

    runs_dir = Path(args.runs_dir) if args.runs_dir else RUNS
    if args.action == 'hash':
        hashes = collect_evidence_hashes(registry, runs_dir=runs_dir)
        print(json.dumps(hashes, ensure_ascii=False, indent=2))
        return 0
    errors = validate_registry(registry, runs_dir=runs_dir)
    warnings = paper_numbers_warnings(registry=registry)
    if errors:
        print(f'[evidence] {len(errors)} 个错误:', file=sys.stderr)
        for e in errors:
            print(f'  - {e}', file=sys.stderr)
    if warnings:
        print(f'[evidence] {len(warnings)} 个警告:', file=sys.stderr)
        for w in warnings:
            print(f'  - {w}', file=sys.stderr)
    if errors:
        return 1
    n = len(registry.get('claims') or [])
    n_supported = sum(1 for c in registry.get('claims') or []
                      if c.get('support') not in ('not_tested', None))
    print(f'[evidence] 校验通过: {n} 条 claim（{n_supported} 条有证据）')
    return 0


if __name__ == '__main__':
    sys.exit(main())

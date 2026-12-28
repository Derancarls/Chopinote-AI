"""实验归档原语：实验 ID、运行目录、状态机、环境/清单指纹。

纯 stdlib；torch / music21 / chopinote_bench 都按需惰性导入，
缺依赖时字段记为 None 并附原因，绝不伪造版本号。

目录约定（每个实验一个独立目录，互不共享任何输出）::

    experiments/runs/<experiment_id>/
    ├── config.json          实际生效配置（含来源）
    ├── manifest.json        实验清单（环境、git、数据、版本、配置）
    ├── status.json          状态机（每次迁移原子写盘 + history）
    ├── environment.json     运行时环境指纹
    ├── train_metrics.jsonl  训练指标（Trainer 直接写）
    ├── eval_metrics.jsonl   生成评估逐样本指标（run.py 写）
    ├── stdout.log           子进程 stdout+stderr 实时落盘
    ├── benchmark_report.json / benchmark_report.md
    ├── benchmark_status.json
    ├── checkpoints/         best.pt / step_*.pt / logs/
    ├── generated_scores/    MusicXML + .tokens + eval_summary.json
    └── analysis/            逐实验分析（voice independence 等）
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent.parent
EXPERIMENTS = ROOT / 'experiments'
RUNS = EXPERIMENTS / 'runs'
RECORDS = EXPERIMENTS / 'records'
RESULTS = EXPERIMENTS / 'results'

# 运行状态语义（v0.4.6）：
#   completed               —— 全部必需阶段成功
#   completed_with_warnings —— 训练成功但次要阶段（eval/benchmark/analysis）失败，
#                              或研究模式缺少参考语料（不构成完全成功）
#   incomplete              —— 产物不足以构成有效结果（例如没有 checkpoint）
#   failed                  —— 训练/评估主流程失败
#   interrupted             —— 收到中断信号（SIGINT）
#   cancelled               —— 用户主动取消
#   created / pending / running —— 非终态
# 统计口径（summarize.py）：默认只有 completed 是正式有效结果，
# completed_with_warnings 只有显式 --accept-partial 才纳入。
STATUSES = ('created', 'pending', 'running', 'completed', 'failed',
            'completed_with_warnings', 'incomplete', 'interrupted',
            'cancelled')
TERMINAL_STATUSES = ('completed', 'failed', 'completed_with_warnings',
                     'incomplete', 'interrupted', 'cancelled')

# 数据 schema 版本（数据集清单 / LMDB key 布局）。与 LMDB 数据版本、预处理
# 版本分别记录，避免把三者混成一个数字。
DATA_SCHEMA_VERSION = 'chopinote-data-schema/1'

# 运行模式：development（默认，允许 synthetic/few seeds 用于开发）、
# smoke（少量 seed 的冒烟验证）、research（正式研究，必须有真实 benchmark
# 数据快照与参考语料信息）。
RUN_MODES = ('development', 'smoke', 'research')


# ── 时间 / 原子写 ─────────────────────────────────────────────


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def atomic_write_text(path: str | Path, text: str) -> None:
    """tmp + os.replace：进程被杀时不会留下半截 JSON。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f'.{path.name}.', dir=str(path.parent))
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def atomic_write_json(path: str | Path, obj: Any) -> None:
    atomic_write_text(path, json.dumps(obj, ensure_ascii=False, indent=2,
                                       sort_keys=False, default=str) + '\n')


def read_json(path: str | Path) -> Any:
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def read_jsonl(path: str | Path) -> list[dict]:
    """读 JSONL；坏行跳过并记录在返回列表的 `_bad_lines`？不 —— 返回 (rows, bad)。"""
    rows: list[dict] = []
    bad = 0
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                bad += 1
                continue
            if isinstance(obj, dict):
                rows.append(obj)
            else:
                bad += 1
    return rows if bad == 0 else rows + [{'_bad_lines': bad}]


def append_jsonl(path: str | Path, obj: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'a', encoding='utf-8') as f:
        f.write(json.dumps(obj, ensure_ascii=False, default=str) + '\n')
        f.flush()


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


# ── 指纹采集 ─────────────────────────────────────────────────


def _git(args: list[str]) -> str:
    try:
        return subprocess.run(
            ['git'] + args, cwd=ROOT, capture_output=True, text=True,
            timeout=20,
        ).stdout.strip()
    except Exception:  # noqa: BLE001
        return ''


def git_fingerprint() -> dict:
    """完整 SHA + 分支 + dirty 状态（porcelain 内容哈希用于区分不同脏状态）。"""
    commit = _git(['rev-parse', 'HEAD'])
    short = _git(['rev-parse', '--short=8', 'HEAD'])
    branch = _git(['rev-parse', '--abbrev-ref', 'HEAD'])
    porcelain = _git(['status', '--porcelain'])
    return {
        'commit': commit or None,
        'short': short or None,
        'branch': branch or None,
        'dirty': bool(porcelain),
        'status_porcelain_sha256': sha256_text(porcelain) if porcelain else None,
        'status_porcelain': porcelain.splitlines()[:200],
    }


def runtime_fingerprint() -> dict:
    """python / torch / CUDA / GPU / numpy / music21。缺依赖时 None。"""
    out: dict[str, Any] = {
        'python_version': platform.python_version(),
        'python_executable': sys.executable,
        'platform': platform.platform(),
        'machine': platform.machine(),
        'torch': None,
        'torch_available': False,
        'cuda_version': None,
        'cuda_available': False,
        'gpu_model': None,
        'gpu_count': 0,
        'numpy': None,
        'music21': None,
        'tensorboard': None,
    }
    try:
        import torch
        out['torch'] = getattr(torch, '__version__', None)
        out['torch_available'] = True
        out['cuda_version'] = getattr(torch.version, 'cuda', None)
        out['cuda_available'] = bool(torch.cuda.is_available())
        if out['cuda_available']:
            out['gpu_count'] = int(torch.cuda.device_count())
            out['gpu_model'] = torch.cuda.get_device_name(0)
    except Exception as e:  # noqa: BLE001
        out['torch_error'] = f'{type(e).__name__}: {e}'
    for name in ('numpy', 'music21', 'tensorboard'):
        try:
            mod = __import__(name)
            out[name] = getattr(mod, '__version__', None)
        except Exception:  # noqa: BLE001
            out[name] = None
    return out


def tokenizer_fingerprint() -> dict:
    """REMITokenizer 指纹（不需要 torch/music21）。"""
    try:
        from chopinote_dataset.tokenizer import REMITokenizer
        tk = REMITokenizer()
        fp = dict(tk.vocab_fingerprint())
        fp['vocab_hash'] = tk.vocab_hash()
        return fp
    except Exception as e:  # noqa: BLE001
        return {'error': f'{type(e).__name__}: {e}'}


def bench_versions() -> dict:
    """chopinote_bench 版本三元组（纯 Python 模块，无重依赖）。"""
    try:
        from chopinote_bench import version as v
        return {
            'benchmark_version': v.BENCHMARK_VERSION,
            'metrics_version': v.METRICS_VERSION,
            'report_schema_version': v.REPORT_SCHEMA_VERSION,
            'seed_bars': v.SEED_BARS,
            'continuation_bars': v.CONTINUATION_BARS,
            'samples_per_seed': v.SAMPLES_PER_SEED,
        }
    except Exception as e:  # noqa: BLE001
        return {'error': f'{type(e).__name__}: {e}'}


def file_fingerprint(path: str | Path, *, hash_limit_bytes: int = 512 * 1024 * 1024) -> dict:
    """文件指纹。大文件只记 size/mtime（哈希数 GB 的 checkpoint 代价过高）。"""
    p = Path(path)
    info: dict[str, Any] = {'path': str(p), 'exists': p.is_file()}
    if not p.is_file():
        return info
    st = p.stat()
    info['size_bytes'] = st.st_size
    info['mtime_utc'] = datetime.fromtimestamp(
        st.st_mtime, timezone.utc).isoformat(timespec='seconds')
    if st.st_size <= hash_limit_bytes:
        info['sha256'] = sha256_file(p)
    else:
        info['sha256'] = None
        info['sha256_reason'] = f'file larger than {hash_limit_bytes} bytes'
    return info


def _lmdb_data_version() -> int | None:
    """读取 LMDB 数据版本号（纯 stdlib：直接解析常量，不 import lmdb/torch）。"""
    path = ROOT / 'chopinote_dataset' / 'lmdb_store.py'
    try:
        import re
        m = re.search(r'^VERSION\s*=\s*(\d+)', path.read_text(encoding='utf-8'),
                      flags=re.MULTILINE)
        return int(m.group(1)) if m else None
    except Exception:  # noqa: BLE001
        return None


def _preprocessing_version() -> dict[str, Any]:
    """预处理版本（token 文件目录命名 + tokenizer 指纹摘要）。"""
    tok = tokenizer_fingerprint()
    return {
        'name': 'tokens_v0.3.4',
        'tokenizer_vocab_hash': tok.get('vocab_hash') if isinstance(tok, dict) else None,
        'tokenizer_vocab_size': tok.get('vocab_size') if isinstance(tok, dict) else None,
        'tokenizer_grid_size': tok.get('grid_size') if isinstance(tok, dict) else None,
        'tokenizer_velocity_levels': tok.get('velocity_levels') if isinstance(tok, dict) else None,
    }


def _hash_external_refs(cfg: dict, limit_files: int = 200,
                        hash_limit_bytes: int = 64 * 1024 * 1024) -> list[dict]:
    """记录 split 列表引用的外部数据文件（仓库 ROOT 之外的绝对/相对路径）。

    列表文件本身已做内容哈希；若列表里的条目指向仓库外的数据目录（例如
    `/root/autodl-tmp/...`），仅哈希列表文本无法感知外部数据被替换。
    这里对存在的外部引用记录 size/sha256（超过上限时只记 size/mtime，并
    标注原因）。仅记录，不读取内容用于训练。
    """
    root_resolved = ROOT.resolve()
    refs: list[dict] = []
    seen: set[str] = set()
    for key in ('midi_train_list', 'musicxml_train_list', 'val_list',
                'eval_seed_list'):
        val = cfg.get(key)
        if not val:
            continue
        p = Path(val)
        if not p.is_absolute():
            p = ROOT / p
        if not p.is_file():
            continue
        try:
            lines = p.read_text(encoding='utf-8', errors='replace').splitlines()
        except Exception:  # noqa: BLE001
            continue
        for line in lines:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            ref = Path(line)
            if not ref.is_absolute():
                ref = ROOT / ref
            try:
                resolved = ref.resolve()
            except Exception:  # noqa: BLE001
                continue
            try:
                resolved.relative_to(root_resolved)
                continue  # 仓库内路径，不计为外部数据
            except ValueError:
                pass
            key_str = str(resolved)
            if key_str in seen:
                continue
            seen.add(key_str)
            fp = file_fingerprint(resolved, hash_limit_bytes=hash_limit_bytes)
            fp['source_list'] = key
            fp['declared'] = line
            refs.append(fp)
            if len(refs) >= limit_files:
                return refs
    return refs


def _lmdb_content_fingerprint(path: Path) -> dict[str, Any]:
    """对 LMDB 逻辑内容做哈希（不是只看目录元数据）。

    优先用 lmdb 库逐条读取 main DB 的 key/value 计算 sha256（只读、只扫
    实际存在的条目，不读 4GB 稀疏文件）；lmdb 不可用时退化为记录
    data.mdb 的 size/mtime 并明确标注 `content_sha256=None`，
    此时哈希包含 `stat_sha256`，仍能感知路径不变但内容替换（mtime/size
    变化），但同一 mtime 的不同内容无法区分 —— 因此 `authoritative=False`。
    """
    p = Path(path)
    out: dict[str, Any] = {
        'path': str(p),
        'exists': p.exists(),
        'is_dir': p.is_dir(),
    }
    if not p.exists():
        return out
    data_mdb = p / 'data.mdb' if p.is_dir() else p
    if data_mdb.is_file():
        st = data_mdb.stat()
        out['size_bytes'] = st.st_size
        out['mtime_ns'] = st.st_mtime_ns
    try:
        import lmdb
    except Exception as e:  # noqa: BLE001
        out['content_sha256'] = None
        out['content_hash_method'] = 'stat_fallback'
        out['content_hash_reason'] = f'lmdb 不可用: {type(e).__name__}: {e}'
        out['authoritative'] = False
        return out
    env = None
    try:
        env = lmdb.open(str(p), readonly=True, lock=False, readahead=False,
                        max_dbs=4)
        try:
            db = env.open_db(b'__main__')
        except Exception:  # noqa: BLE001
            db = None
        h = hashlib.sha256()
        count = 0
        total_bytes = 0
        with env.begin(db=db, buffers=True) as txn:
            cursor = txn.cursor()
            for k, v in cursor:
                kb = bytes(k)
                vb = bytes(v)
                h.update(len(kb).to_bytes(8, 'big'))
                h.update(kb)
                h.update(len(vb).to_bytes(8, 'big'))
                h.update(vb)
                count += 1
                total_bytes += len(kb) + len(vb)
        out['content_sha256'] = h.hexdigest()
        out['content_hash_method'] = 'lmdb_entries_sha256'
        out['entry_count'] = count
        out['content_bytes'] = total_bytes
        out['authoritative'] = True
    except Exception as e:  # noqa: BLE001
        out['content_sha256'] = None
        out['content_hash_method'] = 'stat_fallback'
        out['content_hash_reason'] = f'lmdb 读取失败: {type(e).__name__}: {e}'
        out['authoritative'] = False
    finally:
        if env is not None:
            try:
                env.close()
            except Exception:  # noqa: BLE001
                pass
    if out.get('content_sha256') is None and data_mdb.is_file():
        st = data_mdb.stat()
        out['stat_sha256'] = sha256_text(f'{st.st_size}:{st.st_mtime_ns}')
    return out


def dataset_fingerprint(cfg: dict) -> dict:
    """数据集指纹：split 列表内容 + LMDB 实际内容 + 外部数据引用 + 版本号。

    - 列表文件按内容 sha256（路径不变但内容变化 → 哈希变化）
    - LMDB 按逻辑条目内容哈希（lmdb 可用时）；替换同路径数据内容 →
      `files.lmdb.content_sha256` 变化 → 顶层 `hash` 变化
    - 列表条目指向仓库外的文件时记录其 sha256/size（`external_references`）
    - `dataset_version` / `preprocessing_version` / `schema_version` 分开记录
    """
    files: dict[str, Any] = {}
    missing: list[str] = []
    for key in ('midi_train_list', 'musicxml_train_list', 'val_list',
                'eval_seed_list'):
        val = cfg.get(key)
        if not val:
            continue
        p = Path(val)
        if not p.is_absolute():
            p = ROOT / p
        if p.is_file():
            files[key] = {
                'path': str(val),
                'sha256': sha256_file(p),
                'size_bytes': p.stat().st_size,
            }
        else:
            missing.append(str(val))
    lmdb = cfg.get('lmdb_path')
    if lmdb:
        p = Path(lmdb)
        if not p.is_absolute():
            p = ROOT / p
        files['lmdb'] = _lmdb_content_fingerprint(p)
        files['lmdb']['configured_path'] = str(lmdb)
        if not p.is_absolute() and not p.exists():
            missing.append(str(lmdb))
    external_refs = _hash_external_refs(cfg)
    data_dir = cfg.get('data_dir')
    data_dir_info: dict[str, Any] | None = None
    if data_dir:
        dp = Path(data_dir)
        if not dp.is_absolute():
            dp = ROOT / dp
        data_dir_info = {
            'path': str(data_dir),
            'exists': dp.exists(),
            'external': not str(dp.resolve()).startswith(str(ROOT.resolve()) + os.sep),
        }
        if not dp.exists():
            missing.append(str(data_dir))
    lmdb_version = _lmdb_data_version()
    preprocessing = _preprocessing_version()
    payload = json.dumps({
        'files': files,
        'external_references': external_refs,
        'missing': missing,
        'data_dir': data_dir_info,
        'use_lmdb': cfg.get('use_lmdb'),
        'dataset_version': lmdb_version,
        'preprocessing_version': preprocessing,
        'schema_version': DATA_SCHEMA_VERSION,
    }, sort_keys=True, ensure_ascii=False)
    return {
        'hash': sha256_text(payload),
        'files': files,
        'missing': missing,
        'external_references': external_refs,
        'data_dir': data_dir_info,
        'use_lmdb': cfg.get('use_lmdb'),
        'lmdb_path': cfg.get('lmdb_path'),
        'dataset_version': lmdb_version,
        'preprocessing_version': preprocessing,
        'schema_version': DATA_SCHEMA_VERSION,
        # 顶层版本便于阅读：三者分开，不混成一个数字
        'data_versions': {
            'dataset_version': lmdb_version,
            'preprocessing_version': preprocessing,
            'schema_version': DATA_SCHEMA_VERSION,
        },
    }


def snapshot_fingerprint(path: str | None) -> dict:
    """Benchmark seed 快照指纹；文件缺失时明确 unavailable（不伪造哈希）。"""
    if not path:
        return {'available': False, 'reason': 'snapshot_not_configured',
                'snapshot_path': None, 'snapshot_sha256': None}
    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    if not p.is_file():
        return {'available': False, 'reason': 'snapshot_missing',
                'snapshot_path': str(path), 'snapshot_sha256': None}
    try:
        snap = read_json(p)
        from chopinote_bench.seeds import validate_snapshot
        errs = validate_snapshot(snap)
    except Exception as e:  # noqa: BLE001
        return {'available': False, 'reason': f'snapshot_invalid: {e}',
                'snapshot_path': str(path), 'snapshot_sha256': None}
    if errs:
        return {'available': False, 'reason': 'snapshot_invalid: ' + '; '.join(errs[:5]),
                'snapshot_path': str(path), 'snapshot_sha256': None}
    return {
        'available': True,
        'snapshot_path': str(path),
        'snapshot_sha256': snap.get('snapshot_sha256'),
        'selection_salt': snap.get('selection_salt'),
        'n_seeds': snap.get('n'),
        'benchmark_version': snap.get('benchmark_version'),
    }


def _resolve_cfg_path(path_str: str | None) -> Path | None:
    if not path_str:
        return None
    p = Path(path_str)
    if not p.is_absolute():
        p = ROOT / p
    return p


def _corpus_fingerprint(path_str: str | None, *,
                        hash_limit_bytes: int = 64 * 1024 * 1024) -> dict[str, Any]:
    """参考语料 / 参考 manifest 的指纹（纯 stdlib；目录按文件内容哈希）。"""
    p = _resolve_cfg_path(path_str)
    out: dict[str, Any] = {
        'path': str(path_str) if path_str else None,
        'exists': False,
        'kind': None,
        'sha256': None,
        'n_files': 0,
    }
    if p is None:
        return out
    if p.is_file():
        fp = file_fingerprint(p, hash_limit_bytes=hash_limit_bytes)
        out.update({'exists': True, 'kind': 'file',
                    'sha256': fp.get('sha256'),
                    'size_bytes': fp.get('size_bytes')})
        return out
    if p.is_dir():
        out.update({'exists': True, 'kind': 'dir'})
        entries = []
        total = 0
        for f in sorted(x for x in p.rglob('*') if x.is_file()):
            st = f.stat()
            rel = str(f.relative_to(p))
            entry = {'rel': rel, 'size_bytes': st.st_size}
            if st.st_size <= hash_limit_bytes:
                entry['sha256'] = sha256_file(f)
            else:
                entry['sha256'] = None
                entry['sha256_reason'] = f'file larger than {hash_limit_bytes} bytes'
            entries.append(entry)
            total += 1
            if total >= 5000:
                out['truncated'] = True
                break
        out['n_files'] = len(entries)
        out['sha256'] = sha256_text(json.dumps(entries, sort_keys=True,
                                               ensure_ascii=False))
        out['method'] = 'sorted_file_manifest_sha256'
        out['entries_sha256'] = out['sha256']
        return out
    out['reason'] = 'missing'
    return out


def benchmark_dataset_fingerprint(data_cfg: dict | None) -> dict[str, Any]:
    """Benchmark 数据集版本/指纹/参考语料记录（v0.4.6）。

    - synthetic 模式：记录合成 seed 数量与种子，`is_synthetic=True`，
      `distribution_similarity_supported=False`（没有参考语料，不能宣称
      与真实分布相似）。
    - snapshot 模式：记录快照指纹；有参考 manifest/corpus 时记录其指纹。
    - `research_ready` 仅在 run_mode=research + snapshot 可用 + 有参考语料
      时为 True。
    """
    cfg = data_cfg or {}
    mode = cfg.get('benchmark_mode') or 'off'
    run_mode = cfg.get('run_mode') or 'development'
    bench = bench_versions()
    snap = snapshot_fingerprint(cfg.get('benchmark_snapshot'))
    ref_manifest = _corpus_fingerprint(cfg.get('benchmark_reference_manifest'))
    ref_corpus = _corpus_fingerprint(cfg.get('benchmark_reference_corpus'))
    ref_present = bool(ref_manifest.get('exists') or ref_corpus.get('exists'))
    is_synthetic = (mode == 'synthetic')
    fingerprint_payload = {
        'benchmark_version': bench.get('benchmark_version'),
        'mode': mode,
        'snapshot_sha256': snap.get('snapshot_sha256'),
        'reference_manifest_sha256': ref_manifest.get('sha256'),
        'reference_corpus_sha256': ref_corpus.get('sha256'),
        'synthetic_seeds': cfg.get('benchmark_synthetic_seeds') if is_synthetic else None,
        'synthetic_seed': cfg.get('benchmark_seed') if is_synthetic else None,
    }
    out = {
        'run_mode': run_mode,
        'mode': mode,
        'benchmark_version': bench.get('benchmark_version'),
        'fingerprint': sha256_text(json.dumps(fingerprint_payload, sort_keys=True,
                                              ensure_ascii=False)),
        'is_synthetic': is_synthetic,
        'snapshot': snap,
        'reference_manifest': ref_manifest,
        'reference_corpus': ref_corpus,
        'reference_present': ref_present,
        # 没有参考语料就不能声称与完整真实分布相似
        'distribution_similarity_supported': bool(
            mode == 'snapshot' and snap.get('available') and ref_present),
        'research_ready': bool(
            run_mode == 'research' and mode == 'snapshot'
            and snap.get('available') and ref_present),
    }
    if is_synthetic:
        out['note'] = ('synthetic benchmark 只用于开发/冒烟，不能作为正式研究证据，'
                       '也不支持「与真实数据分布相似」的结论')
    return out


# ── 实验 ID 与目录 ───────────────────────────────────────────


def make_experiment_id(suite: str, trial_id: str, seed: int,
                       runs_dir: str | Path = RUNS) -> str:
    """`<suite>__<trial>__seed<N>__<UTC 时间戳>`；重名自动加序号（保留历史）。"""
    runs_dir = Path(runs_dir)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    base = f'{suite}__{trial_id}__seed{seed}__{stamp}'
    exp_id = base
    n = 2
    while (runs_dir / exp_id).exists():
        exp_id = f'{base}-{n}'
        n += 1
    return exp_id


class ExperimentPaths:
    """一个实验目录内的全部路径（单一真值，避免各处拼错）。"""

    def __init__(self, run_dir: str | Path):
        self.run_dir = Path(run_dir)

    @property
    def config(self) -> Path:
        return self.run_dir / 'config.json'

    @property
    def manifest(self) -> Path:
        return self.run_dir / 'manifest.json'

    @property
    def status(self) -> Path:
        return self.run_dir / 'status.json'

    @property
    def environment(self) -> Path:
        return self.run_dir / 'environment.json'

    @property
    def effective_config(self) -> Path:
        return self.run_dir / 'effective_config.json'

    @property
    def train_metrics(self) -> Path:
        return self.run_dir / 'train_metrics.jsonl'

    @property
    def eval_metrics(self) -> Path:
        return self.run_dir / 'eval_metrics.jsonl'

    @property
    def eval_summary(self) -> Path:
        return self.run_dir / 'generated_scores' / 'eval_summary.json'

    @property
    def stdout_log(self) -> Path:
        return self.run_dir / 'stdout.log'

    @property
    def checkpoints(self) -> Path:
        return self.run_dir / 'checkpoints'

    @property
    def logs(self) -> Path:
        return self.run_dir / 'logs'

    @property
    def generated_scores(self) -> Path:
        return self.run_dir / 'generated_scores'

    @property
    def reward_log(self) -> Path:
        return self.generated_scores / 'reward_log.jsonl'

    @property
    def analysis(self) -> Path:
        return self.run_dir / 'analysis'

    @property
    def benchmark_dir(self) -> Path:
        return self.run_dir / 'benchmark'

    @property
    def benchmark_report_json(self) -> Path:
        return self.run_dir / 'benchmark_report.json'

    @property
    def benchmark_report_md(self) -> Path:
        return self.run_dir / 'benchmark_report.md'

    @property
    def benchmark_status(self) -> Path:
        return self.run_dir / 'benchmark_status.json'

    def ensure(self) -> None:
        for d in (self.run_dir, self.checkpoints, self.logs,
                  self.generated_scores, self.analysis, self.benchmark_dir):
            d.mkdir(parents=True, exist_ok=True)


# ── 状态机 ───────────────────────────────────────────────────


class StatusStore:
    """status.json 读写。每次迁移都落盘（原子写），带 history 与时间戳。"""

    def __init__(self, path: str | Path, experiment_id: str):
        self.path = Path(path)
        self.experiment_id = experiment_id
        if self.path.is_file():
            self.data = read_json(self.path)
        else:
            now = utcnow()
            self.data = {
                'experiment_id': experiment_id,
                'status': 'created',
                'created_at': now,
                'updated_at': now,
                'started_at': None,
                'ended_at': None,
                'exit_code': None,
                'failure_reason': None,
                'stage': None,
                'attempt': 0,
                'history': [{'status': 'created', 'at': now, 'note': None}],
                'stages': {},
            }

    @property
    def status(self) -> str:
        return self.data.get('status', 'created')

    def transition(self, new_status: str, *, note: str | None = None,
                   stage: str | None = None, **fields: Any) -> None:
        if new_status not in STATUSES:
            raise ValueError(f'非法状态 {new_status!r}；允许 {STATUSES}')
        now = utcnow()
        self.data['status'] = new_status
        self.data['updated_at'] = now
        if new_status == 'running' and not self.data.get('started_at'):
            self.data['started_at'] = now
        if new_status in TERMINAL_STATUSES:
            self.data['ended_at'] = now
        if stage is not None:
            self.data['stage'] = stage
        for k, v in fields.items():
            self.data[k] = v
        self.data.setdefault('history', []).append(
            {'status': new_status, 'at': now, 'note': note})
        self.save()

    def set_stage(self, name: str, **info: Any) -> None:
        stage = self.data.setdefault('stages', {}).setdefault(name, {})
        stage.update(info)
        stage['updated_at'] = utcnow()
        self.save()

    def save(self) -> None:
        atomic_write_json(self.path, self.data)


def status_of(run_dir: str | Path) -> str:
    """读 run 目录状态；status.json 缺失时按产物推断（绝不默认 completed）。"""
    p = Path(run_dir) / 'status.json'
    if p.is_file():
        try:
            st = read_json(p).get('status')
            if st in STATUSES:
                return st
        except Exception:  # noqa: BLE001
            pass
        return 'unknown'
    return 'unknown'


def list_runs(runs_dir: str | Path = RUNS) -> list[Path]:
    runs_dir = Path(runs_dir)
    if not runs_dir.is_dir():
        return []
    return sorted(p for p in runs_dir.iterdir() if p.is_dir())


def manifest_summary(run_dir: str | Path) -> dict:
    """读取 manifest 关键字段（缺失时返回空 dict，由调用方决定如何标记）。"""
    p = Path(run_dir) / 'manifest.json'
    if not p.is_file():
        return {}
    try:
        m = read_json(p)
        return m if isinstance(m, dict) else {}
    except Exception:  # noqa: BLE001
        return {}


def build_manifest(*, experiment_id: str, suite: str, trial: str, tier: str,
                   model_scale: str, random_seed: int,
                   repeat_seeds: list[int],
                   config: dict, command: list[str] | None = None,
                   checkpoint: str | None = None,
                   benchmark_cfg: dict | None = None) -> dict:
    """组装 manifest.json。

    所有 config 字段来自 `experiment_config.resolve_experiment` 的
    `effective`（真实生效值，不是 CLI 参数）。环境指纹中的 GPU/CUDA/torch
    在无 GPU 或未安装时显式记为 None，不伪造。
    """
    git = git_fingerprint()
    rt = runtime_fingerprint()
    bench = bench_versions()
    data_cfg = config.get('data', {}) if isinstance(config, dict) else {}
    ds = dataset_fingerprint(data_cfg)
    tok = tokenizer_fingerprint()
    snap = snapshot_fingerprint((benchmark_cfg or {}).get('benchmark_snapshot'))
    bench_cfg = dict(benchmark_cfg or data_cfg)
    bench_dataset = benchmark_dataset_fingerprint(bench_cfg)
    run_mode = bench_cfg.get('run_mode') or 'development'
    now = utcnow()
    return {
        'experiment_id': experiment_id,
        'suite': suite,
        'trial': trial,
        'tier': tier,
        'model_scale': model_scale,
        'random_seed': int(random_seed),
        'repeat_seeds': [int(s) for s in repeat_seeds],
        'start_time': now,
        'end_time': None,
        'status': 'created',
        'git': {
            'commit': git['commit'],
            'short': git['short'],
            'branch': git['branch'],
            'dirty': git['dirty'],
            'status_porcelain_sha256': git['status_porcelain_sha256'],
            'status_porcelain': git['status_porcelain'],
        },
        'environment': rt,
        'python_version': rt.get('python_version'),
        'pytorch_version': rt.get('torch'),
        'cuda_version': rt.get('cuda_version'),
        'gpu_model': rt.get('gpu_model'),
        'model_config': config.get('model', {}).get('effective', {}),
        'training_config': config.get('train', {}).get('effective', {}),
        'generation_config': {
            'override': config.get('gen', {}).get('override', {}),
            'temperatures': config.get('gen', {}).get('temperatures', []),
            'samples_per_seed': config.get('gen', {}).get('samples_per_seed'),
            'max_bars': config.get('gen', {}).get('max_bars'),
        },
        'config_sources': {
            'model': {
                'scale': config.get('model', {}).get('scale', {}),
                'baseline': config.get('model', {}).get('baseline', {}),
                'trial': config.get('model', {}).get('trial', {}),
            },
            'train': {
                'baseline': config.get('train', {}).get('baseline', {}),
                'trial': config.get('train', {}).get('trial', {}),
                'budget': config.get('train', {}).get('budget', {}),
            },
            'gen': {
                'baseline': config.get('gen', {}).get('baseline', {}),
                'trial': config.get('gen', {}).get('trial', {}),
            },
        },
        'dataset': ds,
        'dataset_manifest_hash': ds.get('hash'),
        'tokenizer': tok,
        'tokenizer_fingerprint': tok,
        'run_mode': run_mode,
        'formal_research': bool(bench_dataset.get('research_ready')),
        'benchmark': {
            **bench,
            'snapshot': snap,
        },
        'benchmark_dataset': bench_dataset,
        'benchmark_dataset_version': bench_dataset.get('benchmark_version'),
        'benchmark_dataset_fingerprint': bench_dataset.get('fingerprint'),
        'benchmark_dataset_is_synthetic': bench_dataset.get('is_synthetic'),
        'reference_corpus': {
            'manifest': bench_dataset.get('reference_manifest'),
            'corpus': bench_dataset.get('reference_corpus'),
        },
        'benchmark_version': bench.get('benchmark_version'),
        'metrics_version': bench.get('metrics_version'),
        'seed_snapshot_hash': snap.get('snapshot_sha256'),
        'seed_snapshot': snap,
        'checkpoint': checkpoint,
        'command': list(command) if command else None,
        'entry': config.get('entry'),
        'expect': config.get('expect', ''),
        'promote_to': config.get('promote_to'),
        'desc': config.get('desc', ''),
    }

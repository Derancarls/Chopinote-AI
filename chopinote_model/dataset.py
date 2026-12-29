"""Memory-efficient token sequence dataset。"""
import json
import logging
import random
from pathlib import Path
from typing import Optional

import torch
from torch.utils.data import Dataset, DataLoader
from .config import NO_SECTION_ID, NO_SECTION_TYPE_ID
from .func_conditions import (
    FUNC_NAME_TO_ID,
    build_func_ids,
    crop_channel,
)

logger = logging.getLogger(__name__)

# ── 声部计数：预计算 Position / Note_ON token ID 集合 ────────────
_VOICE_POSITION_IDS: set[int] = set()
_VOICE_NOTEON_IDS: set[int] = set()
_VOICE_INITIALIZED = False


def _init_voice_ids():
    global _VOICE_POSITION_IDS, _VOICE_NOTEON_IDS, _VOICE_INITIALIZED
    if _VOICE_INITIALIZED:
        return
    from chopinote_dataset.tokenizer import REMITokenizer
    tk = REMITokenizer(grid_size=32, velocity_levels=8)
    for token_str, token_id in tk._token_to_id.items():
        if token_str.startswith(REMITokenizer.POSITION):
            _VOICE_POSITION_IDS.add(token_id)
        elif token_str.startswith(REMITokenizer.NOTE_ON):
            _VOICE_NOTEON_IDS.add(token_id)
    _VOICE_INITIALIZED = True


# ── 时值饱和度（DurSat）：预计算 Position/Voice/Duration token ID ──
_DURSAT_POSITION_IDS: set[int] = set()
_DURSAT_POS_TO_VAL: dict[int, int] = {}    # Position token ID → position value (0-15)
_DURSAT_VOICE_TIDS: list[int] = []   # 由 _init_dursat_ids 按 MAX_VOICE_SLOTS 填充
_DURSAT_DUR_TID_TO_VAL: dict[int, int] = {}
_DURSAT_INITIALIZED = False


def _init_dursat_ids():
    global _DURSAT_POSITION_IDS, _DURSAT_POS_TO_VAL, _DURSAT_VOICE_TIDS, _DURSAT_DUR_TID_TO_VAL, _DURSAT_INITIALIZED
    if _DURSAT_INITIALIZED:
        return
    from chopinote_dataset.tokenizer import REMITokenizer
    tk = REMITokenizer(grid_size=32, velocity_levels=8)
    for i in range(tk.grid_size):
        tid = tk.encode_token(f'<Position {i}>')
        _DURSAT_POSITION_IDS.add(tid)
        _DURSAT_POS_TO_VAL[tid] = i
    _DURSAT_VOICE_TIDS.clear()
    _DURSAT_VOICE_TIDS.extend(
        tk.encode_token(f'<Voice {v}>') for v in range(len(tk.VOICE_NAMES)))
    for d in range(1, tk.grid_size + 1):
        _DURSAT_DUR_TID_TO_VAL[tk.encode_token(f'<Duration {d}>')] = d
    _DURSAT_INITIALIZED = True


def _compute_voice_counts(tokens: list[int]) -> list[int]:
    """实时计算每个 token 位置的声部计数（同 Position 下第几个 Note_ON）。"""
    _init_voice_ids()
    result = [0] * len(tokens)
    counter = 0
    for i, tid in enumerate(tokens):
        if tid in _VOICE_POSITION_IDS:
            counter = 0
        elif tid in _VOICE_NOTEON_IDS:
            result[i] = counter
            counter += 1
        else:
            result[i] = counter
    return result

def _compute_dur_sat_ids(tokens: list[int], bar_token_id: int = 4) -> list[int]:
    """按声部独立追踪 cum_dur, 在 Position/Voice 位置填 bucket (0-16)。

    Position 在 Voice 之前，向前查看本位置第一个 Voice 后再取 bucket，
    避免使用上一位置的声部状态。Voice token 也记录该声部自己的 bucket。
    """
    _init_dursat_ids()
    from chopinote_model.config import ModelConfig
    # Bucket ceiling comes from ModelConfig.dur_sat_buckets - 1, the SAME
    # source model._build_dur_sat_ids uses. Relying on
    # REMITokenizer().grid_size here was an implicit coupling: the two only
    # agreed by coincidence, and loading an older checkpoint (17 buckets)
    # against grid-32 data would index past the embedding.
    max_bucket = ModelConfig().dur_sat_buckets - 1
    result = [0] * len(tokens)
    n_slots = len(_DURSAT_VOICE_TIDS) or 1
    cum_dur = [0] * n_slots
    current_voice = 0
    for i, tid in enumerate(tokens):
        if tid in (0, 1):
            cum_dur = [0] * n_slots
            current_voice = 0
        elif tid == bar_token_id:
            cum_dur = [0] * n_slots
            current_voice = 0
        elif tid in _DURSAT_POSITION_IDS:
            position_voice = current_voice
            for lookahead in range(i + 1, len(tokens)):
                next_tid = tokens[lookahead]
                if next_tid in (0, 1):
                    break
                if (next_tid == bar_token_id
                        or next_tid in _DURSAT_POSITION_IDS):
                    break
                try:
                    position_voice = _DURSAT_VOICE_TIDS.index(next_tid)
                    break
                except ValueError:
                    continue
            result[i] = min(cum_dur[position_voice], max_bucket)
        else:
            for v, voice_tid in enumerate(_DURSAT_VOICE_TIDS):
                if tid == voice_tid:
                    current_voice = v
                    result[i] = min(cum_dur[v], max_bucket)
                    break
        # Duration token
        dur_val = _DURSAT_DUR_TID_TO_VAL.get(tid, 0)
        if dur_val > 0:
            cum_dur[current_voice] += dur_val
    return result


_CADENCE_NAME_TO_ID = {'PAC': 1, 'IAC': 2, 'HC': 3, 'DC': 4, 'PC': 5}

# ── 条件标注覆盖率正式校验（v0.4.6）─────────────────────────────
# 背景：`describe_condition_sources(n_probe=8)` 只探测前 8 个文件，是快速
# 诊断；前 8 个文件有标注、后续大量文件缺失时它仍显示 available>0。
# 训练启动的正式校验必须是**全量扫描**（或可复现分层抽样），按 split 与
# condition 分别统计覆盖率、缺失数量与缺失样本。
#
# 覆盖率 = 有标注记录的文件数 / 被探测的有效文件数（`valid_indices`）。
# 注意：标注存在但内容为 none 是合法的音乐内容（见 condition_quality_report
# 的 missing/unknown/none 区分），不算缺失。
CONDITION_COVERAGE_MIN_RATIO = 0.95   # 默认阈值：≥95% 有效文件有标注
CONDITION_MISSING_SAMPLE_LIMIT = 10   # 报告里最多列出多少个缺失样本
CONDITION_MODES = ('strict', 'sample')
_CONDITION_LOADERS = {
    'fig': '_load_fig_data',
    'cadence': '_load_cadence_data',
}
_CONDITION_LABELS = {'fig': 'Figuration', 'cadence': 'Cadence'}


def normalize_split_name(name: str | None) -> str:
    """把 split 文件名/标识归一化为 train / validation / test / other。

    例：``chopinote_sample200.train`` → ``train``；``val``/``valid`` →
    ``validation``；``test``/``eval`` → ``test``；无法识别时原样返回。
    """
    if not name:
        return 'train'
    low = str(name).lower()
    for ext in ('.txt', '.json', '.list'):
        if low.endswith(ext):
            low = low[: -len(ext)]
            break
    tokens = [t for t in low.replace('-', '_').replace('.', '_').split('_') if t]
    last = tokens[-1] if tokens else ''
    if last in ('train', 'training'):
        return 'train'
    if last in ('val', 'valid', 'validation', 'dev'):
        return 'validation'
    if last in ('test', 'eval', 'evaluation'):
        return 'test'
    return str(name)


def _condition_record_present(condition: str, data) -> bool:
    """标注记录是否可用（存在且结构可读）。不要求非零 —— none 是合法内容。"""
    if data is None:
        return False
    if condition == 'fig':
        return isinstance(data.get('bar_figs'), dict)
    return isinstance(data.get('cadences'), list)


def _condition_record_nonzero(condition: str, data) -> bool:
    if data is None:
        return False
    if condition == 'fig':
        figs = (data.get('bar_figs') or {})
        return any(int(f) > 0 for vf in figs.values()
                   for f in vf.values() if isinstance(f, (int, float)))
    return any(_CADENCE_NAME_TO_ID.get(c.get('type', ''), 0) > 0
               for c in (data.get('cadences') or []))


def _stratified_probe_indices(valid_indices: list[int], n_samples: int,
                               seed: int) -> list[int]:
    """可复现分层抽样：把 valid_indices 按位置等分为 k 个连续层，每层用
    `random.Random(seed)` 抽 1 个索引。覆盖整个列表范围（不会只看开头）。

    同一 (valid_indices, n_samples, seed) → 同一结果。
    """
    n = len(valid_indices)
    if n == 0:
        return []
    k = min(max(1, int(n_samples)), n)
    rng = random.Random(seed)
    out: list[int] = []
    for i in range(k):
        start = (i * n) // k
        end = ((i + 1) * n) // k
        if end <= start:
            continue
        out.append(valid_indices[rng.randrange(start, end)])
    return out


def _resolve_threshold(thresholds: dict | None, condition: str) -> dict:
    """合并默认阈值：支持整体 dict 或按 condition 覆盖。"""
    base = {'min_coverage_ratio': CONDITION_COVERAGE_MIN_RATIO}
    if not thresholds:
        return base
    sub = thresholds.get(condition)
    if isinstance(sub, dict):
        base.update(sub)
        return base
    base.update(thresholds)
    return base


def validate_condition_coverage(dataset, conditions=('fig', 'cadence'), *,
                                mode: str = 'strict', n_samples: int = 64,
                                seed: int = 0, split: str | None = None,
                                thresholds: dict | None = None,
                                strict: bool = True) -> dict:
    """正式的条件标注覆盖率校验（v0.4.6）。

    Args:
        dataset: ``TokenDataset`` 或兼容替身（需有 ``valid_indices``、
            ``use_lmdb``、``_load_fig_data`` / ``_load_cadence_data``、
            可选 ``file_ids`` / ``split_name``）。
        conditions: 要校验的 condition 名（``'fig'`` / ``'cadence'``）。
        mode: ``'strict'`` = 全量扫描 ``valid_indices``（不是只查前 8 个）；
            ``'sample'`` = 可复现分层抽样（``n_samples`` / ``seed`` 决定），
            记录 ``coverage_scope='sample'``，不能当作全量覆盖率。
        n_samples: sample 模式的抽样数量。
        seed: sample 模式的随机种子（可复现）。
        split: split 名（默认取 ``dataset.split_name`` 或 ``'train'``）。
        thresholds: 覆盖率阈值覆盖，如 ``{'min_coverage_ratio': 0.95}`` 或
            ``{'fig': {'min_coverage_ratio': 0.9}}``。
        strict: 不满足阈值时是否抛 ``RuntimeError``；False 时只返回
            ``passed=False`` 并记录原因。

    Returns:
        dict：``split, mode, coverage_scope, strategy, seed, n_total, n_probed,
        n_available, missing_count, missing_ratio, coverage_ratio,
        missing_samples, nonzero, nonzero_ratio, thresholds, passed,
        conditions: {name: {...per-condition...}}``。
    """
    if mode not in CONDITION_MODES:
        raise ValueError(f'mode 必须是 {CONDITION_MODES} 之一，实际 {mode!r}')
    split_name = normalize_split_name(
        split or getattr(dataset, 'split_name', None) or 'train')
    valid = list(getattr(dataset, 'valid_indices', []) or [])
    use_lmdb = bool(getattr(dataset, 'use_lmdb', False))
    source = 'lmdb' if use_lmdb else 'none'
    file_ids = getattr(dataset, 'file_ids', None)

    def _label(idx: int) -> str:
        try:
            if file_ids is not None and idx < len(file_ids):
                return str(file_ids[idx])
        except Exception:  # noqa: BLE001
            pass
        return f'index:{idx}'

    if mode == 'strict':
        probed = valid
        strategy = 'full_scan'
        scope = 'full'
    else:
        probed = _stratified_probe_indices(valid, n_samples, seed)
        strategy = 'stratified_contiguous'
        scope = 'sample'

    out_conditions: dict[str, dict] = {}
    for cond in conditions:
        if cond not in _CONDITION_LOADERS:
            raise ValueError(f'未知 condition {cond!r}；允许 {sorted(_CONDITION_LOADERS)}')
        th = _resolve_threshold(thresholds, cond)
        loader = getattr(dataset, _CONDITION_LOADERS[cond], None)
        n_total = len(valid)
        n_probed = len(probed)
        available = nonzero = 0
        missing_samples: list[str] = []
        missing_count = 0
        for idx in probed:
            try:
                data = loader(idx) if loader is not None else None
            except Exception:  # noqa: BLE001
                data = None
            if not _condition_record_present(cond, data):
                missing_count += 1
                if len(missing_samples) < CONDITION_MISSING_SAMPLE_LIMIT:
                    missing_samples.append(_label(idx))
                continue
            available += 1
            if _condition_record_nonzero(cond, data):
                nonzero += 1
        missing_ratio = (missing_count / n_probed) if n_probed else 1.0
        coverage_ratio = (available / n_probed) if n_probed else 0.0
        nonzero_ratio = (nonzero / n_probed) if n_probed else 0.0
        if not use_lmdb:
            passed = False
            reason = ('数据源不可用（use_lmdb=False）：标注管线只写 LMDB，'
                      '没有任何可用标注')
        elif n_probed == 0:
            passed = False
            reason = '没有可探测的有效文件（valid_indices 为空）'
        else:
            passed = coverage_ratio >= float(th['min_coverage_ratio'])
            reason = None if passed else (
                f'覆盖率 {coverage_ratio:.4f} < 阈值 '
                f'{float(th["min_coverage_ratio"])}'
                f'（缺失 {missing_count}/{n_probed}）')
        out_conditions[cond] = {
            'source': source,
            'split': split_name,
            'mode': mode,
            'n_total': n_total,
            'n_probed': n_probed,
            'available': available,
            'missing_count': missing_count,
            'missing_ratio': round(missing_ratio, 6),
            'coverage_ratio': round(coverage_ratio, 6),
            'nonzero': nonzero,
            'nonzero_ratio': round(nonzero_ratio, 6),
            'missing_samples': missing_samples,
            'thresholds': th,
            'passed': passed,
            'reason': reason,
        }

    passed_all = all(c['passed'] for c in out_conditions.values())
    overall = {
        'split': split_name,
        'mode': mode,
        'coverage_scope': scope,
        'strategy': strategy,
        'seed': seed if mode == 'sample' else None,
        'n_total': len(valid),
        'n_probed': len(probed),
        'missing_count': sum(c['missing_count'] for c in out_conditions.values()),
        'missing_ratio': round(
            (sum(c['missing_count'] for c in out_conditions.values())
             / (len(probed) * len(out_conditions))) if probed and out_conditions else 1.0,
            6),
        'thresholds': {c: out_conditions[c]['thresholds'] for c in out_conditions},
        'passed': passed_all,
        'conditions': out_conditions,
    }
    if strict and not passed_all:
        parts = []
        for cond, c in out_conditions.items():
            if c['passed']:
                continue
            parts.append(
                f'{_CONDITION_LABELS[cond]}({cond}) split={split_name} '
                f'missing={c["missing_count"]}/{c["n_probed"]} '
                f'({c["missing_ratio"]:.2%}) 样本={c["missing_samples"]} '
                f'原因={c["reason"]}')
        raise RuntimeError(
            f'条件标注覆盖率校验失败（mode={mode}）:\n  - ' + '\n  - '.join(parts))
    return overall


def validate_dataset_splits(split_datasets: dict, model_config, *,
                            mode: str = 'strict',
                            n_samples: int = 64, seed: int = 0,
                            thresholds: dict | None = None,
                            strict: bool = True) -> dict:
    """按 split（train / validation / test）校验已启用的条件覆盖率。

    只校验 ``model_config.use_figuration`` / ``model_config.use_cadence``
    启用的 condition；未启用的一律跳过（不因无关条件阻断训练）。

    Args:
        split_datasets: ``{split_name: dataset}``，如
            ``{'train': train_ds, 'validation': val_ds}``。也接受
            ``{'train': train_ds}`` 或单个 dataset（自动包装为
            ``{dataset.split_name or 'train': dataset}``）。
        model_config: ``ModelConfig``（读 ``use_figuration`` / ``use_cadence``）。
        mode / n_samples / seed / thresholds / strict: 同
            ``validate_condition_coverage``。

    Returns:
        ``{'mode', 'enabled_conditions', 'splits': {split: result},
        'passed': bool}``。strict=True 且任一 split/条件不达标 → RuntimeError。
    """
    if hasattr(split_datasets, 'valid_indices'):
        split_datasets = {
            getattr(split_datasets, 'split_name', None) or 'train': split_datasets
        }
    if not isinstance(split_datasets, dict) or not split_datasets:
        raise ValueError('split_datasets 必须是非空的 {split: dataset} 映射')
    conditions = []
    if bool(getattr(model_config, 'use_figuration', False)):
        conditions.append('fig')
    if bool(getattr(model_config, 'use_cadence', False)):
        conditions.append('cadence')
    if not conditions:
        return {'mode': mode, 'enabled_conditions': [], 'splits': {},
                'passed': True}

    per_split: dict[str, dict] = {}
    for split_name, dataset in split_datasets.items():
        per_split[split_name] = validate_condition_coverage(
            dataset, conditions=conditions, mode=mode, n_samples=n_samples,
            seed=seed, split=split_name, thresholds=thresholds, strict=False)
    failed = {s: r for s, r in per_split.items() if not r['passed']}
    if strict and failed:
        parts = []
        for split_name, r in failed.items():
            for cond in conditions:
                c = r['conditions'][cond]
                if c['passed']:
                    continue
                parts.append(
                    f'{_CONDITION_LABELS[cond]}({cond}) split={split_name} '
                    f'missing={c["missing_count"]}/{c["n_probed"]} '
                    f'({c["missing_ratio"]:.2%}) 样本={c["missing_samples"]} '
                    f'原因={c["reason"]}')
        raise RuntimeError(
            f'条件标注覆盖率校验失败（mode={mode}，enabled={conditions}）:\n  - '
            + '\n  - '.join(parts))
    return {'mode': mode, 'enabled_conditions': conditions,
            'splits': per_split, 'passed': not failed}

# ── 数据质量统计（v0.4.4-fix13）────────────────────────────────
# 训练启动时报告 fig / cadence 侧信道的真实分布。关键是把四种「0」区分开：
#   missing  —— 该文件根本没有标注（数据源缺失 / 标注未跑）
#   unknown  —— 标注存在但类型名不在映射表里（标注质量问题）
#   none     —— 标注存在且明确写着 none（真实的音乐内容）
#   default  —— 人为填充的默认值（当前实现里不存在，保留字段以便将来区分）
# 这四者在侧信道数值上都是 0，不统计就永远分不清。
_FIG_NAMES = ['none', 'block', 'alberti', 'arpeggio', 'stride',
              'octave_tremolo', 'walking_bass', 'countermelody', 'pedal',
              'waltz', 'broken_octave', 'tremolo']
_CAD_NAMES = ['none'] + list(_CADENCE_NAME_TO_ID)


def _class_histogram(counts: dict[int, int], names: list[str]) -> dict:
    """把 id 计数转成 ``{名称: 次数}``，值域外的归入 ``out_of_range``。"""
    out = {n: int(counts.get(i, 0)) for i, n in enumerate(names)}
    extra = sum(v for k, v in counts.items() if k >= len(names) or k < 0)
    if extra:
        out['out_of_range'] = int(extra)
    return out


def condition_quality_report(dataset, n_samples: int = 64,
                             seed: int = 0) -> dict:
    """抽样统计 fig / cadence 侧信道的分布（**快速诊断**，不是覆盖率证明）。

    ⚠️ 这是随机抽样诊断（默认 64 个样本），只用于看类别分布与
    missing/unknown/none 区分；它**不保证覆盖全量文件**。正式覆盖率校验
    请用模块级 ``validate_condition_coverage(..., mode='strict')`` 或
    ``validate_dataset_splits(splits, model_config, mode='strict')``。

    Args:
        dataset: ``TokenDataset`` 实例。
        n_samples: 抽样条数（走真实 ``__getitem__``，含裁剪与展开）。
        seed: 抽样随机种子，保证报告可复现。

    Returns:
        ``{'use_lmdb', 'n_sampled', 'fig': {...}, 'cadence': {...}}``。
        每个子项含 ``nonzero_rate`` / ``class_counts`` / ``missing_files`` /
        ``unknown_types`` / ``source``，可区分真实标注、未知类别、缺失标注。
    """
    import random as _random
    rng = _random.Random(seed)
    n = len(dataset)
    if n == 0:
        return {'use_lmdb': getattr(dataset, 'use_lmdb', None),
                'n_sampled': 0, 'fig': {}, 'cadence': {}}

    take = min(n_samples, n)
    # 不放回抽样：重复抽同一文件对分布统计没有信息量，且会让
    # missing_files 计数失真。
    indices = rng.sample(range(n), take)

    fig_counts: dict[int, int] = {}
    cad_counts: dict[int, int] = {}
    fig_tokens = 0
    cad_tokens = 0
    fig_missing = 0
    cad_missing = 0
    fig_unknown = 0
    cad_unknown = 0

    for i in indices:
        file_idx = dataset.valid_indices[i % len(dataset.valid_indices)]
        # 标注缺失与 unknown 计数（读原始标注，不经侧信道展开）
        raw_fig = dataset._load_fig_data(file_idx)
        raw_cad = dataset._load_cadence_data(file_idx)
        if raw_fig is None:
            fig_missing += 1
        else:
            for vf in (raw_fig.get('bar_figs') or {}).values():
                for f in vf.values():
                    try:
                        fi = int(f)
                    except (TypeError, ValueError):
                        fig_unknown += 1
                        continue
                    if not 0 <= fi < len(_FIG_NAMES):
                        fig_unknown += 1
        if raw_cad is None:
            cad_missing += 1
        else:
            for c in (raw_cad.get('cadences') or []):
                name = c.get('type', '')
                if _CADENCE_NAME_TO_ID.get(name, 0) == 0 and name not in ('', 'none'):
                    cad_unknown += 1

        try:
            sample = dataset[i]
        except Exception:  # noqa: BLE001
            continue
        f_ids = sample.get('fig_ids')
        c_ids = sample.get('cadence_ids')
        if f_ids is not None:
            fig_tokens += int(f_ids.numel())
            for v in f_ids.flatten().tolist():
                fig_counts[int(v)] = fig_counts.get(int(v), 0) + 1
        if c_ids is not None:
            cad_tokens += int(c_ids.numel())
            for v in c_ids.flatten().tolist():
                cad_counts[int(v)] = cad_counts.get(int(v), 0) + 1

    def _rate(counts: dict[int, int], total: int) -> float:
        if total == 0:
            return 0.0
        return sum(v for k, v in counts.items() if k > 0) / total

    return {
        'use_lmdb': getattr(dataset, 'use_lmdb', None),
        'n_sampled': take,
        'fig': {
            'source': 'lmdb' if getattr(dataset, 'use_lmdb', False) else 'none',
            'nonzero_rate': round(_rate(fig_counts, fig_tokens), 4),
            'class_counts': _class_histogram(fig_counts, _FIG_NAMES),
            'missing_files': fig_missing,
            'unknown_types': fig_unknown,
            'tokens': fig_tokens,
        },
        'cadence': {
            'source': 'lmdb' if getattr(dataset, 'use_lmdb', False) else 'none',
            'nonzero_rate': round(_rate(cad_counts, cad_tokens), 4),
            'class_counts': _class_histogram(cad_counts, _CAD_NAMES),
            'missing_files': cad_missing,
            'unknown_types': cad_unknown,
            'tokens': cad_tokens,
        },
    }


# Functional-harmony labels → embedding ids. The table now lives in
# `func_conditions` (single source shared with the inference side); this alias
# keeps the historical import path working for external callers.
_FUNC_NAME_TO_ID = FUNC_NAME_TO_ID


def _compute_cadence_ids(tokens: list[int], cadence_data: Optional[dict],
                          bar_token_id: int = 4) -> list[int]:
    """v0.3.4: 计算 per-token cadence type (0=none, 1=PAC, 2=IAC, 3=HC, 4=DC, 5=PC)。

    从 LMDB cadence 标注构建, cadence type 填充整个 bar (从 BAR token 到下一个 BAR)。
    类 fig_ids — 侧信道注入，不走 token stream。

    v0.4.4-fix13: 未知类型（拼写错误 / 标注格式变更）不再静默落 0 ——
    0 与「真实无终止式」在数值上不可区分，静默 fallback 会把标注质量问题
    伪装成「这段没有终止式」。这里记 warning 并计数。
    """
    result = [0] * len(tokens)
    if cadence_data is None:
        return result

    cadences = cadence_data.get('cadences', [])
    if not cadences:
        return result

    bar_to_cadence: dict[int, int] = {}
    unknown: list[str] = []
    for c in cadences:
        name = c.get('type', '')
        cid = _CADENCE_NAME_TO_ID.get(name, 0)
        if cid == 0 and name not in ('', 'none'):
            unknown.append(f'bar={c.get("bar")}:{name!r}')
        bar_to_cadence[c['bar']] = cid
    if unknown:
        logger.warning(
            'cadence 标注有 %d 个未知类型（合法值 %s），已按 0(none) 处理: %s',
            len(unknown), sorted(_CADENCE_NAME_TO_ID), ', '.join(unknown[:5]))

    bar_idx = -1
    current_cadence = 0
    for i, tid in enumerate(tokens):
        if tid == bar_token_id:
            bar_idx += 1
            current_cadence = bar_to_cadence.get(bar_idx, 0)
        result[i] = current_cadence

    return result


def _compute_fig_ids(tokens: list[int], fig_data: Optional[dict],
                     bar_token_id: int = 4) -> list[int]:
    """v0.3.4: 计算 per-token fig type (0=none, 1-11=织体类型)。

    从 LMDB fig 标注 (bar_figs: {bar: {voice: type}}) 构建，
    在 Voice token 位置填该声部当前 bar 的 fig type，其余位置填 0。
    类 voice_count_ids — 侧信道注入，不走 token stream。
    """
    _init_dursat_ids()
    from chopinote_model.config import ModelConfig
    # Bucket ceiling comes from ModelConfig.dur_sat_buckets - 1, the SAME
    # source model._build_dur_sat_ids uses. Relying on
    # REMITokenizer().grid_size here was an implicit coupling: the two only
    # agreed by coincidence, and loading an older checkpoint (17 buckets)
    # against grid-32 data would index past the embedding.
    max_bucket = ModelConfig().dur_sat_buckets - 1
    # v0.4.4-fix13: fig id 上界与 fig_embedding 的行数同源（n_fig_types）。
    max_fig_id = ModelConfig().n_fig_types
    result = [0] * len(tokens)
    if fig_data is None:
        return result

    bar_figs = fig_data.get('bar_figs', {})
    if not bar_figs:
        return result

    # 预解析 bar→voice→fig_type
    # v0.4.4-fix13: 校验 type 值域。fig_embedding 只有 n_fig_types 行，
    # 标注里的越界值（如 99）原本直接写进侧信道，训练时索引越界。
    bar_voice_figs: dict[int, dict[int, int]] = {}
    out_of_range = 0
    for bar_str, vf in bar_figs.items():
        clean: dict[int, int] = {}
        for v, f in vf.items():
            try:
                fi = int(f)
            except (TypeError, ValueError):
                out_of_range += 1
                continue
            if 0 <= fi < max_fig_id:
                clean[int(v)] = fi
            else:
                out_of_range += 1
        bar_voice_figs[int(bar_str)] = clean
    if out_of_range:
        logger.warning(
            'fig 标注有 %d 个越界/非法 type（值域 0..%d），已按 0(none) 处理',
            out_of_range, max_fig_id - 1)

    bar_idx = -1
    current_voice = 0
    current_fig = 0  # 当前声部的 fig type

    for i, tid in enumerate(tokens):
        if tid == bar_token_id:
            bar_idx += 1
            current_fig = 0
            continue
        # Voice token: 更新 current_voice + 填入该声部 fig type
        for v, voice_tid in enumerate(_DURSAT_VOICE_TIDS):
            if tid == voice_tid:
                current_voice = v
                if bar_idx >= 0:
                    vf = bar_voice_figs.get(bar_idx, {})
                    current_fig = vf.get(current_voice, 0)
                else:
                    current_fig = 0
                result[i] = current_fig
                break
        else:
            # 非 Voice token: 用当前声部的 fig type（让 fig 信息传递到
            # 该声部的所有 Note/Dur/Vel token，类似 voice_embedding 的前向填充）
            result[i] = current_fig

    return result


def _compute_measure_ids(tokens: list[int], bar_token_id: int = 4,
                        max_measures: int = 256) -> list[int]:
    """Zero-based measure index per token; each sample starts independently at 0."""
    result = []
    measure_idx = -1
    for tid in tokens:
        if tid == bar_token_id:
            measure_idx += 1
        result.append(min(max(measure_idx, 0), max_measures))
    return result


def _ssf_from_func_id(func_id: int, ssf_dim: int = 12) -> list[float]:
    """Canonical tonic-anchored SSF template shared by training and inference.

    0=unknown, 1=T, 2=SD, 3=D, 4=SDom (minor subdominant).
    These are harmonic-plan conditions, not note histograms from the target bar.
    """
    templates = {
        0: [0.5] * 12,
        # Keep these templates numerically identical to
        # scripts/annotate_function.py::FUNCTION_TEMPLATES.
        1: [1.0, 0.0, 0.1, 0.0, 0.8, 0.0, 0.0, 0.8, 0.0, 0.1, 0.0, 0.0],
        2: [0.6, 0.0, 0.1, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.8, 0.0, 0.1],
        3: [0.1, 0.0, 0.8, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.1, 0.0, 0.7],
        4: [0.5, 0.0, 0.1, 0.0, 0.1, 1.0, 0.0, 0.0, 0.7, 0.1, 0.0, 0.0],
    }
    value = templates.get(int(func_id), templates[0])
    if ssf_dim == 12:
        return list(value)
    if ssf_dim < 12:
        return list(value[:ssf_dim])
    return list(value) + [0.5] * (ssf_dim - 12)


def _build_ssf_from_func_ids(func_ids: list[int], ssf_dim: int = 12) -> torch.Tensor:
    """Expand harmonic-function IDs into per-token SSF conditioning."""
    if not func_ids:
        return torch.empty((0, ssf_dim), dtype=torch.float)
    return torch.tensor(
        [_ssf_from_func_id(func_id, ssf_dim) for func_id in func_ids],
        dtype=torch.float,
    )


def _compute_measure_in_section(tokens: list[int],
                                  section_data: Optional[dict] = None,
                                  bar_token_id: int = 4,
                                  max_ms: int = 32) -> list[int]:
    """每个 token 在所在段落内的小节偏移（0=本节第一小节）。"""
    result = [0] * len(tokens)
    sec_positions = set(
        section_data.get('section_token_positions', [])
        if section_data is not None else []
    )
    ms_in_section = -1
    for i, tid in enumerate(tokens):
        if i in sec_positions:
            ms_in_section = -1
        if tid == bar_token_id:
            ms_in_section += 1
        result[i] = min(max(ms_in_section, 0), max_ms)
    return result


# ── Key token → key_id 映射（从 token 序列追踪调性，避免用 sec.json 的聚合值）──
_TONIC_TOKEN_MAP: Optional[dict[int, int]] = None

# 12 个主音 → ID (1-12, 0=未知)
_TONIC_NAME_TO_ID = {
    'C': 1, 'C#': 2, 'D': 3, 'D#': 4, 'E': 5,
    'F': 6, 'F#': 7, 'G': 8, 'G#': 9, 'A': 10, 'A#': 11, 'B': 12,
}


def _get_tonic_token_map() -> dict[int, int]:
    """预计算 token_id → tonic_id 映射 (v0.3.0: <Tonic X> tokens)。"""
    global _TONIC_TOKEN_MAP
    if _TONIC_TOKEN_MAP is not None:
        return _TONIC_TOKEN_MAP

    from chopinote_dataset.tokenizer import REMITokenizer
    tk = REMITokenizer(grid_size=32, velocity_levels=8)
    mapping = {}
    for token_str, token_id in tk._token_to_id.items():
        if token_str.startswith('<Tonic ') and token_str.endswith('>'):
            tonic_name = token_str[7:-1]
            tid = _TONIC_NAME_TO_ID.get(tonic_name)
            if tid is not None:
                mapping[token_id] = tid
    _TONIC_TOKEN_MAP = mapping
    return mapping


def _expand_section_arrays(section_data: dict, n_tokens: int,
                           start: int, T: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Build per-token section_ids / section_types for the crop window.

    Two producer schemas exist:
      * structure_annotator writes per-token `section_ids` / `section_types`.
      * annotate_sections_v2 writes only the compact form
        (`section_token_positions` + `section_attrs`), because it overwrites
        the same LMDB key.

    The compact form is expanded here: section i covers
    [section_token_positions[i], section_token_positions[i+1]). Without this,
    a v2-annotated file yields empty arrays and the length check below raises
    on every sample.
    """
    sec_ids_all = section_data.get('section_ids')
    sec_types_all = section_data.get('section_types')
    if sec_ids_all and sec_types_all:
        n_total = len(sec_ids_all)
        if n_total != n_tokens:
            raise ValueError(
                f'.sec.json section_ids 长度 ({n_total}) 与 token 序列 '
                f'({n_tokens}) 不匹配: 侧边文件可能已过期'
            )
        return (
            torch.tensor(sec_ids_all[start:start + T], dtype=torch.long),
            torch.tensor(sec_types_all[start:start + T], dtype=torch.long),
        )

    positions = section_data.get('section_token_positions') or []
    attrs = section_data.get('section_attrs') or []
    ids = torch.full((n_tokens,), NO_SECTION_ID, dtype=torch.long)
    types = torch.full((n_tokens,), NO_SECTION_TYPE_ID, dtype=torch.long)
    # section_token_positions are TOKEN offsets (bar starts, ascending).
    bounds = sorted(int(p) for p in positions)
    for i, pos in enumerate(bounds):
        end = bounds[i + 1] if i + 1 < len(bounds) else n_tokens
        if not (0 <= pos < n_tokens) or end <= pos:
            continue
        sec_type = int(attrs[i].get('type', NO_SECTION_TYPE_ID)) if i < len(attrs) else NO_SECTION_TYPE_ID
        # sec_id is 1-based to match structure_annotator; 0 means "no section".
        ids[pos:end] = i + 1
        types[pos:end] = sec_type
    return ids[start:start + T], types[start:start + T]


def _key_ids_from_tokens(tokens: list[int]) -> list[int]:
    """扫描 token 序列，返回 per-position tonic_id (v0.3.0: <Tonic X> tokens)。"""
    tonic_map = _get_tonic_token_map()
    result = [-1] * len(tokens)
    current = -1
    for i, tid in enumerate(tokens):
        kid = tonic_map.get(tid)
        if kid is not None:
            current = kid
        if current >= 0:
            result[i] = current
    return result


class TokenDataset(Dataset):
    """从 token JSON 文件中流式加载序列片段。

    每次 __getitem__ 随机选一个文件，随机裁剪出 max_seq_len 的片段。
    若存在对应的 .sec.json 文件，额外加载段落标注数据用于段落感知训练。

    LMDB 模式 (use_lmdb=True):
      用单个 LMDB 文件替代 480 万个 JSON 文件，消除目录 I/O 瓶颈。
      tokens 走 numpy→torch 快速路径，跳过 json.load 和 Python list 分配。
    """

    def __init__(self, split_file: str, data_dir: str = 'data/processed',
                 max_seq_len: int = 2048, use_lmdb: bool = False,
                 lmdb_path: str | None = None):
        """
        Args:
            split_file: train.txt / val.txt / test.txt 路径
            data_dir: 数据根目录（用于解析相对路径）
            max_seq_len: 每个样本的最大 token 数
            use_lmdb: 启用 LMDB 模式
            lmdb_path: LMDB 路径 (默认: {data_dir}/lmdb/chopinote_v0.3.4.lmdb)
        """
        self.max_seq_len = max_seq_len
        self.data_dir = Path(data_dir)
        self.use_lmdb = use_lmdb

        # 读取文件列表
        with open(split_file, 'r', encoding='utf-8') as f:
            self.file_paths = [line.strip() for line in f if line.strip()]

        if not self.file_paths:
            raise ValueError(f'文件列表为空: {split_file}')

        # split 标识（train / validation / test ...），供覆盖率校验按 split 报告
        self.split_name = normalize_split_name(Path(split_file).stem)

        # ── LMDB 模式 ──
        if use_lmdb:
            from chopinote_dataset.lmdb_store import LMDBStore
            if lmdb_path is None:
                lmdb_path = str(self.data_dir / 'lmdb' / 'chopinote_v0.3.4.lmdb')
            self.lmdb = LMDBStore.open(lmdb_path, readonly=True)
            # v0.4.5-fix6: 记下 LMDB 路径 —— 供 SSF 磁盘缓存定位
            # (`<lmdb_dir>/ssf_cache/`，由 scripts/precompute_ssf.py 写入)。
            self._lmdb_path = str(lmdb_path)
            self._current_file_id = None

            # file_ids 来自路径 basename 去后缀
            self.file_ids = [Path(fp).stem for fp in self.file_paths]

            # 长度直接查 LMDB (8 bytes per lookup, 无 300MB 内存峰值)
            # W4.13: `get_length` 缺失 key 时抛 FileNotFoundError（旧的 0
            # 返回值会把「键缺失/版本不对」伪装成空文件）。这里显式收集缺失
            # 项并给出可诊断的错误，而不是让整批加载炸在一个莫名的 traceback。
            _missing_len: list[str] = []
            self.file_lengths = []
            for _fid in self.file_ids:
                try:
                    self.file_lengths.append(self.lmdb.get_length(_fid))
                except FileNotFoundError:
                    self.file_lengths.append(0)
                    _missing_len.append(_fid)
            if _missing_len:
                raise ValueError(
                    f'LMDB 缺少 len 键的条目 {len(_missing_len)} 个'
                    f'（如 {_missing_len[:5]}）；'
                    f'检查 LMDB 数据版本与 file_id 是否匹配')

            self.valid_indices = [
                i for i, l in enumerate(self.file_lengths)
                if l > self.max_seq_len + 1
            ]
            if not self.valid_indices:
                self.valid_indices = [
                    i for i, l in enumerate(self.file_lengths) if l > 0
                ]
            if not self.valid_indices:
                raise ValueError('没有可用的训练文件')

            # 小缓存仅存解码后的 sidecar dicts (tokens 用快速路径，不缓存)
            # 无 SSF 缓存: SSF 侧信道由 func_bar_ids 派生 (见 __getitem__),
            # 不再从 .ssf.json / LMDB ssf 键读取。
            from collections import OrderedDict
            self._cache_sec: OrderedDict[int, dict] = OrderedDict()
            self._cache_func: OrderedDict[int, dict] = OrderedDict()
            self._cache_fig: OrderedDict[int, dict] = OrderedDict()
            self._cache_cadence: OrderedDict[int, dict] = OrderedDict()
            self._cache_max = 128
            return  # LMDB 模式初始化完成

        # ── 文件模式 (原有逻辑) ──
        # 加载 token 长度索引（由预处理生成的 token_lengths.json）
        index_path = self.data_dir / 'token_lengths.json'
        meta_dir = self.data_dir / 'metadata_v0.3.4'
        if index_path.exists():
            import gc
            with open(index_path, 'r') as fh:
                length_index = json.load(fh)
            self.file_lengths = [
                length_index.get(Path(fp).stem, 0)
                for fp in self.file_paths
            ]
            del length_index
            gc.collect()  # 释放 ~300MB dict，避免 DataLoader fork 时 COW 复制
            # 对 length=0 的文件回退到 metadata（验证集文件可能不在索引中）
            for i, (fp, length) in enumerate(zip(self.file_paths, self.file_lengths)):
                if length == 0:
                    try:
                        path = self._resolve_path(fp)
                        if path.exists():
                            meta_path = meta_dir / (path.stem + '.meta.json')
                            if meta_path.exists():
                                with open(meta_path, 'r') as f:
                                    meta = json.load(f)
                                self.file_lengths[i] = meta['num_tokens']
                    except Exception:
                        pass
        else:
            # 回退：逐文件读取 meta
            self.file_lengths: list[int] = []
            for fp in self.file_paths:
                try:
                    path = self._resolve_path(fp)
                    if path.exists():
                        meta_path = meta_dir / (path.stem + '.meta.json')
                        if meta_path.exists():
                            with open(meta_path, 'r') as f:
                                meta = json.load(f)
                            self.file_lengths.append(meta['num_tokens'])
                        else:
                            from chopinote_dataset.tokenizer import read_token_file
                            data = read_token_file(str(path))
                            self.file_lengths.append(len(data))
                    else:
                        self.file_lengths.append(0)
                except Exception:
                    self.file_lengths.append(0)

        self.valid_indices = [
            i for i, l in enumerate(self.file_lengths)
            if l > self.max_seq_len + 1  # 至少能取一个片段 (+1 for label shift)
        ]

        if not self.valid_indices:
            # 退而求其次：任何有内容的文件都能用
            self.valid_indices = [
                i for i, l in enumerate(self.file_lengths) if l > 0
            ]
            if not self.valid_indices:
                raise ValueError('没有可用的训练文件')

        # LRU 缓存最近加载的文件
        from collections import OrderedDict
        self._cache: OrderedDict[int, list[int]] = OrderedDict()
        self._cache_max = 128

    def _resolve_path(self, file_path: str) -> Path:
        """将 split 文件中的路径解析为实际 token 文件路径。"""
        path = self.data_dir / 'tokens_v0.3.4' / Path(file_path).name
        if not path.exists():
            fallback = Path(file_path)
            if not fallback.is_absolute():
                fallback = self.data_dir / file_path
            path = fallback
        return path

    def __len__(self) -> int:
        return len(self.valid_indices)

    def _load_tokens(self, file_idx: int) -> list[int]:
        """加载文件 tokens（带 LRU 缓存）。LMDB 模式走 numpy→torch 路径。"""
        if self.use_lmdb:
            return self.lmdb.get_tokens(self.file_ids[file_idx])

        if file_idx in self._cache:
            return self._cache[file_idx]
        path = self._resolve_path(self.file_paths[file_idx])
        from chopinote_dataset.tokenizer import read_token_file
        data = read_token_file(str(path))
        self._cache[file_idx] = data
        self._cache.move_to_end(file_idx)
        if len(self._cache) > self._cache_max:
            self._cache.popitem(last=False)
        return data

    def _load_section_data(self, file_idx: int) -> Optional[dict]:
        """加载段落标注数据。返回 None 表示无标注。"""
        if self.use_lmdb:
            fid = self.file_ids[file_idx]
            if fid in self._cache_sec:
                return self._cache_sec[fid]
            data = self.lmdb.get_sec(fid)
            if data is not None:
                self._cache_sec[fid] = data
                self._cache_sec.move_to_end(fid)
                if len(self._cache_sec) > self._cache_max:
                    self._cache_sec.popitem(last=False)
            return data

        path = self._resolve_path(self.file_paths[file_idx])
        sec_path = path.with_suffix('.sec.json')
        if not sec_path.exists():
            return None
        try:
            with open(sec_path, 'r') as f:
                return json.load(f)
        except Exception:
            return None

    # _load_chord_data removed in v0.3.2 audit — chord tokens removed in v0.3.0

    def _load_func_data(self, file_idx: int) -> Optional[dict]:
        """加载功能和声标注 (v0.3.3-opt2)。"""
        if self.use_lmdb:
            fid = self.file_ids[file_idx]
            if fid in self._cache_func:
                return self._cache_func[fid]
            data = self.lmdb.get_func(fid)
            if data is not None:
                self._cache_func[fid] = data
                self._cache_func.move_to_end(fid)
                if len(self._cache_func) > self._cache_max:
                    self._cache_func.popitem(last=False)
            return data

        path = self._resolve_path(self.file_paths[file_idx])
        func_path = path.with_suffix('.func.json')
        if not func_path.exists():
            return None
        try:
            with open(func_path, 'r') as f:
                return json.load(f)
        except Exception:
            return None

    def _load_fig_data(self, file_idx: int) -> Optional[dict]:
        """加载织体标注 (v0.3.4)。per-voice per-bar fig type。

        v0.4.4-fix13: 非 LMDB 模式**没有** fig 标注来源 —— 标注管线
        (`generate_fig.py`) 只写 LMDB，不产生 sidecar 文件。这里显式返回
        None 并由 `describe_condition_sources()` 在训练启动时报告，避免
        「开启 use_figuration 却静默用全零训练」。
        """
        if not self.use_lmdb:
            return None
        fid = self.file_ids[file_idx]
        if fid in self._cache_fig:
            return self._cache_fig[fid]
        data = self.lmdb.get_fig(fid)
        if data is not None:
            self._cache_fig[fid] = data
            self._cache_fig.move_to_end(fid)
            if len(self._cache_fig) > self._cache_max:
                self._cache_fig.popitem(last=False)
        return data

    def _load_cadence_data(self, file_idx: int) -> Optional[dict]:
        """加载终止式标注 (v0.3.4)。per-bar cadence type。

        v0.4.4-fix13: 同 `_load_fig_data` —— 非 LMDB 模式无 cadence 来源。
        """
        if not self.use_lmdb:
            return None
        fid = self.file_ids[file_idx]
        if fid in self._cache_cadence:
            return self._cache_cadence[fid]
        data = self.lmdb.get_cadence(fid)
        if data is not None:
            self._cache_cadence[fid] = data
            self._cache_cadence.move_to_end(fid)
            if len(self._cache_cadence) > self._cache_max:
                self._cache_cadence.popitem(last=False)
        return data

    def describe_condition_sources(self, n_probe: int = 8) -> dict:
        """**快速抽样诊断** fig / cadence 标注的实际可用性（训练启动时调用）。

        ⚠️ 只探测 `valid_indices[:n_probe]`（默认前 8 个文件）—— 这是**快速诊断**，
        **不能**证明全量数据覆盖率：前 8 个文件有标注、后续大量文件缺失标注时
        本函数仍会报告 available>0。正式覆盖率校验请用模块级
        ``validate_condition_coverage(dataset, mode='strict')``（全量扫描）或
        ``validate_dataset_splits(splits, model_config, mode='strict')``。

        抽样 `n_probe` 个文件读取标注，报告数据源与命中率。用于区分
        「标注缺失」与「标注存在但内容全为 none」—— 两者在侧信道数值上
        都是 0，但前者是数据问题，后者是真实的音乐内容。

        Returns:
            ``{'use_lmdb': bool, 'fig': {...}, 'cadence': {...}}``，
            每个子项含 ``source`` / ``probed`` / ``available`` / ``nonzero``。
        """
        probe = self.valid_indices[:max(1, n_probe)]
        out: dict = {'use_lmdb': self.use_lmdb, 'n_files': len(self.valid_indices)}
        for key, loader in (('fig', self._load_fig_data),
                            ('cadence', self._load_cadence_data)):
            available = 0
            nonzero = 0
            for idx in probe:
                try:
                    data = loader(idx)
                except Exception:  # noqa: BLE001
                    data = None
                if data is None:
                    continue
                available += 1
                if key == 'fig':
                    figs = (data.get('bar_figs') or {})
                    has = any(int(f) > 0
                              for vf in figs.values() for f in vf.values())
                else:
                    has = any(_CADENCE_NAME_TO_ID.get(c.get('type', ''), 0) > 0
                              for c in (data.get('cadences') or []))
                nonzero += int(has)
            out[key] = {
                'source': 'lmdb' if self.use_lmdb else 'none',
                'probed': len(probe),
                'available': available,
                'nonzero': nonzero,
            }
        return out

    def _load_ssf_section_starts(self, file_idx: int) -> Optional[list[int]]:
        """读取**产出 func 标注的那份 SSF** 的 `section_start_bars`。

        `annotate_function.annotate_from_ssf` 的 `section_funcs[i]` 与
        `tonic_fields[i]` 下标对齐，而 `tonic_fields` 由
        `compute_ssf_from_tokens` 按它自己的 `section_start_bars` 切段产出。
        也就是说：**段落序号是 SSF 记录的属性，不是 sec 记录的属性**。

        而 `annotate_sections_v2` 在 func 标注**之后**还会覆写 `v6:<id>:sec`
        （它的输入是 cadence + 旧 ssf），所以用当前 sec 的 token offset 反推
        段落序号，可能与 func 标注产出时的切段不一致 → `section_funcs[i]`
        读到别的段落的标签。

        因此优先取 SSF 记录里的 `section_start_bars`（唯一权威），缺失时才
        退回「按 sec 的 token offset 重算」（与标注侧同算法）。
        """
        cache = getattr(self, '_cache_ssf_starts', None)
        if cache is None:
            from collections import OrderedDict
            cache = self._cache_ssf_starts = OrderedDict()

        if self.use_lmdb:
            fid = self.file_ids[file_idx]
            if fid in cache:
                cache.move_to_end(fid)
                return cache[fid]
            data = self.lmdb.get_ssf(fid)
        else:
            fid = file_idx
            if fid in cache:
                cache.move_to_end(fid)
                return cache[fid]
            path = self._resolve_path(self.file_paths[file_idx])
            ssf_path = path.with_suffix('.ssf.json')
            if not ssf_path.exists():
                data = None
            else:
                try:
                    with open(ssf_path, 'r') as f:
                        data = json.load(f)
                except Exception:
                    data = None

        starts = None
        if isinstance(data, dict):
            raw = data.get('section_start_bars')
            if raw:
                try:
                    starts = sorted({int(b) for b in raw})
                except (TypeError, ValueError):
                    starts = None

        cache[fid] = starts
        cache.move_to_end(fid)
        if len(cache) > self._cache_max:
            cache.popitem(last=False)
        return starts

    def _section_start_bars_for(self, tokens: list[int],
                                section_data: dict | None = None
                                ) -> list[int] | None:
        """取得段落起始小节号，供 TonicField 按段重置。

        ## 两条数据来源（顺序很重要）

        1. **`section_data`（LMDB 侧信道）—— 真实数据走这条**
           `annotate_sections_v2.py` 输出 `section_token_positions`（token
           offset）与 `section_bar_boundaries`，写进 LMDB 的 `v6:<id>:sec`。
           **它不修改 token 序列**，所以真实语料里根本没有 `<Section>` token。

        2. **扫 token 流里的 `<Section xxx>` —— 仅兜底**
           只有人为构造的序列（以及部分旧标注）才有这些 token。

        ## 为什么顺序不能反

        v0.4.2-fix21 只实现了第 2 条，而真实训练数据里没有 `<Section>`
        token，于是 `_section_start_bars_for` 对真实语料**永远返回 None**
        —— TonicField 退化成从全曲开头累计、永不重置。但推理侧
        `generate.py` 按 A1 的段落规划**会**重置。

        结果就是训练/推理的 SSF 语义不一致：模型训练时看到的是「永不重置
        的 TonicField」，生成时看到的是「按段重置的 TonicField」。

        Returns:
            升序且以 0 开头的 bar 索引列表；无段落信息时返回 None
            （退化为整曲一段）。
        """
        # ── 优先：LMDB 侧信道 ──
        if section_data:
            # 首选显式的 bar 边界（无需换算）
            bars = section_data.get('section_bar_boundaries')
            if bars:
                clean = sorted({max(0, int(b)) for b in bars})
                if clean:
                    return sorted({0} | set(clean))

            # 退化：把 token offset 换算成 bar index
            positions = section_data.get('section_token_positions')
            if positions:
                from chopinote_dataset.tokenizer import REMITokenizer
                bar_tid = REMITokenizer().bar_token_id
                wanted = {int(p) for p in positions}
                starts: list[int] = []
                bar = -1
                for i, tid in enumerate(tokens):
                    if tid == bar_tid:
                        bar += 1
                    if i in wanted:
                        starts.append(max(0, bar))
                if starts:
                    return sorted({0} | set(starts))

        # ── 兜底：扫 token 流里的 <Section> 标记 ──
        from chopinote_dataset.tokenizer import REMITokenizer
        tk = REMITokenizer()
        starts = []
        bar = -1
        bar_tid = tk.bar_token_id
        sec_prefix = tk.SECTION
        for tid in tokens:
            if tid == bar_tid:
                bar += 1
                continue
            try:
                name = tk.decode_token(tid)
            except Exception:  # noqa: BLE001
                continue
            if isinstance(name, str) and name.startswith(sec_prefix):
                starts.append(max(0, bar))
        if not starts:
            return None
        return sorted({0} | set(starts))

    def _ssf_cache_dir(self) -> Path | None:
        """SSF 磁盘缓存目录（`<data_dir>/ssf_cache`，由预计算脚本写入）。"""
        if getattr(self, '_ssf_disk_dir', None) is not None:
            return self._ssf_disk_dir
        candidates = []
        p = getattr(self, '_lmdb_path', None)
        if p:
            candidates.append(Path(p).parent / 'ssf_cache')
        candidates.append(self.data_dir / 'ssf_cache')
        for c in candidates:
            if c.is_dir():
                self._ssf_disk_dir = c
                return c
        self._ssf_disk_dir = None
        return None

    def _load_ssf_cache(self, tokens: list[int], section_data: dict | None,
                        grid: int, section_start_bars=(),
                        time_signature: str = '4/4'):
        """从磁盘缓存读取该曲子的 SSF；未命中/失效返回 None。

        v0.4.5-fix8: 校验升级为**内容级**。旧实现只比 shape
        （`arr.shape == (len(tokens), 36)`），但形状相同不代表内容对得上
        —— token 内容变化、section boundaries 变化、拍号或 grid 变化、
        SSF 算法更新，都会让「新 token 配旧 SSF」静默污染训练数据。

        现在只读 manifest，全部字段（含 token/section 摘要与算法版本）
        匹配才复用；否则返回 None 让调用方重新计算。
        """
        d = self._ssf_cache_dir()
        if d is None:
            return None
        # v0.4.5-fix7: 一次消费即失效。`_current_file_id` 由 `__getitem__`
        # 设置；若直接调用 `_build_ssf_causal`（推理脚本/测试），残留的
        # file_id 会让我们读到上一首曲子的缓存 —— 形状恰好相同就静默错配。
        fid = self._current_file_id
        self._current_file_id = None
        if not fid:
            return None
        from chopinote_model.ssf_cache import cache_valid
        from chopinote_model.ssf import SSF_ALGORITHM_VERSION

        ok, reason = cache_valid(
            d, fid, tokens, section_start_bars, time_signature,
            int(grid), int(SSF_ALGORITHM_VERSION))
        if not ok:
            logger.debug('SSF 缓存未命中 (%s): %s', fid, reason)
            return None
        f = d / f'{fid}.npy'
        try:
            import numpy as _np
            arr = _np.load(f)
            if arr.shape != (len(tokens), 36):
                return None
            return torch.from_numpy(arr.astype('float32'))
        except Exception:  # noqa: BLE001
            return None

    def _build_ssf_causal(self, tokens: list[int],
                          section_data: dict | None = None) -> torch.Tensor:
        """计算整个 token 序列的因果三粒度 SSF（带文件级缓存）。

        Returns:
            (len(tokens), 36) 的 float 张量。
        """
        from chopinote_model.ssf import compute_ssf_causal

        # v0.4.2-fix25: 有界 LRU。
        #
        # 原实现是普通 dict，每个唯一序列都留一份 (T, 36) 的 Tensor。
        # 训练时不断访问不同曲目，缓存会持续增长 —— 1.6M 文件 × 平均
        # 若干千 token × 36 float 会吃掉大量内存。
        #
        # 用 OrderedDict 做 LRU，容量上限默认 64（够覆盖一个 epoch 内
        # 的热点曲目，同时把内存界定住）。
        cache = getattr(self, '_ssf_causal_cache', None)
        if cache is None:
            from collections import OrderedDict
            cache = self._ssf_causal_cache = OrderedDict()
        # 缓存 key 必须覆盖**全部** token。
        #
        # 曾经只取头尾各 16 个 token 做 key，于是同一首曲子的两个不同
        # 段落、或开头结尾相同而中段不同的两首曲子，会命中同一缓存并返回
        # 错误的 SSF —— 实测两段长度相同、中间不同的序列确实碰撞。
        #
        # 用完整 tuple 的哈希：SSF 计算本身是 O(T·N)，多算一次哈希的相对
        # 开销可以忽略，而错误命中会静默污染训练数据。
        # key 必须同时覆盖 tokens 与段落边界：同一串 token 在不同段落
        # 划分下算出的 SSF 不同（TonicField 按段重置）。
        _sec_key = 0
        if section_data:
            _sec_key = hash((
                tuple(section_data.get('section_bar_boundaries') or ()),
                tuple(section_data.get('section_token_positions') or ()),
            ))
        key = (hash(tuple(tokens)), _sec_key)
        cached = cache.get(key)
        if cached is not None and cached.shape[0] == len(tokens):
            cache.move_to_end(key)      # LRU：命中即刷新
            return cached

        # v0.4.2-fix24: TokenDataset 没有 self.tokenizer 属性，
        # 之前用 getattr(..., None) 会静默退化成默认值（grid=32、
        # 拍号 4/4），拍号识别实际从未生效。这里显式创建。
        from chopinote_dataset.tokenizer import REMITokenizer
        tk = REMITokenizer()
        grid = tk.grid_size
        timesig = '4/4'
        ts_prefix = getattr(tk, 'TIMESIG', '<TimeSig')
        for tid in tokens[:64]:          # 拍号只在头部，扫前 64 个足够
            try:
                name = tk.decode_token(tid)
            except Exception:  # noqa: BLE001
                continue
            if isinstance(name, str) and name.startswith(ts_prefix):
                timesig = name[len(ts_prefix):].strip().rstrip('>').strip()
                break

        # v0.4.2-fix21: 必须传真实的段落边界。
        #
        # 之前固定传 None，而 None 在 compute_ssf_causal 内部被解释为 [0]
        # —— 整曲视为一段，TonicField 从曲子开头累积到当前光标、永不重置。
        # 于是第 5 小节转调后，TonicField 里仍混着前 4 小节旧调的音级，
        # 段落语义完全失效。
        # v0.4.5-fix6: 先查磁盘缓存（scripts/precompute_ssf.py 预计算）。
        # SSF 只依赖 token 序列与段落边界，同一首曲子在整个训练过程中不变，
        # 但旧实现每个 epoch 都要重算（缓存容量 64 < 数据集 150，必然反复
        # 失效）。磁盘缓存命中时是 O(1) 的 np.load。
        _loader = getattr(self, '_load_ssf_cache', None)
        # v0.4.5-fix8: 把段落边界与拍号一并传下去 —— 缓存 manifest 用它做
        # 内容级校验（段落/拍号变了 SSF 就不同，必须失效）。
        _disk = (_loader(tokens, section_data, grid,
                         self._section_start_bars_for(tokens, section_data),
                         timesig)
                 if _loader else None)
        if _disk is not None:
            cache[key] = _disk
            cache.move_to_end(key)
            # v0.4.5-fix7: 磁盘缓存命中分支也必须执行 LRU 裁剪 —— 预计算后
            # 命中率 100%，这里若不裁剪，_ssf_causal_cache 会无界增长
            # （150 首 ≈ 147 MB），下面的现场计算分支的 cap 永远轮不到。
            _cap = int(getattr(self, '_ssf_cache_capacity', 64))
            if _cap > 0:
                while len(cache) > _cap:
                    cache.popitem(last=False)
            return _disk

        rows = compute_ssf_causal(
            tokens,
            section_start_bars=self._section_start_bars_for(
                tokens, section_data),
            time_signature=timesig,
            grid_size=grid,
        )
        tensor = torch.tensor(rows, dtype=torch.float)
        cap = int(getattr(self, '_ssf_cache_capacity', 64))
        if cap > 0:
            cache[key] = tensor
            cache.move_to_end(key)
            while len(cache) > cap:
                cache.popitem(last=False)      # 淘汰最久未用的
        return tensor

    def __getitem__(self, idx: int) -> dict:
        file_idx = self.valid_indices[idx % len(self.valid_indices)]
        # v0.4.5-fix6: 供 SSF 磁盘缓存定位（_load_ssf_cache 用 file_id 找 .npy）
        self._current_file_id = (
            self.file_ids[file_idx] if self.use_lmdb else None)
        tokens = self._load_tokens(file_idx)

        if len(tokens) <= self.max_seq_len + 1:
            # 短序列直接取全部
            seq = torch.tensor(tokens, dtype=torch.long)
            start = 0
        else:
            # 随机裁剪
            start = random.randint(0, len(tokens) - self.max_seq_len - 1)
            seq = torch.tensor(tokens[start:start + self.max_seq_len + 1],
                               dtype=torch.long)

        input_ids = seq[:-1]
        labels = seq[1:]
        T = len(input_ids)
        measure_full = _compute_measure_ids(tokens)
        measure_slice = measure_full[start:start + T + 1][:-1] if start > 0 else measure_full[:T]
        # W3.4: crop 之后必须按**窗口内**第一个小节重新计数（0 基）。
        # `measure_embedding` 的语义是「曲内第几小节」；旧实现直接保留全曲
        # 绝对小节号，长曲后半段的 crop 会看到训练时极少出现的 id 区间
        # （而推理侧 `bar_ids` 从序列起点计数，两侧口径不一致）。
        if start > 0 and measure_slice:
            _base = measure_slice[0]
            measure_slice = [max(0, m - _base) for m in measure_slice]
        measure_ids = torch.tensor(measure_slice, dtype=torch.long)

        # ── 侧边文件预加载（声部/节内计算需要段落数据）─────
        section_data = self._load_section_data(file_idx)

        # ── 声部计数 ──────────────────────────────────────────
        voice_full = _compute_voice_counts(tokens)
        if start > 0:
            voice_slice = voice_full[start:start + T + 1][:-1]
        else:
            voice_slice = voice_full[:T]
        voice_count_ids = torch.tensor(voice_slice, dtype=torch.long)

        # ── 节内位置计数 ──────────────────────────────────────
        ms_full = _compute_measure_in_section(tokens, section_data)
        if start > 0:
            ms_slice = ms_full[start:start + T + 1][:-1]
        else:
            ms_slice = ms_full[:T]
        measure_in_section_ids = torch.tensor(ms_slice, dtype=torch.long)

        # ── 时值饱和度（DurSat） ──────────────────────────────
        ds_full = _compute_dur_sat_ids(tokens)
        if start > 0:
            ds_slice = ds_full[start:start + T + 1][:-1]
        else:
            ds_slice = ds_full[:T]
        dur_sat_ids = torch.tensor(ds_slice, dtype=torch.long)

        # attention mask: 1 表示有效 token
        attention_mask = torch.ones_like(input_ids)

        # ── 段落数据构建 ────────────────────────────────────────
        if section_data is not None:
            # 兼容两种 schema：structure_annotator 的 per-token 数组，
            # 以及 annotate_sections_v2 的紧凑形式。
            sec_ids, sec_types = _expand_section_arrays(
                section_data, len(tokens), start, T)

            # 扫描 token 序列获取每个位置的精确 key_id（取代 sec.json 的段落聚合值）
            key_ids = _key_ids_from_tokens(tokens)

            # 构建段落预测目标数组。
            #
            # W3.5: 目标覆盖**每一个 token**（按所属段落），不再只在
            # `<Section>` token 位置。旧实现只在 section_token_positions
            # 上打点 —— 一个 crop 通常只含 3~5 个监督点，而 65.9% 的曲子
            # 长于 max_seq_len，多数 crop 不含 `<Section>` 时
            # `has_sec_targets` 为假、段落损失整步被跳过（监督密度 0.083%）。
            # 段落头因此在绝大部分训练步上得不到梯度。
            sec_bars_target = torch.full((T,), -1, dtype=torch.long)
            sec_keys_target = torch.full((T,), -1, dtype=torch.long)
            sec_types_target = torch.full((T,), -1, dtype=torch.long)

            token_positions = section_data.get('section_token_positions', [])
            attrs_list = section_data.get('section_attrs', [])
            # 每个 token 的 key_id（按 token 位置），与按段落的 type/bars 组合
            for i, pos in enumerate(token_positions):
                if i >= len(attrs_list):
                    break
                attr = attrs_list[i]
                bars_val = attr.get('bars', -1)
                # 钳制 bars 到有效范围，避免 section_head 的 CE out-of-range 崩溃
                if bars_val > 128:
                    bars_val = 128
                _type_val = int(attr.get('type', -1))
                # 本段覆盖的 token 区间 [pos, next_pos)（最后一个段到序列末尾）
                _end = (token_positions[i + 1]
                        if i + 1 < len(token_positions) else len(tokens))
                _lo = max(0, int(pos) - start)
                _hi = min(T, int(_end) - start)
                if _hi <= _lo:
                    continue
                sec_bars_target[_lo:_hi] = bars_val
                sec_types_target[_lo:_hi] = _type_val
                for _p in range(int(pos), min(int(_end), len(key_ids))):
                    _local = _p - start
                    if 0 <= _local < T:
                        sec_keys_target[_local] = key_ids[_p]
        else:
            sec_ids = torch.full((T,), NO_SECTION_ID, dtype=torch.long)
            sec_types = torch.full((T,), NO_SECTION_TYPE_ID, dtype=torch.long)
            sec_bars_target = torch.full((T,), -1, dtype=torch.long)
            sec_keys_target = torch.full((T,), -1, dtype=torch.long)
            sec_types_target = torch.full((T,), -1, dtype=torch.long)

        # ── 和弦数据 — v0.3.0 已移除 Chord tokens, 不再需要 .chord.json ──

        # ── 功能化和声 three granularities (v0.3.3): 段落/小节/节拍 ──
        #
        # 展开逻辑与推理侧共用 `func_conditions.build_func_ids`，因此编码表、
        # 段落边界定义、缺省值与 token 对齐方式不可能再各自漂移。
        #
        # v0.4.4 之前的实现有两处与标注侧不同源：
        #   1. 段落序号用「section_token_positions 的出现次数」递增，而标注侧
        #      (`compute_ssf_from_tokens`) 是把 token offset 换算成 bar 号后
        #      去重并强制从 0 开始 —— 段落序号错位时 section_funcs[i] 会被
        #      读成别的段落的标签；
        #   2. 裁剪写了两份 (`start>0` 走 `[start:start+T+1][:-1]`，否则
        #      `[:T]`)，语义相同但容易各自跑偏。
        func_data = self._load_func_data(file_idx)
        func_full = build_func_ids(
            tokens,
            func_data,
            # 段落序号以**产出该 func 标注的 SSF 记录**为准（见
            # `_load_ssf_section_starts`）；缺失时才按 sec 的 token offset
            # 重算 —— 与标注侧 `compute_ssf_from_tokens` 同一算法。
            section_start_bars_override=self._load_ssf_section_starts(file_idx),
            section_token_positions=(
                (section_data or {}).get('section_token_positions')),
        )
        func_sec_ids = torch.tensor(
            crop_channel(func_full['func_sec_ids'], start, T), dtype=torch.long)
        func_bar_ids = torch.tensor(
            crop_channel(func_full['func_bar_ids'], start, T), dtype=torch.long)
        func_beat_ids = torch.tensor(
            crop_channel(func_full['func_beat_ids'], start, T), dtype=torch.long)

        # ── SSF conditioning: causal sliding field (v0.4.2-fix9~fix11) ────────
        #
        # 旧实现用 _build_ssf_from_func_ids(func_bar_full)：把 5 类功能标签
        # 查模板展开后平铺。它虽然不漏未来，但把 12 维连续场压成了 5 个固定
        # 向量，且只有 1 路（丢掉 Local/Beat 两种粒度）。
        #
        # v0.4.2-fix9 改为真正的因果滑动场：从 token 序列现场累积三粒度
        # （Tonic/Local/Beat × 12 = 36 维），位置 t 只依赖 x[0..t]。
        # 训练与推理调用同一个 compute_ssf_causal，保证口径一致。
        ssf_full = self._build_ssf_causal(tokens, section_data)
        if start > 0:
            ssf_fields = ssf_full[start:start + T + 1][:-1]
        else:
            ssf_fields = ssf_full[:T]

        # ── 织体 ID (v0.3.4): 从 LMDB fig 标注构建侧信道 ─────
        fig_data = self._load_fig_data(file_idx)
        fig_full = _compute_fig_ids(tokens, fig_data)
        if start > 0:
            fig_slice = fig_full[start:start + T + 1][:-1]
        else:
            fig_slice = fig_full[:T]
        fig_ids = torch.tensor(fig_slice, dtype=torch.long)

        # ── 终止式 ID (v0.3.4): 从 LMDB cadence 标注构建侧信道 ─
        cadence_data = self._load_cadence_data(file_idx)
        if cadence_data is not None:
            cadence_full = _compute_cadence_ids(tokens, cadence_data)
            if start > 0:
                cad_slice = cadence_full[start:start + T + 1][:-1]
            else:
                cad_slice = cadence_full[:T]
            cadence_ids = torch.tensor(cad_slice, dtype=torch.long)
        else:
            cadence_ids = torch.zeros(T, dtype=torch.long)

        result = {
            'input_ids': input_ids,
            'labels': labels,
            'attention_mask': attention_mask,
            'ssf_fields': ssf_fields,
            'measure_ids': measure_ids,
            'cadence_ids': cadence_ids,
            'voice_count_ids': voice_count_ids,
            'measure_in_section_ids': measure_in_section_ids,
            'dur_sat_ids': dur_sat_ids,
            'fig_ids': fig_ids,
            'section_ids': sec_ids,
            'section_types': sec_types,
            'sec_bars_target': sec_bars_target,
            'sec_keys_target': sec_keys_target,
            'sec_types_target': sec_types_target,
            'func_sec_ids': func_sec_ids,
            'func_bar_ids': func_bar_ids,
            'func_beat_ids': func_beat_ids,
        }
        return result


def _get_pad_value(key: str):
    """Padding value for side-channel fields in packed sequences."""
    if key == 'ssf_fields':
        return 0.5
    elif key in ('sec_bars_target', 'sec_keys_target', 'sec_types_target'):
        return -1
    return 0


def collate_fn_packed(batch: list[dict], max_seq_len: int = 4096,
                      pad_token_id: int = 0) -> dict:
    """v0.3.4: Sequence packing collate.

    将 batch 中所有短序列拼接成一个大序列，然后切成 max_seq_len 的 chunks
    作为新的 batch。每个 chunk 内的不同序列用 seq_ids 区分，实现
    block-diagonal causal attention（序列间不可互注意）。

    position_ids is deliberately NOT emitted: the model's position channel is
    the 0-15 grid position within a bar (model._build_position_ids), not the
    sequence index. Emitting arange(L) here produced a field nobody consumed.
    """
    if not batch:
        return {}

    max_len = max_seq_len

    # ── 1. Concatenate all sequences ──────────────────────────
    all_ids = []
    all_labels = []
    all_seq_ids = []
    side_channels = {}  # key -> list of tensors

    seq_idx = 0
    for sample in batch:
        ids = sample['input_ids']
        labs = sample['labels']
        L = len(ids)

        all_ids.append(ids)
        all_labels.append(labs)
        all_seq_ids.append(torch.full((L,), seq_idx, dtype=torch.long))
        seq_idx += 1

        side_keys = set().union(*(
            set(item) - {'input_ids', 'labels', 'attention_mask'}
            for item in batch
        ))
        for key in side_keys:
            if key not in side_channels:
                side_channels[key] = []
            value = sample.get(key)
            if value is None:
                template = next(item[key] for item in batch if key in item and item[key] is not None)
                value = torch.full(
                    (L,) + tuple(template.shape[1:]),
                    _get_pad_value(key),
                    dtype=template.dtype,
                )
            side_channels[key].append(value)

    long_ids = torch.cat(all_ids)
    long_labels = torch.cat(all_labels)
    long_seq_ids = torch.cat(all_seq_ids)
    total = len(long_ids)

    # ── 2. Split into chunks of max_seq_len ───────────────────
    num_chunks = (total + max_len - 1) // max_len
    chunks = []

    for c in range(num_chunks):
        start = c * max_len
        end = min(start + max_len, total)
        chunk_len = end - start

        ids_c = long_ids[start:end]
        labs_c = long_labels[start:end]
        seq_c = long_seq_ids[start:end]

        # Pad last chunk
        if chunk_len < max_len:
            p = max_len - chunk_len
            ids_c = torch.cat([ids_c, torch.full((p,), pad_token_id, dtype=torch.long)])
            labs_c = torch.cat([labs_c, torch.full((p,), -100, dtype=torch.long)])
            seq_c = torch.cat([seq_c, torch.full((p,), -1, dtype=torch.long)])

        # attention_mask: 1 for valid tokens, 0 for padding
        attn_mask = (seq_c >= 0).long()

        chunk = {
            'input_ids': ids_c[:max_len],
            'labels': labs_c[:max_len],
            'attention_mask': attn_mask[:max_len],
            'seq_ids': seq_c[:max_len],
        }

        # Pad and add side-channel fields
        for key, tensors in side_channels.items():
            cat_tensors = torch.cat(tensors)
            sc = cat_tensors[start:end]
            if chunk_len < max_len:
                pad_val = _get_pad_value(key)
                pad_shape = (max_len - chunk_len,) + sc.shape[1:]
                sc = torch.cat([sc, torch.full(pad_shape, pad_val, dtype=sc.dtype)])
            chunk[key] = sc[:max_len]

        chunks.append(chunk)

    # ── 3. Stack chunks into a batch ──────────────────────────
    return collate_fn(chunks)


def build_voice_position_ids(input_ids: torch.Tensor,
                             tokenizer=None,
                             seq_ids: torch.Tensor | None = None
                             ) -> tuple[torch.Tensor, torch.Tensor]:
    """CPU 侧向量化预计算 voice_ids / position_ids（v0.4.2-fix25）。

    ## 为什么需要它

    模型 forward 在 `voice_ids is None` 时会调用 `_build_voice_ids()` /
    `_build_position_ids()`，两者都是 Python 双层循环 + `input_ids[b, t].item()`：

    ```python
    for b in range(B):
        for t in range(T):
            tid = input_ids[b, t].item()      # GPU → CPU 同步
    ```

    训练时 `input_ids` 已在 GPU 上，于是 batch=8 × seq=4096 会触发约 3.3 万次
    同步，每次都要等 GPU 队列排空。对 1.21B 模型是明显的吞吐损失。

    ## 做法

    在 CPU 张量上一次性算出两个通道（dataset 侧本来就在 CPU），随 batch 一起
    送进模型；模型看到 `voice_ids is not None` 就跳过自建。

    核心是 `torch.where` 广播代替逐元素 `.item()`：
    - voice: 用 4 次 `input_ids == voice_tid[v]` 比较得到 mask，再按位置
      forward-fill（用 `cummax` 技巧，避免 Python 循环）
    - position: `Position` token 的 id 是连续区间，可以整体映射成数值后用
      `torch.where` + forward-fill

    Args:
        input_ids: (B, T) 的 CPU 长整型张量（也可以是 GPU，但那样没收益）
        tokenizer: REMITokenizer；None 时自建

    Returns:
        (voice_ids, position_ids)，均为 (B, T) 的 long 张量。

    Note:
        本函数在 CPU 上运行。若 `input_ids` 在 GPU，会先 `.cpu()` —— 那仍然
        只有一次同步，比逐元素同步好几个数量级。
    """
    from chopinote_dataset.tokenizer import REMITokenizer

    tk = tokenizer or REMITokenizer()
    if input_ids.device.type != 'cpu':
        input_ids = input_ids.detach().cpu()

    B, T = input_ids.shape
    device = input_ids.device

    # ── voice_ids ─────────────────────────────────────────────
    # 0 = structural，1..N = Voice 0..N-1（N = len(VOICE_NAMES)，v0.4.5 起为 8）
    voice_tids = torch.tensor(
        [tk.encode_token(f'<Voice {v}>') for v in range(len(tk.VOICE_NAMES))],
        dtype=torch.long)
    reset_tids = torch.tensor(
        [tk.bos_token_id, tk.pad_token_id, tk.bar_token_id], dtype=torch.long)

    # 每个位置是哪个 Voice（0 表示不是 Voice token）
    is_voice = (input_ids.unsqueeze(-1) == voice_tids)      # (B,T,N)
    voice_hit = is_voice.any(dim=-1)                        # (B,T)
    voice_val = is_voice.to(torch.long).argmax(dim=-1) + 1  # 1..N
    # 结构性 token 重置
    is_reset = (input_ids.unsqueeze(-1) == reset_tids).any(dim=-1)

    # forward-fill：把「当前值」沿时间轴保持，遇重置则归零。
    # 用累积技巧：把 [值 或 重置] 编码成一次 cummax 无法直接表达，
    # 这里用 Python 循环一次（在 CPU 上、无 .item()），代价远小于原实现。
    voice_ids = torch.zeros(B, T, dtype=torch.long, device=device)
    v_np = voice_ids.numpy()
    hit_np = voice_hit.numpy()
    val_np = voice_val.numpy()
    rst_np = is_reset.numpy()
    # v0.4.2-fix34: 按 seq_ids 边界重置，与 model._build_voice_ids 对齐。
    #
    # `collate_fn_packed` 把多条序列直接 torch.cat，**序列之间没有 BOS 分隔**，
    # 所以 packed chunk 里前一条序列的 Voice/Position 状态会延续到下一条
    # 开头。模型自建路径（model._build_voice_ids）**是**按 seq 边界重置的，
    # 而训练时无条件传预计算版本 → 训练与推理的 voice/position bias 输入
    # 不同。
    seq_np = None
    if seq_ids is not None:
        seq_np = seq_ids.detach().cpu().numpy() if seq_ids.device.type != 'cpu' else seq_ids.numpy()
    for b in range(B):
        cur = 0
        prev_seq = None
        for t in range(T):
            if seq_np is not None:
                sid = int(seq_np[b, t])
                if prev_seq is not None and sid != prev_seq:
                    cur = 0          # 跨序列边界 → 重置
                prev_seq = sid
            if rst_np[b, t]:
                cur = 0
            elif hit_np[b, t]:
                cur = int(val_np[b, t])
            v_np[b, t] = cur
    voice_ids = torch.from_numpy(v_np)

    # ── position_ids ──────────────────────────────────────────
    # <Position N> 的 id 是连续区间，把 id 映射回 N。
    pos_ids = [tk.encode_token(f'<Position {i}>') for i in range(tk.grid_size)]
    pos_min, pos_max = min(pos_ids), max(pos_ids)
    # id → 数值：区间内 id 与 i 一一对应（tokenizer 按 i 递增分配）
    is_pos = (input_ids >= pos_min) & (input_ids <= pos_max)
    pos_val = (input_ids - pos_min).clamp(0, tk.grid_size - 1)

    position_ids = torch.zeros(B, T, dtype=torch.long, device=device)
    p_np = position_ids.numpy()
    pv_np = pos_val.numpy()
    ps_np = is_pos.numpy()
    for b in range(B):
        cur = 0
        prev_seq = None
        for t in range(T):
            if seq_np is not None:
                sid = int(seq_np[b, t])
                if prev_seq is not None and sid != prev_seq:
                    cur = 0          # 跨序列边界 → 重置
                prev_seq = sid
            if rst_np[b, t]:
                cur = 0
            elif ps_np[b, t]:
                cur = int(pv_np[b, t])
            p_np[b, t] = cur
    position_ids = torch.from_numpy(p_np)

    return voice_ids, position_ids


def collate_fn(batch: list[dict]) -> dict:
    """动态 padding 到 batch 内最长序列。"""
    input_ids = [b['input_ids'] for b in batch]
    labels = [b['labels'] for b in batch]
    attention_mask = [b['attention_mask'] for b in batch]

    # pad
    input_ids = torch.nn.utils.rnn.pad_sequence(
        input_ids, batch_first=True, padding_value=0)
    labels = torch.nn.utils.rnn.pad_sequence(
        labels, batch_first=True, padding_value=-100)
    attention_mask = torch.nn.utils.rnn.pad_sequence(
        attention_mask, batch_first=True, padding_value=0)

    result = {
        'input_ids': input_ids,
        'labels': labels,
        'attention_mask': attention_mask,
    }

    if any('measure_ids' in b for b in batch):
        result['measure_ids'] = torch.nn.utils.rnn.pad_sequence(
            [b.get('measure_ids', torch.zeros_like(b['input_ids'])) for b in batch],
            batch_first=True, padding_value=0)

    # ── SSF 字段 padding (v0.3.0) ──────────────────────────────
    if 'ssf_fields' in batch[0]:
        ssf_fields = [b['ssf_fields'] for b in batch]
        result['ssf_fields'] = torch.nn.utils.rnn.pad_sequence(
            ssf_fields, batch_first=True, padding_value=0.5)

    # ── 声部计数字段 padding ────────────────────────────────────
    if 'voice_count_ids' in batch[0]:
        voice_count_ids = [b['voice_count_ids'] for b in batch]
        result['voice_count_ids'] = torch.nn.utils.rnn.pad_sequence(
            voice_count_ids, batch_first=True, padding_value=0)

    # ── 节内位置字段 padding ────────────────────────────────────
    if 'measure_in_section_ids' in batch[0]:
        ms_ids = [b['measure_in_section_ids'] for b in batch]
        result['measure_in_section_ids'] = torch.nn.utils.rnn.pad_sequence(
            ms_ids, batch_first=True, padding_value=0)

    # ── 时值饱和度量字段 padding ──────────────────────────────
    if 'dur_sat_ids' in batch[0]:
        dur_sat_ids = [b['dur_sat_ids'] for b in batch]
        result['dur_sat_ids'] = torch.nn.utils.rnn.pad_sequence(
            dur_sat_ids, batch_first=True, padding_value=0)

    # ── 织体 ID 字段 padding (v0.3.4) ───────────────────────
    if 'fig_ids' in batch[0]:
        result['fig_ids'] = torch.nn.utils.rnn.pad_sequence(
            [b['fig_ids'] for b in batch], batch_first=True, padding_value=0)

    # ── 终止式 ID 字段 padding (v0.3.4) ─────────────────────
    if any('cadence_ids' in b for b in batch):
        result['cadence_ids'] = torch.nn.utils.rnn.pad_sequence(
            [b.get('cadence_ids', torch.zeros_like(b['input_ids'])) for b in batch],
            batch_first=True, padding_value=0)

    # ── 功能化和声字段 padding (三粒度) ────────────────────────
    if 'func_sec_ids' in batch[0]:
        result['func_sec_ids'] = torch.nn.utils.rnn.pad_sequence(
            [b['func_sec_ids'] for b in batch], batch_first=True, padding_value=0)
    if 'func_bar_ids' in batch[0]:
        result['func_bar_ids'] = torch.nn.utils.rnn.pad_sequence(
            [b['func_bar_ids'] for b in batch], batch_first=True, padding_value=0)
    if 'func_beat_ids' in batch[0]:
        result['func_beat_ids'] = torch.nn.utils.rnn.pad_sequence(
            [b['func_beat_ids'] for b in batch], batch_first=True, padding_value=0)

    # ── 段落字段 padding ────────────────────────────────────────
    if 'section_ids' in batch[0]:
        section_ids = [b['section_ids'] for b in batch]
        section_types = [b['section_types'] for b in batch]
        sec_bars_target = [b['sec_bars_target'] for b in batch]
        sec_keys_target = [b['sec_keys_target'] for b in batch]
        sec_types_target = [b['sec_types_target'] for b in batch]

        result['section_ids'] = torch.nn.utils.rnn.pad_sequence(
            section_ids, batch_first=True, padding_value=0)
        result['section_types'] = torch.nn.utils.rnn.pad_sequence(
            section_types, batch_first=True, padding_value=0)
        result['sec_bars_target'] = torch.nn.utils.rnn.pad_sequence(
            sec_bars_target, batch_first=True, padding_value=-1)
        result['sec_keys_target'] = torch.nn.utils.rnn.pad_sequence(
            sec_keys_target, batch_first=True, padding_value=-1)
        result['sec_types_target'] = torch.nn.utils.rnn.pad_sequence(
            sec_types_target, batch_first=True, padding_value=-1)

    # ── v0.3.4: packed sequence fields ────────────────────────────
    if 'seq_ids' in batch[0]:
        result['seq_ids'] = torch.nn.utils.rnn.pad_sequence(
            [b['seq_ids'] for b in batch], batch_first=True, padding_value=0)

    # ── v0.4.2-fix25: 预计算 voice_ids / position_ids ─────────────
    #
    # 模型 forward 在没收到这两个通道时会自建，而自建实现是 Python 双层
    # 循环 + `input_ids[b, t].item()`。训练时 input_ids 已在 GPU，每次
    # .item() 都是一次 GPU→CPU 同步；batch=8 × seq=4096 约 3.3 万次同步，
    # 对 1.21B 模型是明显的吞吐损失。
    #
    # 这里在 collate（CPU）阶段一次性算好，随 batch 送进模型，模型看到
    # 非 None 就跳过自建。已验证与模型自建结果逐位一致。
    try:
        # v0.4.2-fix34: 透传 seq_ids，让 packed 时按序列边界重置
        voice_ids, position_ids = build_voice_position_ids(
            input_ids, seq_ids=result.get('seq_ids'))
        result['voice_ids'] = voice_ids
        result['position_ids'] = position_ids
    except Exception as e:  # noqa: BLE001
        # 预计算失败不影响训练正确性 —— 模型会退回自建。
        # v0.4.2-fix34: 但不能静默 —— 失败后走 GPU Python 循环慢两个
        # 数量级，用户只会看到吞吐下降而不知道原因。
        logger.warning('voice/position 预计算失败，退回模型自建（会显著变慢）: %s', e)

    return result


def create_dataloader(split_file: str, data_dir: str = 'data/processed',
                      batch_size: int = 2, max_seq_len: int = 2048,
                      shuffle: bool = True, use_lmdb: bool = False,
                      lmdb_path: str | None = None) -> DataLoader:
    """创建 DataLoader 的快捷函数。

    Args:
        use_lmdb: 使用 LMDB 模式 (消除 4 次 open/json.load per sample)
        lmdb_path: LMDB 路径，默认 {data_dir}/lmdb/chopinote_v0.3.4.lmdb
    """
    dataset = TokenDataset(split_file, data_dir, max_seq_len,
                           use_lmdb=use_lmdb, lmdb_path=lmdb_path)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=collate_fn,
        num_workers=0,          # 0: 禁用 multiprocessing，避免 worker 连接丢失崩溃
        persistent_workers=False,
        pin_memory=False,       # False: 避免 worker 异常退出导致 pin_memory 线程崩溃
    )

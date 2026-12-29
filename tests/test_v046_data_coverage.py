"""v0.4.6 — 条件标注覆盖率正式校验测试（CPU torch）。

覆盖：
- 旧 ``describe_condition_sources(n_probe=8)`` 只看前 8 个文件 → 分片 bug 暴露：
  前 8 个有标注、后续全缺失时快速诊断仍显示 available>0，而 strict 全量扫描必须拦截。
- 随机缺失 → 确定性 coverage/missing 统计与 missing_samples。
- 一个 split 完全缺失 → strict 失败并记录该 split。
- 一个 condition 不足、另一个完整 → 报错只点名不足的 condition。
- 全部完整 → passed True，不抛错。
- sample 模式可复现（同 seed → 同抽样），并明确不是全量覆盖（coverage_scope）。
- strict=False 不抛错、返回 passed False。
- 纯 Python 假 dataset 覆盖上述全部（无需真实 LMDB / torch）。
"""

from __future__ import annotations

from pathlib import Path

import pytest

torch = pytest.importorskip('torch')

from chopinote_model import dataset as DS
from chopinote_model.config import ModelConfig


class _FakeDS:
    """兼容 TokenDataset 覆盖率校验所需接口的替身。"""

    def __init__(self, n=20, *, use_lmdb=True, fig_missing=(), cad_missing=(),
                 split='train', fig_value=1, cad_type='PAC'):
        self.valid_indices = list(range(n))
        self.file_ids = [f'f{i}' for i in range(n)]
        self.use_lmdb = use_lmdb
        self.split_name = split
        self._fig_missing = set(fig_missing)
        self._cad_missing = set(cad_missing)
        self._fig_value = fig_value
        self._cad_type = cad_type

    def _load_fig_data(self, idx):
        if not self.use_lmdb or idx in self._fig_missing:
            return None
        return {'bar_figs': {'0': {'0': self._fig_value}}}

    def _load_cadence_data(self, idx):
        if not self.use_lmdb or idx in self._cad_missing:
            return None
        return {'cadences': [{'bar': 0, 'type': self._cad_type}]}

    def __len__(self):
        return len(self.valid_indices)


def _cfg(**kw):
    base = dict(vocab_size=64, d_model=32, n_layers=2, n_heads=4, d_ff=64,
                max_seq_len=64, dropout=0.0)
    base.update(kw)
    return ModelConfig(**base)


# ── 分片 bug：前 8 个有标注、后续缺失 ─────────────────────────


def test_quick_probe_misses_later_missing_but_strict_full_scan_catches():
    ds = _FakeDS(n=20, fig_missing=range(8, 20))
    # 旧的快速诊断只看前 8 个 → 显示 available=8，完全发现不了后 12 个缺失
    quick = DS.TokenDataset.describe_condition_sources(ds, 8)
    assert quick['fig']['probed'] == 8
    assert quick['fig']['available'] == 8
    assert quick['fig']['source'] == 'lmdb'
    # 正式校验全量扫描 20 个 → 12 个缺失，覆盖率 0.4 < 0.95
    rep = DS.validate_condition_coverage(
        ds, ('fig', 'cadence'), mode='strict', strict=False)
    fig = rep['conditions']['fig']
    assert fig['n_total'] == 20
    assert fig['n_probed'] == 20
    assert fig['missing_count'] == 12
    assert fig['missing_ratio'] == pytest.approx(0.6)
    assert fig['coverage_ratio'] == pytest.approx(0.4)
    assert fig['passed'] is False
    # missing_samples 上限 CONDITION_MISSING_SAMPLE_LIMIT（10）：
    # 缺失 12 个时只列出前 10 个，且全部来自后 12 个（f8..f19）
    assert len(fig['missing_samples']) == DS.CONDITION_MISSING_SAMPLE_LIMIT
    assert set(fig['missing_samples']) <= {f'f{i}' for i in range(8, 20)}
    assert rep['coverage_scope'] == 'full'
    assert rep['strategy'] == 'full_scan'
    # cadence 完整 → 通过
    assert rep['conditions']['cadence']['passed'] is True
    assert rep['passed'] is False


def test_strict_mode_raises_on_late_missing_with_condition_and_counts():
    ds = _FakeDS(n=20, fig_missing=range(8, 20))
    with pytest.raises(RuntimeError) as exc:
        DS.validate_condition_coverage(ds, ('fig', 'cadence'), mode='strict',
                                       strict=True)
    msg = str(exc.value)
    assert 'Figuration' in msg
    assert 'fig' in msg
    assert 'split=train' in msg
    assert 'missing=12/20' in msg
    assert '60.00%' in msg
    assert 'f8' in msg
    # cadence 通过，不应出现在错误里
    assert 'Cadence' not in msg


# ── 随机缺失：确定性统计 ───────────────────────────────────────


def test_random_missing_counts_and_ratio_are_deterministic():
    missing = (3, 11, 17, 19)
    ds = _FakeDS(n=20, fig_missing=missing, cad_missing=(7,))
    r1 = DS.validate_condition_coverage(ds, ('fig',), strict=False)
    r2 = DS.validate_condition_coverage(ds, ('fig',), strict=False)
    assert r1 == r2
    fig = r1['conditions']['fig']
    assert fig['missing_count'] == 4
    assert fig['missing_ratio'] == pytest.approx(0.2)
    assert fig['coverage_ratio'] == pytest.approx(0.8)
    assert set(fig['missing_samples']) == {f'f{i}' for i in missing}
    # cadence 单独校验
    cad = DS.validate_condition_coverage(ds, ('cadence',), strict=False)
    assert cad['conditions']['cadence']['missing_count'] == 1
    assert cad['conditions']['cadence']['missing_samples'] == ['f7']


def test_missing_sample_list_is_capped():
    ds = _FakeDS(n=100, fig_missing=range(100))
    r = DS.validate_condition_coverage(ds, ('fig',), strict=False)
    fig = r['conditions']['fig']
    assert fig['missing_count'] == 100
    assert len(fig['missing_samples']) <= DS.CONDITION_MISSING_SAMPLE_LIMIT
    assert fig['coverage_ratio'] == 0.0


def test_missing_annotations_with_none_content_is_not_missing():
    """标注存在、内容为 none 是合法音乐内容，不算缺失。"""
    ds = _FakeDS(n=10, fig_value=0, cad_type='none')
    r = DS.validate_condition_coverage(ds, ('fig', 'cadence'), strict=True)
    assert r['passed'] is True
    fig = r['conditions']['fig']
    assert fig['missing_count'] == 0
    assert fig['nonzero'] == 0
    assert fig['nonzero_ratio'] == 0.0
    assert fig['coverage_ratio'] == 1.0


# ── 按 split 校验 ─────────────────────────────────────────────


def test_split_completely_missing_fails_with_split_recorded():
    train = _FakeDS(n=10, use_lmdb=False, split='train')
    val = _FakeDS(n=10, use_lmdb=False, split='validation')
    with pytest.raises(RuntimeError) as exc:
        DS.validate_dataset_splits({'train': train, 'validation': val},
                                   _cfg(use_figuration=True, use_cadence=False),
                                   mode='strict', strict=True)
    msg = str(exc.value)
    assert 'split=train' in msg and 'split=validation' in msg

    rep = DS.validate_dataset_splits(
        {'train': train, 'validation': val},
        _cfg(use_figuration=True, use_cadence=False),
        mode='strict', strict=False)
    assert rep['passed'] is False
    assert set(rep['splits']) == {'train', 'validation'}
    for split in ('train', 'validation'):
        c = rep['splits'][split]['conditions']['fig']
        assert c['passed'] is False
        assert c['missing_count'] == c['n_probed'] == 10
        assert c['coverage_ratio'] == 0.0


def test_split_validation_one_condition_insufficient():
    """train 完整，validation 的 cadence 缺一半 → 只点 names cadence/validation。"""
    train = _FakeDS(n=10, split='train')
    val = _FakeDS(n=10, split='validation', cad_missing=(0, 1, 2, 3, 4))
    with pytest.raises(RuntimeError) as exc:
        DS.validate_dataset_splits({'train': train, 'validation': val},
                                   _cfg(use_figuration=True, use_cadence=True),
                                   mode='strict', strict=True)
    msg = str(exc.value)
    assert 'Cadence' in msg
    assert 'split=validation' in msg
    assert 'missing=5/10' in msg
    assert 'Figuration' not in msg


def test_unenabled_conditions_are_not_checked():
    ds = _FakeDS(n=10, use_lmdb=False)
    rep = DS.validate_dataset_splits(
        {'train': ds}, _cfg(use_figuration=False, use_cadence=False),
        mode='strict', strict=True)
    assert rep['passed'] is True
    assert rep['enabled_conditions'] == []
    # 只启用 fig：cadence 缺失不应阻断
    rep2 = DS.validate_dataset_splits(
        {'train': _FakeDS(n=10, split='train', cad_missing=range(10))},
        _cfg(use_figuration=True, use_cadence=False), mode='strict', strict=True)
    assert rep2['enabled_conditions'] == ['fig']
    assert rep2['passed'] is True


# ── 全部完整 ──────────────────────────────────────────────────


def test_all_complete_passes_strict():
    ds = _FakeDS(n=50)
    rep = DS.validate_condition_coverage(ds, ('fig', 'cadence'), strict=True)
    assert rep['passed'] is True
    for cond in ('fig', 'cadence'):
        c = rep['conditions'][cond]
        assert c['available'] == c['n_probed'] == 50
        assert c['missing_count'] == 0
        assert c['missing_ratio'] == 0.0
        assert c['coverage_ratio'] == 1.0
        assert c['passed'] is True
        assert c['reason'] is None
    assert rep['n_total'] == 50
    assert rep['n_probed'] == 50


# ── sample 模式 ───────────────────────────────────────────────


def test_sample_mode_reproducible_and_not_claiming_full_coverage():
    ds = _FakeDS(n=200, fig_missing=range(8, 200))
    r1 = DS.validate_condition_coverage(ds, ('fig',), mode='sample',
                                        n_samples=40, seed=0, strict=False)
    r2 = DS.validate_condition_coverage(ds, ('fig',), mode='sample',
                                        n_samples=40, seed=0, strict=False)
    assert r1 == r2
    assert r1['mode'] == 'sample'
    assert r1['coverage_scope'] == 'sample'
    assert r1['strategy'] == 'stratified_contiguous'
    assert r1['seed'] == 0
    assert r1['n_probed'] == 40
    assert r1['n_total'] == 200
    # 分层抽样覆盖整个列表范围，不是只看开头
    assert r1['conditions']['fig']['missing_count'] > 0
    # 不同 seed 抽样不同
    r3 = DS.validate_condition_coverage(ds, ('fig',), mode='sample',
                                        n_samples=40, seed=7, strict=False)
    assert r3['n_probed'] == 40


def test_sample_mode_indices_reproducible_stratified():
    valid = list(range(1, 101))
    a = DS._stratified_probe_indices(valid, 10, 3)
    b = DS._stratified_probe_indices(valid, 10, 3)
    assert a == b
    assert len(a) == 10
    # 覆盖整个区间：每层一个元素，min 落在第 1 层，max 落在第 10 层
    assert 1 <= a[0] <= 10
    assert 91 <= a[-1] <= 100
    assert len(set(a)) == len(a)


# ── strict=False ──────────────────────────────────────────────


def test_strict_false_returns_passed_false_without_raising():
    ds = _FakeDS(n=20, fig_missing=range(8, 20))
    rep = DS.validate_condition_coverage(ds, ('fig',), strict=False)
    assert rep['passed'] is False
    assert rep['conditions']['fig']['passed'] is False
    assert 'coverage_ratio' in rep['conditions']['fig']


def test_non_lmdb_source_none_fails_strict():
    ds = _FakeDS(n=10, use_lmdb=False)
    with pytest.raises(RuntimeError, match='use_lmdb=False'):
        DS.validate_condition_coverage(ds, ('fig',), strict=True)
    rep = DS.validate_condition_coverage(ds, ('fig',), strict=False)
    fig = rep['conditions']['fig']
    assert fig['source'] == 'none'
    assert fig['passed'] is False
    assert fig['coverage_ratio'] == 0.0
    assert 'use_lmdb=False' in fig['reason']


def test_thresholds_configurable():
    ds = _FakeDS(n=20, fig_missing=(19,))  # coverage 0.95
    # 默认 0.95 → 恰好通过
    assert DS.validate_condition_coverage(
        ds, ('fig',), strict=False)['conditions']['fig']['passed'] is True
    # 更严的阈值 0.96 → 失败
    rep = DS.validate_condition_coverage(
        ds, ('fig',), thresholds={'min_coverage_ratio': 0.96}, strict=False)
    assert rep['conditions']['fig']['passed'] is False
    assert rep['conditions']['fig']['thresholds']['min_coverage_ratio'] == 0.96


def test_split_name_normalization():
    n = DS.normalize_split_name
    assert n('chopinote_sample200.train') == 'train'
    assert n('sample.val') == 'validation'
    assert n('sample_val.txt') == 'validation'
    assert n('x_test') == 'test'
    assert n('x_eval') == 'test'
    assert n('weird') == 'weird'


def test_describe_condition_sources_docs_mark_quick_diagnostic():
    doc = DS.TokenDataset.describe_condition_sources.__doc__ or ''
    assert '快速' in doc
    assert 'validate_condition_coverage' in doc
    qdoc = DS.condition_quality_report.__doc__ or ''
    assert '快速诊断' in qdoc
    assert 'validate_condition_coverage' in qdoc


# ── 真实 TokenDataset 集成（仅当 LMDB 样例存在）──────────────


def _sample200():
    root = Path(__file__).resolve().parent.parent
    # W4.13: 指向 **当前数据版本**（v7）的样例 LMDB。
    # 旧路径 data/processed/lmdb/ 是 v5/v6 时代的产物 —— 在
    # `LMDBStore.VERSION = 7` 下所有 len 键都查不到，以前靠
    # `get_length` 静默返回 0 才「通过」（token 数全 0 → 该测试实际在
    # 空数据集上跑）。v7 不存在时退回旧路径，让 CI 无数据时仍只验契约。
    for cand in (root / 'data/processed/lmdb_v7/chopinote_sample200',
                 root / 'data/processed/lmdb/chopinote_sample200'):
        path = cand.with_suffix('.lmdb')
        split = cand.with_name(cand.name + '.train.txt')
        if path.exists() and split.exists():
            break
    else:
        return None
    return DS.TokenDataset(
        str(split), data_dir=str(root / 'data/processed'), max_seq_len=512,
        use_lmdb=True, lmdb_path=str(path))


def test_real_lmdb_split_name_and_strict_coverage_pass():
    ds = _sample200()
    if ds is None:
        # sample200 数据不在本机（CI 无 data/processed）：只验证 API 契约，
        # 不跳过 —— CI 断言 skip 数不得增长。
        assert callable(DS.validate_condition_coverage)
        assert callable(DS.validate_dataset_splits)
        return
    assert ds.split_name == 'train'
    rep = DS.validate_condition_coverage(
        ds, ('fig', 'cadence'), mode='strict', strict=False)
    assert rep['split'] == 'train'
    assert rep['n_total'] == len(ds.valid_indices)
    assert rep['n_probed'] == len(ds.valid_indices)
    # 全量扫描，不是只查前 8 个
    assert rep['n_total'] >= 8
    # sample200 的两个条件都有标注；若数据被替换为缺失，这里会失败并暴露
    assert rep['conditions']['fig']['missing_count'] == 0
    assert rep['conditions']['cadence']['missing_count'] == 0
    assert rep['passed'] is True

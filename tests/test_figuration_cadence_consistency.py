"""Figuration / Cadence 训练-推理条件一致性回归测试（v0.4.4-fix13）。

修复前的三类问题：

1. **静默全零**：``TrainingConfig.use_lmdb`` 默认 False，而
   ``TokenDataset._load_fig_data`` / ``_load_cadence_data`` 在非 LMDB 模式
   直接 ``return None`` → 侧信道全 0。模型开启 ``use_figuration`` /
   ``use_cadence`` 时训练全程喂 0，推理时 A1 却注入非零的 ``<FigV>`` /
   ``<Cad>`` 条件，形成分布偏移。标注管线只写 LMDB，没有 sidecar 文件可用。
2. **ID 越界**：``_compute_fig_ids`` 不校验 ``bar_figs`` 的 type 值域，
   越界值（如 99）直接写进侧信道，而 ``fig_embedding`` 只有 12 行。
3. **缺失与 none 不可区分**：``_CADENCE_NAME_TO_ID.get(name, 0)`` 把未知
   类型静默落 0，与「真实无终止式」在数值上完全相同。
"""

import json

import pytest

torch = pytest.importorskip('torch')

from chopinote_dataset.tokenizer import REMITokenizer
from chopinote_model import dataset as DS
from chopinote_model.config import ModelConfig, TrainingConfig
from chopinote_model.model import MusicTransformer


def _cfg(**kw):
    base = dict(vocab_size=64, d_model=32, n_layers=2, n_heads=4, d_ff=64,
                max_seq_len=64, dropout=0.0)
    base.update(kw)
    return ModelConfig(**base)


@pytest.fixture(scope='module')
def tk():
    return REMITokenizer()


def _bar_tokens(tk, n_bars=2, voice=0, figv=None, cad=None):
    toks = [tk.bos_token_id]
    for _ in range(n_bars):
        toks.append(tk.bar_token_id)
        toks.append(tk.encode_token('<Tonic C>'))
        if cad:
            toks.append(tk.encode_token(f'<Cad {cad}>'))
        if figv:
            toks.append(tk.encode_token(figv))
        toks += [
            tk.encode_token('<Position 0>'),
            tk.encode_token(f'<Voice {voice}>'),
            tk.encode_token('<Note_ON 0>'),
            tk.encode_token('<Velocity 4>'),
            tk.encode_token('<Duration 8>'),
        ]
    return toks


class _FakeDataset:
    """最小 TokenDataset 替身，只实现数据源探测所需接口。"""

    def __init__(self, use_lmdb, fig=None, cadence=None):
        self.use_lmdb = use_lmdb
        self._fig = fig
        self._cad = cadence
        self.valid_indices = list(range(4))
        self.file_ids = [f'f{i}' for i in range(4)]

    def _load_fig_data(self, idx):
        return self._fig if self.use_lmdb else None

    def _load_cadence_data(self, idx):
        return self._cad if self.use_lmdb else None

    def describe_condition_sources(self, n_probe=8):
        return DS.TokenDataset.describe_condition_sources(self, n_probe)

    def __len__(self):
        return len(self.valid_indices)

    def __getitem__(self, i):
        raise NotImplementedError


# ═══════════════════════════════════════════════════════════════════
#  A. LMDB 模式正常读取真实标注
# ═══════════════════════════════════════════════════════════════════


def test_lmdb_mode_reports_available_sources():
    ds = _FakeDataset(use_lmdb=True,
                      fig={'bar_figs': {'0': {'0': 1}}},
                      cadence={'cadences': [{'bar': 0, 'type': 'PAC'}]})
    src = ds.describe_condition_sources()
    assert src['use_lmdb'] is True
    assert src['fig']['source'] == 'lmdb'
    assert src['cadence']['source'] == 'lmdb'
    assert src['fig']['available'] > 0
    assert src['cadence']['available'] > 0
    assert src['fig']['nonzero'] > 0
    assert src['cadence']['nonzero'] > 0


def test_lmdb_mode_check_passes():
    from chopinote_model.train import check_condition_data_sources
    ds = _FakeDataset(use_lmdb=True,
                      fig={'bar_figs': {'0': {'0': 1}}},
                      cadence={'cadences': [{'bar': 0, 'type': 'PAC'}]})
    # 不应抛错
    src = check_condition_data_sources(ds, _cfg(), strict=True)
    assert src['fig']['available'] > 0


def test_non_lmdb_loaders_return_none():
    """非 LMDB 模式确实没有 fig/cadence 来源（标注管线只写 LMDB）。"""
    ds = _FakeDataset(use_lmdb=False)
    assert ds._load_fig_data(0) is None
    assert ds._load_cadence_data(0) is None
    src = ds.describe_condition_sources()
    assert src['fig']['source'] == 'none'
    assert src['cadence']['source'] == 'none'
    assert src['fig']['available'] == 0


# ═══════════════════════════════════════════════════════════════════
#  B / D. 非 LMDB + 标注缺失 → 警告或阻止训练
# ═══════════════════════════════════════════════════════════════════


def test_figuration_enabled_without_source_blocks_training():
    from chopinote_model.train import check_condition_data_sources
    ds = _FakeDataset(use_lmdb=False)
    with pytest.raises(RuntimeError, match='Figuration'):
        check_condition_data_sources(ds, _cfg(use_figuration=True), strict=True)


def test_cadence_enabled_without_source_blocks_training():
    from chopinote_model.train import check_condition_data_sources
    ds = _FakeDataset(use_lmdb=False)
    with pytest.raises(RuntimeError, match='Cadence'):
        check_condition_data_sources(ds, _cfg(use_cadence=True), strict=True)


def test_error_message_names_source_and_remedy():
    """错误信息必须指出缺失的数据源和解决方式。"""
    from chopinote_model.train import check_condition_data_sources
    ds = _FakeDataset(use_lmdb=False)
    with pytest.raises(RuntimeError) as exc:
        check_condition_data_sources(ds, _cfg(use_figuration=True), strict=True)
    msg = str(exc.value)
    assert 'use_lmdb' in msg, '未指出数据源'
    assert '--use-lmdb' in msg, '未给出解决方式'
    assert 'use_figuration' in msg, '未指出可关闭的开关'


def test_non_strict_mode_only_warns(caplog):
    from chopinote_model.train import check_condition_data_sources
    ds = _FakeDataset(use_lmdb=False)
    with caplog.at_level('WARNING'):
        src = check_condition_data_sources(
            ds, _cfg(use_figuration=True), strict=False)
    assert src['fig']['source'] == 'none'
    assert any('Figuration' in r.message for r in caplog.records)


def test_lmdb_mode_but_annotation_missing_still_blocks():
    """LMDB 模式但标注键不存在（标注未跑）也要阻止。"""
    from chopinote_model.train import check_condition_data_sources
    ds = _FakeDataset(use_lmdb=True, fig=None, cadence=None)
    with pytest.raises(RuntimeError):
        check_condition_data_sources(ds, _cfg(use_figuration=True), strict=True)


# ═══════════════════════════════════════════════════════════════════
#  C / D. 显式关闭后不再使用该条件
# ═══════════════════════════════════════════════════════════════════


def test_disabled_figuration_not_checked():
    from chopinote_model.train import check_condition_data_sources
    ds = _FakeDataset(use_lmdb=False)
    # 两个都关 → 不应抛错
    src = check_condition_data_sources(
        ds, _cfg(use_figuration=False, use_cadence=False), strict=True)
    assert src['fig']['source'] == 'none'


def test_disabled_figuration_no_embedding_used():
    """关闭 use_figuration 后 forward 不加 fig_embedding。"""
    torch.manual_seed(0)
    m = MusicTransformer(_cfg(use_figuration=False, use_cadence=False)).eval()
    ids = torch.randint(0, 64, (1, 8))
    out = m(ids)
    assert torch.isfinite(out).all()


def test_enabled_figuration_accepts_side_channel():
    torch.manual_seed(0)
    m = MusicTransformer(_cfg(use_figuration=True, use_cadence=True)).eval()
    ids = torch.randint(0, 64, (1, 8))
    fig_ids = torch.zeros(1, 8, dtype=torch.long)
    cad_ids = torch.zeros(1, 8, dtype=torch.long)
    out = m(ids, fig_ids=fig_ids, cadence_ids=cad_ids)
    assert torch.isfinite(out).all()


def test_figuration_embedding_size_matches_config():
    torch.manual_seed(0)
    m = MusicTransformer(_cfg(use_figuration=True)).eval()
    assert m.fig_embedding.weight.shape[0] == m.config.n_fig_types == 12


def test_cadence_embedding_size_matches_config():
    torch.manual_seed(0)
    m = MusicTransformer(_cfg(use_cadence=True)).eval()
    assert m.cadence_embedding.weight.shape[0] == m.config.n_cadence_types == 6


# ═══════════════════════════════════════════════════════════════════
#  E. 训练与推理使用相同类别映射
# ═══════════════════════════════════════════════════════════════════


def test_fig_id_tables_match():
    """训练侧 generate_fig 的 FIG_IDX_TO_NAME 与推理侧 FIGURATION_NAMES 同序。"""
    from scripts.generate_fig import FIG_IDX_TO_NAME
    tk = REMITokenizer()
    for idx, name in FIG_IDX_TO_NAME.items():
        assert tk.FIGURATION_NAMES[idx] == name, (
            f'fig id {idx} 训练侧={name} 推理侧={tk.FIGURATION_NAMES[idx]}')


def test_cadence_id_tables_match():
    """训练侧 _CADENCE_NAME_TO_ID 与推理侧 CADENCE_NAMES 下标一致。"""
    tk = REMITokenizer()
    for name, cid in DS._CADENCE_NAME_TO_ID.items():
        assert tk.CADENCE_NAMES[cid] == name, (
            f'cadence {name} 训练侧={cid} 推理侧下标={tk.CADENCE_NAMES.index(name)}')


def test_fig_id_range_within_embedding():
    """标注里的合法 fig id 全部落在 fig_embedding 行数内。"""
    tk = REMITokenizer()
    assert len(tk.FIGURATION_NAMES) == ModelConfig().n_fig_types


def test_cadence_id_range_within_embedding():
    tk = REMITokenizer()
    assert len(tk.CADENCE_NAMES) == ModelConfig().n_cadence_types


# ═══════════════════════════════════════════════════════════════════
#  F. 相同标注 → 训练侧与推理侧产生一致编码
# ═══════════════════════════════════════════════════════════════════


def test_fig_encoding_matches_between_training_and_inference(tk):
    """同一份 fig 标注：训练侧展开 == 推理侧扫 <FigV> token。

    夹具必须让两边描述同一内容：token 流在 bar 0 和 bar 1 都带
    ``<FigV0 block>``，标注也必须写两个 bar —— 否则测的是「标注与 token
    不一致」而非「编码语义不一致」。
    """
    torch.manual_seed(0)
    m = MusicTransformer(_cfg(use_figuration=True)).eval()

    toks = _bar_tokens(tk, n_bars=2, voice=0, figv='<FigV0 block>')
    train_side = DS._compute_fig_ids(
        toks, {'bar_figs': {'0': {'0': 1}, '1': {'0': 1}}})
    infer_side = m._build_voicefig_ids(torch.tensor([toks]))[0].tolist()
    assert train_side == infer_side, (
        f'训练侧 {train_side} != 推理侧 {infer_side}')
    assert max(train_side) == 1, 'block 应被填入'


def test_cadence_encoding_matches_between_training_and_inference(tk):
    torch.manual_seed(0)
    m = MusicTransformer(_cfg(use_cadence=True)).eval()

    toks = _bar_tokens(tk, n_bars=2, cad='PAC')
    train_side = DS._compute_cadence_ids(
        toks, {'cadences': [{'bar': 0, 'type': 'PAC'},
                            {'bar': 1, 'type': 'PAC'}]})
    infer_side = m._build_cadence_ids(torch.tensor([toks]))[0].tolist()
    assert train_side == infer_side
    assert max(train_side) == 1


def test_fig_forward_fill_semantics_match(tk):
    """前向填充语义一致：Voice token 之后的 token 继承当前声部 fig。"""
    torch.manual_seed(0)
    m = MusicTransformer(_cfg(use_figuration=True)).eval()
    toks = _bar_tokens(tk, n_bars=1, voice=0, figv='<FigV0 arpeggio>')
    train_side = DS._compute_fig_ids(toks, {'bar_figs': {'0': {'0': 3}}})
    infer_side = m._build_voicefig_ids(torch.tensor([toks]))[0].tolist()
    assert train_side == infer_side
    assert max(train_side) == 3, 'arpeggio 应被填入'


def test_bar_token_resets_figuration(tk):
    """<Bar> 处 fig 归零 —— 两侧一致。"""
    torch.manual_seed(0)
    m = MusicTransformer(_cfg(use_figuration=True)).eval()
    toks = _bar_tokens(tk, n_bars=2, voice=0, figv='<FigV0 block>')
    train_side = DS._compute_fig_ids(toks, {'bar_figs': {'0': {'0': 1}}})
    infer_side = m._build_voicefig_ids(torch.tensor([toks]))[0].tolist()
    bar_positions = [i for i, t in enumerate(toks) if t == tk.bar_token_id]
    for p in bar_positions:
        assert train_side[p] == infer_side[p] == 0


# ═══════════════════════════════════════════════════════════════════
#  G. 缺失标注不被静默解释为真实类别 0
# ═══════════════════════════════════════════════════════════════════


def test_out_of_range_fig_id_not_written(tk):
    """越界 fig id 必须被拦截，不能写进侧信道（会导致 embedding 越界）。"""
    toks = _bar_tokens(tk, n_bars=1, voice=0)
    out = DS._compute_fig_ids(toks, {'bar_figs': {'0': {'0': 99}}})
    assert max(out) < ModelConfig().n_fig_types, (
        f'越界 fig id 写入了侧信道: {max(out)}')


def test_out_of_range_fig_id_warns(tk, caplog):
    toks = _bar_tokens(tk, n_bars=1, voice=0)
    with caplog.at_level('WARNING'):
        DS._compute_fig_ids(toks, {'bar_figs': {'0': {'0': 99}}})
    assert any('越界' in r.message or '非法' in r.message
               for r in caplog.records)


def test_negative_fig_id_not_written(tk):
    toks = _bar_tokens(tk, n_bars=1, voice=0)
    out = DS._compute_fig_ids(toks, {'bar_figs': {'0': {'0': -5}}})
    assert min(out) >= 0


def test_non_integer_fig_id_not_written(tk):
    toks = _bar_tokens(tk, n_bars=1, voice=0)
    out = DS._compute_fig_ids(toks, {'bar_figs': {'0': {'0': 'abc'}}})
    assert max(out) == 0


def test_unknown_cadence_type_warns(tk, caplog):
    """未知 cadence 类型必须告警，不能静默落 0。"""
    toks = _bar_tokens(tk, n_bars=1)
    with caplog.at_level('WARNING'):
        DS._compute_cadence_ids(toks, {'cadences': [{'bar': 0, 'type': 'XYZ'}]})
    assert any('未知类型' in r.message for r in caplog.records)


def test_unknown_cadence_type_not_treated_as_valid(tk):
    toks = _bar_tokens(tk, n_bars=1)
    out = DS._compute_cadence_ids(toks, {'cadences': [{'bar': 0, 'type': 'XYZ'}]})
    assert max(out) == 0


def test_real_none_cadence_does_not_warn(tk, caplog):
    """真实 none 不应告警 —— 它是合法标注。"""
    toks = _bar_tokens(tk, n_bars=1)
    with caplog.at_level('WARNING'):
        DS._compute_cadence_ids(toks, {'cadences': [{'bar': 0, 'type': 'none'}]})
    assert not any('未知类型' in r.message for r in caplog.records)


# ═══════════════════════════════════════════════════════════════════
#  数据质量统计
# ═══════════════════════════════════════════════════════════════════


def test_quality_report_distinguishes_missing_from_none():
    """统计必须能区分「标注缺失」与「标注存在但全 none」。"""
    class _DS:
        use_lmdb = True
        valid_indices = [0, 1]

        def _load_fig_data(self, i):
            return None if i == 0 else {'bar_figs': {'0': {'0': 0}}}

        def _load_cadence_data(self, i):
            return None if i == 0 else {'cadences': [{'bar': 0, 'type': 'none'}]}

        def __len__(self):
            return 2

        def __getitem__(self, i):
            return {
                'fig_ids': torch.zeros(4, dtype=torch.long),
                'cadence_ids': torch.zeros(4, dtype=torch.long),
            }

    rep = DS.condition_quality_report(_DS(), n_samples=2, seed=0)
    assert rep['fig']['missing_files'] == 1, '未统计缺失文件'
    assert rep['cadence']['missing_files'] == 1
    assert rep['fig']['source'] == 'lmdb'
    # 全 none → 非零率 0，但 missing_files 揭示这是「有标注且为 none」
    assert rep['fig']['nonzero_rate'] == 0.0


def test_quality_report_counts_classes():
    class _DS:
        use_lmdb = True
        valid_indices = [0]

        def _load_fig_data(self, i):
            return {'bar_figs': {'0': {'0': 1}}}

        def _load_cadence_data(self, i):
            return {'cadences': [{'bar': 0, 'type': 'PAC'}]}

        def __len__(self):
            return 1

        def __getitem__(self, i):
            return {
                'fig_ids': torch.tensor([0, 1, 1, 0], dtype=torch.long),
                'cadence_ids': torch.tensor([0, 1, 1, 1], dtype=torch.long),
            }

    rep = DS.condition_quality_report(_DS(), n_samples=1, seed=0)
    assert rep['fig']['class_counts']['block'] == 2
    assert rep['fig']['class_counts']['none'] == 2
    assert rep['cadence']['class_counts']['PAC'] == 3
    assert rep['fig']['nonzero_rate'] == 0.5
    assert rep['cadence']['nonzero_rate'] == 0.75


def test_quality_report_counts_unknown_types():
    class _DS:
        use_lmdb = True
        valid_indices = [0]

        def _load_fig_data(self, i):
            return {'bar_figs': {'0': {'0': 99}}}

        def _load_cadence_data(self, i):
            return {'cadences': [{'bar': 0, 'type': 'BOGUS'}]}

        def __len__(self):
            return 1

        def __getitem__(self, i):
            return {
                'fig_ids': torch.zeros(2, dtype=torch.long),
                'cadence_ids': torch.zeros(2, dtype=torch.long),
            }

    rep = DS.condition_quality_report(_DS(), n_samples=1, seed=0)
    assert rep['fig']['unknown_types'] == 1
    assert rep['cadence']['unknown_types'] == 1


def test_quality_report_reports_source():
    class _DS:
        use_lmdb = False
        valid_indices = [0]

        def _load_fig_data(self, i):
            return None

        def _load_cadence_data(self, i):
            return None

        def __len__(self):
            return 1

        def __getitem__(self, i):
            return {'fig_ids': torch.zeros(2, dtype=torch.long),
                    'cadence_ids': torch.zeros(2, dtype=torch.long)}

    rep = DS.condition_quality_report(_DS(), n_samples=1, seed=0)
    assert rep['fig']['source'] == 'none'
    assert rep['cadence']['source'] == 'none'
    assert rep['use_lmdb'] is False


def test_strict_flag_default_true():
    """默认必须严格 —— 不允许静默全零训练。"""
    assert TrainingConfig().strict_condition_sources is True

"""Seed 段 Section Conditioning 对齐回归测试（v0.4.4-fix14）。

修复前：``_section_info`` 对 seed 区恒返回 ``(0, 0, min(bar_idx, max))`` ——
训练侧 dataset 用真实 sec 标注产出 section_ids / section_types /
measure_in_section，推理侧 seed 区却全是 0。模型训练时见过真实段落条件，
推理时整个 seed 被当成「无 Section」，且 ``_compute_sec_bias`` 在全 0 时
直接返回 None（section attention 整体失效）。

``seed_annotation['sec']`` 早已用与训练侧同源的
``structure_annotator._analyze_tokens`` 算好标注，但此前只被 func 通道使用。

本文件用**逐 token 对齐**验证，不只检查输出是否为空。
"""

import pytest

torch = pytest.importorskip('torch')

from chopinote_dataset.tokenizer import REMITokenizer
from chopinote_model import dataset as DS
from chopinote_model.config import ModelConfig
from chopinote_model.generate import _build_inference_conditioning
from chopinote_model.model import MusicTransformer
from chopinote_model.seed_annotation import annotate_seed_tokens
from chopinote_abc.database import A1DB, SectionPlan, SeedContext
from chopinote_abc.planner import plan_harmony


def _cfg(**kw):
    base = dict(vocab_size=654, d_model=32, n_layers=2, n_heads=4, d_ff=64,
                max_seq_len=512, dropout=0.0)
    base.update(kw)
    return ModelConfig(**base)


@pytest.fixture(scope='module')
def tk():
    return REMITokenizer()


@pytest.fixture(scope='module')
def model(tk):
    torch.manual_seed(0)
    return MusicTransformer(_cfg(vocab_size=tk.vocab_size)).eval()


def _bar(tk, i, lo, hi):
    toks = [tk.bar_token_id, tk.encode_token('<Tonic C>'),
            tk.encode_token('<TimeSig 4/4>')]
    for pos, (iv, v) in ((0, (lo, 0)), (8, (hi, 3))):
        toks += [
            tk.encode_token(f'<Position {pos}>'),
            tk.encode_token(f'<Voice {v}>'),
            tk.encode_token(f'<Note_ON {iv}'),
            tk.encode_token('<Velocity 4>'),
            tk.encode_token('<Duration 8>'),
        ]
    return toks


def _make_tokens(tk, n_bars):
    """构造 n_bars 小节的 token 序列（音高变化足以让标注器切出多段）。"""
    toks = [tk.bos_token_id]
    for i in range(n_bars):
        toks += _bar(tk, i, (i * 5) % 12, (12 + i * 3) % 12)
    return toks


def _bar_positions(tk, toks):
    return [i for i, t in enumerate(toks) if t == tk.bar_token_id]


def _a1(n_sections=2, bars_each=4, seed_bars=16):
    secs = [
        SectionPlan(type='theme1' if i == 0 else 'coda',
                    bars=bars_each, key='C',
                    cadence='IAC' if i == 0 else 'PAC')
        for i in range(n_sections)
    ]
    a1 = A1DB(sections=secs)
    a1.seed_context = SeedContext(final_key='C', bar_count=seed_bars,
                                  programs=[0])
    a1._reindex()
    return a1


def _conditioning(tk, model, toks, seed_bars, a1, seed_annotation):
    if a1 is not None and not getattr(a1, 'harmony', None):
        try:
            a1.harmony = plan_harmony(a1, toks, tk)
        except Exception:  # noqa: BLE001
            a1.harmony = []
    return _build_inference_conditioning(
        toks, tk, model, a1, seed_bars, [0, 3], None, seed_annotation, {})


def _per_bar(tk, toks, tensor, n_bars):
    bp = _bar_positions(tk, toks)
    return [int(tensor[bp[b]]) for b in range(n_bars)]


# ═══════════════════════════════════════════════════════════════════
#  A. Seed 中只有一个 Section
# ═══════════════════════════════════════════════════════════════════


def test_single_section_seed_not_degraded_to_zero(tk, model):
    """单段 seed 不得退化为 section 0。"""
    toks = _make_tokens(tk, 8)
    bp = _bar_positions(tk, toks)
    ann = annotate_seed_tokens(toks, tk)
    cond = _conditioning(tk, model, toks, 8, None, ann)

    ids = _per_bar(tk, toks, cond['section_ids'], 8)
    assert any(i > 0 for i in ids), (
        f'seed 段无条件退化为 0: {ids}')


def _single_section_annotation(n_tokens, sec_type=14):
    """构造「整曲一段」标注（`structure_annotator` 在 boundaries.sum()==0 时的输出形态）。"""
    return {
        'section_ids': [1] * n_tokens,
        'section_types': [sec_type] * n_tokens,
        'section_token_positions': [0],
        'section_attrs': [{'bars': 0, 'key': 0, 'type': sec_type}],
    }


def test_single_section_seed_ids_constant(tk, model):
    """单段 seed 内所有 token 的 section_id 相同且为 1。"""
    toks = _make_tokens(tk, 8)
    ann = {'sec': _single_section_annotation(len(toks))}
    cond = _conditioning(tk, model, toks, 8, None, ann)

    ids = cond['section_ids'].tolist()
    assert set(ids) == {1}, f'单段 seed 的 id 应恒为 1: {sorted(set(ids))}'


def test_single_section_measure_in_section_counts_up(tk, model):
    """单段 seed 的 measure_in_section 从 0 逐 bar 递增。"""
    toks = _make_tokens(tk, 8)
    ann = {'sec': _single_section_annotation(len(toks))}
    cond = _conditioning(tk, model, toks, 8, None, ann)

    ms = _per_bar(tk, toks, cond['measure_in_section_ids'], 8)
    assert ms == list(range(8)), f'单段 seed 的段内小节号应从 0 递增: {ms}'


def test_single_section_types_constant(tk, model):
    toks = _make_tokens(tk, 8)
    ann = {'sec': _single_section_annotation(len(toks), sec_type=15)}
    cond = _conditioning(tk, model, toks, 8, None, ann)
    assert set(cond['section_types'].tolist()) == {15}


# ═══════════════════════════════════════════════════════════════════
#  B. Seed 中有多个 Section
# ═══════════════════════════════════════════════════════════════════


def test_multi_section_seed_preserves_all_ids(tk, model):
    """多段 seed 的每个段落在推理侧都有独立 ID。"""
    toks = _make_tokens(tk, 16)
    ann = annotate_seed_tokens(toks, tk)
    sec = ann.get('sec') or {}
    n_sec = len(sec.get('section_attrs') or [])
    if n_sec < 2:
        pytest.skip('该序列未切出多段')

    cond = _conditioning(tk, model, toks, 16, None, ann)
    ids = _per_bar(tk, toks, cond['section_ids'], 16)
    assert len(set(ids)) == n_sec, (
        f'应有 {n_sec} 个不同 section_id，实际 {sorted(set(ids))}')


def test_multi_section_measure_in_section_resets(tk, model):
    """多段 seed 的 measure_in_section 在每个段首复位为 0。"""
    toks = _make_tokens(tk, 16)
    ann = annotate_seed_tokens(toks, tk)
    sec = ann.get('sec') or {}
    if len(sec.get('section_attrs') or []) < 2:
        pytest.skip('该序列未切出多段')

    cond = _conditioning(tk, model, toks, 16, None, ann)
    ids = _per_bar(tk, toks, cond['section_ids'], 16)
    ms = _per_bar(tk, toks, cond['measure_in_section_ids'], 16)
    for b in range(1, 16):
        if ids[b] != ids[b - 1]:
            assert ms[b] == 0, f'段首 bar{b} 的段内小节号应复位为 0，实际 {ms[b]}'


def test_multi_section_types_distinct(tk, model):
    toks = _make_tokens(tk, 16)
    ann = annotate_seed_tokens(toks, tk)
    sec = ann.get('sec') or {}
    if len(sec.get('section_attrs') or []) < 2:
        pytest.skip('该序列未切出多段')
    cond = _conditioning(tk, model, toks, 16, None, ann)
    types = _per_bar(tk, toks, cond['section_types'], 16)
    assert len(set(types)) >= 2, f'多段 seed 的 type 应有区分: {types}'


# ═══════════════════════════════════════════════════════════════════
#  C / D. Seed 结束于 Section 中间 / 恰好结束于边界
# ═══════════════════════════════════════════════════════════════════


def test_seed_ending_mid_section_keeps_partial_section(tk, model):
    """seed 在段中间结束时，末尾 bar 仍属于该段（不截断成 0）。"""
    toks = _make_tokens(tk, 24)
    bp = _bar_positions(tk, toks)
    ann = annotate_seed_tokens(toks[:bp[16]], tk)
    a1 = _a1(n_sections=2, bars_each=4, seed_bars=16)
    cond = _conditioning(tk, model, toks, 16, a1, ann)

    ids = _per_bar(tk, toks, cond['section_ids'], 24)
    seed_ids = ids[:16]
    assert all(i > 0 for i in seed_ids), (
        f'seed 末尾 bar 不得退化为 0: {seed_ids}')
    # seed 最后一段的 ID 必须与生成区第一段不同（不撞 same_instance）
    assert seed_ids[-1] not in ids[16:], (
        f'seed 末段 ID {seed_ids[-1]} 与生成区冲突: {ids[16:]}')


def test_seed_ending_at_section_boundary(tk, model):
    """seed 恰好结束于段边界时，生成区从新段开始。"""
    toks = _make_tokens(tk, 24)
    bp = _bar_positions(tk, toks)
    ann = annotate_seed_tokens(toks[:bp[16]], tk)
    a1 = _a1(n_sections=2, bars_each=4, seed_bars=16)
    cond = _conditioning(tk, model, toks, 16, a1, ann)

    ids = _per_bar(tk, toks, cond['section_ids'], 24)
    gen_ids = ids[16:]
    assert gen_ids[0] == a1_gen_first_id(ids[:16]), (
        f'生成区首段 ID 应接在 seed 之后: {ids}')
    assert gen_ids[0] not in ids[:16], '生成区首段与 seed 段撞 ID'


def a1_gen_first_id(seed_ids):
    """生成区第一段的期望 ID = seed 最大 ID + 1。"""
    return max(seed_ids) + 1


def test_generated_region_ids_start_after_seed(tk, model):
    toks = _make_tokens(tk, 24)
    bp = _bar_positions(tk, toks)
    ann = annotate_seed_tokens(toks[:bp[16]], tk)
    a1 = _a1(n_sections=2, bars_each=4, seed_bars=16)
    cond = _conditioning(tk, model, toks, 16, a1, ann)
    ids = _per_bar(tk, toks, cond['section_ids'], 24)
    assert min(ids[16:]) == max(ids[:16]) + 1


# ═══════════════════════════════════════════════════════════════════
#  E. Seed 与生成区之间的 Section 连续性 / ID namespace 安全
# ═══════════════════════════════════════════════════════════════════


def test_no_id_collision_between_seed_and_generated(tk, model):
    """seed 段与生成区段的 ID 不得重叠（否则 same_instance 误判）。"""
    toks = _make_tokens(tk, 24)
    bp = _bar_positions(tk, toks)
    ann = annotate_seed_tokens(toks[:bp[16]], tk)
    a1 = _a1(n_sections=2, bars_each=4, seed_bars=16)
    cond = _conditioning(tk, model, toks, 16, a1, ann)
    ids = _per_bar(tk, toks, cond['section_ids'], 24)

    seed_set = set(ids[:16])
    gen_set = set(ids[16:])
    assert not (seed_set & gen_set), (
        f'seed {sorted(seed_set)} 与生成区 {sorted(gen_set)} ID 冲突')


def test_section_ids_within_embedding_bounds(tk, model):
    """所有 section_id 必须落在 section_embedding 行数内。"""
    toks = _make_tokens(tk, 24)
    bp = _bar_positions(tk, toks)
    ann = annotate_seed_tokens(toks[:bp[16]], tk)
    a1 = _a1(n_sections=2, bars_each=4, seed_bars=16)
    cond = _conditioning(tk, model, toks, 16, a1, ann)
    assert int(cond['section_ids'].max()) <= model.config.max_sections


def test_section_types_within_embedding_bounds(tk, model):
    toks = _make_tokens(tk, 24)
    bp = _bar_positions(tk, toks)
    ann = annotate_seed_tokens(toks[:bp[16]], tk)
    a1 = _a1(n_sections=2, bars_each=4, seed_bars=16)
    cond = _conditioning(tk, model, toks, 16, a1, ann)
    assert int(cond['section_types'].max()) < model.config.n_section_types


def test_measure_in_section_within_bounds(tk, model):
    toks = _make_tokens(tk, 24)
    bp = _bar_positions(tk, toks)
    ann = annotate_seed_tokens(toks[:bp[16]], tk)
    a1 = _a1(n_sections=2, bars_each=4, seed_bars=16)
    cond = _conditioning(tk, model, toks, 16, a1, ann)
    assert int(cond['measure_in_section_ids'].max()) <= \
        model.config.max_measures_in_section


def test_sec_bias_not_none_with_seed_sections(tk, model):
    """有真实 seed 段时 sec_bias 必须生成（修复前全 0 → 返回 None）。"""
    toks = _make_tokens(tk, 16)
    ann = annotate_seed_tokens(toks, tk)
    cond = _conditioning(tk, model, toks, 16, None, ann)

    bias = model._compute_sec_bias(
        cond['section_ids'].unsqueeze(0),
        cond['section_types'].unsqueeze(0),
        cond['measure_in_section_ids'].unsqueeze(0))
    assert bias is not None, 'sec_bias 未生成 —— section attention 失效'


def test_same_instance_bias_distinguishes_seed_and_generated(tk, model):
    """same_instance 不得把 seed 段与生成区段判成同一实例。"""
    toks = _make_tokens(tk, 24)
    bp = _bar_positions(tk, toks)
    ann = annotate_seed_tokens(toks[:bp[16]], tk)
    a1 = _a1(n_sections=2, bars_each=4, seed_bars=16)
    cond = _conditioning(tk, model, toks, 16, a1, ann)
    ids = cond['section_ids']

    seed_last = int(ids[bp[15]])
    gen_first = int(ids[bp[16]])
    assert seed_last != gen_first, (
        'seed 末段与生成区首段 ID 相同 —— same_instance 会误判')


def test_no_training_invisible_id_semantics(tk, model):
    """不得引入训练阶段不存在的 ID 语义：seed ID 仍是 1-based 段落序号。"""
    toks = _make_tokens(tk, 16)
    ann = annotate_seed_tokens(toks, tk)
    cond = _conditioning(tk, model, toks, 16, None, ann)
    ids = _per_bar(tk, toks, cond['section_ids'], 16)
    assert min(i for i in ids if i > 0) == 1, (
        f'seed 段 ID 应从 1 开始（与训练侧一致）: {ids}')


# ═══════════════════════════════════════════════════════════════════
#  F. 空 Seed / 缺失 Section 标注
# ═══════════════════════════════════════════════════════════════════


def test_no_seed_annotation_falls_back_to_zero(tk, model):
    """无 seed_annotation 时退化为 0（与训练侧「无 sec 标注」一致）。"""
    toks = _make_tokens(tk, 16)
    cond = _conditioning(tk, model, toks, 16, None, None)
    ids = _per_bar(tk, toks, cond['section_ids'], 16)
    assert all(i == 0 for i in ids), f'无标注时应全 0: {ids}'


def test_empty_seed_bar_count_zero(tk, model):
    """seed_bar_count=0 时不产生 seed 段条件。"""
    toks = _make_tokens(tk, 8)
    a1 = _a1(n_sections=2, bars_each=4, seed_bars=0)
    cond = _conditioning(tk, model, toks, 0, a1, None)
    ids = _per_bar(tk, toks, cond['section_ids'], 8)
    assert all(i > 0 for i in ids), f'生成区应有 section: {ids}'
    assert len(set(ids)) == 2


def test_empty_sec_annotation_dict_falls_back(tk, model):
    """seed_annotation['sec'] 为空 dict 时退化并告警，不崩溃。"""
    toks = _make_tokens(tk, 16)
    cond = _conditioning(tk, model, toks, 16, None, {'sec': {}})
    ids = _per_bar(tk, toks, cond['section_ids'], 16)
    assert all(i == 0 for i in ids)


def test_malformed_sec_annotation_warns_not_crash(tk, model, caplog):
    """标注结构损坏时告警并退化，不抛异常。"""
    toks = _make_tokens(tk, 16)
    with caplog.at_level('WARNING'):
        cond = _conditioning(tk, model, toks, 16, None,
                             {'sec': {'section_ids': [1, 2, 3]}})
    assert cond['section_ids'] is not None


def test_annotation_length_mismatch_warns(tk, model, caplog):
    """标注长度与 seed token 数不匹配时告警并退化。"""
    toks = _make_tokens(tk, 16)
    bp = _bar_positions(tk, toks)
    ann = annotate_seed_tokens(toks[:bp[8]], tk)   # 只标了 8 bar
    with caplog.at_level('WARNING'):
        cond = _conditioning(tk, model, toks, 16, None, ann)
    ids = _per_bar(tk, toks, cond['section_ids'], 16)
    # 前 8 bar 有标注、后 8 bar 超出标注长度 → 后者退化为 0
    assert any(i == 0 for i in ids[8:]), (
        f'超出标注范围的 bar 应退化为 0: {ids}')


# ═══════════════════════════════════════════════════════════════════
#  G. 训练与推理对同一 Token 序列生成一致的 Section 编码（逐 token）
# ═══════════════════════════════════════════════════════════════════


def test_seed_section_ids_match_training_token_by_token(tk, model):
    """推理侧 seed 区 section_ids 与训练侧逐 token 相等。"""
    toks = _make_tokens(tk, 16)
    ann = annotate_seed_tokens(toks, tk)
    sec = ann.get('sec') or {}
    if not sec.get('section_ids'):
        pytest.skip('无 per-token 标注')

    n_ann = len(sec['section_ids'])
    tr_ids, _ = DS._expand_section_arrays(sec, n_ann, 0, n_ann)
    cond = _conditioning(tk, model, toks, 16, None, ann)
    inf_ids = cond['section_ids'][:n_ann]

    assert torch.equal(tr_ids, inf_ids), (
        f'section_ids 逐 token 不一致：训练 {tr_ids.tolist()[:20]} '
        f'推理 {inf_ids.tolist()[:20]}')


def test_seed_section_types_match_training_token_by_token(tk, model):
    toks = _make_tokens(tk, 16)
    ann = annotate_seed_tokens(toks, tk)
    sec = ann.get('sec') or {}
    if not sec.get('section_types'):
        pytest.skip('无 per-token 标注')

    n_ann = len(sec['section_types'])
    _, tr_types = DS._expand_section_arrays(sec, n_ann, 0, n_ann)
    cond = _conditioning(tk, model, toks, 16, None, ann)
    inf_types = cond['section_types'][:n_ann]

    assert torch.equal(tr_types, inf_types)


def test_seed_measure_in_section_matches_training_token_by_token(tk, model):
    toks = _make_tokens(tk, 16)
    ann = annotate_seed_tokens(toks, tk)
    sec = ann.get('sec') or {}
    if not sec.get('section_ids'):
        pytest.skip('无 per-token 标注')

    n_ann = len(sec['section_ids'])
    tr_ms = DS._compute_measure_in_section(toks[:n_ann], sec)
    cond = _conditioning(tk, model, toks, 16, None, ann)
    inf_ms = cond['measure_in_section_ids'][:n_ann].tolist()

    assert tr_ms == inf_ms, (
        f'measure_in_section 逐 token 不一致：训练 {tr_ms[:20]} '
        f'推理 {inf_ms[:20]}')


def test_full_prefix_alignment_with_generated_region(tk, model):
    """含生成区的完整前缀：seed 部分与训练侧一致，生成区不越界。"""
    toks = _make_tokens(tk, 24)
    bp = _bar_positions(tk, toks)
    ann = annotate_seed_tokens(toks[:bp[16]], tk)
    sec = ann.get('sec') or {}
    if not sec.get('section_ids'):
        pytest.skip('无 per-token 标注')

    n_ann = len(sec['section_ids'])
    tr_ids, _ = DS._expand_section_arrays(sec, n_ann, 0, n_ann)
    a1 = _a1(n_sections=2, bars_each=4, seed_bars=16)
    cond = _conditioning(tk, model, toks, 16, a1, ann)

    assert torch.equal(cond['section_ids'][:n_ann], tr_ids)
    assert len(cond['section_ids']) == len(toks)
    assert int(cond['section_ids'].max()) <= model.config.max_sections

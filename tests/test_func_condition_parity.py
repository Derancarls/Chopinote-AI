"""Functional Harmony 训练/推理条件一致性回归测试。

## 背景

v0.4.4 之前，`func_sec_ids` / `func_bar_ids` / `func_beat_ids` 在训练侧
（`dataset.__getitem__`）与推理侧（`generate._build_inference_conditioning`）
各写了一份实现，导致：

1. 推理侧把 bar 级条件复制到 beat 通道（`func_beat_ids = func_by_bar[b]`），
   而训练侧的 beat 通道是真正的 (bar, position) 级标注；
2. seed 区的 `func_sec_ids` 恒为 0（`_section_info` 对 seed 恒返回 0，
   段落条件只从 A1 规划构建）；
3. 段落序号定义不同（训练侧数 token offset 出现次数，标注侧把 offset 换算
   成 bar 号后去重并强制从 0 开始）。

## 测试策略

**同一份输入数据同时走两条路径**，逐 token 比较条件 ID：

* 训练侧：把 token + 标注写进临时 sidecar，构造真实 `TokenDataset`，取
  `__getitem__` 的三路 func 通道；
* 推理侧：把同一份 token 当 seed 喂 `_build_inference_conditioning`。

两条路径的标注都由 `chopinote_model.seed_annotation` 用与训练标注管线
相同的纯函数产出，因此比较的是「条件构造」而不是「标注算法」。
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent

torch = pytest.importorskip('torch')


# ═══════════════════════════════════════════════════════════════════
#  统一 Fixture
# ═══════════════════════════════════════════════════════════════════

# (低音音程, 高音音程, 低音 position, 高音 position)
# 每小节两个 position，和声进行 T → D → SD → SDom → T → D → SD → T。
_BAR_PROGRESSION = [
    (0, 7, 0, 4),      # C-G   → T
    (7, 2, 0, 4),      # G-D   → D
    (5, 9, 0, 4),      # F-A   → SD
    (9, 1, 0, 4),      # A-C#  → SDom
    (0, 4, 0, 8),      # C-E   → T
    (7, 11, 0, 8),     # G-B   → D
    (5, 9, 0, 8),      # F-A   → SD
    (0, 7, 0, 8),      # C-G   → T
]


def _build_tokens(tk, n_bars: int) -> list[int]:
    """构造 n_bars 小节的 token 流（含 `<Tonic>` / `<TimeSig>` 框架）。"""
    toks: list[int] = []
    for bar in range(n_bars):
        low, high, low_pos, high_pos = _BAR_PROGRESSION[bar % len(_BAR_PROGRESSION)]
        toks += [tk.bar_token_id, tk.encode_token('<Tonic C>'),
                 tk.encode_token('<TimeSig 4/4>')]
        for pos, voice, interval in ((low_pos, 0, low), (high_pos, 1, high)):
            toks += [
                tk.encode_token(f'<Position {pos}>'),
                tk.encode_token(f'<Voice {voice}>'),
                tk.encode_token(f'<Note_ON {interval}>'),
                tk.encode_token('<Velocity 4>'),
                tk.encode_token('<Duration 4>'),
            ]
    return toks


@pytest.fixture(scope="module")
def tk():
    from chopinote_dataset.tokenizer import REMITokenizer
    return REMITokenizer(grid_size=32, velocity_levels=8)


@pytest.fixture(scope="module")
def tiny_model(tk):
    """够跑 `_build_inference_conditioning` 的最小模型。"""
    from chopinote_model.config import ModelConfig
    from chopinote_model.model import MusicTransformer

    cfg = ModelConfig(vocab_size=tk.vocab_size, d_model=64, n_layers=1,
                      n_heads=4, d_ff=128, max_seq_len=512, dropout=0.0)
    return MusicTransformer(cfg).eval()


def _annotate(tokens, tk):
    """用与训练标注管线同源的纯函数产出标注。"""
    from chopinote_model.seed_annotation import annotate_seed_tokens
    return annotate_seed_tokens(list(tokens), tk)


def _training_channels(tmp_path, tk, tokens, annotation):
    """训练侧：真实 `TokenDataset.__getitem__` 的三路 func 通道。

    标注写成 sidecar（`.func.json` / `.ssf.json` / `.sec.json`），走文件模式
    —— 与 LMDB 模式共用同一段 `__getitem__` 代码，只是数据来源不同。
    """
    from chopinote_model.dataset import TokenDataset

    data_dir = tmp_path / 'processed'
    tok_dir = data_dir / 'tokens_v0.3.4'
    tok_dir.mkdir(parents=True, exist_ok=True)

    stem = 'fixture'
    (tok_dir / f'{stem}.json').write_text(json.dumps(list(tokens)))
    (tok_dir / f'{stem}.func.json').write_text(
        json.dumps(annotation.get('func') or {}))
    (tok_dir / f'{stem}.ssf.json').write_text(
        json.dumps(annotation.get('ssf') or {}))
    (tok_dir / f'{stem}.sec.json').write_text(
        json.dumps(annotation.get('sec') or {}))

    split = tmp_path / 'split.txt'
    split.write_text(f'{stem}.json\n')

    # max_seq_len = len-1 → __getitem__ 走「短序列直接取全部」分支，
    # start=0、T=len-1，输入与推理侧前缀逐 token 对齐。
    ds = TokenDataset(str(split), data_dir=str(data_dir),
                      max_seq_len=max(1, len(tokens) - 1), use_lmdb=False)
    sample = ds[0]
    return {
        'func_sec_ids': sample['func_sec_ids'].tolist(),
        'func_bar_ids': sample['func_bar_ids'].tolist(),
        'func_beat_ids': sample['func_beat_ids'].tolist(),
        'input_ids': sample['input_ids'].tolist(),
    }


def _inference_channels(tk, tiny_model, tokens, annotation, *,
                        seed_bar_count=None, a1=None):
    """推理侧：`_build_inference_conditioning` 的三路 func 通道。"""
    from chopinote_model.generate import (
        GenerationParams, _build_inference_conditioning)

    if seed_bar_count is None:
        seed_bar_count = sum(1 for t in tokens if t == tk.bar_token_id)

    cond = _build_inference_conditioning(
        list(tokens), tk, tiny_model, a1, seed_bar_count, [0, 1],
        GenerationParams(), annotation, None)
    return {k: cond[k].tolist() for k in
            ('func_sec_ids', 'func_bar_ids', 'func_beat_ids')}


class _FakeA1:
    """最小 A1：段落 + bar 级和声规划（与真实 `A1DB` 同字段）。"""

    def __init__(self, sections, harmony):
        from chopinote_abc.database import SectionPlan

        self.sections = [
            SectionPlan(type=t, bars=b, key='C', cadence='IAC')
            for t, b in sections
        ]
        self.harmony = harmony
        self._reindex()

    def _reindex(self):
        bar = 0
        for sec in self.sections:
            sec.start_bar = bar
            bar += sec.bars

    def get_chord(self, bar):
        for c in self.harmony:
            if c.bar == bar:
                return c
        return None


def _make_a1(section_specs, chord_funcs):
    from chopinote_abc.database import ChordAtBar
    return _FakeA1(
        section_specs,
        [ChordAtBar(bar=i, func=f, inv='root')
         for i, f in enumerate(chord_funcs)],
    )


# ═══════════════════════════════════════════════════════════════════
#  1. 段落边界算法必须与标注侧同构
# ═══════════════════════════════════════════════════════════════════

@pytest.mark.parametrize('n_bars,offsets', [
    (6, [0, 5, 5, 9]),      # 两个 offset 落进同一小节 → 必须折叠
    (6, [0, 2, 3]),         # 落进同一小节 → 折叠
    (4, [0, 9999]),         # offset 越界 → 忽略
    (1, [0]),
    (6, None),              # 无段落信息 → 整曲一段
    (0, None),
])
def test_section_start_bars_matches_annotation_algorithm(tk, n_bars, offsets):
    """段落起始 bar 必须与 `compute_ssf_from_tokens` 逐步一致。

    `section_funcs[i]` 的 i 是 `tonic_fields[i]` 的下标，而后者由
    `compute_ssf_from_tokens` 按它自己算的 `section_start_bars` 切段产出。
    条件构造一旦用别的算法推段落序号，就会读到错位的段落标签。
    """
    from chopinote_model.func_conditions import section_start_bars
    from scripts.generate_ssf import compute_ssf_from_tokens

    tokens = _build_tokens(tk, n_bars)
    ours = section_start_bars(
        tokens, tk.bar_token_id, section_token_positions=offsets)
    ref = compute_ssf_from_tokens(
        tokens,
        {'section_token_positions': offsets} if offsets else None,
        TONIC_IDS={}, POSITION_IDS={})['section_start_bars']
    assert ours == ref, f'段落边界与标注侧不一致: {ours} vs {ref}'


def test_section_index_follows_start_bars_not_offset_count(tk):
    """段落序号按 bar 归属，而不是按 token offset 的出现次数。

    回归：旧训练侧实现直接数 `section_token_positions` 的出现次数当段落
    序号，多个 offset 落进同一小节时会多切出段落，`section_funcs[i]` 被
    读成别的段落的标签。
    """
    from chopinote_model.func_conditions import (
        section_index_per_bar, section_start_bars)

    tokens = _build_tokens(tk, 6)
    bar_offsets = [i for i, t in enumerate(tokens) if t == tk.bar_token_id]
    assert len(bar_offsets) == 6

    # bar 1 的 <Bar> 在 bar_offsets[1]；bar 0 的最后一个 token 在
    # bar_offsets[1] - 1。取这两个 offset → 两者都解析到 bar 1。
    offsets = [0, bar_offsets[1] - 1, bar_offsets[1]]
    starts = section_start_bars(
        tokens, tk.bar_token_id, section_token_positions=offsets)
    # 两个 offset 解析到同一小节 → 折叠成 2 个段落起点
    # （按「出现次数」当段落序号会得到 3 个段落，section_funcs 整体错位）
    assert len(starts) < len(offsets), '同一小节的多个 offset 未被折叠'
    assert starts == [0, 1]
    assert section_index_per_bar(6, starts) == [0, 1, 1, 1, 1, 1]


# ═══════════════════════════════════════════════════════════════════
#  2. 同一份输入 → 训练与推理逐 token 一致
# ═══════════════════════════════════════════════════════════════════

def test_same_input_produces_identical_conditions(tmp_path, tk, tiny_model):
    """同一份 Annotation 在 Dataset 与 Generation 中产出逐 token 相同的条件。

    这是本轮修复的核心断言：两条路径共用 `func_conditions.build_func_ids`
    后，编码表 / 段落边界 / 缺省值 / token 对齐不可能再漂移。
    """
    tokens = _build_tokens(tk, 8)
    annotation = _annotate(tokens, tk)

    train = _training_channels(tmp_path, tk, tokens, annotation)
    infer = _inference_channels(tk, tiny_model, tokens, annotation)

    T = len(train['input_ids'])
    for channel in ('func_sec_ids', 'func_bar_ids', 'func_beat_ids'):
        assert len(train[channel]) == T, f'{channel} 训练侧长度不对'
        assert len(infer[channel]) == len(tokens), f'{channel} 推理侧长度不对'
        assert train[channel] == infer[channel][:T], (
            f'{channel} 训练/推理不一致:\n'
            f'  train={train[channel]}\n  infer={infer[channel][:T]}')


def test_conditions_are_aligned_with_input_tokens(tmp_path, tk, tiny_model):
    """条件 ID 数量与位置必须与输入 token 逐位对齐。"""
    tokens = _build_tokens(tk, 8)
    annotation = _annotate(tokens, tk)
    train = _training_channels(tmp_path, tk, tokens, annotation)
    infer = _inference_channels(tk, tiny_model, tokens, annotation)

    T = len(train['input_ids'])
    assert train['input_ids'] == list(tokens[:T]), 'input_ids 与 token 流错位'
    for channel in ('func_sec_ids', 'func_bar_ids', 'func_beat_ids'):
        assert len(train[channel]) == T
        assert len(infer[channel]) == len(tokens)


def test_seed_section_conditions_are_restored(tmp_path, tk, tiny_model):
    """Seed 区的 `func_sec_ids` 必须来自 `seed_annotation.section_funcs`。

    回归：旧实现只从 A1 规划构建段落条件，而 `_section_info` 对 seed 区恒
    返回 0，于是整个 seed 区的 `func_sec_ids` 恒 0 —— 训练侧的段落功能条件
    在推理时完全丢失。
    """
    tokens = _build_tokens(tk, 8)
    annotation = _annotate(tokens, tk)

    section_funcs = annotation['func']['section_funcs']
    assert section_funcs, 'fixture 必须产出 section_funcs'
    expected_ids = {
        entry['section']: {'T': 1, 'SD': 2, 'D': 3, 'SDom': 4}.get(
            entry['func'], 0)
        for entry in section_funcs
    }
    assert any(v != 0 for v in expected_ids.values()), (
        'fixture 的 section_funcs 全为 non-func，断言无区分度')

    train = _training_channels(tmp_path, tk, tokens, annotation)
    infer = _inference_channels(tk, tiny_model, tokens, annotation)

    T = len(train['input_ids'])
    assert any(v != 0 for v in infer['func_sec_ids'][:T]), (
        'seed 区 func_sec_ids 恒 0 —— 段落条件未从 seed_annotation 恢复')
    assert train['func_sec_ids'] == infer['func_sec_ids'][:T]


def test_seed_bar_conditions_come_from_bar_funcs(tmp_path, tk, tiny_model):
    """Seed 区 bar 通道必须等于标注 `bar_funcs` 的逐 bar 展开。"""
    from chopinote_model.func_conditions import FUNC_NAME_TO_ID

    tokens = _build_tokens(tk, 8)
    annotation = _annotate(tokens, tk)
    bar_funcs = annotation['func']['bar_funcs']

    expected: list[int] = []
    bar = -1
    for tid in tokens:
        if tid == tk.bar_token_id:
            bar += 1
        expected.append(
            FUNC_NAME_TO_ID.get(bar_funcs[bar]['func'], 0) if bar >= 0 else 0)

    train = _training_channels(tmp_path, tk, tokens, annotation)
    infer = _inference_channels(tk, tiny_model, tokens, annotation)

    T = len(train['input_ids'])
    assert train['func_bar_ids'] == expected[:T]
    assert infer['func_bar_ids'][:T] == expected[:T]


# ═══════════════════════════════════════════════════════════════════
#  3. Beat 粒度：不允许用 bar 级条件伪装
# ═══════════════════════════════════════════════════════════════════

def test_beat_channel_is_position_granular_not_bar_copy(tmp_path, tk,
                                                       tiny_model):
    """beat 通道必须是真正的 (bar, position) 粒度，且两侧一致。

    回归：旧推理侧 `func_beat_ids = func_by_bar[b]`，把 bar 级条件复制到
    beat 位置 —— 模型在推理时看到的条件分布训练时从未出现过。
    """
    from chopinote_model.func_conditions import FUNC_NAME_TO_ID

    tokens = _build_tokens(tk, 8)
    annotation = _annotate(tokens, tk)
    beat_funcs = annotation['func']['beat_funcs']
    assert len(beat_funcs) >= 4, 'fixture 必须产出多个 beat 标注'

    beat_map = {
        (e['bar'], e['pos']): FUNC_NAME_TO_ID.get(e['func'], 0)
        for e in beat_funcs
    }

    expected: list[int] = []
    bar = -1
    pos = 0
    pos_map = {tk.encode_token(f'<Position {i}>'): i
               for i in range(tk.grid_size)}
    for tid in tokens:
        if tid == tk.bar_token_id:
            bar += 1
            pos = 0
        elif tid in pos_map:
            pos = pos_map[tid]
        expected.append(beat_map.get((bar, pos), 0) if bar >= 0 else 0)

    train = _training_channels(tmp_path, tk, tokens, annotation)
    infer = _inference_channels(tk, tiny_model, tokens, annotation)

    T = len(train['input_ids'])
    assert train['func_beat_ids'] == expected[:T]
    assert infer['func_beat_ids'][:T] == expected[:T]

    # 粒度断言：beat 通道必须**不等于** bar 通道的逐 bar 复制品。
    # 只要有一处 token 的 beat 值与所在 bar 的 bar 值不同，就证明该通道
    # 携带 (bar, position) 级信息而不是 bar 级的复制。
    assert train['func_beat_ids'] != train['func_bar_ids'], (
        'beat 通道与 bar 通道逐 token 相同 —— 退化成 bar 级复制')


def test_generated_region_beat_channel_is_not_bar_copy(tk, tiny_model):
    """生成区没有 beat 级规划时，`func_beat_ids` 必须是 0，不得填 bar 值。"""
    seed = _build_tokens(tk, 4)
    annotation = _annotate(seed, tk)
    seed_bars = 4
    generated = _build_tokens(tk, 4)

    # 生成区 token：直接追加（bar 序号接在 seed 之后）
    tokens = list(seed) + list(generated)
    a1 = _make_a1([('theme1', 4)], ['I', 'IV', 'V', 'I'])

    cond = _inference_channels(tk, tiny_model, tokens, annotation,
                               seed_bar_count=seed_bars, a1=a1)

    bar_of_token = []
    bar = -1
    for tid in tokens:
        if tid == tk.bar_token_id:
            bar += 1
        bar_of_token.append(max(0, bar))

    gen_idx = [i for i, b in enumerate(bar_of_token) if b >= seed_bars]
    assert gen_idx, 'fixture 必须包含生成区'
    assert all(cond['func_beat_ids'][i] == 0 for i in gen_idx), (
        '生成区 func_beat_ids 非 0 —— 用 bar 级条件伪装了 beat 级条件')
    # 反证：bar 通道在生成区确实有值，说明不是「整个条件都没接上」
    assert any(cond['func_bar_ids'][i] != 0 for i in gen_idx)


def test_generated_section_conditions_use_dominant_planned_func(tk,
                                                               tiny_model):
    """生成区段落条件取段内规划和弦的主导功能，而不是段首和弦。"""
    seed = _build_tokens(tk, 4)
    annotation = _annotate(seed, tk)
    tokens = list(seed) + list(_build_tokens(tk, 4))
    # 段内 4 小节：I, V, V, V → 主导是 D(3)，段首是 T(1)
    a1 = _make_a1([('theme1', 4)], ['I', 'V', 'V', 'V'])

    cond = _inference_channels(tk, tiny_model, tokens, annotation,
                               seed_bar_count=4, a1=a1)

    bar_of_token = []
    bar = -1
    for tid in tokens:
        if tid == tk.bar_token_id:
            bar += 1
        bar_of_token.append(max(0, bar))
    gen_idx = [i for i, b in enumerate(bar_of_token) if b >= 4]

    assert {cond['func_sec_ids'][i] for i in gen_idx} == {3}, (
        '生成区段落条件应为段内主导功能 D(3)')
    assert {cond['func_bar_ids'][i] for i in gen_idx} == {1, 3}


# ═══════════════════════════════════════════════════════════════════
#  4. 缺标注 fallback 两侧一致
# ═══════════════════════════════════════════════════════════════════

@pytest.mark.parametrize('annotation', [
    None,                                        # 完全无标注
    {},                                          # 空 dict
    {'func': {}},                                # func 标注为空
    {'func': {'version': 1, 'bar_funcs': [       # v1 schema → 视为无标注
        {'bar': 0, 'func': 'T'}]}},
])
def test_missing_annotation_falls_back_to_zero_on_both_sides(
        tmp_path, tk, tiny_model, annotation):
    """缺标注时两条路径都必须回落成全 0（PAD/未知），不能一侧有值一侧没值。"""
    tokens = _build_tokens(tk, 4)

    train = _training_channels(tmp_path, tk, tokens, annotation or {})
    infer = _inference_channels(tk, tiny_model, tokens, annotation)

    T = len(train['input_ids'])
    for channel in ('func_sec_ids', 'func_bar_ids', 'func_beat_ids'):
        assert all(v == 0 for v in train[channel]), f'训练侧 {channel} 非全 0'
        assert all(v == 0 for v in infer[channel][:T]), (
            f'推理侧 {channel} 非全 0')


def test_annotation_without_beat_funcs_keeps_beat_channel_zero(
        tmp_path, tk, tiny_model):
    """标注有 bar_funcs 但无 beat_funcs 时，beat 通道必须是 0 而非 bar 值。"""
    tokens = _build_tokens(tk, 4)
    annotation = {
        'func': {
            'version': 3,
            'section_funcs': [{'section': 0, 'func': 'T'}],
            'bar_funcs': [{'bar': b, 'func': 'T'} for b in range(4)],
            'beat_funcs': [],
        },
    }

    train = _training_channels(tmp_path, tk, tokens, annotation)
    infer = _inference_channels(tk, tiny_model, tokens, annotation)

    T = len(train['input_ids'])
    assert any(v != 0 for v in train['func_bar_ids']), 'bar 通道应有值'
    assert all(v == 0 for v in train['func_beat_ids'])
    assert all(v == 0 for v in infer['func_beat_ids'][:T]), (
        'beat 通道不得用 bar 值顶替')


# ═══════════════════════════════════════════════════════════════════
#  5. 编码表单一来源
# ═══════════════════════════════════════════════════════════════════

def test_dataset_and_generate_share_one_encoding_table():
    """dataset 的 `_FUNC_NAME_TO_ID` 与 generate 的分类器必须同源。

    回归：`generate._func_category` 曾自带一张罗马数字表，与标注侧的
    功能名表各写一份（且两边都没有对方），是「1/2/3/4 永远匹配不上」的
    根因。
    """
    from chopinote_model import dataset, func_conditions, generate

    assert dataset._FUNC_NAME_TO_ID is func_conditions.FUNC_NAME_TO_ID

    for name, expected in (('T', 1), ('SD', 2), ('D', 3), ('SDom', 4),
                           ('non-func', 0), (None, 0)):
        assert func_conditions.func_id_from_name(name) == expected

    # W2.3: 副属和弦归 SDom（与标注侧 SDom={V7/V, V7/ii, V7/IV, V7/vi} 同义），
    # 此前一律落 0（PAD），把规划器 bridge/episode 模板里的和声变化抹掉。
    for roman, expected in (('I', 1), ('iii', 1), ('IV', 2), ('ii', 2),
                            ('V', 3), ('vii°', 3), ('iv', 4), ('V/V', 4),
                            ('V/vi', 4), (None, 0)):
        assert generate._func_category(roman) == expected
        assert func_conditions.func_id_from_roman(roman) == expected


def test_id_space_matches_model_config():
    """所有条件 ID 必须落在 `n_func_types` 之内。"""
    from chopinote_model.config import ModelConfig
    from chopinote_model.func_conditions import (
        FUNC_NAME_TO_ID, N_FUNC_TYPES, NO_FUNC_ID)

    cfg = ModelConfig()
    assert cfg.n_func_types == N_FUNC_TYPES
    assert NO_FUNC_ID == 0
    assert max(FUNC_NAME_TO_ID.values()) < cfg.n_func_types
    assert cfg.use_func_section and cfg.use_func_bar and cfg.use_func_beat, (
        '三条通道默认开启，条件不一致会真实影响模型行为')


def test_expansion_helpers_do_not_leak_future_tokens(tk):
    """条件只依赖 token 自身的 (bar, position)，前缀切片不改变取值。

    推理侧每步只用当前前缀调用一次；seed 区的条件不能因为后续生成了多少
    token 而变化。
    """
    from chopinote_model.func_conditions import build_func_ids

    tokens = _build_tokens(tk, 8)
    annotation = _annotate(tokens, tk)
    full = build_func_ids(
        tokens, annotation['func'],
        section_start_bars_override=annotation['ssf'].get('section_start_bars'))

    prefix_len = len(tokens) // 2
    prefix = build_func_ids(
        tokens[:prefix_len], annotation['func'],
        section_start_bars_override=annotation['ssf'].get('section_start_bars'))

    for channel in ('func_sec_ids', 'func_bar_ids', 'func_beat_ids'):
        assert prefix[channel] == full[channel][:prefix_len], (
            f'{channel} 在前缀上与完整序列不一致 —— 条件泄漏了未来 token')

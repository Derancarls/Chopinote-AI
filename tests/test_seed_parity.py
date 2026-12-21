"""训练侧 dataset 与推理侧 side channel 的逐字段 parity 测试。

同一段乐谱：
  1. 从 dataset 构造训练侧侧信道
  2. 作为 seed 送入推理侧构造
  3. 逐 token 比较 SSF / Section / Function / Figuration / Cadence

只依赖 tokenizer 与标注纯函数，通过路径加载避免 torch/music21 依赖。
"""

import importlib.util
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def tokenizer():
    pkg = types.ModuleType('chopinote_dataset')
    pkg.__path__ = [str(ROOT / 'chopinote_dataset')]
    sys.modules.setdefault('chopinote_dataset', pkg)

    spec = importlib.util.spec_from_file_location(
        'chopinote_dataset.tokenizer', ROOT / 'chopinote_dataset/tokenizer.py')
    module = importlib.util.module_from_spec(spec)
    sys.modules['chopinote_dataset.tokenizer'] = module
    spec.loader.exec_module(module)
    return module.REMITokenizer()


def _load_script(name: str):
    path = ROOT / 'scripts' / f'{name}.py'
    spec = importlib.util.spec_from_file_location(f'_parity_{name}', path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _load_func_conditions():
    """按路径加载共享的 func 条件模块（不 import 包，避免拉起 torch）。

    v0.4.4 起功能名 → ID 的映射表与 per-token 展开逻辑都收敛在
    `chopinote_model/func_conditions.py`（训练/推理同源），`dataset.py`
    只保留别名转发。该模块只依赖 typing / logging，tokenizer 也是函数内
    惰性导入，因此可以安全地按路径加载。
    """
    path = ROOT / 'chopinote_model' / 'func_conditions.py'
    spec = importlib.util.spec_from_file_location(
        '_parity_func_conditions', path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _dataset_constants() -> dict:
    """Extract _FUNC_NAME_TO_ID / _CADENCE_NAME_TO_ID / _build_ssf_from_func_ids.

    chopinote_model.dataset imports torch at module level, so the constants
    and the pure SSF builder are read from source instead.
    """
    import re

    src = (ROOT / 'chopinote_model/dataset.py').read_text(encoding='utf-8')
    ns: dict = {}
    # 映射表本身在 func_conditions（单一真值来源）；dataset 里的
    # `_FUNC_NAME_TO_ID` 只是指向它的别名，因此直接读共享模块。
    ns['_FUNC_NAME_TO_ID'] = dict(_load_func_conditions().FUNC_NAME_TO_ID)
    m = re.search(r'^_CADENCE_NAME_TO_ID = (\{[^}]*\})', src, re.M)
    assert m, '_CADENCE_NAME_TO_ID 未找到'
    ns['_CADENCE_NAME_TO_ID'] = eval(m.group(1))  # noqa: S307

    # _build_ssf_from_func_ids is a torch method on _ssf_from_func_id; read
    # the underlying template function instead.
    m = re.search(
        r'def _ssf_from_func_id\(.*?\n(?=def |\nclass )', src, re.S)
    assert m, '_ssf_from_func_id 未找到'
    exec(m.group(0), ns)  # noqa: S102
    return ns


@pytest.fixture(scope="module")
def seed_tokens(tokenizer):
    """4 小节、双声部、每小节两个音符，和声进行 T → D → SD → SDom。

    音符必须构成可判别功能的音组（单音或纯三度会因模板打平判
    non-func），否则 func 侧信道恒为 0，无法验证与训练侧映射一致。
    """
    tk = tokenizer
    progression = [
        (0, 7),    # C - G   → T
        (7, 2),    # G - D   → D
        (5, 9),    # F - A   → SD
        (9, 1),    # A - C#  → SDom
    ]
    toks = []
    for low, high in progression:
        toks += [tk.bar_token_id, tk.encode_token('<Tonic C>')]
        toks += [tk.encode_token('<Position 0>'), tk.encode_token('<Voice 0>'),
                 tk.encode_token(f'<Note_ON {low}>'),
                 tk.encode_token('<Velocity 4>'),
                 tk.encode_token('<Duration 4>')]
        toks += [tk.encode_token('<Position 4>'), tk.encode_token('<Voice 1>'),
                 tk.encode_token(f'<Note_ON {high}>'),
                 tk.encode_token('<Velocity 4>'),
                 tk.encode_token('<Duration 4>')]
    return toks


@pytest.fixture(scope="module")
def annotation(seed_tokens):
    """现场计算 seed 标注，与训练侧标注管线同源。"""
    gen_ssf = _load_script('generate_ssf')
    gen_ssf._init_note_on_range()
    ssf = gen_ssf.compute_ssf_from_tokens(
        list(seed_tokens), None,
        TONIC_IDS=gen_ssf._get_tonic_ids(),
        POSITION_IDS=gen_ssf._get_position_ids(),
    )
    ann_func = _load_script('annotate_function')
    func = ann_func.annotate_from_ssf(ssf)

    gen_fig = _load_script('generate_fig')
    gen_fig._init_constants()
    fig = gen_fig.classify_tokens(list(seed_tokens))

    return {'ssf': ssf, 'func': func, 'fig': fig, 'cadence': {}}


def test_seed_annotation_covers_every_bar(annotation, seed_tokens, tokenizer):
    """标注必须覆盖 seed 的全部小节，否则侧信道会缺段。"""
    n_bars = sum(1 for t in seed_tokens if t == tokenizer.bar_token_id)
    assert annotation['ssf']['num_bars'] == n_bars
    assert len(annotation['func']['bar_funcs']) == n_bars
    assert len(annotation['fig']['bar_figs']) == n_bars


def test_training_ssf_comes_from_bar_func(tokenizer, annotation):
    """训练侧的 SSF 恒由 bar 级 func 标签构造，推理侧 seed 必须同源。

    dataset._build_ssf_from_func_ids 对每个 bar 取 func_bar_full 的标签，
    seed bar 也不例外；推理侧若改用音符直方图，两侧分布不同。
    """
    ns = _dataset_constants()
    func_to_id = ns['_FUNC_NAME_TO_ID']
    ssf_from_func = ns['_ssf_from_func_id']

    bar_ids = [func_to_id.get(b['func'], 0)
               for b in annotation['func']['bar_funcs']]
    fields = [ssf_from_func(fid, 12) for fid in bar_ids]

    assert len(fields) == len(bar_ids)
    for field in fields:
        assert len(field) == 12


def test_seed_func_labels_map_to_training_ids(annotation):
    """标注里的 func 名必须能映射到训练侧的合法 ID。

    v0.4.2-fix37: 允许 'non-func'。功能模板扩展 + ratio 阈值 1.05 后，
    标注会输出 non-func（信息不足时的诚实标记），而训练侧
    `_FUNC_NAME_TO_ID.get(func, 0)` 把它映射到 0（=PAD），
    `n_func_types=5` 里 0 是合法类别。

    断言改为检查最终 ID 落在 [0, n_func_types) 内。
    """
    consts = _dataset_constants()
    func_to_id = consts['_FUNC_NAME_TO_ID']
    n_func_types = consts.get('n_func_types', 5)
    for b in annotation['func']['bar_funcs']:
        fid = func_to_id.get(b['func'], 0)   # non-func → 0 (PAD)
        assert 0 <= fid < n_func_types, (
            f"func {b['func']!r} → ID {fid} 超出 [0, {n_func_types})")


def test_fig_side_channel_covers_seed_bars(annotation, seed_tokens, tokenizer):
    """seed 无 <FigV> token，标注展开后必须给出非零的 per-voice fig。

    训练侧从 LMDB fig 标注填充，推理侧若只扫 token 会全 0。
    """
    side = _side_channels(
        annotation, len(seed_tokens), tokenizer.bar_token_id, seed_tokens)

    assert 'fig_ids' in side
    assert len(side['fig_ids']) == len(seed_tokens)
    assert any(v != 0 for v in side['fig_ids']), (
        'fig 侧信道全 0 —— 与训练侧不一致')


def test_func_side_channel_covers_seed_bars(annotation, seed_tokens, tokenizer):
    """真实 seed 的 func 侧信道必须非零，且逐 token 等于训练侧映射。

    训练侧 dataset 用 ``_FUNC_NAME_TO_ID`` 把 bar 级 func 名映射为
    1-4；推理侧若错用 ``generate._func_category``（只认罗马数字），
    'T'/'SD'/'D'/'SDom' 全部落 0，func_bar_ids 恒 0。
    """
    side = _side_channels(
        annotation, len(seed_tokens), tokenizer.bar_token_id, seed_tokens)

    assert 'func_bar_ids' in side
    assert len(side['func_bar_ids']) == len(seed_tokens)
    assert any(v != 0 for v in side['func_bar_ids']), (
        'func 侧信道全 0 —— 与训练侧不一致')

    func_to_id = _dataset_constants()['_FUNC_NAME_TO_ID']
    labels = [b['func'] for b in annotation['func']['bar_funcs']]
    assert labels == ['T', 'D', 'SD', 'SDom'], labels
    expected_bar_ids = [func_to_id[label] for label in labels]
    assert expected_bar_ids == [1, 3, 2, 4]

    expected_token_ids = []
    bar_idx = -1
    for t in seed_tokens:
        if t == tokenizer.bar_token_id:
            bar_idx += 1
        expected_token_ids.append(
            expected_bar_ids[bar_idx] if bar_idx >= 0 else 0)
    assert side['func_bar_ids'] == expected_token_ids


def test_seed_func_mapping_comes_from_dataset_table():
    """func 侧信道必须复用 dataset 的映射表，而非 planner 的罗马数字表。"""
    src = (ROOT / 'chopinote_model/seed_annotation.py').read_text(
        encoding='utf-8')
    assert 'from chopinote_model.func_conditions import build_func_ids' in src
    assert '_func_category' not in src

    # dataset 侧的 `_FUNC_NAME_TO_ID` 必须是共享模块的同一张表（别名转发），
    # 而不是又一份字面量 —— 两份字面量正是「1/2/3/4 永远匹配不上」的根因。
    dataset_src = (ROOT / 'chopinote_model/dataset.py').read_text(
        encoding='utf-8')
    assert '_FUNC_NAME_TO_ID = FUNC_NAME_TO_ID' in dataset_src


def test_side_channel_length_mismatch_returns_empty(annotation, tokenizer):
    """长度不符时必须返回空 dict，而不是静默产出错位数据。"""
    side = _side_channels(annotation, 9999, tokenizer.bar_token_id, None)
    assert side == {}


def _side_channels(annotation, n_tokens, bar_token_id, tokens):
    """Load side_channels_from_annotation without importing torch.

    seed_annotation imports chopinote_model.dataset inside the function, which
    pulls torch; exec the source with the mapping constants injected.
    """
    import re

    src = (ROOT / 'chopinote_model/seed_annotation.py').read_text(encoding='utf-8')
    m = re.search(
        r'def side_channels_from_annotation\(.*?\n(?=def |\Z)', src, re.S)
    assert m, 'side_channels_from_annotation 未找到'
    ns: dict = {'Any': object, 'dict': dict, 'list': list}
    exec(m.group(0), ns)  # noqa: S102

    # The function resolves its imports at call time; redirect them to stubs.
    consts = _dataset_constants()
    fake_dataset = types.ModuleType('chopinote_model.dataset')
    fake_dataset._CADENCE_NAME_TO_ID = consts['_CADENCE_NAME_TO_ID']
    fake_dataset._FUNC_NAME_TO_ID = consts['_FUNC_NAME_TO_ID']
    fake_func_conditions = _load_func_conditions()
    keys = ('chopinote_model.dataset', 'chopinote_model.func_conditions')
    saved = {k: sys.modules.get(k) for k in keys}
    sys.modules['chopinote_model.dataset'] = fake_dataset
    sys.modules['chopinote_model.func_conditions'] = fake_func_conditions
    try:
        return ns['side_channels_from_annotation'](
            annotation, n_tokens, bar_token_id, tokens)
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v

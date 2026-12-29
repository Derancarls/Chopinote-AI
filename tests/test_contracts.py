"""Pure-Python regression tests: no torch / music21 required.

These cover the annotation-schema and token-contract invariants that are the
most likely silent breakages, and they run on a bare Python install so CI can
gate them without a GPU or a multi-minute dependency install.
"""

import pytest


def _load_script(name):
    """Import a standalone script under scripts/ by path.

    scripts/ is not a package, and these scripts import chopinote_* lazily
    inside main(), so loading by path works regardless of the working
    directory.
    """
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parent.parent / 'scripts' / f'{name}.py'
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_bar_indexed_consumers_reject_token_only_ssf_schema():
    """A schema without section_start_bars must fail loudly, not silently.

    Reading section_boundaries (TOKEN offsets) as bar indices collapsed every
    bar into section 0, so multi-section harmony annotation degraded to a
    single section without raising.
    """
    for name in ('annotate_function', 'audit_fig_func_sample', 'audit_ssf_sample'):
        module = _load_script(name)
        with pytest.raises(ValueError, match='section_start_bars'):
            module._section_start_bars({
                'tonic_fields': [[0.0] * 12, [1.0] + [0.0] * 11],
                'section_boundaries': [0, 400],
                'local_fields': {},
                'beat_fields': {},
            })


def test_bar_indexed_consumers_map_bars_to_the_right_section():
    """With section_start_bars present, later bars must reach later sections.

    beat_fields carries an EMPTY dict per bar: that fixes num_bars at 4 while
    leaving bar_ssf derived from the TonicField selected by section_start_bars
    (annotate_function only overrides bar_ssf when a bar has beat values).
    A fixture with populated beat_fields would bypass the lookup entirely and
    make this assertion pass with the bug reintroduced.
    """
    module = _load_script('annotate_function')

    tonic_0 = [0.0] * 12                      # no peak -> non-func
    # v0.4.2-fix37: 用完整 C 大三和弦（C-E-G）而非单峰。
    #
    # 功能模板扩展后（每个功能含调内多个级数），单个根音峰在 T/SD/SDom
    # 之间相似度相同（都是 0.577），ratio=1.0 → 判 non-func。这个 fixture
    # 的目的是验证 bar → section 的映射（后两个 bar 必须走 section 1），
    # 需要 section 1 的场能明确分类。
    tonic_1 = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]
    ssf = {
        'schema_version': 3,
        'tonic_fields': [tonic_0, tonic_1],
        'section_boundaries': [0, 400],       # token offsets — must be ignored
        'section_start_bars': [0, 2],         # bar indices
        'local_fields': {},
        'beat_fields': {'0': {}, '1': {}, '2': {}, '3': {}},
    }

    result = module.annotate_from_ssf(ssf)
    assert [entry['func'] for entry in result['bar_funcs']] == [
        'non-func', 'non-func', 'T', 'T',
    ]

    # Mutation check: collapsing every bar into section 0 (what comparing
    # token offsets against bar numbers produces) must change the outcome.
    collapsed = module.annotate_from_ssf({**ssf, 'section_start_bars': [0, 400]})
    assert [entry['func'] for entry in collapsed['bar_funcs']] == ['non-func'] * 4

    assert module._section_start_bars({'section_start_bars': [0, 2]}) == [0, 2]


def test_annotate_function_covers_trailing_rest_only_bars():
    """num_bars must come from the piece, not from the highest field key.

    Trailing bars that contain only rests have no beat_fields / local_fields
    entry, so deriving num_bars from those keys silently dropped them and the
    dataset filled the gap with "unknown".
    """
    generate_ssf = _load_script('generate_ssf')
    annotate_function = _load_script('annotate_function')

    # W4.3: SSF 计算实现已移入 chopinote_model.ssf，Note_ON id 范围常量也
    # 随之搬过去 —— 必须 patch 函数真正读取的那个模块。
    from chopinote_model import ssf as _ssf_mod
    _saved_range = (_ssf_mod._NOTE_ON_MIN, _ssf_mod._NOTE_ON_MAX,
                    _ssf_mod._NOTE_ON_ZERO)
    _ssf_mod._NOTE_ON_MIN = 197
    _ssf_mod._NOTE_ON_MAX = 317
    _ssf_mod._NOTE_ON_ZERO = 257

    # 6 bars: bars 0-3 carry notes, bars 4-5 are rest-only.
    bar = 4
    note = 197  # <Note_ON 0>
    third = 201  # <Note_ON 4>
    fifth = 204  # <Note_ON 7>
    ids = [bar, note, third, fifth] * 4 + [bar, bar]

    ssf = generate_ssf.compute_ssf_from_tokens(
        ids, {'section_token_positions': [0]},
        TONIC_IDS={}, POSITION_IDS={})

    assert ssf['num_bars'] == 6
    assert sorted(ssf['beat_fields']) == ['0', '1', '2', '3']

    result = annotate_function.annotate_from_ssf(ssf)
    assert len(result['bar_funcs']) == 6
    # 常量是模块级状态：测完必须还原，否则污染后续所有 SSF 计算
    (_ssf_mod._NOTE_ON_MIN, _ssf_mod._NOTE_ON_MAX,
     _ssf_mod._NOTE_ON_ZERO) = _saved_range



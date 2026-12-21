"""v0.4.4 全局一致性审查的回归测试。

覆盖本次审查修复的跨包一致性缺陷：
1. `_relative_key` 返回词表升号主音名，降号调 seed 不再让框架出现 `<MASK>`；
2. CLI 前缀条件（--condition-* / --preset）覆盖 seed 自身元数据；
3. `_detect_seed_key` 与 planner 的前缀优先语义一致（含 --target-key）；
4. CLI 两个 stage3 调用点经 `_gen_params_from` 透传全部参数（abc_switches 此前
   只作形参接收、未写入 params，导致 8 个 ABC 开关静默失效）；
5. stage3 采样处 `rest_penalty` 真正生效；
6. Config 校验与 CLI `--section-form` choices 同步。
"""

import pytest


def _tokenize(tokenizer, names):
    out = []
    for name in names:
        if name == '<Bar>':
            out.append(tokenizer.bar_token_id)
        else:
            out.append(tokenizer.encode_token(name))
    return out


def _meta_seed(tokenizer):
    """3/4、90 BPM、Program 0 的一小节 seed（含 Bar 前的空前缀）。"""
    return _tokenize(tokenizer, [
        '<Bar>', '<Tonic C>', '<TimeSig 3/4>', '<Tempo 90>', '<Program 0>',
    ])


# ═══════════════════════════════════════════════════════════════════
#  1. 调性名归一化（降号 → 词表升号）
# ═══════════════════════════════════════════════════════════════════

def test_normalize_tonic_name_covers_flat_and_minor_forms():
    from chopinote_dataset.tokenizer import normalize_tonic_name

    assert normalize_tonic_name('Bb') == 'A#'
    assert normalize_tonic_name('Eb') == 'D#'
    assert normalize_tonic_name('Am') == 'A'
    assert normalize_tonic_name('F#m') == 'F#'
    assert normalize_tonic_name('G-') == 'F#'
    assert normalize_tonic_name('C') == 'C'
    assert normalize_tonic_name('H') is None
    assert normalize_tonic_name(None) is None


def test_relative_key_always_returns_vocab_tonic():
    pytest.importorskip('music21')  # chopinote_abc/__init__ 经 scoring→parser 拉 music21
    from chopinote_abc.planner import _relative_key
    from chopinote_dataset.tokenizer import REMITokenizer

    vocab = set(REMITokenizer.TONIC_NAMES)
    for key in ('C', 'G', 'D', 'A', 'E', 'B', 'F#', 'C#', 'F',
                'Bb', 'Eb', 'Ab', 'Db', 'Gb', 'Cb',
                'Am', 'Em', 'Bm', 'F#m', 'Dm', 'Gm', 'Cm', 'Fm',
                'A#', 'D#', 'G#', 'G-'):
        assert _relative_key(key) in vocab, f'{key} → {_relative_key(key)} 不在词表'


def test_flat_seed_framework_has_no_mask():
    """F 大调 seed 的 development 段用降号关系调（Bb），修复前会变成 MASK。"""
    pytest.importorskip('music21')
    from chopinote_abc.database import A1DB
    from chopinote_abc.planner import plan_structure
    from chopinote_dataset.tokenizer import REMITokenizer

    tk = REMITokenizer()
    seed = _tokenize(tk, [
        '<Bar>', '<Tonic F>', '<TimeSig 3/4>', '<Tempo 90>', '<Program 0>',
    ])
    sections = plan_structure(seed, tk, 10, 'free', 1)
    assert any(sec.key == 'A#' for sec in sections), \
        f'development 段应转到词表升号名 A#（等音 Bb），实际 {[s.key for s in sections]}'
    a1 = A1DB(sections)
    framework = [tk.decode_token(t) for t in a1.build_framework(tk, [0], 1)]
    assert '<MASK>' not in framework, '框架 token 中不应出现 MASK'
    tonics = {t for t in framework if t.startswith('<Tonic')}
    assert tonics <= {f'<Tonic {k}>' for k in REMITokenizer.TONIC_NAMES}


# ═══════════════════════════════════════════════════════════════════
#  2. 前缀条件覆盖 seed 元数据
# ═══════════════════════════════════════════════════════════════════

def test_plan_structure_prefix_conditions_override_seed_metadata():
    """CLI --condition-key/time/tempo 与 --preset 把控制 token 放在 seed 前。

    修复前 `plan_structure` 扫描整个 seed 取最后一个 Tonic/TimeSig/Tempo，
    seed 自身的值总会盖掉前缀条件，导致 --condition-* 写而不读。
    """
    pytest.importorskip('music21')
    from chopinote_abc.planner import plan_structure
    from chopinote_dataset.tokenizer import REMITokenizer

    tk = REMITokenizer()
    seed = _tokenize(tk, [
        '<Tonic G>', '<TimeSig 6/8>', '<Tempo 60>', '<Program 0>',
    ]) + _meta_seed(tk)
    sections = plan_structure(seed, tk, 10, 'aba', 1)
    assert sum(s.bars for s in sections) == 9
    assert all(s.key == 'G' for s in sections), [s.key for s in sections]
    assert all(s.time_signature == '6/8' for s in sections)
    assert all(s.tempo == 60 for s in sections)
    assert all(s.programs == [0] for s in sections)


def test_plan_structure_without_prefix_keeps_seed_metadata():
    pytest.importorskip('music21')
    from chopinote_abc.planner import plan_structure
    from chopinote_dataset.tokenizer import REMITokenizer

    tk = REMITokenizer()
    sections = plan_structure(_meta_seed(tk), tk, 10, 'free', 1)
    # free = theme1 / development / coda：首末段跟随 seed 的 C，development 转属调 G
    assert [s.type for s in sections] == ['theme1', 'development', 'coda']
    assert [s.key for s in sections] == ['C', 'G', 'C']
    assert all(s.time_signature == '3/4' for s in sections)
    assert all(s.tempo == 90 for s in sections)


# ═══════════════════════════════════════════════════════════════════
#  3. 推理侧调性检测：前缀优先（含 --target-key）
# ═══════════════════════════════════════════════════════════════════

def test_detect_seed_key_prefers_prefix_tonic():
    pytest.importorskip('torch')
    from chopinote_dataset.tokenizer import REMITokenizer
    from chopinote_model.generate import _detect_seed_key

    tk = REMITokenizer()
    seed = _meta_seed(tk)
    assert _detect_seed_key(seed, tk) == 'C'

    target = _tokenize(tk, ['<Tonic G>']) + seed
    assert _detect_seed_key(target, tk) == 'G', '--target-key 前缀应优先于 seed 调性'

    cond_and_target = _tokenize(tk, ['<Tonic A>', '<Tonic G>']) + seed
    assert _detect_seed_key(cond_and_target, tk) == 'G', \
        'target-key 位于条件之后，应取前缀最后一个 Tonic'


# ═══════════════════════════════════════════════════════════════════
#  4. CLI → stage3 参数透传
# ═══════════════════════════════════════════════════════════════════

def test_gen_params_from_passes_all_sampling_and_abc_fields():
    pytest.importorskip('torch')
    from chopinote_cli.main import _gen_params_from

    params = {
        'temperature': 1.2, 'top_k': 30, 'complexity': 7.0,
        'rest_penalty': 2.5, 'key_bias_strength': 3.0,
        'max_polyphony': 6, 'lock_key': False, 'lock_time': False,
        'lock_tempo': False, 'lock_program': False,
        'prog_switch_strength': 2.0, 'prog_switch_interval': 8,
        'affect_bias': True,
        'abc_switches': {
            'use_theory_bans': False, 'use_range_bans': False,
            'use_contour_bias': True, 'use_motif_guidance': True,
            'use_motif_transform': True, 'use_dramatic_curve': True,
            'use_cadence_boost': True, 'use_note_on_range': True,
        },
    }
    gp = _gen_params_from(params)
    assert gp.temperature == 1.2 and gp.top_k == 30
    assert gp.complexity == 7.0 and gp.rest_penalty == 2.5
    assert gp.key_bias_strength == 3.0 and gp.max_polyphony == 6
    assert gp.lock_key is False and gp.lock_time is False
    assert gp.lock_tempo is False and gp.lock_program is False
    assert gp.prog_switch_strength == 2.0 and gp.prog_switch_interval == 8
    assert gp.use_affect_bias is True
    assert gp.use_theory_bans is False and gp.use_range_bans is False
    assert gp.use_contour_bias is True and gp.use_motif_guidance is True
    assert gp.use_motif_transform is True and gp.use_dramatic_curve is True
    assert gp.use_cadence_boost is True and gp.use_note_on_range is True


def test_prompt_params_stores_abc_switches():
    """prompt_params 必须把 abc_switches 写回 params，否则 CLI 开关静默失效。"""
    import ast
    from pathlib import Path

    src = (Path(__file__).resolve().parent.parent
           / 'chopinote_cli' / 'main.py').read_text(encoding='utf-8')
    tree = ast.parse(src)
    fn = next(n for n in tree.body
              if isinstance(n, ast.FunctionDef) and n.name == 'prompt_params')
    assigned = set()
    for node in ast.walk(fn):
        if (isinstance(node, ast.Assign)
                and isinstance(node.targets[0], ast.Subscript)
                and isinstance(node.targets[0].slice, ast.Constant)):
            assigned.add(node.targets[0].slice.value)
    assert 'abc_switches' in assigned, 'prompt_params 未把 abc_switches 写入 params'


# ═══════════════════════════════════════════════════════════════════
#  5. rest_penalty 在 stage3 采样处生效
# ═══════════════════════════════════════════════════════════════════

def test_rest_penalty_reduces_rests_in_stage3():
    pytest.importorskip('torch')
    import torch
    from chopinote_dataset.tokenizer import REMITokenizer
    from chopinote_model.config import ModelConfig
    from chopinote_model.generate import GenerationParams, stage3_iterative_generate
    from chopinote_model.model import MusicTransformer

    tk = REMITokenizer()
    rest_id = tk.encode_token('<Rest>')

    class RestHappyModel(MusicTransformer):
        def forward(self, input_ids, kv_caches=None, **kw):
            out = torch.zeros(input_ids.shape[0], input_ids.shape[1],
                              self.config.vocab_size)
            out[:, :, rest_id] = 5.0
            return out

    torch.manual_seed(0)
    cfg = ModelConfig(vocab_size=tk.vocab_size, d_model=32, n_layers=1,
                      n_heads=4, d_ff=64, max_seq_len=512, dropout=0.0)
    model = RestHappyModel(cfg).eval()

    seed = [tk.bos_token_id]
    for _ in range(2):
        seed += [tk.bar_token_id, tk.encode_token('<Tonic C>'),
                 tk.encode_token('<TimeSig 4/4>')]
        for pos in (0, 8):
            for v in (0, 3):
                seed += [tk.encode_token(f'<Position {pos}>'),
                         tk.encode_token(f'<Voice {v}>'),
                         tk.encode_token('<Note_ON 0>'),
                         tk.encode_token('<Velocity 4>'),
                         tk.encode_token('<Duration 8>')]

    def _rests(penalty):
        gp = GenerationParams(temperature=1.0, top_k=20,
                              rest_penalty=penalty,
                              use_theory_bans=False, use_range_bans=False)
        torch.manual_seed(1234)
        toks, _ = stage3_iterative_generate(
            model, tk, list(seed), max_bars=4,
            base_temperature=1.0, top_k=20, gen_params=gp)
        return sum(1 for t in toks
                   if tk.decode_token(t).startswith(tk.REST))

    assert _rests(0.0) > 0, '桩模型应采样出 Rest'
    assert _rests(10.0) == 0, 'rest_penalty=10 应完全压掉 Rest'


# ═══════════════════════════════════════════════════════════════════
#  6. Config 校验与 CLI choices 同步
# ═══════════════════════════════════════════════════════════════════

def test_config_validate_accepts_free_and_variation_forms():
    pytest.importorskip('yaml')
    from chopinote_cli.config import Config

    for form in ('free', 'theme_variations', 'theme-variations',
                 'sonata', 'rondo', 'aba', 'binary'):
        errors = Config(section_form=form).validate()
        assert not any('section_form' in e for e in errors), (form, errors)
    assert any('section_form' in e
               for e in Config(section_form='bogus').validate())


def test_config_validate_accepts_flat_and_minor_target_key():
    pytest.importorskip('yaml')
    from chopinote_cli.config import Config

    for key in ('C', 'G', 'Am', 'Bb', 'F#m', 'G-'):
        errors = Config(target_key=key).validate()
        assert not any('target_key' in e for e in errors), (key, errors)
    assert any('target_key' in e for e in Config(target_key='H').validate())


def test_cli_section_form_choices_match_config_forms():
    """argparse choices 与 Config.valid_forms 不得再漂移。"""
    import ast
    import re
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    src = (root / 'chopinote_cli' / 'main.py').read_text(encoding='utf-8')
    tree = ast.parse(src)
    choices = None
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == 'add_argument'
                and node.args and isinstance(node.args[0], ast.Constant)
                and node.args[0].value == '--section-form'):
            for kw in node.keywords:
                if kw.arg == 'choices':
                    choices = {e.value for e in kw.value.elts}
    assert choices is not None, '未找到 --section-form choices'
    cfg_src = (root / 'chopinote_cli' / 'config.py').read_text(encoding='utf-8')
    block = re.search(r'valid_forms\s*=\s*\{(.*?)\}', cfg_src, re.S)
    assert block, '未找到 valid_forms'
    valid_forms = set(re.findall(r"'([^']+)'", block.group(1)))
    assert valid_forms <= choices, (
        f'config 允许的曲式未在 CLI choices 中: {valid_forms - choices}')

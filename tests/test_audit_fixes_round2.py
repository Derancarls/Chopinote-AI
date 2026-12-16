"""v0.4.2-fix25/26 — GPT 全局审查发现的 7 项修复。

覆盖：
  P1-1 段落边界从 LMDB 侧信道读取（见 test_ssf_tonic_section_cache.py）
  P1-2 IncrementalSSF 真实复杂度标注（见 bench_ssf_perf.py 场景 C）
  P1-3 voice/position 预计算（见 test_voice_position_precompute.py）
  P1-4 batch_evaluate 传 gen_params
  P2-1 SSF 缓存有界 LRU
  P2-2 变拍号检测
  P2-3 评分失败标记 invalid
"""

import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def _src(rel: str) -> str:
    return (ROOT / rel).read_text(encoding='utf-8')


# ═══════════════════════════════════════════════════════════════════
#  P1-4: batch_evaluate 必须真的把开关传进生成器
# ═══════════════════════════════════════════════════════════════════

def test_batch_evaluate_passes_gen_params():
    """batch_evaluate 必须显式构造并传入 gen_params。

    修复前调用 stage3_iterative_generate 只传了 5 个显式参数，没有
    gen_params —— 而 _GEN_OVERRIDE_KEYS 声明的十几个 ABC 开关全部通过
    GenerationParams 读取。结果是 suite 里打开这些开关，评测时它们仍然
    是默认关闭，消融跑出来的两个配置其实是同一个。
    """
    src = _src('scripts/train/batch_evaluate.py')
    assert 'gen_params=_gp' in src, 'batch_evaluate 未传 gen_params'
    assert '_build_generation_params' in src, '缺少 GenerationParams 构造'


def test_batch_evaluate_gen_override_keys_complete():
    """_GEN_OVERRIDE_KEYS 必须包含 GenerationParams 的可调字段。"""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        'be_under_test', ROOT / 'scripts' / 'train' / 'batch_evaluate.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    keys = mod._GEN_OVERRIDE_KEYS
    for required in ('temperature', 'max_bars',
                     'use_contour_bias', 'use_motif_guidance',
                     'use_dramatic_curve', 'use_affect_bias',
                     'use_motif_transform', 'use_cadence_boost',
                     'use_theory_bans'):
        assert required in keys, f'_GEN_OVERRIDE_KEYS 缺少 {required}'


def test_build_generation_params_applies_switches():
    """ABC 开关必须真的落到 GenerationParams 上。"""
    pytest.importorskip('torch')
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        'be_under_test2', ROOT / 'scripts' / 'train' / 'batch_evaluate.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    gen = {'form': 'sonata', 'max_retries': 1, 'top_k': 20,
           'use_contour_bias': True, 'use_motif_guidance': True,
           'use_affect_bias': True}
    gp = mod._build_generation_params(gen, 1.1, 32)

    assert gp.temperature == 1.1
    assert gp.use_contour_bias is True, 'contour_bias 开关未生效'
    assert gp.use_motif_guidance is True, 'motif_guidance 开关未生效'
    assert gp.use_affect_bias is True, 'affect_bias 开关未生效'


# ═══════════════════════════════════════════════════════════════════
#  P2-1: SSF 缓存有界
# ═══════════════════════════════════════════════════════════════════

def test_ssf_cache_is_bounded_lru():
    """SSF 缓存必须是有界 LRU，不能无限增长。"""
    src = _src('chopinote_model/dataset.py')
    assert 'OrderedDict' in src or 'LRU' in src
    assert 'move_to_end' in src, '缺少 LRU 命中刷新'
    assert 'popitem(last=False)' in src, '缺少容量淘汰'


def test_ssf_cache_capacity_configurable():
    """缓存容量必须可配置（默认 64）。"""
    src = _src('chopinote_model/dataset.py')
    assert '_ssf_cache_capacity' in src
    assert '64' in src


# ═══════════════════════════════════════════════════════════════════
#  P2-2: 变拍号检测
# ═══════════════════════════════════════════════════════════════════

def test_variable_timesig_warns():
    """序列含多种拍号时必须告警，而不是静默算错坐标。"""
    import warnings

    from chopinote_dataset.tokenizer import REMITokenizer
    from scripts.generate_ssf import compute_ssf_causal

    tk = REMITokenizer()
    toks = [tk.bos_token_id,
            tk.bar_token_id, tk.encode_token('<Tonic C>'),
            tk.encode_token('<TimeSig 4/4>'),
            tk.bar_token_id, tk.encode_token('<Tonic C>'),
            tk.encode_token('<TimeSig 6/8>')]

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        compute_ssf_causal(toks)
    assert any('拍号' in str(w.message) for w in caught), (
        '变拍号未被检测/告警')


def test_single_timesig_no_warning():
    """单一拍号不应告警（避免噪声）。"""
    import warnings

    from chopinote_dataset.tokenizer import REMITokenizer
    from scripts.generate_ssf import compute_ssf_causal

    tk = REMITokenizer()
    toks = [tk.bos_token_id,
            tk.bar_token_id, tk.encode_token('<Tonic C>'),
            tk.encode_token('<TimeSig 4/4>'),
            tk.bar_token_id, tk.encode_token('<Tonic C>'),
            tk.encode_token('<TimeSig 4/4>')]

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        compute_ssf_causal(toks)
    assert not any('拍号' in str(w.message) for w in caught)


# ═══════════════════════════════════════════════════════════════════
#  P2-3: 评分失败不能伪装成有效分数
# ═══════════════════════════════════════════════════════════════════

def test_scoring_failure_marked_invalid():
    """评分失败必须标记 invalid，不能赋 0.3 这种「看起来正常」的分数。"""
    src = _src('scripts/train/batch_evaluate.py')
    assert 'total_score = 0.3' not in src, (
        '仍把评分失败赋成 0.3 —— 会被算进平均分')
    assert 'score_invalid' in src, '缺少 invalid 标记'
    assert 'evaluate_generation 异常' in src or 'invalid' in src.lower()


def test_invalid_results_excluded_from_summary():
    """无效结果必须被汇总排除（走 error 字段）。"""
    src = _src('scripts/train/batch_evaluate.py')
    # 汇总用 r.error is None 过滤
    assert 'r.error is None' in src
    # 且 score_invalid 会写进 error
    assert 'score_invalid' in src and 'error=' in src


# ═══════════════════════════════════════════════════════════════════
#  B1: 音域死字段接线
# ═══════════════════════════════════════════════════════════════════

def test_range_bans_fills_out_of_range():
    """out_of_range 此前是死字段（有 setter 无调用），现在必须填充。"""
    pytest.importorskip('torch')
    from chopinote_abc.decision import BHardBans
    from chopinote_dataset.tokenizer import REMITokenizer
    from chopinote_model.generate import _apply_range_bans

    tk = REMITokenizer()
    hb = BHardBans()
    assert not hb.out_of_range, '初始应为空'

    # 大钢琴音域 21-108，主音 C4=60
    _apply_range_bans(hb, tk, tonic_midi=60, program=0)
    assert hb.out_of_range, 'out_of_range 仍为空 —— 死字段没接上'
    assert hb.has_bans()


def test_range_bans_allow_in_range_notes():
    """音域内的音符不能被误禁。"""
    pytest.importorskip('torch')
    from chopinote_abc.decision import BHardBans
    from chopinote_dataset.tokenizer import REMITokenizer
    from chopinote_model.generate import _apply_range_bans

    tk = REMITokenizer()
    hb = BHardBans()
    _apply_range_bans(hb, tk, tonic_midi=60, program=0)

    for iv, name in ((0, 'C4'), (48, 'C8'), (-39, 'A0')):
        tid = tk.encode_token(f'<Note_ON {iv}>')
        assert tid not in hb.out_of_range, f'{name} 在音域内却被禁'

    # C9 (interval 60) = MIDI 120，超出 108
    tid_out = tk.encode_token('<Note_ON 60>')
    assert tid_out in hb.out_of_range, 'C9 超界却未被禁'


def test_range_bans_switch_exists():
    """必须有开关能关闭音域约束。"""
    src = _src('chopinote_model/generate.py')
    assert 'use_range_bans' in src
    assert '_apply_range_bans' in src

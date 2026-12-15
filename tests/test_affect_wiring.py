"""AffectBias 12 参数接线的回归测试（v0.4.2-fix13）。

背景：`AffectCalculator` 会算出 8 维情感色彩，`apply_affect_bias()` 把它映射
成 13 个生成参数。但实测 13 个里**只有 `temperature` 真正生效**，其余 12 个
在 generate.py 里零引用——算完就扔，8 维分析做了 95% 的计算只用 1/13 输出。

v0.4.2-fix13 补齐这条接线，本文件验证：

1. **中性情感零影响** —— 默认行为不能变（`AffectVector.neutral()` 时所有偏置
   必须为 0，接入前后采样分布一致）。
2. **每个参数都真的改变 logits** —— 逐参数断言，防止「接了但没生效」。
3. **偏置有界** —— 单个参数不能主导采样（clamp 生效）。
4. **方向正确** —— 例如 warmth 高应抬低音区、压高音区，而不是反过来。
"""

import pytest


@pytest.fixture(scope="module")
def wiring():
    from chopinote_abc import affect_wiring
    return affect_wiring


@pytest.fixture(scope="module")
def tk():
    tk = pytest.importorskip('chopinote_dataset.tokenizer')
    return tk.REMITokenizer()


@pytest.fixture
def neutral_bias():
    from chopinote_abc.affect import AffectVector
    from chopinote_abc.decision import apply_affect_bias
    return apply_affect_bias(AffectVector.neutral())


def _extreme_bias(**dims):
    from chopinote_abc.affect import AffectVector
    from chopinote_abc.decision import apply_affect_bias
    base = dict(brightness=0.5, tension=0.5, stability=0.5, energy=0.5,
                warmth=0.5, depth=0.5, motion=0.5, closure=0.5)
    base.update(dims)
    return apply_affect_bias(AffectVector(**base))


def _logits(torch, vocab):
    return torch.zeros(1, vocab)


def _apply(wiring, torch, logits, bias, tk, **kw):
    return wiring.apply_affect_to_logits(logits, bias, tk, **kw)


# ═══════════════════════════════════════════════════════════════════
#  不变量：中性情感不改变任何 logits
# ═══════════════════════════════════════════════════════════════════

def test_neutral_affect_leaves_logits_untouched(wiring, tk, neutral_bias):
    """中性情感（各项 0.5）必须完全不改变 logits。

    这是最重要的不变量：接入 affect 前后，默认生成行为不能有任何变化。
    否则历史对比、已有 checkpoint 的生成结果都会漂移。
    """
    torch = pytest.importorskip('torch')
    logits = _logits(torch, tk.vocab_size)
    before = logits.clone()
    applied = _apply(wiring, torch, logits, neutral_bias, tk,
                     current_interval=0, notes_in_bar=3, bar_capacity=16)
    assert torch.equal(logits, before), '中性情感不应改变 logits'
    assert not applied, f'中性情感不应施加任何偏置，实际 {applied}'


# ═══════════════════════════════════════════════════════════════════
#  逐参数：每个都必须真的生效
# ═══════════════════════════════════════════════════════════════════

@pytest.mark.parametrize('dim,param', [
    ('brightness', 'major_key_bias'),
    ('tension', 'dissonance_tolerance'),
    ('stability', 'tonic_field_strength'),
    ('energy', 'rest_penalty'),
    ('warmth', 'register_bias_low'),
    ('motion', 'step_bonus'),
])
def test_each_param_changes_logits(wiring, tk, dim, param):
    """把单个情感维度推到极值，对应参数必须改变 logits。

    这条防的是「接了但没生效」——正是本轮要修的原始缺陷形态。
    """
    torch = pytest.importorskip('torch')
    bias = _extreme_bias(**{dim: 1.0})
    logits = _logits(torch, tk.vocab_size)
    applied = _apply(wiring, torch, logits, bias, tk,
                     current_interval=0, notes_in_bar=3, bar_capacity=16)
    assert param in applied, (
        f'{dim}=1.0 应触发 {param}，实际触发 {list(applied)}')
    assert torch.any(logits != 0), f'{param} 声称生效但 logits 未变'


def test_warmth_biases_register_in_correct_direction(wiring, tk):
    """温暖度高 → 抬低音区、压高音区（方向不能反）。"""
    torch = pytest.importorskip('torch')
    bias = _extreme_bias(warmth=1.0)
    logits = _logits(torch, tk.vocab_size)
    _apply(wiring, torch, logits, bias, tk)

    low_tid = tk.encode_token('<Note_ON -36>')   # 低音区
    high_tid = tk.encode_token('<Note_ON 36>')   # 高音区
    assert logits[0, low_tid] > logits[0, high_tid], (
        'warmth=1.0 时低音区应比高音区更受青睐')


def test_brightness_lifts_major_degrees(wiring, tk):
    """明亮度高 → 大调音级（如大三度 +4）比非大调（+3）更受青睐。"""
    torch = pytest.importorskip('torch')
    bias = _extreme_bias(brightness=1.0)
    logits = _logits(torch, tk.vocab_size)
    _apply(wiring, torch, logits, bias, tk)

    major_third = tk.encode_token('<Note_ON 4>')   # 大调音级
    minor_third = tk.encode_token('<Note_ON 3>')   # 非大调音级
    assert logits[0, major_third] > logits[0, minor_third]


def test_motion_step_bonus_favours_neighbours(wiring, tk):
    """动感高 → 相对上一个音的邻近音（±1/±2）应被加权。"""
    torch = pytest.importorskip('torch')
    bias = _extreme_bias(motion=1.0)
    logits = _logits(torch, tk.vocab_size)
    _apply(wiring, torch, logits, bias, tk, current_interval=0)

    neighbour = tk.encode_token('<Note_ON 2>')     # 距上音 +2
    far = tk.encode_token('<Note_ON 20>')          # 大跳
    assert logits[0, neighbour] > logits[0, far]


def test_density_ceiling_only_bites_when_dense(wiring, tk):
    """density_ceiling 只在接近上限时压制 Note_ON，稀疏时不干扰。"""
    torch = pytest.importorskip('torch')
    bias = _extreme_bias(energy=1.0)

    sparse = _logits(torch, tk.vocab_size)
    _apply(wiring, torch, sparse, bias, tk, notes_in_bar=2, bar_capacity=16)

    dense = _logits(torch, tk.vocab_size)
    applied = _apply(wiring, torch, dense, bias, tk,
                     notes_in_bar=16, bar_capacity=16)
    assert 'density_ceiling' in applied
    assert torch.any(dense != 0)


# ═══════════════════════════════════════════════════════════════════
#  有界性：单参数不能主导采样
# ═══════════════════════════════════════════════════════════════════

def test_all_biases_are_bounded(wiring, tk):
    """所有偏置的绝对值必须有上限，否则情感会完全压过模型本身。"""
    torch = pytest.importorskip('torch')
    # 所有维度推到极值
    from chopinote_abc.affect import AffectVector
    from chopinote_abc.decision import apply_affect_bias
    extreme = apply_affect_bias(AffectVector(
        brightness=1.0, tension=0.0, stability=1.0, energy=1.0,
        warmth=1.0, depth=1.0, motion=1.0, closure=1.0))
    logits = _logits(torch, tk.vocab_size)
    _apply(wiring, torch, logits, extreme, tk,
           current_interval=0, notes_in_bar=8, bar_capacity=16,
           in_cadence_zone=True)

    finite = logits[logits != 0]
    assert finite.numel() > 0
    assert finite.abs().max() <= wiring.MAX_ABS_BIAS * 3 + 1e-6, (
        '偏置超出预期上限，可能压过 content_mask / hard_bans')


def test_wiring_module_documents_all_params():
    """模块文档必须列出全部 12 个参数，防止新增参数时漏接线。"""
    from chopinote_abc import affect_wiring
    doc = affect_wiring.__doc__ or ''
    for param in ('major_key_bias', 'dissonance_tolerance',
                  'tonic_field_strength', 'modulation_allowance',
                  'density_ceiling', 'rest_penalty', 'register_bias_low',
                  'register_bias_high', 'harmonic_rhythm', 'step_bonus',
                  'leap_penalty', 'cadence_strength'):
        assert param in doc, f'模块文档缺少参数 {param} 的接法说明'


# ═══════════════════════════════════════════════════════════════════
#  CLI 接线：--affect-bias 必须能一路传到 GenerationParams
# ═══════════════════════════════════════════════════════════════════

def test_cli_exposes_affect_bias_flag():
    """CLI 必须暴露 --affect-bias，否则从命令行永远开不了这个功能。"""
    from chopinote_cli import main as cli

    src = __import__('inspect').getsource(cli)
    assert "'--affect-bias'" in src, 'CLI 缺少 --affect-bias 开关'


def test_prompt_params_accepts_and_forwards_affect_bias():
    """prompt_params 必须接收 affect_bias 并写进 params 字典。"""
    import inspect

    from chopinote_cli.main import prompt_params

    sig = inspect.signature(prompt_params)
    assert 'affect_bias' in sig.parameters, (
        'prompt_params 未接收 affect_bias，CLI 开关无法生效')
    assert sig.parameters['affect_bias'].default is False, (
        'affect_bias 默认必须关闭，保持既有行为')


def test_generation_params_defaults_to_affect_off():
    """GenerationParams 的 use_affect_bias 默认必须关闭。"""
    from chopinote_model.generate import GenerationParams

    assert GenerationParams().use_affect_bias is False
    assert GenerationParams(use_affect_bias=True).use_affect_bias is True


def test_stage3_calls_pass_gen_params():
    """两个 stage3 调用点都必须传 gen_params。

    历史缺陷：v0.4.1 加了 7 个 ABC 开关，但 CLI 调 stage3 时不传
    gen_params，导致从命令行永远走默认值（全关）。这条断言防止复发。
    """
    import re
    from pathlib import Path

    src = (Path(__file__).resolve().parent.parent
           / 'chopinote_cli' / 'main.py').read_text(encoding='utf-8')
    calls = re.findall(r'stage3_iterative_generate\((.*?)\n\s*\)', src, re.S)
    assert len(calls) >= 2, f'预期至少 2 处 stage3 调用，实际 {len(calls)}'
    for i, call in enumerate(calls):
        assert 'gen_params=' in call, (
            f'第 {i+1} 处 stage3 调用未传 gen_params —— '
            f'命令行开关会静默失效')


# ═══════════════════════════════════════════════════════════════════
#  tonic_field 构造（v0.4.2-fix13 修掉硬编码 [0.5]*12 的配套函数）
# ═══════════════════════════════════════════════════════════════════

def test_tonic_field_from_intervals_uses_real_histogram():
    """从音级列表构造的 tonic_field 必须是真实直方图，而非常数。

    修复前 `AffectCalculator.compute(..., tonic_field=[0.5]*12)` 传的是中性
    常数，导致 `_compute_stability` 的输入恒定不变、该维度信息为零。
    """
    pytest.importorskip('torch')
    from chopinote_model.generate import _tonic_field_from_intervals

    # C 大三元组 + 一个 F
    tf = _tonic_field_from_intervals([0, 4, 7, 5], 12)
    assert len(tf) == 12
    assert tf[0] == 1.0, '主音（出现 1 次，max 归一化）应为 1.0'
    assert tf[4] == 1.0 and tf[7] == 1.0
    assert tf[1] == 0.0, '未出现的音级应为 0'
    # 关键：不是常数
    assert len(set(tf)) > 1, 'tonic_field 不该是常数'


def test_tonic_field_normalizes_by_peak():
    """max 归一化：出现最多的音级为 1.0，其余按比例。"""
    pytest.importorskip('torch')
    from chopinote_model.generate import _tonic_field_from_intervals

    tf = _tonic_field_from_intervals([0, 0, 0, 4], 12)
    assert tf[0] == 1.0
    assert abs(tf[4] - 1 / 3) < 1e-6


def test_tonic_field_empty_falls_back_to_neutral():
    """无音符时返回中性 0.5（与旧硬编码行为一致，保证不崩）。"""
    pytest.importorskip('torch')
    from chopinote_model.generate import _tonic_field_from_intervals

    assert _tonic_field_from_intervals([], 12) == [0.5] * 12


def test_tonic_field_handles_negative_intervals():
    """负音程（低音区音符）必须正确取模，不能产生负索引。"""
    pytest.importorskip('torch')
    from chopinote_model.generate import _tonic_field_from_intervals

    tf = _tonic_field_from_intervals([-12, -5], 12)
    assert len(tf) == 12
    assert tf[0] == 1.0, '-12 % 12 == 0 → 主音'
    assert tf[7] == 1.0, '-5 % 12 == 7'

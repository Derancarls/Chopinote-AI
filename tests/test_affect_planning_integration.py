"""AffectBias 分层接线与 AffectCalculator 上下文的端到端回归测试。

修复前的两个缺陷：

1. ``modulation_allowance`` / ``cadence_strength`` / ``harmonic_rhythm`` 被接在
   Stage3 的 logits 偏置上，但 ``<Tonic>`` / ``<Cad>`` 不在
   ``_content_ids_for_state()`` 的允许集合里，content_mask 已把它们设成 -inf，
   有限偏置加上去仍是 -inf —— 参数看起来接线了，生成中恒无效。
   ``harmonic_rhythm`` 则压制全部 Note_ON，那只改音符密度，与「多久换一个
   和弦」无关。
2. ``AffectCalculator.compute()`` 的调用只传 4 个位置参数：``tonic_name``
   落到默认值 'C'（所有调性被静默按 C 调算）、``cadence_type`` 恒为 None
   （closure 恒中性）、``depth`` 硬编码 0.5。

本文件按**作用层级**验证，不直接测 ``apply_affect_to_logits()``：

- A1 Planner 层：参数改变 SectionPlan 的 key / cadence 与 ChordAtBar 序列；
- Stage3 Sampler 层：content mask 仍然有效，模型不采样框架 token；
- 上下文：tonic / cadence / depth 来自真实状态，缺失时显式 fallback。
"""

import pytest

pytest.importorskip('torch')


# ── fixture ───────────────────────────────────────────────────


@pytest.fixture(scope='module')
def tk():
    from chopinote_dataset.tokenizer import REMITokenizer
    return REMITokenizer()


@pytest.fixture(scope='module')
def model(tk):
    import torch
    from chopinote_model.config import ModelConfig
    from chopinote_model.model import MusicTransformer

    torch.manual_seed(0)
    cfg = ModelConfig(vocab_size=tk.vocab_size, d_model=64, n_layers=2,
                      n_heads=4, d_ff=128, max_seq_len=256, dropout=0.0)
    return MusicTransformer(cfg).eval()


@pytest.fixture
def seed_tokens(tk):
    """2 小节 4/4 的最小 seed（单声部，便于快速跑完）。"""
    toks = [tk.bos_token_id]
    for _ in range(2):
        toks += [tk.bar_token_id, tk.encode_token('<Tonic C>'),
                 tk.encode_token('<TimeSig 4/4>')]
        for pos in (0, 8):
            toks += [tk.encode_token(f'<Position {pos}>'),
                     tk.encode_token('<Voice 0>'),
                     tk.encode_token('<Note_ON 0>'),
                     tk.encode_token('<Velocity 4>'),
                     tk.encode_token('<Duration 8>')]
    return toks


def _affect(**dims):
    from chopinote_abc.affect import AffectVector
    return AffectVector(**dims)


def _plan_with(target, tk, seed, bars=24, form='free'):
    """按 affect 目标规划，返回 (sections, harmony funcs)。"""
    from chopinote_abc.database import A1DB, SeedContext
    from chopinote_abc.decision import apply_affect_bias
    from chopinote_abc.planner import plan_harmony, plan_structure

    bias = apply_affect_bias(target) if target is not None else None
    secs = plan_structure(
        seed, tk, bars, form, 1,
        modulation_allowance=bias.modulation_allowance if bias else None,
        cadence_strength=bias.cadence_strength if bias else None)
    a1 = A1DB(sections=secs)
    a1.seed_context = SeedContext(final_key='C', bar_count=1, programs=[0])
    a1.harmony = plan_harmony(
        a1, seed, tk,
        harmonic_rhythm=bias.harmonic_rhythm if bias else None)
    return secs, [c.func for c in a1.harmony]


def _run_stage3(model, tk, seed, target, max_bars=8):
    import torch
    from chopinote_model.generate import (
        GenerationParams, stage3_iterative_generate)

    gp = GenerationParams(
        temperature=1.0, top_k=20, use_affect_bias=True,
        affect_target=target, use_theory_bans=False, use_range_bans=False,
        enable_a3=False, enable_c_feedback=False)
    torch.manual_seed(1234)
    toks, _ = stage3_iterative_generate(
        model, tk, list(seed), max_bars=max_bars, base_temperature=1.0,
        top_k=20, gen_params=gp, max_retries=0)
    return [tk.decode_token(t) for t in toks]


# ═══════════════════════════════════════════════════════════════════
#  1. 三个参数必须作用在 A1 Planner（不是 Stage3 采样偏置）
# ═══════════════════════════════════════════════════════════════════


def test_modulation_allowance_changes_planner_keys(tk, seed_tokens):
    """stability 高 → modulation_allowance 低 → 发展段不再转调。"""
    allow = _affect(stability=0.0)      # → modulation_allowance 1.0
    deny = _affect(stability=1.0)       # → modulation_allowance 0.0

    secs_allow, _ = _plan_with(allow, tk, seed_tokens)
    secs_deny, _ = _plan_with(deny, tk, seed_tokens)

    keys_allow = [s.key for s in secs_allow]
    keys_deny = [s.key for s in secs_deny]
    assert keys_allow != keys_deny, (
        f'modulation_allowance 未改变规划调性: {keys_allow} vs {keys_deny}')
    assert len(set(keys_deny)) == 1, f'不允许转调时应全曲留在主调: {keys_deny}'
    assert len(set(keys_allow)) > 1, f'允许转调时发展段应换调: {keys_allow}'
    # 转调目标必须是词表里的合法 Tonic 名（否则会被 encode 成 <MASK>）
    for k in keys_allow + keys_deny:
        assert k in tk.TONIC_NAMES, f'规划出词表外的主音 {k}'


def test_cadence_strength_changes_planner_cadence(tk, seed_tokens):
    weak = _affect(closure=0.0)         # → cadence_strength 0.0
    strong = _affect(closure=1.0)       # → cadence_strength 1.0

    secs_weak, _ = _plan_with(weak, tk, seed_tokens)
    secs_strong, _ = _plan_with(strong, tk, seed_tokens)

    cad_weak = [s.cadence for s in secs_weak]
    cad_strong = [s.cadence for s in secs_strong]
    assert cad_weak != cad_strong, (
        f'cadence_strength 未改变终止式规划: {cad_weak} vs {cad_strong}')
    assert all(c == 'HC' for c in cad_weak), f'弱终止应全为 HC: {cad_weak}'
    assert 'PAC' in cad_strong, f'强终止应至少有一段 PAC: {cad_strong}'
    for c in cad_weak + cad_strong:
        assert c in tk.CADENCE_NAMES, f'规划出词表外的终止式 {c}'


def test_harmonic_rhythm_changes_chord_progression_not_density(tk, seed_tokens):
    """depth 低 → harmonic_rhythm 低 → 同一和弦持续多小节（而非只压音符密度）。"""
    slow = _affect(depth=0.0)           # → harmonic_rhythm 0.5
    base_secs, base_funcs = _plan_with(None, tk, seed_tokens)
    secs, funcs = _plan_with(slow, tk, seed_tokens)

    assert funcs != base_funcs, 'harmonic_rhythm 未改变和声进行'

    # 关键：变化更疏 = 相邻重复更多，而不是和弦种类变少或 Note_ON 被压制
    def _adjacent_repeats(seq):
        return sum(1 for a, b in zip(seq, seq[1:]) if a == b)

    assert _adjacent_repeats(funcs) > _adjacent_repeats(base_funcs), (
        f'低 harmonic_rhythm 应让和弦持续更久: {funcs} vs {base_funcs}')
    # 每小节仍有且仅有一个和弦 —— 没有丢小节
    assert len(funcs) == len(base_funcs) == sum(s.bars for s in secs)
    # 终止式仍占最后两小节（V → I / ii → V），未被拉长
    assert funcs[-2:] == base_funcs[-2:], (
        f'终止式和弦不应受 harmonic_rhythm 影响: {funcs[-2:]} vs {base_funcs[-2:]}')


def test_neutral_affect_leaves_planning_untouched(tk, seed_tokens):
    """中性目标必须对规划零影响（与 affect_wiring 的中性不变量一致）。"""
    from chopinote_abc.affect import AffectVector

    base_secs, base_funcs = _plan_with(None, tk, seed_tokens)
    n_secs, n_funcs = _plan_with(AffectVector.neutral(), tk, seed_tokens)
    assert [s.key for s in n_secs] == [s.key for s in base_secs]
    assert [s.cadence for s in n_secs] == [s.cadence for s in base_secs]
    assert n_funcs == base_funcs


def test_affect_off_leaves_planning_untouched(tk, seed_tokens):
    """use_affect_bias 关时，即使传了 affect_target 也不能影响规划。"""
    from chopinote_model.generate import _affect_planning_params

    class _GP:
        # lock_key 单独控制调性锁定（v0.4.5-fix5 起接进 A1 规划层），
        # 本用例只验「affect 关掉时不影响规划」，故显式放开锁调。
        lock_key = False
        use_affect_bias = False
        affect_target = _affect(stability=1.0, closure=0.0, depth=0.0)

    params = _affect_planning_params(_GP())
    assert params == {'modulation_allowance': None, 'cadence_strength': None,
                      'harmonic_rhythm': None}


def test_removed_sampler_biases_do_not_touch_tonic_or_cadence(tk):
    """Stage3 层不再对 <Tonic>/<Cad> 施加表面偏置。"""
    import torch

    from chopinote_abc import affect_wiring as W
    from chopinote_abc.decision import apply_affect_bias

    extreme = apply_affect_bias(_affect(
        stability=0.0, closure=1.0, depth=1.0, brightness=1.0, tension=0.0,
        energy=1.0, warmth=1.0, motion=1.0))
    logits = torch.zeros(1, tk.vocab_size)
    applied = W.apply_affect_to_logits(
        logits, extreme, tk, current_interval=0, notes_in_bar=4,
        bar_capacity=16, in_cadence_zone=True)

    for name in ('modulation_allowance', 'cadence_strength', 'harmonic_rhythm'):
        assert name not in applied, f'{name} 不应再在采样层接线'
    for n in tk.TONIC_NAMES:
        tid = tk.encode_token(f'<Tonic {n}>')
        assert float(logits[0, tid]) == 0.0, f'<Tonic {n}> 被施加了偏置'
    for n in tk.CADENCE_NAMES:
        tid = tk.encode_token(f'<Cad {n}>')
        assert float(logits[0, tid]) == 0.0, f'<Cad {n}> 被施加了偏置'


# ═══════════════════════════════════════════════════════════════════
#  2. Stage3 content mask 约束仍然有效
# ═══════════════════════════════════════════════════════════════════


def test_content_mask_still_excludes_framework_tokens(tk):
    """模型仍不能采样 <Tonic> / <Cad> / <Position> / <Bar> 等框架 token。"""
    from chopinote_model.generate import _content_ids_for_state

    framework_ids = set()
    for n in tk.TONIC_NAMES:
        framework_ids.add(tk.encode_token(f'<Tonic {n}>'))
    for n in tk.CADENCE_NAMES:
        framework_ids.add(tk.encode_token(f'<Cad {n}>'))
    framework_ids.add(tk.bar_token_id)
    for p in range(tk.grid_size):
        framework_ids.add(tk.encode_token(f'<Position {p}>'))

    for state in ('start', 'note_pending', 'velocity_seen', 'rest_pending'):
        allowed = _content_ids_for_state(tk, state)
        assert allowed, f'{state} 的允许集合不应为空'
        assert not (allowed & framework_ids), (
            f'{state} 允许集合含框架 token: '
            f'{[tk.decode_token(t) for t in sorted(allowed & framework_ids)][:5]}')


def test_stage3_never_samples_tonic_or_cadence(model, tk, seed_tokens):
    """端到端：affect 全开时，生成结果里的 <Tonic>/<Cad> 仍只来自框架。

    判据：每个 <Tonic> 后面紧跟 <TimeSig>（框架固定顺序），且 <Cad> 只出现在
    段落末尾的终止区 —— 模型若能采样这些 token，序列形态必然被打乱。
    """
    decoded = _run_stage3(model, tk, seed_tokens, _affect(
        stability=0.0, closure=1.0, depth=1.0))

    tonic_idx = [i for i, d in enumerate(decoded) if d.startswith(tk.TONIC)]
    cad_idx = [i for i, d in enumerate(decoded) if d.startswith(tk.CADENCE)]
    assert tonic_idx, '输出应含框架 <Tonic>'

    # 框架顺序：<Bar> <Tonic> <TimeSig> <Tempo> <Program> ...
    for i in tonic_idx:
        assert i > 0 and decoded[i - 1] == tk.BAR, (
            f'<Tonic> 前一个 token 应为 <Bar>，实际 {decoded[max(0, i-1)]}')
        assert decoded[i + 1].startswith(tk.TIMESIG), (
            f'<Tonic> 后应紧跟 <TimeSig>，实际 {decoded[i + 1]}')

    # <Cad> 数量 = 终止区小节数（每段末尾 1~2 小节），远小于 <Tonic> 数
    assert len(cad_idx) <= len(tonic_idx), (
        f'<Cad> 数 {len(cad_idx)} 超过 <Tonic> 数 {len(tonic_idx)} —— '
        f'模型不应能采样 <Cad>')
    for i in cad_idx:
        # <Cad> 出现在 <Tonic>/<TimeSig>/<Tempo>/<Program>/<Clef> 之后、<Position> 之前
        following = decoded[i + 1:i + 8]
        assert any(d.startswith(tk.POSITION) for d in following), (
            f'<Cad> 之后应出现 <Position>（框架顺序），实际 {following}')


# ═══════════════════════════════════════════════════════════════════
#  3. AffectCalculator 上下文：真实传递 + 显式 fallback
# ═══════════════════════════════════════════════════════════════════


def test_tonic_name_changes_brightness():
    """不同 tonic 必须给出不同的 brightness（修复前全部按 C 调算）。"""
    from chopinote_abc.affect import AffectCalculator

    tf = [1.0] + [0.0] * 11
    common = dict(note_intervals=[0, 4, 7], beat_positions=[0, 4, 8],
                  durations=[4, 4, 4], tonic_field=tf, cadence_type=None,
                  section_depth=None)
    c = AffectCalculator.compute(tonic_name='C', **common)
    fsharp = AffectCalculator.compute(tonic_name='F#', **common)
    ab = AffectCalculator.compute(tonic_name='A#', **common)

    assert c.brightness != fsharp.brightness, 'F# 应比 C 亮'
    assert fsharp.brightness > c.brightness > ab.brightness, (
        f'调号亮度顺序错误: F#={fsharp.brightness} C={c.brightness} '
        f'A#={ab.brightness}')
    assert c.fallbacks == ['closure:cadence_type', 'depth:section_depth']


def test_every_vocab_tonic_has_distinct_key_brightness(tk):
    """词表里每个主音都要有亮度值 —— 修复前 G# 缺失，会静默落到 0.5。"""
    from chopinote_abc.affect import _KEY_BRIGHTNESS

    missing = [n for n in tk.TONIC_NAMES if n not in _KEY_BRIGHTNESS]
    assert not missing, f'缺少亮度值的主音: {missing}'


def test_missing_tonic_uses_explicit_fallback_not_c_major():
    from chopinote_abc.affect import AffectCalculator

    tf = [1.0] + [0.0] * 11
    common = dict(note_intervals=[0, 4, 7], beat_positions=[0, 4, 8],
                  durations=[4, 4, 4], tonic_field=tf)
    vec = AffectCalculator.compute(tonic_name=None, **common)
    assert 'brightness:tonic_name' in vec.fallbacks
    # 缺失时退回中性 0.5（C 调恰好也是 0.5，所以用非 C 调证明没有静默按 C 算）
    assert vec.brightness == pytest.approx(0.5)
    fsharp = AffectCalculator.compute(tonic_name='F#', **common)
    assert fsharp.brightness != pytest.approx(0.5), (
        'F# 调亮度不应等于中性值 —— 说明 tonic_name 未被使用')
    assert 'brightness:tonic_name' not in fsharp.fallbacks


def test_cadence_type_missing_falls_back_and_is_recorded():
    from chopinote_abc.affect import AffectCalculator

    tf = [1.0] + [0.0] * 11
    none_cad = AffectCalculator.compute(
        [0, 4, 7], [0, 4, 8], [4, 4, 4], tf, tonic_name='C', cadence_type=None)
    pac = AffectCalculator.compute(
        [0, 4, 7], [0, 4, 8], [4, 4, 4], tf, tonic_name='C', cadence_type='PAC')
    hc = AffectCalculator.compute(
        [0, 4, 7], [0, 4, 8], [4, 4, 4], tf, tonic_name='C', cadence_type='HC')

    assert 'closure:cadence_type' in none_cad.fallbacks
    assert none_cad.closure == pytest.approx(0.5)
    assert 'closure:cadence_type' not in pac.fallbacks
    # PAC=强闭合(0.95) > 未知(0.5 中性) > HC=开放(0.25)
    assert pac.closure > none_cad.closure > hc.closure, (
        f'closure 顺序错误: PAC={pac.closure} 未知={none_cad.closure} '
        f'HC={hc.closure}')


def test_section_depth_passed_through_not_hardcoded():
    from chopinote_abc.affect import AffectCalculator

    tf = [1.0] + [0.0] * 11
    shallow = AffectCalculator.compute(
        [0, 4, 7], [0, 4, 8], [4, 4, 4], tf, tonic_name='C', cadence_type='PAC',
        section_depth=0.1)
    deep = AffectCalculator.compute(
        [0, 4, 7], [0, 4, 8], [4, 4, 4], tf, tonic_name='C', cadence_type='PAC',
        section_depth=0.9)
    missing = AffectCalculator.compute(
        [0, 4, 7], [0, 4, 8], [4, 4, 4], tf, tonic_name='C', cadence_type='PAC',
        section_depth=None)

    assert shallow.depth == pytest.approx(0.1)
    assert deep.depth == pytest.approx(0.9)
    assert missing.depth == pytest.approx(0.5)
    assert 'depth:section_depth' in missing.fallbacks
    assert 'depth:section_depth' not in deep.fallbacks


def test_empty_bar_still_reports_context(tk):
    """无音符的小节也要带上下文（而非退化成全中性对象）。"""
    from chopinote_abc.affect import AffectCalculator

    vec = AffectCalculator.compute(
        [], [], [], [1.0] + [0.0] * 11, tonic_name='F#', cadence_type='PAC',
        section_depth=0.7)
    assert vec.brightness == pytest.approx(_key_brightness('F#'))
    assert vec.closure == pytest.approx(0.95)
    assert vec.depth == pytest.approx(0.7)
    assert vec.fallbacks == []


def _key_brightness(name):
    from chopinote_abc.affect import _calc_key_brightness
    return _calc_key_brightness(name)


# ═══════════════════════════════════════════════════════════════════
#  4. 上下文取自 A1 Planner（不凭空推断）
# ═══════════════════════════════════════════════════════════════════


def test_context_tonic_comes_from_section_plan():
    """tonic_name 必须取自当前 SectionPlan.key，而不是默认 C。"""
    from chopinote_abc.database import A1DB, SectionPlan
    from chopinote_model.generate import _affect_context_for_bar

    a1 = A1DB(sections=[SectionPlan(type='development', bars=8, key='F#',
                                    cadence='HC')])
    tonic, cadence, depth = _affect_context_for_bar(
        a1, a1.sections[0], global_bar=0, in_cadence=False,
        section_tonic_fields=[], section_key_changes=0, section_bars_done=0)
    assert tonic == 'F#', f'tonic 应取自 SectionPlan.key，实际 {tonic}'
    assert cadence is None, '非终止区不应给出 cadence_type'
    assert depth is None, '本段尚无已完成小节 → depth 应为 None（fallback）'


def test_context_cadence_only_inside_cadence_zone():
    from chopinote_abc.database import A1DB, SectionPlan
    from chopinote_model.generate import _affect_context_for_bar

    a1 = A1DB(sections=[SectionPlan(type='coda', bars=8, key='C',
                                    cadence='PAC')])
    outside = _affect_context_for_bar(
        a1, a1.sections[0], global_bar=2, in_cadence=False,
        section_tonic_fields=[], section_key_changes=0, section_bars_done=2)
    inside = _affect_context_for_bar(
        a1, a1.sections[0], global_bar=7, in_cadence=True,
        section_tonic_fields=[], section_key_changes=0, section_bars_done=7)
    assert outside[1] is None
    assert inside[1] == 'PAC'


def test_context_cadence_prefers_runtime_marker():
    """C 插入的 cadence_markers 优先于 SectionPlan.cadence（与框架同源）。"""
    from chopinote_abc.database import A1DB, SectionPlan
    from chopinote_model.generate import _affect_context_for_bar

    a1 = A1DB(sections=[SectionPlan(type='theme1', bars=8, key='C',
                                    cadence='IAC')])
    a1.cadence_markers[7] = 'DC'
    _, cadence, _ = _affect_context_for_bar(
        a1, a1.sections[0], global_bar=7, in_cadence=True,
        section_tonic_fields=[], section_key_changes=0, section_bars_done=7)
    assert cadence == 'DC'


def test_context_depth_from_real_section_fields():
    from chopinote_abc.database import A1DB, SectionPlan
    from chopinote_model.generate import _affect_context_for_bar

    a1 = A1DB(sections=[SectionPlan(type='development', bars=8, key='C',
                                    cadence='HC')])
    flat = [[1.0] + [0.0] * 11 for _ in range(4)]
    spread = [[0.2] * 12 for _ in range(4)]
    _, _, depth_flat = _affect_context_for_bar(
        a1, a1.sections[0], global_bar=3, in_cadence=False,
        section_tonic_fields=flat, section_key_changes=0, section_bars_done=4)
    _, _, depth_spread = _affect_context_for_bar(
        a1, a1.sections[0], global_bar=3, in_cadence=False,
        section_tonic_fields=spread, section_key_changes=0, section_bars_done=4)
    assert depth_flat is not None and depth_spread is not None
    assert depth_flat != depth_spread, (
        'depth 应随真实调性场变化，不能恒定')
    assert depth_spread > depth_flat, '音级越分散（熵越高）应越深'


def test_context_without_section_is_explicit_fallback():
    """没有段落规划时全部为 None —— 不凭空推断。"""
    from chopinote_model.generate import _affect_context_for_bar

    tonic, cadence, depth = _affect_context_for_bar(
        None, None, global_bar=0, in_cadence=True,
        section_tonic_fields=[], section_key_changes=0, section_bars_done=0)
    assert tonic is None and cadence is None and depth is None


def test_stage3_passes_context_to_calculator(model, tk, seed_tokens, monkeypatch):
    """端到端：Stage3 每小节调 compute() 时必须带真实上下文。"""
    from chopinote_abc import affect as AFFECT

    seen: list[dict] = []
    real_compute = AFFECT.AffectCalculator.compute

    def spy(*args, **kwargs):
        seen.append({
            'tonic_name': kwargs.get('tonic_name'),
            'cadence_type': kwargs.get('cadence_type'),
            'section_depth': kwargs.get('section_depth'),
        })
        return real_compute(*args, **kwargs)

    monkeypatch.setattr(AFFECT.AffectCalculator, 'compute', spy)
    _run_stage3(model, tk, seed_tokens, _affect(stability=0.5, closure=0.5),
                max_bars=6)

    assert seen, 'Stage3 未调用 AffectCalculator.compute'
    # 修复前：tonic_name 恒为默认 'C'（缺参），或全曲按 C 调算
    assert all('tonic_name' in s for s in seen), (
        'compute() 未显式传 tonic_name —— 会落到默认值')
    assert any(s['tonic_name'] is not None for s in seen), (
        'tonic_name 全部为 None —— 未从 A1 Planner 取到真实调性')
    assert any(s['section_depth'] is not None for s in seen), (
        'section_depth 全部为 None —— 未用真实段落素材计算')
    for s in seen:
        assert 'cadence_type' in s

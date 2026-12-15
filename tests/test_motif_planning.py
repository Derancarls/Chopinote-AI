"""动机变形规划的回归测试（v0.4.2-fix14）。

## 修复的三个缺陷

`generate.py` 里动机变形原本在开篇算一次就固定，导致：

1. **`bar_in_section` 写死 0** —— `select_development_action` 在
   `progress = 0/total < 0.1` 时恒选 `statement`，返回 `transform=None`，
   代码再 fallback 到 `inversion`。于是 `DEVELOPMENT_STRATEGIES` 那张
   5 策略表（fragment/sequence/inversion/diminution/interval_expand/
   retrograde 加权随机）被完全绕过，全曲恒定倒影。
2. **整曲只算一次** —— 段落切换后不更新，段落之间本该用不同策略
   （呈示原形 / 发展变形 / 再现回归）。
3. **`action.transpose` 取到了但从未使用** —— `restatement` 策略的
   属调重申（+7）永远不生效。

## 修复方式

按「段 × 段内阶段」规划：段首呈示原形、段中发展变形或属调重申、
段末片段化收束。每个格子渲染成独立的 Note_ON 引导序列，段落/阶段
切换时替换。
"""

import pytest


@pytest.fixture(scope="module")
def decision():
    from chopinote_abc import decision as d
    return d


# ═══════════════════════════════════════════════════════════════════
#  根因回归：bar_in_section=0 会绕过策略表
# ═══════════════════════════════════════════════════════════════════

def test_bar_zero_yields_statement_none(decision):
    """bar_in_section=0 恒选 statement（transform=None）。

    这是原缺陷的根因：代码传 0，所以永远拿不到变形算子。
    本测试把该行为钉住——是它解释了为什么修之前全曲只有 inversion。
    """
    action = decision.select_development_action('development', None, 0, 32)
    assert action.transform is None, 'progress=0 应走 statement（原形）'


def test_development_section_yields_varied_transforms(decision):
    """发展段在中段位置必须能拿出真正的变形算子。"""
    seen = set()
    for bar in range(4, 30):
        a = decision.select_development_action('development', None, bar, 32)
        if a.transform:
            seen.add(a.transform)
    assert seen, '发展段应至少产出一种变形算子'
    assert seen & {'fragment', 'sequence', 'inversion', 'diminution',
                   'interval_expand', 'retrograde'}, (
        f'变形算子不在策略表定义的集合内: {seen}')


def test_non_development_mid_section_uses_restatement_transpose(decision):
    """非发展段的中段走 restatement：原形 + 属调移调 +7。"""
    a = decision.select_development_action('theme1', None, 16, 32)
    assert a.transform is None, 'restatement 不改形'
    assert a.transpose == 7, 'restatement 应属调重申（+7 半音）'


def test_closing_phase_fragments(decision):
    """段末（progress≥0.9）走 closing：片段化。"""
    a = decision.select_development_action('theme1', None, 30, 32)
    assert a.transform == 'fragment'


# ═══════════════════════════════════════════════════════════════════
#  修复后的规划：同一段内三个阶段必须不同
# ═══════════════════════════════════════════════════════════════════

PHASE_RATIOS = (0.05, 0.50, 0.95)


def _phase_actions(decision, sec_type, total):
    out = []
    for ratio in PHASE_RATIOS:
        bar = min(total - 1, int(total * ratio))
        out.append(decision.select_development_action(
            sec_type, None, bar, total))
    return out


def test_phases_differ_within_section(decision):
    """同一段内，呈示/发展/收束三个阶段的选择必须不同。

    修复前整曲只有一个固定值，三个阶段完全一致。
    """
    for sec_type in ('theme1', 'development', 'recapitulation', 'coda'):
        acts = _phase_actions(decision, sec_type, 16)
        sigs = [(a.transform, a.transpose) for a in acts]
        assert len(set(sigs)) >= 2, (
            f'{sec_type} 段三个阶段完全相同: {sigs}')


def test_progress_affects_guidance_strength(decision):
    """引导强度应随阶段推进而衰减（呈示强、收束弱）。"""
    acts = _phase_actions(decision, 'development', 16)
    first, last = acts[0].guidance_strength, acts[-1].guidance_strength
    assert first > last, (
        f'呈示期引导({first})应强于收束期({last})')


# ═══════════════════════════════════════════════════════════════════
#  源码级断言：generate.py 必须真的用上这些
# ═══════════════════════════════════════════════════════════════════

def _gen_src():
    from pathlib import Path
    return (Path(__file__).resolve().parent.parent
            / 'chopinote_model' / 'generate.py').read_text(encoding='utf-8')


def test_generate_no_longer_hardcodes_bar_zero():
    """generate.py 不能再传写死的 bar_in_section=0。"""
    src = _gen_src()
    assert 'bar_in_section=0' not in src, (
        '仍有写死的 bar_in_section=0 —— 策略表会被绕过')


def test_generate_applies_transpose():
    """generate.py 必须把 action.transpose 叠加到 tonic_midi 上。"""
    src = _gen_src()
    assert 'action.transpose' in src, 'transpose 未被使用'
    # 必须出现在实际计算里，而不只是取到字段
    assert 'tonic_midi + action.transpose' in src or \
           'action.transpose)' in src


def test_generate_plans_multiple_phases():
    """必须存在「段 × 阶段」的动机规划结构，而不是单一 motif_target_tokens。"""
    src = _gen_src()
    assert 'motif_plan' in src
    assert 'motif_phase_schedule' in src
    assert '_motif_for(' in src, '缺少按段取动机的方法'


def test_generate_updates_motif_on_section_and_phase_change():
    """段落切换与段内阶段切换都应替换动机引导。"""
    src = _gen_src()
    # 段落切换点
    assert '_motif_for(section_idx, 0)' in src, '段落切换未更新动机'
    # 段内阶段切换点
    assert '_motif_phase_now' in src, '缺少段内阶段跟踪'

"""v0.4.2-fix17/18/19 — 修复三处「写好了但没接线」的静默缺陷。

## 背景

全局审查发现 B1/B2/C 三层都有「实现存在、但从没被调用」的组件：

**P0 — B1 乐理硬约束空转**

`BHardBans` 定义了 12 个字段，`merge_all()` 遍历合并它们，但实测
7 个乐理字段（parallel_fifths / parallel_octaves / voice_crossing /
out_of_range / extreme_leap / unresolved_leading_tone /
contour_violation）**填充点全为 0**。而 AGENTS.md 声称 B1 有
「声部音域 (VOICE_RANGE)、平行禁止」—— VOICE_RANGE 在代码里根本不存在。

`chopinote_abc/constraints.py` 早已实现这些检查，文档明写
「Token 级: 生成时实时检查（B1 层使用）」，但生产代码从未调用它，
只有 tests/test_feedback_enhanced.py 引用。

**P1 — B2 自适应调节链路断裂**

`on_bar_complete()` 返回的 `adjustments` 恒为 `{}`，生成侧
`if decision.get('adjustments'): gen_params.apply_adjustments(...)`
永远不成立。真正计算调整的 `get_development_adjustments()` 从未被调用。

**P2 — diversity_score 恒为 0.3**

`compute_diversity_bonus(all_tokens, [], tokenizer)` 传空列表，
函数开头 `if not previous_generations: return 0.3`，指标永远无信息。
"""

import pytest


@pytest.fixture(scope="module")
def tk():
    tk_mod = pytest.importorskip('chopinote_dataset.tokenizer')
    return tk_mod.REMITokenizer()


def _bar(tk, notes):
    """构造一小节：notes = [(voice, interval), ...]"""
    out = [tk.bar_token_id]
    for v, iv in notes:
        out += [tk.encode_token('<Position 0>'),
                tk.encode_token(f'<Voice {v}>'),
                tk.encode_token(f'<Note_ON {iv}>'),
                tk.encode_token('<Velocity 4>'),
                tk.encode_token('<Duration 4>')]
    return out


# ═══════════════════════════════════════════════════════════════════
#  P0-a: 约束函数必须返回真正的禁令（不是空列表）
# ═══════════════════════════════════════════════════════════════════

def test_parallel_fifth_returns_real_ban(tk):
    """平行五度必须返回非空的 banned_token_ids。

    原实现只生成 description、banned_token_ids 恒为空，等于没有约束力。
    """
    from chopinote_abc.constraints import check_parallel_fifths_octaves_tokens

    # V0 0→2，V3 -7→-5：音程都是 7（纯五度），两个声部都移动了
    cur = _bar(tk, [(0, 2), (3, -5)])
    prev = {0: 0, 3: -7}
    res = check_parallel_fifths_octaves_tokens(cur, prev, tk)
    assert res, '应检出平行五度'
    assert any(c.banned_token_ids for c in res), '必须给出真正的禁令 token'
    assert all(c.severity == 'hard' for c in res)


def test_parallel_detection_pairs_by_voice_not_by_sort(tk):
    """必须按声部身份配对，不能排序后按索引硬配。

    排序抹掉声部身份会让无关声部被当成「相邻」，产生大量假阳性。
    """
    from chopinote_abc.constraints import check_parallel_fifths_octaves_tokens

    # 三度进行（音程 4），既非纯五也非八度 → 不应报平行
    cur = _bar(tk, [(0, 4), (3, 0)])
    prev = {0: 0, 3: -7}
    assert check_parallel_fifths_octaves_tokens(cur, prev, tk) == []


def test_parallel_requires_both_voices_to_move(tk):
    """一个声部保持不动时不算平行进行。"""
    from chopinote_abc.constraints import check_parallel_fifths_octaves_tokens

    # V0 保持 0 不动，只有 V3 移动
    cur = _bar(tk, [(0, 0), (3, -5)])
    prev = {0: 0, 3: -7}
    res = check_parallel_fifths_octaves_tokens(cur, prev, tk)
    assert not any(c.rule.startswith('parallel') for c in res), (
        '共同保持音的声部不构成平行进行')


def test_voice_crossing_returns_real_ban(tk):
    """声部交叉必须返回非空禁令。

    原判据「相邻升序音跨度 > 12」既不是声部交叉的定义，返回的又是空列表。
    """
    from chopinote_abc.constraints import check_voice_crossing_tokens

    # SATB 约定：V0 最高、V3 最低。这里 V0 反而低于 V3 → 交叉
    cur = _bar(tk, [(0, -20), (3, 10)])
    res = check_voice_crossing_tokens(cur, None, tk)
    assert res, '应检出声部交叉'
    assert all(c.banned_token_ids for c in res), '必须给出禁令 token'


def test_no_voice_crossing_when_ordered(tk):
    """声部顺序正常时不应报交叉。"""
    from chopinote_abc.constraints import check_voice_crossing_tokens

    cur = _bar(tk, [(0, 12), (3, -12)])   # V0 高、V3 低，正常
    assert check_voice_crossing_tokens(cur, None, tk) == []


def test_extreme_jump_returns_real_ban(tk):
    """极端跳跃必须返回非空禁令。"""
    from chopinote_abc.constraints import check_extreme_jump_tokens

    cur = _bar(tk, [(0, 30)])
    res = check_extreme_jump_tokens(cur, {0: 0}, tk)
    assert res, '应检出极端跳跃'
    assert all(c.banned_token_ids for c in res)


# ═══════════════════════════════════════════════════════════════════
#  P0-b: 约束必须真的接到 HardBans 上
# ═══════════════════════════════════════════════════════════════════

def test_apply_theory_bans_does_not_write_bans(tk):
    """v0.4.2-fix33: 事后检测**不得**写 hard_bans。

    `constraints.py` 三个检查返回的 `banned_token_ids` 是本小节**已经采出**
    的 token id。写进 hard_bans 会在下一小节被 merge_all() 施加 `-inf` ——
    等于随机禁掉下一小节的某些音高，与平行五度/声部交叉毫无关系。

    约束力改由 `_candidate_theory_bans` 在采样前提供。
    """
    pytest.importorskip('torch')
    from chopinote_abc.decision import BHardBans
    from chopinote_model.generate import _apply_theory_bans

    prev = {0: 0, 3: -7}

    hb = BHardBans()
    _apply_theory_bans(hb, _bar(tk, [(0, 2), (3, -5)]), prev, tk)
    assert not hb.parallel_fifths, '事后检测不应写 parallel_fifths'
    assert not hb.voice_crossing, '事后检测不应写 voice_crossing'
    assert not hb.extreme_leap, '事后检测不应写 extreme_leap'
    assert not hb.has_bans(), '事后检测不应产生任何禁令'


def test_candidate_theory_bans_provide_enforcement(tk):
    """约束力必须由候选级屏蔽提供（采样前）。"""
    pytest.importorskip('torch')
    from chopinote_abc.decision import BHardBans
    from chopinote_model.generate import _candidate_theory_bans

    # 上一小节 v0=C(0) / v3=G(-7) 构成纯五度；本小节 v3 级进到 -5
    prev = {0: 0, 3: -7}
    cur = {3: -5}

    hb = BHardBans()
    banned = _candidate_theory_bans(hb, 0, prev, cur, tk)

    # v0.4.2-fix35: 返回集合，不写 hard_bans（共享 set 会跨声部 union）
    assert banned, '应返回候选级禁令集合'
    # v0 若也级进到 2（+2），与 -5 仍构成五度 → 平行五度，必须屏蔽
    assert tk.encode_token('<Note_ON 2>') in banned, (
        '级进平行五度未被候选级约束屏蔽')
    # 保持音不算平行
    assert tk.encode_token('<Note_ON 0>') not in banned
    # 反向进行是 contrary motion，不算平行
    assert tk.encode_token('<Note_ON -2>') not in banned
    assert not hb.parallel_fifths, '不应写 hard_bans'


def test_candidate_theory_bans_quiet_on_legal_music(tk):
    """合法的声部进行不应产生任何禁令（防误伤）。"""
    pytest.importorskip('torch')
    from chopinote_abc.decision import BHardBans
    from chopinote_model.generate import _candidate_theory_bans

    hb = BHardBans()
    # v3 保持不动 → 任何候选都不构成平行进行
    banned = _candidate_theory_bans(hb, 0, {0: 0, 3: -7}, {3: -7}, tk)
    assert not banned, f'合法乐句被误判: {banned}'


def test_extract_voice_last_notes(tk):
    """跨小节约束依赖提取上一小节各声部末音。"""
    pytest.importorskip('torch')
    from chopinote_model.generate import _extract_voice_last_notes

    m = _extract_voice_last_notes(_bar(tk, [(0, 5), (3, -9)]), tk)
    assert m == {0: 5, 3: -9}

    assert _extract_voice_last_notes([tk.bar_token_id], tk) is None


# ═══════════════════════════════════════════════════════════════════
#  P1: B2 的 adjustments 必须真的产生
# ═══════════════════════════════════════════════════════════════════

class _FakeStats:
    def __init__(self, density=6.0, rest_ratio=0.1):
        self.density = density
        self.rest_ratio = rest_ratio


def test_on_bar_complete_produces_adjustments():
    """on_bar_complete 在 B1 得分偏低时必须给出调整建议。

    修复前 result['adjustments'] 恒为 {}，生成侧的
    `if decision.get('adjustments')` 永远不成立 —— B2 自适应调节空转。
    """
    from chopinote_abc.decision import BFeedback

    r = BFeedback().on_bar_complete(_FakeStats(), 0.4, None)
    assert r['adjustments'], 'B1 低分时应产生调整'
    assert 'temperature' in r['adjustments']
    assert r['adjustments']['temperature'] < 0, '低分应变保守（降温）'


def test_on_bar_complete_quiet_when_healthy():
    """乐句健康时不应乱调参数。"""
    from chopinote_abc.decision import BFeedback

    r = BFeedback().on_bar_complete(_FakeStats(), 0.9, None)
    assert r['adjustments'] == {}


def test_empty_bars_raise_temperature():
    """连续空小节应升温鼓励探索。"""
    from chopinote_abc.decision import BFeedback

    b = BFeedback()
    r = None
    for _ in range(3):
        r = b.on_bar_complete(_FakeStats(density=0.0), 0.9, None)
    assert r['adjustments'].get('temperature', 0) > 0, (
        '连续空小节应升温')


# ═══════════════════════════════════════════════════════════════════
#  P2: diversity 不能恒为中位值
# ═══════════════════════════════════════════════════════════════════

def test_diversity_neutral_only_without_reference(tk):
    """无参照时返回中性 0.3（原行为，保留）。"""
    pytest.importorskip('torch')
    from chopinote_abc.database import compute_diversity_bonus

    toks = _bar(tk, [(0, 0)])
    assert compute_diversity_bonus(toks, [], tk) == 0.3


def test_diversity_varies_with_reference(tk):
    """给了参照后必须能算出不同于 0.3 的值。

    修复前 generate.py 固定传 []，所以 diversity_score 永远是 0.3。
    """
    pytest.importorskip('torch')
    from chopinote_abc.database import compute_diversity_bonus

    cur = _bar(tk, [(0, 0), (3, -12)])
    same = [list(cur)]
    diff = [list(_bar(tk, [(0, 7), (3, -19)]))]

    d_same = compute_diversity_bonus(cur, same, tk)
    d_diff = compute_diversity_bonus(cur, diff, tk)
    # 至少有一个不等于中性值（说明指标不再是常量）
    assert d_same != 0.3 or d_diff != 0.3, (
        'diversity 仍然恒为 0.3，说明没接参照')


def test_generate_passes_seed_as_diversity_reference():
    """generate.py 必须把 seed 作为 diversity 的参照，而不是传空列表。"""
    from pathlib import Path

    src = (Path(__file__).resolve().parent.parent
           / 'chopinote_model' / 'generate.py').read_text(encoding='utf-8')
    # 空列表只能出现在 else 分支（无 seed 时的中性回退），
    # 且必须另有把 seed_tokens 作为参照的分支。
    assert '[list(seed_tokens)]' in src, '未把 seed 作为参照传入'
    # 确认空列表调用被 if seed_tokens 保护，而不是无条件使用
    assert 'if seed_tokens:' in src and 'compute_diversity_bonus(all_tokens, [], tokenizer)' in src, \
        'diversity 缺少按 seed 分支的处理'

#!/usr/bin/env python3
"""
功能和声标注脚本 — v0.3.3 LMDB 版 (v3 模板 rewrite)。
从 LMDB 读 SSF 数据，用尖锐模板 + ratio test 分类 T/SD/D/SDom。

核心改进 (v3):
  - 模板按和弦音设计 (I=pos0,4,7 / IV=pos5,9,0 / V=pos7,11,2 / iv=pos5,8,0)
  - ratio test (best_sim / second_best) 替代 sum-based confidence
  - 节拍级精细标注: 每拍独立分类
  - 非功能拍标记为 "non-func" (不是 "none"), 保留 SSF 原始向量

三粒度:
  - section_funcs: 段落级 (从 TonicField 分类)
  - bar_funcs:     小节级 (TonicField + LocalField + Markov)
  - beat_funcs:    节拍级 (BeatField + 局部 Markov) ← 主粒度

输出格式 (LMDB key: v5:<file_id>:func):
  {
    "version": 3,
    "section_funcs": [{"section": i, "func": "T"|"SD"|"D"|"SDom"|"non-func", "ratio": 0.X}, ...],
    "bar_funcs": [...],
    "beat_funcs": [{"bar": b, "pos": p, "func": ..., "ratio": 0.X}, ...]
  }

用法:
  python scripts/annotate_function.py annotate \
      --lmdb-path /root/autodl-tmp/data/processed/lmdb/chopinote_v0.3.4.lmdb \
      --num-workers 25
"""
import sys, os, time, json, math, argparse, gc, multiprocessing as mp
from collections import Counter
from pathlib import Path

# scripts/ 不是包；从仓库根或任意 CWD 直接运行脚本时，仓库根必须可 import。
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


# ── 功能模板 (v3: 按和弦音设计, 主音锚定, 12 维) ─────────────
# pos 0 = tonic PC. 和弦音强峰, 非和弦音接近 0.
#   T(I):    1,3,5 → pos 0, 4, 7
#   SD(IV):  4,6,1 → pos 5, 9, 0
#   D(V):    5,7,2 → pos 7,11, 2
#   SDom(iv): 4,b6,1 → pos 5, 8, 0
def _chord_template(*positions: int) -> list[float]:
    """构造一个和弦模板：指定音级位置为强峰，其余为 0。"""
    v = [0.0] * 12
    for i in positions:
        v[i % 12] = 1.0
    return v


# v0.4.2-fix37: 功能模板从「单一三和弦」扩展为「该功能在调内的所有级数」。
#
# 原先每个功能只有一个固定模板（T=C-E-G / SD=F-A-C / D=G-B-D），但
# 调内同一功能有多个级数：T 包含 I / iii / vi，SD 包含 ii / IV，
# D 包含 V / vii°。副属和弦（V7/V、V7/ii、V7/IV、V7/vi）则含调外音级。
#
# 原模板在 BWV846 上与乐理判断只有 65% 一致（22/34），12 处不符里
# 10 处是这类「非 I/IV/V 三和弦」。
#
# 实测（对 SSF 合成场分类，非纯音级向量）：bar 级一致率 65% → 85%（29/34）。
# 纯音级向量上可到 94%，但实际标注的场含旋律音/经过音，达不到。
#
# 位置 = 相对主音的半音数（0=C, 2=D, 4=E, 5=F, 7=G, 9=A, 11=B）。
FUNCTION_TEMPLATES = {
    'T': [
        _chord_template(0, 4, 7),      # I   (C-E-G)
        _chord_template(4, 7, 11),     # iii (E-G-B)
        _chord_template(9, 0, 4),      # vi  (A-C-E)
    ],
    'SD': [
        _chord_template(2, 5, 9),      # ii  (D-F-A)
        _chord_template(5, 9, 0),      # IV  (F-A-C)
    ],
    'D': [
        _chord_template(7, 11, 2),     # V   (G-B-D)
        _chord_template(11, 2, 5),     # vii° (B-D-F)
    ],
    # v0.4.2-fix40: 小调各级和弦。
    #
    # 原模板只有**大调**和弦，小调主和弦 i (0,3,7) 不在任何模板里 ——
    # 它与 T 的 (0,4,7) 和 SDom 的减和弦相似度相同（0.667），ratio=1.0
    # → 判 non-func。
    #
    # 实测 cpebach/h186（升 f 小调）：32 小节里 22 个被判 SDom、8 个
    # non-func，只有 1 个 T —— 而末小节明明是 F#-A-C#（升 f 小三和弦）。
    # 补小调模板后：T 1→16，SDom 22→1，non-func 8→4。
    #
    # 不按调式区分：实测大调曲目也受益（BWV846 的 m14 B-D-F 是 vii°，
    # 从误判 SDom 变成 non-func），因为大调里的借用和弦（小下属、同主音
    # 小调）确实存在。
    'SDom': [
        _chord_template(2, 6, 9),      # V7/V   (D-F#-A)
        _chord_template(2, 6, 0),      # V7/V + 七音
        _chord_template(9, 1, 4),      # V7/ii  (A-C#-E)
        _chord_template(9, 1, 7),
        _chord_template(0, 4, 10),     # V7/IV  (C-E-Bb)
        _chord_template(4, 10, 0),     # V7/IV 转位
        _chord_template(10, 0, 4),
        _chord_template(4, 8, 11),     # V7/vi  (E-G#-B)
        _chord_template(11, 4, 8),
        _chord_template(0, 3, 6),      # 减和弦
    ],
}

# v0.4.2-fix40: 把小调各级和弦并入 FUNCTION_TEMPLATES（见上方说明）。
FUNCTION_TEMPLATES['T'] += [
    _chord_template(0, 3, 7),      # i   (小主和弦)
    _chord_template(8, 0, 3),      # VI  (大六级)
]
FUNCTION_TEMPLATES['SD'] += [
    _chord_template(5, 8, 0),      # iv  (小下属)
    _chord_template(2, 5, 8),      # ii° (减二级)
]
FUNCTION_TEMPLATES['D'] += [
    _chord_template(7, 10, 2),     # v   (小属和弦)
]

# 大调音阶的自然音级（相对主音）。含其它音级 → 有升降号 → 副属和弦。
_MAJOR_SCALE_POSITIONS = frozenset({0, 2, 4, 5, 7, 9, 11})

# v0.4.2-fix37: beat 级专用模板（保留扩展之前的单一模板）。
#
# ## 为什么 beat 级不能用扩展模板
#
# beat_fields 是单拍窗口的场，往往只含 1~2 个音。扩展模板后（每功能含调内
# 多个级数），单音在 T/SD/SDom 之间相似度趋同 → ratio 恒接近 1.0 →
# 大量 non-func，或过度判 SDom。实测回归：
#   - beat_funcs 从 164 T / 208 D / 50 SD 变成 479 non-func
#   - bar32 的 D→T 转换消失 → cadence 检测从 6 个降到 0~2 个
#
# 而 beat 级恰恰是 cadence 检测的输入（detect_cadences 依赖相邻 beat 的
# D→T / SD→T 转换），一旦 beat 序列被抹平，整个终止式标注失效。
#
# 扩展模板只对 bar 级（窗口大、音级信息足）有收益：bar 级一致率
# 65% → 79%。所以按粒度分开：bar/section 用扩展模板，beat 用原模板。
BEAT_TEMPLATES = {
    'T':    [1.0, 0.0, 0.1, 0.0, 0.8, 0.0, 0.0, 0.8, 0.0, 0.1, 0.0, 0.0],
    'SD':   [0.6, 0.0, 0.1, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.8, 0.0, 0.1],
    'D':    [0.1, 0.0, 0.8, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.1, 0.0, 0.7],
    'SDom': [0.5, 0.0, 0.1, 0.0, 0.1, 1.0, 0.0, 0.0, 0.7, 0.1, 0.0, 0.0],
}

FUNC_NAMES = ['T', 'SD', 'D', 'SDom']

# ── Ratio test 阈值 ────────────────────────────────────────
SIM_THRESHOLD = 0.35     # best_sim 下限 (低于此 → non-func)
# v0.4.2-fix37: 1.20 → 1.05。
#
# 扩展模板后（每个功能含调内多个级数），相邻功能的相似度更接近，
# 1.20 的旧阈值是针对「每功能单一模板」标定的，现在会误杀大量正确分类。
# 实测 BWV846：阈值 1.20 时一致率 68%（9 个 non-func），1.05 时 79%
# （4 个 non-func）；全曲目在 1.20 下 non-func 占比过高
# （cpebach 21/32、clara_opus17 40/80）。
#
# 保留 ratio test 而非取消：non-func 表示「功能不确定」，比标错功能
# 更安全 —— 模型学到「这里不确定」优于学到错误的和声信号。
# v0.4.2-fix42: 平局检测阈值。两个模板相似度之差小于它 → 判 non-func。
#
# 余弦相似度在稀疏向量上会给出**完全相等**的分数（实测 23.6% 的小节），
# 这类小节是真实的音乐歧义。1e-6 只是浮点容差，不是经验参数。
TIE_EPSILON = 1e-6

# v0.4.2-fix42: 保留 1.05，但说明它的真实性质。
#
# 在 111 首抽样语料（11099 小节）上实测 non-func 占比随阈值的变化：
#     1.02 → 25.6%    1.05 → 26.6%    1.1 → 32.2%
#     1.15 → 41.3%    1.2  → 48.5%
#
# 1.02~1.05 是**平坦区**（变化不到 1 个百分点），1.1 之后才显著上升。
# 也就是说这个参数在 1.02~1.05 区间内几乎不起作用，真正决定 non-func
# 的是平局检测（恒为 25% 硬下限）。
#
# 之前在 6 首上「扫」出 1.05 是虚假的精度 —— 它落在平坦区，取 1.02
# 或 1.08 效果几乎相同。保留 1.05 是因为它已在平坦区内，改动无收益。
#
# **语料变化时应重新校准**：如果目标语料的 ratio 分布不同，平坦区位置
# 会移动。用 calibrate_from_corpus() 可在任意语料上重新标定。
RATIO_THRESHOLD = 1.05


def calibrate_from_corpus(ssf_list: list[dict],
                          keep_nonfunc_frac: float = 0.30) -> dict:
    """在给定语料上重新标定 RATIO_THRESHOLD。

    从语料自身的 ratio 分布定阈值，而不是用固定魔数。

    Args:
        ssf_list: SSF 数据列表（每项含 tonic_fields / local_fields）
        keep_nonfunc_frac: 目标 non-func 占比。阈值取分布的对应分位数。

    Returns:
        {'ratio_threshold': float, 'tie_frac': float, 'n_bars': int,
         'quantiles': {...}}

    用法::

        from scripts.annotate_function import calibrate_from_corpus
        stats = calibrate_from_corpus(all_ssf)
        RATIO_THRESHOLD = stats['ratio_threshold']
    """
    ratios = []
    for ssf in ssf_list:
        tfs = ssf.get('tonic_fields') or []
        if not tfs:
            continue
        tf = tfs[0]
        lf = ssf.get('local_fields', {})
        for b in range(ssf.get('num_bars', 0)):
            v = list(tf)
            if str(b) in lf:
                for j in range(12):
                    v[j] = max(0.0, min(1.0, v[j] + lf[str(b)][j]))
            sims = {f: max(cosine_similarity(v, t)
                           for t in FUNCTION_TEMPLATES[f])
                    for f in FUNC_NAMES}
            srt = sorted(sims.values(), reverse=True)
            ratios.append(srt[0] / srt[1] if srt[1] > 0 else 9.9)
    if not ratios:
        return {'ratio_threshold': RATIO_THRESHOLD, 'tie_frac': 0.0,
                'n_bars': 0, 'quantiles': {}}
    ratios.sort()
    n = len(ratios)
    tie_frac = sum(1 for r in ratios if r < 1.0 + TIE_EPSILON) / n
    # 平局是硬下限，阈值只能在此之上再滤
    target = max(keep_nonfunc_frac, tie_frac)
    th = ratios[min(int(n * target), n - 1)]
    return {
        'ratio_threshold': round(max(th, 1.0 + TIE_EPSILON), 4),
        'tie_frac': round(tie_frac, 4),
        'n_bars': n,
        'quantiles': {f'p{q}': round(ratios[min(int(n * q / 100), n - 1)], 4)
                      for q in (10, 25, 50, 75, 90)},
    }


def calibrate_markov_from_corpus(ssf_list: list[dict],
                                 smoothing: float = 1.0) -> dict:
    """从语料实测转移频率校准 MARKOV_TRANSITION（v0.4.2-fix43）。

    原先的转移概率是凭乐理直觉手写的，与实测最大偏差 0.59
    （SDom→D：代码 0.80 vs 实测 0.21）。这个函数从语料的 bar_funcs
    序列统计真实转移频率。

    Args:
        ssf_list: SSF 数据列表
        smoothing: Laplace 平滑系数，避免零概率（0 表示不平滑）

    Returns:
        {'transition': {from: {to: prob}}, 'n_transitions': int}

    用法::

        stats = calibrate_markov_from_corpus(all_ssf)
        MARKOV_TRANSITION = stats['transition']
    """
    counts: dict[tuple[str, str], int] = {}
    n = 0
    for ssf in ssf_list:
        try:
            data = annotate_from_ssf(ssf)
        except Exception:  # noqa: BLE001
            continue
        seq = [x['func'] for x in data['bar_funcs'] if x['func'] != 'non-func']
        for a, b in zip(seq, seq[1:]):
            counts[(a, b)] = counts.get((a, b), 0) + 1
            n += 1
    if n == 0:
        return {'transition': {f: dict(MARKOV_TRANSITION[f])
                               for f in FUNC_NAMES},
                'n_transitions': 0}
    transition = {}
    for a in FUNC_NAMES:
        row = {b: counts.get((a, b), 0) + smoothing for b in FUNC_NAMES}
        tot = sum(row.values())
        transition[a] = {b: round(row[b] / tot, 4) for b in FUNC_NAMES}
    return {'transition': transition, 'n_transitions': n}

# ── 模板间相似度 (用于调整 Markov 权重) ─────────────────────
# SD vs SDom = 0.735 (共享 pos5), 其他 <0.45
# v0.4.2-fix43: 0.2 → 0.1。
#
# 实测权重敏感性（111 首语料）：
#     0.0  → T=2983 SD=1914 D=2001 SDom=1399 non-func=2802
#     0.05 → T=2983 SD=1914 D=2001 SDom=1399 non-func=2802  (完全相同)
#     0.1  → T=2982 SD=1907 D=2001 SDom=1397 non-func=2812
#     0.2  → T=2962 SD=1855 D=1969 SDom=1365 non-func=2948
#
# 0~0.1 之间分布几乎不变，说明 Markov 先验在这个范围内基本不起作用。
# 降到 0.1 让先验只做「平局时的微弱倾向」，不干扰明确的相似度信号。
_MARKOV_WEIGHT = 0.1

# ── Markov 转移概率 ────────────────────────────────────────
#
# v0.4.2-fix43: 原先的手工设定值与实测**严重不符**，已改为从语料校准。
#
# 原值是凭乐理直觉写的（"副属和弦必然解决到属和弦" → SDom→D = 0.80）。
# 在 111 首 music21 抽样语料（8056 个转移）上实测：
#
#     转移        代码      实测      差
#     SDom→D     0.80    0.21    -0.59   ← 最大偏差
#     SDom→SDom  0.10    0.40    +0.30
#     SD→D       0.55    0.20    -0.35
#     D→T        0.65    0.41    -0.24
#     T→T        0.25    0.43    +0.18
#
# 乐理直觉认为「副属 → 属」是必然进行，但实测只有 21% —— 因为 bar 级
# 标注的 SDom 大量来自非典型副属和弦（经过和弦、借用和弦）。
#
# 下面是**默认回退值**（取自实测分布），语料不同时用
# `calibrate_markov_from_corpus()` 重新校准。
MARKOV_TRANSITION = {
    'T':    {'T': 0.43, 'SD': 0.24, 'D': 0.22, 'SDom': 0.12},
    'SD':   {'T': 0.32, 'SD': 0.35, 'D': 0.20, 'SDom': 0.12},
    'D':    {'T': 0.41, 'SD': 0.13, 'D': 0.33, 'SDom': 0.13},
    'SDom': {'T': 0.20, 'SD': 0.19, 'D': 0.21, 'SDom': 0.40},
}


def cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def classify_ssf_vector(
    ssf_vec: list[float],
    prev_func: str | None = None,
    templates: dict | None = None,
    use_chromatic_rule: bool = True,
) -> dict:
    """对单个 SSF 向量做 ratio-test 分类。

    Returns:
        {"func": "T"|"SD"|"D"|"SDom"|"non-func",
         "ratio": float,        # best_sim / second_best
         "best_sim": float,
         "reason": str | None}  # non-func 原因: "empty" | "low_sim" | "ambiguous"
    """
    # 空向量 (无音符)
    if all(v == 0.5 for v in ssf_vec) or all(v == 0.0 for v in ssf_vec):
        return {'func': 'non-func', 'ratio': 0.0, 'best_sim': 0.0, 'reason': 'empty'}

    # 对所有模板计算余弦相似度
    # v0.4.2-fix37: 每个功能现在是**一组**模板（该功能在调内的各级和弦），
    # 取组内最高相似度。
    _tmpl = templates if templates is not None else FUNCTION_TEMPLATES
    sim_scores = {}
    for f in FUNC_NAMES:
        ts = _tmpl[f]
        if isinstance(ts[0], (int, float)):      # 兼容单模板格式
            ts = [ts]
        sim_scores[f] = max(cosine_similarity(ssf_vec, t) for t in ts)

    # 按相似度降序排列
    sorted_funcs = sorted(sim_scores, key=sim_scores.get, reverse=True)
    best_func = sorted_funcs[0]
    second_func = sorted_funcs[1]
    best_sim = sim_scores[best_func]
    second_sim = sim_scores[second_func]

    # Check 1: 最高相似度太低
    if best_sim < SIM_THRESHOLD:
        return {'func': 'non-func', 'ratio': round(best_sim / max(second_sim, 0.01), 3),
                'best_sim': round(best_sim, 3), 'reason': 'low_sim'}

    # 有 Markov 先验时: 对 scores 做微调
    if prev_func is not None and prev_func in MARKOV_TRANSITION:
        adjusted = {}
        for f in FUNC_NAMES:
            prior = MARKOV_TRANSITION.get(prev_func, {}).get(f, 0.25)
            adjusted[f] = sim_scores[f] * (1.0 + _MARKOV_WEIGHT * prior)
        # 重新排序
        sorted_funcs = sorted(adjusted, key=adjusted.get, reverse=True)
        best_func = sorted_funcs[0]
        second_func = sorted_funcs[1]
        best_sim = sim_scores[best_func]      # ratio 仍用原始 score
        second_sim = sim_scores[second_func]

    # Check 2: ratio test — 第一名必须显著优于第二名
    #
    # v0.4.2-fix42: 阈值从「扫出来的 1.05」改为语义明确的 `TIE_EPSILON`。
    #
    # 在 111 首抽样语料（11099 小节）上实测 ratio 分布：
    #     p10=1.000  p20=1.000  p25=1.067  p50=1.200  p75=1.375
    #     ratio==1.0（平局）占 23.6%
    #
    # 而 1.001 → 1.05 之间 non-func 占比几乎不变（23.6% → 24.1%）。
    # 也就是说 **1.05 这个值没有实际区分作用**，任何 >1.0 的阈值效果
    # 几乎相同 —— 之前在 6 首上「扫」出 1.05 是虚假的精度。
    #
    # 真正起作用的是「是否平局」：23.6% 的小节两个模板相似度**完全相等**
    # （余弦相似度在稀疏向量上的固有现象）。这类小节是真实的音乐歧义
    # （如 Cm7 既是 i 也是 V7/IV），判 non-func 是诚实的。
    #
    # 所以判据改为显式的平局检测 + 一个保守的显著性余量。
    ratio = best_sim / max(second_sim, 0.01)
    if best_sim - second_sim < TIE_EPSILON:
        # 相似度相同 → 真实歧义，无法区分
        return {'func': 'non-func', 'ratio': round(ratio, 3),
                'best_sim': round(best_sim, 3), 'reason': 'tie'}
    if ratio < RATIO_THRESHOLD:
        return {'func': 'non-func', 'ratio': round(ratio, 3),
                'best_sim': round(best_sim, 3), 'reason': 'ambiguous'}

    # v0.4.2-fix42: **移除**调外音级规则（含升降号 → 判 SDom）。
    #
    # 这条规则是 v0.4.2-fix37 在 **6 首**曲子上验证的（"BWV846 上 bar 级
    # 一致率 65% → 85%"），推广到 111 首 music21 抽样语料（13349 小节，
    # 26 个目录，14~20 世纪）后暴露为过拟合：
    #
    #     规则开: T=14%  SD=8%   D=9%   SDom=44%  non-func=24%
    #     规则关: T=28%  SD=18%  D=18%  SDom=12%  non-func=24%
    #
    # SDom 从 12% 涨到 44%，成了最大的单一功能来源 —— 副属和弦在真实
    # 音乐里远没这么常见。原因是门槛 0.3 偏低：全语料调外位置的值中位
    # 数是 0.5，72% 的小节被判「含调外音」（大量经过音/装饰音被当成
    # 和弦音）。
    #
    # 保留 `use_chromatic_rule` 参数（已无效果）以免破坏调用方签名。
    _ = use_chromatic_rule

    return {'func': best_func, 'ratio': round(ratio, 3),
            'best_sim': round(best_sim, 3), 'reason': None}


def _section_start_bars(ssf_data: dict) -> list[int]:
    """Return the first bar index of each section, index-aligned with tonic_fields.

    Only `section_start_bars` (schema_version >= 3) is a bar-indexed field.
    `section_boundaries` holds TOKEN offsets and must never be compared
    against bar numbers — doing so silently collapses every bar into
    section 0, because a token offset always exceeds the bar count.
    """
    starts = ssf_data.get('section_start_bars')
    if starts is None:
        raise ValueError(
            'SSF data has no section_start_bars (schema_version '
            f"{ssf_data.get('schema_version', '<missing>')}). "
            'Regenerate the SSF annotation with scripts/generate_ssf.py; '
            'section_boundaries is token-indexed and cannot be used here.'
        )
    starts = sorted({int(b) for b in starts})
    if not starts or starts[0] != 0:
        starts = [0] + starts
    return starts


def annotate_from_ssf(ssf_data: dict) -> dict:
    """从 SSF 数据标注三粒度功能和声 (v3)。"""
    tonic_fields = ssf_data.get('tonic_fields', [])
    local_fields = ssf_data.get('local_fields', {})
    beat_fields = ssf_data.get('beat_fields', {})

    # ── 段落级: 无 Markov ──
    section_funcs = []
    for i, tf in enumerate(tonic_fields):
        result = classify_ssf_vector(tf, prev_func=None)
        result['section'] = i
        section_funcs.append(result)

    # ── 小节级: 带 Markov ──
    bar_funcs = []
    prev_bar_func = 'T'  # 初始假设

    # num_bars must cover the whole piece. Deriving it from the highest
    # beat_fields / local_fields key drops trailing bars that contain only
    # rests, so bar_funcs ends up shorter than the token stream and
    # dataset.py fills those bars with "unknown".
    num_bars = ssf_data.get('num_bars')
    if not isinstance(num_bars, int) or num_bars <= 0:
        keys = list(beat_fields.keys()) + list(local_fields.keys())
        num_bars = (max(int(k) for k in keys) + 1) if keys else max(1, len(tonic_fields) * 8)

    boundaries = _section_start_bars(ssf_data)

    for b in range(num_bars):
        # 找该 bar 所属 section 的 TonicField
        sec_idx = 0
        for i in range(len(boundaries)):
            if b >= boundaries[i]:
                sec_idx = i
        base_tf = tonic_fields[sec_idx] if sec_idx < len(tonic_fields) else [0.5] * 12

        # 合成 bar 级 SSF = TonicField + LocalField delta
        bar_ssf = list(base_tf)
        b_str = str(b)
        if b_str in local_fields:
            delta = local_fields[b_str]
            for j in range(12):
                bar_ssf[j] = max(0.0, min(1.0, bar_ssf[j] + delta[j]))

        # 如果该 bar 有 BeatField, 优先用 BeatField 的聚合 (更精确)
        if b_str in beat_fields:
            beats = beat_fields[b_str]
            if beats:
                # 聚合所有 beat 的 SSF
                agg = [0.0] * 12
                n = 0
                for pos_str, bf in beats.items():
                    for j in range(12):
                        agg[j] += bf[j]
                    n += 1
                bar_ssf = [v / n for v in agg]

        result = classify_ssf_vector(bar_ssf, prev_func=prev_bar_func)
        result['bar'] = b
        bar_funcs.append(result)
        if result['func'] != 'non-func':
            prev_bar_func = result['func']

    # ── 节拍级: 主粒度, 局部 Markov ──
    #
    # v0.4.2-fix37: beat 级用**原单一模板**（BEAT_TEMPLATES）+ 关闭调外
    # 音级规则。
    #
    # beat_fields 是单拍窗口的场，往往只含 1~2 个音。扩展模板后单音在
    # T/SD/SDom 之间相似度趋同 → 大量 non-func 或过度判 SDom，实测：
    #   - beat_funcs 从 164 T / 208 D / 50 SD 变成 479 non-func
    #   - bar32 的 D→T 转换消失 → cadence 检测从 6 个降到 0~2 个
    #
    # beat 级恰恰是 cadence 检测的输入（detect_cadences 依赖相邻 beat 的
    # D→T / SD→T 转换），序列被抹平会让整个终止式标注失效。
    # 而扩展模板只对 bar 级（窗口大、音级信息足）有收益（65% → 79%）。
    beat_funcs = []
    for b_str, beats in sorted(beat_fields.items(), key=lambda x: int(x[0])):
        b = int(b_str)
        prev_beat_func = 'T'
        for pos_str, bf in sorted(beats.items(), key=lambda x: int(x[0])):
            pos = int(pos_str)
            result = classify_ssf_vector(
                bf, prev_func=prev_beat_func,
                templates=BEAT_TEMPLATES, use_chromatic_rule=False)
            result['bar'] = b
            result['pos'] = pos
            beat_funcs.append(result)
            if result['func'] != 'non-func':
                prev_beat_func = result['func']

    # v0.4.2-fix38: 给每个 bar 标注补 `func_changes`（本小节内功能变化次数）。
    #
    # ## 为什么需要它
    #
    # `bar_funcs` 是**每小节一个功能**，但实测没有任何一首曲子满足
    # 「一小节一个和弦」：
    #     bach_bwv846        平均 2.76 个功能/小节
    #     clara_opus17_mv3   平均 3.34 个功能/小节
    #     joplin_maple_leaf  平均 2.74 个功能/小节
    #
    # 所以 `bar_funcs` 必然是过度简化。它用的是「TonicField + LocalField
    # delta」合成场单独分类，实测与乐理判断一致率 85%（BWV846）——
    # 比「beat 级多数投票」的 62% 好，所以保留这个算法。
    #
    # 但语义必须诚实：`func_changes` 明确告诉下游「这一小节的功能其实
    # 变了几次」。0 表示这一小节确实是单一功能，>=1 表示 bar_funcs 抓到
    # 的只是主导功能。
    _beats_by_bar: dict[int, list[str]] = {}
    for entry in beat_funcs:
        _beats_by_bar.setdefault(entry.get('bar', -1), []).append(
            entry.get('func', ''))
    for entry in bar_funcs:
        b = entry.get('bar', -1)
        seq = [f for f in _beats_by_bar.get(b, []) if f != 'non-func']
        # v0.4.2-fix38: 用「不同功能数」而非「相邻变化次数」。
        #
        # beat 级判定本身有噪声（T/D/SDom 在单拍窗口里相似度接近），
        # 相邻比较会把噪声放大成大量「变化」—— 实测 BWV846 bar0 显示
        # 8 次变化，而这一小节实际只有 C 和 D 两个和弦。
        # 去重计数更稳定：2 表示这一小节出现了 2 种功能。
        entry['func_distinct'] = len(set(seq))
        entry['func_changes'] = sum(
            1 for i in range(len(seq) - 1) if seq[i] != seq[i + 1])

    return {
        'version': 3,
        'section_funcs': section_funcs,
        'bar_funcs': bar_funcs,
        'beat_funcs': beat_funcs,
    }


# ── Worker ───────────────────────────────────────────────

_worker_store = None


def _worker_init(lmdb_path: str):
    """Pool initializer: 每个 worker 进程打开一次只读 LMDB。"""
    global _worker_store
    from chopinote_dataset.lmdb_store import LMDBStore
    _worker_store = LMDBStore.open(lmdb_path, readonly=True, map_size=350 * 1024**3)


def _process_one(file_id: str) -> dict:
    """Worker: 从 LMDB 读 SSF → 分类功能和声。"""
    global _worker_store
    store = _worker_store
    if store is None:
        return {'status': 'error', 'file_id': file_id, 'reason': 'store not initialized'}

    try:
        ssf_data = store.get_ssf(file_id)
    except Exception as e:
        return {'status': 'error', 'file_id': file_id, 'reason': str(e)}

    if ssf_data is None:
        return {'status': 'skip', 'file_id': file_id, 'reason': 'no_ssf'}

    try:
        data = annotate_from_ssf(ssf_data)
    except Exception as e:
        return {'status': 'error', 'file_id': file_id, 'reason': str(e)}

    return {'status': 'ok', 'file_id': file_id, 'data': data}


# ── CLI ────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description='功能和声标注 (LMDB, 读 SSF)')
    ap.add_argument('command', choices=['annotate'])
    ap.add_argument('--lmdb-path', required=True, help='LMDB 路径 (读写)')
    ap.add_argument('--num-workers', type=int, default=25)
    args = ap.parse_args()

    from chopinote_dataset.lmdb_store import LMDBStore

    # v0.4.2-fix36: 进度文件目录可配置（原先硬编码 /root/autodl-tmp，
    # 在非 AutoDL 环境不存在且无权创建子目录）。
    _prog_dir = os.environ.get('CHOPINOTE_PROGRESS_DIR') or os.path.join(
        os.path.dirname(os.path.abspath(args.lmdb_path)), '.progress')
    try:
        os.makedirs(_prog_dir, exist_ok=True)
    except OSError:
        _prog_dir = os.path.join('/tmp', 'chopinote_progress')
        os.makedirs(_prog_dir, exist_ok=True)
    PENDING_FILE = os.path.join(_prog_dir, 'func_pending.txt')
    DONE_FILE = os.path.join(_prog_dir, 'func_done.txt')

    # ── Phase 1: 获取待处理列表 ──
    print("[Phase 1] 获取待处理列表...", flush=True)
    t0 = time.time()

    done_ids = set()
    if os.path.exists(DONE_FILE):
        with open(DONE_FILE) as f:
            for line in f:
                line = line.strip()
                if line:
                    done_ids.add(line)
        print(f"  已完成 (from file): {len(done_ids)}", flush=True)

    if os.path.exists(PENDING_FILE):
        # 快速路径: 从进度文件恢复
        print("  从进度文件恢复...", flush=True)
        pending_ids = []
        with open(PENDING_FILE) as f:
            for line in f:
                line = line.strip()
                if line and line not in done_ids:
                    pending_ids.append(line)
        print(f"  待标注: {len(pending_ids)} ({time.time() - t0:.1f}s)", flush=True)
    else:
        # 首次: 全量 LMDB 扫描 — 所有有 SSF 的文件都处理 (覆盖 v2)
        print("  首次运行, 扫描 LMDB (仅此一次)...", flush=True)
        ro_store = LMDBStore.open(args.lmdb_path, readonly=True, map_size=350 * 1024**3)
        try:
            has_ssf = set()
            with ro_store.env.begin(db=ro_store.main_db) as txn:
                cursor = txn.cursor()
                prefix = LMDBStore.version_prefix()
                if cursor.set_range(prefix):
                    for key, _ in cursor:
                        if not key.startswith(prefix):
                            break
                        parts = key.decode('utf-8').split(':')
                        if len(parts) >= 3 and parts[2] == 'ssf':
                            has_ssf.add(parts[1])
                    cursor.close()
        finally:
            ro_store.close()

        pending_ids = sorted(has_ssf)
        if done_ids:
            pending_ids = [f for f in pending_ids if f not in done_ids]

        print(f"  有 SSF: {len(has_ssf)}")
        print(f"  待标注: {len(pending_ids)}")
        print(f"  扫描耗时: {time.time() - t0:.1f}s", flush=True)

        with open(PENDING_FILE, 'w') as f:
            for fid in pending_ids:
                f.write(fid + '\n')
        print(f"  进度文件已保存: {PENDING_FILE}", flush=True)

    if not pending_ids:
        print("无需标注，全部完成。")
        return

    # ── Phase 2: 并行标注 ──
    print(f"\n[Phase 2] 启动 {args.num_workers} workers...", flush=True)
    stats = Counter()
    start = time.time()
    completed = 0
    error_samples = []
    skip_reasons = Counter()
    total_pending = len(pending_ids)
    BATCH_SIZE = 2000
    WRITE_CHUNK = 100000

    done_fh = open(DONE_FILE, 'a')
    pool = mp.Pool(args.num_workers, initializer=_worker_init,
                   initargs=(args.lmdb_path,))
    write_store = LMDBStore.open(args.lmdb_path, readonly=False, map_size=350 * 1024**3)

    try:
        for chunk_start in range(0, len(pending_ids), WRITE_CHUNK):
            chunk = pending_ids[chunk_start:chunk_start + WRITE_CHUNK]
            batch = []

            for result in pool.imap_unordered(_process_one, chunk, chunksize=50):
                completed += 1
                status = result['status']
                stats[status] += 1

                if status == 'ok':
                    fid = result['file_id']
                    batch.append((fid, 'func', result['data']))
                    del result['data']
                elif status == 'error' and len(error_samples) < 5:
                    error_samples.append(f"{result['file_id']}: {result.get('reason', '?')}")
                elif status == 'skip':
                    skip_reasons[result.get('reason', '?')] += 1

                if len(batch) >= BATCH_SIZE:
                    _flush_batch(write_store, batch)
                    for fid, _, _ in batch:
                        done_fh.write(fid + '\n')
                    batch.clear()

                del result

                if completed % 50000 == 0:
                    elapsed = time.time() - start
                    rate = completed / max(1, elapsed)
                    eta = (total_pending - completed) / max(1, rate)
                    print(f"  进度: {completed}/{total_pending} "
                          f"({100*completed/total_pending:.0f}%), "
                          f"{rate:.0f} f/s, ETA {eta:.0f}s, "
                          f"ok={stats['ok']}, err={stats['error']}, skip={stats['skip']}",
                          flush=True)
                    if error_samples:
                        print(f"  错误样本: {error_samples[:3]}", flush=True)
                    if skip_reasons:
                        print(f"  跳过原因: {dict(skip_reasons.most_common(3))}", flush=True)
                    gc.collect()

            if batch:
                _flush_batch(write_store, batch)
                for fid, _, _ in batch:
                    done_fh.write(fid + '\n')
                batch.clear()
            done_fh.flush()
            gc.collect()

    finally:
        pool.terminate()
        pool.join()
        done_fh.close()
        write_store.close()

    elapsed = time.time() - start
    print(f"\n完成! {elapsed:.0f}s")
    print(f"  成功: {stats['ok']}")
    print(f"  错误: {stats['error']}")
    print(f"  跳过: {stats['skip']}")
    if error_samples:
        print(f"  错误样本: {error_samples[:5]}")

    # A schema mismatch (e.g. SSF data predating section_start_bars) fails
    # every file. Exit non-zero so an all-error run cannot look like success.
    if stats['error'] and stats['ok'] == 0:
        print("\n[FATAL] 全部标注失败, 未写入任何 func 记录。", flush=True)
        sys.exit(1)


def _flush_batch(store, batch: list):
    if not batch:
        return
    with store.env.begin(db=store.main_db, write=True) as txn:
        for fid, dtype, data in batch:
            store._txn_put(txn, fid, dtype, data)


if __name__ == '__main__':
    main()

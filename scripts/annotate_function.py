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

输出格式 (LMDB key: v4:<file_id>:func):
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
RATIO_THRESHOLD = 1.05

# ── 模板间相似度 (用于调整 Markov 权重) ─────────────────────
# SD vs SDom = 0.735 (共享 pos5), 其他 <0.45
_MARKOV_WEIGHT = 0.2  # Markov prior 权重 (降低以避免过强偏置)

# ── Markov 转移概率 ────────────────────────────────────────
MARKOV_TRANSITION = {
    'T':    {'T': 0.25, 'SD': 0.40, 'D': 0.30, 'SDom': 0.05},
    'SD':   {'T': 0.15, 'SD': 0.20, 'D': 0.55, 'SDom': 0.10},
    'D':    {'T': 0.65, 'SD': 0.10, 'D': 0.15, 'SDom': 0.10},
    'SDom': {'T': 0.10, 'SD': 0.00, 'D': 0.80, 'SDom': 0.10},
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
    ratio = best_sim / max(second_sim, 0.01)
    if ratio < RATIO_THRESHOLD:
        return {'func': 'non-func', 'ratio': round(ratio, 3),
                'best_sim': round(best_sim, 3), 'reason': 'ambiguous'}

    # v0.4.2-fix37: 调外音级规则 —— 含升降号的和弦优先判 SDom。
    #
    # 副属和弦（V7/V = D-F#-A、V7/IV = C-E-G-Bb 等）的特征是**含调外
    # 音级**。纯音级模板无法穷举它们的转位/省略根音形态（组合爆炸），
    # 但「大调音阶外有活跃音级」这个信号很稳定。
    #
    # 实测：BWV846 上配合扩展模板，bar 级一致率 65% → 85%（29/34）。
    # 纯音级向量上可到 94%（17/18），但实际标注的场含旋律音/经过音，
    # 达不到；剩余偏差主要是 m29 这类省略根音/七音的和弦（C-F-G 实际是
    # C7 省略三音与七音），纯音级上确实更像 C 大三和弦转位 ——
    # 属信息不足，非判据问题。
    #
    # 门槛取 0.3：SSF 场含经过音/装饰音的小底噪（实测调外位置的值中位
    # 约 0.25~0.29），过低的门槛会把装饰音当和弦音。
    active = ([i for i, v in enumerate(ssf_vec)
               if v > 0.3 and i not in _MAJOR_SCALE_POSITIONS]
              if use_chromatic_rule else [])
    if active:
        return {'func': 'SDom', 'ratio': round(max(ratio, 1.5), 3),
                'best_sim': round(best_sim, 3), 'reason': None}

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

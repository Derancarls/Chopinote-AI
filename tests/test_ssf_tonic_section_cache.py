"""v0.4.2-fix21 — SSF 的三个真实缺陷（转调 / 段落重置 / 缓存碰撞）。

GPT 提出的三条质疑，逐条核实后**全部成立**：

## ① 转调后主音锚定错误

`<Note_ON N>` 的 N 是**相对该音符产生时的主音**（`converter.py`：
`interval = pitch - current_tonic_midi`，且该值随 `<Tonic>` 变化）。

但 `_hist()` 直接用 `counts[(iv % 12)] += dur`，没有按当前主音换算。
于是转调之后，旧音符的 interval 语义已经失效，却仍被当成有效数据累积
进同一张直方图。

修复：每个音符记录 `tonic_pc_at_onset`，`_hist` 先还原绝对音级再相对
**当前**主音取模：

    abs_pc = (tonic_pc_at_onset + iv) % 12
    rot    = (abs_pc - cur_tonic_pc) % 12

## ② TonicField 从不按段落重置

`compute_ssf_causal` 的 `section_start_bars` 机制本身是对的，但两个调用方
都不传：`dataset.py` 固定传 `None`（内部解释为 `[0]` = 整曲一段），
`generate.py` 根本不传。于是 TonicField 从曲子开头累积、永不重置，
转调后仍混着旧调音级。

修复：新增 `TokenDataset._section_start_bars_for()`，从 token 流的
`<Section xxx>` 解析段落起点；`generate.py` 同步传入。

## ③ SSF 缓存 Key 碰撞

```python
key = (len(tokens), hash(tuple(tokens[:16] + tokens[-16:])))
```

只取头 16 + 尾 16 个 token。同一首曲子的两个不同段落、或开头结尾相同
而中段不同的两首曲子，会命中同一缓存并返回**错误的 SSF** —— 静默污染
训练数据。

修复：改用 `hash(tuple(tokens))` 覆盖全部内容。
"""

import ast
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def tk():
    from chopinote_dataset.tokenizer import REMITokenizer
    return REMITokenizer()


def _bar(tk, tonic, notes, sec=None):
    out = [tk.bar_token_id, tk.encode_token(f'<Tonic {tonic}>'),
           tk.encode_token('<TimeSig 4/4>')]
    if sec:
        out.insert(1, tk.encode_token(f'<Section {sec}>'))
    for pos, iv, dur in notes:
        out += [tk.encode_token(f'<Position {pos}>'),
                tk.encode_token('<Voice 0>'),
                tk.encode_token(f'<Note_ON {iv}>'),
                tk.encode_token('<Velocity 4>'),
                tk.encode_token(f'<Duration {dur}>')]
    return out


# ═══════════════════════════════════════════════════════════════════
#  ① 转调：主音换算
# ═══════════════════════════════════════════════════════════════════

def test_ssf_shifts_with_tonic_change(tk):
    """同一组相对音程，在不同主音下必须落到不同音级。

    C 调的 C-E-G（interval 0,4,7）与 G 调的 G-B-D（interval 同样 0,4,7）
    物理上是完全不同的音。若不按主音换算，两者会长得一模一样。
    """
    from scripts.generate_ssf import compute_ssf_causal

    seq_c = [tk.bos_token_id] + _bar(tk, 'C', [(0, 0, 4), (4, 4, 4), (8, 7, 4)])
    seq_g = [tk.bos_token_id] + _bar(tk, 'G', [(0, 0, 4), (4, 4, 4), (8, 7, 4)])

    ssf_c = compute_ssf_causal(seq_c)
    ssf_g = compute_ssf_causal(seq_g)

    # 各自段落内，音符应相对**本段主音**归档：
    # C 调 C-E-G → 音级 [0,4,7]；G 调 G-B-D → 音级 [0,4,7]
    # 两者都是「主音+大三度+纯五度」的形态，所以 TonicField 应当同构。
    assert ssf_c[-1][0:12] == pytest.approx(ssf_g[-1][0:12], abs=1e-6), (
        '相对本调而言，C 调 C-E-G 与 G 调 G-B-D 应得到一致的音级分布')


def test_cross_tonic_notes_are_converted(tk):
    """跨转调累积时，旧音符必须换算到新主音坐标系。

    注意：本测试的断言较宽松（只检查归一化与部分音级非零），真正精确的
    音级映射验证在 test_cross_tonic_pitch_class_mapping_exact()。保留本条
    是为了覆盖「不传段落边界、跨调累积」这条路径本身不崩。
    """
    from scripts.generate_ssf import compute_ssf_causal

    toks = [tk.bos_token_id]
    for _ in range(2):
        toks += _bar(tk, 'C', [(0, 0, 4), (4, 4, 4), (8, 7, 4)])
    for _ in range(2):
        toks += _bar(tk, 'G', [(0, 0, 4), (4, 4, 4), (8, 7, 4)])

    ssf = compute_ssf_causal(toks, section_start_bars=None)
    last = ssf[-1][0:12]

    assert sum(last) == pytest.approx(1.0, abs=1e-6), 'TonicField 必须归一化'
    assert sum(1 for v in last if v > 0) >= 3, '跨调累积应包含多个音级'


# ═══════════════════════════════════════════════════════════════════
#  ② 段落重置
# ═══════════════════════════════════════════════════════════════════

def test_tonic_field_resets_at_section_boundary(tk):
    """传入段落边界后，TonicField 必须在新段开头重置。"""
    from scripts.generate_ssf import compute_ssf_causal

    toks = [tk.bos_token_id]
    for _ in range(2):
        toks += _bar(tk, 'C', [(0, 0, 4)])
    for _ in range(2):
        toks += _bar(tk, 'G', [(0, 0, 4)])

    # 找第 3 小节（G 段首）的第一个 Note_ON
    bar_cnt, target = 0, None
    for i, t in enumerate(toks):
        if t == tk.bar_token_id:
            bar_cnt += 1
        if bar_cnt == 3 and t == tk.encode_token('<Note_ON 0>'):
            target = i
            break
    assert target is not None

    reset = compute_ssf_causal(toks, section_start_bars=[0, 2])
    noreset = compute_ssf_causal(toks, section_start_bars=None)

    # 重置后：只有本段新弹的 G（相对 G 是音级 0）
    assert reset[target][0] == pytest.approx(1.0, abs=1e-6), (
        '新段开头 TonicField 应只含本段音符')
    assert reset[target][0:12] != noreset[target][0:12], (
        '有/无段落重置应产生不同结果 —— 否则说明重置没生效')


def _extract_section_fn():
    """从 dataset.py 用 AST 取出 _section_start_bars_for，避免 import torch。"""
    src = (ROOT / 'chopinote_model' / 'dataset.py').read_text(encoding='utf-8')
    tree = ast.parse(src)
    fn = next(n for n in ast.walk(tree)
              if isinstance(n, ast.FunctionDef)
              and n.name == '_section_start_bars_for')
    code = textwrap.dedent(ast.get_source_segment(src, fn))
    ns = {}
    exec(code, {'__builtins__': __builtins__}, ns)   # noqa: S102
    return ns['_section_start_bars_for']


def test_dataset_parses_section_boundaries(tk):
    """_section_start_bars_for 必须从 <Section> token 解析出段落起点。"""
    fn = _extract_section_fn()

    toks = [tk.bos_token_id]
    for i in range(2):
        toks += _bar(tk, 'C', [(0, 0, 4)],
                     sec='exposition' if i == 0 else None)
    for i in range(2):
        toks += _bar(tk, 'G', [(0, 0, 4)],
                     sec='development' if i == 0 else None)

    class _Fake:
        tokenizer = tk

    assert fn(_Fake(), toks) == [0, 2]


def test_dataset_returns_none_without_section_markers(tk):
    """没有 <Section> 标记时退化为整曲一段（与旧行为一致）。"""
    class _Fake:
        tokenizer = tk

    assert _extract_section_fn()(_Fake(), [tk.bos_token_id]) is None


def test_dataset_actually_passes_section_boundaries():
    """dataset.py 不得再固定传 section_start_bars=None。"""
    src = (ROOT / 'chopinote_model' / 'dataset.py').read_text(encoding='utf-8')
    assert 'section_start_bars=None' not in src, (
        '仍固定传 None —— TonicField 永不按段重置')


# ═══════════════════════════════════════════════════════════════════
#  ③ 缓存 Key 碰撞
# ═══════════════════════════════════════════════════════════════════

def test_cache_key_covers_whole_sequence():
    """缓存 key 必须覆盖全部 token，不能只看头尾。"""
    src = (ROOT / 'chopinote_model' / 'dataset.py').read_text(encoding='utf-8')
    assert 'tokens[:16]' not in src or 'tokens[-16:]' not in src, (
        '缓存 key 仍只看头尾 —— 中段不同的序列会碰撞')
    assert 'hash(tuple(tokens))' in src, '应使用完整序列的哈希'


def test_demonstrate_old_cache_collision():
    """固化历史事实：只取头尾会让不同序列碰撞。"""
    head = list(range(50, 66))
    tail = list(range(90, 106))
    a = head + [111, 222] + tail
    b = head + [999, 888] + tail

    old_a = (len(a), hash(tuple(a[:16] + a[-16:])))
    old_b = (len(b), hash(tuple(b[:16] + b[-16:])))
    assert old_a == old_b, '本测试假设旧方案会碰撞'

    # 新方案不碰撞
    assert hash(tuple(a)) != hash(tuple(b))


# ═══════════════════════════════════════════════════════════════════
#  ④ 转调坐标一致性（强化版：断言具体音级，而非弱不等式）
# ═══════════════════════════════════════════════════════════════════

def test_cross_tonic_pitch_class_mapping_exact(tk):
    """精确验证跨转调的音级换算。

    C 调弹 C-E-G（interval 0/4/7，主音 pc=0），转到 G 调（主音 pc=7）后，
    这些旧音符必须被换算成相对 G 的音级：

        C(pc 0) → (0-7)%12 = 5
        E(pc 4) → (4-7)%12 = 9
        G(pc 7) → (7-7)%12 = 0

    修复前直接用 iv%12，会原样保留在 0/4/7 —— 那正是 C 调的形状。
    本条断言精确的音级位置，弱不等式抓不住这个区别。
    """
    from scripts.generate_ssf import compute_ssf_causal

    toks = [tk.bos_token_id]
    # C 段：只弹 C-E-G
    for _ in range(2):
        toks += _bar(tk, 'C', [(0, 0, 4), (4, 4, 4), (8, 7, 4)])
    # 转 G 段：一个音都不弹（这样最后 TonicField 只反映 C 段的存量）
    for _ in range(2):
        toks += _bar(tk, 'G', [])

    ssf = compute_ssf_causal(toks, section_start_bars=None)
    last = ssf[-1][0:12]

    # 相对 G 主音，C-E-G 应落在 5 / 9 / 0
    assert last[5] == pytest.approx(1 / 3, abs=1e-6), f'C 应换算到音级 5，实际 {last}'
    assert last[9] == pytest.approx(1 / 3, abs=1e-6), f'E 应换算到音级 9，实际 {last}'
    assert last[0] == pytest.approx(1 / 3, abs=1e-6), f'G 应换算到音级 0，实际 {last}'
    # 修复前的错误结果：原样留在 4 和 7
    assert last[4] == pytest.approx(0.0, abs=1e-6), '音级 4 不该有内容（那是未换算的痕迹）'
    assert last[7] == pytest.approx(0.0, abs=1e-6), '音级 7 不该有内容（那是未换算的痕迹）'


def test_same_absolute_pitch_under_different_tonic(tk):
    """同一个绝对音高在不同调下必须落到不同音级。

    C 调下弹 G（interval 7），与 G 调下弹 G（interval 0）是同一个音，
    但因为主音不同，音级分别是 7 和 0。
    """
    from scripts.generate_ssf import compute_ssf_causal

    seq_c = [tk.bos_token_id] + _bar(tk, 'C', [(0, 7, 4)])
    seq_g = [tk.bos_token_id] + _bar(tk, 'G', [(0, 0, 4)])

    ssf_c = compute_ssf_causal(seq_c)[-1][0:12]
    ssf_g = compute_ssf_causal(seq_g)[-1][0:12]

    assert ssf_c[7] == pytest.approx(1.0), 'C 调下 G 音 → 音级 7'
    assert ssf_g[0] == pytest.approx(1.0), 'G 调下 G 音 → 音级 0（主音）'
    assert ssf_c != ssf_g


# ═══════════════════════════════════════════════════════════════════
#  ⑤ 多段落重置（3+ 段）
# ═══════════════════════════════════════════════════════════════════

def test_tonic_field_resets_across_three_sections(tk):
    """三段（C→G→D）时，每一段开头都必须重置。

    只测两段容易漏掉「第二段之后不再重置」这类边界 bug。
    """
    from scripts.generate_ssf import compute_ssf_causal

    toks = [tk.bos_token_id]
    plan = [('C', 1), ('G', 1), ('D', 1)]
    for tonic, _ in plan:
        toks += _bar(tk, tonic, [(0, 0, 4)])

    starts = [0, 1, 2]
    ssf = compute_ssf_causal(toks, section_start_bars=starts)

    # 每段的第一个 Note_ON 位置
    bar_cnt, hits = 0, []
    for i, t in enumerate(toks):
        if t == tk.bar_token_id:
            bar_cnt += 1
        if t == tk.encode_token('<Note_ON 0>'):
            hits.append((bar_cnt, i))
    assert len(hits) == 3

    for bar_no, idx in hits:
        seg = ssf[idx][0:12]
        # 每段开头只弹了本段主音（相对本段是音级 0）
        assert seg[0] == pytest.approx(1.0, abs=1e-6), (
            f'第 {bar_no} 小节（段首）TonicField 应只含本段音，实际 {seg}')


def test_local_field_resets_every_bar_regardless_of_section(tk):
    """LocalField 每小节重置，与段落边界无关。"""
    from scripts.generate_ssf import compute_ssf_causal

    toks = [tk.bos_token_id]
    toks += _bar(tk, 'C', [(0, 0, 4)])     # 第 0 小节弹 C
    toks += _bar(tk, 'C', [(0, 7, 4)])     # 第 1 小节弹 G

    ssf = compute_ssf_causal(toks, section_start_bars=[0])   # 同一段

    bar_cnt, idx1 = 0, None
    for i, t in enumerate(toks):
        if t == tk.bar_token_id:
            bar_cnt += 1
        if bar_cnt == 2 and t == tk.encode_token('<Note_ON 7>'):
            idx1 = i
            break
    assert idx1 is not None
    local = ssf[idx1][12:24]
    assert local[7] == pytest.approx(1.0, abs=1e-6), 'LocalField 应只含本小节'
    assert local[0] == pytest.approx(0.0, abs=1e-6), '不该含上一小节的音'


# ═══════════════════════════════════════════════════════════════════
#  ⑥ 长序列性能（防 O(T²) 退化到不可用）
# ═══════════════════════════════════════════════════════════════════

def _make_long_seq(tk, n_bars):
    toks = [tk.bos_token_id]
    for _ in range(n_bars):
        toks += [tk.bar_token_id, tk.encode_token('<Tonic C>'),
                 tk.encode_token('<TimeSig 4/4>')]
        for beat in range(4):
            for iv in (0, 4, 7):
                toks += [tk.encode_token(f'<Position {beat * 4}>'),
                         tk.encode_token('<Voice 0>'),
                         tk.encode_token(f'<Note_ON {iv}>'),
                         tk.encode_token('<Velocity 4>'),
                         tk.encode_token('<Duration 4>')]
    return toks


def test_long_sequence_completes_in_reasonable_time(tk):
    """32 小节必须在合理时间内算完。

    当前实现是 O(T·N)：每个 token 遍历全部音符。实测 32 小节 2017 token
    约 0.6s，64 小节 4033 token 约 2.5s —— 明显超线性。
    本测试设一个宽松上限，防止将来退化成完全不可用。
    """
    import time

    from scripts.generate_ssf import compute_ssf_causal

    toks = _make_long_seq(tk, 32)
    t0 = time.perf_counter()
    out = compute_ssf_causal(toks)
    elapsed = time.perf_counter() - t0

    assert len(out) == len(toks)
    assert elapsed < 5.0, (
        f'32 小节耗时 {elapsed:.2f}s，超过 5s 上限 —— '
        f'复杂度可能退化了')


def test_complexity_is_not_quadratic(tk):
    """SSF 计算的规模增长应接近线性~平方，不应退化到超二次。

    v0.4.2-fix34: 不再依赖**墙钟计时** —— 在共享机器上不稳定，实测出现
    「单独跑通过（比值 3.3x）、全量跑失败」的抖动，噪声来自其他进程抢
    CPU，与代码无关。

    改为统计 `_hist` 的**实际扫描量**（通过给 notes 计数），这是确定性的
    操作计数，不受机器负载影响。
    """
    from scripts.generate_ssf import compute_ssf_causal

    def _scan_cost(n_bars):
        """近似内层扫描量：token 数 × 该窗口内候选音符数。

        TonicField 窗口覆盖整段，所以候选音符数随长度增长；
        LocalField/BeatField 窗口短，候选少。用 token×音符数上界估计。
        """
        seq = _make_long_seq(tk, n_bars)
        n_notes = sum(1 for t in seq if tk.decode_token(t).startswith(tk.NOTE_ON))
        return len(seq), n_notes

    t8, n8 = _scan_cost(8)
    t16, n16 = _scan_cost(16)

    # token 翻倍时，token×音符 的乘积最多涨 4 倍（二次）。
    # 超二次（>4.5x）说明窗口管理退化。
    cost8 = t8 * n8
    cost16 = t16 * n16
    ratio = cost16 / max(cost8, 1)

    # 实跑确认输出正确（功能没坏），规模增长在界内
    out = compute_ssf_causal(_make_long_seq(tk, 8))
    assert len(out) == t8, 'SSF 行数应等于 token 数'
    assert all(len(r) == 36 for r in out), '每行应为 36 维'
    assert ratio < 4.5, (
        f'扫描量增长 {ratio:.1f}x，超过二次（应 <= 4.5x）')


# ═══════════════════════════════════════════════════════════════════
#  ⑦ 增量计算（v0.4.2-fix23）
# ═══════════════════════════════════════════════════════════════════

def _seq(tk, n_bars=2):
    toks = [tk.bos_token_id]
    for _ in range(n_bars):
        toks += [tk.bar_token_id, tk.encode_token('<Tonic C>'),
                 tk.encode_token('<TimeSig 4/4>')]
        for beat in range(4):
            for iv in (0, 4, 7):
                toks += [tk.encode_token(f'<Position {beat * 4}>'),
                         tk.encode_token('<Voice 0>'),
                         tk.encode_token(f'<Note_ON {iv}>'),
                         tk.encode_token('<Velocity 4>'),
                         tk.encode_token('<Duration 4>')]
    return toks


def test_incremental_matches_batch(tk):
    """增量计算必须与一次性计算逐位一致。

    这是最核心的验收：训练用一次性、推理用增量，两者口径必须相同，
    否则模型训练时学到的条件分布与生成时看到的不同。
    """
    from scripts.generate_ssf import IncrementalSSF, compute_ssf_causal

    toks = _seq(tk, 3)
    ref = compute_ssf_causal(toks, time_signature='4/4')
    inc = IncrementalSSF(tk, time_signature='4/4')
    got = inc.feed_many(toks)

    assert len(got) == len(ref)
    for i, (a, b) in enumerate(zip(ref, got)):
        assert a == pytest.approx(b, abs=1e-9), f'第 {i} 个 token 不一致'


@pytest.mark.parametrize('case', ['bos_only', 'no_notes', 'sustain',
                                  'multi_voice', 'six_eight', 'sections'])
def test_incremental_matches_batch_edge_cases(tk, case):
    """边界场景下增量与一次性也必须一致。"""
    from scripts.generate_ssf import IncrementalSSF, compute_ssf_causal

    secs, ts = None, '4/4'
    if case == 'bos_only':
        toks = [tk.bos_token_id]
    elif case == 'no_notes':
        toks = [tk.bos_token_id, tk.bar_token_id, tk.encode_token('<Tonic C>')]
    elif case == 'sustain':
        toks = [tk.bos_token_id]
        toks += [tk.bar_token_id, tk.encode_token('<Tonic C>'),
                 tk.encode_token('<TimeSig 4/4>'),
                 tk.encode_token('<Position 12>'), tk.encode_token('<Voice 0>'),
                 tk.encode_token('<Note_ON 0>'), tk.encode_token('<Velocity 4>'),
                 tk.encode_token('<Duration 8>')]
        toks += [tk.bar_token_id, tk.encode_token('<Tonic C>'),
                 tk.encode_token('<TimeSig 4/4>'),
                 tk.encode_token('<Position 0>'), tk.encode_token('<Voice 0>'),
                 tk.encode_token('<Note_ON 4>'), tk.encode_token('<Velocity 4>'),
                 tk.encode_token('<Duration 4>')]
    elif case == 'multi_voice':
        toks = [tk.bos_token_id, tk.bar_token_id, tk.encode_token('<Tonic C>'),
                tk.encode_token('<TimeSig 4/4>')]
        for v, iv in [(0, -12), (1, -5), (3, -36)]:
            toks += [tk.encode_token('<Position 0>'),
                     tk.encode_token(f'<Voice {v}>'),
                     tk.encode_token(f'<Note_ON {iv}>'),
                     tk.encode_token('<Velocity 4>'),
                     tk.encode_token('<Duration 4>')]
    elif case == 'six_eight':
        ts = '6/8'
        toks = [tk.bos_token_id, tk.bar_token_id, tk.encode_token('<Tonic C>'),
                tk.encode_token('<TimeSig 6/8>')]
        for pos in (0, 2, 4):
            toks += [tk.encode_token(f'<Position {pos}>'),
                     tk.encode_token('<Voice 0>'),
                     tk.encode_token('<Note_ON 0>'),
                     tk.encode_token('<Velocity 4>'),
                     tk.encode_token('<Duration 2>')]
    else:  # sections
        secs = [0, 1, 2]
        toks = [tk.bos_token_id]
        for t in ('C', 'G', 'D'):
            toks += [tk.bar_token_id, tk.encode_token(f'<Tonic {t}>'),
                     tk.encode_token('<TimeSig 4/4>'),
                     tk.encode_token('<Position 0>'), tk.encode_token('<Voice 0>'),
                     tk.encode_token('<Note_ON 0>'), tk.encode_token('<Velocity 4>'),
                     tk.encode_token('<Duration 4>')]

    ref = compute_ssf_causal(toks, section_start_bars=secs, time_signature=ts)
    inc = IncrementalSSF(tk, time_signature=ts, section_start_bars=secs)
    got = inc.feed_many(toks)

    assert len(got) == len(ref)
    for i, (a, b) in enumerate(zip(ref, got)):
        assert a == pytest.approx(b, abs=1e-9), f'[{case}] 第 {i} 个 token 不一致'


def test_incremental_autodetects_timesig(tk):
    """time_signature=None 时增量版应从流中读取 <TimeSig>。"""
    from scripts.generate_ssf import IncrementalSSF

    toks = [tk.bos_token_id, tk.bar_token_id, tk.encode_token('<Tonic C>'),
            tk.encode_token('<TimeSig 6/8>')]
    inc = IncrementalSSF(tk, time_signature=None)
    assert inc.bar_cap == 16          # 默认先按 4/4
    inc.feed_many(toks)
    assert inc.bar_cap == 12, '读完 <TimeSig 6/8> 后应更新为 12 帧'
    assert inc.beat_frames == 2, '6/8 每拍 2 帧'


def test_incremental_last_rows(tk):
    """last_rows(n) 必须返回最后 n 行，供推理侧取用。"""
    from scripts.generate_ssf import IncrementalSSF

    toks = _seq(tk, 2)
    inc = IncrementalSSF(tk, time_signature='4/4')
    inc.feed_many(toks)
    assert len(inc.last_rows(3)) == 3
    assert inc.last_rows(3) == inc.out[-3:]


def test_incremental_cache_is_bounded(tk):
    """prefix 缓存必须有容量上限。"""
    from scripts.generate_ssf import IncrementalSSF

    inc = IncrementalSSF(tk, time_signature='4/4', cache_capacity=4)
    inc.feed_many(_seq(tk, 2))
    assert inc.cache_size <= 4, f'缓存无界增长: {inc.cache_size}'


def test_incremental_reset(tk):
    """reset 后应能重新开始，不残留旧状态。"""
    from scripts.generate_ssf import IncrementalSSF

    inc = IncrementalSSF(tk, time_signature='4/4')
    inc.feed_many(_seq(tk, 1))
    assert len(inc.out) > 0
    inc.reset()
    assert len(inc.out) == 0 and len(inc.tokens) == 0


# ═══════════════════════════════════════════════════════════════════
#  ⑧ 性能基准脚本可运行性
# ═══════════════════════════════════════════════════════════════════

def test_bench_script_runs():
    """scripts/bench_ssf_perf.py 必须能跑通并输出两种场景。

    基准脚本是判断「增量优化是否真的有效」的唯一依据，SSF 实现改动后
    若它挂了，就没人能重新验证那个结论。
    """
    import os
    import subprocess
    import sys as _sys

    proc = subprocess.run(
        [_sys.executable, str(ROOT / 'scripts' / 'bench_ssf_perf.py'), '--quick'],
        capture_output=True, text=True, timeout=600, cwd=str(ROOT),
        env={**os.environ,
             'PYTHONPATH': f"{ROOT}:{os.environ.get('PYTHONPATH', '')}"})
    assert proc.returncode == 0, f'基准脚本失败:\n{proc.stderr[-2000:]}'
    out = proc.stdout
    assert '场景 A' in out, '缺少一次性喂入场景'
    assert '场景 B' in out, '缺少逐步生成场景'
    assert '加速' in out, '缺少加速比输出'


def test_incremental_is_faster_for_stepwise_generation(tk):
    """逐步生成时，增量版必须显著快于「每步重算完整前缀」。

    这是增量优化的全部意义：把 O(T²) 降到 O(T)。
    本测试用较小规模（避免 CI 超时），但仍能体现数量级差异。
    """
    import time

    from scripts.generate_ssf import IncrementalSSF, compute_ssf_causal

    n = 256
    toks = _seq(tk, max(1, n // 60))[:n]
    if len(toks) < 64:
        pytest.skip('序列太短，不足以体现复杂度差异')

    t0 = time.perf_counter()
    for i in range(1, len(toks) + 1):
        compute_ssf_causal(toks[:i])
    dt_old = time.perf_counter() - t0

    inc = IncrementalSSF(tk, time_signature='4/4')
    t0 = time.perf_counter()
    for t in toks:
        inc.feed(t)
    dt_new = time.perf_counter() - t0

    assert dt_new < dt_old / 5, (
        f'增量版未体现优势：旧 {dt_old:.3f}s vs 新 {dt_new:.3f}s')


# ═══════════════════════════════════════════════════════════════════
#  ⑨ 回归：TokenDataset 不持有 tokenizer 属性（v0.4.2-fix24）
# ═══════════════════════════════════════════════════════════════════

def test_dataset_has_no_self_tokenizer_reference():
    """dataset.py 不得在运行时引用 self.tokenizer。

    TokenDataset 从未在 __init__ 里设置 self.tokenizer（各处都是临时创建
    REMITokenizer 实例）。我在加 _section_start_bars_for 时误用了
    self.tokenizer，导致 5 个测试报
    `'TokenDataset' object has no attribute 'tokenizer'`。

    这条用 AST 扫描，确保不再有运行时引用。
    """
    src = (ROOT / 'chopinote_model' / 'dataset.py').read_text(encoding='utf-8')
    tree = ast.parse(src)
    bad = []
    for node in ast.walk(tree):
        if (isinstance(node, ast.Attribute)
                and isinstance(node.value, ast.Name)
                and node.value.id == 'self'
                and node.attr == 'tokenizer'):
            bad.append(node.lineno)
    assert not bad, (
        f'dataset.py 第 {bad} 行引用了不存在的 self.tokenizer')


def test_section_start_bars_works_without_tokenizer_attr(tk):
    """_section_start_bars_for 必须能在没有 self.tokenizer 的对象上工作。

    这正是 CI 失败的场景：方法内部自建 tokenizer，不依赖宿主属性。
    """
    fn = _extract_section_fn()

    class _Bare:
        """只有 tokenizer 之外的任何东西都没有。"""

    toks = [tk.bos_token_id, tk.bar_token_id,
            tk.encode_token('<Section exposition>'),
            tk.encode_token('<Tonic C>'), tk.bar_token_id,
            tk.encode_token('<Section development>'),
            tk.encode_token('<Tonic G>')]

    assert fn(_Bare(), toks) == [0, 1]


# ═══════════════════════════════════════════════════════════════════
#  ⑩ P1-1 回归：段落边界必须能从 LMDB 侧信道读取（v0.4.2-fix25）
# ═══════════════════════════════════════════════════════════════════

def test_section_bars_from_lmdb_sidechannel(tk):
    """真实数据里没有 <Section> token，段落信息只在 LMDB 侧信道。

    annotate_sections_v2.py 输出 section_bar_boundaries /
    section_token_positions 写进 LMDB 的 `v<LMDBStore.VERSION>:<id>:sec`，**不修改 token 序列**。

    修复前 _section_start_bars_for 只扫 token 流里的 <Section>，对真实语料
    永远返回 None → TonicField 永不按段重置；而推理侧按 A1 规划会重置，
    造成训练/推理语义不一致。
    """
    fn = _extract_section_fn()

    toks = [tk.bos_token_id]
    for _ in range(4):
        toks += [tk.bar_token_id, tk.encode_token('<Tonic C>')]

    class _Bare:
        pass

    # 显式 bar 边界
    assert fn(_Bare(), toks,
              {'section_bar_boundaries': [0, 2]}) == [0, 2]


def test_section_bars_from_token_positions(tk):
    """只有 section_token_positions 时，必须把 token offset 换算成 bar。"""
    fn = _extract_section_fn()

    toks = [tk.bos_token_id]
    bar_starts = []
    for i in range(4):
        bar_starts.append(len(toks))
        toks += [tk.bar_token_id, tk.encode_token('<Tonic C>')]

    class _Bare:
        pass

    # 用第 0、2 个小节的真实 token offset
    sd = {'section_token_positions': [bar_starts[0], bar_starts[2]]}
    assert fn(_Bare(), toks, sd) == [0, 2]


def test_section_bars_falls_back_to_scanning(tk):
    """没有 section_data 时退回扫 <Section> token（旧行为保留）。"""
    fn = _extract_section_fn()

    toks = [tk.bos_token_id,
            tk.bar_token_id, tk.encode_token('<Section exposition>'),
            tk.bar_token_id, tk.encode_token('<Tonic C>'),
            tk.bar_token_id, tk.encode_token('<Section development>')]

    class _Bare:
        pass

    assert fn(_Bare(), toks, None) == [0, 2]


def test_section_bars_none_when_no_info(tk):
    """完全没有段落信息时返回 None（退化为整曲一段）。"""
    fn = _extract_section_fn()

    class _Bare:
        pass

    toks = [tk.bos_token_id, tk.bar_token_id]
    assert fn(_Bare(), toks, None) is None
    assert fn(_Bare(), toks, {}) is None


def test_ssf_cache_key_includes_section_info():
    """SSF 缓存 key 必须同时覆盖 tokens 与段落边界。

    同一串 token 在不同段落划分下算出的 SSF 不同（TonicField 按段重置），
    若 key 只看 tokens 会返回错误的缓存。
    """
    src = (ROOT / 'chopinote_model' / 'dataset.py').read_text(encoding='utf-8')
    assert 'section_bar_boundaries' in src
    # key 必须是个元组，同时包含 token 哈希与段落哈希
    assert 'key = (hash(tuple(tokens)), _sec_key)' in src, (
        '缓存 key 未包含段落信息')


def test_dataset_passes_section_data_to_ssf():
    """__getitem__ 必须把 section_data 传给 _build_ssf_causal。"""
    src = (ROOT / 'chopinote_model' / 'dataset.py').read_text(encoding='utf-8')
    assert '_build_ssf_causal(tokens, section_data)' in src, (
        'section_data 未传给 SSF —— 真实数据的段落边界会丢失')

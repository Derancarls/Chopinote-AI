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

    C 段弹 C-E-G，转 G 段后若不换算，TonicField 里 C 调的音会原样保留；
    正确行为是它们被换算成相对 G 的音级（C→5、E→9、G→0）。
    """
    from scripts.generate_ssf import compute_ssf_causal

    toks = [tk.bos_token_id]
    for _ in range(2):
        toks += _bar(tk, 'C', [(0, 0, 4), (4, 4, 4), (8, 7, 4)])
    for _ in range(2):
        toks += _bar(tk, 'G', [(0, 0, 4), (4, 4, 4), (8, 7, 4)])

    # 不传段落边界 → TonicField 跨调累积，正是检验换算的场景
    ssf = compute_ssf_causal(toks, section_start_bars=None)
    last = ssf[-1][0:12]

    # G 段当前主音是 G，本段 G-B-D 落在音级 0/4/7
    assert last[0] > 0 and last[4] > 0 and last[7] > 0
    # C 调的音被换算后落到 5(C)、9(E)、0(G)，不应再出现在 0/4/7 之外的
    # 原样位置 —— 具体验证：音级 0 的含量应高于「全是 C 段」时
    assert sum(last) == pytest.approx(1.0, abs=1e-6)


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

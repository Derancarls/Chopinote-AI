"""v0.4.5-fix8 P2-04: SSF 向量化 —— 独立 Reference 差分测试。

## 为什么需要

原 `test_ssf_vectorized_matches_reference` 只检查 shape / 长度 / 概率和，
并不能证明向量化实现与原算法数学语义一致 —— 而且它的对照物（自己的
`compute_ssf_causal`）不是独立参照。

本文件用 `tests/ssf_reference.py`（**朴素逐步**实现，不复用向量化任何
内部逻辑）做逐元素差分，容差 1e-9（浮点累加误差级别，不放宽）。

## 覆盖的边界情况

  * 同一帧多个音符（和弦）
  * 同起音但 token 顺序不同
  * 长音符（跨小节）
  * Section Boundary
  * 调性变化
  * 不同拍号（3/4、6/8、4/2、9/8、7/8、2/2）
  * 空窗口 / 极短片段
  * 多个连续事件
  * 不同 Voice 的音符交叠

## 性能测试约定

正确性测试**不**依赖机器性能；耗时测量放在本文件末尾的 benchmark 函数里，
由环境变量 `CHOPINOTE_SSF_BENCH=1` 显式开启（默认 skip）。
"""

import os

import pytest

torch = pytest.importorskip('torch')

from chopinote_dataset.tokenizer import REMITokenizer

# reference 模块与本测试文件同目录；不依赖调用方设置 PYTHONPATH。
import sys as _sys
from pathlib import Path as _Path

_TESTS_DIR = str(_Path(__file__).resolve().parent)
if _TESTS_DIR not in _sys.path:
    _sys.path.insert(0, _TESTS_DIR)
from ssf_reference import ssf_reference  # noqa: E402

# 浮点比较容差 —— 不放宽：两实现只差浮点累加顺序。
TOL = 1e-9


@pytest.fixture(scope='module')
def tk():
    return REMITokenizer()


def _cmp(tk, tokens, **kw):
    """差分比较，返回 (rows, mismatch_count, max_abs_diff)。"""
    from scripts.generate_ssf import compute_ssf_causal

    a = compute_ssf_causal(tokens, **kw)
    b = ssf_reference(tokens, **kw)
    assert len(a) == len(b), f'行数不一致: {len(a)} vs {len(b)}'
    mism = 0
    maxd = 0.0
    for x, y in zip(a, b):
        d = max((abs(p - q) for p, q in zip(x, y)), default=0.0)
        maxd = max(maxd, d)
        if d > TOL:
            mism += 1
    return len(a), mism, maxd


def _note_pos(tk, pos, iv, dur, voice=0):
    return [tk.encode_token(f'<Position {pos}>'),
            tk.encode_token(f'<Voice {voice}>'),
            tk.encode_token(f'<Note_ON {iv}>'),
            tk.encode_token('<Velocity 4>'),
            tk.encode_token(f'<Duration {dur}>')]


def _measure(tk, tonic='C', ts='4/4', body=()):
    toks = [tk.bar_token_id, tk.encode_token(f'<Tonic {tonic}>'),
            tk.encode_token(f'<TimeSig {ts}>')]
    toks += list(body)
    return toks


# ═══════════════════════════════════════════════════════════════════
#  1. 同一帧中存在多个音符（和弦）
# ═══════════════════════════════════════════════════════════════════

def test_chord_same_frame(tk):
    body = []
    for iv in (0, 4, 7):
        body += [tk.encode_token('<Voice 0>'),
                 tk.encode_token(f'<Note_ON {iv}>'),
                 tk.encode_token('<Velocity 4>'),
                 tk.encode_token('<Duration 4>')]
    toks = [tk.bos_token_id,
            tk.bar_token_id, tk.encode_token('<Tonic C>'),
            tk.encode_token('<TimeSig 4/4>'),
            tk.encode_token('<Position 0>')] + body + [tk.eos_token_id]
    n, mism, maxd = _cmp(tk, toks)
    assert n > 0 and mism == 0, f'和弦同帧不一致: {mism} 行, maxdiff {maxd}'


def test_two_chords_same_position(tk):
    """两个不同时值的和弦落在同一个 position。"""
    body = (_note_pos(tk, 0, 0, 2) + _note_pos(tk, 4, 4, 2)
            + _note_pos(tk, 8, 7, 4))
    toks = [tk.bos_token_id] + _measure(tk, body=body) + [tk.eos_token_id]
    _, mism, maxd = _cmp(tk, toks)
    assert mism == 0, f'maxdiff {maxd}'


# ═══════════════════════════════════════════════════════════════════
#  2. 同起音但 token 顺序不同
# ═══════════════════════════════════════════════════════════════════

def test_same_onset_different_token_order(tk):
    """同一 position 上连续两个 Note_ON，先后顺序不同都必须一致。"""
    body = [tk.encode_token('<Position 0>'), tk.encode_token('<Voice 0>'),
            tk.encode_token('<Note_ON 0>'), tk.encode_token('<Velocity 4>'),
            tk.encode_token('<Duration 2>'),
            tk.encode_token('<Note_ON 5>'), tk.encode_token('<Velocity 4>'),
            tk.encode_token('<Duration 2>')]
    toks = [tk.bos_token_id] + _measure(tk, body=body) + [tk.eos_token_id]
    _, mism, maxd = _cmp(tk, toks)
    assert mism == 0, f'同起音顺序不同时不一致: maxdiff {maxd}'


def test_two_note_on_same_token_index_ordering(tk):
    """同一帧内的两个 Note_ON —— 后者不得影响前者自身位置的直方图。"""
    from scripts.generate_ssf import compute_ssf_causal

    body = [tk.encode_token('<Position 0>'), tk.encode_token('<Voice 0>'),
            tk.encode_token('<Note_ON 0>'), tk.encode_token('<Velocity 4>'),
            tk.encode_token('<Duration 2>'),
            tk.encode_token('<Note_ON 7>'), tk.encode_token('<Velocity 4>'),
            tk.encode_token('<Duration 2>')]
    toks = [tk.bos_token_id] + _measure(tk, body=body) + [tk.eos_token_id]
    rows = compute_ssf_causal(toks)
    # 第二个 Note_ON 的 index
    idx2 = None
    for i, t in enumerate(toks):
        if t == tk.encode_token('<Note_ON 7>'):
            idx2 = i
            break
    assert idx2 is not None
    # 在第二个 Note_ON 之前，该拍窗口里应只有第一个音（无 7 的贡献）
    ref = ssf_reference(toks)
    assert all(abs(p - q) <= TOL
               for p, q in zip(rows[idx2 - 1], ref[idx2 - 1]))


# ═══════════════════════════════════════════════════════════════════
#  3. 长音符（跨小节）
# ═══════════════════════════════════════════════════════════════════

def test_long_note_across_bars(tk):
    """一个 Duration=8 的音符跨到下一小节仍要在两个窗口内都计入。"""
    body = _note_pos(tk, 0, 0, 8)
    toks = [tk.bos_token_id]
    toks += _measure(tk, body=body)
    toks += _measure(tk, body=_note_pos(tk, 4, 3, 4))
    toks.append(tk.eos_token_id)
    _, mism, maxd = _cmp(tk, toks)
    assert mism == 0, f'跨小节长音符不一致: maxdiff {maxd}'


def test_very_long_note_spans_many_bars(tk):
    body = _note_pos(tk, 0, 0, 32)
    toks = [tk.bos_token_id] + _measure(tk, body=body)
    for _ in range(3):
        toks += _measure(tk, body=_note_pos(tk, 4, 2, 4))
    toks.append(tk.eos_token_id)
    _, mism, maxd = _cmp(tk, toks)
    assert mism == 0, f'maxdiff {maxd}'


# ═══════════════════════════════════════════════════════════════════
#  4. Section Boundary
# ═══════════════════════════════════════════════════════════════════

def test_section_boundary_resets_tonic_field(tk):
    toks = [tk.bos_token_id]
    for _ in range(4):
        toks += _measure(tk, body=_note_pos(tk, 0, 0, 2))
    toks.append(tk.eos_token_id)
    _, mism, maxd = _cmp(tk, toks, section_start_bars=[0, 2])
    assert mism == 0, f'section boundary 不一致: maxdiff {maxd}'


def test_multiple_section_boundaries(tk):
    toks = [tk.bos_token_id]
    for _ in range(6):
        toks += _measure(tk, body=_note_pos(tk, 0, 0, 2))
    toks.append(tk.eos_token_id)
    _, mism, maxd = _cmp(tk, toks, section_start_bars=[0, 2, 4])
    assert mism == 0, f'maxdiff {maxd}'


# ═══════════════════════════════════════════════════════════════════
#  5. 调性变化
# ═══════════════════════════════════════════════════════════════════

def test_tonic_change_reanchors_histogram(tk):
    """转调后旧音符要按「新主音」重新取模（主音锚定语义）。"""
    toks = [tk.bos_token_id]
    for tonic in ('C', 'C', 'G', 'G'):
        toks += _measure(tk, tonic=tonic, body=_note_pos(tk, 0, 0, 2))
    toks.append(tk.eos_token_id)
    _, mism, maxd = _cmp(tk, toks)
    assert mism == 0, f'调性变化不一致: maxdiff {maxd}'


def test_tonic_change_with_sections(tk):
    toks = [tk.bos_token_id]
    for tonic in ('C', 'F', 'G', 'Am'):
        toks += _measure(tk, tonic=tonic,
                         body=_note_pos(tk, 0, 3, 2))
    toks.append(tk.eos_token_id)
    _, mism, maxd = _cmp(tk, toks, section_start_bars=[0, 2])
    assert mism == 0, f'maxdiff {maxd}'


# ═══════════════════════════════════════════════════════════════════
#  6. 不同拍号
# ═══════════════════════════════════════════════════════════════════

@pytest.mark.parametrize('ts', ['3/4', '6/8', '4/2', '9/8', '7/8', '2/2',
                                '5/8', '12/8'])
def test_various_time_signatures(tk, ts):
    toks = [tk.bos_token_id]
    for _ in range(2):
        toks += _measure(tk, ts=ts, body=_note_pos(tk, 0, 0, 1))
    toks.append(tk.eos_token_id)
    _, mism, maxd = _cmp(tk, toks, time_signature=ts)
    assert mism == 0, f'拍号 {ts} 不一致: maxdiff {maxd}'


def test_meter_change_mid_piece(tk):
    """小节中途换拍号（变拍号）时两实现必须一致。"""
    toks = [tk.bos_token_id]
    toks += _measure(tk, ts='4/4', body=_note_pos(tk, 0, 0, 2))
    toks += _measure(tk, ts='6/8', body=_note_pos(tk, 0, 3, 2))
    toks.append(tk.eos_token_id)
    _, mism, maxd = _cmp(tk, toks, time_signature='4/4')
    assert mism == 0, f'变拍号不一致: maxdiff {maxd}'


# ═══════════════════════════════════════════════════════════════════
#  7. 空窗口 / 极短片段
# ═══════════════════════════════════════════════════════════════════

def test_empty_window_uniform_prior(tk):
    """无音符时每段返回均匀先验 1/12。"""
    from scripts.generate_ssf import compute_ssf_causal

    toks = [tk.bos_token_id,
            tk.bar_token_id, tk.encode_token('<Tonic C>'),
            tk.encode_token('<TimeSig 4/4>'),
            tk.eos_token_id]
    rows = compute_ssf_causal(toks)
    ref = ssf_reference(toks)
    for r, s in zip(rows, ref):
        for seg in range(3):
            assert abs(sum(r[seg * 12:(seg + 1) * 12]) - 1.0) < 1e-9
        assert max(abs(p - q) for p, q in zip(r, s)) <= TOL


def test_only_special_tokens(tk):
    """极短片段：只有 BOS/EOS，没有小节与音符。"""
    _, mism, maxd = _cmp(tk, [tk.bos_token_id, tk.eos_token_id])
    assert mism == 0, f'maxdiff {maxd}'


def test_single_note_segment(tk):
    toks = [tk.bos_token_id] + _measure(
        tk, body=_note_pos(tk, 0, 0, 1)) + [tk.eos_token_id]
    _, mism, maxd = _cmp(tk, toks)
    assert mism == 0, f'maxdiff {maxd}'


# ═══════════════════════════════════════════════════════════════════
#  8. 多个连续事件
# ═══════════════════════════════════════════════════════════════════

def test_many_consecutive_notes(tk):
    body = []
    for pos in range(0, 16, 2):
        body += _note_pos(tk, pos, (pos // 2) % 12, 2)
    toks = [tk.bos_token_id] + _measure(tk, body=body) + [tk.eos_token_id]
    _, mism, maxd = _cmp(tk, toks)
    assert mism == 0, f'连续事件不一致: maxdiff {maxd}'


def test_notes_plus_rests(tk):
    body = (_note_pos(tk, 0, 0, 2)
            + [tk.encode_token('<Position 4>'), tk.encode_token('<Voice 0>'),
               tk.encode_token('<Rest>'), tk.encode_token('<Duration 2>')]
            + _note_pos(tk, 8, 4, 2))
    toks = [tk.bos_token_id] + _measure(tk, body=body) + [tk.eos_token_id]
    _, mism, maxd = _cmp(tk, toks)
    assert mism == 0, f'maxdiff {maxd}'


# ═══════════════════════════════════════════════════════════════════
#  9. 不同 Voice 的音符交叠
# ═══════════════════════════════════════════════════════════════════

def test_two_voices_interleaved(tk):
    body = []
    for pos in range(0, 8, 4):
        body += _note_pos(tk, pos, 0, 2, voice=0)
        body += _note_pos(tk, pos, 7, 2, voice=1)
    toks = [tk.bos_token_id] + _measure(tk, body=body) + [tk.eos_token_id]
    _, mism, maxd = _cmp(tk, toks)
    assert mism == 0, f'多声部交叠不一致: maxdiff {maxd}'


def test_all_eight_voices(tk):
    body = []
    for v in range(8):
        body += _note_pos(tk, v * 2, v, 2, voice=v)
    toks = [tk.bos_token_id] + _measure(tk, body=body) + [tk.eos_token_id]
    _, mism, maxd = _cmp(tk, toks)
    assert mism == 0, f'8 声部不一致: maxdiff {maxd}'


# ═══════════════════════════════════════════════════════════════════
#  10. 组合场景（多因素叠加）
# ═══════════════════════════════════════════════════════════════════

def test_combined_sections_tonic_voices_tuplet(tk):
    """section + 调性变化 + 多声部 + tuplet 同时出现。"""
    body = (_note_pos(tk, 0, 0, 2)
            + [tk.encode_token('<TupletStart 3:2>')]
            + _note_pos(tk, 4, 4, 1, voice=0)
            + [tk.encode_token('<TupletEnd>')]
            + _note_pos(tk, 8, 7, 4, voice=1))
    toks = [tk.bos_token_id]
    toks += _measure(tk, tonic='C', ts='4/4', body=body)
    toks += _measure(tk, tonic='G', ts='4/4', body=_note_pos(tk, 0, 2, 2))
    toks += _measure(tk, tonic='G', ts='6/8', body=_note_pos(tk, 0, 5, 1))
    toks.append(tk.eos_token_id)
    _, mism, maxd = _cmp(tk, toks, section_start_bars=[0, 2])
    assert mism == 0, f'组合场景不一致: maxdiff {maxd}'


# ═══════════════════════════════════════════════════════════════════
#  11. Reference 独立性（防止两边共用同一套核心逻辑）
# ═══════════════════════════════════════════════════════════════════

def test_reference_does_not_import_vectorized_impl():
    """reference 不得 import generate_ssf 的实现（否则同错测不出）。

    只检查**真实的 import 语句**（docstring 里提到函数名是说明文字，
    不是依赖）。用 AST 解析，避免被注释/字符串误伤。
    """
    import ast
    from pathlib import Path

    src = (Path(__file__).resolve().parent / 'ssf_reference.py').read_text(
        encoding='utf-8')
    tree = ast.parse(src)
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                imported.add(a.name)
        elif isinstance(node, ast.ImportFrom):
            imported.add(node.module or '')
    assert not any('generate_ssf' in m for m in imported), (
        f'reference 依赖了向量化实现模块: {sorted(imported)}')
    # 也不得在函数体内动态 import
    assert 'importlib' not in imported, 'reference 不得用 importlib 动态加载实现'


def test_reference_matches_on_prefix_property(tk):
    """前缀性质：长序列前 N 个 token 的 SSF 与只算前 N 个时一致。"""
    toks = [tk.bos_token_id]
    for _ in range(5):
        toks += _measure(tk, body=_note_pos(tk, 0, 0, 2))
    full = ssf_reference(toks)
    half = ssf_reference(toks[:len(toks) // 2])
    assert all(max(abs(p - q) for p, q in zip(a, b)) <= TOL
               for a, b in zip(full[:len(half)], half))


def test_tolerance_is_not_loose():
    """容差锁定在 1e-9 —— 不得为了方便通过而放宽。"""
    assert TOL <= 1e-9, f'容差被放宽到 {TOL}，会掩盖真实数值差异'


# ═══════════════════════════════════════════════════════════════════
#  12. 性能测试（可选，显式开启；不作为门禁）
# ═══════════════════════════════════════════════════════════════════

@pytest.mark.skipif(os.environ.get('CHOPINOTE_SSF_BENCH') != '1',
                    reason='性能基准需显式开启 CHOPINOTE_SSF_BENCH=1')
def test_ssf_benchmark_vectorized_vs_reference(tk):
    """记录规模 / 耗时 / 加速比（不参与正确性判定）。"""
    import platform
    import time

    from scripts.generate_ssf import compute_ssf_causal

    results = []
    for n_bars in (10, 20, 40):
        body = []
        for bar in range(n_bars):
            body += _measure(tk, body=_note_pos(tk, 0, bar % 12, 2))
        toks = [tk.bos_token_id] + body + [tk.eos_token_id]

        t0 = time.perf_counter()
        compute_ssf_causal(toks)
        t_vec = time.perf_counter() - t0

        t0 = time.perf_counter()
        ssf_reference(toks)
        t_ref = time.perf_counter() - t0
        results.append((len(toks), t_vec, t_ref, t_ref / max(t_vec, 1e-9)))

    print(f'\n[SSF bench] python {platform.python_version()} '
          f'{platform.machine()}')
    print(f'{"tokens":>8} {"vectorized(s)":>14} {"reference(s)":>14} '
          f'{"speedup":>9}')
    for n, tv, tr, sp in results:
        print(f'{n:8d} {tv:14.4f} {tr:14.4f} {sp:9.1f}x')

    # 只做"向量化更快"的弱断言，不断言具体倍数
    assert results[-1][3] > 1.0, '向量化实现应快于朴素参照'

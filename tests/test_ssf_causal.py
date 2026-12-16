"""因果 SSF（滑动音阶场）的规格测试（v0.4.2-fix9）。

背景：旧实现的 SSF 是「整段/整小节音符直方图，然后平铺给段内每个 token」，
所以位置 t 的输入包含 t 之后才出现的音符——对自回归 LM 是训练期信息泄露：
loss 虚低、学不到和声规律，推理时没有"未来音符"可统计则分布完全失配。

v0.4.2-fix9 重写为三粒度累积滑动：

    SSF[t] ∈ R^36 = concat(Tonic[t], Local[t], Beat[t])

    Tonic[t]  段首   → t，段末归零
    Local[t]  小节首 → t，小节末归零
    Beat[t]   拍首   → t，拍末归零

窗口为闭区间 [边界, t]，统计「在响」音符（onset ≤ t 且 onset+dur > 边界），
权重取音符在窗口内的实际响时长，归一化为概率分布，空窗口 → 均匀 1/12。

本文件最重要的测试是 `test_ssf_is_causal`：截断后半段后，前缀的 SSF 必须
逐位完全不变。它失败就说明泄露没修干净。
"""

import importlib.util
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def ssf_mod():
    """按路径加载 scripts/generate_ssf.py（scripts/ 无 __init__）。"""
    if 'chopinote_dataset.tokenizer' not in sys.modules:
        sys.path.insert(0, str(ROOT))
    spec = importlib.util.spec_from_file_location(
        'gen_ssf_under_test', ROOT / 'scripts' / 'generate_ssf.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def tk():
    sys.path.insert(0, str(ROOT))
    from chopinote_dataset.tokenizer import REMITokenizer
    return REMITokenizer(grid_size=32)


def _bar(tk, notes, timesig='4/4', tonic='C'):
    """构造一个小节：notes = [(pos, interval, dur), ...]"""
    out = [tk.bar_token_id, tk.encode_token(f'<Tonic {tonic}>'),
           tk.encode_token(f'<TimeSig {timesig}>')]
    for pos, iv, dur in notes:
        out.append(tk.encode_token(f'<Position {pos}>'))
        out.append(tk.encode_token('<Voice 0>'))
        out.append(tk.encode_token(f'<Note_ON {iv}>'))
        out.append(tk.encode_token('<Velocity 4>'))
        out.append(tk.encode_token(f'<Duration {dur}>'))
    return out


def _seq(tk, bars):
    toks = [tk.bos_token_id]
    for b in bars:
        toks.extend(_bar(tk, b))
    toks.append(tk.eos_token_id)
    return toks


# ═══════════════════════════════════════════════════════════════════
#  核心：因果性
# ═══════════════════════════════════════════════════════════════════

def test_ssf_is_causal(ssf_mod, tk):
    """截断后半段后，前缀的 SSF 必须完全不变。

    这是泄露修复的核心验收标准。旧实现会失败：因为它把整段/整小节的
    直方图平铺，截断后直方图变小 → 前缀的值也变了。
    """
    toks = _seq(tk, [
        [(0, 0, 4), (4, 4, 4), (8, 7, 4), (12, 5, 4)],   # 小节 0
        [(0, 2, 4), (4, 9, 4), (8, 11, 4), (12, 0, 4)],  # 小节 1
    ])
    full = ssf_mod.compute_ssf_causal(toks)

    for cut in range(1, len(toks)):
        head = ssf_mod.compute_ssf_causal(toks[:cut])
        assert len(head) == cut
        for i in range(cut):
            assert head[i] == pytest.approx(full[i], abs=1e-9), (
                f'截断到 {cut} 后位置 {i} 的 SSF 变了 —— 说明依赖了未来的 token')


def test_ssf_changes_as_cursor_advances(ssf_mod, tk):
    """同一小节内，SSF 必须随光标推进而变化（不是整小节一个固定值）。

    旧实现会让整小节所有 token 的值完全相同。
    """
    toks = _seq(tk, [[(0, 0, 4), (4, 4, 4), (8, 7, 4), (12, 5, 4)]])
    ssf = ssf_mod.compute_ssf_causal(toks)

    # 收集小节内各个音符所在 token 的 BeatField（第 24..36 维）
    beats = [ssf[i][24:36] for i, t in enumerate(toks)
             if t == tk.encode_token('<Note_ON 4>')
             or t == tk.encode_token('<Note_ON 7>')
             or t == tk.encode_token('<Note_ON 5>')]
    assert len(beats) >= 2
    distinct = {tuple(round(x, 6) for x in b) for b in beats}
    assert len(distinct) >= 2, '不同位置的 BeatField 不该完全相同'


# ═══════════════════════════════════════════════════════════════════
#  形状与取值范围
# ═══════════════════════════════════════════════════════════════════

def test_shape_is_36_per_token(ssf_mod, tk):
    toks = _seq(tk, [[(0, 0, 4)], [(0, 4, 4)]])
    ssf = ssf_mod.compute_ssf_causal(toks)
    assert len(ssf) == len(toks)
    assert all(len(v) == 36 for v in ssf)


def test_each_granularity_is_a_probability_distribution(ssf_mod, tk):
    """三段各自都是合法的概率分布（和为 1，非负）。"""
    toks = _seq(tk, [[(0, 0, 4), (4, 4, 4), (8, 7, 4)]])
    for vec in ssf_mod.compute_ssf_causal(toks):
        for g in range(3):
            seg = vec[g * 12:(g + 1) * 12]
            assert all(x >= 0.0 for x in seg), '概率不能为负'
            assert sum(seg) == pytest.approx(1.0, abs=1e-6), (
                f'粒度 {g} 的和应归一化为 1，实际 {sum(seg)}')


def test_empty_window_returns_uniform(ssf_mod, tk):
    """真的没有任何音在响时，返回均匀 1/12 而不是全 0。"""
    # 只有结构 token，没有任何音符
    toks = [tk.bos_token_id, tk.bar_token_id,
            tk.encode_token('<Tonic C>'),
            tk.encode_token('<TimeSig 4/4>')]
    for vec in ssf_mod.compute_ssf_causal(toks):
        for g in range(3):
            seg = vec[g * 12:(g + 1) * 12]
            assert seg == pytest.approx([1 / 12] * 12, abs=1e-9), (
                '空窗口应返回均匀分布（合法概率分布，语义为"暂无音级信息"）')


# ═══════════════════════════════════════════════════════════════════
#  三粒度的窗口语义
# ═══════════════════════════════════════════════════════════════════

def test_tonic_window_spans_whole_section(ssf_mod, tk):
    """TonicField 累积跨小节：第 2 小节的光标应能"看到"第 1 小节的音。"""
    toks = _seq(tk, [
        [(0, 0, 4)],                    # 小节 0 只有 C
        [(0, 4, 4)],                    # 小节 1 只有 E
    ])
    ssf = ssf_mod.compute_ssf_causal(toks, section_start_bars=[0])

    # 找到小节 1 里最后一个 token 的 TonicField
    last = ssf[-2]
    tonic_seg = last[0:12]
    assert tonic_seg[0] > 0.0, 'TonicField 应仍记得小节 0 的 C'
    assert tonic_seg[4] > 0.0, 'TonicField 应包含小节 1 的 E'


def test_local_window_resets_each_bar(ssf_mod, tk):
    """LocalField 每小节归零：第 2 小节开头不该看到第 1 小节的音。"""
    toks = _seq(tk, [
        [(0, 0, 4)],                    # 小节 0 只有 C
        [(0, 4, 4)],                    # 小节 1 只有 E
    ])
    ssf = ssf_mod.compute_ssf_causal(toks, section_start_bars=[0])

    # 找小节 1 的 <Note_ON 4> 所在位置，它的 LocalField 应只有 E
    target = None
    bar_count = 0
    for i, t in enumerate(toks):
        if t == tk.bar_token_id:
            bar_count += 1
        if bar_count == 2 and t == tk.encode_token('<Note_ON 4>'):
            target = i
            break
    assert target is not None
    local_seg = ssf[target][12:24]
    assert local_seg[4] > 0.5, 'LocalField 应主要由本小节的 E 主导'
    assert local_seg[0] < 1e-6, 'LocalField 不该包含上一小节的 C'


def test_beat_window_resets_each_beat(ssf_mod, tk):
    """BeatField 每拍归零。4/4 下每拍 4 帧。"""
    # 第 0 帧 C（第1拍），第 4 帧 E（第2拍）
    toks = _seq(tk, [[(0, 0, 1), (4, 4, 1)]])
    ssf = ssf_mod.compute_ssf_causal(toks, section_start_bars=[0])

    target = None
    for i, t in enumerate(toks):
        if t == tk.encode_token('<Note_ON 4>'):
            target = i
            break
    assert target is not None
    beat_seg = ssf[target][24:36]
    assert beat_seg[4] > 0.5, '本拍应是 E 主导'
    assert beat_seg[0] < 1e-6, 'BeatField 不该包含上一拍的 C'


def test_beat_frames_follow_time_signature(ssf_mod, tk):
    """6/8 的每拍是 2 帧（八分音符），4/4 是 4 帧（四分音符）。"""
    # 6/8：每拍 2 帧；第 2 帧属于第 2 拍
    toks68 = [tk.bos_token_id, tk.bar_token_id,
              tk.encode_token('<Tonic C>'),
              tk.encode_token('<TimeSig 6/8>'),
              tk.encode_token('<Position 0>'),
              tk.encode_token('<Voice 0>'),
              tk.encode_token('<Note_ON 0>'),
              tk.encode_token('<Velocity 4>'),
              tk.encode_token('<Duration 1>'),
              tk.encode_token('<Position 2>'),
              tk.encode_token('<Voice 0>'),
              tk.encode_token('<Note_ON 4>'),
              tk.encode_token('<Velocity 4>'),
              tk.encode_token('<Duration 1>')]
    ssf = ssf_mod.compute_ssf_causal(toks68, section_start_bars=[0],
                                     time_signature='6/8')
    # position 2 属于第二拍，BeatField 不该含 position 0 的 C
    idx = toks68.index(tk.encode_token('<Note_ON 4>'))
    beat_seg = ssf[idx][24:36]
    assert beat_seg[4] > 0.5
    assert beat_seg[0] < 1e-6


# ═══════════════════════════════════════════════════════════════════
#  延音跨小节
# ═══════════════════════════════════════════════════════════════════

def test_sustained_note_counted_on_both_sides_of_barline(ssf_mod, tk):
    """延音在小节线切开后，两边都要算「在响」。"""
    # 小节 0 的 position 12 起一个 dur=8 的音（覆盖到下一小节 4 帧）
    toks = _seq(tk, [
        [(12, 0, 8)],
        [(0, 4, 4)],
    ])
    ssf = ssf_mod.compute_ssf_causal(toks, section_start_bars=[0])

    # 小节 1 的 <Note_ON 4> 位置，BeatField 里应同时有延续的 C 和本拍的 E
    target = None
    bar_count = 0
    for i, t in enumerate(toks):
        if t == tk.bar_token_id:
            bar_count += 1
        if bar_count == 2 and t == tk.encode_token('<Note_ON 4>'):
            target = i
            break
    assert target is not None
    beat_seg = ssf[target][24:36]
    assert beat_seg[0] > 0.0, '延音在小节线另一侧仍应算在响'
    assert beat_seg[4] > 0.0, '本拍新起的音也该计入'


# ═══════════════════════════════════════════════════════════════════
#  接线：dataset → model 端到端（v0.4.2-fix10 接线验证）
# ═══════════════════════════════════════════════════════════════════

def test_dataset_builds_36_dim_ssf(ssf_mod, tk):
    """TokenDataset._build_ssf_causal 返回 (T, 36)，且与直接调用一致。"""
    pytest.importorskip('torch')
    import torch
    from chopinote_model.dataset import TokenDataset

    class _Fake:
        tokenizer = tk
        _build_ssf_causal = TokenDataset._build_ssf_causal
        _section_start_bars_for = TokenDataset._section_start_bars_for

    toks = _seq(tk, [[(0, 0, 4), (4, 4, 4)]])
    out = _Fake()._build_ssf_causal(toks)
    assert out.shape == (len(toks), 36)
    assert out.dtype == torch.float32

    direct = ssf_mod.compute_ssf_causal(toks, time_signature='4/4',
                                        grid_size=tk.grid_size)
    assert torch.allclose(out, torch.tensor(direct))


def test_dataset_ssf_cache_returns_same_object(ssf_mod, tk):
    """同一序列重复调用应命中缓存（避免每个 sample 重算 O(T·N)）。"""
    pytest.importorskip('torch')
    from chopinote_model.dataset import TokenDataset

    class _Fake:
        tokenizer = tk
        _build_ssf_causal = TokenDataset._build_ssf_causal
        _section_start_bars_for = TokenDataset._section_start_bars_for

    ds = _Fake()
    toks = _seq(tk, [[(0, 0, 4)]])
    assert ds._build_ssf_causal(toks) is ds._build_ssf_causal(toks)


def test_model_ssf_proj_matches_config_dim(ssf_mod, tk):
    """模型侧 ssf_proj 的输入维度必须等于 config.ssf_dim（v0.4.2-fix9 起为 36）。"""
    pytest.importorskip('torch')
    from chopinote_model.config import ModelConfig
    from chopinote_model.model import MusicTransformer

    cfg = ModelConfig(vocab_size=606, d_model=64, n_layers=1, n_heads=4,
                      d_ff=128, max_seq_len=128, dropout=0.0)
    assert cfg.ssf_dim == 36, 'v0.4.2-fix9 起 SSF 是三粒度 × 12 半音'
    model = MusicTransformer(cfg)
    assert model.ssf_proj.in_features == 36


def test_model_forward_accepts_36_dim_ssf(ssf_mod, tk):
    """forward 能吃下 dataset 产出的 36 维 SSF。"""
    pytest.importorskip('torch')
    import torch
    from chopinote_model.config import ModelConfig
    from chopinote_model.model import MusicTransformer

    toks = _seq(tk, [[(0, 0, 4), (4, 4, 4)]])
    ssf = torch.tensor([ssf_mod.compute_ssf_causal(toks)], dtype=torch.float)
    assert ssf.shape[-1] == 36

    cfg = ModelConfig(vocab_size=606, d_model=64, n_layers=1, n_heads=4,
                      d_ff=128, max_seq_len=128, dropout=0.0)
    model = MusicTransformer(cfg)
    out = model(torch.tensor([toks]), ssf_fields=ssf)
    assert out.shape == (1, len(toks), 606)


def test_inference_and_training_ssf_agree(ssf_mod, tk):
    """训练侧（整序列）与推理侧（前缀取尾段）必须算出相同的 SSF。

    这是 train/inference parity 的硬性要求：两侧若不一致，模型在训练时
    学到的条件分布和生成时看到的不一样，等于白训。推理侧的实现是"对当前
    完整前缀调用 compute_ssf_causal，取最后 n 个"，这里模拟该路径。
    """
    pytest.importorskip('torch')
    import torch
    from chopinote_model.dataset import TokenDataset

    class _Fake:
        tokenizer = tk
        _build_ssf_causal = TokenDataset._build_ssf_causal
        _section_start_bars_for = TokenDataset._section_start_bars_for

    toks = _seq(tk, [[(0, 0, 4), (4, 4, 4), (8, 7, 4)], [(0, 2, 4)]])
    training_side = _Fake()._build_ssf_causal(toks)

    for n in (1, 3, 8):
        rows = ssf_mod.compute_ssf_causal(toks, time_signature='4/4',
                                          grid_size=tk.grid_size)
        inference_side = torch.tensor(rows[-n:], dtype=torch.float32)
        assert torch.allclose(inference_side, training_side[-n:]), (
            f'取尾 {n} 个时训练/推理 SSF 不一致 —— parity 被破坏')


# ═══════════════════════════════════════════════════════════════════
#  Δ 特征验证脚本的可运行性（防止分析工具随 SSF 改动失效）
# ═══════════════════════════════════════════════════════════════════

def test_delta_analysis_script_runs(ssf_mod, tk):
    """scripts/analyze_ssf_delta.py 必须能跑通并给出五项分析。

    这个脚本是「无模型条件下判断 Δ 是否值得接入」的唯一依据，SSF 实现
    改动后如果它挂了，就没人能重新验证那个结论了。
    """
    import subprocess

    proc = subprocess.run(
        [sys.executable, str(ROOT / 'scripts' / 'analyze_ssf_delta.py')],
        capture_output=True, text=True, timeout=300,
        env={**__import__('os').environ,
             'PYTHONPATH': f"{ROOT}:{__import__('os').environ.get('PYTHONPATH', '')}"},
        cwd=str(ROOT))
    assert proc.returncode == 0, f'分析脚本失败:\n{proc.stderr[-2000:]}'
    out = proc.stdout
    for section in ('① 冗余性', '② 稀疏性', '③ 区分度',
                    '④ 结构敏感性', '⑤ Δ 定义的 lag 扫描'):
        assert section in out, f'缺少分析环节: {section}'
    # t-4 是文档里推荐的定义，脚本必须能跑出这个结论
    assert 't-4' in out and '推荐' in out


def test_delta_at_lag4_is_denser_than_lag1(ssf_mod, tk):
    """lag=4 的 Δ 必须比 lag=1 有更少的全零帧（这是选 t-4 的核心依据）。"""
    def zero_ratio(ssf, lag):
        rows = []
        for i in range(len(ssf)):
            j = i - lag
            if j < 0:
                rows.append([0.0] * len(ssf[i]))
            else:
                rows.append([a - b for a, b in zip(ssf[i], ssf[j])])
        zero = sum(1 for r in rows if all(abs(v) < 1e-9 for v in r))
        return zero / len(rows)

    toks = _seq(tk, [[(0, 0, 4), (4, 4, 4), (8, 7, 4), (12, 5, 4)],
                     [(0, 2, 4), (4, 9, 4), (8, 11, 4), (12, 0, 4)]])
    ssf = ssf_mod.compute_ssf_causal(toks, time_signature='4/4',
                                     grid_size=tk.grid_size)
    r1, r4 = zero_ratio(ssf, 1), zero_ratio(ssf, 4)
    assert r4 < r1, f'lag=4 的全零比例({r4:.2%})应低于 lag=1({r1:.2%})'

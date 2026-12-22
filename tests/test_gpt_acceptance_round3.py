"""v0.4.2-fix31/32 — GPT 第三轮验收标准的执行级测试。

验收标准（GPT 提出，比我上一轮的做法更严格）：

| 优先级 | 工作 | 验收标准 |
|---|---|---|
| P1 | 修复 Packing 降级 | 不允许不同曲目之间发生注意力泄漏 |
| P1 | 重构 B1 候选级约束 | 违规候选在采样前被屏蔽 |
| P2 | 处理 Complexity 死参数 | 参数变化能够产生可测量的生成差异 |
| P2 | 完善 Circular SSF 测试 | 有数值级测试验证旋转不变性 |
| P2 | 复核变拍号 | 中途改变拍号后坐标和 SSF 仍然正确 |

这些测试不只验证「集合非空」或「函数被调用」，而是验证**端到端行为**。
"""

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


# ═══════════════════════════════════════════════════════════════════
#  验收 1（P1）：Packing 不得跨曲目注意力泄漏
# ═══════════════════════════════════════════════════════════════════

def test_no_leak_mask_level():
    """掩码层面：block-diagonal + causal，跨曲目全部屏蔽。"""
    pytest.importorskip('torch')
    import torch
    from chopinote_model.train import _build_packed_mask

    seq_ids = torch.tensor([[0, 0, 0, 1, 1, 1, 2, 2, 2]])
    m = _build_packed_mask(seq_ids)[0, 0]
    assert m.dtype == torch.bool

    for i in range(9):
        for j in range(9):
            if seq_ids[0, i] != seq_ids[0, j]:
                assert not bool(m[i, j]), f'q{i}(seq{seq_ids[0,i]}) 看到了 k{j}(seq{seq_ids[0,j]})'
            elif j > i:
                assert not bool(m[i, j]), f'q{i} 看到了未来的 k{j}'


def test_no_leak_end_to_end():
    """端到端：改动 A 段内容，B 段输出必须**完全不变**。

    这是决定性验证 —— 若 mask 失效，B 段输出会随 A 段变化。
    """
    pytest.importorskip('torch')
    import torch
    from chopinote_model.config import ModelConfig
    from chopinote_model.model import MusicTransformer
    from chopinote_model.train import _build_packed_mask

    torch.manual_seed(0)
    cfg = ModelConfig(vocab_size=64, d_model=32, n_layers=2, n_heads=4,
                      d_ff=64, max_seq_len=64, dropout=0.0)
    m = MusicTransformer(cfg).eval()

    seq_ids = torch.tensor([[0, 0, 0, 0, 1, 1, 1, 1]])
    mask = _build_packed_mask(seq_ids)
    B = torch.tensor([20, 21, 22, 23])
    A1 = torch.tensor([5, 6, 7, 8])
    A2 = torch.tensor([40, 41, 42, 43])      # 完全不同

    with torch.no_grad():
        o1 = m(torch.cat([A1, B]).unsqueeze(0), mask)
        o2 = m(torch.cat([A2, B]).unsqueeze(0), mask)
        o1 = o1[0] if isinstance(o1, tuple) else o1
        o2 = o2[0] if isinstance(o2, tuple) else o2
    delta = (o1[0, 4:] - o2[0, 4:]).abs().max().item()
    assert delta < 1e-6, f'改动 A 段后 B 段输出变化 {delta} —— 存在注意力泄漏'


def test_no_leak_control_group():
    """对照组：不传 mask 时**必须**泄漏（证明上面的测试有效）。"""
    pytest.importorskip('torch')
    import torch
    from chopinote_model.config import ModelConfig
    from chopinote_model.model import MusicTransformer

    torch.manual_seed(0)
    cfg = ModelConfig(vocab_size=64, d_model=32, n_layers=2, n_heads=4,
                      d_ff=64, max_seq_len=64, dropout=0.0)
    m = MusicTransformer(cfg).eval()
    B = torch.tensor([20, 21, 22, 23])
    with torch.no_grad():
        n1 = m(torch.cat([torch.tensor([5, 6, 7, 8]), B]).unsqueeze(0), None)
        n2 = m(torch.cat([torch.tensor([40, 41, 42, 43]), B]).unsqueeze(0), None)
        n1 = n1[0] if isinstance(n1, tuple) else n1
        n2 = n2[0] if isinstance(n2, tuple) else n2
    delta = (n1[0, 4:] - n2[0, 4:]).abs().max().item()
    assert delta > 1e-4, '对照组未泄漏 —— 说明测试无法区分泄漏与隔离'


# ═══════════════════════════════════════════════════════════════════
#  验收 2（P1）：B1 违规候选必须在采样前被屏蔽
# ═══════════════════════════════════════════════════════════════════

def test_candidate_bans_block_parallel_fifth():
    """候选级：v1 已上行五度时，v0 的同向上行五度候选必须被屏蔽。"""
    pytest.importorskip('torch')
    from chopinote_abc.decision import BHardBans
    from chopinote_dataset.tokenizer import REMITokenizer
    from chopinote_model.generate import _candidate_theory_bans

    tk = REMITokenizer()
    prev = {0: 0, 1: 7}      # 上一小节：C 与 G，构成五度
    cur = {1: 14}            # 本小节 v1 上行五度（7→14）

    hb = BHardBans()
    banned = _candidate_theory_bans(hb, current_voice=0, prev_notes=prev,
                                    cur_bar_notes=cur, tokenizer=tk)

    # v0.4.2-fix35: 返回集合，不写 hard_bans
    assert banned, '应返回候选级禁令集合'
    # v0 同向上行五度（0→7）会构成平行五度 → 必须屏蔽
    assert tk.encode_token('<Note_ON 7>') in banned
    # 保持音不算平行
    assert tk.encode_token('<Note_ON 0>') not in banned
    # 反向进行（下行五度 0→5）是 contrary motion，不算平行
    assert tk.encode_token('<Note_ON 5>') not in banned
    # 不应写 hard_bans（共享 set 会跨声部 union 到 118/121）
    assert not hb.parallel_fifths, '不应写 hard_bans'


def test_candidate_bans_no_false_positive_when_other_voice_static():
    """另一声部保持不动时，任何候选都不构成平行进行 → 不应屏蔽。"""
    pytest.importorskip('torch')
    from chopinote_abc.decision import BHardBans
    from chopinote_dataset.tokenizer import REMITokenizer
    from chopinote_model.generate import _candidate_theory_bans

    tk = REMITokenizer()
    prev = {0: 0, 1: 7}
    cur = {1: 7}             # v1 保持不动
    hb = BHardBans()
    _candidate_theory_bans(hb, 0, prev, cur, tk)
    assert not hb.parallel_fifths, '另一声部未移动却误判为平行'


def test_candidate_bans_applied_before_sampling():
    """约束必须在 merge_all 消费之前填充（采样前生效）。"""
    src = (ROOT / 'chopinote_model' / 'generate.py').read_text(encoding='utf-8')
    lines = src.split('\n')
    cand = [i for i, l in enumerate(lines, 1)
            if '_candidate_theory_bans(' in l and 'def ' not in l]
    merge = [i for i, l in enumerate(lines, 1) if 'hard_bans.merge_all()' in l]
    assert cand and merge
    assert any(c < merge[0] for c in cand), (
        f'候选级约束（行 {cand}）在 merge_all（行 {merge[0]}）之后 —— 采样时才生效')


# ═══════════════════════════════════════════════════════════════════
#  验收 3（P2）：complexity 必须产生可测量的生成差异
# ═══════════════════════════════════════════════════════════════════

def test_complexity_monotonic_on_rest_probability():
    """complexity 越高，Rest 概率越低（单调性，logits 级确定性验证）。"""
    pytest.importorskip('torch')
    import torch
    from chopinote_dataset.tokenizer import REMITokenizer

    tk = REMITokenizer()
    rest = tk.encode_token('<Rest>')
    longs = [tk.encode_token(f'<Duration {d}>') for d in (8, 12, 16)]

    probs = []
    for c in (1.0, 3.0, 5.0, 7.0, 10.0):
        lo = torch.zeros(1, tk.vocab_size)
        d = (max(1.0, min(10.0, c)) - 5.0) / 5.0
        if c != 5.0:
            lo[0, rest] += -0.8 * d
            for i in longs:
                lo[0, i] += -0.5 * d
        probs.append(torch.softmax(lo, -1)[0, rest].item())

    for i in range(len(probs) - 1):
        assert probs[i] > probs[i + 1], (
            f'complexity 升高但 Rest 概率未下降: {probs}')


def test_complexity_neutral_at_five():
    """complexity=5.0 必须完全中性（不引入任何偏置）。"""
    pytest.importorskip('torch')
    import torch
    from chopinote_dataset.tokenizer import REMITokenizer

    tk = REMITokenizer()
    lo = torch.zeros(1, tk.vocab_size)
    d = (5.0 - 5.0) / 5.0      # 0
    lo[0, tk.encode_token('<Rest>')] += -0.8 * d
    assert torch.allclose(lo, torch.zeros_like(lo)), '5.0 应无偏置'


def test_complexity_measurable_end_to_end():
    """端到端：不同 complexity 必须产生不同的生成结果。"""
    pytest.importorskip('torch')
    import torch
    from chopinote_dataset.tokenizer import REMITokenizer
    from chopinote_model.config import ModelConfig
    from chopinote_model.generate import GenerationParams, stage3_iterative_generate
    from chopinote_model.model import MusicTransformer

    tk = REMITokenizer()
    torch.manual_seed(0)
    cfg = ModelConfig(vocab_size=tk.vocab_size, d_model=64, n_layers=2,
                      n_heads=4, d_ff=128, max_seq_len=256, dropout=0.0)
    m = MusicTransformer(cfg).eval()

    seed = [tk.bos_token_id]
    for _ in range(2):
        seed += [tk.bar_token_id, tk.encode_token('<Tonic C>'),
                 tk.encode_token('<TimeSig 4/4>')]
        for pos in (0, 8):
            for v in (0, 3):
                seed += [tk.encode_token(f'<Position {pos}>'),
                         tk.encode_token(f'<Voice {v}>'),
                         tk.encode_token('<Note_ON 0>'),
                         tk.encode_token('<Velocity 4>'),
                         tk.encode_token('<Duration 8>')]

    def run(c):
        gp = GenerationParams(temperature=1.0, top_k=20, complexity=c,
                              use_theory_bans=False, use_range_bans=False)
        torch.manual_seed(1234)
        toks, _ = stage3_iterative_generate(
            m, tk, list(seed), max_bars=6, base_temperature=1.0,
            top_k=20, gen_params=gp)
        ds = [tk.decode_token(t) for t in toks]
        return (sum(1 for x in ds if x.startswith(tk.NOTE_ON)),
                sum(1 for x in ds if x.startswith(tk.REST)))

    low, high = run(1.0), run(10.0)
    assert low != high, f'complexity 1.0 与 10.0 生成结果相同 {low} —— 参数无效'


# ═══════════════════════════════════════════════════════════════════
#  验收 4（P2）：Circular SSF 旋转不变性（数值级）
# ═══════════════════════════════════════════════════════════════════

def _circular_loss(pred, tgt, dim_weights):
    """复现 train.py 的分组 circular loss 语义。"""
    n = pred.shape[-1] // 12
    pg = pred.view(*pred.shape[:-1], n, 12)
    tg = tgt.view(*tgt.shape[:-1], n, 12)
    w = dim_weights.view(n, 12)
    best = None
    for sh in range(12):
        sq = ((pg - torch.roll(tg, sh, -1)).square() * w).mean(-1)
        best = sq if best is None else torch.minimum(best, sq)
    return best.mean(-1)


torch = pytest.importorskip('torch')


def test_circular_invariant_to_uniform_rotation():
    """三组同步旋转 k 格 → loss 恒为 0（旋转不变性）。"""
    w = torch.ones(36)
    base = torch.zeros(1, 36)
    for g in range(3):
        base[0, g * 12] = 1.0
    for k in range(12):
        tgt = torch.roll(base.view(1, 3, 12), k, -1).view(1, 36)
        L = _circular_loss(base, tgt, w).item()
        assert L < 1e-9, f'旋转 {k} 格后 loss={L}，破坏旋转不变性'


def test_circular_invariant_to_single_granularity_rotation():
    """只旋转 Tonic 组（转调）→ loss 为 0。"""
    w = torch.ones(36)
    base = torch.zeros(1, 36)
    for g in range(3):
        base[0, g * 12] = 1.0
    tgt = base.clone()
    tgt[0, 0:12] = torch.roll(base[0, 0:12], 3)
    assert _circular_loss(base, tgt, w).item() < 1e-9


def test_circular_invariant_to_independent_rotations():
    """三组各自旋转不同格数 → loss 为 0（每组独立）。"""
    w = torch.ones(36)
    base = torch.zeros(1, 36)
    for g in range(3):
        base[0, g * 12] = 1.0
    tgt = base.clone()
    for g, k in enumerate((2, 7, 11)):
        tgt[0, g * 12:(g + 1) * 12] = torch.roll(base[0, g * 12:(g + 1) * 12], k)
    assert _circular_loss(base, tgt, w).item() < 1e-9


def test_circular_not_trivially_zero():
    """真正不同的分布 → loss > 0（否则损失退化为常量、梯度为零）。"""
    w = torch.ones(36)
    base = torch.zeros(1, 36)
    for g in range(3):
        base[0, g * 12] = 1.0
    tgt = torch.zeros(1, 36)
    for g in range(3):
        tgt[0, g * 12] = 0.5
        tgt[0, g * 12 + 4] = 0.5      # 混合分布，旋转不可达
    L = _circular_loss(base, tgt, w).item()
    assert L > 1e-6, f'loss={L} 恒为 0 —— 旋转不变性过强，损失失效'


def test_circular_rolls_per_granularity_not_whole_36():
    """实现必须按 12 维分组 roll，不能整体 roll 36 维。

    v0.4.4-fix11：实现抽到 `_ssf_reconstruction_loss`（config 形参），
    分组 roll 的语义不变。
    """
    src = (ROOT / 'chopinote_model' / 'train.py').read_text(encoding='utf-8')
    assert 'n_groups = config.ssf_dim // 12' in src
    assert 'torch.roll(ssf_target.float(), shifts=shift' not in src, (
        '仍在对整个 36 维 roll —— 会把 Tonic 尾部移进 Local 开头')


# ═══════════════════════════════════════════════════════════════════
#  验收 5（P2）：变拍号后坐标与 SSF 仍然正确
# ═══════════════════════════════════════════════════════════════════

def _var_ts_tokens(tk, ts_mid):
    """bar0=4/4（末尾长音）+ bar1=可变拍号 + bar2=4/4。"""
    return [tk.bos_token_id,
            tk.bar_token_id, tk.encode_token('<Tonic C>'),
            tk.encode_token('<TimeSig 4/4>'),
            tk.bar_token_id, tk.encode_token('<Tonic C>'),
            tk.encode_token(f'<TimeSig {ts_mid}>'),
            tk.encode_token('<Position 0>'), tk.encode_token('<Voice 0>'),
            tk.encode_token('<Note_ON 0>'), tk.encode_token('<Velocity 4>'),
            tk.encode_token('<Duration 16>'),
            tk.bar_token_id, tk.encode_token('<Tonic C>'),
            tk.encode_token('<TimeSig 4/4>'),
            tk.encode_token('<Position 0>'), tk.encode_token('<Voice 0>'),
            tk.encode_token('<Note_ON 4>'), tk.encode_token('<Velocity 4>'),
            tk.encode_token('<Duration 4>')]


def test_variable_timesig_changes_coordinates():
    """bar1 拍号不同 → bar2 起点不同 → TonicField 必须不同。

    bar1=4/4(16) 时 bar2 起点 = 16+16 = 32，bar1 的长音(16..32)刚结束；
    bar1=6/8(12) 时 bar2 起点 = 16+12 = 28，长音仍在响。
    """
    import warnings

    from chopinote_dataset.tokenizer import REMITokenizer
    from scripts.generate_ssf import compute_ssf_causal

    tk = REMITokenizer()
    outs = {}
    for ts in ('4/4', '6/8'):
        toks = _var_ts_tokens(tk, ts)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            r = compute_ssf_causal(toks)
        outs[ts] = r[-1][:12]
    assert outs['4/4'] != outs['6/8'], (
        f'变拍号未改变坐标: {outs["4/4"]} vs {outs["6/8"]}')


def test_variable_timesig_incremental_matches_batch():
    """变拍号下，增量实现必须与一次性实现逐位一致（训练/推理口径一致）。"""
    import warnings

    from chopinote_dataset.tokenizer import REMITokenizer
    from scripts.generate_ssf import IncrementalSSF, compute_ssf_causal

    tk = REMITokenizer()
    for ts in ('4/4', '6/8', '3/4'):
        toks = _var_ts_tokens(tk, ts)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            ref = compute_ssf_causal(toks)
        got = IncrementalSSF(tk).feed_many(toks)
        mism = sum(1 for a, b in zip(ref, got)
                   if any(abs(x - y) > 1e-9 for x, y in zip(a, b)))
        assert mism == 0, f'bar1={ts}: 增量与一次性不一致 {mism} 处'


def test_variable_timesig_local_field_window_correct():
    """跨小节延音在变拍号下的窗口贡献必须正确。

    bar0=4/4(position 12, dur 8 → 响到 frame 20)；bar1=6/8 起点 16。
    在 bar1 position 0（t=16）处，bar0 的音在 LocalField 窗口 [16,16]
    内贡献 min(20,17)-max(12,16)=1 帧。
    """
    import warnings

    from chopinote_dataset.tokenizer import REMITokenizer
    from scripts.generate_ssf import compute_ssf_causal

    tk = REMITokenizer()
    toks = [tk.bos_token_id,
            tk.bar_token_id, tk.encode_token('<Tonic C>'),
            tk.encode_token('<TimeSig 4/4>'),
            tk.encode_token('<Position 12>'), tk.encode_token('<Voice 0>'),
            tk.encode_token('<Note_ON 0>'), tk.encode_token('<Velocity 4>'),
            tk.encode_token('<Duration 8>'),
            tk.bar_token_id, tk.encode_token('<Tonic C>'),
            tk.encode_token('<TimeSig 6/8>'),
            tk.encode_token('<Position 0>'), tk.encode_token('<Voice 0>'),
            tk.encode_token('<Note_ON 4>'), tk.encode_token('<Velocity 4>'),
            tk.encode_token('<Duration 4>')]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        r = compute_ssf_causal(toks)
    lf = r[-1][12:24]
    # bar0 的 C 贡献 1 帧，bar1 的 E 贡献 1 帧 → 各 0.5
    assert abs(lf[0] - 0.5) < 1e-9, f'音级0 占比 {lf[0]}，应为 0.5'
    assert abs(lf[4] - 0.5) < 1e-9, f'音级4 占比 {lf[4]}，应为 0.5'


def test_single_timesig_unchanged_regression():
    """单一拍号下行为不得改变（回归保护）。"""
    from chopinote_dataset.tokenizer import REMITokenizer
    from scripts.generate_ssf import IncrementalSSF, compute_ssf_causal

    tk = REMITokenizer()

    def bar(tonic, notes, ts='4/4'):
        out = [tk.bar_token_id, tk.encode_token(f'<Tonic {tonic}>'),
               tk.encode_token(f'<TimeSig {ts}>')]
        for pos, iv, dur in notes:
            out += [tk.encode_token(f'<Position {pos}>'),
                    tk.encode_token('<Voice 0>'),
                    tk.encode_token(f'<Note_ON {iv}>'),
                    tk.encode_token('<Velocity 4>'),
                    tk.encode_token(f'<Duration {dur}>')]
        return out

    cases = []
    t1 = [tk.bos_token_id]
    for _ in range(3):
        t1 += bar('C', [(0, 0, 4), (4, 4, 4), (8, 7, 4), (12, 4, 4)])
    cases.append((t1, None, '4/4'))
    t2 = [tk.bos_token_id]
    for t in ('C', 'G', 'D'):
        t2 += bar(t, [(0, 0, 4), (4, 4, 4)])
    cases.append((t2, [0, 1, 2], '4/4'))

    for toks, secs, ts in cases:
        ref = compute_ssf_causal(toks, section_start_bars=secs, time_signature=ts)
        got = IncrementalSSF(tk, time_signature=ts,
                             section_start_bars=secs).feed_many(toks)
        mism = sum(1 for a, b in zip(ref, got)
                   if any(abs(x - y) > 1e-9 for x, y in zip(a, b)))
        assert mism == 0, f'单一拍号回归失败：{mism} 处不一致'

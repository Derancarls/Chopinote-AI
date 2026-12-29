"""v0.4.2-fix34 — 子代理审查发现的 P0 回归测试。

这一轮的 bug 全都是「测试全绿但生产代码是坏的」：
  P0-1 推理侧 SSF 恒为均匀分布（引用未定义变量，异常被吞）
  P0-2 跳进禁令跨声部污染（共享 set 被 union 到 118/121）
  P0-3 段落侧信道测试是恒真断言（`or True` + 路径名不匹配）
  P0-4 顺序测试匹配到注释行，结构上不可能失败
"""

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def _src(rel: str) -> str:
    return (ROOT / rel).read_text(encoding='utf-8')


# ═══════════════════════════════════════════════════════════════════
#  P0-1：推理侧 SSF 必须与训练侧一致（不能落到均匀兜底）
# ═══════════════════════════════════════════════════════════════════

@pytest.fixture(scope="module")
def tk():
    from chopinote_dataset.tokenizer import REMITokenizer
    return REMITokenizer()


def _make_seq(tk):
    toks = [tk.bos_token_id]
    for _ in range(2):
        toks += [tk.bar_token_id, tk.encode_token('<Tonic C>'),
                 tk.encode_token('<TimeSig 4/4>')]
        for pos, iv in ((0, 0), (4, 4), (8, 7)):
            toks += [tk.encode_token(f'<Position {pos}>'),
                     tk.encode_token('<Voice 0>'),
                     tk.encode_token(f'<Note_ON {iv}>'),
                     tk.encode_token('<Velocity 4>'),
                     tk.encode_token('<Duration 4>')]
    return toks


def test_inference_conditioning_uses_real_ssf(tk):
    """推理侧 SSF 不得落到均匀兜底。

    修复前 `_build_inference_conditioning` 引用了未定义的 `all_tokens`
    （那是 `_stage3_generate_once` 的局部变量），NameError 被
    `except Exception` 吞掉 → 走到均匀分布兜底。实测 216 次 conditioning
    调用，SSF 100% 是 36 维 1/12。

    **36 维 SSF 条件通道在推理期完全失效**，而 `use_ssf` 是默认配置。
    """
    pytest.importorskip('torch')
    import torch

    from chopinote_model.config import ModelConfig
    from chopinote_model.generate import GenerationParams, _build_inference_conditioning
    from chopinote_model.model import MusicTransformer

    cfg = ModelConfig(vocab_size=tk.vocab_size, d_model=64, n_layers=2,
                      n_heads=4, d_ff=128, max_seq_len=256, dropout=0.0)
    m = MusicTransformer(cfg)
    toks = _make_seq(tk)

    cond = _build_inference_conditioning(toks, tk, m, None, 2, [0],
                                         GenerationParams())
    sf = cond.get('ssf_fields')
    assert sf is not None, '未产出 ssf_fields'

    last = sf[-1]
    uniform = all(abs(v - 1 / 12) < 1e-6 for v in last.tolist())
    assert not uniform, (
        f'推理侧 SSF 是均匀分布（1/12）—— 落到了兜底分支。'
        f'末行={[round(v, 4) for v in last[:6].tolist()]}')


def test_inference_ssf_matches_training(tk):
    """推理侧 SSF 必须与训练侧 compute_ssf_causal 逐位一致。"""
    pytest.importorskip('torch')

    from chopinote_model.config import ModelConfig
    from chopinote_model.generate import GenerationParams, _build_inference_conditioning
    from chopinote_model.model import MusicTransformer
    from scripts.generate_ssf import compute_ssf_causal

    cfg = ModelConfig(vocab_size=tk.vocab_size, d_model=64, n_layers=2,
                      n_heads=4, d_ff=128, max_seq_len=256, dropout=0.0)
    m = MusicTransformer(cfg)
    toks = _make_seq(tk)

    cond = _build_inference_conditioning(toks, tk, m, None, 2, [0],
                                         GenerationParams())
    ref = compute_ssf_causal(toks)
    diff = max(abs(a - b) for a, b in zip(cond['ssf_fields'][-1].tolist(),
                                          ref[-1]))
    assert diff < 1e-5, f'训练/推理 SSF 不一致，最大偏差 {diff}'


def test_no_undefined_all_tokens_in_conditioning():
    """`_build_inference_conditioning` 内不得引用未定义的 all_tokens。"""
    import ast

    src = _src('chopinote_model/generate.py')
    tree = ast.parse(src)
    fn = next(n for n in tree.body
              if isinstance(n, ast.FunctionDef)
              and n.name == '_build_inference_conditioning')
    names = {a.arg for a in fn.args.args}
    # 模块级与函数参数里都没有 all_tokens
    used = {n.id for n in ast.walk(fn)
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
    assert 'all_tokens' not in used or 'all_tokens' in names, (
        '_build_inference_conditioning 引用了未定义的 all_tokens')


# ═══════════════════════════════════════════════════════════════════
#  P0-2：跳进禁令不得跨声部累积
# ═══════════════════════════════════════════════════════════════════

def test_leap_bans_do_not_accumulate_across_voices(tk):
    """同一 bar 内多声部顺序调用，不得把 Note_ON 屏蔽到接近全覆盖。

    修复前 leap 禁令写进 `hard_bans.extreme_leap`（所有声部共用），
    每个声部塞 ~82 个 token，四个声部 union 后 118/121 —— 采样分布退化。
    实测 A/B：use_theory_bans=False → 61 音符；True → 37 音符（腰斩）。
    """
    pytest.importorskip('torch')
    from chopinote_abc.decision import BHardBans
    from chopinote_model.generate import _candidate_theory_bans

    all_note_on = {tk.encode_token(f'<Note_ON {i}>') for i in range(-60, 61)}

    hb = BHardBans()
    prev = {0: 0, 1: -12, 2: -24, 3: -36}
    cur = {}
    for v in (0, 1, 2, 3):
        cur[v] = prev[v]
        _candidate_theory_bans(hb, v, prev, cur, tk)

    masked = len(hb.merge_all() & all_note_on)
    assert masked < 60, (
        f'四个声部后屏蔽了 {masked}/121 个 Note_ON —— 跨声部污染未修复')


def test_leap_bans_only_affect_current_step(tk):
    """leap 禁令只影响当前声部的 logits，不留跨声部状态。"""
    pytest.importorskip('torch')
    import torch

    from chopinote_model.generate import _apply_leap_bans

    logits = torch.zeros(1, tk.vocab_size)
    _apply_leap_bans(logits, 0, tk)
    masked = (logits[0] == float('-inf')).sum().item()

    assert masked > 0, '应屏蔽超过阈值的音程'
    assert masked < 121, f'屏蔽了 {masked}/121 —— 覆盖过广'
    # 阈值边界
    logits2 = torch.zeros(1, tk.vocab_size)
    _apply_leap_bans(logits2, 0, tk, max_leap=1000)
    assert (logits2[0] == float('-inf')).sum().item() == 0, (
        '阈值极大时不应屏蔽任何音程')


# ═══════════════════════════════════════════════════════════════════
#  P0-4：顺序断言不得匹配注释行
# ═══════════════════════════════════════════════════════════════════

def test_order_assertions_use_ast_not_substring():
    """顺序类断言必须用 AST 找真实 Call，不能用子串匹配。

    修复前 `test_theory_bans_filled_after_clear_in_generate` 用
    `'hard_bans.clear()' in l` 匹配，第一条命中的是**注释行**
    （`# 末尾的 hard_bans.clear() 会立刻把它清空`），断言
    `any(c > clear_lines[0])` 实际只验证「调用行号 > 注释行号」。
    把调用挪回真实 clear() 之前，测试照样通过。
    """
    import ast

    src = _src('chopinote_model/generate.py')
    tree = ast.parse(src)

    # 只统计真实的 Call 节点
    clear_lines = []
    cand_lines = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            f = node.func
            if (isinstance(f, ast.Attribute) and f.attr == 'clear'
                    and isinstance(f.value, ast.Name)
                    and f.value.id == 'hard_bans'):
                clear_lines.append(node.lineno)
            if (isinstance(f, ast.Name)
                    and f.id in ('_apply_theory_bans', '_candidate_theory_bans')):
                cand_lines.append(node.lineno)

    assert clear_lines, '未找到真实的 hard_bans.clear() 调用'
    assert cand_lines, '未找到乐理约束调用'

    # 采样循环里的消费点（merge_all）之前必须有填充
    merge_lines = [n.lineno for n in ast.walk(tree)
                   if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                   and n.func.attr == 'merge_all']
    assert merge_lines, '未找到 merge_all'
    assert any(c < merge_lines[0] for c in cand_lines), (
        f'乐理约束调用 {cand_lines} 全在 merge_all {merge_lines[0]} 之后')


# ═══════════════════════════════════════════════════════════════════
#  train-audit 报告的显存/正确性修复
# ═══════════════════════════════════════════════════════════════════

def test_sec_bias_avoids_int64_intermediate():
    """`_compute_sec_bias` 不得产生 int64 的 B×T×T 中间态。

    原实现对 int64 的 measure_ids 直接相减再 .abs()，两份 int64 (B,T,T)
    同时存活：默认 B=32/T=4096 时是 4 GiB × 2 = 8 GiB，单行表达式即可
    让 32GB 卡 OOM。现在先 .to(dtype) 再做差。
    """
    src = _src('chopinote_model/model.py')
    assert 'query_bar.to(dtype).unsqueeze(-1)' in src, (
        'bar_dist 未先转 dtype，仍会产生 int64 中间态')
    assert '.abs_()' in src, '未用就地 abs'


def test_boundary_mask_returns_bool():
    """`_compute_boundary_mask_pairs` 应返回 bool，不物化 float32。"""
    pytest.importorskip('torch')
    import torch

    from chopinote_model.config import ModelConfig
    from chopinote_model.model import MusicTransformer

    cfg = ModelConfig(vocab_size=64, d_model=32, n_layers=1, n_heads=4,
                      d_ff=64, max_seq_len=32, dropout=0.0)
    m = MusicTransformer(cfg)
    sec = torch.tensor([[1, 2]], dtype=torch.long)
    bar = torch.tensor([[0, 0]], dtype=torch.long)
    mask = m._compute_boundary_mask(sec, bar)
    assert mask.dtype == torch.bool, f'应返回 bool，实际 {mask.dtype}'


def test_padding_mask_not_broadcast_from_row0():
    """padding mask 必须按行独立，不能取第 0 行广播给所有样本。

    原实现 `m = mask[0]` 后 `view(1,1,1,-1)` —— 样本 0 的 padding 位置
    对**所有**样本都被屏蔽。若样本 0 最短，其他更长样本尾部的 key 全部
    不可见（label 仍在算 loss，但模型看不到上下文）→ 静默的上下文丢失。
    """
    import ast

    src = _src('chopinote_model/model.py')
    tree = ast.parse(src)
    # 只看真实代码（注释不算）：找 mask[0] 的 Subscript
    for node in ast.walk(tree):
        if (isinstance(node, ast.Subscript)
                and isinstance(node.value, ast.Name)
                and node.value.id == 'mask'):
            sl = node.slice
            if isinstance(sl, ast.Constant) and sl.value == 0:
                raise AssertionError(
                    f'第 {node.lineno} 行仍在取 mask[0] 广播')
    assert 'pad.view(pad.size(0), 1, 1, -1)' in src, (
        'padding mask 未按行展开')


def test_ema_stores_fp32():
    """EMA 副本必须存 fp32。

    模型是 bf16 → EMA 副本也是 bf16。默认 ema_beta=0.999 → 每次更新量
    0.001×(p−e)，而 bf16 在 |w|≈0.02 附近 ulp≈6.1e-5，要产生 1-ulp 变化
    需要 |p−e| > 0.03（相差超过自身幅度 150%）—— 训练中不会发生。
    **EMA 永久停在初始随机权重**，写进 checkpoint 的是垃圾。
    """
    src = _src('chopinote_model/train.py')
    assert 'v.detach().cpu().float().clone()' in src, (
        'EMA 未存 fp32')


def test_empty_dataloader_raises_not_spin():
    """空 DataLoader 必须报错，不能无限空转。

    `_train_multiphase` 用 drop_last=True，若 len(dataset) < batch_size
    则产出 0 个 batch → for 立即结束 → else 只加 epoch → local_step 永远
    为 0 → **死循环，无日志、无 checkpoint、无报错**。
    """
    src = _src('chopinote_model/train.py')
    assert 'DataLoader 在一个 epoch 内没有产出任何 batch' in src, (
        '缺少空 DataLoader 的保护')


def test_weighted_loss_no_per_element_item():
    """`_compute_weighted_loss` 不得在 GPU 张量上逐元素 .item()。

    原实现每个 (b,t) 都调 input_ids[b,t].item() 与 type_seq[b,t].item()
    —— batch 32 × 4096 = 262,144 次 device→host 同步，每 micro-batch
    数秒纯 Python 开销，比模型本身慢一个数量级。
    """
    src = _src('chopinote_model/train.py')
    assert 'input_ids[b, t].item()' not in src, (
        '仍在逐元素 .item()')
    assert '_ids_cpu = input_ids.detach().cpu().tolist()' in src, (
        '未改为一次性搬运')


def test_packed_voice_position_resets_at_seq_boundary():
    """packed 时 voice/position 必须按 seq_ids 边界重置（训练/推理一致）。"""
    pytest.importorskip('torch')
    import torch

    from chopinote_dataset.tokenizer import REMITokenizer
    from chopinote_model.dataset import build_voice_position_ids

    tk = REMITokenizer()
    ids = torch.tensor([[
        tk.encode_token('<Voice 1>'), tk.encode_token('<Note_ON 0>'),
        tk.encode_token('<Note_ON 4>'), tk.encode_token('<Note_ON 7>'),
    ]])
    seq = torch.tensor([[0, 0, 1, 1]])

    v_no, _ = build_voice_position_ids(ids, tk)
    v_sq, _ = build_voice_position_ids(ids, tk, seq_ids=seq)

    assert v_no[0].tolist() == [2, 2, 2, 2], '不带 seq_ids 时 seq1 继承 Voice 1'
    assert v_sq[0].tolist() == [2, 2, 0, 0], (
        f'跨序列边界未重置：{v_sq[0].tolist()}')


def test_oom_not_swallowed_into_manual_attention():
    """OOM 不得回退到更耗显存的 _manual_attention。

    torch.cuda.OutOfMemoryError 是 RuntimeError 子类。SDPA 因显存不足失败
    时回退到 _manual_attention，那里物化 B×H×T×T（batch 32/32 heads/4096
    → 34 GiB）—— OOM 处理逻辑本身把 OOM 放大成硬崩溃。
    """
    src = _src('chopinote_model/model.py')
    assert 'OutOfMemoryError' in src, '未单独处理 OOM'


# ═══════════════════════════════════════════════════════════════════
#  gen-audit 报告的 P0/P1（v0.4.2-fix35）
# ═══════════════════════════════════════════════════════════════════

def test_section_state_updates_outside_c_feedback_gate():
    """段切换的结构状态更新不得被 enable_c_feedback 门控。

    原实现 `section_idx += 1` 在门控外，而 current_section /
    bar_in_section / section_token_buffer / 八度禁令复位全在门控内。
    关掉 C 反馈做消融时：
      - bar_in_section 持续累加越过 current_section.bars
      - in_cadence 恒真 → 整段被当终止区，温度永久被压
      - section_token_buffer 永不重置 → a3 段快照混段
    """
    import ast

    src = _src('chopinote_model/generate.py')
    tree = ast.parse(src)

    # 找 `if ... gen_params.enable_c_feedback` 的 If 节点，确认结构状态赋值不在其 body
    for node in ast.walk(tree):
        if not isinstance(node, ast.If):
            continue
        test_src = ast.unparse(node.test)
        if 'enable_c_feedback' not in test_src:
            continue
        body_src = ast.unparse(node)
        for name in ('current_section = a1.sections',
                     'bar_in_section = 0',
                     'section_token_buffer = []'):
            assert name not in body_src, (
                f'结构状态 `{name}` 被 enable_c_feedback 门控 —— '
                f'第 {node.lineno} 行')


def test_inference_section_starts_use_absolute_bars():
    """推理侧段落起点必须加 seed_bar_count 换成绝对 bar 号。

    `a1.sections` 描述生成区，从 0 累加得到相对 bar 号；但传给 SSF 的
    tokens 是含 seed 的完整前缀，sec_starts 在 SSF 实现里是绝对 bar 号。
    实测：绝对 [3,5] → TonicField 0.615；相对 [0,2] → 0.541。
    """
    src = _src('chopinote_model/generate.py')
    assert '_acc = int(seed_bar_count)' in src, (
        '段落起点未加 seed_bar_count')


def test_parallel_bans_do_not_accumulate():
    """候选级平行禁令不得写入跨声部共享的 hard_bans。

    实测 4 声部 × 16 position 单小节：union 中位数 69/121，p90 109/121，
    18% 的 trial > 100 —— 与已修的 extreme_leap（118/121）同型。
    """
    pytest.importorskip('torch')
    import random

    from chopinote_abc.decision import BHardBans
    from chopinote_dataset.tokenizer import REMITokenizer
    from chopinote_model.generate import _candidate_theory_bans

    tk = REMITokenizer()
    all_note_on = {tk.encode_token(f'<Note_ON {i}>') for i in range(-60, 61)}

    hb = BHardBans()
    random.seed(0)
    prev = {v: random.randint(-20, 20) for v in range(4)}
    cur = {}
    for _ in range(16):
        for v in range(4):
            cur[v] = prev[v] + random.randint(-7, 7)
            _candidate_theory_bans(hb, v, prev, cur, tk)

    assert len(hb.merge_all() & all_note_on) == 0, (
        '候选级平行禁令写进了 hard_bans（会跨声部 union）')


def test_all_neg_inf_guard_exists():
    """采样前必须有 all-(-inf) 守卫（W5.1: 行为断言）。

    多路掩码叠加后可能把合法集合全部禁掉 → softmax 出 NaN →
    multinomial 抛 RuntimeError，整曲崩溃。top_k 救不回来（全 -inf 时
    vals[:, -1:] 本身是 -inf）。

    行为验证：给一个把所有 logit 都压成 -inf 的桩模型，生成必须
    **不崩溃**、且产出仍是合法 token（不是 NaN / 注解 token）。
    """
    pytest.importorskip('torch')
    import torch
    from chopinote_dataset.tokenizer import REMITokenizer
    from chopinote_model.config import ModelConfig
    from chopinote_model.generate import (
        GenerationParams, stage3_iterative_generate)
    from chopinote_model.model import MusicTransformer

    tk = REMITokenizer()

    class AllNegInfModel(MusicTransformer):
        def forward(self, input_ids, kv_caches=None, **kw):
            return torch.full(
                (input_ids.shape[0], input_ids.shape[1],
                 self.config.vocab_size), float('-inf'))

    torch.manual_seed(0)
    cfg = ModelConfig(vocab_size=tk.vocab_size, d_model=32, n_layers=1,
                      n_heads=2, d_ff=64, max_seq_len=128, dropout=0.0)
    model = AllNegInfModel(cfg).eval()
    seed = [tk.bos_token_id, tk.bar_token_id, tk.encode_token('<Tonic C>'),
            tk.encode_token('<TimeSig 4/4>'),
            tk.encode_token('<Position 0>'), tk.encode_token('<Voice 0>'),
            tk.encode_token('<Note_ON 0>'), tk.encode_token('<Velocity 4>'),
            tk.encode_token('<Duration 4>')]
    gp = GenerationParams(temperature=1.0, top_k=20,
                          use_theory_bans=False, use_range_bans=False)
    toks, _ = stage3_iterative_generate(
        model, tk, list(seed), max_bars=2, base_temperature=1.0,
        top_k=20, gen_params=gp, max_retries=0)
    assert toks, '全 -inf logits 下未产出任何 token'
    decoded = [tk.decode_token(t) for t in toks]
    # 兜底不得放出**采样侧**不该出现的注解 token（Section/SecSum）。
    # 注意 `<FigV>`/`<Cad>` 由 A1 框架头合法预插，不在检查范围内。
    assert not any(d.startswith('<Section') or d == '<SecSum>'
                   for d in decoded), 'all-(-inf) 兜底放出了采样侧注解 token'


def test_consecutive_note_on_consistent():
    """连续 <Note_ON> 时，一次性与增量实现必须一致。

    生成侧 `_content_ids_for_state('note_pending')` 允许在 <Note_ON>
    之后再采一个 <Note_ON>，生成流必然出现这种序列。原实现一次性版
    `pending` 被后一个覆盖（前一个彻底丢失），增量版两个都进 notes
    → 实测 4/10 个 token 不一致。
    """
    pytest.importorskip('torch')
    from chopinote_dataset.tokenizer import REMITokenizer
    from scripts.generate_ssf import IncrementalSSF, compute_ssf_causal

    tk = REMITokenizer()
    toks = [tk.bos_token_id, tk.bar_token_id, tk.encode_token('<Tonic C>'),
            tk.encode_token('<TimeSig 4/4>'), tk.encode_token('<Position 0>'),
            tk.encode_token('<Voice 0>'), tk.encode_token('<Note_ON 4>'),
            tk.encode_token('<Note_ON 7>'), tk.encode_token('<Velocity 4>'),
            tk.encode_token('<Duration 4>')]
    ref = compute_ssf_causal(toks)
    got = IncrementalSSF(tk).feed_many(toks)
    mism = sum(1 for a, b in zip(ref, got)
               if any(abs(x - y) > 1e-9 for x, y in zip(a, b)))
    assert mism == 0, f'连续 Note_ON 下不一致 {mism}/{len(toks)}'


def test_variable_timesig_beatfield_consistent():
    """变拍号时 <Bar>/<Tonic> 处的 BeatField 必须一致。

    一次性版原用 `_sig_of_bar[b]`（本小节最终拍号 = 未来信息），增量版
    在 <Bar> 时用当前 `_cur_sig`（上一小节拍号）。6/8→4/2 时
    一次性给 [1.0,0,...]，增量给均匀先验。
    """
    pytest.importorskip('torch')
    import warnings

    from chopinote_dataset.tokenizer import REMITokenizer
    from scripts.generate_ssf import IncrementalSSF, compute_ssf_causal

    tk = REMITokenizer()
    toks = [tk.bos_token_id,
            tk.bar_token_id, tk.encode_token('<Tonic C>'),
            tk.encode_token('<TimeSig 6/8>'),
            tk.encode_token('<Position 0>'), tk.encode_token('<Voice 0>'),
            tk.encode_token('<Note_ON 0>'), tk.encode_token('<Velocity 4>'),
            tk.encode_token('<Duration 12>'),
            tk.bar_token_id, tk.encode_token('<Tonic C>'),
            tk.encode_token('<TimeSig 4/2>')]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        ref = compute_ssf_causal(toks)
    got = IncrementalSSF(tk).feed_many(toks)
    mism = sum(1 for a, b in zip(ref, got)
               if any(abs(x - y) > 1e-9 for x, y in zip(a, b)))
    assert mism == 0, f'变拍号 BeatField 不一致 {mism}/{len(toks)}'


def test_retry_restores_gen_params():
    """retry 必须还原 gen_params。

    `_stage3_generate_once` 会原地修改 gen_params（apply_adjustments /
    apply_c_feedback_to_bans）。retry 复用同一对象 → temperature /
    complexity 是上一轮漂移后的值，且 clamp 会让多次 retry 单调收敛到
    边界 —— 重试失去「从同一起点重掷」的语义。
    """
    src = _src('chopinote_model/generate.py')
    assert '_initial_gen_params = gen_params.copy()' in src, (
        '未保存 gen_params 初始快照')
    assert 'gen_params = _initial_gen_params.copy()' in src, (
        'retry 前未还原 gen_params')


def test_bar_cum_dur_matches_training():
    """推理侧 bar_cum_dur 必须与训练侧同口径（纯累加）。"""
    src = _src('chopinote_model/generate.py')
    assert 'bar_cum_dur[current_voice] += dur_val' in src, (
        '推理侧未改为纯累加（训练侧 _build_dur_sat_ids 是纯累加）')


# ═══════════════════════════════════════════════════════════════════
#  fix38：拍号感知强拍 / 织体全小节分类 / func_distinct
# ═══════════════════════════════════════════════════════════════════

def test_beat_frames_of_all_timesigs():
    """每拍帧数必须按拍号算，不能硬编码 4。

    grid 是固定十六分音符（1 quarter = 4 帧），所以每拍 = 16/den 帧。
    原先 `_is_stride` 硬编码 `pos % 4 == 0`，在 6/8 下把 pos 4、8 误当
    强拍 —— 实测 clara_opus17_mv3（6/8）低音在 pos 0/4/8 间跳 19 半音，
    被误判 stride，实际是 6/8 的「低音-和弦-和弦」伴奏型。
    """
    pytest.importorskip('torch')
    import scripts.generate_fig as FG

    expected = {
        '4/4': 4, '3/4': 4, '2/4': 4, '5/4': 4, '6/4': 4,
        '6/8': 2, '9/8': 2, '12/8': 2,
        '4/2': 8, '2/2': 8,
    }
    for sig, want in expected.items():
        got = FG.beat_frames_of(sig)
        assert got == want, f'{sig}: beat_frames={got}，应为 {want}'


def test_beat_frames_of_invalid_input():
    """非法拍号不能抛异常，回退到 4。"""
    pytest.importorskip('torch')
    import scripts.generate_fig as FG

    for bad in ('', '4', 'x/y', None):
        assert FG.beat_frames_of(bad) == 4, f'{bad!r} 应回退到 4'


def test_fig_classifies_whole_bar_not_per_voice():
    """织体必须按全小节分类（合并所有 voice）。

    「低音 + 和弦」判据需要看到同一 position 上的多个音，但 per-voice
    分类时单 voice 视角下每个 position 只有 1 个音 —— 实测
    clara_opus17_mv3 的 v3：`单音位=[0,2,4,6,8,10] 和弦位=[]`。

    输出结构不变（`{bar: {voice: type}}`），但所有 voice 填同一值。
    """
    pytest.importorskip('torch')
    import scripts.generate_fig as FG
    from chopinote_dataset.tokenizer import REMITokenizer

    FG._init_constants()
    tk = REMITokenizer()

    # 构造：2 声部，各自是分解和弦（per-voice 看不到和弦）
    toks = [tk.bos_token_id]
    for _ in range(6):
        toks += [tk.bar_token_id, tk.encode_token('<Tonic C>'),
                 tk.encode_token('<TimeSig 4/4>')]
        for pos, iv in ((0, 0), (4, 4), (8, 7), (12, 12)):
            for v, base in ((0, 12), (3, -12)):
                toks += [tk.encode_token(f'<Position {pos}>'),
                         tk.encode_token(f'<Voice {v}>'),
                         tk.encode_token(f'<Note_ON {base + iv}>'),
                         tk.encode_token('<Velocity 4>'),
                         tk.encode_token('<Duration 4>')]

    out = FG.classify_tokens(toks)
    bar_figs = out.get('bar_figs', {})
    assert bar_figs, '未产出 bar_figs'

    # 同一小节内所有 voice 必须是同一织体
    for bar, vf in bar_figs.items():
        types = set(vf.values())
        assert len(types) == 1, (
            f'bar{bar} 的各 voice 织体不同 {vf} —— 应为全小节统一')


def test_func_distinct_field_present():
    """bar_funcs 必须带 func_distinct（本小节出现了几种功能）。

    `bar_funcs` 是「每小节一个功能」，但实测没有任何曲子满足「一小节
    一个和弦」（BWV846 平均 2.76，clara_opus17_mv3 平均 3.34）。
    func_distinct 让语义诚实：1 表示确实是单一功能，>=2 表示
    bar_funcs 抓到的只是主导功能。
    """
    pytest.importorskip('torch')
    import scripts.annotate_function as AF

    ssf = {
        'schema_version': 3,
        'tonic_fields': [[1.0, 0, 0, 0, 1.0, 0, 0, 1.0, 0, 0, 0, 0]],
        'section_start_bars': [0],
        'num_bars': 2,
        'local_fields': {},
        'beat_fields': {
            '0': {'0': [1.0, 0, 0, 0, 1.0, 0, 0, 1.0, 0, 0, 0, 0]},
            '1': {'0': [0.1, 0, 0.8, 0, 0, 0, 0, 1.0, 0, 0.1, 0, 0.7]},
        },
    }
    out = AF.annotate_from_ssf(ssf)
    for entry in out['bar_funcs']:
        assert 'func_distinct' in entry, (
            f"bar_funcs 缺 func_distinct: {entry}")
        assert isinstance(entry['func_distinct'], int)
        assert entry['func_distinct'] >= 0


def test_block_requires_majority_chord_positions():
    """block 判据必须按比例，不能「存在即真」。

    原判据是「窗口内任意一小节有 >=3 音同 position 就判 block」。合并
    所有 voice 后太容易命中 —— BWV846 全曲 34 小节里只有 bar31-33 有
    柱式和弦，却让整个 4 小节窗口都被标成 block。
    """
    pytest.importorskip('torch')
    import scripts.generate_fig as FG

    FG._init_constants()

    # 分解和弦：每个 position 只有 1 个音 → 不该判 block
    # （position 0..15 各一个音，音高循环 0/4/7/12）
    arpeggio = [[(iv % 12, pos) for pos, iv in enumerate(
        [0, 4, 7, 12] * 4)]]
    assert FG.classify_window(arpeggio, 4) != FG.FIG_BLOCK, (
        f'纯分解和弦被误判 block: '
        f'{FG.classify_window(arpeggio, 4)}')

    # 柱式和弦：每个 position 有 3 个音 → 应判 block
    block = [[(iv, pos) for pos in range(8) for iv in (0, 4, 7)]]
    assert FG.classify_window(block, 4) == FG.FIG_BLOCK, (
        f'柱式和弦未被判 block: {FG.classify_window(block, 4)}')


# ═══════════════════════════════════════════════════════════════════
#  fix39：synctopation 统计对象 / chord 指标跳过 / PAC 判据
# ═══════════════════════════════════════════════════════════════════

def test_syncopation_counts_note_onsets_not_position_tokens():
    """切分音必须统计**有音符起音**的 position，不是所有 Position token。

    A1 框架每小节发出全部 position（0..capacity-1），所以统计 Position
    token 时弱拍占比恒为 (capacity-1)/capacity ≈ 0.75，永远 > 0.35 →
    恒返回 0.0。实测 6 首曲目 syncopation_ratio 全是 0.0 或接近 0。
    """
    pytest.importorskip('torch')
    from chopinote_abc.metrics import syncopation_ratio
    from chopinote_dataset.tokenizer import REMITokenizer

    tk = REMITokenizer()

    # 只有 pos 0/4/8/12（强拍）有音符，其余 position 空着
    toks = [tk.bos_token_id, tk.encode_token('<TimeSig 4/4>')]
    for bar in range(3):
        toks.append(tk.bar_token_id)
        for pos in range(16):
            toks.append(tk.encode_token(f'<Position {pos}>'))
            if pos % 4 == 0:
                toks += [tk.encode_token('<Voice 0>'),
                         tk.encode_token(f'<Note_ON {pos}>'),
                         tk.encode_token('<Velocity 4>'),
                         tk.encode_token('<Duration 4>')]
    score = syncopation_ratio(toks, tk)
    # 全在强拍 → 不是切分，但也不该是原来的恒定 0.0 逻辑
    assert score != 0.0, (
        '全强拍起音仍返回 0.0 —— 说明仍在统计 Position token')


def test_syncopation_beat_frames_from_timesig():
    """beat_frames 必须按拍号算，不能硬编码 4。"""
    pytest.importorskip('torch')
    from chopinote_abc.metrics import _beat_frames_from_tokens
    from chopinote_dataset.tokenizer import REMITokenizer

    tk = REMITokenizer()
    for sig, want in (('4/4', 4), ('6/8', 2), ('3/4', 4), ('4/2', 8)):
        toks = [tk.encode_token(f'<TimeSig {sig}>'), tk.bar_token_id]
        assert _beat_frames_from_tokens(toks, tk) == want, f'{sig} 应为 {want}'

    # 没有 TimeSig → 默认 4
    assert _beat_frames_from_tokens([tk.bar_token_id], tk) == 4


def test_chord_dependent_metrics_skipped():
    """依赖已删除 `<Chord>` token 的指标必须跳过，不伪装成有效分数。

    v0.3.0 已把 Chord token 从词表删除（vocab 里 0 个 <Chord>），这三个
    指标必然走空序列早退 → 恒返回 0.5，被 token_mean 等权计入稀释信号。
    """
    pytest.importorskip('torch')
    from chopinote_abc.metrics import compute_all_metrics
    from chopinote_dataset.tokenizer import REMITokenizer

    tk = REMITokenizer()
    toks = [tk.bos_token_id, tk.bar_token_id,
            tk.encode_token('<Position 0>'), tk.encode_token('<Voice 0>'),
            tk.encode_token('<Note_ON 0>'), tk.encode_token('<Velocity 4>'),
            tk.encode_token('<Duration 4>')]
    m = compute_all_metrics(toks, tk)

    for name in ('chord_melody_alignment', 'progression_validity',
                 'harmonic_rhythm'):
        assert name not in m, f'{name} 应被跳过（依赖已删除的 <Chord> token）'


def test_pac_requires_major_triad():
    """PAC 要求大三和弦三个音齐全，不只是含主音。

    `field[0]` 是「相对主音的音级 0 强度」，高只说明「含主音」，不说明
    「以主音为根音」。实测 clara_opus17_mv3 bar27 pos0 音级 B-C#-E-G
    （e 小调 III），field[0]=0.667，旧判据据此判 PAC（conf 1.3，最高）。
    """
    pytest.importorskip('torch')
    import scripts.annotate_cadence as AC

    # 主大三和弦齐全（root/三音/五音）→ PAC
    full = [1.0, 0, 0, 0, 0.8, 0, 0, 0.9, 0, 0, 0, 0]
    assert AC._classify_auth(0, 0, {}, {'0': {'0': full}}) == 'PAC'

    # 只有主音（无三音/五音）→ 不该是 PAC
    root_only = [1.0, 0, 0, 0, 0.0, 0, 0, 0.0, 0, 0, 0, 0]
    assert AC._classify_auth(0, 0, {}, {'0': {'0': root_only}}) != 'PAC'

    # 含主音但三音缺失（如 e 小调 III 的转位）→ 不该是 PAC
    partial = [0.667, 0, 0, 0, 0.0, 0, 0, 0.0, 0, 0, 0, 0]
    assert AC._classify_auth(0, 0, {}, {'0': {'0': partial}}) != 'PAC'


def test_pac_fallback_removed():
    """没有 beat_field 时保守判 IAC，不用 ratio 猜。

    `ratio` 只表示「分类器对 T 这个判定有多确定」，与「和弦是否含主音
    根音」无关。实测 clara_opus17_mv3 bar26 pos11：ratio=7.018（极高）
    但 field[0]=0.000 → 旧 fallback 判 PAC（conf 1.3），实际是 Em→D#dim。
    """
    pytest.importorskip('torch')
    import scripts.annotate_cadence as AC

    high_ratio = {'func': 'T', 'ratio': 7.018}
    got = AC._classify_auth(0, 0, high_ratio, {})
    assert got == 'IAC', (
        f'无 beat_field 时应保守判 IAC，实际 {got}')


# ═══════════════════════════════════════════════════════════════════
#  fix40：关系小调主音 / 小调和弦模板
# ═══════════════════════════════════════════════════════════════════

def test_minor_key_signature_resolves_to_relative_minor():
    """调号提取必须能解析关系小调，不能一律当大调。

    `KeySignature.asKey()` 只看升降号数量，**永远解析为大调**。3 个升号
    → A 大调，但升 f 小调同样是 3 个升号。实测 cpebach/h186：标注主音
    A（A 大调），music21 analyze('key') 判 f# minor，末小节是 F#-A-C#
    （升 f 小三和弦）→ 确实该是升 f 小调。

    修法：只在 analyze 结果与调号**同调号、不同模式**（关系大小调）时
    才采纳，避免统计估计在调性模糊的曲子上判错。
    """
    pytest.importorskip('torch')
    from music21 import converter as m21
    from chopinote_dataset.converter import MusicXMLToREMI
    from chopinote_dataset.tokenizer import REMITokenizer

    tk = REMITokenizer()
    conv = MusicXMLToREMI()
    # v0.4.4-fix17: 旧实现硬编码 `/home/dsh-app/1/.deps/music21/corpus/...`
    # 绝对路径，CI runner 上必然不存在 → 这个 v0.4.2 调号解析 bug 的回归
    # 防线在 CI 里**永远被 skip**，本地因 .deps 存在才跑，45 skip 的数字
    # 掩盖了它。改为通过 music21 的 corpus API 定位，不依赖机器布局。
    from music21 import corpus as m21_corpus

    try:
        candidates = list(m21_corpus.getComposer('cpebach'))
    except Exception:  # noqa: BLE001
        candidates = []
    path = next((str(p) for p in candidates
                 if Path(str(p)).name == 'h186.mxl'), None)
    if path is None or not Path(path).exists():
        pytest.skip('music21 corpus 未包含 cpebach/h186.mxl')

    toks = conv.convert(path)
    tonics = [tk.decode_token(t) for t in toks
              if tk.decode_token(t).startswith('<Tonic')]
    assert tonics, '未产出 Tonic token'

    analyzed = m21.parse(path).analyze('key')
    if analyzed.mode == 'minor':
        # 升 f 小调 → 主音必须是 F#，不能是关系大调的 A
        assert tonics[0] == f'<Tonic {analyzed.tonic.name}>', (
            f'关系小调被当成大调: {tonics[0]}，应为 <Tonic '
            f'{analyzed.tonic.name}>')


def test_minor_triad_templates_present():
    """功能模板必须包含小调各级和弦。

    原模板只有**大调**和弦，小调主和弦 i (0,3,7) 不在任何模板里 ——
    它与 T 的 (0,4,7) 和 SDom 的减和弦相似度相同（0.667），ratio=1.0
    → 判 non-func。实测 cpebach/h186（升 f 小调）：32 小节里 22 个被判
    SDom、只有 1 个 T，而末小节明明是 F#-A-C#（升 f 小三和弦）。
    """
    pytest.importorskip('torch')
    import scripts.annotate_function as AF

    def has_minor_tonic(templates) -> bool:
        flat = templates if isinstance(templates[0], (int, float)) else None
        if flat is not None:
            return flat[0] > 0 and flat[3] > 0 and flat[7] > 0
        return any(t[0] > 0 and t[3] > 0 and t[7] > 0 for t in templates)

    assert has_minor_tonic(AF.FUNCTION_TEMPLATES['T']), (
        'T 模板缺小调主和弦 i (0,3,7)')

    # 小调主和弦应能被分类为 T
    vec = [0.0] * 12
    for i in (0, 3, 7):
        vec[i] = 1.0
    r = AF.classify_ssf_vector(vec, use_chromatic_rule=False)
    assert r['func'] == 'T', f"小调主和弦被判为 {r['func']}，应为 T"


def test_beat_templates_stay_single_minor_free():
    """beat 级必须保留原单一模板，不能加小调模板。

    扩展模板对 beat 级有害（fix37 已证明）：单拍窗口只有 1~2 个音，
    加小调模板后 SD 与 D 相似度相同 → ratio=1.0 → 大量 non-func。
    实测 BWV846 的 beat non-func 从 34 涨到 85。
    """
    pytest.importorskip('torch')
    import scripts.annotate_function as AF

    # BEAT_TEMPLATES 的 T 必须是单模板（不是列表）
    t = AF.BEAT_TEMPLATES['T']
    assert isinstance(t[0], (int, float)), (
        'BEAT_TEMPLATES 应保持单模板格式（每功能一个向量）')


# ═══════════════════════════════════════════════════════════════════
#  fix41：IAC 判据（与 fix39 的 PAC 同类缺陷）
# ═══════════════════════════════════════════════════════════════════

def test_iac_requires_enough_active_pitch_classes():
    """IAC 同样要求主和弦有足够音级，不能只凭含主音。

    与 fix39 的 PAC 是同一类缺陷（当时只修了 PAC）。`field[0]` 高只说明
    「含主音」，单音 D 也能让它 = 1.0。

    实测 clara_polonaise3 bar47（m48，全曲结尾）：p4/p7 只有单个 D 音
    → field[0]=1.0 但三音/五音都是 0 → 旧判据判 IAC（conf 1.3，最高），
    实际乐曲结束在 G 大三和弦（D 大调的 IV），是半终止。

    全曲目 10 个 IAC 里 8 个的 T 拍只有 1~2 个活跃音级。
    """
    pytest.importorskip('torch')
    import scripts.annotate_cadence as AC

    # 主音 + 三音但缺五音（3 个活跃音级，非大三和弦）→ IAC
    no_fifth = [1.0, 0, 0, 0, 0.8, 0, 0, 0, 0, 0.6, 0, 0]
    assert AC._classify_auth(0, 0, {}, {'0': {'0': no_fifth}}) == 'IAC'

    # 只有单音（1 个活跃音级）→ 不是终止式
    single = [1.0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    assert AC._classify_auth(0, 0, {}, {'0': {'0': single}}) == '', (
        '单音不应判 IAC')


def test_no_empty_cadence_type():
    """detect_cadences 不能产出 type='' 的终止式。

    _classify_auth 返回空串表示「不是终止式」，调用方必须跳过。
    """
    pytest.importorskip('torch')
    import scripts.annotate_cadence as AC

    # D → T，但 T 拍只有单音（不是真和弦）
    beat_funcs = [
        {'bar': 0, 'pos': 0, 'func': 'D', 'ratio': 2.0},
        {'bar': 0, 'pos': 4, 'func': 'T', 'ratio': 2.0},
    ]
    single_field = [1.0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    cads = AC.detect_cadences(beat_funcs, {'0': {'0': single_field,
                                                 '4': single_field}})
    for c in cads:
        assert c['type'], f"产出了空类型终止式: {c}"


# ═══════════════════════════════════════════════════════════════════
#  fix42：移除过拟合的调外规则 / 平局检测 / 自校准
# ═══════════════════════════════════════════════════════════════════

def test_chromatic_rule_removed():
    """调外音级规则必须已移除（含升降号 → 判 SDom）。

    这条规则是 fix37 在 **6 首**曲子上验证的，推广到 111 首 music21
    抽样语料（11099 小节，26 个目录，14~20 世纪）后暴露为过拟合：
        规则开: T=14%  SD=8%   D=9%   SDom=44%  non-func=24%
        规则关: T=28%  SD=18%  D=18%  SDom=12%  non-func=24%
    SDom 从 12% 涨到 44% 成了最大单一来源 —— 副属和弦在真实音乐里
    远没这么常见。原因是门槛 0.3 偏低（全语料调外值中位数是 0.5，
    72% 的小节被判「含调外音」）。
    """
    pytest.importorskip('torch')
    import scripts.annotate_function as AF

    # 含调外音级（位置 1,3,6,8,10 是大调音阶外的）
    vec = [0.0] * 12
    for i in (0, 4, 7, 10):     # C-E-G + Bb（一个大三和弦 + 降七音）
        vec[i] = 1.0
    r = AF.classify_ssf_vector(vec)
    assert r['func'] != 'SDom', (
        f'含调外音级仍被判 SDom: {r} —— 调外规则未移除')


def test_tie_detected_as_non_func():
    """相似度完全相同时必须判 non-func（真实歧义），而不是任选一个。

    余弦相似度在稀疏向量上会给出**完全相等**的分数。实测 111 首语料里
    23.6% 的小节出现平局 —— 这类小节是真实的音乐歧义（如 Cm7 既是 i
    也是 V7/IV），判 non-func 比任选一个诚实。
    """
    pytest.importorskip('torch')
    import scripts.annotate_function as AF

    # 构造一个让 T(0,3,7) 和 D(7,10,2) 点积相同的向量
    vec = [0.5, 0, 0, 0.5, 0, 0, 0, 0.5, 0, 0, 1.0, 0]
    r = AF.classify_ssf_vector(vec)
    assert r['func'] == 'non-func', f'平局应判 non-func，实际 {r}'
    assert r.get('reason') == 'tie', f"reason 应为 'tie'，实际 {r.get('reason')}"


def test_calibrate_from_corpus_exists():
    """必须提供语料自校准函数，让阈值能从语料分布重新标定。"""
    pytest.importorskip('torch')
    import scripts.annotate_function as AF

    assert callable(AF.calibrate_from_corpus), '缺 calibrate_from_corpus'

    # 构造最小 SSF 语料
    ssf = {
        'schema_version': 3,
        'tonic_fields': [[1.0, 0, 0, 0, 1.0, 0, 0, 1.0, 0, 0, 0, 0]],
        'num_bars': 4,
        'local_fields': {},
        'beat_fields': {},
    }
    out = AF.calibrate_from_corpus([ssf], keep_nonfunc_frac=0.3)
    assert 'ratio_threshold' in out
    assert out['ratio_threshold'] > 1.0, '阈值必须 > 1.0（平局是硬下限）'
    assert out['n_bars'] == 4
    assert 'tie_frac' in out


# ═══════════════════════════════════════════════════════════════════
#  fix43：Markov 转移概率语料自校准 / waltz 样本量标注
# ═══════════════════════════════════════════════════════════════════

def test_markov_calibration_function_exists():
    """必须提供 Markov 转移概率的语料自校准函数。

    原先的 MARKOV_TRANSITION 是凭乐理直觉手写的（"副属和弦必然解决到
    属和弦" → SDom→D = 0.80），实测只有 0.21 —— 在 111 首抽样语料
    （8056 个转移）上最大偏差 0.59。
    """
    pytest.importorskip('torch')
    import scripts.annotate_function as AF

    assert callable(AF.calibrate_markov_from_corpus)

    ssf = {
        'schema_version': 3,
        'tonic_fields': [[1.0, 0, 0, 0, 1.0, 0, 0, 1.0, 0, 0, 0, 0]],
        'section_start_bars': [0],
        'num_bars': 4,
        'local_fields': {},
        'beat_fields': {},
    }
    out = AF.calibrate_markov_from_corpus([ssf])
    assert 'transition' in out
    assert set(out['transition']) == set(AF.FUNC_NAMES)
    # 每行概率和为 1
    for a in AF.FUNC_NAMES:
        tot = sum(out['transition'][a].values())
        assert abs(tot - 1.0) < 1e-3, f'{a} 行概率和 {tot} ≠ 1'


def test_markov_weight_reduced():
    """_MARKOV_WEIGHT 必须是 0.1（实测 0~0.1 区间分布不变）。"""
    pytest.importorskip('torch')
    import scripts.annotate_function as AF

    assert AF._MARKOV_WEIGHT <= 0.1, (
        f'_MARKOV_WEIGHT={AF._MARKOV_WEIGHT}，实测 0~0.1 区间分布不变，'
        '权重应 <= 0.1')


def test_markov_transition_matches_corpus_reality():
    """默认 MARKOV_TRANSITION 不能有「副属必然解决到属」这类极端值。

    原值 SDom→D = 0.80，实测 0.21。任何 >0.5 的转移概率都说明它来自
    乐理直觉而非语料实测。
    """
    pytest.importorskip('torch')
    import scripts.annotate_function as AF

    for a in AF.FUNC_NAMES:
        for b, prob in AF.MARKOV_TRANSITION[a].items():
            assert prob <= 0.5, (
                f'{a}→{b} = {prob} > 0.5 —— 疑似乐理直觉值而非语料实测')

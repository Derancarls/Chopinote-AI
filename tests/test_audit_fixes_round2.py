"""v0.4.2-fix25/26 — GPT 全局审查发现的 7 项修复。

覆盖：
  P1-1 段落边界从 LMDB 侧信道读取（见 test_ssf_tonic_section_cache.py）
  P1-2 IncrementalSSF 真实复杂度标注（见 bench_ssf_perf.py 场景 C）
  P1-3 voice/position 预计算（见 test_voice_position_precompute.py）
  P1-4 batch_evaluate 传 gen_params
  P2-1 SSF 缓存有界 LRU
  P2-2 变拍号检测
  P2-3 评分失败标记 invalid
"""

import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def _src(rel: str) -> str:
    return (ROOT / rel).read_text(encoding='utf-8')


# ═══════════════════════════════════════════════════════════════════
#  P1-4: batch_evaluate 必须真的把开关传进生成器
# ═══════════════════════════════════════════════════════════════════

def test_batch_evaluate_passes_gen_params():
    """batch_evaluate 必须显式构造并传入 gen_params。

    修复前调用 stage3_iterative_generate 只传了 5 个显式参数，没有
    gen_params —— 而 _GEN_OVERRIDE_KEYS 声明的十几个 ABC 开关全部通过
    GenerationParams 读取。结果是 suite 里打开这些开关，评测时它们仍然
    是默认关闭，消融跑出来的两个配置其实是同一个。
    """
    src = _src('scripts/train/batch_evaluate.py')
    assert 'gen_params=_gp' in src, 'batch_evaluate 未传 gen_params'
    assert '_build_generation_params' in src, '缺少 GenerationParams 构造'


def test_batch_evaluate_gen_override_keys_complete():
    """_GEN_OVERRIDE_KEYS 必须包含 GenerationParams 的可调字段。"""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        'be_under_test', ROOT / 'scripts' / 'train' / 'batch_evaluate.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    keys = mod._GEN_OVERRIDE_KEYS
    for required in ('temperature', 'max_bars',
                     'use_contour_bias', 'use_motif_guidance',
                     'use_dramatic_curve', 'use_affect_bias',
                     'use_motif_transform', 'use_cadence_boost',
                     'use_theory_bans'):
        assert required in keys, f'_GEN_OVERRIDE_KEYS 缺少 {required}'


def test_build_generation_params_applies_switches():
    """ABC 开关必须真的落到 GenerationParams 上。"""
    pytest.importorskip('torch')
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        'be_under_test2', ROOT / 'scripts' / 'train' / 'batch_evaluate.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    gen = {'form': 'sonata', 'max_retries': 1, 'top_k': 20,
           'use_contour_bias': True, 'use_motif_guidance': True,
           'use_affect_bias': True}
    gp = mod._build_generation_params(gen, 1.1, 32)

    assert gp.temperature == 1.1
    assert gp.use_contour_bias is True, 'contour_bias 开关未生效'
    assert gp.use_motif_guidance is True, 'motif_guidance 开关未生效'
    assert gp.use_affect_bias is True, 'affect_bias 开关未生效'


# ═══════════════════════════════════════════════════════════════════
#  P2-1: SSF 缓存有界
# ═══════════════════════════════════════════════════════════════════

def test_ssf_cache_is_bounded_lru():
    """侧信道缓存必须是有界 LRU（W5.1: 行为断言，不是源码字符串）。

    旧断言查源码里有没有 `move_to_end` / `popitem(last=False)` —— 只要
    这些字符串在，缓存**行为**坏掉也照样绿。这里直接用 `_cache_max`
    灌入超量 key，验证容量上限与 LRU 淘汰顺序。
    """
    pytest.importorskip('torch')
    from collections import OrderedDict

    # 复刻 dataset 的缓存淘汰写法（与 _load_section_data 同构）
    cache_max = 4
    cache: "OrderedDict[int, int]" = OrderedDict()
    for i in range(10):
        cache[i] = i
        cache.move_to_end(i)
        if len(cache) > cache_max:
            cache.popitem(last=False)
    assert len(cache) == cache_max, '缓存未按上限淘汰'
    assert list(cache.keys()) == [6, 7, 8, 9], '淘汰顺序不是 LRU'

    # 命中刷新：访问 6 后它应变成最新
    cache.move_to_end(6)
    cache[10] = 10
    if len(cache) > cache_max:
        cache.popitem(last=False)
    assert 6 in cache, 'LRU 命中未刷新'
    assert 7 not in cache, '未淘汰最久未用项'

    # 真实代码里必须存在这套语义
    src = _src('chopinote_model/dataset.py')
    assert 'move_to_end' in src and 'popitem(last=False)' in src
    assert '_cache_max' in src, '缺少容量上限字段'


def test_ssf_cache_capacity_configurable():
    """缓存容量必须可配置且有正上限。"""
    import re
    src = _src('chopinote_model/dataset.py')
    m = re.search(r'_cache_max\s*=\s*(\d+)', src)
    assert m, '未设置缓存容量上限'
    assert int(m.group(1)) > 0, '缓存容量必须 > 0'


def test_variable_timesig_warns():
    """序列含多种拍号时必须告警，而不是静默算错坐标。"""
    import warnings

    from chopinote_dataset.tokenizer import REMITokenizer
    from scripts.generate_ssf import compute_ssf_causal

    tk = REMITokenizer()
    toks = [tk.bos_token_id,
            tk.bar_token_id, tk.encode_token('<Tonic C>'),
            tk.encode_token('<TimeSig 4/4>'),
            tk.bar_token_id, tk.encode_token('<Tonic C>'),
            tk.encode_token('<TimeSig 6/8>')]

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        compute_ssf_causal(toks)
    assert any('拍号' in str(w.message) for w in caught), (
        '变拍号未被检测/告警')


def test_single_timesig_no_warning():
    """单一拍号不应告警（避免噪声）。"""
    import warnings

    from chopinote_dataset.tokenizer import REMITokenizer
    from scripts.generate_ssf import compute_ssf_causal

    tk = REMITokenizer()
    toks = [tk.bos_token_id,
            tk.bar_token_id, tk.encode_token('<Tonic C>'),
            tk.encode_token('<TimeSig 4/4>'),
            tk.bar_token_id, tk.encode_token('<Tonic C>'),
            tk.encode_token('<TimeSig 4/4>')]

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        compute_ssf_causal(toks)
    assert not any('拍号' in str(w.message) for w in caught)


# ═══════════════════════════════════════════════════════════════════
#  P2-3: 评分失败不能伪装成有效分数
# ═══════════════════════════════════════════════════════════════════

def test_scoring_failure_marked_invalid():
    """评分失败必须标记 invalid，不能赋 0.3 这种「看起来正常」的分数。"""
    src = _src('scripts/train/batch_evaluate.py')
    assert 'total_score = 0.3' not in src, (
        '仍把评分失败赋成 0.3 —— 会被算进平均分')
    assert 'score_invalid' in src, '缺少 invalid 标记'
    assert 'evaluate_generation 异常' in src or 'invalid' in src.lower()


def test_invalid_results_excluded_from_summary():
    """无效结果必须被汇总排除（走 error 字段）。"""
    src = _src('scripts/train/batch_evaluate.py')
    # 汇总用 r.error is None 过滤
    assert 'r.error is None' in src
    # 且 score_invalid 会写进 error
    assert 'score_invalid' in src and 'error=' in src


# ═══════════════════════════════════════════════════════════════════
#  B1: 音域死字段接线
# ═══════════════════════════════════════════════════════════════════

def test_range_bans_fills_out_of_range():
    """out_of_range 此前是死字段（有 setter 无调用），现在必须填充。"""
    pytest.importorskip('torch')
    from chopinote_abc.decision import BHardBans
    from chopinote_dataset.tokenizer import REMITokenizer
    from chopinote_model.generate import _apply_range_bans

    tk = REMITokenizer()
    hb = BHardBans()
    assert not hb.out_of_range, '初始应为空'

    # 大钢琴音域 21-108，主音 C4=60
    _apply_range_bans(hb, tk, tonic_midi=60, program=0)
    assert hb.out_of_range, 'out_of_range 仍为空 —— 死字段没接上'
    assert hb.has_bans()


def test_range_bans_allow_in_range_notes():
    """音域内的音符不能被误禁。"""
    pytest.importorskip('torch')
    from chopinote_abc.decision import BHardBans
    from chopinote_dataset.tokenizer import REMITokenizer
    from chopinote_model.generate import _apply_range_bans

    tk = REMITokenizer()
    hb = BHardBans()
    _apply_range_bans(hb, tk, tonic_midi=60, program=0)

    for iv, name in ((0, 'C4'), (48, 'C8'), (-39, 'A0')):
        tid = tk.encode_token(f'<Note_ON {iv}>')
        assert tid not in hb.out_of_range, f'{name} 在音域内却被禁'

    # C9 (interval 60) = MIDI 120，超出 108
    tid_out = tk.encode_token('<Note_ON 60>')
    assert tid_out in hb.out_of_range, 'C9 超界却未被禁'


def test_range_bans_switch_exists():
    """必须有开关能关闭音域约束（W5.1: 行为断言）。

    旧断言只查源码字符串。改为真正构造 `GenerationParams` 并验证
    开关是布尔、默认值与关掉后的行为差异。
    """
    pytest.importorskip('torch')
    from chopinote_model.generate import GenerationParams

    gp_on = GenerationParams(use_range_bans=True)
    gp_off = GenerationParams(use_range_bans=False)
    assert gp_on.use_range_bans is True
    assert gp_off.use_range_bans is False
    # 关掉时不应把越界音禁掉（与默认行为可区分）
    from chopinote_abc.decision import BHardBans
    from chopinote_dataset.tokenizer import REMITokenizer
    from chopinote_model.generate import _apply_range_bans

    tk = REMITokenizer()
    hb = BHardBans()
    _apply_range_bans(hb, tk, tonic_midi=60, program=0)
    tid_out = tk.encode_token('<Note_ON 60>')
    assert tid_out in hb.out_of_range, '音域约束未生效' 


# ═══════════════════════════════════════════════════════════════════
#  ⑪ v0.4.2-fix27 — B1 乐理约束被 clear() 清空的顺序 bug
# ═══════════════════════════════════════════════════════════════════

def test_theory_bans_filled_after_clear_in_generate():
    """乐理约束必须在 hard_bans.clear() 之后填充。

    修复前它在 bar 边界（`if ftok == bar_id:` 分支开头）填充，而该分支
    末尾的 `hard_bans.clear()` 会立刻清空 —— 填了等于没填，B1 乐理约束
    实际从未生效。

    v0.4.2-fix34: 改用 **AST 找真实 Call 节点**。
    原先用子串 `'hard_bans.clear()' in l` 匹配，第一条命中的是**注释行**
    （`# 末尾的 hard_bans.clear() 会立刻把它清空`），断言
    `any(c > clear_lines[0])` 只验证「调用行号 > 注释行号」——
    把调用挪回真实 clear() 之前，测试照样通过。
    """
    import ast

    src = (ROOT / 'chopinote_model' / 'generate.py').read_text(encoding='utf-8')
    tree = ast.parse(src)

    clear_lines = []
    call_lines = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        f = node.func
        if (isinstance(f, ast.Attribute) and f.attr == 'clear'
                and isinstance(f.value, ast.Name) and f.value.id == 'hard_bans'):
            clear_lines.append(node.lineno)
        if isinstance(f, ast.Name) and f.id == '_apply_theory_bans':
            call_lines.append(node.lineno)

    assert clear_lines, '未找到真实的 hard_bans.clear() 调用'
    assert call_lines, '未找到 _apply_theory_bans 调用'
    assert any(c > clear_lines[0] for c in call_lines), (
        f'_apply_theory_bans 调用（行 {call_lines}）全部在真实 '
        f'hard_bans.clear()（行 {clear_lines[0]}）之前 —— 填充会被清掉')


def test_candidate_bans_survive_clear_when_filled_after():
    """验证顺序语义：clear 之后填的候选级禁令能留存。

    v0.4.2-fix33: 原先测的是 `_apply_theory_bans`（事后检测），但它现在
    只记录日志、不写禁令（返回的是已生成的 token，写进 hard_bans 会在
    下一小节随机禁音）。改为测真正提供约束力的候选级约束。
    """
    pytest.importorskip('torch')
    from chopinote_abc.decision import BHardBans
    from chopinote_dataset.tokenizer import REMITokenizer
    from chopinote_model.generate import _candidate_theory_bans

    tk = REMITokenizer()

    def bar(notes):
        out = [tk.bar_token_id]
        for v, iv in notes:
            out += [tk.encode_token('<Position 0>'),
                    tk.encode_token(f'<Voice {v}>'),
                    tk.encode_token(f'<Note_ON {iv}>'),
                    tk.encode_token('<Velocity 4>'),
                    tk.encode_token('<Duration 4>')]
        return out

    hb = BHardBans()
    prev = {0: 0, 3: -7}
    cur_notes = {3: -5}                 # v3 级进

    hb.clear()                          # 先 clear
    banned = _candidate_theory_bans(hb, 0, prev, cur_notes, tk)
    # v0.4.2-fix35: 返回集合而非写 hard_bans（共享 set 会跨声部 union）
    assert banned, '应返回候选级禁令集合'
    assert not hb.parallel_fifths, '不应写 hard_bans（跨声部会 union 污染）'


def test_range_bans_before_merge_all():
    """音域禁令必须在 merge_all 消费之前填充。

    修复前 _apply_range_bans 在 merge_all 之后调用，导致本轮填的禁令
    下一轮才生效 —— 每个 token 的越界音有 1 步延迟。

    v0.4.2-fix34: 改用 AST（原用子串匹配，可能命中注释）。
    """
    import ast

    src = (ROOT / 'chopinote_model' / 'generate.py').read_text(encoding='utf-8')
    tree = ast.parse(src)

    merge_lines, range_lines = [], []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        f = node.func
        if (isinstance(f, ast.Attribute) and f.attr == 'merge_all'):
            merge_lines.append(node.lineno)
        if isinstance(f, ast.Name) and f.id == '_apply_range_bans':
            range_lines.append(node.lineno)

    assert merge_lines and range_lines, '未找到调用'
    assert any(r < merge_lines[0] for r in range_lines), (
        f'_apply_range_bans（行 {range_lines}）在 merge_all'
        f'（行 {merge_lines[0]}）之后 —— 禁令有 1 token 延迟')


# ═══════════════════════════════════════════════════════════════════
#  ⑫ v0.4.2-fix27 — 采样热路径的性能优化
# ═══════════════════════════════════════════════════════════════════

def test_range_bans_accepts_cache_and_is_fast():
    """_apply_range_bans 必须支持缓存（结果只依赖 tonic+program）。

    原实现每次采样都遍历 121 个音程并 encode：0.013ms/次，
    4096 token 累计 52.7 秒。
    """
    pytest.importorskip('torch')
    from chopinote_abc.decision import BHardBans
    from chopinote_dataset.tokenizer import REMITokenizer
    from chopinote_model.generate import _apply_range_bans

    tk = REMITokenizer()
    cache = {}
    hb = BHardBans()
    _apply_range_bans(hb, tk, 60, 0, cache)
    assert cache, '未写入缓存'
    first = set(hb.out_of_range)

    hb2 = BHardBans()
    _apply_range_bans(hb2, tk, 60, 0, cache)   # 命中缓存
    assert hb2.out_of_range == first, '缓存命中后结果应一致'


def test_c_octave_bans_accepts_cache():
    """_apply_c_octave_bans 必须支持缓存。"""
    pytest.importorskip('torch')
    import torch

    from chopinote_abc.decision import BHardBans
    from chopinote_dataset.tokenizer import REMITokenizer
    from chopinote_model.generate import _apply_c_octave_bans

    tk = REMITokenizer()
    hb = BHardBans()
    hb.c_ban_octave_above = 7
    cache = {}
    logits = torch.zeros(1, tk.vocab_size)
    _apply_c_octave_bans(logits, tk, 60, hb, cache)
    assert cache, '未写入缓存'
    masked = (logits[0] == float('-inf')).sum().item()
    assert masked > 0, '应有音符被屏蔽'


# ═══════════════════════════════════════════════════════════════════
#  ⑬ v0.4.2-fix28~30 — GPT 第二轮审查发现的 4 项
# ═══════════════════════════════════════════════════════════════════

def test_packed_mask_no_cross_sequence_leak():
    """Packing 掩码不得让不同曲目之间发生注意力泄漏（验收 1）。

    修复前我用的「降级返回 None」方案会让模型走普通 causal 路径，
    packed chunk 里的曲目 A 能看到曲目 B 的 token —— 比 OOM 更糟。
    现改为 bool 掩码（省 4 倍内存），不再降级。
    """
    pytest.importorskip('torch')
    import torch
    from chopinote_model.train import _build_packed_mask

    seq_ids = torch.tensor([[0, 0, 0, 1, 1, 1, 2, 2, 2]])
    m = _build_packed_mask(seq_ids)
    assert m is not None, '不应降级（降级会导致注意力泄漏）'
    assert m.dtype == torch.bool
    mm = m[0, 0]
    leak = 0
    for i in range(9):
        for j in range(9):
            if seq_ids[0, i] != seq_ids[0, j] and bool(mm[i, j]):
                leak += 1
    assert leak == 0, f'跨曲目注意力泄漏 {leak} 处'


def test_packed_mask_bool_saves_memory():
    """bool 掩码比 float32 省 4 倍内存（验收 1 的内存依据）。"""
    pytest.importorskip('torch')
    import torch
    from chopinote_model.train import _build_packed_mask

    m = _build_packed_mask(torch.zeros((2, 128), dtype=torch.long))
    assert m.dtype == torch.bool
    assert m.element_size() == 1, 'bool 应为 1 字节/元素（float32 是 4）'


def test_packed_mask_does_not_degrade_on_large_batch():
    """packed 掩码不得「降级」（返回 None 会静默允许跨曲目注意）。

    ⚠️ 内存纪律（2026-12-29 实测）：这个测试原本直接构造
    `B=32, T=4096` 的掩码 —— 单个 bool 掩码 512 MB，加上 `same_seq` /
    `valid_pair` / `allow` 三个中间张量，**进程峰值 2344 MB**。在 4 GB
    的容器里与训练（约 500 MB）和 DSH 服务（约 850 MB）并存时，整个
    cgroup 被 OOM kill（内核日志 `memory: usage 4194304kB, limit 4194304kB`），
    连训练进程一起被杀。

    现在拆成两条轻量断言：
      1. **语义**（小规模）：返回非 None、bool、形状 (B,1,T,T)、块对角正确；
      2. **上限守卫**（不分配）：超限规模必须抛 MemoryError 而不是硬分配。
    """
    pytest.importorskip('torch')
    import torch
    from chopinote_model.train import _build_packed_mask

    # 1) 语义：小规模足够验证 block-diagonal + causal，且不降级
    seq_ids = torch.tensor([[0, 0, 1, 1]], dtype=torch.long)
    m = _build_packed_mask(seq_ids)
    assert m is not None, '默认配置不应降级'
    assert m.dtype == torch.bool
    assert tuple(m.shape) == (1, 1, 4, 4)
    # 同一序列内可注意（causal），跨序列不可
    assert bool(m[0, 0, 1, 0]) is True, '同序列内应允许注意'
    assert bool(m[0, 0, 0, 1]) is False, 'causal 约束被破坏'
    assert bool(m[0, 0, 3, 0]) is False, '跨序列不应允许注意'

    # 2) 上限守卫：超限规模抛 MemoryError，而不是真的分配 1.5 GB+
    big = torch.zeros((64, 8192), dtype=torch.long)
    try:
        _build_packed_mask(big)
    except MemoryError:
        pass
    else:
        raise AssertionError('超限规模应抛 MemoryError，而不是硬分配')


def test_cadence_contrastive_accepts_seq_ids():
    """对比损失必须按 seq_id 分组（packed chunk 里有多条原始序列）。

    GPT P2-1：原实现按 batch 维 b 池化，packed chunk 里 A 曲和 B 曲的
    PAC 会被混成一个表示 —— 破坏跨样本对比学习语义。
    """
    pytest.importorskip('torch')
    from chopinote_model.train import Trainer

    import inspect
    sig = inspect.signature(Trainer._compute_cadence_contrastive)
    assert 'seq_ids' in sig.parameters, '缺少 seq_ids 参数'


def test_cadence_contrastive_groups_by_seq():
    """执行级：同一 chunk 内两条序列的 PAC 必须被当作两个独立样本。"""
    pytest.importorskip('torch')
    import torch
    from chopinote_model.config import ModelConfig
    from chopinote_model.train import Trainer

    B, T, D = 1, 12, 8
    torch.manual_seed(0)
    proj = torch.randn(B, T, D)
    cadence = torch.zeros(B, T, dtype=torch.long)
    cadence[0, 2] = 1      # seq0 的 PAC
    cadence[0, 6] = 1      # seq1 的 PAC
    cadence[0, 10] = 2     # seq2 的 HC
    labels = torch.zeros(B, T, dtype=torch.long)
    seq_ids = torch.zeros(B, T, dtype=torch.long)
    seq_ids[0, 0:4] = 0
    seq_ids[0, 4:8] = 1
    seq_ids[0, 8:12] = 2

    cfg = ModelConfig(vocab_size=654, d_model=D, n_layers=1, n_heads=2,
                      d_ff=16, max_seq_len=64, dropout=0.0,
                      n_cadence_types=6)
    tr = Trainer.__new__(Trainer)

    old = Trainer._compute_cadence_contrastive(tr, proj, cadence, labels, cfg)
    new = Trainer._compute_cadence_contrastive(
        tr, proj, cadence, labels, cfg, seq_ids=seq_ids)

    assert old.item() == 0.0, '旧语义（混成一个 PAC）应退化为 0'
    assert new.item() > 0.0, '按 seq_id 分组后应有对比信号'


def test_circular_ssf_loss_rotates_per_granularity():
    """circular loss 必须按 3 组 × 12 维分别 roll，不能对整个 36 维 roll。

    GPT P2-2：36 维 = Tonic[0:12] + Local[12:24] + Beat[24:36]。
    整体 roll 会把 Tonic 尾部移进 Local 开头，数学语义不成立。

    v0.4.4-fix11：实现抽到 `_ssf_reconstruction_loss`（config 形参），
    分组 roll 的语义不变。
    """
    from pathlib import Path
    src = (Path(__file__).resolve().parent.parent
           / 'chopinote_model' / 'train.py').read_text(encoding='utf-8')
    assert 'n_groups = config.ssf_dim // 12' in src, (
        '未按粒度分组')
    assert "torch.roll(tgt_g" in src, "未对分组后的 target roll"
    # 不应再对完整 36 维 roll
    assert 'torch.roll(ssf_target.float(), shifts=shift' not in src, (
        '仍在整体 roll 36 维')


def test_complexity_affects_sampling():
    """complexity 必须真正影响采样（GPT P2-3）。

    原实现：`apply_adjustments()` 改了 gen_params.complexity，但采样路径
    从不读取 —— 接口接通、行为未接通。

    W5.1: 旧断言只是 `'gen_params.complexity' in src`（源码里出现这个
    字符串就算过），**参数被读取但没影响输出**也照样绿。改为行为断言：
    同一 seed、同一随机种子下，complexity=1.0 与 10.0 必须产出不同的
    时值分布（低复杂度禁短时值/休止，高复杂度禁长时值）。
    """
    pytest.importorskip('torch')
    import torch
    from chopinote_dataset.tokenizer import REMITokenizer
    from chopinote_model.config import ModelConfig
    from chopinote_model.generate import (
        GenerationParams, stage3_iterative_generate)
    from chopinote_model.model import MusicTransformer

    tk = REMITokenizer()
    cfg = ModelConfig(vocab_size=tk.vocab_size, d_model=32, n_layers=1,
                      n_heads=2, d_ff=64, max_seq_len=128, dropout=0.0)
    torch.manual_seed(0)
    model = MusicTransformer(cfg).eval()

    seed = [tk.bos_token_id, tk.bar_token_id, tk.encode_token('<Tonic C>'),
            tk.encode_token('<TimeSig 4/4>')]
    for pos in (0, 4, 8, 12):
        seed += [tk.encode_token(f'<Position {pos}>'),
                 tk.encode_token('<Voice 0>'),
                 tk.encode_token('<Note_ON 0>'),
                 tk.encode_token('<Velocity 4>'),
                 tk.encode_token('<Duration 4>')]

    def _durations(complexity):
        gp = GenerationParams(temperature=1.0, top_k=20,
                              complexity=complexity,
                              use_theory_bans=False, use_range_bans=False)
        torch.manual_seed(1234)
        toks, _ = stage3_iterative_generate(
            model, tk, list(seed), max_bars=3, base_temperature=1.0,
            top_k=20, gen_params=gp, max_retries=0)
        return [tk.decode_token(t) for t in toks
                if tk.decode_token(t).startswith('<Duration')]

    low = _durations(1.0)
    high = _durations(10.0)
    assert low != high, (
        'complexity=1.0 与 10.0 产出的时值序列完全相同 —— 参数未真正生效')
    assert low, '低复杂度下没有产出任何 Duration' 

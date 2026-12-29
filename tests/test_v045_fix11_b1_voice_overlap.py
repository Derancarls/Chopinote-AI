"""v0.4.5-fix11: B1 同声部重叠硬约束。

## 问题

生成 token 流里，同一 voice 槽会在该声部**仍在发声**时继续出内容
（`<Rest Duration 2>` 覆盖 pos 0-1，pos 1 又冒出 `Note_ON`）。

实测一次生成（lucy_seed_C_major_4bar + cpu-tiny step_2000）：
  * 241 个内容槽里 **152 个（63.1%）** 是跨槽重叠；
  * 训练语料只有 0.5%~7.7%，且那些是**同一槽内的和弦**，不是跨槽起音。

这种重叠 token 流让两个渲染器分道扬镳：
  * fast 渲染器写 `<backup>` 保住各自 offset → `compare_tokens_to_xml` 1.0；
  * music21 渲染器（**交付路径**）把同 voice 事件顺序拼接 → 起音后移、
    小节超容量（实测 bar 5 塞了 5.5 拍）→ fidelity **0.1618 / ok=False**。

## 修复

`BHardBans.voice_occupied()`（chopinote_abc/decision.py）+ 槽入口跳过
（chopinote_model/generate.py）。声部还没奏完，这一格的 Voice 槽就留空
—— 与训练语料一致。

效果：重叠 152 → **0**，交付 MusicXML 保真度 0.1618 → **1.0000 (ok=True)**。
"""

import pytest

torch = pytest.importorskip('torch')

from chopinote_abc.decision import BHardBans


# ═══════════════════════════════════════════════════════════════════
#  1. voice_occupied 逻辑
# ═══════════════════════════════════════════════════════════════════

def test_voice_occupied_false_when_no_duration():
    """尚无累计时值 → 声部未发声，槽可用。"""
    hb = BHardBans()
    assert hb.voice_occupied(0, 0, [0, 0]) is False


def test_voice_occupied_true_when_still_sounding():
    """cum_dur > cur_pos → 该声部仍在响，槽必须跳过。"""
    hb = BHardBans()
    # voice 0 已累计 8 个 position，当前询问 pos 4 → 仍在发声
    assert hb.voice_occupied(0, 4, [8, 0]) is True


def test_voice_occupied_false_at_exact_end():
    """cum_dur == cur_pos → 声部刚好结束，下一格可以出新音。"""
    hb = BHardBans()
    assert hb.voice_occupied(0, 8, [8, 0]) is False


def test_voice_occupied_per_voice_independent():
    """检查的是指定声部自己的累计时值，不受其它声部影响。"""
    hb = BHardBans()
    cum = [8, 2]
    assert hb.voice_occupied(0, 4, cum) is True     # voice0 还在响
    assert hb.voice_occupied(1, 4, cum) is False    # voice1 已结束


def test_voice_occupied_handles_none_and_short_list():
    """cum_dur 为 None / 长度不足时安全返回 False（不抛异常）。"""
    hb = BHardBans()
    assert hb.voice_occupied(0, 4, None) is False
    assert hb.voice_occupied(5, 0, [1, 2]) is False


def test_voice_occupied_zero_duration_is_not_occupied():
    hb = BHardBans()
    assert hb.voice_occupied(0, 0, [0]) is False
    assert hb.voice_occupied(0, 2, [0]) is False


# ═══════════════════════════════════════════════════════════════════
#  2. 生成循环接线（源码回归锁）
# ═══════════════════════════════════════════════════════════════════

def test_generate_calls_voice_occupied_before_sampling():
    """回归锁：仍在发声的声部槽必须在采样前被屏蔽。

    W1.2 起框架不再预插 Voice 槽，小节体由模型采样 —— 声部占位检查从
    「跳过框架槽」变成「把该声部的 Voice token 加进本步禁令」。
    """
    from pathlib import Path

    src = (Path(__file__).resolve().parent.parent / 'chopinote_model' /
           'generate.py').read_text(encoding='utf-8')
    assert 'hard_bans.voice_occupied(' in src, '缺少 B1 同声部重叠检查'
    i = src.index('hard_bans.voice_occupied(')
    tail = src[i:i + 400]
    assert '_bans.add(' in tail, 'voice_occupied 的结论没有进入本步禁令'


def test_voice_occupied_checked_after_ban_fill():
    """必须排在 ban_note_on_if_full 之后、remaining 计算之前。"""
    from pathlib import Path

    src = (Path(__file__).resolve().parent.parent / 'chopinote_model' /
           'generate.py').read_text(encoding='utf-8')
    i_ban = src.index('hard_bans.ban_note_on_if_full(')
    i_occ = src.index('hard_bans.voice_occupied(')
    i_rem = src.index('remaining = bar_capacity - ', i_occ)
    assert i_ban < i_occ < i_rem, 'voice_occupied 位置不对'


def test_decision_module_exposes_rule():
    from pathlib import Path

    src = (Path(__file__).resolve().parent.parent / 'chopinote_abc' /
           'decision.py').read_text(encoding='utf-8')
    assert 'def voice_occupied(' in src


# ═══════════════════════════════════════════════════════════════════
#  3. 端到端：生成结果不得再有跨槽重叠
# ═══════════════════════════════════════════════════════════════════

def _overlapping_slots(tokens, tk):
    """统计「出了内容」且起音时该声部仍在响的槽数。"""
    names = [tk.decode_token(t) for t in tokens]
    pos = 0
    cur = None
    cur_pos = None
    span: dict[int, int] = {}
    content = 0
    overlap = 0
    slot_has = False
    first = False
    slot_was_overlap = False
    for n in names:
        if n == '<Bar>':
            if slot_has:
                content += 1
                if slot_was_overlap:
                    overlap += 1
            span = {}
            pos = 0
            cur = None
            slot_has = False
            slot_was_overlap = False
        elif n.startswith('<Position'):
            if slot_has:
                content += 1
                if slot_was_overlap:
                    overlap += 1
            pos = int(n.split(' ')[1].rstrip('>'))
            slot_has = False
            slot_was_overlap = False
        elif n.startswith('<Voice'):
            if slot_has:
                content += 1
                if slot_was_overlap:
                    overlap += 1
            cur = int(n.split(' ')[1].rstrip('>'))
            cur_pos = pos
            slot_has = False
            first = False
            slot_was_overlap = cur is not None and span.get(cur, -1) > pos
        elif n.startswith('<Note_ON') or n == '<Rest>':
            slot_has = True
        elif n.startswith('<Duration'):
            d = int(n.split(' ')[1].rstrip('>'))
            if slot_has and cur is not None and cur_pos is not None and not first:
                first = True
                span[cur] = max(span.get(cur, 0), cur_pos + d)
    if slot_has:
        content += 1
        if slot_was_overlap:
            overlap += 1
    return content, overlap


def test_generation_has_no_cross_slot_overlap():
    """真实生成：跨槽重叠必须为 0，且交付 XML 保真度 = 1.0。"""
    from chopinote_abc.scoring import compare_tokens_to_xml
    from chopinote_cli.main import save_to_musicxml
    from chopinote_dataset.tokenizer import REMITokenizer
    from chopinote_model.config import ModelConfig
    from chopinote_model.generate import stage3_iterative_generate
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

    tokens, _ = stage3_iterative_generate(
        model, tk, seed, max_bars=2, form='free', max_retries=0,
        base_temperature=1.0, top_k=5)

    content, overlap = _overlapping_slots(tokens, tk)
    assert overlap == 0, (
        f'仍有 {overlap}/{content} 个槽跨槽重叠（B1 Rule 4 未生效）')

    import tempfile
    import os
    with tempfile.TemporaryDirectory() as td:
        xml = os.path.join(td, 'g.musicxml')
        save_to_musicxml(tokens, tk, xml, tokens.count(tk.bar_token_id),
                         save_tokens=False, export_midi=False, fast_path=True)
        r = compare_tokens_to_xml(tokens, tk, xml, seed_bar_count=0)
    assert r['fidelity'] == 1.0, f"交付保真度 {r['fidelity']}"
    assert r['content_match'] == 1.0


# ═══════════════════════════════════════════════════════════════════
#  4. 语料一致性：训练数据本来就几乎没有跨槽重叠
# ═══════════════════════════════════════════════════════════════════

def test_overlap_helper_flags_known_bad_sequence():
    """自检：helper 本身能识别出重叠（避免总是返回 0 的假通过）。"""
    from chopinote_dataset.tokenizer import REMITokenizer

    tk = REMITokenizer()
    bad = [tk.bos_token_id,
           tk.bar_token_id, tk.encode_token('<Tonic C>'),
           tk.encode_token('<TimeSig 4/4>'),
           tk.encode_token('<Position 0>'), tk.encode_token('<Voice 0>'),
           tk.encode_token('<Rest>'), tk.encode_token('<Duration 2>'),
           # pos 1 又冒出一个音 —— 而 rest 还没走完
           tk.encode_token('<Position 1>'), tk.encode_token('<Voice 0>'),
           tk.encode_token('<Note_ON 0>'), tk.encode_token('<Velocity 4>'),
           tk.encode_token('<Duration 1>'),
           tk.eos_token_id]
    content, overlap = _overlapping_slots(bad, tk)
    assert overlap == 1, f'helper 应识别出 1 个重叠槽，得到 {overlap}'
    assert content == 2


def test_overlap_helper_accepts_clean_bar():
    """干净小节（无重叠）应报 0。"""
    from chopinote_dataset.tokenizer import REMITokenizer

    tk = REMITokenizer()
    good = [tk.bos_token_id,
            tk.bar_token_id, tk.encode_token('<Tonic C>'),
            tk.encode_token('<TimeSig 4/4>'),
            tk.encode_token('<Position 0>'), tk.encode_token('<Voice 0>'),
            tk.encode_token('<Note_ON 0>'), tk.encode_token('<Velocity 4>'),
            tk.encode_token('<Duration 8>'),
            # Voice 0 还在响，pos 4 处出现 voice 0 的槽是空的（无内容）
            tk.encode_token('<Position 4>'), tk.encode_token('<Voice 0>'),
            tk.eos_token_id]
    content, overlap = _overlapping_slots(good, tk)
    assert overlap == 0, f'干净小节被误报 overlap={overlap}'
    assert content == 1

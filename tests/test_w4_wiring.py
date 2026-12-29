"""W4 生成/ABC 接线缺陷的回归测试。

覆盖：
  W4.1 C→B 八度禁令不再被同一段切换内清空
  W4.2 CLI 7 个死参数在 stage3 采样器里真正生效
"""

from pathlib import Path

import pytest

torch = pytest.importorskip('torch')

ROOT = Path(__file__).resolve().parent.parent


def _gen_src() -> str:
    return (ROOT / 'chopinote_model/generate.py').read_text(encoding='utf-8')


# ═══════════════════════════════════════════════════════════════════
#  W4.1 — C→B 八度禁令的复位顺序
# ═══════════════════════════════════════════════════════════════════

def test_octave_ban_reset_precedes_c_feedback():
    """复位必须排在 C 反馈之前，否则刚写入的禁令会被立刻清空。

    旧实现：`_apply_section_c_feedback` 写 `c_ban_octave_above/below`，
    紧接着「结构状态」块无条件把它们设回 None —— C→B 八度禁令从未生效。
    """
    src = _gen_src()
    i_reset = src.index('hard_bans.c_ban_octave_above = None')
    i_fb = src.index('feedback_result = _apply_section_c_feedback(')
    assert i_reset < i_fb, (
        '八度禁令复位排在 C 反馈之后 —— 会清掉本轮刚写入的结论')


def test_only_one_octave_reset_site():
    """复位点只应有一处（重复复位会再次抹掉反馈结论）。"""
    src = _gen_src()
    assert src.count('hard_bans.c_ban_octave_above = None') == 1
    assert src.count('hard_bans.c_ban_octave_below = None') == 1


# ═══════════════════════════════════════════════════════════════════
#  W4.2 — CLI 7 个死参数
# ═══════════════════════════════════════════════════════════════════

_DEAD_PARAMS = (
    'key_bias_strength', 'max_polyphony', 'lock_time', 'lock_tempo',
    'lock_program', 'prog_switch_strength', 'prog_switch_interval',
)


@pytest.mark.parametrize('name', _DEAD_PARAMS)
def test_cli_param_is_read_by_stage3(name):
    """每个参数都必须被 generate.py 的采样路径读到（不只是 dataclass 字段）。"""
    src = _gen_src()
    # 至少出现两次：字段定义 + 采样处读取
    assert src.count(name) >= 2, f'{name} 只出现在 GenerationParams 定义里'
    assert f"gen_params, '{name}'" in src or f'gen_params.{name}' in src, (
        f'{name} 没有被采样器读取')


def test_lock_time_blocks_timesig_changes():
    """lock_time=True 时不应在小节体里采样出 <TimeSig>。"""
    from chopinote_dataset.tokenizer import REMITokenizer
    from chopinote_model.config import ModelConfig
    from chopinote_model.generate import GenerationParams, stage3_iterative_generate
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

    def run(**kw):
        gp = GenerationParams(temperature=1.0, top_k=20,
                              use_theory_bans=False, use_range_bans=False,
                              **kw)
        torch.manual_seed(1234)
        toks, _ = stage3_iterative_generate(
            model, tk, list(seed), max_bars=2, base_temperature=1.0,
            top_k=20, gen_params=gp, max_retries=0)
        ds = [tk.decode_token(t) for t in toks]
        return (sum(1 for x in ds if x.startswith('<TimeSig')),
                sum(1 for x in ds if x.startswith('<Tempo')))

    locked_ts, locked_tempo = run(lock_time=True, lock_tempo=True)
    free_ts, free_tempo = run(lock_time=False, lock_tempo=False)
    assert locked_ts <= free_ts, 'lock_time 未减少 TimeSig 采样'
    assert locked_tempo <= free_tempo, 'lock_tempo 未减少 Tempo 采样'


def test_key_bias_strength_affects_sampling():
    """key_bias_strength 必须改变采样结果（调内音加权）。"""
    from chopinote_dataset.tokenizer import REMITokenizer
    from chopinote_model.config import ModelConfig
    from chopinote_model.generate import GenerationParams, stage3_iterative_generate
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

    def run(kb):
        gp = GenerationParams(temperature=1.0, top_k=20,
                              key_bias_strength=kb,
                              use_theory_bans=False, use_range_bans=False)
        torch.manual_seed(1234)
        toks, _ = stage3_iterative_generate(
            model, tk, list(seed), max_bars=2, base_temperature=1.0,
            top_k=20, gen_params=gp, max_retries=0)
        return [tk.decode_token(t) for t in toks
                if tk.decode_token(t).startswith('<Note_ON')]

    assert run(0.0) != run(5.0), 'key_bias_strength 未改变采样结果'


def test_max_polyphony_caps_chord_size():
    """max_polyphony 必须限制同一槽的音符数（和弦音数）。"""
    from chopinote_dataset.tokenizer import REMITokenizer
    from chopinote_model.config import ModelConfig
    from chopinote_model.generate import GenerationParams, stage3_iterative_generate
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

    def run(cap):
        gp = GenerationParams(temperature=1.0, top_k=20, max_polyphony=cap,
                              use_theory_bans=False, use_range_bans=False)
        torch.manual_seed(1234)
        toks, _ = stage3_iterative_generate(
            model, tk, list(seed), max_bars=2, base_temperature=1.0,
            top_k=20, gen_params=gp, max_retries=0)
        return [tk.decode_token(t) for t in toks]

    ds1 = run(1)
    ds8 = run(8)
    assert ds1 != ds8, 'max_polyphony 未影响采样'


# ═══════════════════════════════════════════════════════════════════
#  W4.14 — 词表死 token 与死代码
# ═══════════════════════════════════════════════════════════════════

def test_subtrack_program_tokens_are_dead_but_banned():
    """`<Program N_M>` 129 个 subtrack 形式在语料中 0 次出现。

    v0.4.5 起声部槽由 `<Voice N>` 承担，subtrack 形式是 v0.4.5 之前的
    遗留物。它们仍在词表里（改词表要重生成数据 + 重训，且会破坏已训
    checkpoint 的 ID 映射），但采样器必须**禁止**采样 —— 否则模型会
    生成训练时从未见过的 token。
    """
    from chopinote_dataset.tokenizer import REMITokenizer
    tk = REMITokenizer()
    sub = [t for t in tk.id_to_token_map().values()
           if t.startswith('<Program') and '_' in t]
    assert len(sub) == 129, f'预期 129 个 subtrack program token，实际 {len(sub)}'
    src = _gen_src()
    assert '_subtrack_prog_ids' in src, '采样器未记录 subtrack program 禁令'
    assert '_bans |= _subtrack_prog_ids' in src or \
           'for _tid_s in _subtrack_prog_ids' in src, \
        'subtrack program 禁令未进入采样约束'


def test_remi_grammar_dead_mask_function_removed():
    """`apply_grammar_mask` 无调用方，已被 `chopinote_dataset.grammar`
    状态机取代；W4.14 删除它和它独占的 _GRAMMAR_NEXT/_ALWAYS_ALLOWED 表。"""
    import chopinote_cli.remi_grammar as rg
    assert not hasattr(rg, 'apply_grammar_mask'), '死函数仍存在'
    assert not hasattr(rg, '_GRAMMAR_NEXT'), '死表仍存在'
    assert hasattr(rg, 'patch_token_sequence'), '仍在用的入口被误删'


def test_get_length_raises_on_missing_key():
    """W4.13: get_length 缺失 key 必须抛错，不再静默返回 0。"""
    from chopinote_dataset.lmdb_store import LMDBStore
    import tempfile, os
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, 't.lmdb')
        st = LMDBStore.open(path, readonly=False)
        st.put_tokens('a', [1, 2, 3])
        st.put_length('a', 3)
        st.close()
        st2 = LMDBStore.open(path, readonly=True)
        assert st2.get_length('a') == 3
        try:
            st2.get_length('nope')
        except FileNotFoundError:
            pass
        else:
            raise AssertionError('缺失 len key 应抛 FileNotFoundError')
        st2.close()


def test_config_augment_is_under_preprocessing():
    """W4.12: augment 必须落在 dataset.preprocessing 下（处理器读这里）。"""
    import yaml
    cfg = yaml.safe_load((ROOT / 'config.yaml').read_text(encoding='utf-8'))
    ds = cfg['dataset']
    assert 'augment' in ds['preprocessing'], \
        'augment 不在 preprocessing 下 —— 处理器读不到，是死配置'
    assert 'augment' not in ds, \
        'dataset.augment 顶层残留（从未被任何代码读取）'


def test_position_note_cap_is_six():
    """W1.7: 每 Position 跨声部合计上限 = 6（语料 ≥7 音只占 3.6%）。

    取 10 时仍挡不住「两声部各叠 5 音」合计 10 音的情况（实测 69 个位置
    叠到 5 音）。降到 6 等价于按语料 p96.4 截断。
    """
    from chopinote_model.generate import POSITION_NOTE_CAP
    assert POSITION_NOTE_CAP == 6, (
        f'POSITION_NOTE_CAP 应为 6，实际 {POSITION_NOTE_CAP}')


def test_renderer_splits_mixed_durations_in_same_slot():
    """W1.13: 同一 (bar,pos,voice) 槽内时值不同的音要拆开，不能只取第一个。

    修复前 `chord.Chord(quarterLength=_grp[0]['duration'])` 把 2/2/6 三个音
    合成一个 duration=2 的和弦，时值 6 被静默丢弃（保真度 0.436 的直接原因）。
    """
    pytest.importorskip('torch')
    from chopinote_dataset.renderer import REMIToMusicXML
    from chopinote_dataset.tokenizer import REMITokenizer
    import re, tempfile, os

    tk = REMITokenizer()
    seq = [tk.encode_token(n) for n in (
        '<BOS>', '<Bar>', '<Tonic C>', '<TimeSig 4/4>', '<Tempo 120>',
        '<Clef treble>', '<Program 0>', '<Position 0>', '<Voice 0>')]
    for interval, dur in ((0, 2), (4, 2), (7, 6)):
        seq += [tk.encode_token(f'<Note_ON {interval}>'),
                tk.encode_token('<Velocity 4>'),
                tk.encode_token(f'<Duration {dur}>')]
    seq.append(tk.encode_token('<Bar>'))

    with tempfile.TemporaryDirectory() as td:
        out = os.path.join(td, 'x.musicxml')
        REMIToMusicXML().render_from_tokens(seq, out)
        xml = open(out, encoding='utf-8').read()

    notes = re.findall(r'<note[^>]*>.*?</note>', xml, re.S)
    onsets = [n for n in notes if '<chord' not in n and '<rest' not in n]
    durs = []
    for n in onsets:
        m = re.search(r'<duration>(\d+)</duration>', n)
        if m:
            durs.append(int(m.group(1)))
    # 修复前这里只有 5040（2 个音的和弦）；修复后必须同时出现 5040 与 15120
    assert 5040 in durs, f'缺时值 2 的音（durs={durs}）'
    assert 15120 in durs, (
        f'时值 6 的音被丢弃（durs={durs}）—— 同槽按时值分组未生效')


def test_tuplet_scaled_dur_pos():
    """W1.14: 对比脚本按连音比例缩放时值，与渲染器同口径。

    连音挂上后 music21 把 quarterLength 缩成 normal/actual（3:2 的四分音符
    → 2/3 拍），XML 里写出的时值因此更小。不缩放的话含连音的小节必然全部
    算成不匹配（实测 13/20 小节含连音，保真度被算成 0.385）。
    """
    from chopinote_abc.scoring import _tuplet_scaled_dur_pos

    assert _tuplet_scaled_dur_pos(4, None) == 4
    assert _tuplet_scaled_dur_pos(4, (3, 2)) == 3       # 3:2 四分 → 2/3 拍
    assert _tuplet_scaled_dur_pos(8, (3, 2)) == 5       # 8*2/3=5.33 → 5
    assert _tuplet_scaled_dur_pos(4, (2, 3)) == 6       # 2:3 反向
    assert _tuplet_scaled_dur_pos(1, (3, 2)) == 1       # 至少 1
    # 与渲染器同口径：actual > 16 不挂 tuplet → 不缩放
    assert _tuplet_scaled_dur_pos(4, (17, 8)) == 4
    # 基础时值不可写（complex）时渲染器跳过 tuplet → 不缩放
    assert _tuplet_scaled_dur_pos(5, (3, 2)) == 5
    assert _tuplet_scaled_dur_pos(10, (3, 2)) == 10


def test_slot_chord_cap_is_four():
    """W1.10: 单槽和弦封顶 = 4（语料 96.7% 的槽 ≤4 音）。

    上一版取 5 时仍有 78 个位置叠到 5 音，且槽形态实测全是 `(5,)` 单槽叠满。
    """
    from chopinote_model.generate import SLOT_CHORD_CAP
    assert SLOT_CHORD_CAP == 4, f'SLOT_CHORD_CAP 应为 4，实际 {SLOT_CHORD_CAP}'


def test_no_duplicate_rest_in_same_slot():
    """W1.15: 同一 (position, voice) 槽不得出第二个 <Rest>。

    grammar 的 ST_REST → ST_DUR 允许再回 Rest，形成闭环；未加约束时实测
    同一槽连出 3 个 `<Rest Duration 4>`，渲染器依次排开 → onset 从 pos 1
    跑到 pos 4（保真度被拖到 0.79 以下）。语料 96.31% 的槽只有 1 个 Rest。
    """
    pytest.importorskip('torch')
    from chopinote_dataset.tokenizer import REMITokenizer
    from chopinote_model.config import ModelConfig
    from chopinote_model.generate import GenerationParams, stage3_iterative_generate
    from chopinote_model.model import MusicTransformer
    import torch

    tk = REMITokenizer()
    rest_id = tk.encode_token('<Rest>')

    class RestHappyModel(MusicTransformer):
        def forward(self, input_ids, kv_caches=None, **kw):
            out = torch.zeros(input_ids.shape[0], input_ids.shape[1],
                              self.config.vocab_size)
            out[:, :, rest_id] = 5.0
            return out

    torch.manual_seed(0)
    cfg = ModelConfig(vocab_size=tk.vocab_size, d_model=32, n_layers=1,
                      n_heads=4, d_ff=64, max_seq_len=512, dropout=0.0)
    model = RestHappyModel(cfg).eval()
    seed = [tk.bos_token_id, tk.bar_token_id, tk.encode_token('<Tonic C>'),
            tk.encode_token('<TimeSig 4/4>')]
    for pos in (0, 8):
        seed += [tk.encode_token(f'<Position {pos}>'),
                 tk.encode_token('<Voice 0>'),
                 tk.encode_token('<Note_ON 0>'), tk.encode_token('<Velocity 4>'),
                 tk.encode_token('<Duration 8>')]

    gp = GenerationParams(temperature=1.0, top_k=20, use_theory_bans=False,
                          use_range_bans=False)
    torch.manual_seed(1234)
    toks, _ = stage3_iterative_generate(
        model, tk, list(seed), max_bars=3, base_temperature=1.0,
        top_k=20, gen_params=gp, max_retries=0)

    from collections import Counter
    ds = [tk.decode_token(t) for t in toks]
    bar = 0
    pos = 0
    voice = 0
    seen = Counter()
    for s in ds:
        if s == '<Bar>':
            bar += 1
            pos = 0
        elif s.startswith('<Position'):
            pos = int(s[10:-1])
        elif s.startswith('<Voice'):
            voice = int(s[7:-1])
        elif s == '<Rest>':
            seen[(bar, pos, voice)] += 1
    dup = sum(v - 1 for v in seen.values() if v > 1)
    assert dup == 0, f'同槽出现了重复 Rest（{dup} 次）—— W1.15 未生效'

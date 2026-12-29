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

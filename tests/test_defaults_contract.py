"""默认值契约测试 —— 一处声明，任何默认值变更都会在 CI 显式失败。

背景：v0.4.2 把 grid_size 16→32、vocab 574→606、DurSat 17→33，但同一个
默认值有 5 套独立事实源（tokenizer / converter / fast_converter / renderer /
config.yaml / ModelConfig），全靠人工同步。结果是 CI 连红两次（aef804b、
8013e18），修了两轮断言才跟上，还留下一个静默断裂点：
`dataset._compute_dur_sat_ids` 用 `REMITokenizer().grid_size`，而
`model._build_dur_sat_ids` 用 `ModelConfig.dur_sat_buckets - 1`，两者只是
碰巧相等，没有任何约束。

这个文件把这些默认值收敛成**单一真值表**。改任何一个默认值时，只改下面
GRID/VELOCITY/VOCAB 三个常量 + 实现，CI 会精确指出还有哪几处没跟上。

刻意放在 contracts 层：只依赖 tokenizer 与 config 的纯 Python 部分，不需要
torch / music21，与 tests/test_contracts.py 同属一个轻量 job。
"""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent

# ═══════════════════════════════════════════════════════════════════
#  单一真值表 —— 默认值变更时只改这三个数字
# ═══════════════════════════════════════════════════════════════════
GRID = 32        # grid_size: Position/Duration 词表上界（不是小节容量）
VELOCITY = 8     # velocity_levels
VOCAB = 606      # 由 GRID 与 VELOCITY 唯一确定


def test_tokenizer_defaults():
    from chopinote_dataset.tokenizer import REMITokenizer
    tk = REMITokenizer()
    assert tk.grid_size == GRID
    assert tk.velocity_levels == VELOCITY
    assert tk.vocab_size == VOCAB


def test_converter_defaults_all_match():
    """四个 converter 的默认 grid_size 必须一致。

    这条防的是 process_midi_file_fast 那类事故：它曾默认 grid_size=16 而
    唯一生产调用方不传参，导致 MIDI 语料按 grid-16 生成，ID 在 grid-32
    词表里含义全错（<Duration 1>=326 会被读成 <Note_ON 53>），而
    train.py 的 `max_id < vocab_size` 断言因为 573 < 606 照样通过。
    """
    from chopinote_dataset.converter import (
        MIDIToREMI, MusicXMLToREMI, PDMXToREMI)
    from chopinote_dataset.fast_converter import (
        FastMIDIToREMI, process_midi_file_fast)

    for cls in (MusicXMLToREMI, PDMXToREMI, MIDIToREMI, FastMIDIToREMI):
        assert cls().grid_size == GRID, f'{cls.__name__} 默认 grid_size 偏离'

    # 模块级函数没有 __init__，直接读签名默认值
    import inspect

    sig = inspect.signature(process_midi_file_fast)
    assert sig.parameters['grid_size'].default == GRID, (
        'process_midi_file_fast 默认 grid_size 偏离——'
        'scripts/preprocess/run_fast_preprocess.py 调用时不传该参数')


def test_renderer_default():
    from chopinote_dataset.renderer import REMIToMusicXML

    assert REMIToMusicXML().grid_size == GRID


def test_model_config_defaults():
    # chopinote_model/__init__ pulls torch, so this runs in the `full` job.
    pytest.importorskip('torch')
    from chopinote_model.config import ModelConfig

    cfg = ModelConfig()
    assert cfg.vocab_size == VOCAB
    assert cfg.dur_sat_buckets == GRID + 1, (
        'dur_sat_buckets 必须是 grid_size + 1（桶是累计时值 clamp 到 '
        'grid_size，需要 0..grid_size 个取值）')


def test_dur_sat_bucket_ceiling_is_single_sourced():
    """dataset 与 model 的 dur_sat 上界必须来自同一处。

    历史：dataset 用 REMITokenizer().grid_size，model 用
    ModelConfig.dur_sat_buckets - 1。两者只是碰巧相等；一旦 grid 变化或
    加载旧 checkpoint（17 桶），会静默越界或错位。
    """
    pytest.importorskip('torch')
    from chopinote_dataset.tokenizer import REMITokenizer
    from chopinote_model.config import ModelConfig

    assert ModelConfig().dur_sat_buckets - 1 == REMITokenizer().grid_size


def test_bar_capacity_is_per_instance_not_static():
    """bar_capacity 必须跟随实例的 grid_size。

    曾经是 @staticmethod 且 grid_size 默认 32，于是
    REMITokenizer(grid_size=16).bar_capacity('6/4') 返回 24，而该实例
    根本没有 <Position 16>。
    """
    from chopinote_dataset.tokenizer import REMITokenizer

    big = REMITokenizer(grid_size=32)
    small = REMITokenizer(grid_size=16)
    assert big.bar_capacity('6/4') == 24
    assert small.bar_capacity('6/4') == 16, '容量必须被自身词表上界钳住'


@pytest.mark.parametrize('sig,expected', [
    ('4/4', 16), ('3/4', 12), ('2/4', 8), ('6/8', 12),
    ('5/4', 20), ('6/4', 24), ('3/2', 24), ('4/2', 32),
    ('12/8', 24), ('9/8', 18), ('7/8', 14), ('3/8', 6),
])
def test_bar_capacity_table(sig, expected):
    from chopinote_dataset.tokenizer import REMITokenizer

    assert REMITokenizer(grid_size=GRID).bar_capacity(sig) == expected


def test_config_yaml_matches_tokenizer_defaults():
    """config.yaml 的 grid_size 必须与代码默认值一致。"""
    yaml = pytest.importorskip('yaml')
    cfg = yaml.safe_load((ROOT / 'config.yaml').read_text(encoding='utf-8'))
    remi = cfg['dataset']['preprocessing']['remi']
    assert remi['grid_size'] == GRID
    assert remi['velocity_levels'] == VELOCITY


def test_harmony_color_reserved_interface_is_inert_by_default():
    """和声色彩空间是预留接口，默认必须完全不生效。

    colorharmony.cn 的理论把和弦映射到三维色彩空间（张力/温度/方向），
    将来会作为 SSF 之上的高层和声表示接入。当前只预留结构：
    harmony_color_dim=0 时必须不创建任何模块、不增加参数量，否则旧
    checkpoint 会因 state_dict 多键而加载失败。
    """
    pytest.importorskip('torch')
    from chopinote_model.config import ModelConfig
    from chopinote_model.model import MusicTransformer

    small = dict(vocab_size=606, d_model=64, n_layers=1, n_heads=4,
                 d_ff=128, max_seq_len=64, dropout=0.0)

    # 默认：不创建模块
    base = MusicTransformer(ModelConfig(**small))
    assert not hasattr(base, 'harmony_color_proj')

    # 显式启用：创建模块，参数量恰好增加 dim * d_model
    on = MusicTransformer(ModelConfig(
        **small, use_harmony_color=True, harmony_color_dim=3))
    assert hasattr(on, 'harmony_color_proj')
    delta = (sum(p.numel() for p in on.parameters())
             - sum(p.numel() for p in base.parameters()))
    assert delta == 3 * 64, f'参数量增量应为 3*d_model=192，实际 {delta}'


def test_harmony_color_forward_accepts_and_ignores_absent_input():
    """启用时传或不传 harmony_color 都不能崩（容错，便于渐进接入）。"""
    pytest.importorskip('torch')
    import torch
    from chopinote_model.config import ModelConfig
    from chopinote_model.model import MusicTransformer

    cfg = ModelConfig(vocab_size=606, d_model=64, n_layers=1, n_heads=4,
                      d_ff=128, max_seq_len=64, dropout=0.0,
                      use_harmony_color=True, harmony_color_dim=3)
    model = MusicTransformer(cfg)
    ids = torch.randint(0, 606, (2, 16))

    assert model(ids).shape == (2, 16, 606)
    assert model(ids, harmony_color=torch.rand(2, 16, 3)).shape == (2, 16, 606)


def test_no_hardcoded_grid_16_in_production_paths():
    """生产路径里不得残留 grid-16 时代的硬编码默认值。

    只扫已知的高危入口，不做全仓 grep（避免误报历史注释与测试夹具）。
    """
    offenders = []
    targets = {
        'chopinote_dataset/fast_converter.py': r'def process_midi_file_fast\(',
        'scripts/generate/roundtrip_test.py': r'grid_size: int = 16',
        'scripts/generate/validate_generation.py': r'grid_size: int = 16',
    }
    for rel, pat in targets.items():
        src = (ROOT / rel).read_text(encoding='utf-8')
        if pat.startswith('def process_midi_file_fast'):
            # 该函数签名跨两行，检查参数默认值
            m = re.search(r'def process_midi_file_fast\([^)]*\)', src, re.S)
            if m and re.search(r'grid_size:\s*int\s*=\s*16\b', m.group(0)):
                offenders.append(rel)
        elif re.search(pat, src):
            offenders.append(rel)
    assert not offenders, f'仍残留 grid_size=16 默认值: {offenders}'

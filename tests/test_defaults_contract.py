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
VOCAB = 654      # 由 GRID / VELOCITY / MAX_VOICE_SLOTS 唯一确定


def test_tokenizer_defaults():
    from chopinote_dataset.tokenizer import REMITokenizer
    tk = REMITokenizer()
    assert tk.grid_size == GRID
    assert tk.velocity_levels == VELOCITY
    assert tk.vocab_size == VOCAB


def _ast_default_grid_size(path: Path, *names: str) -> dict[str, int | None]:
    """用 AST 静态读取类/函数的 grid_size 默认值，不导入模块。

    为什么不直接 import：`converter.py` 在模块顶层 `from music21 import ...`，
    而 contracts job 只装 pytest/pyyaml（本文件的设计前提就是「不需要
    torch / music21」）。曾经这里用真实导入，导致 contracts job 从 v0.4.2-fix6
    起连续三次 CI 红（e3b5047 / 0ad9c8d / e722853），全败在
    `ModuleNotFoundError: No module named 'music21'`。

    AST 静态解析既保持了「默认值一旦漂移就失败」的守卫作用，又不需要
    music21。运行时行为的覆盖由 full job（装齐依赖）负责。
    """
    import ast

    tree = ast.parse(path.read_text(encoding='utf-8'))
    # 先收集所有类的 __init__ 默认值（含基类 _BaseREMI），
    # 再解析类继承链——grid_size 常常定义在基类而非子类上。
    init_defaults: dict[str, int | None] = {}
    bases: dict[str, str] = {}
    found: dict[str, int | None] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            for base in node.bases:
                if isinstance(base, ast.Name):
                    bases[node.name] = base.id
            for sub in node.body:
                if (isinstance(sub, ast.FunctionDef)
                        and sub.name == '__init__'):
                    init_defaults[node.name] = _kw_default(sub, 'grid_size')
        elif isinstance(node, ast.FunctionDef) and node.name in names:
            found[node.name] = _kw_default(node, 'grid_size')

    for name in names:
        if name in found:
            continue
        # 沿继承链向上找 __init__ 的 grid_size 默认值
        cur = name
        seen = set()
        while cur and cur not in seen:
            seen.add(cur)
            if cur in init_defaults:
                found[name] = init_defaults[cur]
                break
            cur = bases.get(cur)
        else:
            found.setdefault(name, None)
    return found


def _kw_default(func: 'ast.FunctionDef', name: str) -> int | None:
    """取函数某关键字参数的常量默认值；不是裸常量则返回 None。"""
    import ast

    args = func.args
    pos = list(args.args)
    defaults = list(args.defaults)
    offset = len(pos) - len(defaults)
    for i, arg in enumerate(pos):
        if arg.arg == name and i >= offset:
            d = defaults[i - offset]
            return d.value if isinstance(d, ast.Constant) else None
    return None


def test_converter_defaults_all_match():
    """四个 converter 的默认 grid_size 必须一致。

    这条防的是 process_midi_file_fast 那类事故：它曾默认 grid_size=16 而
    唯一生产调用方不传参，导致 MIDI 语料按 grid-16 生成，ID 在 grid-32
    词表里含义全错（<Duration 1>=326 会被读成 <Note_ON 53>），而
    train.py 的 `max_id < vocab_size` 断言因为 573 < 606 照样通过。
    """
    conv = _ast_default_grid_size(
        ROOT / 'chopinote_dataset' / 'converter.py',
        'MusicXMLToREMI', 'PDMXToREMI', 'MIDIToREMI')
    fast = _ast_default_grid_size(
        ROOT / 'chopinote_dataset' / 'fast_converter.py',
        'FastMIDIToREMI', 'process_midi_file_fast')

    found = {**conv, **fast}
    expected = {'MusicXMLToREMI', 'PDMXToREMI', 'MIDIToREMI',
                'FastMIDIToREMI', 'process_midi_file_fast'}
    missing = expected - set(found)
    assert not missing, f'AST 未找到这些默认值: {missing}'

    for name, value in found.items():
        assert value == GRID, (
            f'{name} 默认 grid_size={value}，应为 {GRID}')

    assert found['process_midi_file_fast'] == GRID, (
        'process_midi_file_fast 默认 grid_size 偏离——'
        'scripts/preprocess/run_fast_preprocess.py 调用时不传该参数')


def test_renderer_default():
    """renderer 的默认 grid_size 同样用 AST 读取（它 import music21）。"""
    found = _ast_default_grid_size(
        ROOT / 'chopinote_dataset' / 'renderer.py', 'REMIToMusicXML')
    assert found.get('REMIToMusicXML') == GRID, (
        f"REMIToMusicXML 默认 grid_size={found.get('REMIToMusicXML')}，"
        f'应为 {GRID}')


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

    small = dict(vocab_size=654, d_model=64, n_layers=1, n_heads=4,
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

    cfg = ModelConfig(vocab_size=654, d_model=64, n_layers=1, n_heads=4,
                      d_ff=128, max_seq_len=64, dropout=0.0,
                      use_harmony_color=True, harmony_color_dim=3)
    model = MusicTransformer(cfg)
    ids = torch.randint(0, 654, (2, 16))

    assert model(ids).shape == (2, 16, 654)
    assert model(ids, harmony_color=torch.rand(2, 16, 3)).shape == (2, 16, 654)


def test_no_hardcoded_grid_16_in_production_paths():
    """生产路径里不得残留 grid-16 时代的硬编码默认值。

    W5.1: 旧实现是对源码做 `re.search(r'grid_size: int = 16')` —— 只能
    证明「这行文字不在」，无法排除「换个写法（多行签名、关键字参数、
    别名函数）就漏掉」。改为读**实际函数签名**的默认值（AST 取默认
    表达式，仍不导入模块，保住 contracts job 的轻量前提）。
    """
    import ast

    targets = {
        'chopinote_dataset/fast_converter.py': ['process_midi_file_fast',
                                                'FastMIDIToREMI'],
        'scripts/generate/roundtrip_test.py': ['roundtrip_test'],
        'scripts/generate/validate_generation.py': ['validate_generation'],
    }
    offenders = []
    for rel, names in targets.items():
        path = ROOT / rel
        if not path.exists():
            continue
        tree = ast.parse(path.read_text(encoding='utf-8'))
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef,
                                     ast.ClassDef)):
                continue
            if node.name not in names:
                continue
            for sub in ast.walk(node):
                if not isinstance(sub, (ast.FunctionDef,
                                        ast.AsyncFunctionDef)):
                    continue
                args = sub.args
                defaults = list(args.defaults)
                positional = args.args[-len(defaults):] if defaults else []
                for a, d in zip(positional, defaults):
                    if a.arg == 'grid_size' and isinstance(d, ast.Constant) \
                            and d.value == 16:
                        offenders.append(f'{rel}:{sub.name}:grid_size=16')
    assert not offenders, f'仍残留 grid_size=16 默认值: {offenders}'


# ═══════════════════════════════════════════════════════════════════
#  contracts job 的轻量性契约（防 CI 再次因缺 music21 变红）
# ═══════════════════════════════════════════════════════════════════
#
# 历史事故：v0.4.2-fix6 给 contracts job 加了本文件，但本文件导入
# chopinote_dataset.converter，而该模块顶层 `from music21 import ...`。
# contracts job 只装 pytest/pyyaml（设计上不装 torch/music21），于是
# e3b5047 / 0ad9c8d / e722853 连续三次 CI 红，全部死在
# `ModuleNotFoundError: No module named 'music21'`，而 full job 是绿的，
# 很容易被误认为「只是网络抖动」。
#
# 下面两条把「contracts 层必须零重依赖」变成可执行断言。

_HEAVY_TOP_LEVEL_IMPORTS = ('music21', 'torch', 'numpy', 'lmdb', 'yaml')


def test_tokenizer_importable_without_heavy_deps():
    """`from chopinote_dataset.tokenizer import REMITokenizer` 不得拉起重依赖。

    包 `__init__.py` 曾直接 `from .converter import ...`，导致只要导入包里
    任何模块就会连带拉起 music21。现改为 PEP 562 惰性导入。
    """
    import subprocess
    import sys

    code = (
        'import sys\n'
        'from chopinote_dataset.tokenizer import REMITokenizer\n'
        'tk = REMITokenizer()\n'
        'heavy = [m for m in '
        f'{list(_HEAVY_TOP_LEVEL_IMPORTS)!r} '
        'if m in sys.modules]\n'
        'print("HEAVY:", heavy)\n'
    )
    proc = subprocess.run([sys.executable, '-c', code],
                          capture_output=True, text=True, timeout=120,
                          cwd=str(ROOT),
                          env={**__import__('os').environ, 'PYTHONPATH': str(ROOT)})
    assert proc.returncode == 0, (
        f'无重依赖时导入 tokenizer 失败:\n{proc.stderr[-1500:]}')
    # yaml 是 contracts job 明确安装的，不算违规
    line = [l for l in proc.stdout.splitlines() if l.startswith('HEAVY:')][0]
    heavy = eval(line.split('HEAVY:', 1)[1].strip())
    forbidden = [m for m in heavy if m not in ('yaml',)]
    assert not forbidden, (
        f'导入 tokenizer 连带拉起了重依赖 {forbidden} —— '
        f'contracts job 只装 pytest/pyyaml，会 ModuleNotFoundError 变红')


def test_dataset_package_init_does_not_eagerly_import_converter():
    """`import chopinote_dataset` 不得把 music21 拉进 sys.modules。

    W5.1: 旧实现逐行扫 `__init__.py` 源码找 `from .converter` —— 只能
    证明这行文字不在，间接导入（`from . import x` 再 x 里 import
    converter）照样会拉起 music21 却逃过检查。改为**真的导入一次**、
    看 sys.modules。
    """
    import subprocess
    import sys
    import os

    code = (
        'import sys\n'
        'import chopinote_dataset\n'
        'heavy = [m for m in ("music21",) if m in sys.modules]\n'
        'print("HEAVY:", heavy)\n'
    )
    proc = subprocess.run([sys.executable, '-c', code],
                          capture_output=True, text=True, timeout=120,
                          cwd=str(ROOT),
                          env={**os.environ, 'PYTHONPATH': str(ROOT)})
    assert proc.returncode == 0, (
        f'导入 chopinote_dataset 失败:\n{proc.stderr[-1500:]}')
    line = [l for l in proc.stdout.splitlines() if l.startswith('HEAVY:')][0]
    heavy = eval(line.split('HEAVY:', 1)[1].strip())
    assert not heavy, (
        f'import chopinote_dataset 连带拉起了 {heavy} —— '
        f'__init__.py 必须用 __getattr__ 惰性导入 converter/processor')

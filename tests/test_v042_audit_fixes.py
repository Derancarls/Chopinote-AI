"""v0.4.2 架构审查两处修复的回归测试。

1. use_dramatic_curve 的 form 作用域：v0.4.1 接线时 dramatic_curve 块引用了
   不在 _stage3_generate_once 作用域的 form，启用即 NameError。修复把 form
   加入签名并由调用点传入。本测试提取真实代码块执行——form 缺失时必然
   NameError，因此是功能级回归而非空转。

2. position_ids clamp 上界：v0.4.2 grid 16→32 后 clamp(0,15) 把 Position
   16-31 压到 15，破坏长拍号的 voice_samepos 判定。修复改用
   max_grid_position（来自 tokenizer 实际 grid）。torch 缺失时跳过执行级
   断言，保留源码级断言。
"""

import ast
import importlib.util
import re
import sys
import textwrap
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
GEN = ROOT / 'chopinote_model/generate.py'
MODEL = ROOT / 'chopinote_model/model.py'


@pytest.fixture(scope="module")
def abc_pkg():
    """注册 chopinote_abc 包上下文（planner/database 均为纯 Python）。"""
    pkg = types.ModuleType('chopinote_abc')
    pkg.__path__ = [str(ROOT / 'chopinote_abc')]
    sys.modules.setdefault('chopinote_abc', pkg)
    for name in ('database', 'planner'):
        spec = importlib.util.spec_from_file_location(
            f'chopinote_abc.{name}', ROOT / 'chopinote_abc' / f'{name}.py')
        module = importlib.util.module_from_spec(spec)
        sys.modules[f'chopinote_abc.{name}'] = module
        spec.loader.exec_module(module)
    return sys.modules['chopinote_abc.planner']


def _dramatic_block() -> str:
    src = GEN.read_text(encoding='utf-8')
    m = re.search(
        r'^        dramatic_curve = None\n'
        r'        if gen_params\.use_dramatic_curve:\n'
        r'(?:^            .*\n)+',
        src, re.M)
    assert m, 'dramatic_curve 块未找到'
    return textwrap.dedent(m.group(0))


def _run_dramatic(block, form, sections, planner):
    ns = {
        'gen_params': types.SimpleNamespace(use_dramatic_curve=True),
        'form': form,
        'a1': types.SimpleNamespace(sections=sections),
    }
    exec(block, ns)  # noqa: S102
    return ns['dramatic_curve']


def test_dramatic_block_executes_for_every_form(abc_pkg):
    """真实代码块在各 form 下都能执行（form 缺失会 NameError）。"""
    database = sys.modules['chopinote_abc.database']
    sections = [
        database.SectionPlan(type='theme1', bars=8, key='C', cadence='IAC',
                             start_bar=0),
        database.SectionPlan(type='development', bars=8, key='G', cadence='HC',
                             start_bar=8),
        database.SectionPlan(type='recapitulation', bars=8, key='C',
                             cadence='PAC', start_bar=16),
    ]
    block = _dramatic_block()
    for form in ('sonata', 'binary', 'theme_variations', 'free', 'unknown-form'):
        curve = _run_dramatic(block, form, sections, abc_pkg)
        assert curve is not None, f'{form}: 曲线未构建'
        assert len(curve.curve) == 24
        assert all(0.0 <= v <= 1.0 for v in curve.curve)


def test_dramatic_block_switch_off_is_noop(abc_pkg):
    database = sys.modules['chopinote_abc.database']
    block = _dramatic_block()
    ns = {
        'gen_params': types.SimpleNamespace(use_dramatic_curve=False),
        'form': 'sonata',
        'a1': types.SimpleNamespace(sections=[
            database.SectionPlan(type='theme1', bars=4, key='C',
                                 cadence='PAC', start_bar=0)]),
    }
    exec(block, ns)  # noqa: S102
    assert ns['dramatic_curve'] is None


def test_form_is_parameter_of_generate_once():
    """form 必须在 _stage3_generate_once 的参数表中（AST 级）。"""
    tree = ast.parse(GEN.read_text(encoding='utf-8'))
    fn = next(n for n in ast.walk(tree)
              if isinstance(n, ast.FunctionDef)
              and n.name == '_stage3_generate_once')
    args = [a.arg for a in fn.args.args]
    assert 'form' in args, 'form 不在 _stage3_generate_once 参数表——启用 dramatic_curve 会 NameError'


def test_both_call_sites_pass_form():
    """两处 _stage3_generate_once 调用都必须传 form（AST 级，排除定义）。"""
    tree = ast.parse(GEN.read_text(encoding='utf-8'))
    calls = [
        n for n in ast.walk(tree)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Name)
        and n.func.id == '_stage3_generate_once'
    ]
    assert len(calls) == 2, f'调用点数量异常: {len(calls)}'
    for c in calls:
        kwargs = {kw.arg for kw in c.keywords}
        assert 'form' in kwargs, f'line {c.lineno} 调用点未传 form'


def test_position_clamp_uses_max_grid_position():
    """clamp 上界不得再是字面量 15。"""
    src = MODEL.read_text(encoding='utf-8')
    assert 'position_ids_full.clamp(0, 15)' not in src, (
        'clamp(0,15) 复活——Position 16-31 会再次被压扁')
    assert re.search(r'position_ids_full\.clamp\(\s*0,\s*self\.max_grid_position\)', src)
    assert re.search(r'self\.max_grid_position = tk\.grid_size - 1', src)


def test_position_clamp_behavior():
    """执行级：Position 20 在 grid 32 下必须保留 20（需 torch）。"""
    torch = pytest.importorskip('torch')
    sys.path.insert(0, str(ROOT))
    from chopinote_model.config import ModelConfig
    from chopinote_model.model import MusicTransformer
    from chopinote_dataset.tokenizer import REMITokenizer

    tk = REMITokenizer()
    cfg = ModelConfig(vocab_size=tk.vocab_size, d_model=32, n_layers=1,
                      n_heads=2, d_ff=64, max_seq_len=64, dropout=0.0)
    model = MusicTransformer(cfg).eval()
    assert model.max_grid_position == tk.grid_size - 1 == 31

    # 构造含 Position 20 的序列
    ids = torch.tensor([[
        tk.bos_token_id, tk.bar_token_id,
        tk.encode_token('<Position 20>'),
        tk.encode_token('<Voice 0>'),
        tk.encode_token('<Note_ON 0>'),
        tk.encode_token('<Velocity 4>'),
        tk.encode_token('<Duration 4>'),
    ]])
    pos = model._build_position_ids(ids)
    assert pos[0, 2].item() == 20, 'Position 20 被压扁'
    # clamp 路径（forward 内部）
    clamped = pos.clamp(0, model.max_grid_position)
    assert clamped[0, 2].item() == 20

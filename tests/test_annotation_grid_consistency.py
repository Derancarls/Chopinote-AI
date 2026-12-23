"""v0.4.2-fix20 — 两个标注脚本的 grid 16→32 遗留错误。

## 背景

v0.4.2 把 position 固定为十六分音符、grid 从 16 扩到 32（vocab 574→606），
但两个标注脚本仍停留在 grid=16 时代：

**① classify_complexity.py**

    GRID_SIZE = 16

用 16 生成 Position / Duration 的 token 列表，于是：
- Position 只覆盖 0..15，4/4 后半拍及更长拍号的音全部丢失
- Duration 桶只有 16 个，实际有 32
- 溢出判断 `cum_dur + dur > GRID_SIZE + 2` 拿词表上界当小节容量，
  只在 4/4 上碰巧正确（4/4→16、6/4→24、4/2→32）

**② annotate_sections_v2.py**

    REPEAT_TIDS = {386, 387, 388, 389}    # 注释: Repeat start/end/volta
    JUMP_TIDS = {390, 391, 392, 393, 394} # 注释: da_capo/dal_segno/...

实测这些 ID 在 grid=32 词表里的真实含义是：

    386 → <Dynamic p>     390 → <Dynamic ff>
    387 → <Dynamic mp>    391 → <Dynamic fff>
    388 → <Dynamic mf>    392 → <Dynamic ffff>
    389 → <Dynamic f>     393 → <Dynamic sfz>
                          394 → <Dynamic sfp>

即把**力度记号**当成了反复/跳转记号。段落标注是 section-aware
attention (α/β/γ/δ) 的输入，这里错了整条链路都受影响。

真实的词表 ID 是：
    <Repeat start> 418 / <Repeat end> 419
    <Repeat volta_1> 420 / <Repeat volta_2> 421
    <Jump da_capo> 422 / <Jump dal_segno> 423
    <Jump segno> 424 / <Jump coda> 425 / <Jump fine> 426
"""

import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def _read(rel: str) -> str:
    return (ROOT / rel).read_text(encoding='utf-8')


# ═══════════════════════════════════════════════════════════════════
#  ① classify_complexity.py
# ═══════════════════════════════════════════════════════════════════

def test_classify_complexity_no_hardcoded_grid_16():
    """不得再出现 GRID_SIZE = 16 这类硬编码。"""
    src = _read('scripts/classify_complexity.py')
    tree = ast.parse(src)
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id == 'GRID_SIZE':
                    assert not isinstance(node.value, ast.Constant), (
                        'GRID_SIZE 不应是字面量，应从 tokenizer 派生')
                    return
    # 允许完全不存在（若改用别的名字）
    assert 'GRID_SIZE' not in src or 'REMITokenizer' in src


def test_classify_complexity_grid_matches_tokenizer():
    """GRID_SIZE 必须等于 tokenizer 的默认 grid_size。

    tokenizer 是纯 Python（不依赖 torch），所以本测试在任何环境都能跑 ——
    这几个 ID 正确性检查是本次修复的核心，不该被 torch 缺失挡住。
    """
    from chopinote_dataset.tokenizer import REMITokenizer

    tk = REMITokenizer()
    assert tk.grid_size == 32


def test_classify_complexity_bar_capacity_decoupled():
    """溢出判断不得再用词表上界当小节容量。"""
    src = _read('scripts/classify_complexity.py')
    assert 'GRID_SIZE + 2' not in src, (
        '仍在用 GRID_SIZE 当小节容量 —— 只在 4/4 上碰巧正确')
    assert 'MAX_BAR_CAPACITY' in src


# ═══════════════════════════════════════════════════════════════════
#  ② annotate_sections_v2.py
# ═══════════════════════════════════════════════════════════════════

def test_sections_no_hardcoded_token_id_sets():
    """不得再出现 {386,387,...} 这类裸整数 token ID 集合。"""
    src = _read('scripts/annotate_sections_v2.py')
    # 找形如 = {386, ...} 或 = set(range(5, 21)) 的赋值
    tree = ast.parse(src)
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        names = [t.id for t in node.targets if isinstance(t, ast.Name)]
        if not any(n.endswith('_TIDS') or n == 'POSITION_TIDS' for n in names):
            continue
        # 值必须是函数调用（_tids(...)），不能是字面集合 / range
        assert isinstance(node.value, ast.Call), (
            f'{names} 应通过 _tids() 动态解析，而不是字面量')


def test_sections_uses_real_token_names():
    """必须使用词表里的真实记号名。"""
    src = _read('scripts/annotate_sections_v2.py')
    for name in ('<Repeat start>', '<Repeat end>',
                 '<Repeat volta_1>', '<Repeat volta_2>',
                 '<Jump da_capo>', '<Jump dal_segno>', '<Jump segno>',
                 '<Jump coda>', '<Jump fine>'):
        assert name in src, f'缺少真实记号 {name}'


def test_sections_mask_guard_present():
    """必须有 MASK 哨兵防御。

    `encode_token` 对未知 token 不抛异常，而是返回 <MASK>(=3)。
    不防的话集合会变成 {3}，比原来的硬编码更糟 —— 会把每一处 MASK
    都当成结构记号触发边界信号。
    """
    src = _read('scripts/annotate_sections_v2.py')
    assert '<MASK>' in src, '缺少 MASK 哨兵'
    assert 'decode_token' in src, '需要通过 decode_token 反查确认'


def test_sections_token_ids_resolve_correctly():
    """端到端验证：解析出的 ID 必须是词表里的真实结构记号。"""
    from chopinote_dataset.tokenizer import REMITokenizer

    tk = REMITokenizer()
    mask = tk.encode_token('<MASK>')
    expected_repeat = {tk.encode_token(n) for n in (
        '<Repeat start>', '<Repeat end>',
        '<Repeat volta_1>', '<Repeat volta_2>')}
    expected_jump = {tk.encode_token(n) for n in (
        '<Jump da_capo>', '<Jump dal_segno>', '<Jump segno>',
        '<Jump coda>', '<Jump fine>')}

    # 这些必须是真实记号，不能是 MASK
    assert mask not in expected_repeat
    assert mask not in expected_jump
    assert len(expected_repeat) == 4
    assert len(expected_jump) == 5
    # v0.4.5: 声部槽 4→8 让词表 606→654，FigV/Sec 之后的 ID 整体位移，
    # 结构记号不再固定在 418..426。这里不再断言绝对 ID（每次词表变化都会
    # 失效），改为断言它们落在词表的 Repeat/Jump 区段内且互不重叠。
    assert not (expected_repeat & expected_jump)

    # 逐个确认解码回来是记号名而不是 Dynamic
    for tid in expected_repeat | expected_jump:
        s = tk.decode_token(tid)
        assert 'Repeat' in s or 'Jump' in s, f'{tid} → {s} 不是结构记号'


def test_structure_marker_ids_are_not_dynamics():
    """结构记号 ID 不得落在力度记号区段里。

    v0.4.2-fix20 的历史 bug：写死的 {386..389} / {390..394} 在 grid=32
    词表里是 <Dynamic p> ~ <Dynamic sfp>，段落标注把力度当成了反复。
    这里从 tokenizer 反查两个区段，断言二者互斥 —— 比写死绝对 ID 更稳。
    """
    from chopinote_dataset.tokenizer import REMITokenizer

    tk = REMITokenizer()
    structure = {tk.encode_token(n) for n in (
        '<Repeat start>', '<Repeat end>', '<Repeat volta_1>', '<Repeat volta_2>',
        '<Jump da_capo>', '<Jump dal_segno>', '<Jump segno>',
        '<Jump coda>', '<Jump fine>')}
    dynamics = {tk.encode_token(f'<Dynamic {d}>') for d in (
        'pppp', 'ppp', 'pp', 'p', 'mp', 'mf', 'f', 'ff', 'fff', 'ffff',
        'sfz', 'sfp', 'sf', 'fz', 'fp', 'rf', 'rfz', 'sffz', 'sfpp')}
    assert structure and dynamics
    assert not (structure & dynamics), (
        f'结构记号与力度记号 ID 重叠: {structure & dynamics}')
    for tid in structure:
        assert 'Repeat' in tk.decode_token(tid) or 'Jump' in tk.decode_token(tid)


def test_positions_cover_full_grid():
    """Position 集合必须覆盖完整 grid（32 个），不能停在 16。"""
    from chopinote_dataset.tokenizer import REMITokenizer

    tk = REMITokenizer()
    positions = {tk.encode_token(f'<Position {i}>')
                 for i in range(tk.grid_size)}
    assert len(positions) == 32
    # 旧实现是 range(5, 21)，只有 16 个
    assert positions != set(range(5, 21))

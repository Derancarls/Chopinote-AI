"""Functional-harmony side channels —— 训练侧与推理侧**唯一**的实现。

## 为什么需要这个模块

v0.4.4 之前，三路 func 条件（段落 / 小节 / 节拍）在两条路径上各写了一遍：

* 训练侧 `dataset.py::__getitem__` 从 LMDB 的 func 标注展开；
* 推理侧 `generate.py::_build_inference_conditioning` 从 A1 规划展开。

两份实现只在「ID 编码表」上巧合一致，其余全部各写各的，于是出现三类漂移：

1. **粒度伪造**：推理侧把 bar 级条件原样复制到 beat 通道
   （`func_beat_ids = func_by_bar[b]`），而训练侧的 beat 通道是真正的
   (bar, position) 级标注。
2. **Seed 段落条件丢失**：推理侧的段落条件只从 A1 规划构建，seed 区在
   `_section_info()` 里恒为 0，于是 `func_sec_ids` 对整个 seed 恒 0，
   训练侧却有真实的 `section_funcs`。
3. **边界定义不同**：训练侧用 `section_token_positions` 的**出现次数**当
   段落序号；标注侧（`scripts/generate_ssf.py::compute_ssf_from_tokens`）
   把 token offset 换算成 bar 号后**去重并强制从 0 开始**。两者的段落序号
   一旦不对齐，`section_funcs[i]` 就被读成了别的段落的标签。

本模块把「标注 → per-token 条件 ID」这一步收敛成一份代码，两条路径都调用
它，于是编码表、边界定义、缺省值、token 对齐方式不可能再各自漂移。

## 语义（训练侧标注是唯一真值来源）

| 通道 | 语义 | 训练/seed 来源 | 推理生成区来源 |
|------|------|----------------|----------------|
| `func_sec_ids` | 该 token 所在**段落**的功能 | `func.section_funcs[段落序号]` | A1 段落内规划和弦的**主导**功能 |
| `func_bar_ids` | 该 token 所在**小节**的功能 | `func.bar_funcs[bar]` | `a1.get_chord(bar)` |
| `func_beat_ids` | 该 token 所在 **(bar, position)** 的功能 | `func.beat_funcs[(bar,pos)]` | 仅当 A1 提供 beat 级规划时；否则无数据 |

注意 `beat_funcs` 的 `pos` 是 **bar 内的 grid position（十六分音符）**，
不是「第几拍」；`scripts/generate_ssf.py` 的 `beat_fields` 只在该 position
上有音符时才存在，所以「无标注」是常态，缺省必须是 0（PAD），不能拿
bar 级标签顶替。

## ID 编码（未改变）

`n_func_types = 5`：`0=PAD/unknown`，`1=T`，`2=SD`，`3=D`，`4=SDom`。
标注侧写的是功能名（`T`/`SD`/`D`/`SDom`/`non-func`），规划侧写的是罗马数字
（`I`/`IV`/`V`/`iv`/`V/V`…）。两条路径统一经过 `FUNC_NAME_TO_ID`，
`non-func`、副属和弦（`V/V`）与未知拼写一律落 0。
"""

from __future__ import annotations

import logging
from typing import Any, Iterable, Mapping, Sequence

logger = logging.getLogger(__name__)

__all__ = [
    'FUNC_NAME_TO_ID',
    'N_FUNC_TYPES',
    'NO_FUNC_ID',
    'MIN_FUNC_SCHEMA_VERSION',
    'func_id_from_name',
    'func_id_from_roman',
    'roman_to_func_name',
    'dominant_func_id',
    'is_usable_annotation',
    'annotation_bar_func_ids',
    'annotation_beat_func_ids',
    'annotation_section_func_ids',
    'bar_index_per_token',
    'position_per_token',
    'section_start_bars',
    'section_index_per_bar',
    'normalize_section_starts',
    'expand_per_bar',
    'expand_per_beat',
    'expand_per_section',
    'build_func_ids',
    'crop_channel',
]

# ── ID 编码（唯一真值表；dataset / generate / seed_annotation 都从这里取）──
FUNC_NAME_TO_ID: dict[str, int] = {'T': 1, 'SD': 2, 'D': 3, 'SDom': 4}
N_FUNC_TYPES: int = 5
NO_FUNC_ID: int = 0
# func 标注 schema：v1 没有三粒度结构，视为「无标注」
MIN_FUNC_SCHEMA_VERSION: int = 2

# ── 规划侧罗马数字 → 功能名 ────────────────────────────────────────
# 匹配一律用**精确**罗马数字，绝不用前缀：`startswith('ii')` 会把 iii
# 也判成下属（而 `III` 走的是主功能分支），两侧自相矛盾。
_ROMAN_T = frozenset({'I', 'i', 'vi', 'VI', 'iii', 'III'})
_ROMAN_SD = frozenset({'IV', 'iv', 'ii', 'II', 'ii°', 'N', 'It6', 'Fr6', 'Ger6'})
_ROMAN_D = frozenset({'V', 'v', 'V7', 'vii', 'VII', 'vii°', 'vii°7'})


def func_id_from_name(name: str | None) -> int:
    """标注侧功能名（`T`/`SD`/`D`/`SDom`/`non-func`）→ ID。未知落 0。"""
    if not name:
        return NO_FUNC_ID
    return FUNC_NAME_TO_ID.get(name, NO_FUNC_ID)


def roman_to_func_name(func: str | None) -> str | None:
    """规划侧罗马数字 → 功能名；未知 → None（即 PAD）。

    W2.3: 副属和弦（`V/V`、`V/vi`、`V/ii`、`V/IV`）此前一律返回 None —— 规划器
    的 bridge / episode 模板专门用了 `V/V`、`V/vi`，它们却被当成「无标注」
    PAD，等于把和声进行里唯一的变化点抹掉。标注侧
    （`scripts/annotate_function.py`）把副属归为 SDom（`SDom={V7/V, V7/ii,
    V7/IV, V7/vi, 减和弦}`），推理侧必须与它同义。

    `iv*`（小下属）仍是规划器唯一会发出的 SDom 写法。
    """
    if not func:
        return None
    if '/' in func:
        # 副属和弦：`X/Y` 的分子是属功能和弦，整体归 SDom（与标注侧一致）
        return 'SDom'
    if func in _ROMAN_D:
        return 'D'
    if func.startswith('iv'):
        return 'SDom'
    if func in _ROMAN_SD:
        return 'SD'
    if func in _ROMAN_T:
        return 'T'
    return None


def func_id_from_roman(func: str | None) -> int:
    """规划侧罗马数字 → ID（与标注侧共用 `FUNC_NAME_TO_ID`）。"""
    return func_id_from_name(roman_to_func_name(func))


def dominant_func_id(ids: Iterable[int]) -> int:
    """一组 ID 的主导值：忽略 0（未知），取出现最多者；平局取最先出现者。

    这是「段落级 TonicField 分类」在规划侧的对应物 —— 训练侧的段落功能来自
    整段时值加权场，推理侧只能用规划出的和弦近似，因此按小节数取主导功能，
    而不是取段首和弦（后者与「段落级」语义无关）。
    """
    best = NO_FUNC_ID
    best_count = 0
    seen: dict[int, int] = {}
    for value in ids:
        value = int(value)
        if value == NO_FUNC_ID:
            continue
        if value not in seen:
            seen[value] = 0
        seen[value] += 1
        if seen[value] > best_count:
            best_count = seen[value]
            best = value
    return best


# ── token → (bar, position) 扫描 ───────────────────────────────────
_TOKEN_MAP_CACHE: dict[str, Any] = {}


def _token_maps() -> tuple[int, dict[int, int]]:
    """(bar_token_id, position_tid → position value)，按 tokenizer 缓存。"""
    if 'bar' not in _TOKEN_MAP_CACHE:
        from chopinote_dataset.tokenizer import REMITokenizer
        tk = REMITokenizer()
        _TOKEN_MAP_CACHE['bar'] = tk.bar_token_id
        _TOKEN_MAP_CACHE['pos'] = {
            tk.encode_token(f'<Position {i}>'): i for i in range(tk.grid_size)
        }
    return _TOKEN_MAP_CACHE['bar'], _TOKEN_MAP_CACHE['pos']


def _resolve_token_maps(bar_token_id: int | None,
                        position_tid_to_value: Mapping[int, int] | None
                        ) -> tuple[int, Mapping[int, int]]:
    default_bar, default_pos = _token_maps()
    return (
        default_bar if bar_token_id is None else int(bar_token_id),
        default_pos if position_tid_to_value is None else position_tid_to_value,
    )


def bar_index_per_token(tokens: Sequence[int],
                        bar_token_id: int | None = None) -> list[int]:
    """每个 token 的小节序号；第一个 `<Bar>` 之前为 -1（无标注区域）。"""
    bar_tid, _ = _resolve_token_maps(bar_token_id, None)
    out: list[int] = []
    bar = -1
    for tid in tokens:
        if tid == bar_tid:
            bar += 1
        out.append(bar)
    return out


def position_per_token(tokens: Sequence[int],
                       bar_token_id: int | None = None,
                       position_tid_to_value: Mapping[int, int] | None = None
                       ) -> list[int]:
    """每个 token 的 bar 内 position；`<Bar>` 复位为 0，`<Position p>` 更新。"""
    bar_tid, pos_map = _resolve_token_maps(bar_token_id, position_tid_to_value)
    out: list[int] = []
    pos = 0
    for tid in tokens:
        if tid == bar_tid:
            pos = 0
        elif tid in pos_map:
            pos = pos_map[tid]
        out.append(pos)
    return out


def section_start_bars(tokens: Sequence[int],
                       bar_token_id: int | None = None,
                       *,
                       section_token_positions: Sequence[int] | None = None,
                       ) -> list[int]:
    """段落起始 bar 列表 —— 与 `scripts/generate_ssf.compute_ssf_from_tokens`
    **逐步同构**（唯一的真值来源就是它，因为 `section_funcs` 由它产出的
    `tonic_fields` 分类而来）。

    `section_funcs[i]` 的 `i` 是 `tonic_fields` 的下标，而 `tonic_fields` 与
    `section_start_bars` 下标对齐；`section_start_bars` 由 **token offset**
    换算而来：多个 offset 落进同一小节会被折叠，且强制从 0 开始。

    训练侧旧实现直接数 `section_token_positions` 的出现次数，折叠/补 0 都不
    发生，于是 `section_funcs[i]` 会被读成别的段落的标签。

    刻意**不**接受 `section_bar_boundaries`：`compute_ssf_from_tokens` 只读
    `section_token_positions`（缺失即 `[0]` = 整曲一段），用 bar 边界"兜底"
    会与产出标注的那条路径分叉，读到错位的段落标签。
    """
    bar_tid, _ = _resolve_token_maps(bar_token_id, None)
    bar_token_positions = [i for i, tid in enumerate(tokens) if tid == bar_tid]
    # `compute_ssf_from_tokens` 用 `max(1, bar_idx + 1)`；0 小节时它仍视作 1，
    # 这里保持同构，避免边界条件上出现「有无段落」的差异。
    n_bars = max(1, len(bar_token_positions))

    starts: list[int] = []
    offsets = sorted({
        max(0, min(int(p), len(tokens))) for p in (section_token_positions or [0])
    } | {0})
    for offset in offsets:
        bar_start = next(
            (i for i, token_pos in enumerate(bar_token_positions)
             if token_pos >= offset),
            n_bars,
        )
        if bar_start < n_bars and (not starts or bar_start != starts[-1]):
            starts.append(bar_start)

    return normalize_section_starts(starts)


def normalize_section_starts(starts: Iterable[int]) -> list[int]:
    """规范化段落起始 bar：升序去重，且强制以 0 开头。

    与 `scripts/annotate_function.py::_section_start_bars` 逐步同构 ——
    标注侧用它把 `ssf['section_start_bars']` 归一化后才去索引
    `tonic_fields`，条件构造必须用同一条规则，否则段落序号会整体偏移。
    """
    ordered = sorted({int(s) for s in starts})
    if not ordered or ordered[0] != 0:
        ordered = [0] + [s for s in ordered if s != 0]
    return ordered


def section_index_per_bar(n_bars: int,
                          starts: Sequence[int]) -> list[int]:
    """每个 bar 所属的段落序号（最后一个 start <= bar 的下标）。"""
    ordered = normalize_section_starts(starts)
    out: list[int] = []
    idx = 0
    for bar in range(max(0, int(n_bars))):
        while idx + 1 < len(ordered) and ordered[idx + 1] <= bar:
            idx += 1
        out.append(idx)
    return out


# ── per-token 展开 ────────────────────────────────────────────────
def _lookup(values: Any, key: int) -> int:
    if isinstance(values, Mapping):
        return int(values.get(key, NO_FUNC_ID))
    try:
        return int(values[key])
    except (IndexError, KeyError, TypeError):
        return NO_FUNC_ID


def expand_per_bar(tokens: Sequence[int],
                   bar_values: Any,
                   bar_token_id: int | None = None) -> list[int]:
    """per-bar 值 → per-token；第一个 `<Bar>` 之前恒为 0（无标注区域）。"""
    out: list[int] = []
    bar = -1
    bar_tid, _ = _resolve_token_maps(bar_token_id, None)
    for tid in tokens:
        if tid == bar_tid:
            bar += 1
        out.append(_lookup(bar_values, bar) if bar >= 0 else NO_FUNC_ID)
    return out


def expand_per_beat(tokens: Sequence[int],
                    beat_values: Mapping[tuple[int, int], int],
                    bar_token_id: int | None = None,
                    position_tid_to_value: Mapping[int, int] | None = None
                    ) -> list[int]:
    """per-(bar, position) 值 → per-token；缺标注的 (bar, pos) 落 0。

    与 `scripts/generate_ssf.py` 的 beat 统计同口径：`<Bar>` 复位 position，
    `<Position p>` 更新，position 之后的全部 token 都归属该 position。
    """
    bar_tid, pos_map = _resolve_token_maps(bar_token_id, position_tid_to_value)
    out: list[int] = []
    bar = -1
    pos = 0
    for tid in tokens:
        if tid == bar_tid:
            bar += 1
            pos = 0
        elif tid in pos_map:
            pos = pos_map[tid]
        out.append(int(beat_values.get((bar, pos), NO_FUNC_ID))
                   if bar >= 0 else NO_FUNC_ID)
    return out


def expand_per_section(tokens: Sequence[int],
                       section_values: Mapping[int, int],
                       starts: Sequence[int],
                       bar_token_id: int | None = None) -> list[int]:
    """per-section 值 → per-token（段落序号按 bar 归属计算）。"""
    bar_tid, _ = _resolve_token_maps(bar_token_id, None)
    n_bars = sum(1 for tid in tokens if tid == bar_tid)
    sec_of_bar = section_index_per_bar(n_bars, starts)
    out: list[int] = []
    bar = -1
    for tid in tokens:
        if tid == bar_tid:
            bar += 1
        if bar < 0 or bar >= len(sec_of_bar):
            out.append(NO_FUNC_ID)
        else:
            out.append(int(section_values.get(sec_of_bar[bar], NO_FUNC_ID)))
    return out


def crop_channel(values: Sequence[int], start: int, length: int) -> list[int]:
    """训练侧裁剪窗口的统一取法（`full[start:start+length]`）。

    dataset 旧代码对 `start>0` 走 `full[start:start+T+1][:-1]`、否则走
    `full[:T]` —— 两者等价于同一个切片，但写成两份容易各自跑偏。
    """
    start = max(0, int(start))
    return [int(v) for v in values[start:start + int(length)]]


# ── 标注 → 映射表 ─────────────────────────────────────────────────
def is_usable_annotation(func_data: Any) -> bool:
    """func 标注是否含三粒度结构（v1 / 缺失 → False，两条路径一致回退）。"""
    if not isinstance(func_data, Mapping):
        return False
    try:
        version = int(func_data.get('version', 1) or 1)
    except (TypeError, ValueError):
        return False
    return version >= MIN_FUNC_SCHEMA_VERSION


def annotation_bar_func_ids(func_data: Any) -> dict[int, int]:
    if not is_usable_annotation(func_data):
        return {}
    return {
        entry.get('bar', -1): func_id_from_name(entry.get('func', ''))
        for entry in (func_data.get('bar_funcs') or [])
    }


def annotation_beat_func_ids(func_data: Any) -> dict[tuple[int, int], int]:
    if not is_usable_annotation(func_data):
        return {}
    return {
        (entry.get('bar', -1), entry.get('pos', -1)):
            func_id_from_name(entry.get('func', ''))
        for entry in (func_data.get('beat_funcs') or [])
    }


def annotation_section_func_ids(func_data: Any) -> dict[int, int]:
    if not is_usable_annotation(func_data):
        return {}
    return {
        entry.get('section', -1): func_id_from_name(entry.get('func', ''))
        for entry in (func_data.get('section_funcs') or [])
    }


def build_func_ids(tokens: Sequence[int],
                   func_data: Any,
                   *,
                   bar_token_id: int | None = None,
                   position_tid_to_value: Mapping[int, int] | None = None,
                   section_token_positions: Sequence[int] | None = None,
                   section_start_bars_override: Sequence[int] | None = None,
                   warn_missing_beat: bool = False,
                   ) -> dict[str, list[int]]:
    """标注 → 三路 per-token 条件 ID（长度恒等于 `len(tokens)`）。

    缺标注（`func_data` 为 None / v1）时三路全 0 —— 与推理侧「没有 seed
    标注」时的回退完全一致。

    `warn_missing_beat`：beat 通道**不是** bar 通道的复制品，调用方若曾用
    bar 级条件顶替 beat，这里要求它在缺 beat 标注时留一条日志，而不是让
    「0 = 未知」与「bar 值」两种语义混在同一通道里。

    调用方可以把结果按 token 区间切片使用（推理侧只取 seed 区），切片不会
    改变任何 token 的取值 —— 条件只取决于该 token 自身的 (bar, position)。
    """
    n = len(tokens)
    if not is_usable_annotation(func_data):
        zeros = [NO_FUNC_ID] * n
        return {
            'func_sec_ids': list(zeros),
            'func_bar_ids': list(zeros),
            'func_beat_ids': list(zeros),
        }

    if section_start_bars_override is not None:
        # 与 `annotate_function._section_start_bars` 同一条归一化规则：
        # 升序去重 + 强制以 0 开头，否则段落序号整体偏移。
        starts = normalize_section_starts(section_start_bars_override)
    else:
        starts = section_start_bars(
            tokens, bar_token_id,
            section_token_positions=section_token_positions,
        )

    beat_map = annotation_beat_func_ids(func_data)
    if warn_missing_beat and not beat_map:
        logger.warning(
            'func 标注 (version=%s) 不含 beat_funcs：func_beat_ids 全为 0 '
            '(PAD/未知)，不会用 bar 级标签顶替',
            func_data.get('version'))

    return {
        'func_sec_ids': expand_per_section(
            tokens, annotation_section_func_ids(func_data), starts,
            bar_token_id),
        'func_bar_ids': expand_per_bar(
            tokens, annotation_bar_func_ids(func_data), bar_token_id),
        'func_beat_ids': expand_per_beat(
            tokens, beat_map, bar_token_id, position_tid_to_value),
    }

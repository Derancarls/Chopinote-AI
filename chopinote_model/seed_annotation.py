"""为评估 seed 现场计算标注，使推理侧的侧信道与训练侧同源。

评估用的 seed 是手工生成的 MusicXML（data/test_seeds/），不在 LMDB 语料里，
所以没有现成的 func / fig / cadence 标注。训练侧 dataset 从 LMDB 读这些标注
构造侧信道，推理侧却只能从 seed token 扫描——seed 段没有 <FigV> / <Cad>
token，扫描结果恒为 0，与训练侧不一致。

本模块对 seed token 跑与标注管线相同的纯函数，得到与训练侧同构的标注：

    tokens → compute_ssf_from_tokens → annotate_from_ssf
                                      → classify_tokens
                                      → detect_cadences

四个函数都只需要 token ID 与各自的 _init_* 常量初始化，不依赖 LMDB。

用法:
    from chopinote_model.seed_annotation import annotate_seed_tokens
    ann = annotate_seed_tokens(seed_tokens, tokenizer)
    # ann['ssf'] / ann['func'] / ann['fig'] / ann['cadence']
"""

from __future__ import annotations

import importlib.util
import logging
import sys
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[1]
logger = logging.getLogger(__name__)


def _warn(msg: str, *args) -> None:
    """标注链路上任何一环失败都必须可见。

    这些纯函数失败时若静默 `pass`，对应的侧信道会悄悄退化成 0 —— 而
    「0 = PAD/未知」与「标注真的缺失」在下游无法区分，训练/推理一致性就
    在无声无息中被破坏。
    """
    logger.warning(msg, *args)


def _load_script(name: str):
    """按路径加载 scripts/ 下的标注脚本（scripts 不是包）。"""
    path = _ROOT / 'scripts' / f'{name}.py'
    spec = importlib.util.spec_from_file_location(f'_seed_ann_{name}', path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _seed_section_data(tokens: list[int]) -> dict | None:
    """对 seed 现场算段落标注（`section_token_positions` 等）。

    训练侧 SSF 标注（`scripts/generate_ssf.py::_process_one`）读的是 LMDB 的
    `v6:<id>:sec`，而那条记录由 `structure_annotator._analyze_tokens` 产出。
    seed 不在 LMDB 里，因此调用**同一个**纯函数现算，保证
    `compute_ssf_from_tokens` 拿到的 sec 结构与训练侧同构。

    返回 None（token 太少 / 小节太少）时，与训练侧「无 sec 记录」一致：
    `compute_ssf_from_tokens` 会退化成整曲一段。
    """
    try:
        ann = _load_script('structure_annotator')
        data = ann._analyze_tokens(list(tokens))
    except Exception as e:  # noqa: BLE001
        _warn('seed 段落标注失败，退化为整曲一段: %r', e)
        return None
    return data if isinstance(data, dict) else None


def annotate_seed_tokens(tokens: list[int], tokenizer=None) -> dict[str, Any]:
    """对 seed token 计算 SSF / func / fig / cadence 标注。

    Returns:
        {'ssf': dict, 'func': dict, 'fig': dict, 'cadence': dict, 'sec': dict}
        任一环节失败时对应值为 {}，调用方应回退到 token 扫描。
    """
    result: dict[str, Any] = {
        'ssf': {}, 'func': {}, 'fig': {}, 'cadence': {}, 'sec': {},
    }

    # ── SSF ────────────────────────────────────────────────
    #
    # `compute_ssf_from_tokens` 的第二参数就是**段落标注**（sec），它决定
    # TonicField 怎么切段，进而决定 `section_funcs` 的序号含义。修复前这里
    # 传 `None`（= 整曲一段），于是 seed 的 section_funcs 永远只有一个
    # 段落条目；推理侧也就无从恢复「seed 有几段」这一条件。
    sec_data = _seed_section_data(tokens)
    try:
        gen_ssf = _load_script('generate_ssf')
        gen_ssf._init_note_on_range()
        result['ssf'] = gen_ssf.compute_ssf_from_tokens(
            list(tokens), sec_data,
            TONIC_IDS=gen_ssf._get_tonic_ids(),
            POSITION_IDS=gen_ssf._get_position_ids(),
        )
        result['sec'] = sec_data or {}
    except Exception as e:  # noqa: BLE001
        # 不静默吞掉：SSF 失败会让 func / cadence 全链失效，必须可见。
        _warn('seed SSF 标注失败，func/cadence 侧信道将退化为 0: %r', e)
        return result

    # ── func（依赖 SSF）────────────────────────────────────
    try:
        ann_func = _load_script('annotate_function')
        result['func'] = ann_func.annotate_from_ssf(result['ssf'])
    except Exception as e:  # noqa: BLE001
        _warn('seed func 标注失败，func 三路条件将退化为 0: %r', e)

    # ── fig ────────────────────────────────────────────────
    try:
        gen_fig = _load_script('generate_fig')
        gen_fig._init_constants()
        result['fig'] = gen_fig.classify_tokens(list(tokens))
    except Exception as e:  # noqa: BLE001
        _warn('seed fig 标注失败，fig 侧信道将退化为 0: %r', e)

    # ── cadence（依赖 func 的 beat_funcs + SSF 的 beat_fields）──
    try:
        ann_cad = _load_script('annotate_cadence')
        beat_funcs = result['func'].get('beat_funcs', [])
        if beat_funcs:
            result['cadence'] = {
                'cadences': ann_cad.detect_cadences(
                    beat_funcs, result['ssf'].get('beat_fields', {})),
            }
    except Exception as e:  # noqa: BLE001
        _warn('seed cadence 标注失败，cadence 侧信道将退化为 0: %r', e)

    return result


def side_channels_from_annotation(
    annotation: dict[str, Any],
    n_tokens: int,
    bar_token_id: int,
    tokens: list[int] | None = None,
) -> dict[str, list[int]]:
    """把标注展开成 per-token 侧信道，与 dataset 侧的构造方式一致。

    fig 与 cadence 需要 bar/voice 上下文，因此要求传入原始 tokens。
    返回的每个字段长度都是 n_tokens；无法构造的字段不出现，调用方回退到
    既有逻辑。
    """
    out: dict[str, list[int]] = {}
    if tokens is None or len(tokens) != n_tokens:
        return out

    # ── fig：dataset._compute_fig_ids 的语义（前向填充）──────
    bar_figs = annotation.get('fig', {}).get('bar_figs', {})
    if bar_figs:
        from chopinote_dataset.tokenizer import REMITokenizer

        tk = REMITokenizer()
        voice_tids = [tk.encode_token(f'<Voice {v}>')
                      for v in range(len(tk.VOICE_NAMES))]
        parsed = {
            int(b): {int(v): int(f) for v, f in vf.items()}
            for b, vf in bar_figs.items()
        }
        fig_ids = [0] * n_tokens
        bar_idx = -1
        cur_voice = 0
        cur_fig = 0
        for i, tid in enumerate(tokens):
            if tid == bar_token_id:
                bar_idx += 1
                cur_fig = 0
                continue
            matched = False
            for v, vtid in enumerate(voice_tids):
                if tid == vtid:
                    cur_voice = v
                    cur_fig = parsed.get(bar_idx, {}).get(cur_voice, 0) \
                        if bar_idx >= 0 else 0
                    fig_ids[i] = cur_fig
                    matched = True
                    break
            if not matched:
                fig_ids[i] = cur_fig
        out['fig_ids'] = fig_ids

    # ── cadence：填充整个 bar（含 <Bar> 自身）──────────────
    cadences = annotation.get('cadence', {}).get('cadences', [])
    if cadences:
        from chopinote_model.dataset import _CADENCE_NAME_TO_ID

        bar_to_cad = {
            c['bar']: _CADENCE_NAME_TO_ID.get(c.get('type', ''), 0)
            for c in cadences
        }
        cad_ids = [0] * n_tokens
        bar_idx = -1
        cur = 0
        for i, tid in enumerate(tokens):
            if tid == bar_token_id:
                bar_idx += 1
                cur = bar_to_cad.get(bar_idx, 0)
            cad_ids[i] = cur
        out['cadence_ids'] = cad_ids

    # ── func：三粒度 ───────────────────────────────────────
    # 展开逻辑与训练侧 dataset 共用 `func_conditions.build_func_ids`。
    # 旧实现只产出 bar 通道，且自己重写了一遍「bar 序号 → per-token」扫描，
    # 与 dataset 的实现各写一份（段落/节拍通道则完全缺失）。
    func_data = annotation.get('func')
    if func_data:
        from chopinote_model.func_conditions import build_func_ids

        ssf_ann = annotation.get('ssf') or {}
        sec_ann = annotation.get('sec') or {}
        out.update(build_func_ids(
            tokens,
            func_data,
            bar_token_id=bar_token_id,
            section_start_bars_override=ssf_ann.get('section_start_bars'),
            section_token_positions=(
                sec_ann.get('section_token_positions')
                or ssf_ann.get('section_boundaries')),
        ))

    return out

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
import sys
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[1]


def _load_script(name: str):
    """按路径加载 scripts/ 下的标注脚本（scripts 不是包）。"""
    path = _ROOT / 'scripts' / f'{name}.py'
    spec = importlib.util.spec_from_file_location(f'_seed_ann_{name}', path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def annotate_seed_tokens(tokens: list[int], tokenizer=None) -> dict[str, Any]:
    """对 seed token 计算 SSF / func / fig / cadence 标注。

    Returns:
        {'ssf': dict, 'func': dict, 'fig': dict, 'cadence': dict}
        任一环节失败时对应值为 {}，调用方应回退到 token 扫描。
    """
    result: dict[str, Any] = {
        'ssf': {}, 'func': {}, 'fig': {}, 'cadence': {},
    }

    # ── SSF ────────────────────────────────────────────────
    try:
        gen_ssf = _load_script('generate_ssf')
        gen_ssf._init_note_on_range()
        result['ssf'] = gen_ssf.compute_ssf_from_tokens(
            list(tokens), None,
            TONIC_IDS=gen_ssf._get_tonic_ids(),
            POSITION_IDS=gen_ssf._get_position_ids(),
        )
    except Exception:  # noqa: BLE001
        return result

    # ── func（依赖 SSF）────────────────────────────────────
    try:
        ann_func = _load_script('annotate_function')
        result['func'] = ann_func.annotate_from_ssf(result['ssf'])
    except Exception:  # noqa: BLE001
        pass

    # ── fig ────────────────────────────────────────────────
    try:
        gen_fig = _load_script('generate_fig')
        gen_fig._init_constants()
        result['fig'] = gen_fig.classify_tokens(list(tokens))
    except Exception:  # noqa: BLE001
        pass

    # ── cadence（依赖 func 的 beat_funcs + SSF 的 beat_fields）──
    try:
        ann_cad = _load_script('annotate_cadence')
        beat_funcs = result['func'].get('beat_funcs', [])
        if beat_funcs:
            result['cadence'] = {
                'cadences': ann_cad.detect_cadences(
                    beat_funcs, result['ssf'].get('beat_fields', {})),
            }
    except Exception:  # noqa: BLE001
        pass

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
        voice_tids = [tk.encode_token(f'<Voice {v}>') for v in range(4)]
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
            for v in range(4):
                if tid == voice_tids[v]:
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

    # ── func：bar 级 ───────────────────────────────────────
    bar_funcs = annotation.get('func', {}).get('bar_funcs', [])
    if bar_funcs:
        # 训练侧 dataset 用 _FUNC_NAME_TO_ID 把 bar 标注（'T'/'SD'/'D'/
        # 'SDom'/'non-func'）映射成 func_bar_ids；推理侧必须用同一张表，
        # 否则 1/2/3/4 永远匹配不上（generate 侧的和声分类器只认罗马数字，
        # 是给 planner 和声用的，不能用于 seed 标注）。
        from chopinote_model.dataset import _FUNC_NAME_TO_ID

        bar_to_func = {
            b['bar']: _FUNC_NAME_TO_ID.get(b.get('func', ''), 0)
            for b in bar_funcs
        }
        func_ids = [0] * n_tokens
        bar_idx = -1
        for i, tid in enumerate(tokens):
            if tid == bar_token_id:
                bar_idx += 1
            func_ids[i] = bar_to_func.get(bar_idx, 0)
        out['func_bar_ids'] = func_ids

    return out

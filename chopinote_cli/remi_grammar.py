"""REMI 语法约束 — 生成时屏蔽非法 token，生成后补全遗漏。

目标：让模型产出尽可能多的内容，而非追求极致语法正确。
"""

import logging
from typing import Optional

logger = logging.getLogger(__name__)


# ── Token 类型分类 ──────────────────────────────────────

def _classify_token(token_str: str) -> str:
    """将解码后的 token 字符串映射到类型标签。"""
    if token_str.startswith('<Note_ON'):
        return 'note_on'
    if token_str.startswith('<Velocity'):
        return 'velocity'
    if token_str.startswith('<Duration'):
        return 'duration'
    if token_str == '<Rest>':
        return 'rest'
    if token_str.startswith('<Position'):
        return 'position'
    if token_str.startswith('<Bar'):
        return 'bar'
    if token_str.startswith('<Program'):
        return 'program'
    if token_str.startswith(('<Tonic', '<Key')):
        return 'tonic'
    if token_str.startswith('<TimeSig'):
        return 'timesig'
    if token_str.startswith('<Tempo'):
        return 'tempo'
    if token_str.startswith('<Clef'):
        return 'clef'
    if token_str.startswith('<Beat'):
        return 'beat'
    if token_str.startswith('<Bass'):
        return 'bass'
    if token_str.startswith('<Chord '):
        return 'unknown'  # v0.3.0: chord removed
    if token_str.startswith('<Inv '):
        return 'unknown'  # v0.3.0: inv removed
    if token_str.startswith('<Section'):
        return 'section'
    if token_str.startswith('<Dynamic'):
        return 'dynamic'
    if token_str.startswith('<Artic'):
        return 'artic'
    if token_str.startswith('<Ornament'):
        return 'ornament'
    if token_str.startswith('<Pedal'):
        return 'pedal'
    if token_str.startswith('<Hairpin'):
        return 'hairpin'
    if token_str.startswith('<Octave'):
        return 'octave'
    if token_str.startswith('<Slur'):
        return 'slur'
    if token_str.startswith('<Tuplet'):
        return 'tuplet'
    if token_str.startswith('<GraceNote'):
        return 'grace'
    if token_str.startswith('<Arpeggio'):
        return 'arpeggio'
    if token_str.startswith('<Tie'):
        return 'tie'
    if token_str.startswith('<Anticipate'):
        return 'unknown'  # v0.3.0: anticipate removed
    if token_str in ('<PAD>', '<BOS>', '<EOS>', '<MASK>', '<SecSum>'):
        return 'special'
    return 'unknown'


# ── 合法后继 token 类型表 ────────────────────────────────

# 在生成模式下（非结构规划/和声骨架），关键语法：
# Note_ON → Velocity | Note_ON(chord) | Duration
# Velocity → Note_ON(chord) | Duration
# Duration → Position | Bar | Note_ON | Rest | EOS | Program | Key | TimeSig | Tempo
# Rest → Duration
# Bar → Note_ON | Rest | Key | TimeSig | Tempo | Program | Clef | Position
# Position → Note_ON | Rest | Beat
# Program → Clef | Position | Bar | Note_ON | Rest | Beat

# ── 生成后补全 ──────────────────────────────────────────


def patch_token_sequence(token_ids: list[int], tokenizer) -> list[int]:
    """生成后修复：补全遗漏的 Duration/Velocity，移除孤立 token。

    返回修补后的 token 序列。
    """
    patched = []
    pending_notes = 0     # 等 Duration 的 Note_ON 数
    pending_vel = False   # Note_ON 存在但还没有 Velocity
    pending_note_start = 0
    last_vel = 4          # 默认力度（mf）
    last_pos = 0
    bar_id = tokenizer.bar_token_id
    default_dur = 4       # 默认时值 = 1 拍（固定十六分 grid，dur=4）

    for tid in token_ids:
        ts = tokenizer.decode_token(tid)
        ttype = _classify_token(ts)

        if ttype == 'note_on':
            if pending_notes == 0:
                pending_note_start = len(patched)
            pending_notes += 1
            pending_vel = True
            patched.append(tid)

        elif ttype == 'velocity':
            pending_vel = False
            try:
                last_vel = int(ts.split(' ')[-1].rstrip('>'))
            except (ValueError, IndexError):
                pass
            patched.append(tid)

        elif ttype == 'duration':
            if pending_notes > 0 and pending_vel:
                # One Velocity applies to the whole pending chord.
                vel_token = _make_velocity_token(tokenizer, last_vel)
                if vel_token >= 0:
                    patched.insert(pending_note_start, vel_token)
            pending_notes = 0
            pending_vel = False
            patched.append(tid)

        elif ttype == 'rest':
            # 先清空 pending notes（罕见但可能）
            if pending_notes > 0:
                _flush_pending_notes(patched, pending_notes, last_vel, tokenizer)
                pending_notes = 0
                pending_vel = False
            patched.append(tid)

        elif ttype == 'bar':
            if pending_notes > 0:
                _flush_pending_notes(patched, pending_notes, last_vel, tokenizer)
                pending_notes = 0
                pending_vel = False
            patched.append(tid)

        elif ttype == 'position':
            if pending_notes > 0:
                _flush_pending_notes(patched, pending_notes, last_vel, tokenizer)
                pending_notes = 0
                pending_vel = False
            patched.append(tid)

        else:
            patched.append(tid)

    # 结尾仍有 pending notes
    if pending_notes > 0:
        _flush_pending_notes(patched, pending_notes, last_vel, tokenizer)

    if len(patched) != len(token_ids):
        logger.info(f'Grammar patch: {len(token_ids)} → {len(patched)} tokens '
                    f'(+{len(patched) - len(token_ids)})')

    return patched


def _make_velocity_token(tokenizer, vel: int) -> int:
    try:
        return tokenizer.encode_token(
            f'<Velocity {max(1, min(tokenizer.velocity_levels - 1, vel))}>')
    except Exception:
        return -1


def _flush_pending_notes(buf: list[int], count: int, vel: int, tokenizer):
    """为 pending 的 Note_ON 补上 Velocity + Duration。"""
    vel_token = _make_velocity_token(tokenizer, vel)
    dur_token = tokenizer.encode_token('<Duration 4>')  # 1 拍默认

    if count <= 0:
        return
    if vel_token >= 0:
        buf.append(vel_token)
    buf.append(dur_token)

"""W5 可复现性与工程性的回归测试。"""

import os
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


# ═══════════════════════════════════════════════════════════════════
#  W5.2 — 转换错误不再被静默吞成 quality_skip
# ═══════════════════════════════════════════════════════════════════

def test_parse_error_is_reported_not_swallowed():
    """解析失败的 MIDI 必须给出具体原因，不能再一律记成 quality_filter。"""
    from chopinote_dataset.fast_converter import (
        conversion_error_report, last_conversion_reason,
        process_midi_file_fast, reset_conversion_errors,
    )
    reset_conversion_errors()
    with tempfile.TemporaryDirectory() as td:
        bad = os.path.join(td, 'bad.mid')
        with open(bad, 'wb') as f:
            f.write(b'not a midi' * 2000)   # 够大，绕过 size 过滤
        assert process_midi_file_fast(bad, td) is None
        reason = last_conversion_reason(bad)
        assert reason and reason.startswith('parse_error:'), \
            f'解析失败应记 parse_error:*，实际 {reason!r}'
        assert 'parse_error: OSError' in conversion_error_report()['counts']


def test_quality_skip_has_its_own_reason():
    """真正的质量过滤仍记为 quality_skip:*（与解析失败区分开）。"""
    from chopinote_dataset.fast_converter import (
        last_conversion_reason, process_midi_file_fast,
        reset_conversion_errors,
    )
    reset_conversion_errors()
    with tempfile.TemporaryDirectory() as td:
        tiny = os.path.join(td, 'tiny.mid')
        with open(tiny, 'wb') as f:
            f.write(b'abc')
        assert process_midi_file_fast(tiny, td) is None
        assert last_conversion_reason(tiny).startswith('quality_skip:')


# ═══════════════════════════════════════════════════════════════════
#  W5.3 — file_id 内容派生、无 sidecar
# ═══════════════════════════════════════════════════════════════════

def test_file_id_is_content_derived_and_stable():
    """同一文件必须得到同一 file_id（旧实现带 uuid4，每次转换都不同）。"""
    from chopinote_dataset.fast_converter import generate_file_id
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, 'piece.mid')
        with open(p, 'wb') as f:
            f.write(b'x' * 100)
        a, b = generate_file_id(p), generate_file_id(p)
        assert a == b, 'file_id 含随机成分 —— 重跑会换名'
        assert not a.split('_')[-1].isalnum() or len(a.split('_')) <= 3
        # 换内容 → 换 id
        with open(p, 'wb') as f:
            f.write(b'y' * 100)
        assert generate_file_id(p) != a


def test_hash_sidecar_no_longer_written():
    """`.hash` sidecar 不再写进原始语料目录（污染只读 raw + 无法感知内容变化）。"""
    from chopinote_dataset.fast_converter import compute_file_hash
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, 'piece.mid')
        with open(p, 'wb') as f:
            f.write(b'x' * 100)
        h1 = compute_file_hash(p)
        assert not os.path.exists(p + '.hash'), 'sidecar 仍在写'
        # 内容变了 → 哈希必须变（旧 sidecar 会返回旧值）
        with open(p, 'wb') as f:
            f.write(b'z' * 100)
        assert compute_file_hash(p) != h1


# ═══════════════════════════════════════════════════════════════════
#  W5.4 — benchmark_runner 记录真实 code_commit
# ═══════════════════════════════════════════════════════════════════

def test_benchmark_runner_uses_git_fingerprint():
    """benchmark_runner 不能再把 code_commit 硬编码成 None。"""
    src = (ROOT / 'experiments/tools/benchmark_runner.py').read_text(
        encoding='utf-8')
    assert "'code_commit': None," not in src, 'code_commit 仍硬编码 None'
    assert "git_fingerprint" in src, '未使用 git_fingerprint 取 commit'
    assert "'code_dirty'" in src or '"code_dirty"' in src


# ═══════════════════════════════════════════════════════════════════
#  W4.11 — MIDIToREMI 委托给 FastMIDIToREMI（唯一权威实现）
# ═══════════════════════════════════════════════════════════════════

def test_midi_converters_agree(tmp_path):
    """同一份 MIDI 经两个转换器必须产出**完全相同**的 token 流。

    用合成 MIDI 而不是 `data/raw/MIDI` 下的样本：raw 语料不入库，
    CI checkout 中该目录为空，旧实现会走 `pytest.skip` 导致 skip 数增长、
    且“唯一权威实现”这条回归在 CI 里从未真正执行。
    """
    import mido

    from chopinote_dataset.converter import MIDIToREMI
    from chopinote_dataset.fast_converter import FastMIDIToREMI

    mid = mido.MidiFile(ticks_per_beat=96)
    track = mido.MidiTrack()
    mid.tracks.append(track)
    track.append(mido.MetaMessage('set_tempo', tempo=500000, time=0))
    track.append(mido.MetaMessage('time_signature', numerator=4,
                                  denominator=4, time=0))
    track.append(mido.MetaMessage('key_signature', key='C', time=0))
    track.append(mido.Message('program_change', program=0, channel=0, time=0))
    for pitch in (60, 64, 67, 72):
        track.append(mido.Message('note_on', note=pitch, velocity=64,
                                  channel=0, time=0))
        track.append(mido.Message('note_off', note=pitch, velocity=0,
                                  channel=0, time=96))
    track.append(mido.MetaMessage('end_of_track', time=0))
    path = tmp_path / 'converter_parity.mid'
    mid.save(path)

    a = MIDIToREMI().convert(str(path))
    b = FastMIDIToREMI().convert(str(path))
    assert a == b, (
        f'两个 MIDI 转换器输出不一致（{len(a)} vs {len(b)} token）')


# ═══════════════════════════════════════════════════════════════════
#  续训步数显示（W5 附带发现）
# ═══════════════════════════════════════════════════════════════════

def test_resume_step_logging_does_not_double_count():
    """续训时日志的 `Step X/total` 不得把 resume 偏移叠加两次。

    实测：从 `step_250.pt` 续训，日志打印 "Step 520/2000"，而
    `global_step` 只有 270 —— `local_step` 本身已从 `resume_start`
    起算，再加 `resume_offset` 就重复计数，导致进度条与 JSONL 指标
    的 step 对不上（续训后 2 倍速「跑」到 2000 的错觉）。
    """
    src = (ROOT / 'chopinote_model/train.py').read_text(encoding='utf-8')
    assert 'resume_offset = 0' in src, 'resume_offset 未清零 —— 仍会重复计数'
    assert "Step {local_step + resume_offset}" in src or \
           'Step {local_step}/{adjusted_total}' in src

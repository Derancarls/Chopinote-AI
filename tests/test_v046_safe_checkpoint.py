"""v0.4.6 — run.py checkpoint 安全加载测试。

- torch 格式 checkpoint 走 chopinote_model.checkpoint.load_checkpoint（默认
  weights_only=True）；含未信任 pickle 对象时拒绝加载并提示显式 opt-in。
- 只有在确认来源可信时，用户显式设置 CHOPINOTE_ALLOW_INSECURE_CHECKPOINT=1
  才会走 weights_only=False，且 verify 结果标明 safe_load=False。
- JSON mock 检查点仍按 JSON 解析（测试路径）。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

pytest.importorskip('torch')

ROOT = Path(__file__).resolve().parent.parent
TOOLS = ROOT / 'experiments' / 'tools'
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))


class _Untrusted:
    """不在 torch weights_only safe globals 白名单里。"""

    def __init__(self, x=1):
        self.x = x


def test_verify_checkpoint_reads_real_torch_checkpoint(tmp_path):
    import run as run_mod
    import torch
    p = tmp_path / 'ckpt.pt'
    torch.save({
        'step': 12,
        'model_state_dict': {'w': torch.zeros(2, 2)},
        'optimizer_state_dict': {},
        'config': {},
        'tokenizer_vocab': {0: 'A'},
        'tokenizer_fingerprint': {'vocab_size': 1, 'vocab_hash': 'h'},
        'executed_phases': ['pretrain', 'finetune'],
    }, p)
    v = run_mod.verify_checkpoint(p)
    assert v['ok'] is True, v
    assert v['step'] == 12
    assert v['safe_load'] is True
    assert v['has_tokenizer_vocab'] is True
    assert v['executed_phases'] == ['pretrain', 'finetune']


def test_verify_checkpoint_refuses_untrusted_pickle_without_opt_in(tmp_path,
                                                                   monkeypatch):
    import run as run_mod
    import torch
    monkeypatch.delenv('CHOPINOTE_ALLOW_INSECURE_CHECKPOINT', raising=False)
    p = tmp_path / 'evil.pt'
    torch.save({'step': 1, 'model_state_dict': {},
                'evil': _Untrusted(3)}, p)
    v = run_mod.verify_checkpoint(p)
    assert v['ok'] is False, v
    assert v.get('safe_load_refused') is True
    assert 'CHOPINOTE_ALLOW_INSECURE_CHECKPOINT' in v['reason']


def test_verify_checkpoint_allows_explicit_trusted_opt_in(tmp_path, monkeypatch):
    """来源可信时的显式兼容路径：opt-in 可以加载，但结果标明非安全模式。"""
    import run as run_mod
    import torch
    p = tmp_path / 'legacy_trusted.pt'
    torch.save({'step': 2, 'model_state_dict': {},
                'legacy': _Untrusted(7)}, p)
    monkeypatch.setenv('CHOPINOTE_ALLOW_INSECURE_CHECKPOINT', '1')
    v = run_mod.verify_checkpoint(p)
    assert v['ok'] is True, v
    assert v['safe_load'] is False
    assert v['step'] == 2


def test_verify_checkpoint_json_mock_still_works(tmp_path):
    import run as run_mod
    p = tmp_path / 'mock.pt'
    p.write_text(json.dumps({
        'step': 3, 'model_state_dict': {'w': [0.0]},
        'executed_phases': ['finetune'],
        'phase_steps_executed': {'finetune': 3},
    }), encoding='utf-8')
    v = run_mod.verify_checkpoint(p)
    assert v['ok'] is True
    assert v['step'] == 3
    assert v['executed_phases'] == ['finetune']
    assert v['phase_steps_executed'] == {'finetune': 3}


def test_verify_checkpoint_rejects_empty_or_missing(tmp_path):
    import run as run_mod
    assert run_mod.verify_checkpoint(tmp_path / 'nope.pt')['ok'] is False
    empty = tmp_path / 'empty.pt'
    empty.write_bytes(b'')
    assert run_mod.verify_checkpoint(empty)['ok'] is False
    bad = tmp_path / 'garbage.pt'
    bad.write_text('not json or torch', encoding='utf-8')
    assert run_mod.verify_checkpoint(bad)['ok'] is False

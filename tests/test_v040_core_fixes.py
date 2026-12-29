"""Regression tests for the v0.4.0 core generation fixes."""
import xml.etree.ElementTree as ET

import torch

from chopinote_abc.database import A1DB
from chopinote_abc.motif import diminish_tokens, purify_tokens
from chopinote_abc.planner import plan_structure
from chopinote_cli.main import _estimate_seed_complexity
from chopinote_cli.remi_grammar import patch_token_sequence
from chopinote_dataset.renderer import REMIToMusicXML
from chopinote_dataset.tokenizer import REMITokenizer
from chopinote_model.checkpoint import load_checkpoint
from chopinote_model.config import ModelConfig
from chopinote_model.model import MusicTransformer


def _tiny_model(tokenizer):
    config = ModelConfig(
        vocab_size=tokenizer.vocab_size,
        d_model=32,
        n_layers=1,
        n_heads=2,
        d_ff=64,
        max_seq_len=64,
        dropout=0.0,
    )
    return MusicTransformer(config).eval()


def test_model_default_returns_tensor_and_aux_is_opt_in():
    tokenizer = REMITokenizer()
    model = _tiny_model(tokenizer)
    tokens = torch.tensor([[1, 4, 5]])

    logits = model(tokens)
    assert isinstance(logits, torch.Tensor)
    assert logits.shape == (1, 3, tokenizer.vocab_size)

    output = model(tokens, return_aux=True)
    assert isinstance(output, tuple)
    assert output[0].shape == logits.shape


def test_voice_bias_is_attention_relation_and_receives_gradients():
    tokenizer = REMITokenizer()
    config = ModelConfig(
        vocab_size=tokenizer.vocab_size,
        d_model=32,
        n_layers=1,
        n_heads=2,
        d_ff=64,
        max_seq_len=32,
        dropout=0.0,
        gradient_checkpointing=False,
        use_section_attention=False,
        use_voice_bias=True,
    )
    model = MusicTransformer(config)

    voices = torch.tensor([[0, 0, 1, 1, 2, 2]])
    positions = torch.zeros_like(voices)
    bias = model._compute_voice_bias(voices, positions)
    assert bias.shape == (1, 1, 6, 6)
    assert bias[0, 0, 2, 3] > 0  # same voice
    assert bias[0, 0, 3, 4] > 0  # same position, different voices
    assert bias[0, 0, 0, 2] == 0  # structural token is not voice-conditioned

    token_ids = tokenizer.tokenize([
        (tokenizer.BAR, None), (tokenizer.POSITION, 0),
        (tokenizer.VOICE, 0), (tokenizer.NOTE_ON, 0),
        (tokenizer.VELOCITY, 4), (tokenizer.DURATION, 4),
        (tokenizer.VOICE, 1), (tokenizer.NOTE_ON, 4),
        (tokenizer.VELOCITY, 4), (tokenizer.DURATION, 4),
    ])
    model(torch.tensor([token_ids])).mean().backward()
    assert model.voice_same_bonus.grad is not None
    assert model.voice_samepos_bonus.grad is not None


def test_renderer_uses_tonic_for_interval_pitch():
    tokenizer = REMITokenizer()
    events = tokenizer.detokenize(tokenizer.tokenize([
        (tokenizer.BAR, None),
        (tokenizer.TONIC, 'D'),
        (tokenizer.POSITION, '0'),
        (tokenizer.PROGRAM, '0'),
        (tokenizer.VOICE, '0'),
        (tokenizer.NOTE_ON, '2'),
        (tokenizer.VELOCITY, '4'),
        (tokenizer.DURATION, '4'),
    ]))
    parsed = REMIToMusicXML()._parse_events(events)
    assert parsed['parts'][(0, 0)][0][0][0]['pitch'] == 64


def test_fast_renderer_preserves_position_gaps(tmp_path):
    output = tmp_path / 'timing.musicxml'
    events = [
        ('<Bar>', None), ('<Tonic', 'C'), ('<TimeSig', '4/4'),
        ('<Position', '0'), ('<Program', '0'), ('<Voice', '0'),
        ('<Note_ON', '0'), ('<Velocity', '4'), ('<Duration', '1'),
        ('<Position', '4'), ('<Note_ON', '4'), ('<Velocity', '4'),
        ('<Duration', '1'),
    ]
    REMIToMusicXML().render(events, str(output), fast_path=True)
    root = ET.parse(output).getroot()
    assert [int(el.text) for el in root.findall('.//forward/duration')][0] == 3


def test_seed_complexity_accepts_detokenized_string_values():
    tokenizer = REMITokenizer()
    tokens = tokenizer.tokenize([
        (tokenizer.BAR, None), (tokenizer.POSITION, '0'),
        (tokenizer.NOTE_ON, '0'), (tokenizer.VELOCITY, '4'),
        (tokenizer.DURATION, '4'),
    ])
    score = _estimate_seed_complexity(torch.tensor([tokens]), tokenizer)
    assert 0.0 <= score <= 10.0


def test_plan_forms_and_seed_metadata():
    tokenizer = REMITokenizer()
    seed = tokenizer.tokenize([
        (tokenizer.BAR, None), (tokenizer.TONIC, 'C'),
        (tokenizer.TIMESIG, '3/4'), (tokenizer.TEMPO, 90),
        (tokenizer.PROGRAM, 0),
    ])
    for form in ('rondo', 'aba', 'theme-variations'):
        sections = plan_structure(seed, tokenizer, 10, form, 1)
        assert sum(section.bars for section in sections) == 9
        assert all(section.time_signature == '3/4' for section in sections)
        assert all(section.tempo == 90 for section in sections)
        assert all(section.programs == [0] for section in sections)


def test_framework_preserves_metadata_and_programs():
    tokenizer = REMITokenizer()
    seed = tokenizer.tokenize([
        (tokenizer.BAR, None), (tokenizer.TONIC, 'C'),
        (tokenizer.TIMESIG, '3/4'), (tokenizer.TEMPO, 90),
        (tokenizer.PROGRAM, 0),
    ])
    a1 = A1DB(plan_structure(seed, tokenizer, 2, 'aba', 1))
    framework = [tokenizer.decode_token(t) for t in
                 a1.build_framework(tokenizer, [0], 1)]
    assert '<TimeSig 3/4>' in framework
    assert '<Tempo 90>' in framework
    # W1.2: 框架只到小节头。Program/Position/Voice 属于小节体，由模型按
    # grammar 状态机采样（语料 0 个小节在头部出现 Program）。
    assert not any(t.startswith('<Position') for t in framework)
    assert not any(t.startswith('<Voice') for t in framework)
    assert not any(t.startswith('<Program') for t in framework)


def test_motif_purification_and_discrete_diminution():
    tokenizer = REMITokenizer()
    tokens = tokenizer.tokenize([
        (tokenizer.DYNAMIC, 'ff'), (tokenizer.VELOCITY, 6),
        (tokenizer.NOTE_ON, 2), (tokenizer.DURATION, 4),
    ])
    purified = purify_tokens(tokens, tokenizer)
    assert [tokenizer.decode_token(t) for t in purified] == [
        '<Velocity 4>', '<Note_ON 2>', '<Duration 4>',
    ]
    diminished = diminish_tokens(purified, tokenizer)
    assert tokenizer.decode_token(diminished[-1]) == '<Duration 2>'


def test_grammar_patch_emits_one_duration_for_chord():
    tokenizer = REMITokenizer()
    onsets = [
        tokenizer.encode_token('<Note_ON 0>'),
        tokenizer.encode_token('<Note_ON 4>'),
        tokenizer.encode_token('<Duration 4>'),
    ]
    patched = patch_token_sequence(onsets, tokenizer)
    decoded = [tokenizer.decode_token(t) for t in patched]
    assert decoded.count('<Duration 4>') == 1
    assert any(t.startswith('<Velocity') for t in decoded)


def test_checkpoint_safe_config_allowlist(tmp_path):
    path = tmp_path / 'safe.pt'
    torch.save({
        'step': 1,
        'config': ModelConfig(vocab_size=654),
        'model_state_dict': {},
    }, path)
    checkpoint = load_checkpoint(path)
    assert checkpoint['step'] == 1
    assert isinstance(checkpoint['config'], ModelConfig)

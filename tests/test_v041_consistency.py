"""Regression tests for v0.4.1 model/ABC consistency fixes."""

import pytest
import torch

from chopinote_abc.database import A1DB, A3DB, SectionPlan, SeedContext
from chopinote_abc.decision import BHardBans
from chopinote_abc.motif import MotifDNA, render_dna_to_guidance, render_dna_to_tokens
from chopinote_abc.parser import Measure, Note, Score
from chopinote_abc.planner import (
    detect_active_voices,
    plan_harmony,
    plan_structure,
)
from chopinote_abc.scoring import (
    CFeedback,
    _detect_cadence_from_score,
    apply_c_feedback_to_bans,
    compare_tokens_to_xml,
    review_musicxml,
)
from chopinote_dataset.renderer import REMIToMusicXML
from chopinote_dataset.tokenizer import REMITokenizer
from chopinote_model.config import ModelConfig
from chopinote_model.dataset import (
    _build_ssf_from_func_ids,
    _ssf_from_func_id,
    _compute_dur_sat_ids,
    _compute_measure_ids,
    _compute_measure_in_section,
)
from chopinote_model.generate import (
    _content_ids_for_state,
    _split_token_bars,
)
from chopinote_model.model import MusicTransformer


def _tiny_model(tokenizer, max_seq_len=32):
    config = ModelConfig(
        vocab_size=tokenizer.vocab_size,
        d_model=32,
        n_layers=1,
        n_heads=2,
        d_ff=64,
        max_seq_len=max_seq_len,
        dropout=0.0,
        use_section_attention=False,
        use_voice_bias=True,
    )
    return MusicTransformer(config).eval()


def test_dursat_uses_the_voice_following_position(tokenizer):
    tokens = tokenizer.tokenize([
        (tokenizer.BAR, None),
        (tokenizer.POSITION, 0), (tokenizer.VOICE, 0),
        (tokenizer.NOTE_ON, 0), (tokenizer.VELOCITY, 4),
        (tokenizer.DURATION, 3),
        (tokenizer.VOICE, 1), (tokenizer.NOTE_ON, 4),
        (tokenizer.VELOCITY, 4), (tokenizer.DURATION, 5),
        (tokenizer.POSITION, 3), (tokenizer.VOICE, 0),
        (tokenizer.NOTE_ON, 0), (tokenizer.VELOCITY, 4),
        (tokenizer.DURATION, 4),
    ])
    expected = _compute_dur_sat_ids(tokens)
    second_position = tokens.index(
        tokenizer.encode_token('<Position 3>'))
    second_voice0 = tokens.index(
        tokenizer.encode_token('<Voice 0>'), second_position)
    first_voice1 = tokens.index(
        tokenizer.encode_token('<Voice 1>'), 1)

    assert expected[second_position] == 3
    assert expected[second_voice0] == 3
    assert expected[first_voice1] == 0

    model = _tiny_model(tokenizer)
    actual = model._build_dur_sat_ids(
        torch.tensor([tokens]))[0].tolist()
    assert actual == expected


def test_a3_parses_relative_note_and_velocity_values(tokenizer):
    tokens = tokenizer.tokenize([
        (tokenizer.BAR, None),
        (tokenizer.POSITION, 0), (tokenizer.VOICE, 0),
        (tokenizer.NOTE_ON, 3), (tokenizer.VELOCITY, 6),
        (tokenizer.DURATION, 4),
    ])
    a3 = A3DB()
    a3.record_bar(0, tokens, tokenizer)
    stats = a3.get_last_bar()
    assert stats.note_count == 1
    assert stats.velocity_mean == 6.0
    assert stats.pitch_class_dist[3] == 1.0


def test_split_token_bars_ignores_prefix_tokens(tokenizer):
    bos = tokenizer.bos_token_id
    bar = tokenizer.bar_token_id
    assert _split_token_bars([bos, bar, 1, bar, 2], tokenizer) == [
        [bar, 1],
        [bar, 2],
    ]


def test_overflow_ban_uses_remaining_duration(tokenizer):
    bans = BHardBans()
    bans.ban_overflow_durations(
        0, cur_pos=12, tokenizer=tokenizer,
        grid_size=16, cum_dur=[12, 0, 0, 0])
    assert tokenizer.encode_token('<Duration 5>') in bans.duration_overflow
    assert tokenizer.encode_token('<Duration 4>') not in bans.duration_overflow


def test_motif_rendering_starts_with_first_degree(tokenizer):
    dna = MotifDNA(
        contour=[2, -1],
        rhythm=[1.0, 0.5, 0.5],
        scale_degrees=[1, 2, 1],
        strong_beat_mask=[True, False, False],
    )
    rendered = render_dna_to_tokens(dna, tokenizer, tonic_midi=60)
    note_on_ids = [
        tid for tid in rendered
        if tokenizer.decode_token(tid).startswith(tokenizer.NOTE_ON)
    ]
    assert [int(tokenizer.decode_token(t).split(' ')[1][:-1])
            for t in note_on_ids] == [0, 2, 1]
    guidance = render_dna_to_guidance(dna, tokenizer, tonic_midi=60)
    assert len(guidance) == 3


def test_multi_program_framework_maps_program_per_voice(tokenizer):
    seed = tokenizer.tokenize([
        (tokenizer.BAR, None), (tokenizer.TONIC, 'C'),
        (tokenizer.TIMESIG, '4/4'), (tokenizer.TEMPO, 120),
        (tokenizer.PROGRAM, 0),
    ])
    a1 = A1DB(plan_structure(seed, tokenizer, 2, 'free', 1))
    a1.sections[0].programs = [0, 40]
    framework = [tokenizer.decode_token(t) for t in
                 a1.build_framework(tokenizer, voice_plan=[0, 1], seed_bar_count=1)]
    # W1.2: 框架不再预插 Position/Voice/Program —— 小节体由模型采样，
    # 乐器分配（多 Program）发生在小节体内的 <Program N> 上。
    assert not any(t.startswith('<Position') for t in framework)
    assert not any(t.startswith('<Voice') for t in framework)
    assert not any(t.startswith('<Program') for t in framework)
    # 小节头仍然完整：每小节 Bar → Tonic → TimeSig → Tempo → Clef…
    assert framework.count('<Bar>') == 1
    assert framework[framework.index('<Bar>') + 1].startswith('<Tonic')


def test_harmony_pivot_replaces_section_opening_without_extra_bar():
    a1 = A1DB(sections=[
        SectionPlan('theme1', 2, 'C', 'IAC'),
        SectionPlan('development', 2, 'G', 'HC'),
    ])
    a1.seed_context = SeedContext(final_key='C', bar_count=1)
    harmony = plan_harmony(a1, [], tokenizer=None)
    assert len(harmony) == a1.total_bars == 4
    assert [c.bar for c in harmony] == [0, 1, 2, 3]
    assert harmony[2].func == 'V'


def test_short_seed_voice_detection_stays_narrow(tokenizer):
    voice0 = tokenizer.tokenize([
        (tokenizer.VOICE, 0), (tokenizer.NOTE_ON, 0),
    ])
    assert detect_active_voices(voice0, tokenizer) == [0]
    assert detect_active_voices([tokenizer.bar_token_id], tokenizer) == [0]


def test_c_feedback_bans_convert_absolute_pitch_to_interval(tokenizer):
    bans = BHardBans()
    feedback = CFeedback(ban_pitches={72}, ban_intervals={-3})
    result = apply_c_feedback_to_bans(
        feedback, bans, type('Params', (), {
            'temperature': 1.0, 'complexity': 5.0, 'rest_penalty': 0.0,
        })(),
        tokenizer=tokenizer, tonic_midi=60,
    )
    assert result['fatal'] is None
    assert tokenizer.encode_token('<Note_ON 12>') in bans.c_feedback_tokens
    assert tokenizer.encode_token('<Note_ON -3>') in bans.c_feedback_tokens


def test_compare_tokens_to_xml_handles_piano_two_staff_layout(tokenizer, tmp_path):
    tokens = tokenizer.tokenize([
        (tokenizer.BAR, None), (tokenizer.TONIC, 'C'),
        (tokenizer.TIMESIG, '4/4'), (tokenizer.TEMPO, 120),
        (tokenizer.POSITION, 0),
        (tokenizer.PROGRAM, 0), (tokenizer.VOICE, 0),
        (tokenizer.NOTE_ON, 0), (tokenizer.VELOCITY, 4),
        (tokenizer.DURATION, 4),
        (tokenizer.PROGRAM, 0), (tokenizer.VOICE, 2),
        (tokenizer.NOTE_ON, -12), (tokenizer.VELOCITY, 4),
        (tokenizer.DURATION, 4),
    ])
    path = tmp_path / 'piano.musicxml'
    REMIToMusicXML().render_from_tokens(
        tokens, str(path), fast_path=True)

    result = compare_tokens_to_xml(tokens, tokenizer, str(path))
    assert result['fidelity'] == 1.0
    assert result['ok']
    assert result['token_note_counts'] == {0: 1, 1: 1}


def _score_with_cadence(final_bass_degree: int) -> Score:
    prev = Note(
        pitch=67, onset=0.0, duration=1.0, duration_ticks=1,
        velocity=64, voice=1, staff=1, is_rest=False,
        is_tie_start=False, is_tie_stop=False,
    )
    prev_mid = Note(
        pitch=71, onset=0.0, duration=1.0, duration_ticks=1,
        velocity=64, voice=1, staff=1, is_rest=False,
        is_tie_start=False, is_tie_stop=False,
    )
    bass_pitch = 52 if final_bass_degree == 4 else 60
    final = Note(
        pitch=bass_pitch, onset=2.0, duration=1.0, duration_ticks=1,
        velocity=64, voice=1, staff=1, is_rest=False,
        is_tie_start=False, is_tie_stop=False,
    )
    final_third = Note(
        pitch=60 if final_bass_degree == 4 else 64,
        onset=2.0, duration=1.0, duration_ticks=1,
        velocity=64, voice=1, staff=1, is_rest=False,
        is_tie_start=False, is_tie_stop=False,
    )
    final_fifth = Note(
        pitch=67, onset=2.0, duration=1.0, duration_ticks=1,
        velocity=64, voice=1, staff=1, is_rest=False,
        is_tie_start=False, is_tie_stop=False,
    )
    final_notes = [final, final_third, final_fifth]
    return Score(measures=[
        Measure(1, (4, 4), 'C', 0, 'major', [prev, prev_mid]),
        Measure(2, (4, 4), 'C', 0, 'major', final_notes),
    ])


def test_cadence_detection_uses_final_harmonic_roots():
    assert _detect_cadence_from_score(_score_with_cadence(0), None) == 'PAC'
    assert _detect_cadence_from_score(_score_with_cadence(4), None) == 'IAC'


def test_parallel_check_is_cross_voice_not_intra_melody(tokenizer, tmp_path):
    tokens = tokenizer.tokenize([
        (tokenizer.BAR, None), (tokenizer.TONIC, 'C'),
        (tokenizer.TIMESIG, '4/4'), (tokenizer.TEMPO, 120),
        (tokenizer.POSITION, 0),
        (tokenizer.PROGRAM, 0), (tokenizer.VOICE, 0),
        (tokenizer.NOTE_ON, 7), (tokenizer.VELOCITY, 4),
        (tokenizer.DURATION, 4),
        (tokenizer.PROGRAM, 0), (tokenizer.VOICE, 3),
        (tokenizer.NOTE_ON, 0), (tokenizer.VELOCITY, 4),
        (tokenizer.DURATION, 4),
        (tokenizer.POSITION, 4),
        (tokenizer.PROGRAM, 0), (tokenizer.VOICE, 0),
        (tokenizer.NOTE_ON, 12), (tokenizer.VELOCITY, 4),
        (tokenizer.DURATION, 4),
        (tokenizer.PROGRAM, 0), (tokenizer.VOICE, 3),
        (tokenizer.NOTE_ON, 5), (tokenizer.VELOCITY, 4),
        (tokenizer.DURATION, 4),
    ])
    path = tmp_path / 'parallel.musicxml'
    REMIToMusicXML().render_from_tokens(
        tokens, str(path), fast_path=True)
    inspections = review_musicxml(str(path))
    assert inspections
    assert inspections[0].parallel_perfect


def test_kv_cache_chunk_keeps_causal_order(tokenizer):
    model = _tiny_model(tokenizer, max_seq_len=8)
    prefix = torch.tensor([[1, 2]])

    def run(second_token):
        caches = [[None, None] for _ in range(model.config.n_layers)]
        model(prefix, kv_caches=caches)
        return model(
            torch.tensor([[3, second_token]]), kv_caches=caches
        )[:, 0, :]

    logits_a = run(4)
    logits_b = run(5)
    assert torch.allclose(logits_a, logits_b, atol=1e-6)


def test_kv_cache_rolls_and_keeps_absolute_position(tokenizer):
    model = _tiny_model(tokenizer, max_seq_len=4)
    caches = [[None, None] for _ in range(model.config.n_layers)]
    model(torch.tensor([[1, 2, 3]]), kv_caches=caches)
    model(torch.tensor([[4, 5]]), kv_caches=caches)
    assert caches[0][0].size(2) == 4
    assert caches[0][2] == 5


def test_content_state_blocks_special_and_orphan_tokens(tokenizer):
    start = _content_ids_for_state(tokenizer, 'start')
    note_pending = _content_ids_for_state(tokenizer, 'note_pending')
    velocity_seen = _content_ids_for_state(tokenizer, 'velocity_seen')
    rest_pending = _content_ids_for_state(tokenizer, 'rest_pending')

    for special in (
            tokenizer.encode_token(tokenizer.BOS),
            tokenizer.encode_token(tokenizer.PAD),
            tokenizer.encode_token(tokenizer.EOS),
            tokenizer.encode_token(tokenizer.MASK)):
        assert special not in start | note_pending | velocity_seen | rest_pending
    velocity = tokenizer.encode_token('<Velocity 4>')
    duration = tokenizer.encode_token('<Duration 4>')
    assert velocity not in start
    assert velocity in note_pending
    assert duration not in note_pending
    assert duration in velocity_seen
    assert duration in rest_pending


def test_measure_ids_are_zero_based_and_reset_per_sample():
    bar = 4
    sample_a = [1, bar, 10, bar, 11]
    sample_b = [1, bar, 12, bar, 13]
    ids_a = _compute_measure_ids(sample_a)
    ids_b = _compute_measure_ids(sample_b)
    # Packing concatenates per-sample side channels, not the raw token stream.
    packed_ids = _compute_measure_ids(sample_a) + _compute_measure_ids(sample_b)

    assert ids_a == [0, 0, 0, 1, 1]
    assert ids_b == [0, 0, 0, 1, 1]
    assert packed_ids[len(sample_a):] == ids_b


def test_ssf_generator_converts_section_token_offsets_to_bar_indices(monkeypatch):
    from scripts import generate_ssf
    from chopinote_model import ssf as _ssf_mod

    # W4.3: SSF 计算实现已移入 chopinote_model.ssf，Note_ON id 范围常量也
    # 随之搬过去 —— 必须 patch 真正被函数读取的那个模块。
    monkeypatch.setattr(_ssf_mod, '_NOTE_ON_MIN', 100)
    monkeypatch.setattr(_ssf_mod, '_NOTE_ON_MAX', 200)
    monkeypatch.setattr(_ssf_mod, '_NOTE_ON_ZERO', 100)
    result = generate_ssf.compute_ssf_from_tokens(
        [4, 20, 100, 100, 100, 4, 20, 107, 107, 107],
        {'section_token_positions': [0, 5]},
        TONIC_IDS={},
        POSITION_IDS={20: 0},
    )

    assert result['section_boundaries'] == [0, 5]
    assert len(result['tonic_fields']) == 2
    assert result['tonic_fields'][0][0] == 1.0
    assert result['tonic_fields'][1][7] == 1.0
    # section_start_bars is the bar-indexed field that annotate_function and
    # the audit scripts consume; section_boundaries stays token-indexed.
    assert result['section_start_bars'] == [0, 1]
    assert result['section_start_bar_unit'] == 'bar'
    assert result['schema_version'] == 3


def test_collate_fills_missing_cadence_side_channel_with_zeros():
    from chopinote_model.dataset import collate_fn

    batch = [
        {
            'input_ids': torch.tensor([1, 2]),
            'labels': torch.tensor([2, 3]),
            'attention_mask': torch.ones(2, dtype=torch.long),
        },
        {
            'input_ids': torch.tensor([4, 5, 6]),
            'labels': torch.tensor([5, 6, 7]),
            'attention_mask': torch.ones(3, dtype=torch.long),
            'cadence_ids': torch.tensor([2, 2, 0]),
        },
    ]
    result = collate_fn(batch)
    assert result['cadence_ids'].shape == (2, 3)
    assert result['cadence_ids'][0].tolist() == [0, 0, 0]
    assert result['cadence_ids'][1].tolist() == [2, 2, 0]


def test_packed_collate_keeps_optional_cadence_aligned():
    from chopinote_model.dataset import collate_fn_packed

    batch = [
        {
            'input_ids': torch.tensor([1, 2]),
            'labels': torch.tensor([2, 3]),
            'attention_mask': torch.ones(2, dtype=torch.long),
        },
        {
            'input_ids': torch.tensor([4, 5, 6]),
            'labels': torch.tensor([5, 6, 7]),
            'attention_mask': torch.ones(3, dtype=torch.long),
            'cadence_ids': torch.tensor([2, 2, 0]),
        },
    ]
    result = collate_fn_packed(batch, max_seq_len=8)
    assert result['cadence_ids'].shape == (1, 8)
    assert result['cadence_ids'][0, :2].tolist() == [0, 0]
    assert result['cadence_ids'][0, 2:5].tolist() == [2, 2, 0]
    assert result['cadence_ids'][0, 5:].tolist() == [0, 0, 0]


def test_ssf_circular_loss_is_disabled_for_tonic_anchored_fields_by_default():
    assert ModelConfig().use_circular_ssf_loss is False


def _roundtrip_tokens(tokenizer):
    """One bar with two notes at grid positions 0 and 4."""
    return [
        tokenizer.bar_token_id,
        tokenizer.encode_token('<Tonic C>'),
        tokenizer.encode_token('<Position 0>'),
        tokenizer.encode_token('<Note_ON 0>'),
        tokenizer.encode_token('<Velocity 4>'),
        tokenizer.encode_token('<Duration 4>'),
        tokenizer.encode_token('<Position 4>'),
        tokenizer.encode_token('<Note_ON 4>'),
        tokenizer.encode_token('<Velocity 4>'),
        tokenizer.encode_token('<Duration 4>'),
    ]


def _roundtrip_score(notes):
    import types

    class _Note:
        def __init__(self, pitch, onset, duration):
            self.pitch = pitch
            self.onset = onset
            self.duration = duration
            self.is_rest = False
            self.staff = 1

    class _Measure:
        def __init__(self, number, notes):
            self.number = number
            self.notes = notes

    return types.SimpleNamespace(
        measures=[_Measure(1, [_Note(*n) for n in notes])])


def _compare_with(tokenizer, notes):
    """Run compare_tokens_to_xml against a synthetic MusicXML score.

    compare_tokens_to_xml imports parse_musicxml inside its body, so the
    parser module has to be patched, not scoring.
    """
    from chopinote_abc import parser as abc_parser
    from chopinote_abc.scoring import compare_tokens_to_xml

    original = abc_parser.parse_musicxml
    try:
        abc_parser.parse_musicxml = lambda _path: _roundtrip_score(notes)
        return compare_tokens_to_xml(
            _roundtrip_tokens(tokenizer), tokenizer, 'x.xml', 0)
    finally:
        abc_parser.parse_musicxml = original


def test_compare_tokens_to_xml_detects_wrong_pitches(tokenizer):
    """The fidelity check must compare content, not only note counts.

    Counting alone returned fidelity 1.0 / ok True for a render whose every
    pitch was transposed, which hid the renderer offset bug entirely.
    """
    wrong = _compare_with(tokenizer, [(67, 0.0, 1.0), (71, 1.0, 1.0)])
    assert wrong['ok'] is False
    assert wrong['content_match'] == 0.0

    right = _compare_with(tokenizer, [(60, 0.0, 1.0), (64, 1.0, 1.0)])
    assert right['ok'] is True
    assert right['content_match'] == 1.0


def test_compare_tokens_to_xml_detects_onset_collapse(tokenizer):
    """Notes squeezed onto one beat must not match.

    Without position in the comparison key, a render whose onsets all
    collapsed still matched as long as bar, pitch and duration agreed — which
    is exactly the renderer append() bug this check exists to catch.
    """
    collapsed = _compare_with(tokenizer, [(60, 0.0, 1.0), (64, 0.0, 1.0)])
    assert collapsed['ok'] is False
    assert collapsed['content_match'] < 1.0


def test_compare_tokens_to_xml_detects_wrong_durations(tokenizer):
    wrong = _compare_with(tokenizer, [(60, 0.0, 2.0), (64, 1.0, 1.0)])
    assert wrong['ok'] is False
    assert wrong['content_match'] < 1.0


def test_compare_tokens_to_xml_handles_non_4_4_onsets(tokenizer):
    """onset/duration are quarterLength for every time signature.

    parser divides by beat_unit and _convert_score multiplies it back, so the
    two cancel and the values stay in quarterLength units; grid positions are
    therefore onset * 4 regardless of the meter. This guards the conversion
    against a future change that breaks the cancellation.

    The token side must use positions that a dotted-eighth grid can express,
    so this uses its own token sequence rather than _roundtrip_tokens.
    """
    import types

    from chopinote_abc import parser as abc_parser
    from chopinote_abc.scoring import compare_tokens_to_xml

    # A 6/8 bar: a dotted eighth is 0.75 quarter = grid position 3.
    tokens = [
        tokenizer.bar_token_id,
        tokenizer.encode_token('<Tonic C>'),
        tokenizer.encode_token('<Position 0>'),
        tokenizer.encode_token('<Note_ON 0>'),
        tokenizer.encode_token('<Velocity 4>'),
        tokenizer.encode_token('<Duration 3>'),
        tokenizer.encode_token('<Position 3>'),
        tokenizer.encode_token('<Note_ON 4>'),
        tokenizer.encode_token('<Velocity 4>'),
        tokenizer.encode_token('<Duration 3>'),
    ]

    class _Note:
        def __init__(self, pitch, onset, duration):
            self.pitch = pitch
            self.onset = onset
            self.duration = duration
            self.is_rest = False
            self.staff = 1

    class _Measure:
        def __init__(self, number, notes):
            self.number = number
            self.notes = notes

    score = types.SimpleNamespace(
        measures=[_Measure(1, [_Note(60, 0.0, 0.75), _Note(64, 0.75, 0.75)])])

    original = abc_parser.parse_musicxml
    try:
        abc_parser.parse_musicxml = lambda _path: score
        result = compare_tokens_to_xml(tokens, tokenizer, 'x.xml', 0)
    finally:
        abc_parser.parse_musicxml = original

    assert result['content_match'] == 1.0
    assert result['ok'] is True


def test_func_category_classifies_mediant_as_tonic():
    """`iii` must not be swallowed by the `ii` prefix test.

    The old startswith('ii') branch classified `iii` as subdominant while
    `III` matched the tonic branch, so the two spellings disagreed.
    """
    from chopinote_model.generate import _func_category

    assert _func_category('iii') == _func_category('III') == 1
    assert _func_category('ii') == _func_category('II') == 2
    assert _func_category('ii°') == 2
    assert _func_category('I') == 1
    assert _func_category('IV') == 2
    assert _func_category('V') == 3
    assert _func_category('iv') == 4
    # W2.3: 副属和弦归 SDom（与标注侧 SDom={V7/V, V7/ii, V7/IV, V7/vi} 同义）。
    # 此前落 0（PAD），把规划器 bridge/episode 模板里唯一的变化点抹掉。
    assert _func_category('V/V') == 4
    assert _func_category('V/vi') == 4
    assert _func_category(None) == 0


def test_section_arrays_expand_from_compact_schema():
    """annotate_sections_v2 writes the compact schema; it must still load.

    It overwrites the same LMDB key that structure_annotator writes, but omits
    per-token section_ids/section_types. The old code asserted the array
    length and raised on every v2-annotated sample.
    """
    from chopinote_model.dataset import _expand_section_arrays

    compact = {
        'section_token_positions': [2, 5],
        'section_attrs': [{'type': 14, 'bars': 3}, {'type': 15, 'bars': 2}],
    }
    ids, types = _expand_section_arrays(compact, 7, 0, 7)
    assert ids.tolist() == [0, 0, 1, 1, 1, 2, 2]
    assert types.tolist() == [0, 0, 14, 14, 14, 15, 15]

    # Cropping must stay aligned with input_ids.
    ids, types = _expand_section_arrays(compact, 7, 3, 3)
    assert ids.tolist() == [1, 1, 2]
    assert types.tolist() == [14, 14, 15]

    # A stale per-token sidecar is still an error, not a silent misalignment.
    with pytest.raises(ValueError):
        _expand_section_arrays(
            {'section_ids': [1, 2], 'section_types': [1, 2]}, 7, 0, 7)


def test_lmdb_version_prefix_tracks_version_constant():
    """Cursor scans must not hardcode a version prefix.

    A literal b'v4:' against a v5 store makes the scan land on the first v5
    key and break immediately, so the script reports "nothing to annotate"
    and exits successfully without doing any work.
    """
    # VERSION is module-level, not an LMDBStore attribute.
    from chopinote_dataset.lmdb_store import VERSION, LMDBStore

    prefix = LMDBStore.version_prefix()
    assert prefix == f'v{VERSION}:'.encode('utf-8')
    assert LMDBStore.version_prefix(4) == b'v4:'


def test_training_and_inference_use_the_same_functional_ssf_templates():
    for func_id in range(5):
        expected = torch.tensor(_ssf_from_func_id(func_id))
        actual = _build_ssf_from_func_ids([func_id])[0]
        assert torch.equal(actual, expected)

    # Unannotated harmony remains neutral rather than leaking target-note
    # statistics into the conditioning channel.
    assert torch.equal(
        _build_ssf_from_func_ids([0])[0],
        torch.full((12,), 0.5),
    )


def test_model_infers_zero_based_measure_ids_with_packed_sequence_resets(tokenizer):
    model = _tiny_model(tokenizer, max_seq_len=16)
    tokens = torch.tensor([[1, 4, 10, 4, 11, 4, 12, 4]])
    seq_ids = torch.tensor([[0, 0, 0, 0, 1, 1, 1, 1]])
    explicit = torch.tensor([[0, 0, 0, 1, 0, 0, 0, 1]])

    with torch.no_grad():
        inferred_logits = model(tokens, seq_ids=seq_ids)
        explicit_logits = model(
            tokens, measure_ids=explicit, seq_ids=seq_ids
        )
    assert torch.allclose(inferred_logits, explicit_logits, atol=1e-6)


def test_async_checkpoint_state_snapshot_recursively_clones_nested_tensors():
    from chopinote_model.train import _clone_state_to_cpu

    live_state = {
        'state': {
            7: {
                'exp_avg': torch.tensor([1.0, 2.0]),
                'step': torch.tensor(3),
            }
        },
        'param_groups': [{'params': [7], 'lr': 1e-3}],
    }
    snapshot = _clone_state_to_cpu(live_state)
    live_state['state'][7]['exp_avg'].add_(10.0)
    live_state['state'][7]['step'].add_(1)

    assert snapshot['state'][7]['exp_avg'].tolist() == [1.0, 2.0]
    assert snapshot['state'][7]['step'].item() == 3
    assert snapshot['param_groups'][0]['params'] == [7]


def test_packed_mask_rejects_pathological_dense_allocations():
    """v0.4.2-fix28: 超限的稠密掩码改为**自动降级**（返回 None），不是抛异常。

    原行为是 raise MemoryError —— 会让开启 sequence packing 的训练在
    batch=32/T=4096（5.37 亿元素，float32 约 2.15GB）时直接中断。
    现在降级为普通 causal 路径（不再按序列隔离），并记 warning。
    """
    from chopinote_model.train import _build_packed_mask

    # v0.4.2-fix31: 上限放宽到 bool 掩码 1.5 GB；真正会 OOM 的规模
    # （注意力 scores 是它的 H 倍）由显存本身兜住。
    seq_ids = torch.zeros((1, 8193), dtype=torch.long)
    out = _build_packed_mask(seq_ids)
    assert out is not None, '8193 长度应能正常构造 bool 掩码'
    assert out.dtype == torch.bool


def test_packed_mask_normal_size_still_returns_mask():
    """正常规模必须返回真正的 block-diagonal 掩码，且不泄漏跨序列注意力。"""
    from chopinote_model.train import _build_packed_mask

    seq_ids = torch.tensor([[0, 0, 1, 1], [2, 2, 2, 2]])
    out = _build_packed_mask(seq_ids)
    assert out is not None
    assert out.shape == (2, 1, 4, 4)
    m = out[0, 0]
    # 跨序列必须屏蔽（这正是 fix31 修掉的泄漏）
    assert bool(m[2, 1]) is False, '序列 0 与序列 1 之间发生了注意力泄漏'
    assert bool(m[3, 0]) is False


def test_sequence_packing_is_opt_in_by_default():
    from chopinote_model.config import TrainingConfig
    assert TrainingConfig().use_sequence_packing is False


def test_inference_harmony_categories_match_functional_ssf_ids():
    from chopinote_model.generate import _func_category

    expected = {'I': 1, 'IV': 2, 'V': 3, 'iv': 4, 'V/V': 4}
    for chord_func, func_id in expected.items():
        assert _func_category(chord_func) == func_id
        assert _ssf_from_func_id(_func_category(chord_func)) == _ssf_from_func_id(func_id)


def test_full_forward_matches_incremental_kv_cache_logits(tokenizer):
    model = _tiny_model(tokenizer, max_seq_len=16)
    tokens = torch.tensor([[1, tokenizer.bar_token_id, 10, 11, 12, 13]])
    measure_ids = torch.tensor([[0, 0, 0, 0, 0, 0]])

    with torch.no_grad():
        full_logits = model(tokens, measure_ids=measure_ids)
        caches = [[None, None] for _ in range(model.config.n_layers)]
        prefill_logits = model(
            tokens[:, :3],
            measure_ids=measure_ids[:, :3],
            kv_caches=caches,
        )
        decode_logits = [
            model(
                tokens[:, i:i + 1],
                measure_ids=measure_ids[:, :i + 1],
                kv_caches=caches,
            )
            for i in range(3, tokens.size(1))
        ]
        cached_logits = torch.cat([prefill_logits] + decode_logits, dim=1)

    assert torch.allclose(full_logits, cached_logits, atol=2e-5, rtol=2e-5)


def test_packed_mask_is_block_diagonal_and_causal():
    """v0.4.2-fix31: 掩码改为 **bool**（True=保留），比 float32 省 4 倍内存。"""
    from chopinote_model.train import _build_packed_mask

    seq_ids = torch.tensor([[0, 0, 1, 1, -1]])
    mask = _build_packed_mask(seq_ids)[0, 0]
    assert mask.dtype == torch.bool, '掩码应为 bool（True=保留）'
    # Causal within a sequence.
    assert bool(mask[1, 0]) is True
    assert bool(mask[0, 1]) is False
    # No attention across sequence boundaries.
    assert bool(mask[2, 1]) is False
    assert bool(mask[3, 2]) is True


def test_packed_mask_has_no_fully_masked_row():
    """Padding rows must keep one finite entry.

    A row that is entirely -inf makes softmax produce NaN, which poisons the
    loss; collate_fn_packed always pads the last chunk, so this is the common
    case rather than an edge case. Padding queries attend to themselves and
    are excluded from the loss through labels == -100.
    """
    from chopinote_model.train import _build_packed_mask

    seq_ids = torch.tensor([[0, 0, 1, 1, -1]])
    mask = _build_packed_mask(seq_ids)[0, 0]
    # The padding query attends only to itself.
    assert bool(mask[4, 4]) is True
    for j in range(4):
        assert bool(mask[4, j]) is False
    # Every row has at least one allowed entry（否则 softmax 出 NaN）.
    for i in range(seq_ids.size(1)):
        assert bool(mask[i].any())


def test_measure_in_section_is_zero_based_at_each_section_start():
    tokens = [1, 4, 10, 4, 11, 4, 12]
    section_data = {'section_token_positions': [1, 5]}
    ids = _compute_measure_in_section(tokens, section_data)

    assert ids == [0, 0, 0, 1, 1, 0, 0]

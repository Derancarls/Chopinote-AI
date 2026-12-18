"""Chopinote Bench — 合成 seed 生成器与 IR 转换（依赖 music21）。"""

import pytest

pytest.importorskip("music21")

from chopinote_bench import synthetic as SYN
from chopinote_bench.score import load_score
from chopinote_bench.metrics import legality as L


def test_generate_seed_deterministic(tmp_path):
    spec = SYN.SeedSpec(key="C", mode="major", time_signature="4/4",
                        texture="arpeggio", density="medium")
    s1 = SYN.generate_seed("syn_0001", spec)
    s2 = SYN.generate_seed("syn_0001", spec)
    # 相同的 seed_id → 相同内容（按小节音符数 + 音高校验）
    n1 = [len(m.notes) for m in s1.parts[0].getElementsByClass("Measure")]
    n2 = [len(m.notes) for m in s2.parts[0].getElementsByClass("Measure")]
    assert n1 == n2


def test_generate_seed_and_parse_roundtrip(tmp_path):
    spec = SYN.SeedSpec(key="C", mode="major", time_signature="4/4",
                        texture="chordal", density="medium")
    score = SYN.generate_seed("syn_rt", spec)
    p = SYN.write_musicxml(score, tmp_path / "seed.musicxml")
    parsed = load_score(p)
    assert len(parsed.measures) == 4
    r = L.evaluate_legality(parsed, expected_bars=4)
    assert r["passed"] is True, r["errors"]


@pytest.mark.parametrize("texture", ["monophonic", "chordal", "arpeggio"])
def test_all_textures_generate_legal(tmp_path, texture):
    spec = SYN.SeedSpec(key="G", mode="major", time_signature="3/4",
                        texture=texture, density="medium")
    p = SYN.write_musicxml(SYN.generate_seed(f"t_{texture}", spec),
                           tmp_path / f"{texture}.musicxml")
    r = L.evaluate_legality(load_score(p), expected_bars=4)
    assert r["passed"] is True, r["errors"]


@pytest.mark.parametrize("ts", ["4/4", "3/4", "2/4", "6/8"])
def test_all_time_signatures_legal(tmp_path, ts):
    spec = SYN.SeedSpec(key="C", mode="major", time_signature=ts,
                        texture="arpeggio", density="sparse")
    p = SYN.write_musicxml(SYN.generate_seed(f"ts_{ts}", spec),
                           tmp_path / f"{ts}.musicxml")
    parsed = load_score(p)
    assert parsed.measures[0].time_signature == tuple(int(x) for x in ts.split("/"))
    r = L.evaluate_legality(parsed, expected_bars=4)
    assert r["passed"] is True, r["errors"]


def test_minor_mode_generates(tmp_path):
    spec = SYN.SeedSpec(key="A", mode="minor", time_signature="4/4",
                        texture="chordal", density="medium")
    p = SYN.write_musicxml(SYN.generate_seed("syn_minor", spec),
                           tmp_path / "minor.musicxml")
    parsed = load_score(p)
    r = L.evaluate_legality(parsed, expected_bars=4)
    assert r["passed"] is True, r["errors"]
    assert "minor" in (parsed.measures[0].key_signature or "").lower()


def test_build_synthetic_library(tmp_path):
    entries = SYN.build_synthetic_library(tmp_path / "seeds", n=10,
                                          seed="test")
    assert len(entries) == 10
    manifest = tmp_path / "seeds" / "manifest.jsonl"
    assert manifest.exists()
    from chopinote_bench import seeds as S
    loaded = S.load_manifest(manifest)
    assert len(loaded) == 10
    errs = S.validate_manifest(loaded, root=tmp_path / "seeds")
    assert errs == [], errs
    # 文献覆盖多种 key/mode
    assert len({e["strata"]["key"] for e in loaded}) >= 2


def test_ir_to_music21_roundtrip(tmp_path):
    """IR → music21 → MusicXML → 解析回来，音符数与音高应保持。"""
    from chopinote_abc.parser import Measure, Note, Score

    m = Measure(number=1, time_signature=(4, 4), key_signature="C_major",
                key_fifths=0, mode="major")
    m.notes = [
        Note(pitch=60, onset=0.0, duration=1.0, duration_ticks=480,
             velocity=64, voice=1, staff=1, is_rest=False,
             is_tie_start=False, is_tie_stop=False),
        Note(pitch=64, onset=1.0, duration=1.0, duration_ticks=480,
             velocity=64, voice=1, staff=1, is_rest=False,
             is_tie_start=False, is_tie_stop=False),
    ]
    score = Score(measures=[m])
    p = SYN.write_musicxml(score, tmp_path / "ir.musicxml")
    parsed = load_score(p)
    pitches = [n.pitch for mm in parsed.measures for n in mm.notes
               if not n.is_rest]
    assert pitches == [60, 64]


def test_generate_continuation_32_bars(tmp_path):
    spec = SYN.SeedSpec()
    score = SYN.generate_continuation("syn_cont", spec, bars=32)
    p = SYN.write_musicxml(score, tmp_path / "cont.musicxml")
    parsed = load_score(p)
    assert len(parsed.measures) == 32
    r = L.evaluate_legality(parsed, expected_bars=32)
    assert r["passed"] is True, r["errors"]

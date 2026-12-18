"""Chopinote Bench — seed manifest / 抽样 / 快照（纯 Python，无重依赖）。"""

import json

import pytest

from chopinote_bench import seeds as S
from chopinote_bench.version import SEED_BARS

KEYS = S.ALLOWED_KEYS


def _entry(seed_id, **over):
    e = {
        "seed_id": seed_id,
        "source": "synthetic",
        "file": f"seeds/{seed_id}.musicxml",
        "bars": SEED_BARS,
        "strata": {
            "key": "C", "mode": "major", "time_signature": "4/4",
            "texture": "arpeggio", "density": "medium",
        },
        "license": "CC0",
        "attribution": "test",
        "sha256": "0" * 64,
        "reference_file": None,
    }
    e.update(over)
    return e


def _write_manifest(path, entries):
    with open(path, "w", encoding="utf-8") as f:
        for e in entries:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")


def test_manifest_validation_accepts_valid(tmp_path):
    f = tmp_path / "seeds" / "s1.musicxml"
    f.parent.mkdir(parents=True)
    f.write_text("<x/>")
    import hashlib
    h = hashlib.sha256(f.read_bytes()).hexdigest()
    entry = _entry("s1", sha256=h)
    _write_manifest(tmp_path / "m.jsonl", [entry])
    loaded = S.load_manifest(tmp_path / "m.jsonl")
    assert loaded == [entry]
    assert S.validate_manifest(loaded, root=tmp_path) == []


def test_manifest_validation_reports_each_problem(tmp_path):
    f = tmp_path / "seeds" / "s1.musicxml"
    f.parent.mkdir(parents=True)
    f.write_text("<x/>")
    base = _entry("s1")
    bad = [
        _entry("s1", bars=8),                       # bars 非 4
        _entry("s2", source="bogus"),               # source 非法
        _entry("s3", license="MIT"),                # license 非法
        _entry("s4", strata={**base["strata"], "key": "H"}),   # key 非法
        _entry("s5", strata={**base["strata"], "mode": "dorian"}),
        _entry("s6", sha256=""),                    # 缺 sha256
        _entry("s7", sha256="f" * 64, file="seeds/s1.musicxml"),  # 哈希不匹配
        _entry("s8", reference_file="x.musicxml"),  # 公开 manifest 不许 reference
        _entry("s9", source="pd_real", attribution=""),  # pd_real 缺 attribution
    ]
    errs = S.validate_manifest(bad, root=tmp_path)
    text = "\n".join(errs)
    assert "bars" in text and "source" in text and "license" in text
    assert "strata.key" in text and "strata.mode" in text
    assert "sha256" in text and "reference_file" in text
    assert "attribution" in text


def test_manifest_duplicate_seed_id(tmp_path):
    entries = [_entry("dup"), _entry("dup")]
    errs = S.validate_manifest(entries, require_files=False)
    assert any("重复" in e for e in errs)


def test_strata_keys_are_stable_order():
    e = _entry("a")
    assert S.stratum_key(e) == (
        "key=C|mode=major|time_signature=4/4|texture=arpeggio|density=medium")


def test_sample_is_deterministic_for_same_salt():
    entries = [_entry(f"x{i:02d}") for i in range(20)]
    a = S.sample_seeds(entries, "v1.0", "salt-A", n=8)
    b = S.sample_seeds(entries, "v1.0", "salt-A", n=8)
    assert a == b
    assert a["snapshot_sha256"] == b["snapshot_sha256"]
    assert len(a["selected"]) == 8


def test_sample_changes_with_salt():
    entries = [_entry(f"x{i:02d}") for i in range(40)]
    a = S.sample_seeds(entries, "v1.0", "salt-A", n=8)
    b = S.sample_seeds(entries, "v1.0", "salt-B", n=8)
    ids_a = [s["seed_id"] for s in a["selected"]]
    ids_b = [s["seed_id"] for s in b["selected"]]
    assert ids_a != ids_b, "换 salt 应得到不同抽样"
    assert a["snapshot_sha256"] != b["snapshot_sha256"]


def test_sample_empty_salt_rejected():
    with pytest.raises(ValueError):
        S.sample_seeds([_entry("a")], "v1.0", "", n=1)


def test_snapshot_hash_independent_of_order_and_time():
    entries = [_entry(f"y{i:02d}") for i in range(5)]
    snap = S.sample_seeds(entries, "v1.0", "s", n=3)
    # 打乱 selected 顺序，哈希应不变（按 seed_id 排序后计算）
    import copy
    reordered = copy.deepcopy(snap)
    reordered["selected"] = list(reversed(reordered["selected"]))
    assert S.snapshot_sha256(reordered) == snap["snapshot_sha256"]
    # 加时间戳也不改变哈希（时间不参与确定性字段）
    stamped = dict(snap)
    stamped["generated_at"] = "2099-01-01"
    assert S.snapshot_sha256(stamped) == snap["snapshot_sha256"]


def test_sample_respects_quotas_and_falls_back():
    entries = []
    for i in range(6):
        entries.append(_entry(f"a{i}", strata={
            "key": "C", "mode": "major", "time_signature": "4/4",
            "texture": "arpeggio", "density": "medium"}))
    for i in range(6):
        entries.append(_entry(f"b{i}", strata={
            "key": "G", "mode": "major", "time_signature": "3/4",
            "texture": "chordal", "density": "sparse"}))
    k_a = S.stratum_key(entries[0])
    k_b = S.stratum_key(entries[6])
    snap = S.sample_seeds(entries, "v1.0", "s", n=9,
                          quotas={k_a: 4, k_b: 4})
    assert len(snap["selected"]) == 9
    ids = {s["seed_id"] for s in snap["selected"]}
    assert sum(1 for i in ids if i.startswith("a")) >= 4
    assert sum(1 for i in ids if i.startswith("b")) >= 4


def test_snapshot_validation_roundtrip(tmp_path):
    f = tmp_path / "a.musicxml"
    f.write_text("<x/>")
    import hashlib
    h = hashlib.sha256(f.read_bytes()).hexdigest()
    entry = _entry("a1", sha256=h, file="a.musicxml")
    snap = S.sample_seeds([entry], "v1.0", "s", n=1)
    assert S.validate_snapshot(snap, manifest=[entry], root=tmp_path) == []

    bad = dict(snap)
    bad["n"] = 99
    assert any("不一致" in e for e in S.validate_snapshot(bad))

    bad2 = dict(snap)
    bad2["snapshot_sha256"] = "0" * 64
    assert any("snapshot_sha256 不匹配" in e for e in S.validate_snapshot(bad2))


def test_snapshot_detects_manifest_sha_drift(tmp_path):
    entry = _entry("a1", sha256="1" * 64)
    snap = S.sample_seeds([entry], "v1.0", "s", n=1)
    drifted = [_entry("a1", sha256="2" * 64)]
    errs = S.validate_snapshot(snap, manifest=drifted)
    assert any("sha256 与 manifest 不一致" in e for e in errs)

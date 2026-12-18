"""Seed manifest 读写/校验、确定性分层抽样与快照（纯 Python，无重依赖）。

设计要点
--------
- **确定性**：抽样结果只由 ``(benchmark_version, selection_salt, seed_id, 文件哈希)``
  决定。同一版本 + 同一 salt 的所有模型看到**同一批** seed —— 这是跨模型可比的
  前提；换 salt 等于新一轮评测，结果单独标注。
- **纯 Python**：只用 stdlib，可在 CI 的 contracts（裸 Python）job 运行。
  真正解析乐谱（music21）在 ``score.py`` / ``seeds_pd.py`` 中。
- **诚实校验**：manifest 里的 ``sha256`` 与磁盘文件不一致、枚举非法、公开
  manifest 里出现 ``reference_file`` 都会报错，不静默通过。
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .version import SEED_BARS

# ── 允许的枚举值（与 benchmarks/seeds/README.md 一致）──────────
ALLOWED_KEYS = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
ALLOWED_MODES = ("major", "minor")
ALLOWED_TIME_SIGNATURES = ("4/4", "3/4", "2/4", "6/8")
ALLOWED_TEXTURES = ("monophonic", "chordal", "arpeggio")
ALLOWED_DENSITIES = ("sparse", "medium", "dense")
ALLOWED_SOURCES = ("pd_real", "synthetic")
ALLOWED_LICENSES = ("PD", "CC0", "CC-BY-4.0")
STRATA_FIELDS = ("key", "mode", "time_signature", "texture", "density")

_STRATA_ENUMS = {
    "key": ALLOWED_KEYS,
    "mode": ALLOWED_MODES,
    "time_signature": ALLOWED_TIME_SIGNATURES,
    "texture": ALLOWED_TEXTURES,
    "density": ALLOWED_DENSITIES,
}


# ── 文件哈希 ─────────────────────────────────────────────────


def file_sha256(path: str | Path) -> str:
    """文件内容的 sha256（hex）。"""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _resolve(root: str | Path | None, rel: str) -> Path:
    p = Path(rel)
    if p.is_absolute() or root is None:
        return p
    return Path(root) / p


# ── manifest ─────────────────────────────────────────────────


def load_manifest(path: str | Path) -> list[dict]:
    """读 JSONL manifest。空行与以 ``#`` 开头的行忽略。"""
    entries: list[dict] = []
    with open(path, "r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}:{lineno}: JSON 解析失败: {e}") from e
            if not isinstance(obj, dict):
                raise ValueError(f"{path}:{lineno}: 每行必须是 JSON 对象")
            entries.append(obj)
    return entries


def validate_manifest(entries: list[dict],
                      root: str | Path | None = None,
                      require_files: bool = True,
                      allow_reference: bool = False) -> list[str]:
    """校验 manifest 条目。返回错误字符串列表（空 = 通过）。

    参数:
        root: 相对路径的基准目录（默认：相对当前工作目录）
        require_files: 是否检查文件存在 + sha256 匹配
        allow_reference: 是否允许 ``reference_file``（仅隐藏 manifest 允许）
    """
    errors: list[str] = []
    seen: set[str] = set()

    for idx, entry in enumerate(entries):
        tag = entry.get("seed_id") or f"<entry#{idx}>"

        seed_id = entry.get("seed_id")
        if not isinstance(seed_id, str) or not seed_id.strip():
            errors.append(f"{tag}: 缺少 seed_id")
        elif seed_id in seen:
            errors.append(f"{tag}: seed_id 重复")
        else:
            seen.add(seed_id)

        source = entry.get("source")
        if source not in ALLOWED_SOURCES:
            errors.append(f"{tag}: source={source!r} 非法，应为 {ALLOWED_SOURCES}")

        bars = entry.get("bars")
        if bars != SEED_BARS:
            errors.append(f"{tag}: bars={bars!r}，v1 固定为 {SEED_BARS}")

        strata = entry.get("strata")
        if not isinstance(strata, dict):
            errors.append(f"{tag}: 缺少 strata")
        else:
            for field in STRATA_FIELDS:
                val = strata.get(field)
                allowed = _STRATA_ENUMS[field]
                if val not in allowed:
                    errors.append(f"{tag}: strata.{field}={val!r} 非法，应为 {allowed}")

        license_ = entry.get("license")
        if license_ not in ALLOWED_LICENSES:
            errors.append(f"{tag}: license={license_!r} 非法，应为 {ALLOWED_LICENSES}")

        attribution = entry.get("attribution")
        if source == "pd_real" and (not isinstance(attribution, str) or not attribution.strip()):
            errors.append(f"{tag}: source=pd_real 必须有 attribution")

        ref = entry.get("reference_file")
        if ref is not None and not allow_reference:
            errors.append(f"{tag}: 公开 manifest 不允许 reference_file（仅隐藏 manifest）")
        elif ref is not None:
            ref_path = _resolve(root, ref)
            if require_files and not ref_path.exists():
                errors.append(f"{tag}: reference_file 不存在: {ref}")

        seed_file = entry.get("file")
        if not isinstance(seed_file, str) or not seed_file.strip():
            errors.append(f"{tag}: 缺少 file")
            continue
        sf_path = _resolve(root, seed_file)
        if require_files:
            if not sf_path.exists():
                errors.append(f"{tag}: file 不存在: {seed_file}")
            else:
                expected = entry.get("sha256")
                if not isinstance(expected, str) or not expected:
                    errors.append(f"{tag}: 缺少 sha256")
                else:
                    actual = file_sha256(sf_path)
                    if actual != expected:
                        errors.append(
                            f"{tag}: sha256 不匹配（manifest={expected[:12]}… "
                            f"实际={actual[:12]}…）")

    return errors


# ── 分层 ─────────────────────────────────────────────────────


def stratum_key(entry: dict) -> str:
    """把一条 seed 的 strata 拼成稳定的分层键（字段顺序固定）。"""
    strata = entry.get("strata") or {}
    return "|".join(f"{field}={strata.get(field)}" for field in STRATA_FIELDS)


def compute_strata(entries: list[dict]) -> dict[str, list[dict]]:
    """按分层键分组。返回的键有序，便于稳定输出。"""
    out: dict[str, list[dict]] = {}
    for entry in entries:
        out.setdefault(stratum_key(entry), []).append(entry)
    return dict(sorted(out.items()))


def _rank_key(version: str, salt: str, seed_id: str) -> str:
    """抽样排序键：只依赖版本、salt 与 seed_id —— 确定性随机。"""
    return hashlib.sha256(f"{version}|{salt}|{seed_id}".encode("utf-8")).hexdigest()


def snapshot_sha256(snapshot: dict) -> str:
    """快照哈希：对 version|salt|按 seed_id 排序的 (seed_id, sha256) 求 sha256。

    不含时间戳与 ``n`` —— 它们不影响「选了哪些 seed」。可公开复算。
    """
    version = snapshot.get("benchmark_version", "")
    salt = snapshot.get("selection_salt", "")
    selected = sorted(snapshot.get("selected") or [],
                      key=lambda s: str(s.get("seed_id")))
    payload = "\n".join(
        [f"{version}|{salt}"]
        + [f"{s.get('seed_id')}|{s.get('sha256')}" for s in selected]
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def sample_seeds(entries: list[dict],
                 version: str,
                 salt: str,
                 n: int = 50,
                 quotas: dict[str, int] | None = None) -> dict:
    """确定性分层抽样，返回可公开的快照 dict。

    Args:
        entries: manifest 条目
        version: benchmark 版本（参与哈希）
        salt: 抽样 salt（参与哈希）；换 salt = 新一轮评测
        n: 目标条数
        quotas: 可选 {stratum_key: 配额}；未指定则按分层轮转均匀抽取

    返回:
        {"benchmark_version", "selection_salt", "n", "strata_quota",
         "selected": [{"seed_id","file","sha256"}], "snapshot_sha256"}
    """
    if n <= 0:
        raise ValueError("n 必须为正数")
    if not salt:
        raise ValueError("必须提供 selection_salt（空 salt 不可复算）")

    strata = compute_strata(entries)
    ranks = {
        e["seed_id"]: _rank_key(version, salt, e["seed_id"])
        for e in entries
    }
    for k, lst in strata.items():
        lst.sort(key=lambda e: ranks[e["seed_id"]])

    quota = dict(quotas or {})
    picked: list[dict] = []
    used: dict[str, set[str]] = {k: set() for k in strata}
    quota_used: dict[str, int] = {}

    # 1) 按配额抽
    for k in sorted(strata):
        want = quota.get(k, 0)
        if want <= 0:
            continue
        take = 0
        for e in strata[k]:
            if take >= want or len(picked) >= n:
                break
            picked.append(e)
            used[k].add(e["seed_id"])
            take += 1
        quota_used[k] = take

    # 2) 未指定配额的层（或配额未填满时）轮转补足
    order = [k for k in sorted(strata) if quota.get(k, 0) <= 0]
    if not order and len(picked) < n:
        # 所有层都被指定过配额 → 轮转仍是这些层，取剩余
        order = sorted(strata)
    progressed = True
    while len(picked) < n and progressed:
        progressed = False
        for k in order:
            if len(picked) >= n:
                break
            for e in strata[k]:
                if e["seed_id"] in used[k]:
                    continue
                picked.append(e)
                used[k].add(e["seed_id"])
                progressed = True
                break

    picked.sort(key=lambda e: e["seed_id"])
    snapshot = {
        "benchmark_version": version,
        "selection_salt": salt,
        "selection_method": "sha256(version|salt|seed_id) 排序 + 分层轮转",
        "n_requested": n,
        "n": len(picked),
        "strata_quota": quota_used,
        "selected": [
            {"seed_id": e["seed_id"], "file": e["file"], "sha256": e["sha256"]}
            for e in picked
        ],
    }
    snapshot["snapshot_sha256"] = snapshot_sha256(snapshot)
    return snapshot


# ── snapshot 读写与校验 ───────────────────────────────────────


def write_snapshot(snapshot: dict, path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(snapshot, ensure_ascii=False, indent=2) + "\n",
                 encoding="utf-8")


def load_snapshot(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def validate_snapshot(snapshot: dict,
                      manifest: list[dict] | None = None,
                      root: str | Path | None = None) -> list[str]:
    """校验快照：内部一致（哈希、计数）+ 与 manifest/磁盘可选交叉核对。"""
    errors: list[str] = []

    for field in ("benchmark_version", "selection_salt", "n", "selected",
                  "snapshot_sha256"):
        if field not in snapshot or snapshot[field] in (None, "", []):
            errors.append(f"snapshot: 缺少字段 {field}")

    selected = snapshot.get("selected") or []
    if snapshot.get("n") != len(selected):
        errors.append(
            f"snapshot: n={snapshot.get('n')} 与 selected 长度 {len(selected)} 不一致")

    expected_hash = snapshot_sha256(snapshot)
    if snapshot.get("snapshot_sha256") != expected_hash:
        errors.append(
            f"snapshot: snapshot_sha256 不匹配（声明={snapshot.get('snapshot_sha256')} "
            f"复算={expected_hash}）")

    ids = [s.get("seed_id") for s in selected]
    if len(set(ids)) != len(ids):
        errors.append("snapshot: selected 中有重复 seed_id")

    if manifest is not None:
        by_id = {e.get("seed_id"): e for e in manifest}
        for s in selected:
            sid = s.get("seed_id")
            entry = by_id.get(sid)
            if entry is None:
                errors.append(f"snapshot: seed_id={sid!r} 不在 manifest 中")
                continue
            if entry.get("sha256") != s.get("sha256"):
                errors.append(f"snapshot: seed_id={sid!r} 的 sha256 与 manifest 不一致")

    if root is not None:
        for s in selected:
            f = _resolve(root, s.get("file", ""))
            if not f.exists():
                errors.append(f"snapshot: 文件不存在: {s.get('file')}")
            elif s.get("sha256") and file_sha256(f) != s["sha256"]:
                errors.append(f"snapshot: 文件 sha256 不匹配: {s.get('file')}")

    return errors

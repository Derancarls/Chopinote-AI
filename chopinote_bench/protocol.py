"""提交包（Submission Bundle）协议校验 —— 纯 Python，不解析乐谱。

目录结构::

    submission/
    ├── submission.json
    └── outputs/
        ├── pd_0001__k0.musicxml
        └── ...

校验分两类：
1. **结构性**（这里）：必填字段、snapshot 哈希、seed 集合与快照一致、
   每个 seed 的 k=0..K-1 齐全且无多余文件、后缀为 ``.musicxml``。
2. **乐谱合法性**（``metrics/legality.py``）：解析与乐理约束，属于评分而非
   协议校验。

任何结构性错误都不应让评测「带病继续」——那会把缺样本算成低分而不是失败。
"""

from __future__ import annotations

import json
from pathlib import Path

from .seeds import validate_snapshot
from .version import (
    BENCHMARK_VERSION,
    CONTINUATION_BARS,
    SAMPLES_PER_SEED,
    SUBMISSION_FILENAME,
    SUBMISSION_REQUIRED_FIELDS,
)

ALLOWED_SAMPLE_CONFIG_REQUIRED = ("temperature", "top_k")


def expected_output_name(seed_id: str, k: int) -> str:
    """输出文件名约定: ``{seed_id}__k{k}.musicxml``。"""
    return f"{seed_id}__k{k}.musicxml"


def expected_outputs(seed_ids: list[str],
                     k_samples: int = SAMPLES_PER_SEED) -> list[str]:
    return [expected_output_name(sid, k)
            for sid in seed_ids for k in range(k_samples)]


def estimate_output_tokens(bars: int = CONTINUATION_BARS) -> int:
    """粗略估计续写 32 小节的 token 数（仅用于提示，不参与校验）。

    经验值来自 `scripts/run_e2e_pipeline.py` 的真实曲目：巴洛克/浪漫派钢琴
    曲约 110~170 token/小节。取 140 作为中位数提示值。
    """
    return 140 * bars


def _is_blank(v) -> bool:
    return v is None or (isinstance(v, str) and not v.strip()) or (
        isinstance(v, (list, dict)) and len(v) == 0)


def validate_submission(submission_dir: str | Path,
                        snapshot: dict | None = None,
                        k_samples: int | None = None,
                        require_snapshot_hash: bool = True) -> list[str]:
    """校验提交包。返回错误列表（空 = 通过）。

    Args:
        submission_dir: 提交包目录
        snapshot: 期望的 seed 快照（None 时只做结构性校验，不核对 seed 集合）
        k_samples: 每个 seed 的样本数（None → 从 submission.json 的
            ``sample_config.k_samples`` 或协议默认 ``SAMPLES_PER_SEED``）
        require_snapshot_hash: 检查提交里的 ``seeds_snapshot`` 是否等于
            ``snapshot['snapshot_sha256']``
    """
    errors: list[str] = []
    sub_dir = Path(submission_dir)
    sub_file = sub_dir / SUBMISSION_FILENAME
    if not sub_file.exists():
        return [f"缺少 {SUBMISSION_FILENAME}: {sub_file}"]

    try:
        meta = json.loads(sub_file.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        return [f"{SUBMISSION_FILENAME} JSON 解析失败: {e}"]
    if not isinstance(meta, dict):
        return [f"{SUBMISSION_FILENAME} 必须是 JSON 对象"]

    # ── 必填字段 ──
    for field in SUBMISSION_REQUIRED_FIELDS:
        if field not in meta or _is_blank(meta[field]):
            errors.append(f"submission.json: 缺少必填字段 {field}")

    # 版本一致性
    if meta.get("benchmark_version") and meta["benchmark_version"] != BENCHMARK_VERSION:
        errors.append(
            f"submission.json: benchmark_version={meta['benchmark_version']!r} "
            f"与当前 {BENCHMARK_VERSION!r} 不一致")

    # 采样参数
    cfg = meta.get("sample_config")
    if isinstance(cfg, dict):
        for key in ALLOWED_SAMPLE_CONFIG_REQUIRED:
            if key not in cfg:
                errors.append(f"sample_config: 缺少 {key}")
    elif cfg is not None:
        errors.append("sample_config: 必须是对象")

    # ── snapshot 核对 ──
    if snapshot is not None:
        snap_errs = validate_snapshot(snapshot)
        errors.extend(snap_errs)
        if require_snapshot_hash and not snap_errs:
            if meta.get("seeds_snapshot") != snapshot.get("snapshot_sha256"):
                errors.append(
                    "submission.json: seeds_snapshot 与给定快照的 snapshot_sha256 "
                    f"不一致（提交={meta.get('seeds_snapshot')!r} "
                    f"快照={snapshot.get('snapshot_sha256')!r}）")
            if (meta.get("selection_salt") is not None
                    and meta.get("selection_salt") != snapshot.get("selection_salt")):
                errors.append(
                    "submission.json: selection_salt 与快照不一致")

        selected_ids = [s.get("seed_id") for s in (snapshot.get("selected") or [])]

        # k 数量
        if k_samples is None:
            k_samples = (cfg or {}).get("k_samples", SAMPLES_PER_SEED)
        k_samples = int(k_samples)

        declared = meta.get("outputs") or []
        if not isinstance(declared, list):
            errors.append("submission.json: outputs 必须是列表")
            declared = []

        declared_names = []
        declared_ids = set()
        for item in declared:
            if not isinstance(item, dict):
                errors.append(f"outputs: 条目不是对象: {item!r}")
                continue
            sid = item.get("seed_id")
            f = item.get("file")
            if not isinstance(sid, str) or not sid:
                errors.append(f"outputs: 条目缺 seed_id: {item!r}")
                continue
            if not isinstance(f, str) or not f:
                errors.append(f"outputs: 条目缺 file: {item!r}")
                continue
            declared_ids.add(sid)
            declared_names.append(Path(f).name)
            p = sub_dir / f
            if not p.exists():
                errors.append(f"outputs: 文件不存在: {f}")
            elif p.suffix.lower() != ".musicxml":
                errors.append(f"outputs: 后缀必须是 .musicxml: {f}")

        # seed 集合必须完全一致
        missing_ids = sorted(set(selected_ids) - declared_ids)
        extra_ids = sorted(declared_ids - set(selected_ids))
        if missing_ids:
            errors.append(f"outputs: 缺少 seed 的输出: {missing_ids[:10]}"
                          + (" …" if len(missing_ids) > 10 else ""))
        if extra_ids:
            errors.append(f"outputs: 出现快照外的 seed: {extra_ids[:10]}"
                          + (" …" if len(extra_ids) > 10 else ""))

        # 每个 seed 的 k 齐全
        want = set(expected_outputs(selected_ids, k_samples))
        have = set(declared_names)
        missing_files = sorted(want - have)
        extra_files = sorted(have - want)
        if missing_files:
            errors.append(f"outputs: 缺少 {len(missing_files)} 个样本: "
                          f"{missing_files[:10]}" + (" …" if len(missing_files) > 10 else ""))
        if extra_files:
            errors.append(f"outputs: 出现多余样本文件: {extra_files[:10]}"
                          + (" …" if len(extra_files) > 10 else ""))

        # 目录里实际文件（防漏报）
        out_dir = sub_dir / "outputs"
        if out_dir.is_dir():
            on_disk = {p.name for p in out_dir.glob("*.musicxml")}
            undeclared = sorted(on_disk - have)
            if undeclared:
                errors.append(f"outputs/: 目录中有未在 submission.json 声明的文件: "
                              f"{undeclared[:10]}")
    else:
        # 没有快照可核对时，至少检查声明的文件存在
        for item in (meta.get("outputs") or []):
            if isinstance(item, dict) and item.get("file"):
                p = sub_dir / item["file"]
                if not p.exists():
                    errors.append(f"outputs: 文件不存在: {item['file']}")
                elif p.suffix.lower() != ".musicxml":
                    errors.append(f"outputs: 后缀必须是 .musicxml: {item['file']}")

    return errors


def build_submission(outputs: list[tuple[str, int, str]],
                     snapshot: dict,
                     metadata: dict,
                     out_dir: str | Path,
                     k_samples: int = SAMPLES_PER_SEED) -> Path:
    """写出一个标准提交包（``outputs`` 为 [(seed_id, k, 源路径)]）。

    仅用于基线 / demo 生成；外部提交者自行打包即可。
    """
    out_dir = Path(out_dir)
    out_root = out_dir / "outputs"
    out_root.mkdir(parents=True, exist_ok=True)
    import shutil

    declared = []
    for seed_id, k, src in outputs:
        name = expected_output_name(seed_id, k)
        dst = out_root / name
        if Path(src).resolve() != dst.resolve():
            shutil.copyfile(src, dst)
        declared.append({"seed_id": seed_id, "k": k,
                         "file": f"outputs/{name}"})

    declared.sort(key=lambda d: (d["seed_id"], d["k"]))
    meta = {
        "benchmark_version": snapshot.get("benchmark_version", BENCHMARK_VERSION),
        "seeds_snapshot": snapshot.get("snapshot_sha256"),
        "selection_salt": snapshot.get("selection_salt"),
        "outputs": declared,
        "sample_config": {"k_samples": k_samples},
    }
    meta.update(metadata)
    (out_dir / SUBMISSION_FILENAME).write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return out_dir

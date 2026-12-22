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

完整性约束
----------
``outputs`` 的每个条目必须**唯一绑定** ``(seed_id, k)`` 与文件，三者一一对应：

- ``k`` 必须是 JSON 整数（``bool`` / 字符串 / 浮点一律拒绝），且
  ``0 <= k < k_samples``；
- ``file`` 必须恰好等于 ``outputs/{seed_id}__k{k}.musicxml``：相对路径、无
  ``..``、非绝对路径 —— 名字本身就是 ``(seed_id, k)`` 的函数，不存在「合法
  文件名配另一个 k」或「两个 seed 的文件互换」还能通过的空间；
- ``(seed_id, k)`` 与 ``file`` 都不得重复声明（不用集合去重掩盖重复）；
- 规范化后的真实路径（跟随符号链接）必须恰好是 ``outputs/`` 下的那个普通文件：
  符号链接指向包外是逃逸，指向包内另一个文件是别名，硬链接（同一 inode）是
  同性质的别名 —— 三者都会让同一份内容被当作多个 ``(seed_id, k)`` 评分。

提交包内容不可信：无法解析的路径、非 UTF-8 / 嵌套过深的 JSON 都转成校验错误
返回，不向外抛未捕获异常。

校验通过后由 :func:`load_validated_submission` 返回规范化结果，runner 只消费
这份结果，不再回头读未经验证的原始 ``outputs``。
"""

from __future__ import annotations

import json
import os
import stat
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath

from .seeds import validate_snapshot
from .version import (
    BENCHMARK_VERSION,
    CONTINUATION_BARS,
    SAMPLES_PER_SEED,
    SUBMISSION_FILENAME,
    SUBMISSION_REQUIRED_FIELDS,
)

ALLOWED_SAMPLE_CONFIG_REQUIRED = ("temperature", "top_k")
OUTPUTS_DIRNAME = "outputs"
_MAX_SCAN_DEPTH = 8


def expected_output_name(seed_id: str, k: int) -> str:
    """输出文件名约定: ``{seed_id}__k{k}.musicxml``。"""
    return f"{seed_id}__k{k}.musicxml"


def expected_output_path(seed_id: str, k: int) -> str:
    """输出文件在提交包内的规范相对路径: ``outputs/{seed_id}__k{k}.musicxml``。"""
    return f"{OUTPUTS_DIRNAME}/{expected_output_name(seed_id, k)}"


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


# ── 校验结果 ─────────────────────────────────────────────────


@dataclass(frozen=True)
class ValidatedOutput:
    """一条通过校验的输出声明（规范化结果）。"""

    seed_id: str
    k: int
    file: str   # 规范相对路径，如 outputs/pd_0001__k0.musicxml
    path: Path  # 已解析符号链接的绝对路径，保证位于 outputs/ 内


@dataclass(frozen=True)
class ValidatedSubmission:
    """通过校验的提交包：元数据 + 规范化输出 + 生效的 K。"""

    meta: dict
    outputs: list[ValidatedOutput]
    k_samples: int


class SubmissionValidationError(Exception):
    """提交包结构校验失败。``errors`` 是全部错误（不截断）。"""

    def __init__(self, errors: list[str]):
        self.errors = list(errors)
        super().__init__(f"{len(self.errors)} validation error(s)")


# ── 校验 ─────────────────────────────────────────────────────


def _is_blank(v) -> bool:
    return v is None or (isinstance(v, str) and not v.strip()) or (
        isinstance(v, (list, dict)) and len(v) == 0)


def _is_strict_int(v) -> bool:
    """JSON 整数（``bool`` 是 ``int`` 子类，必须单独排除）。"""
    return isinstance(v, int) and not isinstance(v, bool)


def _is_absolute(f: str) -> bool:
    """POSIX 与 Windows 两种写法的绝对路径都算绝对路径。"""
    return PurePosixPath(f).is_absolute() or PureWindowsPath(f).is_absolute()


def _safe_resolve(p: Path) -> Path | None:
    """``resolve()`` 的安全版：路径无法解析时返回 None，而不是抛异常。

    提交包内容不可信，符号链接环、``NUL`` 字节、超长文件名都会让 ``resolve()``
    抛 ``RuntimeError`` / ``ValueError`` / ``OSError`` —— 那是校验失败，不是崩溃。
    """
    try:
        return p.resolve()
    except (OSError, RuntimeError, ValueError):
        return None


def _resolve_k_samples(cfg, k_samples, errors: list[str]) -> int:
    """确定每个 seed 的样本数 K。

    优先级：显式参数 > ``sample_config.k_samples`` > 协议默认 ``SAMPLES_PER_SEED``。
    两者都给出且不一致时报错 —— 不允许静默按其中一个解释。
    """
    declared = cfg.get("k_samples") if isinstance(cfg, dict) else None

    def _bad(v) -> None:
        errors.append(f"k_samples={v!r} 非法，必须是 >= 1 的整数")

    if declared is not None and (not _is_strict_int(declared) or declared < 1):
        _bad(declared)
        declared = None

    if k_samples is None:
        return SAMPLES_PER_SEED if declared is None else declared

    if not _is_strict_int(k_samples) or k_samples < 1:
        _bad(k_samples)
        return SAMPLES_PER_SEED
    if declared is not None and declared != k_samples:
        errors.append(
            f"sample_config: k_samples={declared!r} 与显式指定的 "
            f"k_samples={k_samples} 不一致")
    return k_samples


def _first_missing_ks(ks: set[int], k_samples: int, limit: int = 10) -> list[int]:
    """列出缺失的 k（最多 ``limit`` 个）。

    ``ks`` 是 ``[0, k_samples)`` 的子集，所以最小的缺失值必然 ``<= len(ks)``；
    只扫描 ``len(ks) + limit`` 个候选，``k_samples`` 再大也不会展开成大列表。
    """
    missing: list[int] = []
    for k in range(min(k_samples, len(ks) + limit)):
        if k not in ks:
            missing.append(k)
            if len(missing) >= limit:
                break
    return missing


def _validate_outputs(sub_dir: Path, declared, k_samples: int,
                      selected_ids: list[str] | None,
                      errors: list[str]) -> list[ValidatedOutput]:
    """逐条校验 ``outputs`` 声明，返回规范化结果。"""
    if not isinstance(declared, list):
        errors.append("submission.json: outputs 必须是列表")
        return []

    sub_root = _safe_resolve(sub_dir)
    out_root = _safe_resolve(sub_dir / OUTPUTS_DIRNAME)
    if sub_root is None or out_root is None:
        errors.append(
            f"{OUTPUTS_DIRNAME}/: 目录路径无法解析（符号链接环 / 非法字符）: "
            f"{sub_dir / OUTPUTS_DIRNAME}")
        return []
    if not out_root.is_relative_to(sub_root):
        errors.append(
            f"{OUTPUTS_DIRNAME}/: 目录本身越出提交包（符号链接逃逸）: {out_root}")
        return []

    records: list[ValidatedOutput] = []
    seen_pairs: dict[tuple[str, int], int] = {}
    seen_files: dict[str, int] = {}
    ks_by_seed: dict[str, set[int]] = {}

    for idx, item in enumerate(declared):
        tag = f"outputs[{idx}]"
        if not isinstance(item, dict):
            errors.append(f"outputs: 条目不是对象: {item!r}")
            continue

        sid = item.get("seed_id")
        f = item.get("file")
        k = item.get("k")
        entry_ok = True

        if not isinstance(sid, str) or not sid.strip():
            errors.append(f"{tag}: 条目缺 seed_id: {item!r}")
            entry_ok = False
        if not isinstance(f, str) or not f.strip():
            errors.append(f"{tag}: 条目缺 file: {item!r}")
            entry_ok = False
        if "k" not in item:
            errors.append(f"{tag}: 条目缺 k: {item!r}")
            entry_ok = False
        elif not _is_strict_int(k):
            errors.append(
                f"{tag}: k={k!r} 必须是整数（bool / 字符串 / 浮点一律拒绝）")
            entry_ok = False
        elif not 0 <= k < k_samples:
            errors.append(f"{tag}: k={k} 超出范围 0..{k_samples - 1}")
            entry_ok = False
        if not entry_ok:
            continue

        pair = (sid, k)
        if pair in seen_pairs:
            errors.append(
                f"{tag}: 重复声明 (seed_id={sid!r}, k={k})"
                f"（已在 outputs[{seen_pairs[pair]}] 声明）")
            continue
        seen_pairs[pair] = idx
        if f in seen_files:
            errors.append(
                f"{tag}: 重复声明输出文件 {f!r}"
                f"（已在 outputs[{seen_files[f]}] 声明）")
            continue
        seen_files[f] = idx
        ks_by_seed.setdefault(sid, set()).add(k)

        # ── 路径安全：先按声明字面量，再按解析后的真实路径 ──
        if _is_absolute(f):
            errors.append(f"{tag}: file 必须是相对路径，拒绝绝对路径: {f!r}")
            continue
        if ".." in f.replace("\\", "/").split("/"):
            errors.append(f"{tag}: file 含 '..' 路径穿越: {f!r}")
            continue

        # 文件名是 (seed_id, k) 的函数：合法名字配另一个 k、或两个 seed 的文件
        # 互换，都在这里被拒 —— seed 集合与文件名集合各自齐全并不足够。
        canonical = expected_output_path(sid, k)
        if f != canonical:
            errors.append(
                f"{tag}: file={f!r} 与 (seed_id={sid!r}, k={k}) 不匹配，"
                f"应为 {canonical!r}")
            continue

        # 真实路径必须恰好是 outputs/ 下的规范文件：符号链接指向包外是逃逸，
        # 指向包内另一个文件则是别名（同一份内容被当作两个 (seed, k) 评分）。
        resolved = _safe_resolve(sub_dir / f)
        if resolved is None:
            errors.append(
                f"{tag}: 文件路径无法解析（符号链接环 / 非法字符 / 超长）: {f!r}")
            continue
        if not resolved.is_relative_to(out_root):
            errors.append(
                f"{tag}: 文件真实路径越出 {OUTPUTS_DIRNAME}/ 目录"
                f"（符号链接逃逸）: {f!r} → {resolved}")
            continue
        if resolved != out_root / expected_output_name(sid, k):
            errors.append(
                f"{tag}: {f!r} 不是普通文件，真实路径为 {resolved}"
                f"（符号链接别名）")
            continue
        try:
            st = resolved.stat()
        except FileNotFoundError:
            errors.append(f"outputs: 文件不存在: {f}")
            continue
        except OSError as e:
            errors.append(f"{tag}: 无法读取文件 {f!r}: {e.strerror or e}")
            continue
        if not stat.S_ISREG(st.st_mode):
            errors.append(f"outputs: 不是普通文件: {f}")
            continue
        # 硬链接无法用 resolve() 识别：两个名字同一个 inode，等于同一份内容被
        # 当作两个 (seed_id, k) 评分（与符号链接别名同性质），并且可能指向包外。
        if st.st_nlink != 1:
            errors.append(
                f"{tag}: {f!r} 有 {st.st_nlink} 个硬链接"
                f"（同一份内容被当作多个 (seed_id, k) 评分）")
            continue

        records.append(ValidatedOutput(seed_id=sid, k=k,
                                       file=canonical, path=resolved))

    # ── 声明集合必须恰好是协议期望的完整集合 ──
    declared_ids = set(ks_by_seed)
    if selected_ids is not None:
        missing_ids = sorted(set(selected_ids) - declared_ids)
        extra_ids = sorted(declared_ids - set(selected_ids))
        if missing_ids:
            errors.append(f"outputs: 缺少 seed 的输出: {missing_ids[:10]}"
                          + (" …" if len(missing_ids) > 10 else ""))
        if extra_ids:
            errors.append(f"outputs: 出现快照外的 seed: {extra_ids[:10]}"
                          + (" …" if len(extra_ids) > 10 else ""))
    # 每个 seed 的 k=0..K-1 必须齐全（无快照时同样成立：K 是协议常量或显式参数）
    for sid in sorted(declared_ids):
        ks = ks_by_seed[sid]
        if len(ks) != k_samples:
            miss = _first_missing_ks(ks, k_samples)
            errors.append(
                f"outputs: seed {sid!r} 应有 k=0..{k_samples - 1} 共 "
                f"{k_samples} 个样本，实际 {len(ks)} 个，缺 k={miss}")

    # ── 目录里实际文件（防漏报）──
    # 用 scandir 递归遍历：子目录里的 .musicxml 也算未声明（audit 直接 glob
    # outputs/，不声明就等于对审计隐身）。符号链接环靠不跟随链接 + 深度上限防住。
    #
    # 符号链接**目录**必须明确拒绝：旧实现用 `entry.is_dir(follow_symlinks=False)`，
    # 它对 symlink 目录返回 False，于是既不进入也不报错 —— 里面的 .musicxml
    # 对未声明检查完全隐身（scan 不会跟随，但 audit 的 glob 可能跟随）。
    # 这里一律不跟随链接递归，改为直接记为违规。
    declared_names = {PurePosixPath(f).name for f in seen_files}
    undeclared: list[str] = []
    symlinked_dirs: list[str] = []
    stack = [(out_root, 0)]
    while stack and len(undeclared) < 11:
        directory, depth = stack.pop()
        try:
            with os.scandir(directory) as it:
                for entry in it:
                    try:
                        if entry.is_symlink():
                            rel = os.path.relpath(entry.path, out_root)
                            # 符号链接**目录**一律拒绝，绝不跟随递归。
                            # 目标不可解析（悬空 / 自指环）时 is_dir 也返回
                            # False，因此不能只看 is_dir：只要它不是指向
                            # 普通文件的链接，就按目录违规处理，否则会落进
                            # 下面的 elif 被静默忽略（正是要堵的漏洞）。
                            try:
                                points_to_file = entry.is_file(
                                    follow_symlinks=True)
                            except OSError:
                                points_to_file = False
                            if not points_to_file:
                                if rel not in symlinked_dirs:
                                    symlinked_dirs.append(rel)
                            elif entry.name.lower().endswith(".musicxml"):
                                # 符号链接文件仍按未声明处理（声明路径另有
                                # canonical 校验，这里只是防漏报）。
                                if entry.name not in declared_names:
                                    undeclared.append(rel)
                            continue
                        if entry.is_dir(follow_symlinks=False):
                            if depth < _MAX_SCAN_DEPTH:
                                stack.append((Path(entry.path), depth + 1))
                        elif entry.name.lower().endswith(".musicxml"):
                            if entry.name not in declared_names:
                                undeclared.append(
                                    os.path.relpath(entry.path, out_root))
                    except OSError:
                        continue
        except OSError:
            continue
    undeclared.sort()
    if undeclared:
        errors.append(f"{OUTPUTS_DIRNAME}/: 目录中有未在 submission.json "
                      f"声明的文件: {undeclared[:10]}"
                      + (" …" if len(undeclared) > 10 else ""))
    if symlinked_dirs:
        symlinked_dirs.sort()
        errors.append(
            f"{OUTPUTS_DIRNAME}/: 不允许符号链接目录（不跟随递归，"
            f"其中的文件无法被未声明检查覆盖）: {symlinked_dirs[:10]}"
            + (" …" if len(symlinked_dirs) > 10 else ""))

    return records


def _validate(submission_dir: str | Path,
              snapshot: dict | None,
              k_samples: int | None,
              require_snapshot_hash: bool
              ) -> tuple[ValidatedSubmission | None, list[str]]:
    """校验核心。返回 ``(规范化结果 | None, 错误列表)``。"""
    errors: list[str] = []
    sub_dir = Path(submission_dir)
    sub_file = sub_dir / SUBMISSION_FILENAME
    if not sub_file.is_file():
        return None, [f"缺少 {SUBMISSION_FILENAME}: {sub_file}"]

    try:
        meta = json.loads(sub_file.read_text(encoding="utf-8"))
    except UnicodeDecodeError as e:
        return None, [f"{SUBMISSION_FILENAME} 不是合法的 UTF-8: {e}"]
    except json.JSONDecodeError as e:
        return None, [f"{SUBMISSION_FILENAME} JSON 解析失败: {e}"]
    except RecursionError:
        return None, [f"{SUBMISSION_FILENAME} JSON 嵌套过深"]
    if not isinstance(meta, dict):
        return None, [f"{SUBMISSION_FILENAME} 必须是 JSON 对象"]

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
    selected_ids: list[str] | None = None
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

    k = _resolve_k_samples(cfg, k_samples, errors)
    records = _validate_outputs(sub_dir, meta.get("outputs"), k,
                                selected_ids, errors)

    if errors:
        return None, errors
    return ValidatedSubmission(meta=meta, outputs=records, k_samples=k), []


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
    return _validate(submission_dir, snapshot, k_samples,
                     require_snapshot_hash)[1]


def load_validated_submission(submission_dir: str | Path,
                              snapshot: dict | None = None,
                              k_samples: int | None = None,
                              require_snapshot_hash: bool = True
                              ) -> ValidatedSubmission:
    """校验并返回规范化提交包；任何结构性错误都抛 :class:`SubmissionValidationError`。

    runner 只应消费这里返回的 ``outputs`` —— 每条记录的 ``(seed_id, k)`` 唯一、
    ``file`` 与之严格对应、``path`` 已确认位于 ``outputs/`` 内。
    """
    result, errors = _validate(submission_dir, snapshot, k_samples,
                               require_snapshot_hash)
    if errors:
        raise SubmissionValidationError(errors)
    return result


def build_submission(outputs: list[tuple[str, int, str]],
                     snapshot: dict,
                     metadata: dict,
                     out_dir: str | Path,
                     k_samples: int = SAMPLES_PER_SEED) -> Path:
    """写出一个标准提交包（``outputs`` 为 [(seed_id, k, 源路径)]）。

    仅用于基线 / demo 生成；外部提交者自行打包即可。
    """
    out_dir = Path(out_dir)
    out_root = out_dir / OUTPUTS_DIRNAME
    out_root.mkdir(parents=True, exist_ok=True)
    import shutil

    declared = []
    for seed_id, k, src in outputs:
        name = expected_output_name(seed_id, k)
        dst = out_root / name
        if Path(src).resolve() != dst.resolve():
            shutil.copyfile(src, dst)
        declared.append({"seed_id": seed_id, "k": k,
                         "file": expected_output_path(seed_id, k)})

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

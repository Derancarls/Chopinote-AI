"""可选审计：n-gram 记忆/重复检测。

防「背谱」：生成输出与训练语料的 n-gram 重合率过高，说明模型可能在复现
训练样本而不是作曲。这里给出重合率与可疑样本，**只做提示，不做自动判决**
（阈值取决于语料规模）。

实现：把音高序列（同声部、按 onset 排序）切成 n-gram 元组集合，求交集比例。
"""

from __future__ import annotations

from pathlib import Path

from .metrics.continuation import _voice_sequences
from .score import ScoreParseError, load_score


def _ngram_set(score, n: int) -> set[tuple[int, ...]]:
    grams: set[tuple[int, ...]] = set()
    for seq in _voice_sequences(score).values():
        if len(seq) < n:
            continue
        for i in range(len(seq) - n + 1):
            grams.add(tuple(seq[i:i + n]))
    return grams


def build_corpus_ngrams(corpus_dir: str | Path, n: int = 8,
                        max_files: int = 2000) -> set[tuple[int, ...]]:
    """扫描语料目录，收集所有 n-gram。"""
    grams: set[tuple[int, ...]] = set()
    root = Path(corpus_dir)
    files = sorted(root.glob("**/*.musicxml"))
    for p in files[:max_files]:
        try:
            score = load_score(p)
        except ScoreParseError:
            continue
        grams |= _ngram_set(score, n)
    return grams


def ngram_overlap(submission_dir: str | Path, corpus_dir: str | Path,
                  n: int = 8, max_files: int = 2000) -> dict:
    """计算提交包中每个输出的 n-gram 重合率。

    Returns::

        {"n": 8, "corpus_files_scanned": int, "corpus_ngrams": int,
         "samples": [{"file": "outputs/x.musicxml", "n_grams": int,
                      "overlap": int, "overlap_rate": float,
                      "suspicious": bool}], "suspicious_count": int}
    """
    sub = Path(submission_dir)
    corpus_grams = build_corpus_ngrams(corpus_dir, n=n, max_files=max_files)
    outputs = sorted((sub / "outputs").glob("*.musicxml"))

    samples = []
    suspicious = 0
    for p in outputs:
        try:
            score = load_score(p)
        except ScoreParseError:
            samples.append({"file": f"outputs/{p.name}", "error": "parse_error"})
            continue
        grams = _ngram_set(score, n)
        overlap = len(grams & corpus_grams)
        rate = (overlap / len(grams)) if grams else 0.0
        is_sus = rate >= 0.5
        if is_sus:
            suspicious += 1
        samples.append({
            "file": f"outputs/{p.name}",
            "n_grams": len(grams),
            "overlap": overlap,
            "overlap_rate": round(rate, 4),
            "suspicious": bool(is_sus),
        })

    return {
        "n": n,
        "corpus_files_scanned": min(
            len(list(Path(corpus_dir).glob("**/*.musicxml"))), max_files),
        "corpus_ngrams": len(corpus_grams),
        "samples": samples,
        "suspicious_count": suspicious,
        "note": "overlap_rate >= 0.5 标记为 suspicious（仅提示，需人工复核）",
    }

# ═══════════════════════════════════════════════════════════════
#  symbolic fingerprinting 原创性报告（v1.1，参考 AIMGEF 思路）
# ═══════════════════════════════════════════════════════════════
#
# 比 n-gram 重合更严谨：fingerprint = (4 个音程差 + 4 个时值类标签) 的规范化
# 元组，按窗口统计「生成输出中与语料完全相同的 fingerprint」的比例 =
# 记忆率。连续匹配的窗口链还能给出「最长被记住的乐句长度」。


def _duration_class_of(d: float) -> int:
    """时值 → 8 个粗略类（用于 fingerprint）。"""
    classes = (4.0, 2.0, 1.0, 0.5, 0.25, 3.0, 1.5, 0.75)
    best_i, best_d = 0, float("inf")
    for i, c in enumerate(classes):
        diff = abs(d - c)
        if diff < best_d - 1e-12:
            best_d, best_i = diff, i
    return best_i


def score_fingerprints(score, window_notes: int = 5) -> dict:
    """为一首曲生成 symbolic fingerprints。

    Returns: ``{fingerprint_tuple: set[window_start_measure_index]}``。

    fingerprint 由同声部连续 ``window_notes`` 个音的：
    - ``window_notes - 1`` 个有符号音程差
    - ``window_notes`` 个时值类标签
    组成（移调不变、时值量化）。
    """
    from .metrics.motif_metrics import voice_sequences
    from .metrics.beatgrid import measure_length_quarters

    measures = list(getattr(score, "measures", []) or [])
    # 收集每声部的 (bar_position, pitch, duration_class)
    seqs: dict[tuple[int, int], list[tuple[float, int, int]]] = {}
    for mi, m in enumerate(measures):
        mlen = measure_length_quarters(getattr(m, "time_signature", (4, 4)))
        for n in m.notes:
            if n.is_rest or n.pitch is None:
                continue
            vkey = (int(getattr(n, "staff", 1) or 1),
                    int(getattr(n, "voice", 1) or 1))
            pos = float(mi) + float(n.onset) / max(mlen, 1e-9)
            seqs.setdefault(vkey, []).append(
                (pos, int(n.pitch), _duration_class_of(float(n.duration))))
    for vkey in seqs:
        seqs[vkey].sort(key=lambda t: (t[0], t[1]))

    n = max(2, int(window_notes))
    fps: dict[tuple, set[int]] = {}
    for vkey, seq in seqs.items():
        if len(seq) < n:
            continue
        k = n - 1
        ivs = [seq[i + 1][1] - seq[i][1] for i in range(len(seq) - 1)]
        for i in range(len(seq) - n + 1):
            fp = (tuple(ivs[i:i + k]),
                  tuple(d for _, _, d in seq[i:i + n]))
            start_pos = seq[i][0]
            fps.setdefault(fp, set()).add(int(start_pos))
    return fps


def build_corpus_fingerprints(corpus_dir: str | Path,
                              window_notes: int = 5,
                              max_files: int = 2000) -> dict:
    """扫描语料目录，收集所有 fingerprint → 来源文件集合。"""
    out: dict[tuple, set[str]] = {}
    root = Path(corpus_dir)
    files = sorted(root.glob("**/*.musicxml"))[:max_files]
    for p in files:
        try:
            score = load_score(p)
        except ScoreParseError:
            continue
        for fp in score_fingerprints(score, window_notes=window_notes):
            out.setdefault(fp, set()).add(p.name)
    return out


def _longest_match_chain(score, corpus_fps: set,
                         window_notes: int = 5) -> int | None:
    """最长连续匹配窗口链 × window_notes = 覆盖音数（至少 window_notes）。"""
    from .metrics.motif_metrics import voice_sequences
    from .metrics.beatgrid import measure_length_quarters

    measures = list(getattr(score, "measures", []) or [])
    seqs: dict[tuple[int, int], list[tuple[float, int, int]]] = {}
    for mi, m in enumerate(measures):
        mlen = measure_length_quarters(getattr(m, "time_signature", (4, 4)))
        for n in m.notes:
            if n.is_rest or n.pitch is None:
                continue
            vkey = (int(getattr(n, "staff", 1) or 1),
                    int(getattr(n, "voice", 1) or 1))
            pos = float(mi) + float(n.onset) / max(mlen, 1e-9)
            seqs.setdefault(vkey, []).append(
                (pos, int(n.pitch), _duration_class_of(float(n.duration))))
    for vkey in seqs:
        seqs[vkey].sort(key=lambda t: (t[0], t[1]))

    n = max(2, int(window_notes))
    longest = 0
    for vkey, seq in seqs.items():
        if len(seq) < n:
            continue
        k = n - 1
        ivs = [seq[i + 1][1] - seq[i][1] for i in range(len(seq) - 1)]
        run = 0
        for i in range(len(seq) - n + 1):
            fp = (tuple(ivs[i:i + k]),
                  tuple(d for _, _, d in seq[i:i + n]))
            if fp in corpus_fps:
                run += 1
                longest = max(longest, run)
            else:
                run = 0
    if longest == 0:
        return None
    return longest + n - 1


def originality_report(submission_dir: str | Path,
                       corpus_dir: str | Path,
                       window_notes: int = 5,
                       max_files: int = 2000,
                       threshold: float = 0.5) -> dict:
    """生成 symbolic fingerprinting 原创性报告。

    Returns::

        {
          "window_notes": int, "corpus_files_scanned": int,
          "corpus_fingerprints": int,
          "samples": [{"file", "fingerprints_total", "matched",
                       "match_rate", "longest_match_notes",
                       "matched_sources", "originality_score",
                       "suspicious"}],
          "suspicious_count": int,
          "note": "match_rate >= threshold 标记为 suspicious（仅提示，需人工复核）",
        }
    """
    sub = Path(submission_dir)
    corpus_fps = build_corpus_fingerprints(corpus_dir,
                                           window_notes=window_notes,
                                           max_files=max_files)
    corpus_set = set(corpus_fps.keys())
    outputs = sorted((sub / "outputs").glob("*.musicxml"))

    samples = []
    suspicious = 0
    for p in outputs:
        try:
            score = load_score(p)
        except ScoreParseError:
            samples.append({"file": f"outputs/{p.name}",
                            "error": "parse_error"})
            continue
        fps = score_fingerprints(score, window_notes=window_notes)
        total = len(fps)
        matched_fps = [fp for fp in fps if fp in corpus_set]
        matched = len(matched_fps)
        match_rate = (matched / total) if total else 0.0
        is_sus = match_rate >= threshold
        if is_sus:
            suspicious += 1
        sources = set()
        for fp in matched_fps[:200]:
            sources |= corpus_fps.get(fp, set())
        longest = _longest_match_chain(score, corpus_set,
                                       window_notes=window_notes)
        samples.append({
            "file": f"outputs/{p.name}",
            "fingerprints_total": total,
            "matched": matched,
            "match_rate": round(match_rate, 4),
            "longest_match_notes": longest,
            "matched_sources": sorted(sources)[:5],
            "originality_score": round(1.0 - match_rate, 4),
            "suspicious": bool(is_sus),
        })

    return {
        "window_notes": window_notes,
        "corpus_files_scanned": min(
            len(list(Path(corpus_dir).glob("**/*.musicxml"))), max_files),
        "corpus_fingerprints": len(corpus_fps),
        "samples": samples,
        "suspicious_count": suspicious,
        "note": "match_rate >= threshold 标记为 suspicious（仅提示，需人工复核）",
    }

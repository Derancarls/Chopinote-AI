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

"""裁判调用的磁盘缓存。

key = sha256(provider | model | temperature | messages 的规范化 JSON)
命中直接返回，不重复花钱。缓存目录默认 ``benchmarks/.cache/judge/``
（已 gitignore）；用 ``--no-cache`` 或传 ``cache=None`` 跳过。
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

DEFAULT_CACHE_DIR = "benchmarks/.cache/judge"


def cache_key(provider: str, model: str, temperature: float,
              messages: list[dict]) -> str:
    payload = json.dumps(
        {"provider": provider, "model": model,
         "temperature": round(float(temperature), 6),
         "messages": messages},
        ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class JudgeCache:
    """极简文件缓存：一个 key 一个文本文件。"""

    def __init__(self, root: str | Path = DEFAULT_CACHE_DIR):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.hits = 0
        self.misses = 0

    def _path(self, key: str) -> Path:
        return self.root / f"{key}.txt"

    def get(self, provider: str, model: str, temperature: float,
            messages: list[dict]) -> str | None:
        p = self._path(cache_key(provider, model, temperature, messages))
        if p.exists():
            self.hits += 1
            return p.read_text(encoding="utf-8")
        self.misses += 1
        return None

    def put(self, provider: str, model: str, temperature: float,
            messages: list[dict], text: str) -> None:
        p = self._path(cache_key(provider, model, temperature, messages))
        p.write_text(text, encoding="utf-8")

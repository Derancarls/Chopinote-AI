"""LLM 裁判（默认 DeepSeek，OpenAI-compatible；支持多 provider）。

- ``client``   OpenAI-compatible HTTP 客户端（stdlib urllib，无第三方依赖）
- ``prompts``  盲评 rubric / 成对比较 / 盲辨提示词 + 严格 JSON 解析
- ``cache``    磁盘缓存（key = sha256(provider|model|temperature|messages)）
- ``validate`` 裁判效度检验（正负对照 / 交换一致 / 盲辨 / 裁判间一致）
- ``runner``   把 L5 接入评测流程（无 key → available:false）
"""

from .client import (
    JudgeConfigError,
    JudgeUnavailable,
    OpenAICompatibleClient,
    JudgePool,
    load_judge_config,
)

__all__ = [
    "JudgeConfigError",
    "JudgeUnavailable",
    "OpenAICompatibleClient",
    "JudgePool",
    "load_judge_config",
]

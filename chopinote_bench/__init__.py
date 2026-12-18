"""Chopinote Bench — 符号音乐续写公开评测（模型无关、多维、可复现）。

模块划分
--------
- ``seeds``       seed manifest 校验、确定性分层抽样、快照哈希（纯 Python）
- ``protocol``    提交包校验与构造（纯 Python）
- ``report``      聚合（mean/std、bootstrap CI、失败率、分层）与多维 Markdown
- ``ir``          bench 自有乐谱 IR（Score/Measure/Note）与 MusicXML 解析（依赖 music21）
- ``features``    乐谱层特征 + JS 散度（纯 Python）
- ``metrics/``    L1 合法性 / L2 分布保真度 / L3 乐理规则 / L4 续写关系
- ``judge/``      LLM 裁判（默认 DeepSeek，OpenAI-compatible；可扩展多 provider）
- ``synthetic``   规则合成 seed（demo 与测试用）
- ``baselines``   基线生成器（随机合法 / 动机重复 / 一阶马尔可夫）
- ``notation``    Score → ABC 文本（LLM 输入）
- ``runner``      评测编排
- ``audit``       可选：n-gram 记忆/重复检测
- ``cli``         ``chopinote-bench`` 命令行入口

设计原则：公开维度全部在 **MusicXML 乐谱层** 定义，不依赖 REMI tokenizer /
模型内部；token 层指标只作内部诊断。**bench 不依赖本仓库任何其他包或数据。**
"""

from .version import (
    BENCHMARK_VERSION,
    CONTINUATION_BARS,
    METRICS_VERSION,
    REPORT_SCHEMA_VERSION,
    SAMPLES_PER_SEED,
    SEED_BARS,
)

__all__ = [
    "BENCHMARK_VERSION",
    "METRICS_VERSION",
    "REPORT_SCHEMA_VERSION",
    "SEED_BARS",
    "CONTINUATION_BARS",
    "SAMPLES_PER_SEED",
]

"""Chopinote Bench 版本与协议常量。

版本冻结规则（v1.0 起）：

- ``BENCHMARK_VERSION`` 变化，才允许修改 seed 快照集合、指标定义、协议常量。
  旧版本的报告与排名必须保留。
- ``METRICS_VERSION`` 变化，表示指标实现或定义有改动（哪怕 benchmark 版本未变）。
- ``REPORT_SCHEMA_VERSION`` 变化，表示 report.json 的字段结构有改动。

报告必须同时写出三个版本号与 seed snapshot 哈希，任何跨版本比较都要先核对。
"""

from __future__ import annotations

# ── 版本 ──────────────────────────────────────────────────────
BENCHMARK_VERSION = "v1.0"
METRICS_VERSION = "1"
REPORT_SCHEMA_VERSION = "1"

# ── 续写任务协议常量（v1 固定，不随模型变化）────────────────────
SEED_BARS = 4              # seed 长度（小节）
CONTINUATION_BARS = 32     # 续写长度（小节）
SAMPLES_PER_SEED = 4       # 每条 seed 的独立生成样本数

# ── 文件名约定 ────────────────────────────────────────────────
SUBMISSION_FILENAME = "submission.json"
REPORT_JSON_FILENAME = "report.json"
REPORT_MD_FILENAME = "report.md"

# ── 提交协议允许的采样参数字段（写入元数据，参与可比性核对）──
# 注意：这些只是「必须记录」的字段，值由提交方填写并在同一轮评测内保持一致。
SUBMISSION_REQUIRED_FIELDS = (
    "benchmark_version",
    "seeds_snapshot",
    "selection_salt",
    "model",
    "sample_config",
    "outputs",
)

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
BENCHMARK_VERSION = "v1.1"
# v0.4.4-fix17: 从 "3" 递增到 "4"。
#
# 自 METRICS_VERSION 定为 "3"（62b3d39）以来，下列提交都改变了指标的可观测
# 行为，而版本号没有跟着动 —— 结果是 meta 三元组完全相同的两份报告，L5 数字
# 的含义可能不同：
#   9301ce7 (fix5)  L5 参考续写从「顺序取模」改为「按 seed_id 严格配对」
#   1f83cf0 (fix8)  平行五度负样本从「实测 0 违规」改为真正制造违规
#   0af6185 (fix9)  judge validate 的 seed/continuation 不再重叠
#   7bda35c (fix10) protocol 拒绝 outputs/ 内的符号链接目录
# 按本文件自己的冻结规则（"METRICS_VERSION 变化，表示指标实现或定义有改动"），
# 这些都必须递增。
# v0.4.5: L1 声部数门槛 4→8（voice_count 判据的分母变了，指标含义随之改变）。
#
# v0.4.6: 从 "5" 递增到 "6"。
#   - L1 合法性：新增 note_density / valid_bar_ratio / empty_span 三个硬/软
#     判据；`has_notes` 收紧为仅表示「存在音符」，不再被当作内容完整性；
#     同一份谱面的 L1 结果可能从 pass 变为 fail（例如大量空小节）。
#   - L3 平行五/八度：改为**事件级声部运动判定**，区分平行五度、平行八度、
#     同音保持（static）、斜向（oblique）、反向（contrary）；旧实现把
#     「相邻小节代表音相同/反向」也算作平行，属于错误的指标定义。
#   - L3 输出新增 rule_integrity（规则覆盖率）与 per-rule status；
#     规则失败/不适用时不再记 0。
#   历史报告（metrics_version="5"）的 L1/L3 数字与新版本不可直接比较；
#   需要跨版本比较时必须在 metrics_version="6" 下重新评测（不需要重新训练
#   模型，benchmark 可对同一 checkpoint 重跑）。
#
# v0.4.6-fix2: 从 "6" 递增到 "7"。本轮改了 L2/L5 的指标定义与输出：
#   - L2 特征向量 36 → 40 维：新增 5 个**顺序敏感**标量
#     （interval_abs_mean / interval_direction_balance / ioi_mean /
#      ioi_std / voices_per_bar）。旧 36 维全是与顺序无关的统计量，把一首
#     曲子打乱音符特征几乎不变 —— 判别性 AUC 对「旋律怎么走」失明。
#     维度变了，AUC 与 JS 都不可与旧版本直接比较。
#   - L2 新增 `auc_discriminable` / `auc_discriminability_reason`：参考集
#     「真实 vs 真实」基线 AUC 远离 0.5、或生成 vs 真实 AUC 落在 0.5 的
#     退化区间时，报「不可判别」而不是给出看似良好的 0.5。
#   - L4 新增 `perceived_key_match` / `perceived_key_match_reason`
#     （K-S 估计调性一致率，此前字段恒为 None）。
#   - L5 辩论多数票统一到 gen_better/ref_better/tie 标签空间（此前用
#     A/B/tie 聚合，而调用方传的是 gen_better/ref_better，每对都返回
#     "error"，win/tie/loss 恒 0）。
#   - ABC `cadence_quality` 改从**音符**检测终止式（旧实现读 A1 注入的
#     `<Cad>` 标注，测的是规划器不是音乐）；`parallel_fifths_check` 改为
#     事件级逐声部（与 bench 同源）；`pitch_range_check` 逐音跟踪 `<Tonic>`。
#   历史报告（metrics_version="6"）的 L2/L4/L5 数字与新版本不可直接比较。
METRICS_VERSION = "7"
REPORT_SCHEMA_VERSION = "3"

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

# ── 乐理层指标常量（v1.1 冻结；改动需升 METRICS_VERSION）────────
# 拍网格：由拍号推导（见 metrics/beatgrid.py），不写死 4/4
KEY_WINDOW_BARS = 4          # 调性分窗大小（小节）
KEY_WINDOW_MIN_NOTES = 8     # 分窗估计调性所需最少音符数
MOTIF_N = 4                  # 动机 = n-gram 音数（n-1 个音程）
MOTIF_MIN_BAR_GAP = 4        # 长程复现的最小间隔（小节）
MOTIF_MAX_REPEAT_NOTES = 32  # 最长重复动机扫描上限（音数）
OOK_STEP_QUARTERS = 0.25     # 调外音检测的步长（十六分音符）


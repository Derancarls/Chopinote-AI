# Chopinote Bench — 数据资产

这是 Chopinote Bench 的**数据目录**（seed 库、参考续写、隐藏测试集）。
代码在仓库根的 `chopinote_bench/` 包，这里只放数据与配置。

## 目录结构

```
benchmarks/
├── README.md                 # 本文件
├── judge_config.example.yaml  # LLM 裁判配置示例（复制后填 key 环境变量名）
├── seeds/
│   ├── README.md             # seed manifest schema + 抽样/冻结规则
│   ├── v1.0/                 # 规划中的历史版本目录（当前磁盘不存在）
│   └── v1.1/                 # benchmark v1.1（当前版本；仅 README，seed 资产待填充）
│       ├── README.md         # v1.1 版本说明与变更
│       ├── manifest.jsonl    # 待填充：一行一条 seed 元数据
│       ├── LICENSE           # 待填充：数据许可（与代码 MIT 分离）
│       ├── ATTRIBUTION.md    # 待填充：逐条来源/作者/许可
│       ├── pd_real/          # 待填充：公开领域乐谱（钢琴独奏）
│       └── synthetic/        # 待填充：规则合成 seed（无版权）
└── hidden/                   # 不公开：参考续写 / 隐藏测试集（.gitignore）
```

`.gitignore` 规则：
- `benchmarks/seeds/**/*.musicxml`、`*.jsonl`、`*.md` → **入库**（公开资产）
- `benchmarks/hidden/`、`benchmarks/.cache/`、`benchmarks/results/` → **忽略**

## 许可

- **代码**（`chopinote_bench/`）：MIT，同仓库主许可
- **数据**（`benchmarks/seeds/`）：以 `seeds/<version>/LICENSE` 为准。
  seed 来源仅限**公开领域（PD）/ CC0 / CC-BY-4.0**，逐条来源与许可见
  `ATTRIBUTION.md`。**不得**纳入仍受版权保护或带非商用限制的乐谱。

> 注意：music21 自带 corpus 的许可说明明确「部分编码可能不可商用」，因此
> 不能整体直接作为公开 seed 分发 —— 需逐文件核实许可，或改用 PD/CC0 来源。

## 参考续写（隐藏）

`seeds/<version>/manifest.jsonl` 的 `reference_file` 字段**仅允许出现在隐藏
manifest**（公开 manifest 必须为 `null`，校验会报错）。参考续写用于：

- L2 分布保真度（真实 vs 生成的分布对比 + 判别性 AUC）
- L5 成对比较（生成 vs 真实的盲评）

参考续写**不随仓库公开**；只公开其统计与评测结果。

## 版本冻结

- `benchmark_version`（如 `v1.1`）冻结后：**seed 集合、指标定义、协议常量**
  都不再改动。旧版本报告与排名保留。
- 隐藏测试集建议每 12 个月轮换一次（社区/评测方可申请新的 hidden manifest）。
- 换 `selection_salt` = 新一轮评测（不同抽样），结果单独标注 —— 不改变版本。

## 常用命令

```bash
# 校验 seed manifest（含文件存在与 sha256）
python -m chopinote_bench seeds validate --manifest benchmarks/seeds/v1.1/manifest.jsonl \
    --root benchmarks/seeds/v1.1

# 确定性抽样（同一 version + salt → 同一批 seed）
python -m chopinote_bench seeds sample \
    --manifest benchmarks/seeds/v1.1/manifest.jsonl \
    --root benchmarks/seeds/v1.1 \
    --salt 20260101 --n 50 --out /tmp/snapshot.json

# 生成合成 seed 库（demo / 测试 / 无版权备用）
python -m chopinote_bench seeds generate-synthetic --out /tmp/seeds --n 16

# 离线端到端 demo（合成 seed + 基线 + 报告，不调 LLM）
python -m chopinote_bench demo --out /tmp/bench-demo --n-seeds 8
```

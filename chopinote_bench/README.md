# Chopinote Bench

**符号音乐续写公开评测** — 模型无关、多维、可复现。

- **模型无关**：公开指标全部在 **MusicXML 乐谱层** 定义，不依赖 REMI tokenizer
  或任何模型内部。任何产出 MusicXML 续写的系统都能提交。
- **多维**：L1 合法性 / L2 分布保真度 / L3 乐理规则 / L4 与 seed 的关系 /
  L5 LLM 裁判。**不合成单一总分**。
- **可复现**：seed 快照哈希（确定性抽样）、采样参数、代码 commit 全部写入
  提交元数据与报告。
- **诚实**：缺参考语料 → `available: false`；失败样本单独计入失败率，不静默
  当 0 分拉低均值。

## 任务协议（v1：只做续写）

```
输入: seed.musicxml（4 小节，钢琴独奏，固定拍号/调号/调性）
输出: continuation.musicxml（32 小节）
每 seed 样本数: K = 4
采样参数: 必须写入 submission.json（temperature / top_k）
```

## 提交包

```
submission/
├── submission.json
└── outputs/
    ├── <seed_id>__k0.musicxml
    └── ...
```

`submission.json`：

```json
{
  "benchmark_version": "v1.0",
  "seeds_snapshot": "<snapshot_sha256>",
  "selection_salt": "<salt>",
  "model": "chopinote-your-model",
  "checkpoint": "step_N.pt",
  "code_commit": "9fdf14b",
  "sample_config": {"temperature": 0.9, "top_k": 50, "k_samples": 4},
  "outputs": [{"seed_id": "pd_0001", "k": 0, "file": "outputs/pd_0001__k0.musicxml"}]
}
```

校验：`python -m chopinote_bench submission validate --dir <提交包> --snapshot <快照>`
（结构性错误 → 退出码 2，不做「带病继续」）。

## 指标体系

| 层 | 内容 | 说明 |
|---|---|---|
| **L1 合法性** | bars_exact / has_notes / pitch_range / voice_count / time_capacity | **硬门槛**：任一失败即 FAIL，不进 L2–L4 均值，只计入失败率 |
| **L2 分布保真度** | 逐特征 JS 散度 + **判别性 AUC** | AUC 越接近 0.5 越难与真实区分（模型无关、无法靠调参作弊）；基线 = 真实 vs 真实 |
| **L3 乐理规则** | 平行五度/八度、声部交叉/间距、导音解决、结尾终止式 | 复用 `chopinote_abc.constraints` 的 Score 级规则；**规则失败不崩整场** |
| **L4 续写关系** | 调性/拍号一致、seed vs 续写 JS、密度比、动机/轮廓 3-gram 复现 | 逐 (seed, 续写) 对计算 |
| **L5 LLM 裁判** | 5 维绝对分（1–5）+ 成对比较（vs 真实，A/B 双向）+ 效度检验 | 默认 DeepSeek，支持多 provider；无 key → `available:false` |

**不做（v1 明确边界）**：乐句边界终止式检测、不协和音解决率（需要更可靠判据，
留 v1.1 评估）；token 层指标只作内部诊断，不进公开比较。

### 判别性 AUC 怎么读

- 生成集与参考集各取特征向量（36 维），用 L2 逻辑回归 + 5 折交叉验证
- AUC = 0.5 → 无法区分；AUC = 1.0 → 完全可分（模型输出明显不像真实）
- 「不可区分度」= `1 - 2*|AUC - 0.5|`
- 参考基线：把真实参考拆两半互比，AUC 应 ≈ 0.5
- 样本不足（每类 <10 或总数 <40）→ AUC 标 `null` + reason（不伪造）

### LLM 裁判效度检验

`python -m chopinote_bench judge validate --config ... --reference-manifest ...`

- **正负对照**：真实续写 vs 故意破坏（随机改音 / 截断 / 平行五度），问裁判哪个好
- **交换一致**：A/B 互换顺序各评一次，结论应一致（消顺序偏置）
- **盲辨准确率**：问「真人还是 AI」，越低说明生成越像真实
- **裁判间一致**：多 provider 一致率
- 阈值（默认 `control_accuracy>=0.75`、`swap_consistency>=0.75`）**是临时值，
  需在真实 seed 上重新校准**，可在配置覆盖；报告会写出阈值与是否通过

## 命令

```bash
# 离线端到端 demo（合成 seed + 基线 + 报告，不调 LLM）
python -m chopinote_bench demo --out /tmp/bench-demo --n-seeds 8

# 校验提交包
python -m chopinote_bench submission validate --dir <提交包> --snapshot <快照>

# 评测（有参考 manifest 时算 L2 分布 + L5 成对比较）
python -m chopinote_bench evaluate \
  --submission <提交包> --snapshot <快照> --out <报告目录> \
  --reference-manifest <隐藏参考 manifest> \
  --no-judge            # 跳过 LLM 裁判

# 裁判效度检验（真实调用 API，手动跑）
python -m chopinote_bench judge validate \
  --config benchmarks/judge_config.example.yaml \
  --reference-manifest <隐藏参考 manifest> --out <输出目录>

# 可选：n-gram 记忆检测
python -m chopinote_bench audit overlap --submission <提交包> --corpus <语料目录>
```

退出码：`0` 成功；`2` 校验错误；`3` 需要裁判但不可用。

## 模块

```
chopinote_bench/
├── version.py        # BENCHMARK_VERSION / METRICS_VERSION / REPORT_SCHEMA_VERSION + 协议常量
├── seeds.py          # manifest 校验、确定性分层抽样、快照哈希（纯 Python）
├── protocol.py       # 提交包校验与构造（纯 Python）
├── report.py         # mean/std、bootstrap CI、失败率、分层聚合、多维 Markdown
├── score.py          # 乐谱读取（包装 chopinote_abc.parser，依赖 music21）
├── features.py       # 乐谱层特征 + JS 散度（纯 Python）
├── metrics/          # L1 legality / L2 distribution / auc / L3 theory / L4 continuation
├── judge/            # client（urllib）/ prompts / cache / validate / runner
├── notation.py       # Score → ABC 文本（LLM 输入，有损）
├── synthetic.py      # 规则合成 seed（demo/测试/无版权备用）
├── baselines.py      # 随机合法 / 动机重复 / 一阶马尔可夫
├── runner.py         # 评测编排 + demo
├── audit.py          # n-gram 记忆/重复检测
└── cli.py            # chopinote-bench 命令行
```

## 设计原则

1. **不提供单一总分** —— 一个大总分掩盖差异在哪，也容易被针对性优化
2. **失败率单独报** —— 崩坏样本不混进均值
3. **样本不足标 null** —— 不用 0/0.5 伪装有效分数
4. **参考系必须存在** —— 真实续写（上限）、随机合法（地板）、基线模型
5. **版本冻结** —— v1.0 后改 seed/指标/协议必须升版本；旧版本报告与排名保留

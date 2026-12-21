# Chopinote Bench

**符号音乐续写公开评测** — 模型无关、多维、可复现。

- **模型无关**：公开指标全部在 **MusicXML 乐谱层** 定义，不依赖 REMI tokenizer
  或任何模型内部。任何产出 MusicXML 续写的系统都能提交。
- **自包含**：bench 不 import 本仓库其他包（`chopinote_abc` / `chopinote_model` /
  `chopinote_dataset`），也不读仓库内数据路径。只依赖 `music21`（+ 可选 `numpy`
  用于 AUC）。第三方 `pip install -r chopinote_bench/requirements.txt` 即可使用。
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
  "benchmark_version": "v1.1",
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

### outputs 的绑定约束（v1.1 起严格校验）

每条声明的 `seed_id` / `k` / `file` 必须**一一对应**，协议把三者当作一个整体校验，
而不是分别检查 seed 集合与文件名集合：

- `k` 必须是 JSON 整数（`true` / `"0"` / `1.0` 一律拒绝），且 `0 <= k < k_samples`；
- `file` 必须**恰好**是 `outputs/{seed_id}__k{k}.musicxml` —— 文件名本身就是
  `(seed_id, k)` 的函数，所以「合法文件名配另一个 k」「两个 seed 的文件互换」
  「seed 正确但文件是别人的」都无法通过；
- 同一 `(seed_id, k)` 或同一 `file` 不得重复声明（重复声明会让同一结果被重复
  评分，集合去重会掩盖这一点，因此按声明条数逐条校验）；
- `file` 必须是相对路径：拒绝绝对路径、含 `..` 的路径；规范化（跟随符号链接）
  后的真实路径必须恰好是 `outputs/` 下的那个普通文件 —— 符号链接指向包外是
  路径逃逸，指向包内另一个文件则是别名；硬链接（同一 inode 的另一个名字）同样
  拒绝：两者都会让同一份内容被当作多个 `(seed_id, k)` 评分；
- 声明的集合必须恰好是「快照全部 seed × k=0..K-1」，`outputs/` 目录里不得有
  未声明的 `.musicxml`。k 齐全性在没有快照时同样校验（K 取协议默认值或显式
  参数）。

校验器把提交包内容视为不可信输入：非 UTF-8 / 嵌套过深的 JSON、含 NUL 或超长的
`seed_id`、符号链接环等一律转成校验错误返回，不会抛出未捕获异常。

`sample_config.k_samples` 与命令行显式传入的 `--k-samples` 不一致时报错，不静默
取其一。校验通过后 runner 只消费规范化结果（`protocol.load_validated_submission`），
不再重新读取未经验证的原始 `outputs`。

以上都是**结构性**约束，收紧后仍属 `BENCHMARK_VERSION = "v1.1"`：合法提交包
（每条声明的 `k` 与文件名一致）不受影响，被拒的只有原本就自相矛盾的提交。
`k` 字段此前在协议文档中已存在但从未被读取，旧提交若缺 `k` 或 `k` 与文件名
不符，会在 v1.1 下明确报错，而不是被静默误解析。

## 指标体系

| 层 | 内容 | 说明 |
|---|---|---|
| **L1 合法性** | bars_exact / has_notes / pitch_range / voice_count / time_capacity | **硬门槛**：任一失败即 FAIL，不进 L2–L4 均值，只计入失败率 |
| **L2 分布保真度** | 逐特征 JS 散度 + **判别性 AUC**；12×12 音级/时值转移矩阵 JS；PD/DD 分布重叠；可选 FMD | AUC 越接近 0.5 越难与真实区分（模型无关、无法靠调参作弊）；基线 = 真实 vs 真实 |
| **L3 乐理规则** | 平行五度/八度、声部交叉/间距、导音解决、结尾终止式；**和声稳定性 / 调性稳定性 / 动机多样性** 三子块 | bench 自有规则（`theory_rules.py`，自包含）；**规则逐条隔离执行**，失败标记 `status=error`、计数为 `null`（不是零违规），见「L3 规则执行状态」 |
| **L4 续写关系** | 调性/拍号一致、seed vs 续写 JS、密度比、动机/轮廓 3-gram 复现、**感知调性一致率**（K-S 估计） | 逐 (seed, 续写) 对计算 |
| **L5 LLM 裁判** | 5 维绝对分（1–5）+ 成对比较（vs 真实，A/B 双向）+ 效度检验；**可选多角色/辩论模式** | 默认 DeepSeek，支持多 provider；无 key → `available:false` |

**不做（v1 明确边界）**：乐句边界终止式检测、不协和音解决率（需要更可靠判据，
留 v1.1 评估）；token 层指标只作内部诊断，不进公开比较。

### 乐理层三子块（v1.1）

L3 在原有规则计数之外，新增三个**客观统计**子块（纯 Python、无 ML、无标定）：

**和声稳定性 `harmony_stability`**（每拍窗口和弦识别，固定低音 tie-break）
`chord_explainability` / `chord_fit_mean` / `diatonic_chord_rate` /
`functional_validity` / `harmonic_rhythm_changes_per_bar` /
`harmonic_rhythm_strong_beat_rate` / `harmonic_rhythm_interval_cv`
（纯单声部无同时发声 → `available:false, reason:insufficient_polyphony`）

**调性稳定性 `tonal_stability`**（Krumhansl-Schmuckler 模板相关；
小调音阶 = 自然小调 ∪ 和声小调，避免导音被误判调外）
`key_confidence` / `key_margin` / `window_key_agreement` /
`window_tonic_agreement` / `key_signature_agreement` / `in_key_note_rate` /
`out_of_key_step_rate`（OOK） / `pitch_class_entropy`（PCE） /
`scale_consistency`（SC） / `pitch_in_scale_rate`（PISR） /
`modulation_count` / `related_modulation_rate` /
`window_pc_entropy_beat` / `window_pc_entropy_1bar` / `window_pc_entropy_4bar`

**动机多样性 `motif_diversity`**（4 音滑窗的音程元组为动机类型，移调不变）
`n_motif_types` / `n_motif_occurrences` / `motif_ttr` /
`motif_norm_entropy` / `motif_types_per_bar` / `motif_repetition_rate` /
`motif_long_range_rate` / `motif_mean_recurrence_gap_bars` /
`motif_transformation_rate` / `longest_repeated_motif_notes`；
跨样本多样性 `sample_motif_js`（同 seed 的 K 个样本之间）

**参数冻结**（见 `version.py`）：`KEY_WINDOW_BARS=4`、`KEY_WINDOW_MIN_NOTES=8`、
`MOTIF_N=4`、`MOTIF_MIN_BAR_GAP=4`、`MOTIF_MAX_REPEAT_NOTES=32`、
`OOK_STEP_QUARTERS=0.25`；拍网格由拍号推导（6/8 一拍=附点四分，强拍见
`metrics/beatgrid.py`）。

### L3 规则执行状态（metrics v3 / report schema v3）

`evaluate_theory_rules` 逐条执行 `theory_rules.SCORE_RULES`，每条规则独立
`try/except`：一条规则抛异常只把该条记为 `status="error"`（带 `error_type` 与
`error` 摘要），其余规则照常执行、结果保留。逐样本结果包含：

```json
{
  "per_rule": {"parallel_fifths": null, "parallel_octaves": 1, ...},
  "rule_status": {
    "parallel_fifths": {"rule": "check_parallel_fifths_score", "status": "error",
                        "error_type": "RuntimeError", "error": "...",
                        "violations": null},
    "parallel_octaves": {"rule": "check_parallel_octaves_score", "status": "ok",
                         "violations": 1}
  },
  "status": "incomplete",
  "complete": false,
  "rule_integrity": {"rules_total": 5, "rules_ok": 4, "rules_failed": 1,
                     "rule_coverage": 0.8, "failed_rules": ["parallel_fifths"]}
}
```

- `status` 取值：`ok`（全部样本成功）/ `error`（全部样本失败）/ `partial`
  （部分样本失败）/ `unavailable`（规则未在 `SCORE_RULES` 中注册或规则表无法导入）。
- 失败规则（`error`/`partial`/`unavailable`）的 `count` 与 `per_100_bars`
  为 `null`，`violations_observed` 只保留已成功样本上观察到的计数，
  `samples_evaluated` / `samples_failed` / `samples_total` 给出执行覆盖面。
  **失败不会被统计成 0 违规**；真正的零违规是 `status="ok", count=0`。
- 聚合后 `L3_theory` 带 `status`（`complete` / `incomplete`）、`complete` 与
  `rule_integrity`（`rules_total` / `rules_ok` / `rules_failed` /
  `rule_coverage` / `failed_rules`）。任一条规则未全部成功 → `status="incomplete"`。
- 报告 Markdown 在 L3 节顶部显示「⚠ L3 数据不完整」，列出失败规则、错误类型
  与摘要；规则表多出「状态」列，失败规则的计数显示为 `—`。
- 分层聚合里的 `L3_parallel_fifths_per_100_bars` 在规则失败时为 `null`，不再
  回落成 0。
- `per_rule` 缺失 `rule_status` 的旧结果会被视为「未执行」，不会被当成零违规。

### 判别性 AUC 怎么读

- 生成集与参考集各取特征向量（35 维 = 12 音级 + 12 时值/音程 + 8 时值桶 + 3 标量），用 L2 逻辑回归 + 5 折交叉验证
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

# 可选：symbolic fingerprinting 原创性报告（更严谨的记忆检测）
python -m chopinote_bench audit originality --submission <提交包> --corpus <语料目录>

# 可选：FMD（需提供 module:function 形式的嵌入提供者）
python -m chopinote_bench evaluate --submission <提交包> --snapshot <快照> \
  --out <报告目录> --embedding-provider my_pkg.embed:embed_scores

# 可选：多角色/辩论式裁判（成对比较走多角色）
python -m chopinote_bench evaluate --submission <提交包> --snapshot <快照> \
  --out <报告目录> --judge-mode debate
```

退出码：`0` 成功；`2` 校验错误；`3` 需要裁判但不可用。

**参考续写的配对规则（L5 成对比较）**：隐藏参考 manifest 每条必须带
`seed_id` + `reference_file`，成对比较**只按 `seed_id` 取参考**，与提交包 / manifest
的行序和 k 排列无关；某个 seed 缺参考时，该 seed 的样本记为 unmatched 并跳过（报告
`L5_judge.reference_pairing` 与 `meta.reference` 给出 `n_matched / n_unmatched /
unmatched_seed_ids`），**不会**用其他 seed 的参考补位。用 `--reference-corpus`
（无 seed 信息的背景语料）只能做 L2 分布对比；若传入无 seed 信息的参考列表，报告会
明确标为 `unpaired`（非严格配对），不得当作配对评估结果解读。

## 模块

```
chopinote_bench/
├── version.py        # BENCHMARK_VERSION / METRICS_VERSION / REPORT_SCHEMA_VERSION + 协议常量
├── seeds.py          # manifest 校验、确定性分层抽样、快照哈希（纯 Python）
├── protocol.py       # 提交包校验与构造（纯 Python）
├── report.py         # mean/std、bootstrap CI、失败率、分层聚合、多维 Markdown
├── ir.py             # bench 自有乐谱 IR（Score/Measure/Note）+ MusicXML 解析
├── theory_rules.py   # bench 自有乐理规则（平行五度/八度、声部交叉/间距、导音）
├── metrics/beatgrid.py       # 拍网格（拍号推导）
├── metrics/chords.py         # 和弦识别 + 和声稳定性
├── metrics/tonality.py       # K-S 调性 + 调内音 + 转调 + 短窗熵
├── metrics/motif_metrics.py  # 动机多样性 + 跨样本 JS
├── metrics/transitions.py    # 12×12 音级/时值转移矩阵
├── metrics/fmd.py            # 可选 FMD（可插拔 embedding）
├── judge/debate.py           # 多角色/辩论式裁判
├── score.py          # 乐谱读取（包装 ir，统一异常 → ScoreParseError）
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
6. **自包含** —— bench 不 import 本仓库其他包，不读仓库内数据路径；CI 有守卫测试
   强制（`tests/test_bench_selfcontained.py`）。主体的 parser/规则改动**不会**改变
   bench 的分数
7. **与 ABC 引擎 C 层分离** —— C 层的 `total_score`（加权单曲评分）和 token 层指标
   **绝不进 bench**：bench 只做客观计数/统计（如 per_100_bars、JS、AUC）。两者可以
   共享乐理原语，但 bench 自己维护一份冻结实现

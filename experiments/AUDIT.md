# 实验系统审查报告（v0.4.5 / `chopinote/connection-test`）

审查范围：`experiments/`、`scripts/train/run_curriculum_training.py`、
`scripts/train/batch_evaluate.py`、`chopinote_model/train.py`、
`chopinote_model/config.py`、`chopinote_bench/`、相关测试。
审查方式：只读代码走查 + 最小复现（不训练、不写实验产物）。

结论：**现有 `experiments/` 只是「声明 + 记录模板」，不是可执行的实验系统。**
`run.py` 不启动任何训练/评测，命令组装本身也缺必填参数，多 seed 与输出隔离
均未实现。按 P0 / P1 / P2 列出问题与证据。

---

## P0（阻断：当前系统无法产出任何可信实验证据）

### P0-1 `run.py` 只写 pending record，不执行训练或评测

`experiments/tools/run.py:186-199`：`main()` 构造命令、打印、写一条
`status=pending` 的 Markdown record 后 `return 0`。没有任何 `subprocess` 调用、
退出码检查或产物校验。`README.md` 也明确写着「本工具只负责组装命令与落记录」。
`--dry-run` 与真实运行的唯一区别是 record 里写 `dry-run` 还是 `pending`。
**「实验成功」这一状态在当前系统中不存在。**

### P0-2 组装出的命令本身跑不起来

- 训练档：`build_command()`（`run.py:86-93`）只传 `--model-scale` /
  `--config-override` / `--train-override` / `--seed`。而
  `run_curriculum_training.py:89-94` 把 `--midi-train-list`、
  `--musicxml-train-list` 声明为 `required=True` → argparse 直接退出（exit 2）。
- `--use-lmdb` / `--lmdb-path` 也从未传入；不传时 fig / cadence 侧信道恒为 0
  （训练器会在 strict 模式下直接抛 `RuntimeError`，见 `train.py:119-163`）。
- infer 档：`run.py:76-84` 从未传 `--checkpoint`，而
  `batch_evaluate.py:334` 将其声明为 `required=True` → 同样 argparse 退出。
  `experiments/README.md:20-21` 承认需要手动补。

### P0-3 实验之间没有任何输出隔离

`run.py` 不传 `--output-dir` / `--log-dir` / `--reward-log`：

| 产物 | 实际落点 | 后果 |
|---|---|---|
| checkpoint | `./checkpoints`（`run_curriculum_training.py:133`） | 所有实验共用 |
| TensorBoard | `./logs`（`:138`） | 所有实验共用 |
| 生成乐谱 / eval_summary | `<ckpt_dir>/eval_output`（`batch_evaluate.py:504-508`） | 同名 `eval_summary.json` 互相覆盖 |
| reward_log | `/root/autodl-tmp/chopinote/rewards`（`batch_evaluate.py:511-515`） | 非 AutoDL 机器不可写；所有实验混在一起 |

生成文件名还带 `int(time.time())`（`batch_evaluate.py:181-184`），同一配置两次运行
产出不可复现的文件名。

### P0-4 多 seed 没有真正执行

`run.py:181-184`：`seed = args.seed`，省略时 `seed = seeds[0]`。整个工具从不遍历
`repeat_seeds`。所以 `arch.yaml` / `abc.yaml` 声明的 `repeat_seeds: [42, 7]`
永远只跑第一个。`schema.py` 也没有强制 `repeat_seeds` 至少 2 个（`SCHEMA.md`
写了「至少 2 个」但代码未校验）。

### P0-5 失败 / 中断 / 缺失无法被记录和识别

- record 状态只有 `done` / `failed` / `pending` / `dry-run` 四种字面量，
  没有任何代码会写入 `failed` 或 `done`。
- `summarize.py:44` 用 `- 状态: (\S+)` 解析，实际只捕获到图标（`⏸` / `✅`），
  真实状态文本丢失；`parse_record` 返回的 `status` 是图标。
- 没有退出码、checkpoint 存在性、评测产物存在性检查，失败实验会以「无指标」
  的 pending record 静默留在目录里，无法与「还没跑」区分。
- `interrupted` / `cancelled` / `running` 状态完全不存在。

---

## P1（正确性 / 可复现性）

### P1-1 baseline 的 `gen` 覆盖从未进入命令

`run.py:72-74`：`gen_override` 只来自 `trial.gen`；`baseline.get('gen', {})` 从未合并。
`abc.yaml` 的 baseline 声明 `temperature: 1.0 / top_k: 20 / max_bars: 48 /
max_retries: 2 / form: free`，但实际命令不含任何 `--gen-override`，
`batch_evaluate.py` 回落到默认值（`temperatures='0.9,1.0,1.1'`、`samples_per_seed=2`）。
**声明的 baseline 与实际执行不一致**；trial 的 `gen` 也只是部分字段（不含
`temperature` 之外的合并），所以「温度扫描」组的对照基线是错的。

### P1-2 训练指标只有 TensorBoard，且缺项

`train.py:1197-1217` 只写：`train/loss`、`train/lr`、`train/grad_norm`、
`train/sec_loss`、`train/ssf_loss`、`train/mtp_loss`、`train/cadence_contra_loss`、
`val/loss`、`val/acc/*`。问题：

- `sec_loss_val` 把「section 类型 CE」与「key 分类 CE」加在一起（`train.py:1068,1084`），
  无法区分两者。
- token CE（`_compute_weighted_loss` 的结果）没有单独记录；Z-loss、MTP 与主 loss
  混在 `loss` 里。
- `if sec_loss_val > 0:` / `if ssf_loss_val > 0:`（`:1200-1207`）会把真实的 0 值
  丢掉；未启用的模块则不写任何东西，**无法区分「未启用」与「值为 0」**。
- 没有 throughput、GPU 显存（allocated / reserved）、step time。
- 没有机器可读的 JSONL；TensorBoard 是唯一来源，进程崩溃时窗口内指标丢失。
- `train/grad_norm` 每步写一次（`:1178`）又在日志窗口再写一次（`:1199`），重复。

### P1-3 环境与配置指纹不完整

`run.py:31-54` 的 `git_fingerprint` / `runtime_fingerprint` 只有 commit / dirty /
branch + python / torch / music21 / numpy。缺少：GPU 型号、CUDA 版本、实际生效的
`ModelConfig` 与 `TrainingConfig`、数据集 manifest hash、tokenizer 指纹、
benchmark / metrics 版本、seed 快照 hash。`manifest.json` / `environment.json` /
`status.json` 都不存在。checkpoint 里保存了 model config 与 tokenizer 元数据
（`train.py:486-496`），但没有训练配置、没有 experiment_id。

### P1-4 没有自动 Benchmark

`chopinote_bench` 有完整 CLI（`python -m chopinote_bench evaluate --submission
--snapshot --out`，写 `report.json` / `report.md`），但没有任何代码调用它；
`batch_evaluate` 产出的 `.musicxml` 也没有转换成 benchmark 提交包。
`benchmarks/seeds/v1.1/` 只有 README，**没有 seed 资产**，所以当前仓库无法对真实
benchmark 快照运行评测。实验系统里不存在「benchmark 报告」这一产物。

### P1-5 生成结果无法追溯到实验

`batch_evaluate` 的 `eval_summary.json` 只有 `seed / temperature / musicxml / bars /
tokens / score / elapsed / error`：没有 sample index、checkpoint 标识、生成配置、
generation seed、novelty / diversity。输出文件名带时间戳（不可复现）。
`run_batch_evaluation` 的 `EvalResult` 也没有 sample index。

### P1-6 中断恢复不完整

checkpoint 保存了 model / optimizer / scheduler / EMA / RNG（`train.py:466-497`），
`load_checkpoint` 也恢复了它们，但：

- `_train_multiphase`（`train.py:774-824`）不跳过已完成的 phase；
- `_run_training_loop` 的 `local_step` 永远从 0 开始，`resume_offset` 只用于日志显示
  （`:911-912`）→ 从 step 100 恢复会再训练 `total_steps` 步，**预算翻倍**；
- checkpoint 不记录 phase 进度，也没有实验级状态（`running` / `interrupted`）。

### P1-7 训练异常会「假装继续」

- NaN 梯度分支（`train.py:1148-1153`）：`continue` 时 `local_step` 不增加，若持续
  NaN，DataLoader 耗尽后 `local_step != 0` 不触发空 loader 检查（`:1263`），
  外层 `while local_step < total_steps` 无限循环，不报错、不退出。
- `_run_eval_generation`（`:1784-1785`）捕获所有异常只 `logger.error`；
  `_check_dpo_trigger` 等同样吞异常。训练结束仍会 `save_checkpoint` 并返回 0。
- 没有「训练完成」的显式产物/退出码约定给上层 runner。

### P1-8 suite schema 与真实字段不一致

- `BEHAVIOR_FLAGS` 含 `use_sequence_packing`，但它是 `TrainingConfig` 字段；
  `SCHEMA.md:61-63` 声称写到 `model:` 会被 schema 拒绝，实际
  `_check_keys` 会放行 → 命令带上 `--config-override '{"use_sequence_packing":true}'`
  → `run_curriculum_training.py:221-223` 报「未知 ModelConfig 字段」退出。
- `use_cadence_contrastive`、`use_harmony_color` 未收录（README 也提到）。
- `repeat_seeds` 至少 2 个未校验；`gen` 没有 `samples_per_seed` 字段，温度扫描的
  样本数只能吃 CLI 默认值。
- `total_steps` 写在 `train:` 下只进 `TrainingConfig.total_steps`，而多阶段模式读的
  是 `PhaseConfig.total_steps`（`--phase1-steps` / `--phase2-steps`，默认
  250000 / 100000）→ **suite 声明的 20000 步预算实际不生效**。
- `build_command` 合并顺序错误：`model_override.update(trial.model)` 之后又
  `update(baseline.get('model', {}))`（`run.py:69-73`）→ baseline 覆盖 trial。

### P1-9 `summarize.py` 的统计不成立

- 状态正则错误（见 P0-5）；`failed` / `pending` 记录与真实数值混在同一张表。
- Δ 用 baseline 的均值而不是同 seed 配对；「波动范围」是 min/max，不是置信区间，
  也不是显著性检验。
- 无 bootstrap CI、无效应量、无多重比较校正；无 sample count。
- 以 record 为单位（一个 seed 一行）但 record 里的指标本身可能是多个生成样本的
  平均，无法区分「训练重复」与「同模型多次采样」。
- 无法区分 `unavailable` / `missing` / `failed` / 真实数值。

### P1-10 `experiments/` 没有任何测试

`tests/` 下没有引用 `experiments/tools` 或 `experiments/suites` 的测试。
schema 校验、命令组装、统计逻辑都没有回归保护。

---

## P2（工程质量 / 成本）

- **P2-1 checkpoint 双写**：`save_checkpoint` 每次都把 `step_*.pt` 复制到
  `backups/`（`train.py:501-506`），磁盘翻倍；保留数量硬编码为 2
  （`:513`, `:549`），不可配置、无法保留全部中间 checkpoint。
- **P2-2 TensorBoard 目录无隔离**：`SummaryWriter(log_dir=train_config.log_dir)`
  每次新建 events 文件，但目录默认 `./logs` 被所有实验共用。
- **P2-3 record 覆盖**：`records/<suite>/<id>__seed<N>.md` 重跑即覆盖，没有历史。
- **P2-4 AutoDL 路径残留**：`config.py:307,316` 默认
  `/root/autodl-tmp/chopinote/rewards`、`.../checkpoints`；`launch_control.py:58-59`
  默认 `data_dir` / `checkpoint_dir` 同为 AutoDL 路径。
- **P2-5 生成默认值不可控**：`batch_evaluate` 默认 3 个温度 × 2 样本，suite 无法
  声明 `samples_per_seed`；`--temperatures` 与 `gen.temperature` 语义重叠。
- **P2-6 文档与实现脱节**：`experiments/README.md` 说 infer 档「需手动补
  --checkpoint」，`SCHEMA.md` 的 record 格式示例含不存在的「侧信道参数量占比」计算来源
  与「状态: ⏸ pending」的解析假设。
- **P2-7 无 `manifest.json` / `status.json` / `environment.json`**，无法机器读取
  实验元数据；`records/*.md` 是唯一产物且当前为空。

---

## 审查问题逐项回答

| 问题 | 结论 |
|---|---|
| 1. `run.py` 是否真正执行训练 | **否**，只写 pending record（P0-1） |
| 2. 训练器是否完整保存训练状态 | 权重 / optimizer / scheduler / EMA / RNG 有；缺 phase 进度、训练配置、experiment_id（P1-3、P1-6） |
| 3. TensorBoard 是否含所有重要 Loss | 缺独立 token CE、key loss、Z-loss、validation 分项；无吞吐 / 显存 / 步时；0 值与未启用不可区分（P1-2） |
| 4. 是否保存 Git SHA / 配置 / 种子 | 仅 commit / dirty / branch 与 python / torch；无生效配置、GPU、CUDA、数据 hash、tokenizer 指纹（P1-3） |
| 5. Benchmark 能否自动运行并保存报告 | 否，无调用、无 seed 资产、无报告归档（P1-4） |
| 6. infer 档是否正确传入 Checkpoint | 否，从未传 `--checkpoint`（P0-2） |
| 7. 多随机种子是否真正执行 | 否，只取 `seeds[0]`（P0-4） |
| 8. 中断后能否恢复实验状态 | 权重可恢复，但步数不续、phase 不跳过、无实验状态（P1-6） |
| 9. 多个实验是否互相覆盖 | 会：checkpoint / 日志 / eval 输出 / reward 全部共享（P0-3） |
| 10. `summarize.py` 能否识别缺失 / 失败 / 未完成 | 否：状态正则只拿到图标，failed 与 pending 无区分，统计方法不成立（P0-5、P1-9） |

---

## 修复状态（本轮改造后）

| 编号 | 问题 | 状态 | 修复位置 |
|---|---|---|---|
| P0-1 | `run.py` 只写 pending 记录、不执行 | 已修 | `experiments/tools/run.py`（subprocess + 退出码 + 状态机） |
| P0-2 | 组装命令缺必需参数（训练缺 data/lmdb 参数，infer 缺 `--checkpoint`） | 已修 | `experiments/tools/experiment_config.py` |
| P0-3 | 无输出隔离（checkpoints/logs/eval/reward 共享默认路径） | 已修 | 每个 run 独立目录；`--output-dir`/`--log-dir`/`--metrics-jsonl-path`/`dpo_reward_dir` 全隔离 |
| P0-4 | 多 seed 只跑 `seeds[0]` | 已修 | 默认按 `repeat_seeds` 串行，每 seed 独立实验目录 |
| P0-5 | 失败/中断/缺失无法记录，`summarize` 只认图标 | 已修 | `status.json` 状态机（原子写 + history）；`summarize.py` 读 status.json |
| P1-1 | baseline `gen` 未合并进命令 | 已修 | `experiment_config._merge_gen` |
| P1-2 | TB-only 指标缺失；`>0` 隐藏 0/unavailable；grad_norm 重复 | 已修 | `chopinote_model/metrics_log.py` + `train.py` 写 JSONL；未启用模块记 `not_applicable` |
| P1-3 | 指纹不完整 | 已修 | `archive.py`（git/python/torch/CUDA/GPU/数据集哈希/tokenizer/bench 版本/seed 快照） |
| P1-4 | 无自动 Benchmark | 已修 | `benchmark_runner.py`（synthetic/snapshot 模式；缺资产记 unavailable/failed） |
| P1-5 | 生成结果不可追溯 | 已修 | `EvalResult`/`eval_summary.json` 增 `seed_name/sample_index/gen_config`；`eval_metrics.jsonl` 记录 checkpoint/seed/温度/样本号 |
| P1-6 | resume 不完整（重跑 phase、预算翻倍） | 已修 | checkpoint 记录 `phase_name/phase_local_step/completed_phases`；resume 跳过已完成 phase、从断点继续 |
| P1-7 | NaN 梯度 `continue` 可能死循环；`_run_eval_generation` 吞异常 | 部分修复 | 连续 20 次 NaN 梯度改为 `RuntimeError`（失败退出）；评估异常仍记录但不阻断训练（见风险） |
| P1-8 | schema 字段分类错误/缺字段/`total_steps` 无效 | 已修 | `schema.py` + `experiment_config._resolve_budget`（`phase_mode`/`phase1_steps`/`phase2_steps`） |
| P1-9 | summarize 统计不成立 | 已修 | bootstrap CI / Hedges' g / 置换检验 + Holm / exploratory 标记 |
| P1-10 | 无 experiments 测试 | 已修 | `tests/test_experiments_archive.py`、`tests/test_experiments_run.py` |
| P2 | checkpoint 保留数硬编码、记录覆盖、AutoDL 路径、无 manifest/status | 已修 | `--keep-checkpoints`（-1=全留，best/final 始终保留）；record 按 experiment_id 命名；`final.pt`；manifest/status/environment |

---

## v0.4.6 专项修复记录（Research Integrity & Cross-Module Consistency）

v0.4.6 修复了以下研究诚信与跨模块一致性问题（详见各源文件注释与
`tests/test_v046_*.py`）：

| # | 问题 | 修复 |
|---|---|---|
| 1 | `single_phase` 未声明 `phase_mode: single`，继承 curriculum 默认值被拆成两阶段（20000 步 → 两阶段，策略与预算同时变化） | `loss.yaml` 显式 `phase_mode: single` + `total_steps: 20000`；`mock_train` 正确命名 phase；trainer 记录实际执行 phase/步数；`run.py` 从 JSONL 推导并与声明比对 |
| 2 | 旧 checkpoint 无 tokenizer 元数据时同形状静默按行加载 | `checkpoint.py` 新增语义分级（new/old/legacy/inconsistent）与 `migrate_tokenizer_state`；legacy 默认拒绝加载，显式 opt-in 才按行兼容（形状不同仍拒绝） |
| 3 | fig/cadence 覆盖率只检查 `valid_indices[:8]` | `dataset.py` 新增 `validate_condition_coverage` / `validate_dataset_splits`（全量 strict 扫描 + 可复现分层抽样）；`train.py` 启动前强制校验 |
| 4 | L1 `has_notes` 只看 `n_notes>0` | 新增 `note_density` / `valid_bar_ratio` / `empty_span` 判据，区分硬失败与软警告，保留稀疏音乐通过 |
| 5 | L3 平行五/八度按相邻小节代表音比较，把持续/斜向/反向也当平行 | 改为事件级声部运动判定（`chopinote_bench/theory_rules.py` 与 `chopinote_abc/constraints.py`、`scoring.py` 同源）；`METRICS_VERSION` 5→6 |
| 6 | bootstrap CI / 置换检验假设独立，但 baseline/trial 共享 repeat seeds | `summarize.py` 按 seed 配对（paired bootstrap / sign-flip），记录每 seed delta、效应量、样本量与局限；非配对时明确标注 |
| 7 | 证据注册表只检查文件存在，空 JSON/任意 XML 也算有效证据 | `evidence.py` 严格证据链校验：manifest 完整性、报告归属/版本/快照、MusicXML 内容、metric 来源、路径 containment、SHA-256 |
| 8 | 数据集指纹只哈希路径/目录元数据 | `archive.py` 内容哈希：split 列表 sha256、LMDB 逻辑条目 sha256、外部数据引用、三类版本号分开记录 |
| 9 | 论文图表混用不同 y 轴指标 | `paper_figures.py` 每图单一指标、单一单位，记录 excluded_runs / missing_data / formal_research |
| 10 | run 状态只有 completed/failed，训练成功+eval 失败仍记 completed | 新增 `completed_with_warnings` / `incomplete`；阶段级原因保留；`--accept-partial` 显式接受部分结果 |
| 11 | 无运行模式区分，synthetic benchmark 可被当作正式研究 | `run_mode`（development/smoke/research）写入 schema、manifest 与校验；research 强制真实快照 + 参考语料 |
| 12 | `run.py` 用 `torch.load(weights_only=False)` 读 checkpoint | 统一走 `chopinote_model.checkpoint.load_checkpoint`（weights_only=True），不可信 pickle 默认拒绝，显式 env 才兼容 |

### 指标定义变更与历史结果

- **L1 合法性**（`METRICS_VERSION` 5 → 6）：新增 `note_density`、`valid_bar_ratio`、
  `empty_span` 判据；`has_notes` 语义收紧为「存在音符」。同一份谱面的 L1 结果
  可能从 pass 变为 fail（例如大量空小节）。
- **L3 平行五/八度**（`METRICS_VERSION` 5 → 6）：改为事件级声部运动判定；
  旧实现把静态持续、斜向、反向音程保持都误记为平行，属于错误的指标定义。
  旧的计算结果（`metrics_version="5"`）在新口径下不可直接比较。
- 历史报告（`experiments/runs/infer_demo*` 等，`metrics_version="5"`）**保留不改**；
  若需与 `metrics_version="6"` 结果比较，需对同一 checkpoint 重新跑 benchmark
  （无需重新训练模型）。所有新 run 的 manifest 会记录 `metrics_version="6"`。

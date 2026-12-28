# 消融试验板块

系统化评估各组件对生成质量的贡献。`run.py` **真实执行**训练/评测并归档到
独立实验目录，`summarize.py` 做统计对比，`paper_figures.py` 从真实 JSON
出图，`evidence.py` 校验论文证据注册表。

> 历史：v0.4.5 之前的 `run.py` 只打印命令并写 pending 记录（见
> [`AUDIT.md`](AUDIT.md)）。现在每步都会真正启动子进程、检查退出码与
> checkpoint，失败/中断如实记录，绝不算作成功。

## 快速开始

```bash
# 1) 只解析配置、打印命令、写 manifest 草稿（不执行）
python experiments/tools/run.py experiments/suites/arch.yaml --trial no_ssf --dry-run

# 2) 真实执行（默认跑 baseline.repeat_seeds 全部 seed，串行）
python experiments/tools/run.py experiments/suites/arch.yaml --trial no_ssf

# 3) infer 档需要 checkpoint（suite 里配或命令行给）
python experiments/tools/run.py experiments/suites/abc.yaml --trial abc_no_retry \
    --checkpoint checkpoints_cpu/best.pt

# 4) 中断后恢复 / 复用配置重跑
python experiments/tools/run.py --resume experiments/runs/<experiment_id>
python experiments/tools/run.py --rerun  experiments/runs/<experiment_id>

# 5) 汇总统计（markdown / csv / json）
python experiments/tools/summarize.py
python experiments/tools/summarize.py --suite arch --csv --out /tmp/arch.csv
python experiments/tools/summarize.py --json --out /tmp/stats.json

# 6) 论文图表（真实数据；无数据标 unavailable，不虚构）
python experiments/tools/paper_figures.py --out experiments/papers/first_paper/figures

# 7) 证据注册表校验
python experiments/tools/evidence.py validate
```

## 目录

```
experiments/
├── AUDIT.md               改造前问题审查（P0/P1/P2）
├── README.md              本文件
├── SCHEMA.md              YAML 字段规范
├── suites/                试验声明（提交）
├── tools/
│   ├── schema.py          YAML 校验（拒绝未知字段）
│   ├── archive.py         实验 ID / 目录 / 状态机 / 环境与清单指纹
│   ├── experiment_config.py  配置解析（生效值）+ 命令组装
│   ├── run.py             真实执行 + 归档（入口）
│   ├── benchmark_runner.py  接入 Chopinote Bench 并保存原始报告
│   ├── summarize.py       统计汇总（bootstrap CI / 效应量 / Holm）
│   ├── paper_figures.py   论文图表（PDF/SVG/PNG/CSV）
│   ├── evidence.py        证据注册表校验
│   └── mock_{train,eval}.py  纯 Python mock 入口（CI / 无 GPU 验证链路）
├── records/<suite>/<experiment_id>.md   每实验一份记录（不覆盖历史）
├── runs/<experiment_id>/  独立实验目录（.gitignore）
├── demo/                  CPU 端到端演示（yaml + 统计 + 图表产物）
├── papers/first_paper/    论文工程模板 + evidence/registry.json
└── results/               历史产物目录（.gitignore）
```

## 实验目录结构（`runs/<experiment_id>/`）

```
runs/<suite>__<trial>__seed<N>__<UTC时间戳>/
├── config.json              解析后的配置（含每层来源）
├── manifest.json            实验清单（必填字段见下）
├── status.json              状态机（每次迁移原子写盘 + history）
├── environment.json         运行时环境指纹
├── effective_config.json    子进程回写的实际生效配置
├── train_metrics.jsonl      训练指标（Trainer 直接写；主来源）
├── eval_metrics.jsonl       生成评估逐样本指标
├── stdout.log               子进程 stdout+stderr 实时落盘
├── benchmark_report.json    Benchmark 原始报告（完成后才有）
├── benchmark_report.md
├── benchmark_status.json    Benchmark 状态（completed/failed/unavailable/skipped）
├── checkpoints/             best.pt / final.pt / step_*.pt / backups/ / logs/
├── generated_scores/        MusicXML + .tokens + eval_summary.json + reward_log
├── analysis/                analysis.json（voice independence / theory）
└── benchmark/               seeds/ snapshot.json generated/ submission/ report/
```

`manifest.json` 必含：`experiment_id, suite, trial, model_scale,
random_seed, repeat_seeds, git{commit,short,branch,dirty}, model_config,
training_config, dataset_manifest_hash, tokenizer_fingerprint,
benchmark_version, metrics_version, seed_snapshot_hash, start_time,
end_time, gpu_model, cuda_version, pytorch_version, python_version`。
其中 config 字段是**实际生效值**（`ModelConfig`/`TrainingConfig` 默认值 +
档位规模 + baseline + trial 合并，子进程回写 `effective_config.json` 覆盖），
不是仅 CLI 参数。

`status.json` 支持 `created / pending / running / completed / failed /
interrupted / cancelled / completed_with_warnings / incomplete`（v0.4.6）。
失败训练绝不会记成 completed；退出 0 但没产出 checkpoint 记为 `incomplete`；
训练成功但 eval/analysis/benchmark 次要阶段失败记为 `completed_with_warnings`
（默认退出码 1，`--accept-partial` 才接受为 0，状态不伪装）；每个阶段的
`status / reason / exit_code` 保留在 `status.json["stages"]`。

## 三档成本（+ cpu-tiny）

| 档 | 规模 | 入口 | 用途 |
|---|---|---|---|
| `infer` | 固定 checkpoint，只改生成侧 | `batch_evaluate.py` | ABC 层主档（分钟级/组） |
| `cpu-tiny` | 64d/2L（~0.15M 参数） | `run_curriculum_training.py` | CPU 端到端链路验证，不做质量结论 |
| `proxy-s` | 256d/4L（3.9M 参数） | `run_curriculum_training.py` | 全部 51 组筛选（abc 16 / arch 18 / data 6 / loss 11） |
| `proxy-l` | 512d/6L（19.5M 参数） | 同上 | 只复核有差异的 5-8 组 |
| `full` | 1.21B 完整训练 | 同上 | 少数候选 |

### 为什么需要双档代理

侧信道（SSF / 段落 / 织体 / 终止式 / 功能场 / DurSat / 声部）都是
`nn.Embedding(vocab, d_model)`，参数量随 `d_model` 线性缩放：

| 档 | d_model | backbone | 侧信道 | 占比 |
|---|---|---|---|---|
| proxy-s | 256 | 3.4M | 52.0K | **1.49%** |
| proxy-l | 512 | 19.5M | 103.9K | **0.53%** |
| full | 2048 | 1210.5M | 415.7K | **0.034%** |

代理模型把侧信道权重占比放大 44x（proxy-s）到 16x（proxy-l），所以**消融幅度
相对全量有失真**。`proxy-s` 只用来筛选「哪些组件有影响」，幅度需 `proxy-l` 复核。
record 里会标注该占比。

## 架构 flag 必须重训

`ModelConfig` 的 `use_*` flag 中，`schema.py` 收录 16 个架构 flag + 3 个行为
flag（`use_cadence_contrastive` / `use_harmony_color` 已归入架构 flag；行为
flag 里的 `use_sequence_packing` 实际是 TrainingConfig 字段，见下）。架构 flag
控制 `nn.Module` 创建（`ssf_proj`、`fig_embedding`、`section_embedding` 等）。
关掉任一个，`state_dict` 少对应键，而 checkpoint 加载对 shape 不匹配的键是
**静默跳过**——所以：

- 架构消融**不能**用 `infer` 档（会静默失效）
- `schema.py` 会拒绝 `tier: infer` + 关闭架构 flag 的组合

纯行为 flag（`use_ssf_reconstruction`、`use_voice_weighted_loss`、
`use_circular_ssf_loss`）不创建参数，可用旧 checkpoint。

注意 `use_sequence_packing` 是 `TrainingConfig` 字段（不是 ModelConfig flag），
在 suite 里应归 `train:` 而不是 `model:`；`run_curriculum_training.py` 会拒绝把它当
model override。

## 多 seed 与统计

`baseline.repeat_seeds` 至少 2 个不同 seed。`run.py` 默认**逐个 seed 串行**
执行，每个 seed 一个独立实验目录（不同 checkpoint/logs/generated_scores），
互不覆盖；`--seed N` 只跑单个。

`summarize.py` 的统计口径（写进输出 JSON 的 `statistics`）：

- 统计单元 = **一次独立运行（一个 seed 一个 run）**；同一次运行里的多个
  生成样本先取均值，不把样本当独立统计样本。
- 均值、样本标准差（ddof=1）、相对 baseline 的 Δ、bootstrap 95% CI
  （5000 次，固定 seed=20261225）、Hedges' g、双侧置换检验 p 值 +
  Holm-Bonferroni 校正（同一指标跨 trial）。
- **失败/中断的 run 不计入均值，绝不当 0 分**；缺失指标单独计数。
- 样本量不足（n<2）标 `exploratory=true`，`significance_claim=none`，
  只给方向，不宣称统计显著。
- **配对统计（v0.4.6）**：baseline 与 trial 共享 repeat_seeds 时按 seed 配对
  （`analysis_mode='paired'`），delta 为配对均值差，CI 为 paired bootstrap，
  p 值为配对 sign-flip 置换检验；seed 集合不相交时退回非配对分析并明文标注
  `analysis_mode='unpaired'`。输出每个 seed 的 baseline/trial/delta、效应量
  （Hedges' g / Cohen's dz）、`low_power`（n<5）、`statistical_limitations`。
- 重复 seed（同一 seed 多个有效 run）会从配对中剔除并记录；缺失 seed 只在
  交集上计算；失败/非 completed 记 `n_failed`，不当 0。
- `formal_research` 仅在全部 run 为 `run_mode=research` 且无 partial run 时为
  True；否则报告给出「不能作为论文正式证据」警告。
- `--accept-partial` 显式接受 `completed_with_warnings` 的 run（`includes_partial`）。

## Benchmark 接入

训练完成后 `run.py` 自动接 Chopinote Bench（v0.4.6 指标版本 `METRICS_VERSION="6"`，
L1 新增 note_density / valid_bar_ratio / empty_span 判据，L3 平行五/八度改为
事件级声部运动判定；历史 `metrics_version="5"` 的报告与新版本不可直接比较，
需要跨版本比较时应以新版本对同一 checkpoint 重新评测）：

- `benchmark_mode: synthetic`：用规则合成 seed 库 + 快照（无公开资产时可用）
- `benchmark_mode: snapshot`：用 `benchmark_snapshot` 指向的已有快照
- `benchmark_mode: 'off'` 或 `--no-benchmark`：跳过
- 缺资产（快照缺失/合成失败/生成失败）→ `benchmark_status.json` 记
  `unavailable` / `failed` + 原因，**不生成虚构报告**；此时 overall status
  为 `completed_with_warnings`（research 模式下为 `incomplete`）。

## 运行模式与数据指纹（v0.4.6）

`data.run_mode` ∈ `development`（默认）/ `smoke` / `research`：
- development/smoke 可用 synthetic benchmark 与少量 seed，但 manifest 标
  `formal_research=false`，**不能作为论文证据**；
- research 拒绝 synthetic benchmark、必须指定参考语料
  （`benchmark_reference_manifest` / `benchmark_reference_corpus`），执行前
  检查 snapshot 真实可用；缺任一条件 → 退出码 2，不创建 run 目录。

`dataset_fingerprint` 不再只看目录元数据（v0.4.6）：
- split 列表按内容 sha256；列表引用仓库外数据时记录其 sha256/size；
- LMDB 按**逻辑条目内容**哈希（`lmdb_entries_sha256`）；lmdb 不可用时退化
  为 stat 并标 `authoritative=False`；
- `dataset_version`（LMDB VERSION）/ `preprocessing_version`（tokens_v0.3.4 +
  tokenizer 指纹）/ `schema_version` 分开记录。

生成的续写乐谱按 bench 协议切成 32 小节（`SEED_BARS` 之后），带调号/拍号，
再构造提交包评测。

## 训练指标 JSONL

`Trainer` 在 `--metrics-jsonl-path` 写 JSONL（TensorBoard 仍保留，但不再是
唯一来源）。每条记录含 `experiment_id, global_step, phase, timestamp,
record_type, metrics`。指标：`train_loss, token_loss, validation_loss,
section_loss, key_loss, ssf_reconstruction_loss, mtp_loss,
cadence_contrastive_loss, z_loss, learning_rate, grad_norm,
throughput_tokens_per_sec, gpu_memory_allocated_mb, gpu_memory_reserved_mb,
step_time_sec, effective_batch_size`。

**未启用的模块记为 `not_applicable`（启用但本次无值记 `unavailable`），
绝不写 0 冒充有效指标。**

## 可复现性

- `--seed` 固定（训练/评测都设）；`repeat_seeds` 是真实执行的 seed 矩阵
- 每个 run 记录 git commit/branch/dirty、python/torch/CUDA/GPU、数据集清单
  哈希、tokenizer 指纹、benchmark/metrics 版本、seed 快照哈希
- 生成样本的 `eval_metrics.jsonl` 记录 `checkpoint, seed_id, sample_index,
  temperature, gen_config, musicxml, tokens_path`
- checkpoint 保留策略：`--keep-checkpoints N`（`-1` = 全部保留；`best.pt` /
  `final.pt` 始终保留）
- 中断后 `--resume` 从最近 checkpoint 续训，checkpoint 里记录 phase 进度
  （已完成 phase 跳过，当前 phase 从断点继续，预算不翻倍）
- v0.4.6：checkpoint 还记录**实际执行**的 `executed_phases` /
  `phase_steps_executed` / `phase_steps_this_run`；`run.py` 从
  `train_metrics.jsonl` 推导实际执行 phase 并与 `effective_config.json` 的
  声明比对，不一致写入 `train_phase_mismatch`
- v0.4.6：`verify_checkpoint` 走安全加载（`weights_only=True`）；含未信任
  pickle 对象的 checkpoint 默认拒绝，仅在确认来源可信时显式设置
  `CHOPINOTE_ALLOW_INSECURE_CHECKPOINT=1`
- v0.4.6：词表语义 —— checkpoint 记录 tokenizer 词表映射与指纹；加载时
  按 token 名迁移 `token_embedding` / `lm_head`（tied）/ `mtp_heads`；
  legacy（无映射）默认拒绝，显式 `CHOPINOTE_ALLOW_LEGACY_TOKENIZER_MISMATCH=1`
  或 `allow_legacy_tokenizer=True` 才按行兼容（形状不同一律拒绝）

## 端到端演示

`experiments/demo/` 下有两个可复现的演示：

- `cpu_tiny_demo.yaml`：cpu-tiny 真实训练 20 步 → 生成评测 → synthetic Benchmark →
  统计 → 图表（需要 torch/music21 + `data/processed/lmdb/chopinote_sample200.lmdb`）。
- `infer_demo.yaml`：固定 `checkpoints_cpu/best.pt` 的 infer 档 → 生成评测 →
  Benchmark（产出合法的 32 小节续写，L1 通过、L3/L4 可用）。

产物：`experiments/demo/{stats_summary.md,stats_summary.json,stats_summary.csv,figures/}`。

## 测试

```bash
python -m pytest tests/test_experiments_archive.py tests/test_experiments_run.py -q
```

纯 Python（无 torch/music21 依赖），用 `experiments/tools/mock_train.py` /
`mock_eval.py` 模拟训练/评测子进程，覆盖启动、成功、异常退出、中断、resume、
缺 checkpoint、benchmark 失败、多 seed、输出隔离、缺指标、统计、图表、
证据校验。测试通过 `--runs-dir` / `--records-dir` 指向临时目录，不污染仓库。

## 前置依赖（已全部落地）

- `run_curriculum_training.py`: `--config-override` / `--train-override` /
  `--model-scale` / `--seed` / `--phase-mode` / `--experiment-id` /
  `--metrics-jsonl-path` / `--keep-checkpoints` / `--effective-config-out`
- `batch_evaluate.py`: `--checkpoint`（必填）/ `--config-override` /
  `--gen-override` / `--seed` / `--experiment-id` / `--seed-id` /
  `--effective-config-out`
- `chopinote_model/train.py`: JSONL 指标、checkpoint 元数据（phase 进度 +
  training_config + experiment_id）、可配置保留策略
- `data/eval_seeds.txt`: 相对仓库根的路径
- `experiments/suites/*.yaml`: 现有 4 个 suite 通过 schema 校验

## 尚未做 / 风险

见最终交付报告第 12 节；当前已知：真实 LMDB 全量训练未在本机执行
（无 GPU），benchmark 公开 seed 资产缺失（`benchmarks/seeds/v1.1/` 只有
README），论文正文尚无 supported claim（注册表全部 not_tested）。

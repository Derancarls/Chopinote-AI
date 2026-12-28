# Suite YAML Schema

`experiments/suites/*.yaml` 的字段规范。由 `experiments/tools/schema.py` 校验，
**未知字段会被拒绝**——拼错的键如果被静默忽略，试验会跑成 baseline 而无人察觉。

## 顶层

| 字段 | 必填 | 说明 |
|---|---|---|
| `suite` | ✅ | suite 名，须与 `records/<suite>/` 目录名一致 |
| `baseline` | ✅ | 对照组配置 |
| `trials` | ✅ | 试验列表，不能为空 |
| `data` | | 数据/评测/benchmark 配置（见下），与 `baseline.data` 合并 |
| `checkpoint` | | infer 档固定 checkpoint 路径（也可写在 `baseline.checkpoint`） |
| `keep_checkpoints` | | `all` 或整数 N（step checkpoint 保留数；默认 2；`best.pt`/`final.pt` 始终保留） |
| `eval_after_train` | | 训练后是否自动跑生成评测（默认 true） |

## baseline

| 字段 | 必填 | 说明 |
|---|---|---|
| `tier` | ✅ | `infer` / `cpu-tiny` / `proxy-s` / `proxy-l` / `full` |
| `model` | | 覆盖 ModelConfig（叠加在档位默认规模之上） |
| `train` | | 覆盖 TrainingConfig |
| `gen` | | 覆盖生成侧参数（infer 档与训练后评测都读它） |
| `repeat_seeds` | ✅ | seed 列表。**至少 2 个不同整数**，用于量化随机波动 |
| `checkpoint` | | infer 档固定 checkpoint |
| `data` | | 同顶层 `data`，合并进顶层 data |

## trials[]

| 字段 | 必填 | 说明 |
|---|---|---|
| `id` | ✅ | 唯一标识；record 文件名为 `<experiment_id>.md` |
| `tier` | ✅ | 成本档 |
| `desc` | | 试验目的，会写进 record |
| `model` | | 覆盖 ModelConfig（仅 `ARCHITECTURE_FLAGS` + `BEHAVIOR_FLAGS`） |
| `train` | | 覆盖 TrainingConfig（仅 `TRAIN_FIELDS`） |
| `gen` | | 覆盖生成侧参数（仅 `GEN_FIELDS`） |
| `expect` | | 预期结果，写进 record 供对照 |
| `promote_to` | | 有差异时自动进复核队列的档位 |

### model 可用字段

**架构 flag**（控制 `nn.Module` 创建，关掉后旧 checkpoint 会静默跳过 → 必须重训）：

```
use_ssf  use_section_attention  use_voice_identity  use_voice_bias
use_voice_count  use_figuration  use_cadence  use_dur_sat
use_measure_in_section  use_func_section  use_func_bar  use_func_beat
use_qk_norm  use_head_scale
use_cadence_contrastive  use_harmony_color
```

**行为 flag**（不创建参数，旧 checkpoint 可加载）：

```
use_ssf_reconstruction  use_circular_ssf_loss
use_voice_weighted_loss
```

> `use_sequence_packing` 属于 `TrainingConfig`，只能写在 `train:` 下（见下），
> 写到 `model:` 会被 schema 拒绝。

### train 可用字段

```
total_steps  warmup_steps  lr  batch_size  grad_accum_steps
frame_weight  position_token_loss_weight  repetition_penalty
z_loss_weight  ema_beta  aux_head_lr_mult  attn_bias_lr_mult
gradient_checkpointing  use_sequence_packing  dropout_schedule
logging_steps  eval_steps  save_steps  max_eval_batches
strict_condition_sources
phase1_steps  phase2_steps  phase_mode
```

预算语义（`experiments/tools/experiment_config.py::_resolve_budget`）：

- `total_steps` 是**总 optimizer 步数**。
- `phase_mode: curriculum`（默认）：`phase1_steps` 默认 `total//2`，`phase2_steps`
  为剩余；`lr` / `warmup_steps` 两阶段共用（走 `--phase1-lr` 等 CLI，不进
  `--train-override`，因为多阶段读的是 `PhaseConfig`）。
- `phase_mode: single`：只有 finetune 一个阶段，`phase1_steps` 默认 `total`，
  `phase2_steps = 0`，不屏蔽表现力 token。
- `warmup_steps` 超过阶段步数时会被压到阶段步数的 1/10（避免 LR 永远到不了峰值）。

### gen 可用字段（infer 档与训练后评测）

```
temperature  top_k  max_bars  max_retries  form
use_contour_bias  use_motif_guidance  use_dramatic_curve
use_affect_bias  use_motif_transform  use_note_on_range
ssf_template  use_cadence_boost  use_theory_bans  use_range_bans
enable_a3  enable_c_feedback
samples_per_seed  temperatures
```

后 13 个对应阶段四接线的 ABC 模块，**默认全部 off**（`use_theory_bans` /
`use_range_bans` 默认 on，是 B1 硬约束）。`samples_per_seed` / `temperatures`
走 CLI；其余进 `--gen-override`。

## data（顶层或 baseline.data）

| 字段 | 默认 | 说明 |
|---|---|---|
| `midi_train_list` | sample200 train | Phase 1 数据列表 |
| `musicxml_train_list` | sample200 train | Phase 2 数据列表 |
| `val_list` | sample200 val | 验证集列表 |
| `eval_seed_list` | `data/eval_seeds.txt` | 生成评测 seed 列表 |
| `data_dir` | `data/processed` | 数据目录 |
| `use_lmdb` | `true` | 是否用 LMDB 侧信道 |
| `lmdb_path` | sample200 lmdb | LMDB 路径 |
| `eval_after_train` | `true` | 训练后是否自动生成评测 |
| `eval_enabled` / `eval_interval` / `eval_samples` / `eval_max_bars` / `eval_temperatures` | — | 训练内联评测（默认关） |
| `benchmark_mode` | `synthetic` | `off` / `snapshot` / `synthetic` |
| `benchmark_snapshot` | — | snapshot 模式的 seed 快照路径 |
| `benchmark_k` | `1` | 每 seed 生成样本数 |
| `benchmark_max_bars` | `32` | 续写小节数（bench 要求 32） |
| `benchmark_temperature` / `benchmark_top_k` | `1.0` / `20` | bench 生成参数 |
| `benchmark_synthetic_seeds` | `4` | synthetic 模式的 seed 数量 |
| `benchmark_seed` | `chopinote-exp` | synthetic 模式的合成种子 |
| `benchmark_use_judge` | `false` | 是否调 LLM 裁判（需 API key） |
| `benchmark_reference_manifest` / `benchmark_reference_corpus` | — | 参考续写（L2/L5） |
| `run_mode` | `development` | `development` / `smoke` / `research`（v0.4.6，见下） |

> YAML 1.1 会把裸 `off` 解析成 bool；schema 会把 `false` 归一化回 `'off'`，
> 写 `on`/`true` 会报错（请用 `synthetic`/`snapshot`）。

### run_mode（v0.4.6）

| 值 | 含义 | 约束 |
|---|---|---|
| `development`（默认） | 开发/调试；允许 synthetic、少量 seed | 不能作为论文正式证据 |
| `smoke` | 冒烟验证；少量 seed | 不能作为论文正式证据 |
| `research` | 正式研究 | **拒绝** `benchmark_mode: synthetic`；必须设置 `benchmark_reference_manifest` 或 `benchmark_reference_corpus`；执行前还要求 `benchmark_snapshot` 真实存在且可用 |

- manifest 记录 `run_mode`、`formal_research`（仅 research + 真实快照可用 +
  参考语料存在时为 True）、`benchmark_dataset`（版本/指纹/参考语料指纹；
  synthetic 模式显式标 `is_synthetic=True`、`distribution_similarity_supported=False`）。
- 没有参考语料时**不能**宣称「与完整真实数据分布相似」。
- `evidence.py` 只接受 `run_mode=research` 且 `formal_research=True` 的 run；
  `summarize.py` / `paper_figures.py` 对非 research run 标 `formal_research=False`
  并给出警告。

## 校验规则

1. 顶层三字段齐全，`trials` 非空
2. `tier` / `promote_to` 必须在 `TIERS` 内
3. `id` 在 suite 内唯一
4. `model` / `train` / `gen` / `data` 的键必须在各自允许集合内
5. **`tier: infer` + 关闭架构 flag → 报错**（旧 checkpoint 缺参数会静默跳过）
6. `baseline.repeat_seeds` 必须存在、非空、元素为 int、无重复、**至少 2 个**
7. `phase_mode` ∈ {`curriculum`, `single`}；`phase1_steps`/`phase2_steps`/
   `total_steps` 必须是正整数
8. `benchmark_mode` ∈ {`off`, `snapshot`, `synthetic`}；`snapshot` 需
   `benchmark_snapshot`，`synthetic` 需 `benchmark_synthetic_seeds`
9. `run_mode` ∈ {`development`, `smoke`, `research`}；`research` 拒绝
   synthetic benchmark 且必须指定参考语料（`benchmark_reference_manifest`
   或 `benchmark_reference_corpus`）
10. `research` 模式在 `run.py` 执行前还会检查 snapshot 真实可用；不满足时
    退出码 2，不创建 run 目录

## 示例

```yaml
suite: arch
baseline:
  tier: proxy-s
  train: {total_steps: 20000}
  repeat_seeds: [42, 7]

trials:
  - id: no_ssf
    tier: proxy-s
    desc: 去掉 SSF 36 维（三粒度 × 12）chroma 调性注入
    model: {use_ssf: false}
    expect: val_loss 上升；生成样本调性一致性下降
    promote_to: proxy-l

  - id: no_voice_weighted_loss
    tier: proxy-s
    desc: 外声部 loss ×1.5 是否有益
    model: {use_voice_weighted_loss: false}
    expect: 外声部旋律质量下降
```

```yaml
suite: abc
baseline:
  tier: infer
  checkpoint: checkpoints_cpu/best.pt
  gen: {temperature: 1.0, max_retries: 2}
  repeat_seeds: [42, 7]

trials:
  - id: abc_no_retry
    tier: infer
    desc: 关闭重试，量化重试机制贡献
    gen: {max_retries: 0}
```

## record 格式（`records/<suite>/<experiment_id>.md`）

由 `run.py` 生成，每个实验一个文件（不覆盖历史）。状态图标：
✅ completed / ⚠️ completed_with_warnings / 🟠 incomplete / ❌ failed /
⚠️ interrupted / ⏳ running / ⏸ pending / 🆕 created / 🚫 cancelled /
🔍 dry-run。示例见 `experiments/records/<suite>/<experiment_id>.md`（运行后生成）。

### 状态语义（v0.4.6）

| 状态 | 含义 | 是否有效结果 |
|---|---|---|
| `completed` | 全部必需阶段成功 | ✅ 默认统计采纳 |
| `completed_with_warnings` | 训练成功，但 eval / analysis / benchmark 等次要阶段失败或不可用 | ⚠️ 需 `--accept-partial` 显式接受；状态不会伪装为 completed |
| `incomplete` | 训练退出 0 但没有 checkpoint，或 research 模式 benchmark 未完成 | ❌ 产物不足 |
| `failed` | 训练/评估主流程失败 | ❌ |
| `interrupted` | 收到中断信号（SIGINT） | ❌ |
| `cancelled` | 用户主动取消 | ❌ |

- `run.py` 退出码：`completed`（或 `--dry-run`）→ 0；`completed_with_warnings`
  默认 1，显式 `--accept-partial` 后 0（状态仍如实记录）；其他状态 1。
- `status.json` 保留每个阶段的 `status / reason / exit_code`（`stages`）。
- `summarize.py` 默认只统计 `completed`；`--accept-partial` 才纳入
  `completed_with_warnings`（并标 `includes_partial`）。
- `evidence.py` 只接受 `completed` 且 `run_mode=research` 的 run。

### phase 来源追踪（v0.4.6）

- `effective_config.json` 记录 `claimed_phase_mode`、`phases` 声明。
- 归档从 `train_metrics.jsonl` 的真实记录推导 `train_phases_executed` /
  `train_phase_steps`，并与声明对比（`train_phase_mismatch`：缺失 phase、
  多出 phase、步数不一致）。
- `manifest.json` 记录 `phases_declared`、`phase_mode_declared`、
  `executed_phases`、`phase_steps_executed`、`completed_phases`。
- `checkpoints/*.pt` 记录 `executed_phases`、`phase_steps_executed`、
  `phase_steps_this_run`。
- 强制要求：`single_phase` 等单阶段试验必须显式写 `phase_mode: single`，
  否则会继承 curriculum 默认值而被拆成两阶段（策略与预算同时变化）。

# Suite YAML Schema

`experiments/suites/*.yaml` 的字段规范。由 `experiments/tools/schema.py` 校验，
**未知字段会被拒绝**——拼错的键如果被静默忽略，试验会跑成 baseline 而无人察觉。

## 顶层

| 字段 | 必填 | 说明 |
|---|---|---|
| `suite` | ✅ | suite 名，须与 `records/<suite>/` 目录名一致 |
| `baseline` | ✅ | 对照组配置 |
| `trials` | ✅ | 试验列表，不能为空 |

## baseline

| 字段 | 必填 | 说明 |
|---|---|---|
| `tier` | ✅ | `infer` / `proxy-s` / `proxy-l` / `full` |
| `model` | | 覆盖 ModelConfig（叠加在档位默认规模之上） |
| `train` | | 覆盖 TrainingConfig |
| `repeat_seeds` | | seed 列表。**至少 2 个**，用于量化随机波动 |

## trials[]

| 字段 | 必填 | 说明 |
|---|---|---|
| `id` | ✅ | 唯一标识；record 文件名为 `<id>__seed<N>.md` |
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
```

### gen 可用字段（infer 档）

```
temperature  top_k  max_bars  max_retries  form
use_contour_bias  use_motif_guidance  use_dramatic_curve
use_affect_bias  use_motif_transform  use_note_on_range
ssf_template  use_cadence_boost
enable_a3  enable_c_feedback
```

后 11 个对应阶段四接线的 ABC 模块，**默认全部 off**。

## 校验规则

1. 顶层三字段齐全，`trials` 非空
2. `tier` / `promote_to` 必须在 `TIERS` 内
3. `id` 在 suite 内唯一
4. `model` / `train` / `gen` 的键必须在各自允许集合内
5. **`tier: infer` + 关闭架构 flag → 报错**（旧 checkpoint 缺参数会静默跳过）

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
  gen: {temperature: 1.0, max_retries: 2}
  repeat_seeds: [42, 7]

trials:
  - id: abc_no_retry
    tier: infer
    desc: 关闭重试，量化重试机制贡献
    gen: {max_retries: 0}
    expect: C.total_score 下降

  - id: abc_contour_bias
    tier: infer
    desc: 新接线的对位方向偏置
    gen: {use_contour_bias: true}
    expect: 平行五八度减少
```

## record 格式

`run.py` 自动生成 `records/<suite>/<id>__seed<N>.md`：

```markdown
# arch / no_ssf
- 状态: ⏸ pending
- 档位: `proxy-s`
- seed: `42`
- git: `e1a08b1` (dirty: False, branch: chopinote/connection-test)
- python: `3.12.12` | torch: `2.15.0+cpu` | music21: `None`
- 记录时间: 2026-12-14T06:51:26+00:00
- 侧信道参数量占比: 1.490%（全量约 0.034%）⚠️ 消融幅度相对全量有失真，仅作方向性参考
- 目的: 去掉 SSF 36 维（三粒度 × 12）chroma 调性注入
- config override: `{"use_ssf": "False"}`
- 预期: val_loss 上升

## 指标
（尚未运行）

## 结论
（待填写）
```

`summarize.py` 解析 `## 指标` 下的表格与 `- 状态` / `- 档位` / `- seed` 行，
按 `<id>__seed<N>` 拆分文件名。指标表必须是两列 `| 指标 | 值 |`。

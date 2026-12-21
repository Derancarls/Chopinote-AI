# 消融试验板块

系统化评估各组件对生成质量的贡献。**本板块只交付设计与工具**，实际训练需在有
数据（`data/processed` 的 LMDB）与 GPU 的环境执行。

## 快速开始

```bash
# 校验所有 suite 声明
python experiments/tools/run.py experiments/suites/arch.yaml --trial no_ssf --dry-run

# 组装命令并落 record（不实际训练）
python experiments/tools/run.py experiments/suites/arch.yaml --trial no_ssf

# 汇总对比表
python experiments/tools/summarize.py
python experiments/tools/summarize.py --suite arch --csv --out /tmp/arch.csv
```

`infer` 档走 `scripts/train/batch_evaluate.py`，其 `--checkpoint` 为必填参数；`run.py`
当前组装的命令未带 `--checkpoint`，实际执行 infer 档前需手动补上。

## 三档成本

| 档 | 规模 | 入口 | 用途 |
|---|---|---|---|
| `infer` | 固定 checkpoint，只改生成侧 | `batch_evaluate.py`（需 `--checkpoint`） | ABC 层主档（分钟级/组） |
| `proxy-s` | 256d/4L（3.9M 参数） | `run_curriculum_training.py` | 跑全部 51 组筛选（abc 16 / arch 18 / data 6 / loss 11） |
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

ModelConfig 现有 19 个 `use_*` flag；`experiments/tools/schema.py` 收录 14 个架构 flag +
4 个行为 flag（`use_cadence_contrastive` / `use_harmony_color` 未进 schema；行为 flag 里的
`use_sequence_packing` 实际是 TrainingConfig 字段，见下）。其中 14 个控制 `nn.Module`
创建（`ssf_proj`、`fig_embedding`、`section_embedding` 等）。关掉任一个，`state_dict` 少
对应键，而 `train.py` / `main.py` 的 checkpoint 加载对 shape 不匹配的键是**静默跳过**——所以：

- 架构消融**不能**用 `infer` 档（会静默失效）
- `schema.py` 会拒绝 `tier: infer` + 关闭架构 flag 的组合

纯行为 flag（`use_ssf_reconstruction`、`use_voice_weighted_loss`、
`use_circular_ssf_loss`）不创建参数，可用旧 checkpoint。

注意 `use_sequence_packing` 是 `TrainingConfig` 字段（不是 ModelConfig flag），
在 suite 里应归 `train:` 而不是 `model:`；`run_curriculum_training.py` 会拒绝把它当
model override。

## 目录

```
experiments/
├── README.md          本文件
├── SCHEMA.md          YAML 字段规范
├── suites/            试验声明（提交）
├── tools/
│   ├── schema.py      YAML 校验（拒绝未知字段）
│   ├── run.py         组装命令 + 落 record
│   └── summarize.py   汇总 Markdown / CSV
├── records/           试验记录（设计上入库，当前为空、尚未提交）
└── results/           产物（.gitignore）
```

## 加一个新试验

编辑 `suites/<suite>.yaml`，在 `trials:` 下加一条：

```yaml
  - id: no_figuration
    tier: proxy-s
    desc: 关掉织体 embedding
    model: {use_figuration: false}
    expect: 织体多样性下降
    promote_to: proxy-l     # 有差异时进复核队列
```

`schema.py` 会拒绝未知字段——拼错的键如果被静默忽略，试验会跑成 baseline 而
无人察觉。

## 显著性判定

baseline 必须跑 **2 个不同 seed**（`baseline.repeat_seeds: [42, 7]`）。
`summarize.py` 会给出每个指标的 seed 间波动范围；Δ 落在波动范围内时在
`波动` 列标注「Δ 在 baseline 波动内」，视为**无差异**。

没有 seed 就无法区分「组件无效」和「随机波动」——这是目前仓库缺失的能力。

## 前置依赖

以下改动是板块可用的前提（已全部落地）：

- `run_curriculum_training.py`: `--config-override` / `--train-override` /
  `--model-scale` / `--seed`
- `batch_evaluate.py`: `--config-override` / `--gen-override` / `--seed` /
  `--checkpoint`（必填；`run.py` 组装命令时尚未带上）
- `data/eval_seeds.txt`: 已改为相对仓库根的路径，不再依赖机器布局

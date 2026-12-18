# Chopinote-AI Roadmap

> 已实现功能按版本号记录。Y 增量为大版本（架构/能力升级），Z 增量为小版本（优化/修复）。
>
> **当前状态 (2026-12-18)**：`v0.3.4` 是当前稳定代码基线，`v0.4.3` 为当前版本。
>
> **v0.4.2 系列最新进度：fix1~fix43**。fix36~fix43 聚焦**数据标注质量与普适性**（详见 [v0.4.2-fix36~fix43](#v042-fix36fix43--数据标注质量与普适性已实施)）。
>
> **v0.4.3**：Chopinote Bench 公开评测（模型无关、多维、可复现的续写评测）。
>
> **v0.4.2 系列**（已完成，fix1~fix43）：fix1 修空槽凭空生成 Rest 的时值抢占；fix2 把 position 固定为十六分音符、grid 扩到 32，14 个拍号全部不再截断（vocab 606，语料需重标注）；fix3 修 position clamp 与 dramatic_curve 作用域；fix4/fix5 同步规范文件与测试的过时词表、修 converter 默认值断言；fix6 按全局一致性审查修 8 项并新增默认值契约测试；fix7 修四声部拆分的手别归属（单音不再一律 V0）；**fix8 预留和声色彩空间接口（零参数增量，旧 checkpoint 兼容）**；**fix9~fix11 把 SSF 改为因果累积滑动场**（三粒度 × 12 = 36 维，消除训练期信息泄露，训练/推理 parity 已验证）；fix12 完成 SSF 变化率 Δ 的无模型特征验证（推荐 lag=4）；**fix13 打通 AffectCalculator 的 12 个死参数**（此前 13 个里只有 temperature 生效）；**fix14 修动机变形按「段 × 段内阶段」规划**（此前 bar_in_section 写死 0 导致 5 策略表被完全绕过）；fix15 修掉 CI 连续三次红的 music21 依赖并完成全局一致性审查；**fix17 接上 B1 乐理硬约束**（此前 7 个字段填充点全为 0，平行五度/声部交叉/极端跳跃形同虚设）；**fix18 修 B2 自适应调节链路**（adjustments 恒为空）；**fix19 修 diversity 恒为 0.3**；**fix20 修两个数据标注脚本的 grid 16→32 遗留**（Position 只覆盖一半、把力度记号当成反复/跳转记号）；**fix21 修 SSF 三个缺陷**（转调后主音未换算、TonicField 不按段重置、缓存 key 只取头尾导致碰撞）；**fix22 补齐 SSF 测试盲区并把 O(T·N) 遍历优化为二分查找**（64 小节 2.51s → 1.03s）；**fix23 新增增量式 SSF 计算**（2048 token 逐步生成 203s → 0.61s，331x，但真实复杂度是 O(T·N) 而非 O(T)，已诚实标注）；**fix25/26 修 GPT 审查发现的 7 项**（段落侧信道未接、消融开关全失效、GPU-CPU 同步、缓存无界、变拍号、评分失败伪装、B1 音域死字段）；**fix27 深度审查修 3 个顺序 bug + 2 个热路径性能问题**（乐理约束被 clear 清空→从未生效、音域约束有 1 token 延迟、program 不更新、热路径 121 次 encode→缓存+索引赋值）。
> **fix36~fix43 数据标注质量与普适性**：fix36 新增一键 e2e 管线并修 3 个管线 bug（复杂度分类的 duration_overflow 全局累加、Viterbi 末段无长度约束、进度文件路径硬编码）；fix37 修织体判据（alberti/stride/waltz）与功能模板（扩展为调内各级和弦）；fix38 拍号感知强拍 + 织体改全小节分类 + bar 级补 `func_distinct`；fix39 C 层常量指标（syncopation 统计错对象）与 PAC 误报；fix40 关系小调主音 + 小调和弦模板；fix41 IAC 判据；**fix42/fix43 把在 6 首上标定的参数改为普适方案**（移除过拟合的调外音级规则、平局检测、`calibrate_from_corpus` / `calibrate_markov_from_corpus` 自校准，验证规模从 6 首扩到 111 首）。
>
> v0.3.4 正式训练仍未启动，实际大模型/GPU 推理尚未验收。
>
> **一个已勘查未实施的方向**：[Voice 槽由模型自主生成](#voice-槽由模型自主生成方向-a未排期)（序列形态与训练分布对齐）。
>
> 当前已知问题见 [`known_issues_v0.4.0.md`](known_issues_v0.4.0.md)。

---

## 目录

- [版本历史](#版本历史)
  - [初始阶段](#初始阶段未标记版本)
  - [v0.1.x 系列](#v010-系列--基础能力建设)
  - [v0.2.x 系列](#v020-系列--渲染器与-dpo)
  - [v0.3.x 系列](#v031-系列--声部拆分--dursat--cadence-感知)
  - [v0.3.4 系列](#v034-系列--数据预处理--渲染器--优化)
  - [v0.4.x 系列](#v04x-系列--推理链路与-abc-闭环修复)
  - [v0.4.2 系列](#v042-系列--拍号容量解耦因果-ssf情感接线与一致性修复)
    - [fix36~fix43 数据标注质量与普适性](#v042-fix36fix43--数据标注质量与普适性已实施)
  - [v0.4.3 系列](#v043-系列--chopinote-bench-公开评测)
- [待实施](#待实施)
  - [Chopinote Bench 指标增强](#chopinote-bench-指标增强调研后待排期)
    - [乐理层评测设计](#乐理层评测设计和声稳定性--调性稳定性--动机多样性)
- [附录](#附录)

---

## 版本历史

---

## 初始阶段（未标记版本）

### 初始提交
- 项目仓库初始化
- 数据集处理模块和配置文件

### Beta1.0 — 基础模型管线
- **REMI Tokenizer**：175 词表，Bar/Position/Track/Note_ON/Velocity/Duration
- **MusicXML→REMI Converter**：解析双轨钢琴谱，16 分格对齐，左右手分离
- **MusicTransformer**：6 层 Decoder-only，d_model=256，8 头，~5.3M 参数
- Memory-mapped Dataset 流式加载
- 训练循环：gradient accumulation + linear warmup + cosine decay
- 推理生成：top-k + KV cache + MusicXML 导出

---

---

## v0.1.0 系列 — 基础能力建设

### v0.1.0-Beta5 — 乐谱标记系统
- 10 种 token 类型扩展：Clef/Dynamic/Hairpin/Artic/Ornament/Pedal/Slur/Repeat/Jump/Tempo
- CLI 命令行工具：`chopin` 命令入口
- pyproject.toml 打包配置

### 修复批次
- 因果掩码修复、train.py 三项 bug、Loss NaN、KV cache 正确性等

---

---

## v0.1.1 系列 — 功能完善

### v0.1.1-Beta4 — 连音与拍号支持
- Tuplet 连音、TimeSig 拍号、converter priority 排序
- 词表 236→271

### 云环境适配（CloudTrain 分支合并）
- setup_cloud.sh 一键部署、PDMX 预处理管道修复

### v0.1.1-Beta3 — 预设系统与多轨
- 7 种预设模板、移调增强、多轨保留
- `chopin` 重命名、Windows GBK 兼容

### FlashAttention + fp16 + 调性标记
- `F.scaled_dot_product_attention` 替代手动注意力
- Gradient checkpointing、fp16 混合精度
- 30 个 Key 调性标记，词表 785→815

### v0.1.1-Beta5 — 移调增强与监控
- PDMX 离线移调增强、TensorBoard 监控
- Octave/Arpeggio 标记，词表 831→837
- 乐器级复音上限、subtrack 级音域

---

---

## v0.1.2 系列 — 模型升级与训练体系

### v0.1.2-Beta1 — 模型升级
- d_model=768→1024，n_layers=10→12，n_heads=12→16（74M→156M）
- MIDI→REMI 转换管道、分层训练、13 个测试文件 87 个单元测试

### v0.1.2-alibi — ALiBi 位置编码
- 可学习 position bias → ALiBi（相对位置编码，无需学习参数）
- FP8Linear（可选），词表 815→831

### v0.1.2-rope — RoPE 替代 ALiBi
- **RoPE 旋转位置编码**，SDPA is_causal=True 快速路径
- 4.1x 加速（Flash Attention 内的 RoPE 比 ALiBi 手工注意力快得多）

### v0.1.2-rope-measure — 恢复小节位置感知
- `measure_embedding`：nn.Embedding 映射小节号→d_model
- 与 RoPE 互补（RoPE 编码 token 位置，measure_embedding 编码节拍层级）

### v0.1.2-rope1 — 训练体系完善
- 训练质量指标（per-token-type accuracy）
- 数据增强、Launch Control 点火控制台（preflight → launch → monitor → abort）
- 词表 837→872

### v0.1.2-rope2 — 目录整理与优化
- scripts 分目录、bs8 优化、数据预处理管道完善

### 1.01B → 1.22B 扩参
- RTX 5090 OOM 修复、模型扩至 1.22B（后调为 1.21B）
- 多转换器 Bug 修复、训练功能增强
- Trainer.load_checkpoint 支持 vocab 扩展，自动复用旧 embedding

---

---

## v0.1.3 系列 — ABC Engine 前身

### v0.1.3 — Bug 修复
- MIDI 转换器修复、模型注意力掩码修复等 4 个 Bug

### v0.1.3-eval — 乐谱打分层
- C 阶段前身：两层评分（广义 + 狭义）
- 集成到 `chopin` CLI

### 修复批次
- 转调后音程主音更新、统一 `_infer_genre`、死代码清理

### v0.1.3-eval2 — ABC Engine 原型
- **A/B1/B2/C 四阶段闭环**：生成 → 评分 → 退回重写
- 反馈控制器、多模块修复

---

---

## v0.2.0 系列 — 渲染器与 DPO

### v0.2.1 — 渲染器 + 反馈训练
- **完整 REMI→MusicXML 渲染器**：13 维同度测试（v0.2.1）
- **DPO 偏好微调** + 退回重写机制
- 上下文传播机制

---

---

## v0.2.2 系列 — 项目结构整理

### v0.2.2 — 项目结构清理
- scripts 分目录（preprocess/train/generate/analysis）
- gitignore 清理（排除所有 XML/MIDI/生成文件）
- 设计文件全历史用 filter-branch 清除，docs/ gitignored 本地保留
- CLAUDE.md 重建

### v0.2.2-dev2 — tokenizer 扩展 + 渲染器重构
- tokenizer 微调、渲染器 bug 修复

---

---

## v0.2.3 系列 — 段落感知 + 和弦感知架构

### v0.2.3-dev1 — 段落感知全栈实现
**模型层**：
- `section_embedding` + `section_type_embedding`（实例级 + 类型级双层表征）
- `sec_bias` 四源可学习偏置（α 同实例凝聚 / β 同类型跨实例弱连接 / γ 跨类型分离 / δ 边界桥接），带 bar 距离指数衰减
- `SectionPredictionHead` 三头（bars 65 类 / key 31 类 / type 23 类）
- 手动 attention 路径（sec_bias 叠加）+ 标准 SDPA 回退

**训练**：
- 双任务 loss（next_token + 0.1 × section_prediction）
- anti-NaN guard（无段落数据时安全跳过）
- vocab/section_id 越界断言

**数据集**：
- TokenDataset 自动加载 `.sec.json` 段落标注
- collate_fn 同步 padding 段落字段

**生成**：
- `generate_structure_plan()` 结构规划（约束词表只允许结构 token）
- `section_aware_generate()` 段落条件生成（KV cache + 外部段落追踪）
- `SECTION_PARAMS` 段落参数联动

**标注管道**：
- `scripts/structure_annotator.py`：6 信号融合（key/density/repeat/tempo/program/silence）+ Viterbi 解码
- Sonata / Theme / Fallback 类型推断

**词表**：886→908（+21 Section types + <SecSum>）

**已知问题**：[known_issues_v0.2.3-dev1.md](known_issues_v0.2.3-dev1.md)

---

### v0.2.3-dev2 — 段落感知 Bug 修复 + CLI 集成 + 测试
- 段落感知架构 Bug 修复
- CLI 集成与预设系统完善
- 测试覆盖补充

---

### v0.2.3-dev3 — 和弦感知全栈实现 + 数据质量修复
**核心能力**：Structure → Harmony → Notes 三层层级生成

**和弦词表**：18 个罗马数字功能 token + 3 个转位 token，vocab 908→929

**模型新增**：
- `chord_embedding` + `chord_inv_embedding`（token-positional 注入）
- `ChordPredictionHead`（func 17 类 / inv 5 类）
- `Chord-Aware Attention Bias`（γ 同和弦凝聚 / ε 切换桥接 / ζ 同功能组弱连接 + δ sec_bias 去重）
- `chord_group_map` 三组映射（Tonic=0 / Subdominant=1 / Dominant=2）

**训练**：
- 三任务 loss（next_token + sec_loss_weight × sec_pred + chord_loss_weight × chord_pred）
- chord_func_ids 自动从 `.chord.json` 加载，无标注时回退全零
- Chord func/inv head 条件激活（仅在对应 token 位置贡献 loss）
- `load_checkpoint` embedding 行拷贝（vocab 扩展兼容）

**数据集**：
- TokenDataset 自动加载 `.chord.json` 和弦标注
- 4 个新字段（chord_func_ids / chord_inv_ids / chord_func_targets / chord_inv_targets）
- collate_fn 同步 padding

**生成**：
- `generate_harmony_skeleton()` 和声骨架（Chord→Chord7→Inv 状态机约束顺序）
- 三阶段生成：Stage 1 结构规划 → Stage 2 和声骨架 → Stage 3 条件音符填充（chord_bias 激活）
- `SECTION_HARMONY_PARAMS` 13 段落类型 × 和声密度/终止强度联动

**评价**：4 个新维度（和弦-旋律一致性 / 进行合理性 / 终止式质量 / 和声节奏），weight=0.06/0.06/0.04/0.04

**数据质量修复**：
- Key 追踪优先级反转：`chord_annotator` 始终从 `<Key>` token 序列追踪调性，`sec.json` 仅在第一 key 出现前 fallback
- `sec_keys_target`：`dataset.py` 改用 token-stream 精确 key_id，取代 `sec.json` 的段落聚合值（`Counter.most_common`）
- 侧边文件长度校验：`.sec.json`/`.chord.json` 加载时断言与 tokens 等长，防止过期数据静默错位
- 段落小节数上限 64→128（`config.n_section_bars_classes`）

**标注管线**：
- `scripts/chord_annotator.py`：模板匹配 + key 上下文 + 置信度 > 0.8 + 稀疏织体退化
- `scripts/parallel_chord_annotate.py`：22 核并行标注 + 调性覆盖统计报告（`_key_coverage_stats`）

详见：[functional_harmony_plan.md](functional_harmony_plan.md)

---

### v0.2.3-dev4 — SDPA 4D mask + 异步保存 + 标注修复 + fast_converter 上下文注入

**显存与性能优化**：
- `model.py`：段落注意力手动 softmax → SDPA 4D mask（避免 cuDNN math backend OOM）
- 限定 `_SDPA_BACKENDS_4D = [FLASH_ATTENTION, EFFICIENT_ATTENTION]`（排除 CUDNN）
- `train.py`：`save_checkpoint` 异步线程化，GPU→CPU 拷贝不阻塞训练
- loss reduction sum → mean（稳定训练曲线）

**监控增强**：
- evaluate 新增 sec/chord accuracy（per-token-type 指标）
- 验证集 accuracy 覆盖：overall/note/duration/bar/dynamic/velocity/key/tempo/sec_bars/sec_keys/sec_types/chord_func/chord_inv

**数据与标注修复**：
- `fast_converter.py`：每小节强制注入 Key/Tempo/TimeSig（确保采样窗口命中上下文）
- `dataset.py`：tokens_v2→v3；FIFO→LRU 缓存；num_workers=2, pin_memory=True
- `structure_annotator.py`：无段落时写整曲单段落而非空标注；BOUNDARY_THRESHOLD 0.4→0.2
- `chord_annotator.py`：`_key_coverage_stats` 改为每小节独立检查
- `launch_control.py`：适配新日志格式；PreflightChecker 指向 tokens_v3
- `requirements.txt`：添加 mido, tensorboard
- 测试适配：vocab_size 908→929, use_chord_attention=False, bars shape 动态化

---

### v0.2.3-dev5 — bias 重算入 checkpoint + detach，节省 8 GiB VRAM

**根因**：SDPA backward 在 `attn_mask` 需要梯度时会物化完整 `(B,nH,T,T)` = 8 GiB 注意力矩阵

**修复**：
- sec_bias/chord_bias 在 `_forward` 内从原始 `(B,T)` 数据（~1 MiB）重算，替代保存 `(B,1,T,T)` = 256 MiB → 节省 6 GiB
- 合并后的 bias 在传入 SDPA 前 `.detach()` → 避免 8 GiB mask 梯度物化
- `weakref.ref(self)` 实现偏置重算而不产生 nn.Module 注册循环
- 7 个可学习偏置标量（α/β/γ/δ/γ_chord/ε/ζ）保持合理默认值；section/chord embedding + prediction heads 提供主要学习信号

**效果**：bs=8 训练确认可运行（之前 OOM），配合 bs=12 仍需验证

---

### v0.2.3-dev6 — eval torch.no_grad() + DataLoader 修复 + README 双语重写

**稳定性修复**：
- `evaluate()` 添加 `torch.no_grad()` 防止验证时 autograd graph 累积，VRAM 从 31.2 GiB 降至安全水平，eval 加速 ~3x
- `val_dataloader` pin_memory=False（阻止 DataLoader worker 崩溃级联）
- CE loss NaN guard + fp32 转换防止 bf16 下溢
- `max_eval_batches` 500→200，eval 时间控制在 ~10 分钟

**文档**：
- README.md 重写为中英双语版，含详细架构分析、模型优势、设计推理

**已知问题继承自 dev1**（仍未修复）：
- P2：手动 attention 性能损失（15-22x）— 需 PyTorch 原生 custom bias SDPA 支持
- P3：标注质量未经评估
- P4：训练效果验证中（当前训练从零开始）

---

---

---

## v0.2.4 系列 — 训练稳定性 + CLI 配置系统

### v0.2.4-train1 — 训练稳定性与显存优化（2026-05-25）

**显存修复（31GB→22.3GB 稳定）**：
- `run_curriculum_training.py`：强制 `PYTORCH_CUDA_ALLOC_CONF`（`expandable_segments:True,roundup_power2_divisions:16,garbage_collection_threshold:0.6`）+ `set_per_process_memory_fraction(0.85)` 限制显存上限
- 模型直接 `model.bfloat16().to(device)` 创建，避免 fp32→bf16 中间态翻倍
- 训练前 `gc.collect()` + `torch.cuda.empty_cache()` 整理碎片
- `launch_control.py` watchdog 继承新 alloc conf；`--resume` 参数支持显式指定 checkpoint

**Step 计数器修复**：
- 恢复训练后显示 `Step 2,010/122,000` 而非 `Step 80/120,000`（`resume_offset = global_step` 偏移）

**推理 SDPA 鲁棒性**：
- `model.py`：Blackwell 某些长度下 SDPA 无可用内核时自动回退到手动 attention
- 推理时 `is_causal=True` 稳定（单 token 生成等价）

**训练质量修复**：
- `train.py`：optimizer param group 超参保留（防止旧 checkpoint 恢复时 KeyError）
- eval 阶段 `torch.cuda.empty_cache()` 释放校验缓存
- `harmony.py`：`pcs` 变量名覆盖内置 `sorted()` 修复
- `parser.py`：`getDuration()` → `duration.quarterLength`

---

### v0.2.4-config1 — CLI 配置文件系统（2026-05-26）

**文件结构**：
- `chopinote_cli/generation_config.yaml`：**唯一配置文件**，20 个生成参数，每项带取值范围 + 默认值 + 调高/调低效果说明
- `chopinote_cli/config.py`：`Config` dataclass + `load_config()` + `validate()` + `find_config()`
- 修改 `chopinote_cli/main.py`：集成配置加载与合并

**优先级链**：`CLI 参数 > --preset > 配置文件 > 内置默认值`

**核心设计**：
- 配置文件值为默认值，用户编辑 YAML 即控制所有生成变量
- 内置 `generation_config.yaml` 作为包默认配置，用户可创建 `./chopinote_config.yaml` 或 `~/.chopinote/config.yaml` 覆盖
- 无配置文件时保留原始交互式询问行为
- 配置校验：类型检查 + 范围越界检查 + 目标调性/曲式有效性

**CLI 新增参数**：
- `--config CONFIG`：指定配置文件路径
- `--random-seed`：自动生成随机种子实现可复现

**使用方式**：
```bash
chopin best.pt input.musicxml                          # 自动加载配置
chopin best.pt input.musicxml --config my_cfg.yaml     # 指定配置文件
chopin best.pt input.musicxml --temp 1.5 --max-bars 64 # 配置文件 + CLI 覆盖
chopin best.pt input.musicxml --random-seed            # 随机种子
```

---

### v0.2.4-dev1 — GPU 自动配置 + 推理优化 + 12 Bug 修复（2026-05-26）

**GPU 自动配置**（`chopinote_model/auto_config.py`）：
- 硬件检测：CPU 核心数、GPU 名称/VRAM/计算能力
- 自动推理配置：dtype (FP32/BF16/FP16/FP8)、torch.compile、TF32、线程数
- 训练提示：suggested_batch_size、suggested_fp8、suggested_gradient_checkpointing、suggested_memory_fraction
- `ModelConfig.from_gpu()` classmethod 自动调优
- 自打印硬件报告

**推理优化**（`main.py`）：
- `load_model()` 自动应用：dtype 转换、TF32、memory_fraction、FP8、torch.compile
- 线程数在首次 torch op 前设置（`torch.set_num_threads`）

**Bug 修复**（代码审查，不影响训练）：
- `has_cli_params` 在 config 覆盖前计算，避免误判
- seed 双重偏移修复（`generate_once` 已自行 offset）
- Optional type 校验兼容 `typing.Union` / `types.UnionType`
- Temperature 除零保护（3 处 `max(temp, 1e-8)`）
- 3 个 `open()` 添加 `encoding='utf-8'`
- 重复 `_prog_mode_bool` 删除
- `FP8Linear` 非 FP8 路径移除浪费的 `_update_scales()`
- CPU 核心数优先用 `psutil.cpu_count(logical=False)` 
- KV cache 空列表守卫（2 处）
- RoPE cache dtype 检查
- `--seed`/`--random-seed` argparse 互斥组

**新增 CLI 参数**：
- `--lock-program`、`--rest-penalty`、`--max-polyphony`
- `--key-bias`、`--prog-switch-strength`、`--prog-switch-interval`
- `--section-aware`、`--section-form`、`--section-total-bars`

---

### v0.2.4-train2 — Renderer 和弦修复 + 反馈空小节检测 + 训练稳定性（2026-05-27）

**Renderer 和弦累积修复**（`renderer.py`）：
- `pending_interval` 单值 → `pending_notes: list[dict]` 列表累积
- Duration 到来时将累积的所有 Note_ON 写出（支持同位置和弦）
- 修复后音符丢失率从 91% (24/272) → 54% (124/272，剩余因模型语法不完整)
- Rest/Velocity/Artic/Ornament 同步适配列表模式

**反馈控制器空小节检测**（`feedback_controller.py`）：
- `empty_measure` 加入 B1_ADJUSTMENT_RULES（`rest_penalty +2.0, temperature +0.15`）
- `empty_measure` 加入 B2_ADJUSTMENT_RULES（`rest_penalty +2.5, temperature +0.2, complexity +1.5`）
- B1/B2 `_compute_b1`/`_compute_b2` 在 `window_notes < 3` 时仍运行 `_empty_measure_tokens`，不再跳过空窗口

**训练稳定性**：
- `n_section_bars_classes` 2048→128（2049 个输出神经元 94% 随机初始化，bars_head 无法学习）
- `dataset.py` bars_val clamp 2048→128
- `train.py` NaN 后 `total_loss = 0.0` 防止污染后续 logging 累加器
- sec_bars 从 section loss 中移除，仅保留 keys+types

**推理**：
- CPU 推理支持（`CUDA_VISIBLE_DEVICES=""`）避免 GPU 争用
- torch.compile CUDA Graph 与 RoPE cache 冲突 → CPU 推理绕过

---

### v0.2.4-eval — ABC Engine 默认启用 + A 阶段蓝图 + B 段落感知 + C 诊断（2026-05-28）

**ABC Engine 默认启用**：
- A(感知层) B(决策层) C(进化层) 不需要 `--feedback` 标志，默认对生成结果执行三阶段认知处理
- B1/B2 调整规则补入 `empty_measure` 等明显生成失败指标

**A 感知层 (Perceptor)**：
- `SectionStyleTarget.from_seed_section()` 从 seed 真实 token 统计推导风格目标
- `HarmonyContext` 新增 `seed_contour`，供 B2 melodic_contour 对比
- 段落检测优先集成 `structure_annotator` 的 6 信号 Viterbi 方法
- `_build_section_plan` 支持按比例缩放段落长度

**B 决策层 (Reasoner)，含 B1/B2 子阶段**：
- B1 局部流畅 + B2 全局漂移双轨道
- B2 段落容忍度（`SECTION_B2_TOLERANCE`），development/cadenza 段降低调整力度
- `_cadence_placement_check`：终止式位置合理性检查

**C 进化层 (Reflector)**：
- 结构化小节级诊断报告（`diagnose_bars()`）

**新指标**（`registry.py`）：
- `_max_polyphony_per_position_tokens`、`_token_type_kl_tokens`
- `harmonic_rhythm_score_tokens` 支持 B1 绝对 / B2 相对双模式
- `_parallel_fifths_tokens` 重建为声部引导算法
- `_melodic_contour_tokens` 支持 seed_contour 参考对比

**CLI**：eval light 模式不传 checkpoint，减少推理开销

---

### v0.2.4-eval2 — A 阶段段落检测增强 + B1/B2 新指标 + bars_head 移除（2026-05-28）

- `bars_head` 从 `SectionPredictionHead` 中完整移除（仅保留 key_head + type_head）
- `SectionStyleTarget.from_seed_section()` 统计密度/休止比例/复杂度/力度均值 → 温度映射
- `_detect_sections_annotator` 集成 structure_annotator 6 信号 Viterbi
- 平行五度检测重写为声部引导算法
- `_token_type_kl`、`_max_polyphony_per_position` 注册为正式指标
- B 调整乘入 `section_tolerance` 因子

---

---

---

## v0.2.5 系列 — 模型优化 + ABC Engine v2 设计

### v0.2.5-dev1 — Effective Batch 64 + DPO 自动微调 + 评估优化（2026-05-28）

- effective batch size 调至 64（DRAGON baseline）
- DPO 微调自动化脚本
- 生成 CLI 语法补全 + eval batch 增至 100

### v0.2.5-dev2 — QK-Norm + 嵌入增强 + 训练特性（2026-05-29）

**注意力质量**：
- **QK-Norm**：per-head RMSNorm 对 Q/K 归一化（防止 attention logit 方差失控）
- **per-head Q/K scaling**：每个注意力头独立的可学习温度（头特异性）
- **Attention logit soft-capping**：cap=50（manual fallback 路径，防止极端 logit）

**嵌入层扩展**：
- **voice_count_embedding**：同 Position 下第几个音（声部计数感知）
- **measure_in_section_embedding**：段落内相对小节位置（结构级位置感知）
- 两个新嵌入 zero-init 不干扰预训练权重

**训练增强**：
- **Z-loss**（weight=1e-4）：辅助 loss 约束 logit 幅度，抑制 NaN
- **EMA**（β=0.999）：平滑权重跟踪，checkpoint 持久化
- **dropout 阶梯调度**：0.15→0.10(step 47000)→0.08(step 80000)
- **FP8 Linear 默认启用**（warmup 500），节省显存
- **Token 级加权 CE loss**：chord ×0.5 / position ×2.0 / 重复 ×1.2

**训练**：从 step_47000.pt 恢复，bs=8, grad_accum=2, effective_bs=16

### v0.2.5 — 合并到 main，正式版（2026-05-30）

---

---

## v0.2.6 系列 — ABC Engine v2 Phase 1

### v0.2.6-abc1 — ABC Engine v2 Phase 1 规则实现（2026-05-30）

**新建 `chopinote_abc/` 包**（~1100 行，零模型依赖）：

**A1 框架记忆库**（`database.py`）：
- `SectionPlan` / `ChordAtBar` / `SeedContext` / `StructuralFix` dataclasses
- A1DB CRUD + prefix 序列化（structure_tokens / harmony_tokens）
- 运行时覆盖（overrides）+ C→A1 修复写回（apply_fix）
- 段索引（_reindex）+ 段落查找（find_section / get_section / get_chord）

**A2 动机摘要库**（`database.py` + `motif.py`）：
- `MotifDNA`（contour / rhythm / scale_degrees / strong_beat_mask / register）
- `MotifRecord` + A2DB CRUD + 相似度搜索
- `identify_landmarks()`：语义驱动地标 bar 选择（statement / climax / distinctive）
- `purify_tokens()`：剥离演奏层（8 种前缀），Velocity→4 归一化
- `extract_dna()`：从提纯 token 提取 MotifDNA

**A3 统计画像库**（`database.py`）：
- `BarStats` / `SectionStats`（density / pitch_range / velocity / rest_ratio / harmonic_rhythm / pitch_class_dist / interval_dist / token_type_counts）
- A3DB 追加式 bar_log + 段快照 + 基线（set_baseline）
- 统计查询：get_window / get_trend / get_cumulative / compare_sections / compare_to_baseline

**Stage 1/2 规则规划器**（`planner.py`）：
- `plan_structure()`：曲式模板（sonata/binary/theme_variations/free）→ 段落分配 + 调性规划
- `plan_harmony()`：14 段落类型和声模板 + 终止式约束 + 段间 pivot chord
- `reharmonize_from_bar()`：局部和声回退（B 触发）
- `tonal_progression_template()`：模板进行 + 终止式替换

**B 决策层**（`decision.py`）：
- `BHardBans`：7 类硬约束 token 屏蔽（平行五度/平行八度/声部交叉/音域超限/极端跳跃/导音未解决/contour 偏离）
- `apply_zone_temperature()`：段内冷→热→冷温区退火（1 bar 线性过渡）

**Stage 3 迭代生成**（`generate.py` 新增 ~200 行）：
- `stage3_iterative_generate()`：逐段循环生成 + max_retries C→A1 闭环
- `_stage3_generate_once()` + `_c_evaluate()` Phase 1 规则版

**设计文档**：`docs/abc_engine_inference_loop.md` v3（五层 prefix / KV cache 策略 / 创新预算 / Phase 1-3 分期规划）

---

### v0.2.6-abc2 — DPO 自动闭环 + C 增强 + 日志系统 + B1/B2 六层拆分（2026-05-31）

**DPO 自动优化闭环**（`train.py` + `batch_evaluate.py`）：
- `_run_eval_generation()`：训练中自动批量生成（seed×temp×samples）→ C 评分 → write_reward_log
- `_check_dpo_trigger()`：reward_log 新增 ≥ 20 条 → 自动拉起 DPO
- `_run_dpo_phase()`：build_preference_dataset → LoRA (QKV, rank=8) → DPO train 3 epoch → merge
- pre/post-DPO checkpoint 自动保存，所有 eval/DPO 功能默认关闭

**C 评价层增强**（`scoring.py`，+300 行）：
- **MusicXML 快速审查**：`review_musicxml()` → `BarInspection`（逐 bar 声部沉默/音域违规/声部交错/平行五八度/密度极端）
- **Token↔XML 对比**：`compare_tokens_to_xml()` → fidelity 保真度分数
- **C→B 结构化反馈**：`CFeedback` dataclass（ban_pitches/part_bias/temperature_delta/complexity_delta/fatal）
- 段间 `_apply_section_c_feedback()`：每段完成后实时调参

**ABC 日志系统**（`logging.py`，~600 行）：
- `ABCGenerationLogger`：每次生成独立日志文件 + JSON 汇总
- 六层全覆盖（A1/A2/A3/B1/B2/C），组件间数据流追踪
- 控制台 WARNING+ / 文件 DEBUG 全量

**B 层六层拆分**（B1 硬约束 + B2 决策调参）：
- `GenerationSummary` B1/B2 指标分离
- `decision.py` BHardBans/BFeedback 独立
- 9 处 call site 更新

---

### v0.2.6-abc3 — 渲染器重写 + 日志重构 + 禁令调优 + FP8 推理（2026-05-31）

**渲染器性能重写**（`renderer.py`）：
- `_inject_directions` + `_cleanup_accidentals` 改用 `xml.etree.ElementTree`（O(E×S)→O(S+E×logM)）
- 新增 `_render_raw_xml()` fast path：直写 MusicXML 绕过 music21（**0.01s vs 540s，54000x 加速**）
- `save_to_musicxml` 加 `export_midi` / `fast_path` 参数
- 修复旧 music21 `_build_score` 丢 92% 音符的 bug

**日志系统重构**（`logging.py`）：
- 双 Formatter：`ABCPlainFormatter`（文件纯文本，ESC=0）+ `ABCColorFormatter`（终端彩色）
- `AsyncFileHandler`：Queue + daemon 线程异步写，不阻塞生成主循环
- Token 级日志：每 token 采样详情（prob/T/topK/logit_range）、每 bar token 清单
- 前向传播耗时记录（`log_forward_pass`）

**禁令调优**：
- 上下文禁令 570→~150（仅 Tuplet/GraceNote/非seed Program）
- Tempo/TimeSig 恢复自由采样，模型能正常结束小节
- Fallback 从 (96,3) 收紧到 (48,6)
- 密度从 92→24.3 notes/bar（接近纯模型 19.8，seed 12.8）

**推理加速**：
- FP8 推理默认启用（`model.set_fp8_mode(True)`，`_scaled_mm` 加速）
- Lucy seed 命名（`lucy_seed_C_major_4bar` / `lucy_seed_Gb_major_4bar`）

**设计文档**：`docs/abc_engine_roles.md`（六层角色刻画）、`docs/bar_structural_plan.md`（Bar A1 预规划架构）

---

### 当前训练（2026-05-31 运行中）

- **模型**：1.21B, 24L/32H/2048d, RoPE, QK-Norm, 段落感知 + 功能和声 + 声部/节位嵌入
- **GPU**：NVIDIA RTX 4090 48GB
- **配置**：bs=8, grad_accum=2 (effective_bs=16), bf16 AMP, FP8, gradient checkpointing, VRAM ~22.7 GiB
- **进度**：Phase 1 预训练 step ~51000+/166000（~31%），从 step_50000.pt 恢复，当前 train loss ~0.67
- **速度**：~5.8s/step
- **计划**：Phase 1 共 166k steps → Phase 2 MusicXML 微调 50k steps
- **监控**：`python scripts/train/launch_control.py monitor` / TensorBoard

---

---

## v0.3.1 系列 — 声部拆分 + DurSat + Cadence 感知

> 依赖链：Voice Splitting → Data Filtering → Classification → 训练集拆分。
> 同时补齐模型侧两个新信号注入层（DurSat + Cadence），与数据管线并行。
> 产出：四声部 SATB tokens + 清洗后的五级分级训练集 + 完整模型架构。

#### v0.3.1-data1 — 声部拆分（Converter 改造）

> 设计文档: `docs/voice_splitting_v0.3.x.md`

| # | 内容 | 状态 |
|---|------|------|
| 1 | **Converter 四声部拆分**: `_voice_split_piano()` — converter.py + fast_converter.py, 右手高音→Voice0(主), 其余→Voice1(次); 左手低音→Voice3(主), 其余→Voice2(次); 单音不拆分 | ✅ |
| 2 | **非钢琴数据映射**: 弦乐四重奏 1:1, 钢琴三重奏 Pno→V0/V3, 管弦按音区归类 | ❌ |
| 3 | **数据重转换**: 全部 1.62M 文件用新 converter 重新生成 tokens_v0.3.4 | ⏳ 进行中 |
| 4 | **验证**: 抽样 100 首检查 Voice 分布、和弦密集处四声部全活跃、单音处仅主轨 | ❌ |

#### v0.3.1-data2 — 数据过滤 + 分级

> 设计文档: `docs/curriculum_training_v0.3.x.md` (第〇章 + 第一章)

| # | 内容 | 状态 |
|---|------|------|
| 1 | **classify_complexity.py** (734行): F1-F5 质量过滤 + 四指标分类 + 五级训练集拆分, ID范围直接扫描免 tokenizer 逐 token 查表 | ✅ |
| 2 | **F1 调性清晰度**: TonicField peakiness < 1.3 → 丢弃 (~3-5%) | ✅ |
| 3 | **F2 调性稳定性**: 主音变化率 > 0.5/bar → 丢弃 (~1-2%) | ✅ |
| 4 | **F3 结构合理性**: 无音符/note:dur 偏差>30%/bar 密度极端 → 丢弃 (~2-3%) | ✅ |
| 5 | **F4 长度异常**: <50 或 >16384 tokens → 丢弃 (~1-2%) | ✅ |
| 6 | **F5 Duration 越界**: >5% 事件越界 → 丢弃 (~1-2%) | ✅ |
| 7 | **四指标自动分类**: Texture(1-3) + Structure(1-5) + Rhythm(1-3) + Instr(1-4) | ✅ |
| 8 | **五级分类 + 训练集拆分**: `classify` + `split` 子命令, train_L1~L5.txt, val_L1~L5.txt | ✅ |
| 9 | **验证**: dry-run 抽样 + 人工检查指标合理性 (待数据重转换后执行) | ❌ |

---

#### v0.3.0 已实现（SSF + Voice + Fig）— tag v0.3.0

> 设计文档: `docs/ssf_encoding_v0.3.x.md`, `docs/voice_time_slicing_v0.3.x.md`, `docs/figuration_encoding_v0.3.x.md`

| # | 内容 | 状态 |
|---|------|------|
| 1 | **词表重构**: 30 Key→12 Tonic, 512 Program→43×4+4 Voice, +12 Fig, +5 Cadence, 929→542（v0.3.0 基线；v0.3.2-gen5 per-voice Fig 后为 574） | ✅ |
| 2 | **SSF 注入**: ssf_proj (12→d_model) + SSFReconstructionHead + key_head→12dim MSE | ✅ |
| 3 | **Voice 注入**: voice_embedding (5×d_model) + voice_bias (2 scalar) + _build_voice_ids() | ✅ |
| 4 | **Fig 注入**: fig_embedding (12×d_model) + _build_fig_ids() | ✅ |
| 5 | **周边适配**: converter Key→Tonic, dataset SSF加载, planner harmony_to_ssf() | ✅ |
| 6 | **审计修复** (2026-06-02): ID builder 全零/越界、embedding 覆盖、key_head MSE 等 10+ fixes | ✅ |

#### v0.3.1-model1 — 时值饱和度编码（DurSat）

> 设计文档: `docs/duration_saturation_v0.3.x.md`

| # | 内容 | 状态 |
|---|------|------|
| 1 | **dur_sat_embedding**: nn.Embedding(17, d_model) zero-init, Position-only 注入 | ✅ |
| 2 | **_build_dur_sat_ids()**: 按声部独立追踪 cum_dur[4], 兼容 Voice→Position 顺序 | ✅ |
| 3 | **DataLoader 动态算**: dataset._compute_dur_sat_ids() + collate_fn padding, 不要侧文件 | ✅ |
| 4 | **config.py**: +use_dur_sat: bool = True | ✅ |
| 5 | **B1 硬约束 Rule 1+2**: Duration 越界禁止 + Note_ON 全面禁止 | ✅ |
| 6 | **B1 硬约束 Rule 3**: Bar 提前禁止（仅检查活跃声部；框架分离模式下由 A1 validate_bar_completion() 替代） | ✅ |
| 7 | **A3/C 监控**: BarStats +total_duration/+bar_fill_ratio/+duration_overflow, 溢出→fatal | ✅ |

#### v0.3.1-model2 — 终止式感知（Cadence）

> 设计文档: `docs/cadence_awareness_v0.3.x.md`

| # | 内容 | 状态 |
|---|------|------|
| 1 | **cadence_embedding**: nn.Embedding(6, d_model) zero-init, `<Cad PAC>` 后持久到 `<SecSum>` | ✅ |
| 2 | **_build_cadence_ids()**: 从 `<Cad X>` token 追踪, 终止区 token 继承该类型 | ✅ |
| 3 | **cadence_ssf_boost()**: PAC/IAC→boost pos7+pos11, HC→pos7, PC→pos5, DC 不 boost | ✅ |
| 4 | **cadence_match 修复**: 硬编码 0.5 → _detect_cadence_from_tokens/_score + 相似度矩阵 | ✅ |
| 5 | **cadence 标注增强**: converter/cadence annotator 输出 `<Cad X>` token (待数据重转换) | ❌ |

---

---

## v0.3.2 系列 — 框架-内容分离 + VoicePlan + 乐句层

> 依赖链：Framework-Content Separation → VoicePlan → Cadence Zone → Phrase Layer。
> 全部在 generate.py / ABC Engine 中实现，不涉及训练。

#### v0.3.2-gen1 — 框架-内容分离

> 设计文档: `docs/framework_content_separation_v0.3.x.md`

| # | 内容 | 状态 |
|---|------|------|
| 1 | **A1 build_framework()**: 预插入 Bar/Tonic/TimeSig/Tempo/Program/Clef/Position/Fig/Cadence/Voice；Section 通过 `section_ids/section_types` 侧信道注入 | ✅ |
| 2 | **内容槽采样**: 模型只在 Position 后的内容槽采样; 禁采样框架 token | ✅ |
| 3 | **B1 禁令精简**: ~570→6 条 (音域+平行+交错+跳跃+DurSat Rule1/2) | ✅ |
| 4 | **训练-推理 gap**: 框架 token CE loss ×0.1; 训练序列不变 | ✅ |
| 5 | **generate.py 旧引用清理**: tokenizer.KEY→TONIC, CHORD_FUNCTIONS→移除；v0.4.0-fix1 补齐旧 Key/Chord/hidden_states 残留 | ✅ |
| 6 | **BarFramework + VoicePlan 集成**: A1 框架含活跃声部 mask | ✅ |

#### v0.3.2-gen2 — 声部配置（VoicePlan）

> 设计文档: `docs/voice_splitting_v0.3.x.md` (声部配置章节)

| # | 内容 | 状态 |
|---|------|------|
| 1 | **Seed 声部检测**: detect_active_voices() — 扫描 seed 出现 ≥3 次的 Voice | ✅ |
| 2 | **用户 CLI**: --voices 2/3/4 覆盖 seed 检测 | ❌ |
| 3 | **A1 VoicePlan 预填**: inactive 声部不插框架 token; B1 兜底禁止 inactive Voice token | ✅ |

#### v0.3.2-gen3 — 终止式 Zone 生成

> 设计文档: `docs/cadence_awareness_v0.3.x.md`

| # | 内容 | 状态 |
|---|------|------|
| 1 | **终止区检测**: 段末 N bar 进入终止区, 自动插入 `<Cad X>` token | ✅ |
| 2 | **终止区温区**: PAC -0.2, IAC -0.1, HC/DC 不变, PC -0.15 | ✅ |
| 3 | **终止区 SSF boost**: 推理时可选增强（训练时不改 SSF） | ❌ |

#### v0.3.2-gen4 — 乐句层集成

> 设计文档: `docs/phrase_layer_design_v0.3.x.md`

| # | 内容 | 状态 |
|---|------|------|
| 1 | **PhrasePlan + PhraseState**: A1 规划 + B 运行时追踪 | ✅ |
| 2 | **终止式趋近 SSF boost**: bar-2→predominant, bar-1→dominant, bar-0→target | ✅ |
| 3 | **乐句级温度微调**: 开头×0.9, 中段×1.0, 终止×0.7 | ✅ |
| 4 | **C 乐句评估**: 终止式强度 + 前句-后句匹配 + 连贯性 + 呼吸点 | ✅ |

---

### v0.3.2-fix1~7 — 预处理路径迁移 + 全局硬编码修复 (2026-06-04)

> 预处理管道 v4 运行中发现所有 converter 和训练管线硬编码 `tokens_v3`/`metadata_v3`，
> 导致 v4 管道产出 0 文件。逐文件审查修复，并补全 CLAUDE.md 提交规范。

| # | 版本 | 内容 |
|---|------|------|
| 1 | v0.3.2-fix1 | fast_converter Key→Tonic + 移除 Anticipate |
| 2 | v0.3.2-fix2 | Tonic 降号规范化 — Bb→A# 等映射到词表升号名 |
| 3 | v0.3.2-fix3 | MIDI Program 0-127 → 43 保留乐器映射表 |
| 4 | v0.3.2-fix4 | Tonic token 剥离调式后缀 (Dm→D) |
| 5 | v0.3.2-fix5 | Dynamic 记号规范化 (ppppp→pppp 等) |
| 6 | v0.3.2-fix6 | Dynamic fallback — 标准记号直通, 非标准自动映射 |
| 7 | v0.3.2-fix7 | **预处理路径全局迁移 v3→v4**: processor.py + fast_converter.py + dataset.py + generate_token_lengths.py + launch_control.py 全部 `tokens_v3`→`tokens_v0.3.4`; rerun_all_v4.sh 新增 token_lengths 步骤; CLAUDE.md 新增禁止自动提交 + 版本号规范; ROADMAP 新增考虑中的优化方向 |

---

---

## v0.3.3 系列 — LMDB 标注管线 + opt1~5 作曲能力

> 从「生成音符」到「作曲」的结构性升级。opt1~opt5 五个方向 + 标注管线全部代码完成，零训练。

#### v0.3.3-annotate1 — SSF/Fig/Func v3 标注管线 LMDB 化 (2026-06-06)

> 从文件系统 JSON → LMDB 集中存储, 三类标注全量完成并通过审计。

| # | 内容 | 状态 |
|---|------|------|
| 1 | **generate_ssf.py LMDB 化**: 读 tokens 从 LMDB, SSF 三粒度写回 LMDB, 进度文件断点续跑, WRITE_CHUNK=100K 防 OOM, 250GB map_size | ✅ |
| 2 | **generate_fig.py LMDB 化**: 同上分块机制, 11 类织体 per-voice 分类, 99.8% 覆盖 (skip 无织体) | ✅ |
| 3 | **annotate_function.py v3 重写**: 尖锐和弦音模板 (互似度 0.07~0.45), ratio test (best/second_best), 节拍级精细标注, non-func 退化标签 | ✅ |
| 4 | **审计脚本**: audit_ssf_sample.py (TonicField/BeatField/LocalField/旋转验证), audit_fig_func_sample.py (独立重算对比) | ✅ |
| 5 | **审计结果**: SSF TonicField 100% / BeatField 100% / LocalField 100%; Fig 100%; Func v3 100% 算法一致性, 功能拍 65% | ✅ |
| 6 | **数据统计**: LMDB 350GB, 1.6M 文件, 11.2M keys (tokens/sec/ssf/fig/func/meta/len), 磁盘 105GB 余量 | ✅ |

#### v0.3.3-opt1 — 主题发展引擎 ✅

> 设计文档: `docs/thematic_development_v0.3.x.md`

| # | 内容 | 难度 | 状态 |
|---|------|------|------|
| 1 | **MotifTransform 变形算子**: retrograde / inversion / augmentation / diminution / fragmentation / sequence / interval_expand / rhythmic_vary | 中 | ✅ |
| 2 | **DNA→Token 渲染器**: MotifDNA → token 片段, scale_degrees→interval, 适配 SSF TonicField | 中 | ✅ |
| 3 | **B2 发展策略选择器**: 按段类型/乐句类型自动选变形策略 (statement→restatement→development→closing) | 中 | ✅ |
| 4 | **引导采样**: apply_motif_guidance() — logit 偏置引导模型写动机, 强度 0.6→0.1 逐渐衰减 | 低 | ✅ |

实现文件: `chopinote_abc/motif.py`, `chopinote_abc/decision.py`

#### v0.3.3-opt2 — 功能化和声语法 ✅

> 设计文档: `docs/functional_harmony_ssf_v0.3.x.md`

| # | 内容 | 难度 | 状态 |
|---|------|------|------|
| 1 | **FunctionField 推断**: 从 SSF chroma × 尖锐和弦音模板 × ratio test → T/SD/D/SDom + non-func 标签 | 低 | ✅ v0.3.3-annotate1 |
| 2 | **`.func` LMDB 标注 (v3)** : 节拍级精细标注, ratio test 替代 sum-based confidence, 功能覆盖率 0.5%→65% | 低 | ✅ v0.3.3-annotate1 |
| 3 | **func_embedding**: nn.Embedding(5, d_model), zero-init, 每拍注入 | 低 | ❌ 待训练阶段 |
| 4 | **DataLoader 加载**: 从 LMDB 加载 func, per-token 展开 func_ids | 低 | ❌ 待训练阶段 |

**v3 模板设计**: 按和弦音 (I=pos0,4,7 / IV=pos5,9,0 / V=pos7,11,2 / iv=pos5,8,0), 尖锐稀疏, 模板间相似度 0.07~0.45 (v2 为 0.55~0.80)。
**审计结果**: 10 首抽样 bar/beat/section 100% 匹配独立重算, 功能拍分布 D 22%/T 17%/SD 12%/SDom 5%/non-func 37%。 |

#### v0.3.3-opt3 — 长程张力曲线 ✅

> 设计文档: `docs/dramatic_arc_v0.3.x.md`

| # | 内容 | 难度 | 状态 |
|---|------|------|------|
| 1 | **DramaticCurve**: A1 规划全曲 0→1 曲线, 曲式模板预置 (sonata/theme_variations/rondo/free) | 低 | ✅ |
| 2 | **B2 沿曲线调参**: temperature/density/dissonance/register/rest_penalty 全改成 tension 连续函数, 替代段级温区退火 | 低 | ✅ |
| 3 | **乐句联动**: PhrasePlan 参考曲线导数 → 上升段多用 antecedent, 回落段多用 closing | 低 | ✅ |

实现文件: `chopinote_abc/planner.py`, `chopinote_abc/decision.py`, `chopinote_abc/database.py`

#### v0.3.3-opt4 — 对位意识 ✅

> 设计文档: `docs/contrapuntal_awareness_v0.3.x.md`

| # | 内容 | 难度 | 状态 |
|---|------|------|------|
| 1 | **ContourBias**: B2 采样时反向进行 +0.2, 平行 -0.15, 平行五八度 -1.0, 不完全→完全协和解决 +0.15 | 低 | ✅ |
| 2 | **Voice Independence 评分**: C 层新增声部旋律独立性指标 (级进比/方向变化/音域/节奏同步) | 低 | ✅ |

实现文件: `chopinote_abc/decision.py`, `chopinote_abc/constraints.py`, `chopinote_abc/metrics.py`

#### v0.3.3-opt5 — 情感色彩量化系统 ✅

> 设计文档: `docs/affective_profile_v0.3.x.md`

| # | 内容 | 难度 | 状态 |
|---|------|------|------|
| 1 | **AffectCalculator**: 八维向量实时计算 (Brightness/Tension/Stability/Energy/Warmth/Depth/Motion/Closure), 纯规则零数据 | 低 | ✅ |
| 2 | **情绪解析器**: 自然语言→八维向量 + 风格预置表 | 低 | ✅ |
| 3 | **B2 参数联动**: AFFECT_PARAM_MAP — 每维映射到具体参数偏置 | 低 | ✅ |
| 4 | **affect_proj** (需训练): nn.Linear(8, d_model), zero-init, Transformer 内化层 | 中 | ❌ 待训练 |

实现文件: `chopinote_abc/affect.py`, `chopinote_abc/decision.py`, `chopinote_abc/planner.py`

> 运行时说明：上述 v0.3.3 模块均已有实现，但 Stage3 当前直接启用的是 Motif 提取/归档、功能字段、PhraseState、BFeedback、VoicePlan、Fig/Cadence 侧信道。`select_development_action()`、`apply_motif_guidance()`、`build_dramatic_curve()`、`apply_dramatic_params()`、`ContourBias`、`AffectCalculator`/`apply_affect_bias()` 尚未接入主采样循环，不能把“模块完成”理解为“生成链路已全部启用”。

---

---

## v0.3.4 系列 — 数据预处理 + 渲染器 + 优化

### v0.3.4 — Hand-based voice split + Cadence side-channel (2026-07-19)

| # | 内容 | 状态 |
|---|------|------|
| 1 | **_split_to_four_voices() / fast_converter 统一**: 手感知声部分割 | ✅ |
| 2 | **Cadence side-channel**: 模型 forward 接受可选 cadence_ids | ✅ |
| 3 | **LMDBStore v5**: _instances + put_fig/put_cadence | ✅ |
| 4 | **路径统一**: 全部 v3→v0.3.4 | ✅ |

### v0.3.4-fix1 — 统一三种格式声部拆分 (2026-07-19)

| # | 内容 | 状态 |
|---|------|------|
| 1 | **converter.py 四声部拆分重写**: MusicXML/PDMX/MIDI 全部走 `_split_to_four_voices()`, hand-based | ✅ |

### v0.3.4-fix2 — 审计修复 (2026-07-19)

| # | 内容 | 状态 |
|---|------|------|
| 1 | evaluate 路径缺 cadence_ids 传参修复 | ✅ |
| 2 | File-mode cadence_ids 阻塞 fallback 修复 | ✅ |

### v0.3.4-fix3 — 渲染器合并 + LMDB 统一 (2026-07-20)

| # | 内容 | 状态 |
|---|------|------|
| 1 | **Renderer 4→2 merge**: V0+V1→右手, V2+V3→左手; 修复 Voice token 未处理/detokenize str→int bug | ✅ |
| 2 | **structure_annotator.py LMDB 模式**: --lmdb-path 参数 | ✅ |
| 3 | **rerun_all_v4.sh 修复**: SSF/Fig 参数补全 | ✅ |

### v0.3.4-opt1 — 五项训练优化 (2026-07-20)

| # | 内容 | 状态 |
|---|------|------|
| 1 | **Circular SSF loss** | ✅ 代码实现，待训练验证 |
| 2 | **Voice-weighted loss** | ✅ 代码实现，待训练验证 |
| 3 | **Cadence contrastive loss** | ✅ 代码实现，默认关闭 |
| 4 | **MTP output heads** | ✅ 代码实现，默认关闭 |
| 5 | **Sequence packing** | ✅ 代码实现，待长序列训练验证 |

> v0.4.0-fix1 将辅助输出改为显式 `return_aux=True`，训练路径仍会请求 Section/SSF/MTP/Cadence 辅助头；推理默认只返回 logits，避免旧版 tuple 返回导致生成器崩溃。

### 预处理管线全量运行 (2026-07-19~20)

| 阶段 | 数据 | 状态 |
|------|------|------|
| PDMX→token | 253,814 ✓ | ✅ 60s |
| MusicXML→token | 4,135 ✓ | ✅ 283s |
| MIDI→token | ~1.37M ✓ | ✅ 3h15min |
| 结构标注→sec.json | 1,614,654 | ✅ |
| 去重+划分 | 1,605,578 tokens, 15.3B total | ✅ |
| LMDB 迁移 | 运行中 | 🔄 |
| SSF 标注 | 待 LMDB 就绪 | ⏳ |
| Fig 标注 | 待 LMDB 就绪 | ⏳ |

### 验证结果
- Token 语法: 200 抽样 99.5% 通过 ✅
- 钢琴音符保留率: 100% ✅
- 零空文件/损坏文件 ✅

---

## v0.4.X 系列 — 推理链路与 ABC 闭环修复

### v0.4.0-fix1 — 核心推理修复

| # | 内容 | 状态 |
|---|------|------|
| 1 | **推理返回契约**: 默认 Tensor；训练辅助头显式 `return_aux=True` | ✅ |
| 2 | **KV cache**: 修复首次预填充因果掩码；缓存/非缓存 logits 对齐 | ✅ |
| 3 | **Tonic 渲染**: `<Tonic>` 正确参与绝对音高/调号生成 | ✅ |
| 4 | **训练对齐侧信道**: section/SSF/function/Voice/Fig/Cadence/DurSat/measure 注入推理 | ✅ |
| 5 | **框架上下文**: Bar/Tonic/TimeSig/Tempo/Program/Clef/Position/Voice 全部进入 KV cache | ✅ |
| 6 | **框架元数据**: 保留 seed 拍号/速度/Program；禁止内容槽采样框架 token | ✅ |
| 7 | **ABC 闭环**: A3 逐 bar 记录；C→A1 结构修复生效；BFeedback 接入 | ✅ |
| 8 | **VoicePlan**: seed 自动检测、inactive Voice 禁止、框架只生成活跃声部 | ✅ |
| 9 | **Cadence Zone**: token 注入、终止区温度和 marker 记录 | ✅ |
| 10 | **Voice bias**: 恢复为同声部历史/同位置跨声部 attention bias | ✅ |
| 11 | **MusicXML**: 快速路径补齐 forward/backup；双谱表 clef 保底 | ✅ |
| 12 | **Checkpoint**: 默认 weights_only 安全加载与旧 ModelConfig 白名单 | ✅ |

### v0.4.0-fix2 — Voice bias 语义与文档同步（提交 3adcf5ae）

| # | 内容 | 状态 |
|---|------|------|
| 1 | **Voice bias**: `voice_same/samepos` 改为同声部历史/同位置跨声部 attention bias | ✅ |
| 2 | **KV cache**: voice/position 侧信道贯穿预填充与逐 token 解码 | ✅ |
| 3 | **文档同步**: Roadmap 状态、词表 574、Section side-channel、v0.3.4-opt1 状态 | ✅ |
| 4 | **AGENTS 同步**: v0.4.X、vocab=574、Stage3 维护状态、运行时缺口 | ✅ |
| 5 | **包版本**: `pyproject.toml` → 0.4.0 | ✅ |
| 6 | **已知问题**: 新增 v0.4.0 known-issues 文档 | ✅ |

### v0.4.0-fix3 — 第二轮全链路一致性修复（当前工作区）

| # | 内容 | 状态 |
|---|------|------|
| 1 | **KV cache**: 多 token chunk 因果掩码、滚动窗口绝对 RoPE 位置、2D padding mask 对齐 | ✅ |
| 2 | **DurSat/Voice**: Position→后随 Voice 查找，Position/Voice 双位置注入，packed sequence 边界重置 | ✅ |
| 3 | **Stage3**: 每次重试重建 A2/A3，结构修复后重建 harmony/phrases，C fatal 进入重试/中止处理 | ✅ |
| 4 | **内容槽语法**: start/note_pending/velocity_seen/rest_pending 状态机，屏蔽 BOS/PAD/MASK/EOS 与孤立事件 token | ✅ |
| 5 | **ABC 审查**: 钢琴双谱表 Token↔XML 映射、跨声部平行五/八度、真实终止式检测 | ✅ |
| 6 | **C→B 禁令**: 绝对 MIDI 转主音相对 Note_ON，持久 pitch/interval/octave bans | ✅ |
| 7 | **框架兼容**: 多 Program Voice→Program 映射、Motif 首音、Fig per-bar reset、旧 checkpoint behavior_version | ✅ |
| 8 | **回归覆盖**: 228 passed / 45 skipped（CUDA/FP8 项本地跳过） | ✅ |

### v0.4.2-fix1 — 空槽不再凭空生成 Rest（提交 233f06f）

框架在每个 position 为每个声部预留 Voice 槽，模型未出音符的槽原先被补
`<Rest><Duration>`。这既偏离训练分布（converter 只在声部实际发声处产出 token，
其 `<Rest>` 来自源谱显式休止符且不带 Voice 标记），又消耗该声部的时值预算：
`fallback_dur` 最多 4 个 grid 单位，四个凭空的 Rest 就填满 16 格小节，后续
position 全部被 `remaining <= 0` 跳过。

用 `lucy_seed_C_major_4bar` 第一小节回放到槽循环：修复前只生成 3/7 个音符，
修复后 7/7，凭空 Rest 从 10 降到 0。模型自己采样的 `<Rest>` 保留。

---

---

## v0.4.2 系列 — 拍号容量解耦、因果 SSF、情感接线与一致性修复

### v0.4.2-fix36~fix43 — 数据标注质量与普适性（已实施）

> **一句话**：用 music21 自带 MusicXML 跑通全流程，逐条手工核对标注质量，
> 把在 6 首曲子上标定出来的经验参数改为面向任意语料的普适方案。

#### 验证规模

| 阶段 | 语料 | 规模 |
|------|------|------|
| 端到端验证 | music21 corpus 6 首真实钢琴曲 | 319 小节 / 40227 token |
| 普适性验证 | music21 分层抽样（26 目录，14~20 世纪） | 111 首 / 13269 小节 |

抽样避开 bach 偏斜（corpus 654 个文件里 bach 占 410 个，多为四声部康塔塔，
织体与钢琴独奏完全不同）。6 首端到端曲目：
`joplin/maple_leaf_rag`、`bach/bwv846`、`schumann_clara/polonaise_op1n1`、
`schumann_clara/opus17/movement3`、`cpebach/h186`、`schumann_clara/polonaise_op1n3`。

#### 新增：一键端到端管线

`scripts/run_e2e_pipeline.py` — MusicXML → token → LMDB → 5 个标注（SSF /
func / cadence / section / fig）→ 渲染 → 往返检查 → 复杂度分类 → 汇总报告。

```
python scripts/run_e2e_pipeline.py --workdir /tmp/e2e
```

往返 100% 一致（渲染后音高数 = 原始 NOTE_ON 数，6 首分别为
1581/601/856/2272/831/966）。

#### 发现的管线 bug

| 脚本 | 问题 | 后果 |
|------|------|------|
| `classify_complexity.py` | `duration_overflow` 用 `cum_dur` 全局累加（跨声部跨 Position） | 4 声部各满 16 帧就累到 64 必超容量 → 6 首真实钢琴曲 overflow_rate 67%~90%，**100% 被 reject**。改用 `current_pos + dur`（Duration 是从 Position 起算的时值）|
| `annotate_sections_v2.py` | Viterbi 末段无长度约束 | 末段可只有 1 小节（MIN_SECTION_BARS=6 失效）→ 强制 `n - i >= min_bars` |
| `generate_ssf.py` / `annotate_function.py` | 进度文件路径硬编码 `/root/autodl-tmp` | 非 AutoDL 环境无权创建目录 → 脚本崩溃。改为 `CHOPINOTE_PROGRESS_DIR` 可配置，回退 LMDB 同级 `.progress/` |

#### 标注质量修复（fix37~fix41）

**织体判据（`generate_fig.py`）**

| 判据 | 问题 | 修复 |
|------|------|------|
| `_is_alberti` | 只检测「周期 3/4 重复」→ 所有分解和弦都判 alberti（BWV846 94%） | 加三条件：周期内 ≥3 个不同音高 + 上下行均衡 ≥0.7 + 极值音重复 → 88% arpeggio |
| `_is_stride` | 跨小节强拍跳变（本质是和声进行）被误判 | 只统计同一小节内 + 强拍须在低音区 |
| `_is_waltz` | 扁平化后跨小节同 position 合并 → 任何曲都满足 | 按小节判断：首拍单低音 + 后续和弦 + 低音为最低音 |
| 全小节分类 | 「低音 + 和弦」判据需要看到同 position 多个音，per-voice 视角永远看不到 | 合并所有 voice 后分类；`bar_figs` 结构不变（各 voice 填同值），下游 `_compute_fig_ids` 无需改动 |
| 拍号感知强拍 | 硬编码 `pos % 4 == 0`，只在四分音符拍下正确 | 新增 `beat_frames_of()`：每拍 = 16/den 帧（4/4=4、6/8=2、4/2=8），`classify_tokens` 解析 `<TimeSig>` 并按小节传递 |
| `block` | 「存在 ≥3 音同 position」→ 终止段的柱式和弦污染整个窗口 | 按比例：和弦 position 占比 ≥50% |
| `countermelody` | 音高方差在合并所有 voice 后必然命中 | 移除（语义需要区分声部） |

**功能和声（`annotate_function.py`）**

- 模板从「每功能单三和弦」扩展为「调内所有级数」（T: I/iii/vi、SD: ii/IV、D: V/vii°、SDom: 各副属）
- 补小调和弦（i / VI / iv / ii° / v）—— 小调主和弦 i(0,3,7) 原先不在任何模板里
- **beat 级必须用原单一模板**：扩展模板对单拍窗口有害（单拍只有 1~2 个音，相似度趋同 → 479 个 non-func，下游 cadence 从 6 个降到 0~2 个）
- bar 级补 `func_distinct`（本小节出现几种功能）—— 实测没有任何曲子满足「一小节一个和弦」（BWV846 平均 2.76、clara_opus17_mv3 平均 3.34），让语义诚实

**终止式（`annotate_cadence.py`）**

- PAC 与 IAC 都要求主和弦有足够音级：`field[0]` 高只说明「含主音」，不说明「以主音为根音」。实测 clara_opus17_mv3 bar26 pos11 的 `ratio=7.018` 但 `field[0]=0.000`，被误判 PAC（conf 1.3，全曲最高）；clara_polonaise3 bar47 单音 D 被误判 IAC
- PAC 要求大三和弦三个音齐全；IAC 要求活跃音级 ≥3
- 移除 `ratio > 2.5 → PAC` 的 fallback（ratio 只表示分类器对 T 的判定有多确定，与「是否含主音根音」无关）
- 调用方跳过空类型，不产出 `type=''` 的终止式

**主音提取（`chopinote_dataset/converter.py`）**

- `KeySignature.asKey()` 只看升降号数量，**永远解析为大调**；3 个升号 → A 大调，但升 f 小调同样是 3 个升号
- 实测 `cpebach/h186`：标注主音 A，music21 `analyze('key')` 判 f# minor，末小节是 F#-A-C#（升 f 小三和弦）
- 修法：用 `analyze('key')` 校正，但**只在同调号、不同模式（关系大小调）时采纳**，避免统计估计在调性模糊的曲子上判错。其它 5 首主音不变

**C 层指标（`chopinote_abc/metrics.py`）**

- `syncopation_ratio` 统计所有 `<Position>` token，但 A1 框架每小节发出全部 position → 弱拍占比恒为 0.75 > 0.35 → 恒返回 0.0。改为统计**有音符起音**的 position，并改用「拍内偏移量」而非「是否弱拍」（实测 4/4 曲目弱拍起音占 0.52~0.66，6/8 只有 0.137，简单阈值无区分度）
- 依赖已删除 `<Chord>` token 的 3 个指标（chord_melody_alignment / progression_validity / harmonic_rhythm）恒返回 0.5 → 诚实跳过
- `melodic_contour` 判别力不足（同曲相邻段 0.594 vs 跨曲目 0.529，差距 0.065）且归一化基准随长度变化 → 跳过
- `compute_all_metrics` 支持 `seed_tokens`；指标失败不再填 0.0 伪装。指标数 27 → 23

#### 普适性改造（fix42~fix43）

**移除过拟合的调外音级规则**（fix37 在 6 首上验证的「含升降号 → 判 SDom」）：

| | T | SD | D | SDom | non-func |
|---|---|---|---|---|---|
| 规则开 | 14% | 8% | 9% | **44%** | 24% |
| 规则关 | 28% | 18% | 18% | 12% | 24% |

SDom 从 12% 涨到 44% 成了最大单一来源 —— 副属和弦在真实音乐里远没这么常见。
原因是门槛 0.3 偏低（全语料调外值中位数 0.5，72% 的小节被判「含调外音」）。

**平局检测**：余弦相似度在稀疏向量上会给出完全相等的分数，实测 23.6% 的
小节出现平局 —— 这是真实的音乐歧义（如 Cm7 既是 i 也是 V7/IV），判
non-func 比任选一个诚实。同时发现 `RATIO_THRESHOLD` 在 1.02~1.05 是平坦区
（non-func 25.6% vs 26.6%），**之前在 6 首上「扫」出 1.05 是虚假的精度**。

**Markov 转移概率严重失真**：原值凭乐理直觉手写（「副属必然解决到属」→
SDom→D = 0.80），实测只有 0.21（最大偏差 0.59）。改为实测分布，并降低
`_MARKOV_WEIGHT` 0.2 → 0.1（实测 0~0.1 区间分布完全相同）。

**语料自校准**（新增两个函数，让任意语料自己定参数）：

```python
stats = calibrate_from_corpus(all_ssf, keep_nonfunc_frac=0.3)
RATIO_THRESHOLD = stats['ratio_threshold']

mk = calibrate_markov_from_corpus(all_ssf)
MARKOV_TRANSITION = mk['transition']
```

**审查后确认无需改动的阈值**：`_is_alberti` 均衡 0.7（实测 p50=0.69，恰好
在中位数）；IAC 活跃音级 ≥3（实测分布 1 个 38% / 2 个 30% / 3 个 26%，清晰断点）；
`block` 占比 0.5（连续敏感参数，语义依据是「一半以上 position 是和弦」）。

**waltz 阈值缺少统计依据**：全语料只有 158 小节（1.2%）通过前置条件，
最终产出 52 个 waltz 小节（0.4%）—— 保留判据但注释标注了样本量与局限。

#### 已知遗留

- `m29 的 C-F-G` 判 non-func（C7 省略三音与七音，纯音级上信息不足）
- 段落边界受 `MIN_SECTION_BARS=6` 约束；BWV846 的 bar33 PAC 落在全曲最后
  一个小节（末段长度 1），任何 `min_bars > 1` 都会排除它 —— 这是终止式本身
  在乐曲末尾，不是「终止段被并入前段」，不放宽
- 111 首抽样仍是小样本；真实语料的风格分布可能完全不同，三个自校准函数的
  作用就是让目标语料自己定参数

#### 验证

`tests/test_audit_fixes_round4.py` 增至 43 项（新增 15 项覆盖 fix36~fix43）。

**550 passed / 45 skipped / 0 failed**。
e2e：319 小节 / 40323 token / 36 段落 / 57 终止式 / 往返一致。


### v0.4.2-fix2 — 拍号容量解耦：固定十六分 position（已实施）

### 问题（历史记录）

`converter.quarter_per_position = 4.0 / grid_size` 把 position 时值与 token
数量绑在一起，隐含"一小节 = 4 quarter"。因此无论 `grid_size` 取多大，
长于 4/4 的拍号都会截断：

| grid_size | 每 position | 4/4 需要 | 6/4 需要 | 4/2 需要 |
|---|---|---|---|---|
| 16 | 十六分 | 16 ✓ | 24 ✗ | 32 ✗ |
| 32 | 三十二分 | 32 ✓ | 48 ✗ | 64 ✗ |
| 64 | 六十四分 | 64 ✓ | 96 ✗ | 128 ✗ |

受影响拍号：`5/4` `6/4` `3/2` `4/2` `9/8` `12/8`。converter 与 build_framework
两侧都截断，所以不是训练/推理不一致，是能力限制。

> 注：曾误判"grid_size=32 即可覆盖全部拍号"，原因是把 position 数量与
> position 时值混为一谈。该次改动全部回滚后按下面的解法重新实施。

### 解法（已实施）

三件事解耦：

```
quarter_per_position = 0.25          # 固定十六分音符，不随 grid 变
grid_size = 32                       # 只控制 Position/Duration 词表大小
bar_capacity = num * 4 / den / 0.25  # 按拍号算：4/4→16, 6/4→24, 4/2→32
```

| 改动 | 位置 |
|------|------|
| `REMITokenizer.bar_capacity()` 静态方法 | tokenizer.py |
| qpp 固定 0.25 | converter / renderer / fast_converter / roundtrip_test |
| grid_size 默认 16→32，vocab 574→606 | tokenizer / config / config.yaml |
| B1 三个 ban 函数加 `bar_capacity` 参数（省略时回退 grid_size） | decision.py |
| 生成循环按 TimeSig token 更新容量 | generate.py |
| 框架 position 数与 A3 bar_fill 按拍号算 | database.py |
| DurSat 桶 17→33，上限跟随 grid_size | config / dataset / model |
| 34 处显式 grid_size=16 实例化同步 | 全仓 |

### 验证

- 14 个拍号的 bar_capacity 全部正确（4/2→32 刚好用满）
- converter 端到端：6/4、4/2、12/8、5/4、9/8 的每个音符都保留，position 不截断
- 6/4 roundtrip：6 个四分音符铺满 6 quarter
- 变异检验：把 qpp 改回旧公式，6 个测试准确失败
- `tests/test_time_signature_capacity.py` 28 个测试

### 代价

- vocab 574→606，旧 checkpoint 失效
- Position/Duration 语义变化，**LMDB 语料需全部重新标注**
- DurSat embedding 17→33 桶

---

### v0.4.2-fix3 — 架构说明书提取中发现的两处回归修复（已实施）

撰写 [`ARCHITECTURE.md`](ARCHITECTURE.md)（论文式系统架构说明书，5 个并行只读提取
代理逐文件核对公式/常量/行号）时发现并修复：

| # | 缺陷 | 修复 |
|---|------|------|
| 1 | **position_ids clamp(0,15)**（v0.4.2 grid 32 遗留）：Position 16-31 被压到 15，破坏 6/4、4/2 等长拍号的 voice_samepos 判定 | `model.py` 新增 `max_grid_position = tk.grid_size - 1`，clamp 改用它 |
| 2 | **use_dramatic_curve 启用即 NameError**（v0.4.1 接线引入）：dramatic_curve 块引用不在 `_stage3_generate_once` 作用域的 `form` | `form` 加入签名（默认 'free'），两处调用点传入 |

回归测试 `tests/test_v042_audit_fixes.py`：提取真实 dramatic_curve 代码块在 5 种
form 下执行（form 缺失必然 NameError，功能级非空转）+ AST 验证签名与调用点 +
clamp 源码断言 + torch 执行级断言（无 torch 环境跳过）。变异检验：form 移出签名
→ AST 测试失败。

提取还发现约 15 处**未修复**的缺陷/死代码（sections_v2 陈旧 token ID、
VoicePitchTracker 不喂框架 token、adjustments 恒空、diversity 恒 0.3 等），
完整清单见 ARCHITECTURE.md §8.2，待排期。

### v0.4.2-fix4 — 同步规范文件与测试配置的过时词表（已实施）

v0.4.2 已把 position 固定为十六分音符、grid 16→32、vocab 574→606，但规范
文件与测试仍停留在旧值。

规范文件：
- `AGENTS.md` / `CLAUDE.md`：vocab 574→606、grid_size 16→32；补充关键约束
  「grid_size 只界定 Position/Duration 词表上界，小节容量由 bar_capacity
  (拍号) 决定」，避免再被误读为"一小节 32 格"。
- `dataset.py` 描述由 `.sec.json` 改为 LMDB(v5) + sidecar 兼容路径。
- `renderer` 提速倍数按代码注释改为 ~100x（原 54000x 无代码依据）。
- ABC 引擎接线状态更新为 v0.4.1 已接入、开关默认 off、CLI 尚未传 gen_params。

测试配置（关键）：
- `tests/conftest.py` 的 tokenizer fixture 由 grid_size=16 改为 32。原 fixture
  让测试在验证一套生产已不使用的配置 —— vocab 断言 574 因此"通过"，实际
  掩盖了与生产配置的偏离。
- 连带修正 7 处写死的 574→606，以及 `scripts/smoke_test_8192.py` 的期望
  logits 形状。

验证：把 fixture 改为 32 后，受影响测试由 2 处断言失败变为全部通过。

### v0.4.2-fix5 — 修正 CI 失败的 converter 默认 grid_size 断言（已实施）

CI 的 full job 在 `fedee43` 之后持续失败（约 46s）。根因是该提交把四个
converter 的默认 grid_size 由 16 改为 32，但测试里的默认值断言未同步：

- `MusicXMLToREMI` / `PDMXToREMI` / `MIDIToREMI` / `FastMIDIToREMI` 现在默认
  grid_size=32，而 `test_smoke.py` 的 4 处 `conv.grid_size == 16` 与
  `test_midi_and_loss_mask.py` 的 `PDMXToREMI().grid_size == 16` 仍在断言旧值。

说明：`3a4729e` 时默认值确为 16，断言 16 故通过；改默认值的那次提交未连带
更新测试，失败自此引入，与后续文档提交无关。

保留未改的 16：`MIDIToREMI(grid_size=16)` 是显式传参，断言 16 正确。

验证：本地装 CPU torch 复现 CI full job，302 passed / 45 skipped。

### v0.4.2-fix6 — 全局一致性审查修复（已实施）

静态全局审查（3 个并行只读代理：一致性 / git 历史与设计理念 / CI 配置）后
修复的 8 项，按危害排序：

| # | 缺陷 | 后果 | 修复 |
|---|------|------|------|
| 1 | **`process_midi_file_fast` 默认 `grid_size=16`**，唯一生产调用方 `run_fast_preprocess.py:227` 不传参 | MIDI 语料（占 85%）按 grid-16 生成，ID 在 grid-32 词表里含义全错（`<Duration 1>`=326 被读成 `<Note_ON 53>`、`<Voice 0>`=193 被读成 `<Program 80>`）；`train.py` 的 `max_id < vocab_size` 断言因 573 < 606 **照样通过**，属静默数据损坏 | 默认改 32 |
| 2 | `validate_generation._positions_for_time_sig` 用 `num * grid_size // den` 当容量 | grid≥16 后所有拍号都返回 grid_size，4/4 的时值溢出校验**完全失效**；CLI 三个入口调用 | 改用 `bar_capacity_for` |
| 3 | `roundtrip_test.extract_all_from_score` / `evaluate_roundtrip` 默认 grid=16 | Position≥16 被压到 15，保真度报告失真 | 默认改 32 |
| 4 | **`bar_capacity` 是 `@staticmethod` 且 `grid_size` 默认 32** | `REMITokenizer(grid_size=16).bar_capacity('6/4')` 返回 24，但该实例没有 `<Position 16>` | 改实例方法，默认取 `self.grid_size`；保留 `bar_capacity_for` 静态版 |
| 5 | **`dur_sat_buckets` 与 `grid_size` 隐式耦合**：dataset 用 `REMITokenizer().grid_size`，model 用 `ModelConfig.dur_sat_buckets - 1` | 两者只是碰巧相等；加载旧 checkpoint（17 桶）配 grid-32 数据会静默越界 | 三处统一从 `ModelConfig` 推导 + `__post_init__` 断言 `dur_sat_buckets == grid_size + 1` |
| 6 | `decision.py` 三个 ban 函数 `grid_size: int = 16` 默认值 | 省略参数时 `range(1, grid_size+1)` 只枚举 Duration 1..16，Duration 17-32 **永不进禁集**，可采样出越界时值 | 默认改 `None` → 从 `tokenizer.grid_size` 推导 |
| 7 | `affect._compute_energy` 用 `p < 16` 硬上界 | Position 16-31 不计入 syncopation，6/4、12/8、4/2 小节后半段统计失真 | 改用 `p % 4 != 0`（拍位与拍号无关） |
| 8 | `tests/test_time_signature_capacity.py` 的 `importorskip('music21')` 在**文件中间** | 无 music21 时整文件 28 个测试全跳过，含前 22 个纯 Python 契约测试；CI `contracts` job 只有 pytest，这些从不执行 | 改为 `@requires_music21` 标记仅用于 2 个端到端测试 |

**新增 `tests/test_defaults_contract.py`（20 项）** —— 把散落 5 处的默认值
收敛成单一真值表，任何 grid/vocab/桶数变更都显式失败并指出待改处。
特别固化了 `dur_sat_buckets == grid_size + 1` 这条此前无人断言的契约。
变异检验：把 `process_midi_file_fast` 默认改回 16 → 2 项立即失败。

**CI 完善**：`contracts` job 纳入默认值契约测试（+0.6s）；两 job 加 `cache: 'pip'`
（省 15-20s）；`full` job 末尾显式报告 CUDA-gated 跳过数（39/43 在
`test_fp8_linear.py`，CI 上 FP8 功能覆盖为零，曾隐在"绿色"里）。

**审查发现但未修复**（记录待排期，详见 ARCHITECTURE.md §8.2）：
`classify_complexity.py` 仍按 grid-16 建表、`annotate_sections_v2.py` 硬编码
grid-16 token ID（段落边界实际由力度记号触发）、`scripts/audit_fig_func_sample.py`
的 `range(16)` 漏修、129 个死 `<Program N_M>` token（占词表 21.3%）、
SSF 训练目标塌缩为 5 个 func 模板（12 维连续表示名存实亡）、
48 小节框架在 4/4 就溢出 4096 上下文。

### v0.4.2-fix7 — 四声部拆分的手别归属修复（已实施）

用户质疑「钢琴到底要不要分四声部」时核查 `_split_to_four_voices`，确认
**方向对但实现有硬伤**：单音位置一律塞进 V0，手信息丢失。

两个真实缺陷：

| # | 缺陷 | 后果 |
|---|------|------|
| 1 | `n <= 1` 短分支写死 `merged[i] = (..., 0, ...)` | **只有左手低音的位置被标成女高音 V0**。钢琴谱里左手长音、右手休止的位置不少见，这类位置的声部语义全错 |
| 2 | 单 sub 多音走 `v = rank` | 左手和弦 C3-E3-G3 会占满 **V0/V1/V2**，把女高音/女低音用在低音上；`voice_samepos` 偏置与按声部累计的 DurSat 都建立在错误归属上 |

根因：`sub` 字段是「同一 program 内第几个 part」（`part_program_map`），
对标准钢琴双谱表恰好 0=右手/1=左手，但对单谱表、多轨、单手片段不成立。
旧实现既没用好 sub，也没在单 sub 时参考音区。

修复：先按各 sub 的整体音区中位数判定它扮高音手还是低音手，再在手内分配：
- 单音 → 高音手 V0 / 低音手 V3（单 sub 时以中央 C 为界）
- 单 sub 多音 → 整体定位到对应声部对（高音 V0/V1，低音 V3/V2），
  最低音拿边界声部，多余音并入第二声部（不再溢出到另一端）

新增 `tests/test_voice_split_semantics.py`（18 项）：单音手别归属、双 sub
和弦按手而非按音高 rank、单 sub 低/高音区和弦不越界、溢出合并、全音合法声部。
变异检验：把单音改回硬编码 V0 → 2 项立即失败。

验证：340 passed / 45 skipped（较修复前 +18）。

### v0.4.2-fix8 — 预留和声色彩空间接口（只预留，未实现）

用户规划的三层和声表示中，第二层「和声色彩空间」（参考 colorharmony.cn /
B站「色彩和声工作室」：把和弦映射到三维色彩空间，用张力与温度描述）目前
只需预留结构，不在本轮实现。

预留内容：
- `ModelConfig`: `use_harmony_color=False` / `harmony_color_dim=0` /
  `harmony_color_loss_weight=0.1`
- `model.py`: `dim>0` 时才创建 `harmony_color_proj = Linear(dim, d_model)`；
  `forward` 新增 `harmony_color` 参数并注入
- 契约测试 2 项：默认配置下模块不存在且参数量增量为 0；启用后增量恰为
  `dim × d_model`，传/不传输入都不崩

**关键不变量**：默认 `dim=0` → 零参数、零行为变化、旧 checkpoint 完全兼容。

未确认项：该理论的三维轴定义（张力/温度/方向的确切公式）。站点数据里有
`consonance`/`direction(rad)`/`temperature`/`staticTension`/`lowerPole`/
`upperPole` 等字段，暗示可能是柱坐标，但**未经证实**，实现前需确认。
详见 ARCHITECTURE.md 附录 D。

### v0.4.2-fix9 — 因果滑动 SSF 核心算法（已实施）

旧实现先统计整段/整小节的音符直方图，再 `fields[start:end] = value` 平铺给
段内每个 token。于是位置 t 的输入包含 t 之后才出现的音符 —— 对自回归 LM
等于把答案贴在题目旁边：训练 loss 虚低、学不到和声规律，推理时没有"未来
音符"可统计则分布完全失配。这是训练期信息泄露，不是性能问题。

新增 `scripts/generate_ssf.py::compute_ssf_causal()`，按确认的规格实现：

```
SSF[t] ∈ R^36 = concat(Tonic[t], Local[t], Beat[t])
窗口 [边界, t] 闭区间（含 t）
统计「在响」音符（onset ≤ t 且 onset+dur > 边界）
权重 = 音符在窗口内的实际响时长（延音跨小节切开，各段各算）
归一化 = 概率分布，空窗口 → 均匀 1/12

Tonic[t] 段首→t，段末归零
Local[t] 小节首→t，小节末归零（绝对值，非 delta）
Beat[t]  拍首→t，拍末归零
         每拍帧数 = round((4/den)/0.25)：4/4→4, 6/8→2, 4/2→8
```

实现中修掉两个真实的因果漏洞：

1. **同帧 token 无法区分先后**。BOS / `<Bar>` / `<Position 0>` /
   `<Note_ON 0>` 全映射到全局帧 0，导致 BOS 能"看到"自己之后出现的音符。
   解法：引入 token 序位作次序判据（`note_tok_i > tok_limit` 才排除）。
2. **未完成音符的依赖**。音符要等 `<Duration>` 才能确定时值，序列在此处
   截断会使该音符消失，同一前缀在不同长度序列里算出不同 SSF —— 本身就是
   对未来的依赖。解法：对未完成音符按「至少响 1 帧」兜底。

测试 `tests/test_ssf_causal.py`：因果性（截断后半段前缀逐位不变）、随光标
推进而变化、36 维形状、三段各自为合法概率分布、空窗口均匀分布、三粒度归零
边界、6/8 每拍 2 帧、延音跨小节两边都算在响。

变异检验：移除 token 序位判据 → 因果性测试立即失败。

### v0.4.2-fix10 — SSF 接线到 dataset 与模型（已实施）

把 v0.4.2-fix9 的因果算法真正接到训练路径上：

1. `dataset.py`：新增 `_build_ssf_causal()`，从 token 序列现场累积计算，
   取代旧的 `_build_ssf_from_func_ids(func_bar_full)` 查模板展开。为什么现场
   算而不读标注：保证训练/推理走同一份代码路径，避免两侧实现漂移，也省掉
   一次 350GB 数据往返。代价由文件级缓存抵消（key 用内容哈希而非 `id()`，
   避免对象释放后 id 复用导致串味）。
2. `config.py`：`ssf_dim` 12 → 36。旧值只承载一路，且值是 5 个 func 模板；
   36 = Tonic / Local / Beat 各 12 半音。
3. 模型侧 `ssf_proj` / `ssf_reconstruction_head` 随 `ssf_dim` 自动变为 36 维。

新增 4 项接线测试：dataset 返回 (T,36) 且与直接调用一致、缓存命中、
`ssf_dim==36` 且 `ssf_proj.in_features==36`、`forward` 吃下 36 维 SSF。

### v0.4.2-fix11 — 推理侧改用同一套因果 SSF（已实施）

推理侧原本按小节平铺：`ssf_fields = [ssf_by_bar[bar_ids[i]] ...]`，与本轮
修掉的训练侧泄露同源——整小节一个值，而不是随光标滑动。

改为对当前完整前缀调用与训练完全相同的 `compute_ssf_causal`，取最后 n 个。
推理侧天然因果：`all_tokens` 就是 x[0..t]，现场累积必然只看过去。

保留双重兜底保证生成不中断：`ssf_dim != 36`（旧 checkpoint）或算法异常
→ 退回原 per-bar 路径。

新增 parity 测试：模拟推理路径（前缀取尾段）与训练路径（整序列）对比，
在 n=1/3/8 三种截断下都必须逐位一致。这是硬性要求——两侧不一致的话，
模型训练时学到的条件分布与生成时看到的不同，等于白训。

### v0.4.2-fix12 — SSF 变化率 Δ 的特征验证（无模型分析，未接入）

GPT 建议引入「和声运动轨迹」，落到本项目即 SSF 逐帧差分。在接入模型前，
先用纯数据分析回答「Δ 有没有独立信息量」——这是不需要训练的验证。

**核心发现：lag 的选择决定成败。**

| Δ 定义 | 全零行 | 与 SSF 相关 | 判定 |
|--------|-------|------------|------|
| 相邻帧 t-1 | **72.5%** | +0.173 | ❌ 不可用 |
| **一拍前 t-4** | **12.5%** | +0.342 | ✅ **推荐** |
| 两拍前 t-8 | 4.4% | +0.424 | 开始冗余 |
| 一小节前 t-16 | 6.7% | +0.421 | 开始冗余 |

**为什么 t-1 不行**：SSF 是累积分布，相邻帧只在「有新音加入」时变化，
其余 72.5% 的帧 Δ 恒为零 —— 特征大部分时间在说"没变化"。

**逐粒度 |Δ|（lag=4）**：Tonic 0.006 / Local 0.024 / **Beat 0.069**。
Beat 约为 Tonic 的 11 倍，说明接入时信息主要来自 Beat/Local，
Tonic 的 Δ 可省略 → 建议形态 36 + 24 = 60 维。

新增 `scripts/analyze_ssf_delta.py`：五项分析（冗余性/稀疏性/三粒度区分度/
结构敏感性/lag 扫描），可复现。

**边界**：本分析只能回答「Δ 有无信息量」，不能回答「接入后对生成质量有无
帮助」——后者必须有训练好的模型。因此**本轮只做分析，不实现接入**。

样本仅 2 个真实 4 小节 + 1 个合成序列（936 token），结论为方向性参考，
重标注后应用真实语料复验。详见 ARCHITECTURE.md 附录 E。

### v0.4.2-fix13 — AffectCalculator 12 个死参数接线（已实施）

`AffectCalculator` 算出每小节 8 维情感色彩，`apply_affect_bias()` 映射成
13 个生成参数。但实测 **13 个里只有 `temperature` 真正生效**（generate.py
引用 54 次），其余 12 个零引用——算完就扔，8 维分析做了约 95% 的计算只用
到 1/13 输出。

新增 `chopinote_abc/affect_wiring.py`（约 300 行），把 12 个参数接到 logits：

| 参数 | 来源维度 | 接法 |
|------|---------|------|
| major_key_bias | brightness | 大调音级的 Note_ON 加分 |
| dissonance_tolerance | tension | 不协和音程的惩罚强度 |
| tonic_field_strength | stability | 偏离主音的惩罚 |
| modulation_allowance | stability | `<Tonic>` 变更偏置 |
| density_ceiling | energy | 音符数接近上限时压制 Note_ON |
| rest_penalty | energy | `<Rest>` 偏置 |
| register_bias_low/high | warmth | 低/高音区倾向 |
| harmonic_rhythm | depth | 和声变化频率约束 |
| step_bonus / leap_penalty | motion | 级进加分 / 大跳惩罚 |
| cadence_strength | closure | 终止区收束 |

**实现中发现的关键问题**：`AffectBias` 的字段是**绝对参数值**
（如 `rest_penalty=1.25`、`density_ceiling=10.0`），不是偏置增量。第一版
直接当增量用，导致中性情感也产生非零影响、改变默认生成行为。修正为
「当前值 − 中性基准值」的偏离量，并把这条不变量写成测试。

同时修复两处连带缺陷：
- `tonic_field = [0.5]*12` 硬编码（generate.py）→ 改为从本 bar 音级直方图
  真实计算。此前 stability 维度恒定不变、信息为零。
- CLI 两个 stage3 调用点**均不传 `gen_params`**，导致 v0.4.1 的 7 个 ABC
  开关从命令行永远走默认值（全关）。现补 `--affect-bias` 开关并传参。

测试 17 项（tests/test_affect_wiring.py）：
- **中性情感零影响**（最重要的不变量，接入前后默认行为必须一致）
- 逐参数断言「真的改变了 logits」（防"接了但没生效"）
- 方向正确性（warmth↑ → 低音区 > 高音区；brightness↑ → 大三度 > 小三度）
- 偏置有界（单参数不能主导采样）
- CLI 链路完整（开关存在 + prompt_params 转发 + stage3 传 gen_params）

变异检验：让 major_key_bias 失效 → 2 项立即失败。

验证：376 passed / 45 skipped（较上一提交 +17）。

**待验证**：12 个参数的映射公式是设计值，未经实验校准。接线后需逐参数
A/B 测试，负收益的调小或关闭。这需要训练好的模型。

---

### 第四阶段：训练规划（v0.3.4）

> 前面所有阶段的产出汇总后启动训练。不设中间训练版本。

#### v0.3.4-train — 课程训练

> 设计文档: `docs/curriculum_training_v0.3.x.md` (第二~五章)

| # | 内容 | 状态 |
|---|------|------|
| 1 | **CurriculumSampler**: 按 phase 从指定 Level 池均匀采样, 数据池叠加不退出 | ❌ |
| 2 | **CurriculumConfig**: phase1/2/3_steps, min_phase_steps, gate_eval_interval | ❌ |
| 3 | **Gate 机制**: check_phase_advance() — Phase 1: empty_bar<1%/overflow=0; Phase 2: cadence>0.7/voice_crossing<2% | ❌ |
| 4 | **三阶段训练**: 语法期 40K(L1+L2 纯钢琴) → 结构期 50K(L1-L4) → 精炼期 30K(L1-L5) | ❌ |
| 5 | **DPO 闭环**: 每 5000 步 eval generation + C 评分 + DPO 自动触发 | ❌ |
| 6 | **灾难性遗忘防护**: 简单数据永不退出, Phase 升级时数据池叠加 | ❌ |

---


### v0.4.2-fix14 — 动机变形按「段 × 段内阶段」规划（已实施）

动机变形原本在开篇算一次就固定，存在三个缺陷：

1. **`bar_in_section` 写死 0** —— `select_development_action` 在
   `progress = 0/total < 0.1` 时恒选 `statement`，返回 `transform=None`，
   代码再 fallback 到 `inversion`。于是 `DEVELOPMENT_STRATEGIES` 那张
   5 策略表（fragment/sequence/inversion/diminution/interval_expand/
   retrograde 加权随机 + 移调范围）被**完全绕过**，全曲恒定倒影。
2. **整曲只算一次** —— 段落切换后不更新，段落之间本该用不同策略
   （呈示原形 / 发展变形 / 再现回归）。
3. **`action.transpose` 取到了但从未使用** —— `restatement` 策略的
   属调重申（+7 半音）永远不生效。

修复为按「段 × 段内阶段」规划：

| 阶段 | 位置 | theme/recap/coda | development |
|------|------|------------------|-------------|
| 0 呈示 | 段首 5% | statement（原形） | statement（原形） |
| 1 发展 | 段中 50% | restatement（原形 + 属调 +7） | 加权抽变形算子 |
| 2 收束 | 段末 95% | closing（fragment） | climax / closing |

实测（16 小节段）：

```
theme1        bar 0  transform=None        transpose=0   guide=0.6
              bar 8  transform=None        transpose=7   guide=0.4
              bar15  transform=fragment    transpose=0   guide=0.15

development   bar 0  transform=None        transpose=0   guide=0.6
              bar 8  transform=sequence    transpose=0   guide=0.35
              bar15  transform=fragment    transpose=0   guide=0.15
```

引导强度随阶段推进衰减（呈示 0.6 → 收束 0.15），符合「先确立、后自由」的直觉。

测试 10 项（tests/test_motif_planning.py）：
- 根因回归：`bar_in_section=0` 恒选 statement（钉住解释为什么修前只有 inversion）
- 发展段能产出策略表定义的全部 6 种变形算子
- 非发展段中段正确走 restatement 属调 +7
- 段末正确 fragment
- **同段三阶段选择必须不同**（修前完全相同）
- 引导强度随阶段衰减
- 源码级断言：无写死 `bar_in_section=0`、`transpose` 被实际使用、
  存在 `motif_plan` / `motif_phase_schedule` / `_motif_for()`
- 段落切换与段内阶段切换都替换动机引导

变异检验：`bar_in_section` 退回写死 0 → 源码断言立即失败。

验证：386 passed / 45 skipped（较上一提交 +10）。

**待验证**：策略表的权重（fragment 0.25 / sequence 0.25 / …）是设计值，
未经实验校准。修复让功能可用，但「哪种变形更好」需训练后的模型验证。

### v0.4.2-fix22 — 补齐 SSF 测试盲区 + 性能优化（已实施）

审查 fix21 的测试覆盖时发现四个盲区，其中两个是真实缺口、一个测试本身太弱。

#### 测试覆盖盘点

| 测试项 | fix21 后状态 | 本次 |
|--------|-------------|------|
| 转调音高坐标一致性 | ⚠️ 有但断言无效 | **重写精确断言** |
| 多段落 TonicField 重置 | ⚠️ 只测 2 段 | **加 3 段用例** |
| 缓存碰撞 | ✅ 有 | 保持 |
| 长序列性能 | ❌ 完全没有 | **新增 2 项** |

#### ① 转调测试的断言几乎没有效力

原实现：

```python
assert last[0] > 0 and last[4] > 0 and last[7] > 0
assert sum(last) == pytest.approx(1.0, abs=1e-6)
```

第二条恒真（`_hist` 内部已归一化），第一条也几乎恒真。变异检验证实：
把主音换算移除后，**这条测试仍然通过**。

新增 `test_cross_tonic_pitch_class_mapping_exact`：C 段只弹 C-E-G，
转 G 段一个音都不弹，断言最后 TonicField 精确落在音级 **5/9/0**
（相对 G 主音），且音级 4/7 必须为 0（那是未换算的错误痕迹）。

#### ② 多段落只测了 2 段

2 段容易漏掉「第三段之后不再重置」这类边界。新增 3 段（C→G→D）用例，
逐段断言段首 TonicField 为 `[1.0, 0, ...]`。另加 LocalField 每小节重置
与段落边界无关的用例。

#### ③ 完全没有性能测试

实测 `compute_ssf_causal` 是 **O(T·N)**：

| 小节 | token | 耗时 | µs/token |
|------|-------|------|----------|
| 16 | 1009 | 0.175s | 174 |
| 32 | 2017 | 0.635s | 315 |
| 64 | 4033 | **2.509s** | **622** |

token 翻倍，单 token 耗时也翻倍。训练时每个样本都要算一次（有缓存，但
cache miss 时是这个成本），会成为数据加载瓶颈。

**优化**：按 onset 排序 + 二分查找收窄候选区间。窗口
`[win_start, t]` 内仍在响的音符，其 onset 必然满足
`win_start - max_dur <= onset <= t`，用这两个边界二分，跳过绝大部分
旧音符。

优化后：

| 小节 | token | 优化前 | 优化后 | 提升 |
|------|-------|--------|--------|------|
| 16 | 1009 | 0.175s | 0.082s | 2.1x |
| 32 | 2017 | 0.635s | 0.291s | 2.2x |
| 64 | 4033 | 2.509s | **1.031s** | **2.4x** |

TonicField 窗口覆盖全曲，所以仍随曲长超线性增长，但常数显著下降。

新增 2 项性能测试：32 小节须在 5s 内完成；token 翻倍时耗时增长不得超过
6 倍（O(T²) 的可接受上界），防止将来退化成完全不可用。

#### 验证

新增 6 项测试（共 14 项）。变异检验：移除主音换算后，
`test_cross_tonic_pitch_class_mapping_exact` 立即失败（原弱测试不会）。

### v0.4.2-fix24 — 修复 CI 的 5 个失败（误用不存在的 self.tokenizer，已实施）

上一次推送后 CI 的 full job 失败，5 个测试报
`AttributeError: 'TokenDataset' object has no attribute 'tokenizer'`。

根因：`TokenDataset` 从未在 `__init__` 里设置 `self.tokenizer`（各处都是
临时创建 `REMITokenizer` 实例），而 fix21/fix23 想当然用了它。

| 位置 | 后果 |
|------|------|
| `_section_start_bars_for` | 直接抛 `AttributeError` |
| `_build_ssf_causal` | `getattr(...,None)` **静默退化**成默认值（grid=32、拍号 4/4）——`<TimeSig>` 识别实际从未生效 |

修复：两处改为方法内部显式创建 tokenizer；补 3 个 `_Fake` 类缺失的方法。
新增 2 条回归测试（AST 禁止运行时 `self.tokenizer`；裸对象上也能工作）。

### v0.4.2-fix35 — gen-audit 补充审查：2 个 P0 + 6 个 P1（已实施）

第五个子代理（推理/生成链路）的报告。**8 条全部成立**，其中 2 条是
「测试全绿但生成会错」。

#### P0-1 段切换的结构状态被 `enable_c_feedback` 门控

```
section_idx += 1                              ← 门控外
if ... and gen_params.enable_c_feedback:
    _apply_section_c_feedback(...)
    current_section = a1.sections[...]        ← 门控内
    bar_in_section = 0
    section_token_buffer = []
```

关掉 C 反馈做消融时：`section_idx` 已指向下一段而 `current_section` 仍是
上一段 → `bar_in_section` 持续累加越过 `current_section.bars` →
`in_cadence` 恒真（整段被当终止区，温度永久被压）、`apply_zone_temperature`
用错段、`section_token_buffer` 永不重置（a3 段快照混段）。

修复：结构状态移出 C 反馈门控（它们不属于 C 反馈）。

#### P0-2 采样前无 all-(-inf) 守卫

状态白名单 + `hard_bans.merge_all()` + `voice_full` + `c_octave` + `leap` +
`crossing` + 候选级平行，**七路掩码叠加**后没有任何「至少留一个合法 token」
的兜底。`top_k` 也救不回来（全 -inf 时 `vals[:, -1:]` 本身是 -inf）。
softmax 出 NaN → `multinomial` 抛 RuntimeError，整曲崩溃。

修复：加守卫回退到状态白名单 + NaN 概率保险。
（守卫里**不能**重新调 `_flush_pending()` —— 那一刻 `uncached_tokens`
已被消费空，会抛 RuntimeError。）

#### P1-1 变拍号时 `<Bar>`/`<Tonic>` 的 BeatField 不一致

一次性版用 `_sig_of_bar[b]`（本小节**最终**拍号 = 未来信息），增量版在
`<Bar>` 时用当前 `_cur_sig`（上一小节拍号）。实测 6/8→4/2 时一次性给
`[1.0,0,...]`，增量给均匀先验。

修复：按 token 记录当时的拍帧数（因果）。随机变拍号 40 条全部一致。

#### P1-2 连续 `<Note_ON>` 让两实现完全分叉

生成侧 `_content_ids_for_state('note_pending')` **允许在 `<Note_ON>` 之后再
采一个 `<Note_ON>`**，生成流必然出现。一次性版 `pending` 被后一个覆盖
（前一个彻底丢失），增量版两个都进 notes → 实测 4/10 个 token 不一致。

修复：统一为增量口径（每个 Note_ON 立即按 1 帧登记，Duration 更新最后
一个）。修复后 0/10。

#### P1-3 推理侧段落起点漏加 `seed_bar_count`

`a1.sections` 描述生成区，从 0 累加得到相对 bar 号；但传给 SSF 的 tokens
是**含 seed 的完整前缀**，而 `sec_starts` 在 SSF 实现里是绝对 bar 号。
实测：绝对 `[3,5]` → TonicField 0.615；相对 `[0,2]` → 0.541。
训练侧 `dataset.py` 算的是绝对 bar 号 → 训练/推理口径不一致。

#### P1-5 `parallel_fifths` 跨声部 union —— 与已修的 leap 同型

实测 4 声部 × 16 position 单小节：union **中位数 69/121，p90 109/121，
18% 的 trial > 100**。修复：改为返回集合，由调用方施加到当前步 logits
（与 leap / crossing 一致）。

#### P1-4 `bar_cum_dur` 训练/推理口径不一致

推理侧 `max(cum, pos) + dur`，训练侧 `_build_dur_sat_ids` 纯累加。
稀疏织体里 `<Position>` 跳进大于已消耗时值时，推理侧算出的 `remaining`
更小 → 时长约束偏紧。统一为训练侧口径。

#### P1-6 retry 复用被污染的 `gen_params`

`_stage3_generate_once` 会原地修改 `gen_params`（`apply_adjustments` /
`apply_c_feedback_to_bans`）。retry 时 `a3/a2/phrase_state` 都重建了，唯独
gen_params 复用同一对象 → 重试的 temperature/complexity 是上一轮漂移后的
值，且 clamp 会让多次 retry 单调收敛到边界。

修复：保存初始快照，retry 前还原。

#### 验证

`tests/test_audit_fixes_round4.py` 增至 22 项（新增 8 项覆盖本轮）。

**529 passed / 45 skipped / 0 failed**。

### v0.4.2-fix34 — 子代理深度审查：5 个并行视角（已实施）

派 5 个子代理并行审查（训练链路 / 推理生成 / 数据管线 / ABC 引擎 / 测试
有效性），逐条实跑核实。**测试全绿但生产代码是坏的** 是这一轮的主旋律。

#### P0-1 推理侧 SSF 恒为均匀分布 —— 36 维条件通道在推理期完全失效

`_build_inference_conditioning`（模块级函数）引用了 `all_tokens`，那是
`_stage3_generate_once` 的局部变量 → NameError 被 `except Exception` 吞掉
→ 走到均匀分布兜底。实测：**216 次 conditioning 调用，SSF 100% 是 36 维
1/12**。而 `use_ssf` / `ssf_dim=36` 是默认配置。

模型训练时看到真实因果三粒度 SSF，生成时看到常数均匀向量 —— 这个 bug
是我 fix23 引入的，测试没抓到是因为 `test_inference_and_training_ssf_agree`
**自己用 `compute_ssf_causal` 手工模拟"推理侧"**，从未调用
`_build_inference_conditioning`（全仓库 grep = 0 命中）。

修复：`all_tokens` → `tokens`（6 处）。修复后与训练侧逐位一致（偏差 7e-9）。

#### P0-2 跳进禁令跨声部污染 —— 把采样分布推成退化状态

`hard_bans.extreme_leap` 是所有声部共用的 set，每个声部每个 slot 按**自己**
的上一音塞 ~82 个 token，且只在 bar 边界清空 → 四个声部 union 后
**118/121**。实测 A/B：

| use_theory_bans | 音符数 |
|---|---|
| False | 61 |
| True | 37（腰斩）|

修复：改为直接改当前步 logits（`_apply_leap_bans`），不留跨声部状态。

#### P0-3 `classify_complexity` 无 `<TimeSig>` 时崩溃

`_bar_capacity_limit` 在函数内赋值但无 `global` 声明 → 是局部变量，
读它会 UnboundLocalError。MusicXML 路径 `converter.py:272` 只有
`if current_timesig is not None:` 才发射 `<TimeSig>`。

#### P0-4 `compute_ssf_from_tokens` 转调未归一化 —— 污染三条链路

`compute_tonic_field` 的换算 `(tonic_pc + iv) % 12 - tonic_pc ≡ iv % 12`，
`tonic_name` 是死参数；`compute_ssf_from_tokens` 把全曲**最后一个**主音
传给所有段落。这正是 fix21 在 `compute_ssf_causal` 里修掉的问题，但
LMDB `ssf` 键的这条路径漏了，污染 `annotate_function` →
`func_*_ids`、`annotate_sections_v2` 的 Tier-3 调性变化检测。

修复：记录每个音产生时的主音，按各自主音归一化。修复后 C 大调段与
G 大调段的场正确区分。

#### P0-5 Viterbi 的 MIN_SECTION_BARS 约束完全失效

回溯时 `boundaries[j] = 1` 标记的是 `back[i]`（上一状态）而非真正分段点，
默认"不切分"分支导致每步都标记。实测：两个强信号相隔 1/2/3/5 小节都能
产出边界（MIN=6）。这会让 `section_ids` 超过 `max_sections=64` →
**训练时 AssertionError 崩溃**。

修复：重写 DP，`dp[i]` 明确为「i 处是边界」的最优值，阈值移入 DP 内部。
修复后间距 <6 时只保留一个边界。

#### P0-6 默认配置显存必然爆炸（3 处 B×T×T 展开）

| 位置 | 问题 | 峰值 |
|---|---|---|
| `_compute_sec_bias` | int64 减法 + `.abs()` 两份同时存活 | **8 GiB** |
| `_compute_boundary_mask_pairs` | float32 三份 | **6 GiB** |
| `_compute_voice_bias` | 先分配再覆盖的 `torch.ones` | 0.5 GiB 浪费 |

默认 `batch_size=32, max_seq_len=4096` → 单行表达式 8 GiB，32GB 卡必然 OOM。
修复：先 `.to(dtype)` 再做差、`.abs_()` 就地、返回 bool。

#### P1 修复（12 项）

| 问题 | 修复 |
|---|---|
| EMA 在 bf16 下完全失效（更新量 < ulp，永久停在初始权重） | 副本存 fp32 |
| 空 DataLoader 无限空转（drop_last 丢弃全部，无日志无报错） | local_step==0 时报错 |
| padding mask 只取第 0 行广播 → 静默上下文丢失 | 按行展开 `(B,1,1,T)` |
| packed 时 voice/position 不按 seq 边界重置 → 训练/推理不一致 | 加 seq_ids 参数 |
| OOM 被捕获后回退到更耗显存的 `_manual_attention`（34 GiB） | OOM 直接 raise |
| packed bool mask → float32 → bf16 双重放大 | `zeros + masked_fill_` |
| `_compute_weighted_loss` 逐元素 `.item()`（26 万次同步） | 一次性 `.cpu().tolist()` |
| 硬编码 Note_ON 区间 197..317（`<Voice>` 被误当音符） | 动态解析 213..333 |
| 拍号表漏 5/8、7/8 | 遍历 `TIME_SIGNATURES` |
| `b1_score < 0.35` 不可达（实际只有 {0.1, 0.75}） | 阈值对齐分布 |
| 训练入口不传 `use_lmdb` → fig/cadence 通道恒为 0 | 加配置字段 + CLI 参数 |
| 候选级声部交叉约束缺失 | 新增 `_apply_crossing_bans` |

#### 测试有效性问题（4 个 P0）

| 问题 | 掩盖了什么 |
|---|---|
| `test_with_section_data` 断言 `or True` + 路径名不匹配 loader | 段落侧信道零有效覆盖 |
| 顺序测试用子串匹配，第一条命中**注释行** | 断言结构上不可能失败 |
| `_Fake` 类带真实类不存在的 `tokenizer` 属性 | "测试和实现犯同一个错误"的温床 |
| `test_complexity_is_not_quadratic` 依赖墙钟计时 | 共享机器上抖动（单独跑通过、全量跑失败）|

最后一个我改为**确定性操作计数**（统计 token×音符数），不再受机器负载影响。

#### 验证

新增 `tests/test_audit_fixes_round4.py` 14 项（端到端 SSF parity、
跨声部污染、AST 级顺序断言、显存中间态、EMA、空 DataLoader 等）。

**521 passed / 45 skipped / 0 failed**。

### v0.4.2-fix31/32 — GPT 第三轮验收：5 项（已实施）

GPT 第三轮给的是**验收标准**，比我上一轮的做法严格。逐条核查后确认：
上一轮我自认为修好的几项，按验收标准**并不达标**。

| 优先级 | 工作 | 验收标准 | 上一轮实际 |
|---|---|---|---|
| P1 | 修复 Packing 降级 | 不允许不同曲目之间注意力泄漏 | ❌ 我的降级方案**恰好造成泄漏** |
| P1 | 重构 B1 候选级约束 | 违规候选在采样前被屏蔽 | ❌ 只是事后标记已生成的 token |
| P2 | Complexity 死参数 | 参数变化产生可测量差异 | ✅ 已达标 |
| P2 | Circular SSF 测试 | 数值级旋转不变性测试 | ⚠️ 无测试 |
| P2 | 复核变拍号 | 中途变拍后坐标和 SSF 正确 | ❌ 只告警，坐标仍错 |

#### ① Packing：降级方案本身就是泄漏（改回不降级）

上一轮我用「超限返回 `None` → 退回普通 causal 路径」规避 OOM。GPT 指出
这会让 packed chunk 里的曲目 A 看到曲目 B 的 token。**实测确认**：

| 场景 | 改 A 段内容后 B 段输出变化 |
|---|---|
| 带 mask（当前修复） | **0.00000000** |
| 不带 mask（对照） | 0.05312308 |

决定性验证：改动 A 段，B 段输出完全不变；对照组明显变化。

**内存洞察**：注意力 scores 本身就是 `B×H×T×T` = 8590M 元素（bf16
17.2 GB），掩码 `B×T×T` = 537M 只占 1/H。**掩码从来不是真正的瓶颈**，
我上一轮把它当成了瓶颈。改用 **bool 掩码**（1 字节/元素）后只需 0.54 GB，
比 float32 省 4 倍，SDPA 原生接受 bool。上限放宽到 1.5 GB 且不再降级。

`model.py` 同步处理：bool mask 必须用 `torch.where(mask, 0.0, -inf)` 转换
—— 直接 `.to(dtype)` 会得到 1.0/0.0，语义完全相反。

#### ② B1：从事后标记改为候选级屏蔽

`constraints.py` 的 `banned_token_ids=[ca[0][0], cb[0][0]]` 返回的是本小节
**已采出**的 token id。事后才知道违规，已经无法屏蔽 —— 等于只做了记录。

新增 `_candidate_theory_bans()`，在**采样前**回答「当前声部若采出音程 X，
会不会与另一声部形成平行五/八度」：

- 上一小节两者音程类 ∈ {7, 0}（五度/八度）
- 另一声部本小节确实移动了（`iw_now != pw`）
- 候选与另一声部当前音构成同一音程类，且**同方向**移动
  （反向是 contrary motion，不算平行）

实测：v1 上行五度(7→14) 时，v0 的同向上行五度候选（7/19/31…）被屏蔽；
保持音、反向进行不被屏蔽；另一声部静止时零误判。

接入采样循环的 `state == 'start'` 分支，位置在 `merge_all()` 消费之前。

#### ③ Complexity：补可测量性验证

上一轮已接线，本轮补验收：logits 级单调性（Rest 概率 0.00312 → 0.00074
随 complexity 升高严格递减）、`complexity=5.0` 完全中性、端到端生成
差异（音符数 20 → 27）。

#### ④ Circular SSF：补数值级旋转不变性测试

4 类数值验证：三组同步旋转 12 种 shift 全部 loss=0；只旋转 Tonic 组
loss=0；三组独立旋转 loss=0；**真正不同的分布 loss>0**（防止退化为常量
损失、梯度为零）。

#### ⑤ 变拍号：从告警改为真正正确

上一轮只发 `RuntimeWarning`，坐标仍然错位。实现**逐小节拍号**：

```
修复前: frame = bar * bar_cap + pos        ← 单一容量，后半段整体错位
修复后: frame = 该小节累计起点 + pos        ← 按小节维护容量与起点
```

`<TimeSig>` 作用于它所在的小节（注意 `<Bar>` 先于 `<TimeSig>` 出现，登记
容量时必须让 TimeSig 覆盖）。

实测：bar1=4/4 时 bar2 起点=32（长音刚结束，TonicField 0.941）；
bar1=6/8 时起点=28（长音仍在响，0.929）—— 与手算一致。

`IncrementalSSF` 同步逐小节化（`_frame` / `feed` / `_compute_row` /
`_recompute_frames` 四处），变拍号下增量与一次性实现**逐位一致**
（此前 8/20 处不一致）。`_beat_frames_of` 提到模块级供两者共用。

#### 附带修复：NameError 运行时崩溃

追 complexity 时发现 fix27 引入的 `_current_program` 初始化引用了
`seed_programs` —— 那是外层 `_stage3_iterative_generate_impl` 的局部变量，
在 `_stage3_generate_once` 里不存在。**任何生成调用都会 NameError 崩溃。**
已改为就地扫描 seed。

#### 验证

新增 `tests/test_gpt_acceptance_round3.py` 18 项执行级验收测试（含端到端
泄漏验证 + 对照组、候选级屏蔽、数值级旋转不变性、变拍号坐标）。

**506 passed / 45 skipped / 0 failed**。

### v0.4.2-fix28~30 — GPT 第二轮审查：4 项（已实施）

GPT 第二轮审查提出 5 条。逐条核实：**4 条成立**，1 条（P1-1 乐理禁令被
clear 清空）已在 fix27 修复。

#### ① P1-2 Sequence Packing 稠密掩码必然 OOM（已修）

默认 `batch_size=32`、`max_seq_len=4096` 时，`_build_packed_mask` 构造的
`B×T×T` 掩码是 **5.37 亿元素**（float32 约 2.15 GB），远超 64M 上限：

| B | T | 元素数 | float32 |
|---|---|--------|---------|
| 8 | 4096 | 134.2M | 0.54 GB |
| 16 | 4096 | 268.4M | 1.07 GB |
| 32 | 4096 | 536.9M | 2.15 GB |

原实现超限就 `raise MemoryError` —— 开启 packing 的训练直接中断。

修复：**自动降级**（GPT 建议的方案）。超限时记 warning 并返回 `None`，
调用方退回普通 causal 路径（`attention_mask=None`，模型走 `use_causal`
的常规掩码）。代价是不再按序列隔离，日志中明确告知。

真正的高效解法需要 varlen/block-sparse attention，但当前 attention 是
加性稠密掩码实现的，那是一次大改，不在本轮范围。

#### ② P2-1 Cadence 对比损失不按 seq 分组（已修）

`_compute_cadence_contrastive` 按 batch 维 `b` 池化：

```python
for b in range(B):
    for ctype in ...:
        mask = valid[b] & (cadence_ids[b] == ctype)
```

packed chunk 里同一行含多条原始序列（seq_ids 0/1/2）→ A 曲的 PAC 和
B 曲的 PAC 被混成一个表示，破坏跨样本对比学习语义。

修复：加 `seq_ids` 参数，按 `(seq_id, ctype)` 分组池化；无 `seq_ids`
时退化为原行为。实测：同一 chunk 两条序列的 PAC —— 旧实现 B=1 时只有
1 个 PAC 表示、损失退化为 0；新实现分出 2 个 PAC + 1 个 HC，损失 0.79。

#### ③ P2-2 Circular SSF Loss 循环维度错误（已修）

36 维 = `TonicField[0:12] + LocalField[12:24] + BeatField[24:36]`。
原实现对整个 36 维 `torch.roll` —— 会把 Tonic 尾部的音级移进 Local 开头。

修复：**按 3 组 × 12 维分别 roll**，取各组内误差最小的 shift 再平均。
实测：只有 Tonic 组转调 1 个半音时，分组 roll 得 0（正确识别为等价），
整体 roll 得 0.0556（错误当成不同）。

该开关默认 `False`，但启用前必须修对。

#### ④ P2-3 complexity 参数无实际效果（已修）

`GenerationParams.complexity` 只被 `apply_adjustments()` 修改，采样路径
**从不读取** —— BFeedback 的 `adjustments['complexity'] = -0.2` 改了参数
值但没有任何行为改变。这是典型的「接口接通、行为未接通」。

修复：在 logits 偏置处接入。语义 `complexity ∈ [1,10]`、5 为中性：
- 高（密集）→ 压低 Rest 与长时值（`<Duration 8/12/16>`）
- 低（稀疏）→ 抬高 Rest 与长时值

实测：`complexity=1` 时 Rest +0.64、长时值 +0.40；`complexity=10` 时
Rest -0.80、长时值 -0.50；`5.0` 中性。只作用于 `state == 'start'`。

#### 附带发现：GenerationParams 多个字段是死参数

追查 complexity 时顺带统计了 `gen_params.<字段>` 在 `generate.py` 里的
读取次数：

| 字段 | 实际被读 |
|------|---------|
| `temperature` | 5 次 |
| `top_k` | 0（走显式参数 `top_k`，但 `apply_adjustments` 改的是 `gen_params.top_k`，改了没人用）|
| `rest_penalty` / `key_bias_strength` / `max_polyphony` / `complexity` / `lock_*` / `prog_switch_*` | 0 |

即 `apply_adjustments()` 的 6 个 CLAMP 字段里，只有 `temperature` 真正
生效。`complexity` 本轮已修，其余待定。

#### 验证

新增 6 项测试（`test_audit_fixes_round2.py` 22 项）+ 更新 1 项旧测试
（`test_packed_mask_rejects_pathological_dense_allocations` 改为断言降级
行为）。**486 passed / 45 skipped / 0 failed**。

### v0.4.2-fix27 — 全局深度审查：3 个顺序 bug + 2 个热路径性能问题（已实施）

不依赖测试、直接读代码路径挖出的问题。**之前所有测试都通过，但这些 bug
真实存在**。

#### ① B1 乐理约束被 clear() 清空 —— fix17 实际从未生效 ⚠️

`fix17` 把 `_apply_theory_bans` 放在 bar 边界（`if ftok == bar_id:` 分支
开头，行 1880），但**同一分支末尾**的 `hard_bans.clear()`（行 2054）会立刻
把它清空：

```
bar 分支开始 → 填 parallel_fifths=2 → ... → clear() 清空 → continue
                                                  ↑ 填了等于没填
```

实测验证：填充后 `parallel_fifths=2`、`has_bans()=True`；`clear()` 之后
变回 0。**B1 乐理约束（平行五/八度、声部交叉、极端跳跃）从头到尾没生效过。**

修复：bar 边界只记录 `_pending_theory = (tokens, prev_note_map)`，真正的
填充移到 `clear()` 之后（行 2057）。

#### ② 音域约束有 1 token 延迟

`fix26` 加的 `_apply_range_bans` 在 `merge_all()` **之后**调用（行 2155 vs
2136），而 `merge_all()` 才是消费禁令的地方。所以本轮填的禁令下一轮才生效
—— 每个 token 的越界音有一步延迟，**约束实际失效**。

修复：移到 `merge_all()` 之前。

#### ③ `_current_program` 生成中不更新

`fix26` 里我写的注释说「遇到新的 `<Program>` 会更新」，但实际只在循环外
初始化一次。生成中换音色后，音域约束仍按初始音色算。

修复：框架路径的 `PROGRAM` 分支里更新 `_current_program`。

#### ④ 采样热路径的两个性能 bug

| 函数 | 原耗时 | 问题 |
|------|--------|------|
| `_apply_range_bans` | 0.013ms/次 | 每次遍历 121 个音程并 encode |
| `_apply_c_octave_bans` | **0.090ms/次** | 同上，且只在 C 层设了八度禁令时才走 |

后者的量级：**4096 token 累计 370 秒（6 分钟）**。两者结果都只依赖
`(tonic_midi, program/octave)`，完全可以缓存。

修复：
- 加 `(key) → set/token list` 缓存（前者 18x）
- `_apply_c_octave_bans` 改用**索引赋值** `logits[0, tids] = -inf`
  替代逐元素（实测 100 个 token：25.3ms → 2.6ms，10x）

合计 `_apply_c_octave_bans` 从 0.090ms → 0.010ms（**9x**）。

#### ⑤ 文档版本号缺口

ROADMAP 缺 `v0.4.2-fix16` 和 `v0.4.2-fix24` 两个章节（git 里有、文档没有）。
已补齐。**补文档时曾尝试整体重排 fix 章节顺序，结果误删了 fix2 的子章节
（问题/解法/验证/代价）与「第四阶段」段** —— 已回退，改用「只插入不改动」
的安全方式，并核对标题集合确认零丢失。

#### 验证

新增 4 项测试（`test_audit_fixes_round2.py` 17 项）：
- `_apply_theory_bans` 必须在 `clear()` 之后调用（源码行号断言）
- `clear()` 之后填充的禁令能留存（执行级验证）
- `_apply_range_bans` 必须在 `merge_all()` 之前调用（源码行号断言）
- 两个 ban 函数都支持缓存

**480 passed / 45 skipped / 0 failed**。

### v0.4.2-fix25/26 — GPT 全局审查发现的 7 项问题（已实施）

GPT 独立审查后提出 7 条，逐条实测核实，**全部成立**，且有 4 条是我此前
漏掉的。我的审查偏重「文档声称 vs 代码」，GPT 偏重「代码声称 vs 真实
数据流」，后者更深入。

#### P1-1 段落重置对真实训练数据完全失效 ⚠️

`v0.4.2-fix21` 加的 `_section_start_bars_for(tokens)` 只会扫 token 流里的
`<Section>` token。但实际标注管线：

```
annotate_sections_v2.py
  → 输出 section_token_positions / section_bar_boundaries
  → 写进 LMDB 的 v5:<id>:sec
  → 【不修改 token 序列】
```

**真实语料里根本没有 `<Section>` token**，所以该方法对真实数据永远返回
`None` → TonicField 退化成从全曲开头累计、永不重置。而推理侧
`generate.py` 按 A1 段落规划**会**重置。

**结果：训练/推理的 SSF 语义不一致** —— 模型训练时看到「永不重置的
TonicField」，生成时看到「按段重置的 TonicField」。

`section_data` 其实早已在 `__getitem__` 里加载，只是没传给 SSF。

原测试没抓到，是因为测试**人为构造了 `<Section>` token**，没模拟真实
LMDB 侧信道。

修复：`_section_start_bars_for(tokens, section_data)` 优先读 LMDB 侧信道
（`section_bar_boundaries` 直接可用；只有 `section_token_positions` 时
换算成 bar 索引），退化才扫 token；`__getitem__` 把 `section_data` 传给
`_build_ssf_causal`；缓存 key 同时覆盖 tokens 与段落边界。

#### P1-2 IncrementalSSF 并非真 O(T)

`_hist()` 每个 token 仍遍历 `self.notes` 全部历史音符：

```python
for onset, dur, iv, nti, tpc in self.notes:   # 全部历史
```

实测 µs/token：1024→89、2048→170、4096→345、8192→746，**确实随长度上升**。
之前的基准只证明了「消除了重复解析完整前缀」，没证明复杂度改变。

**这轮没有强行重写成 O(T)**，理由：

- SSF 是**时值加权**的（贡献 = 音符在窗口内的实际响时长），而
  `<Duration>` 比 `<Note_ON>` 晚两帧到达
- 要在 O(1) 摊销下同时正确处理「仍在响集合 + 边界重置 + 时长延迟修正」，
  需要停止事件队列 + 最小堆，正确性风险显著
- 4096 token（真实曲目上限）实测 1.4s，而生成 4096 token 本身要数分钟，
  **SSF 占比 < 1%**

改为**诚实标注**：docstring 明确写「真实复杂度 O(T·N)，不是 O(T)」；
基准脚本新增**场景 C** 直接测 µs/token 的增长率，结论区也修正为
「增量版自身仍是 O(T·N)，收益来自消除重复解析」。

#### P1-3 训练时大量 GPU-CPU 同步

模型 forward 在没收到 `voice_ids`/`position_ids` 时自建，实现是 Python
双层循环 + `input_ids[b, t].item()`。训练时 input_ids 已在 GPU，batch=8 ×
seq=4096 约 **3.3 万次同步**。

修复：新增 `build_voice_position_ids()` 在 collate（CPU）阶段预计算，
随 batch 送进模型；两个训练循环都传。实测 4096 token：43.9ms → 3.5ms
（**12.7x**），结果与模型自建**逐位一致**。

#### P1-4 消融参数全部失效（最危险）

```python
_GEN_OVERRIDE_KEYS = {…13 个 ABC 开关…}

stage3_iterative_generate(
    model, tokenizer, seed_tokens,
    max_bars=..., form=..., max_retries=..., base_temperature=..., top_k=...,
)   # ← 没有 gen_params
```

所有 ABC 开关通过 `GenerationParams` 读取，而 `gen_params` 没传 → **全部
保持默认关闭**。消融实验跑出来的两个配置其实是同一个。

修复：新增 `_build_generation_params()`，显式构造并传入；
`_GEN_OVERRIDE_KEYS` 补齐 `temperature`/`max_bars`/`use_theory_bans`/
`use_range_bans`。

#### P2-1 SSF 缓存无界

普通 dict，每个唯一序列留一份 (T,36) Tensor。改为 `OrderedDict` 做有界
LRU（默认容量 64，可用 `_ssf_cache_capacity` 配置），命中 `move_to_end`、
写入 `popitem(last=False)` 淘汰。

#### P2-2 变拍号未处理

当前用单一 `time_signature` 算全局帧坐标，中途换拍号会让后半段坐标错位。
修复：`compute_ssf_causal` 检测到序列含多种拍号时**发出 RuntimeWarning**，
明确提示「建议预处理阶段剔除或改逐小节维护」，而不是静默算错。

#### P2-3 评分失败伪装成有效分数

```python
except Exception as e:
    logger.warning("评分异常: %s", e)
    total_score = 0.3        # ← 看起来正常的分数
```

会让 benchmark 把评测崩溃当成有效结果计入平均。修复：新增
`score_invalid` 标记，写进 `EvalResult.error`，汇总处按 `error is None`
自动排除；无效结果也不写 reward_log。

#### 附带的 B1 收尾

`HardBans.out_of_range` 此前是死字段（字段 + `add_out_of_range()` setter
都有，但**零调用**），而 AGENTS.md 声称 B1 负责「声部音域 (VOICE_RANGE)」，
`VOICE_RANGE` 这个常量在代码里根本不存在。`GM_INSTRUMENT_RANGES` 早已
存在但只在**已弃用**的 `section_aware_generate` 里用过。

修复：新增 `_apply_range_bans()`，按 `GM_INSTRUMENT_RANGES` + 当前主音
换算成相对音程区间，填入 `out_of_range`；`use_range_bans` 开关默认开。

同时把 CLI 的 ABC 开关从 1 个扩到 8 个（`--theory-bans`/`--range-bans`/
`--contour-bias`/`--motif-guidance`/`--motif-transform`/`--dramatic-curve`/
`--cadence-boost`/`--note-on-range`），此前只有 `--affect-bias`。

#### 验证

新增 18 项测试（`test_audit_fixes_round2.py` 12 项 + 各处补充），
**475 passed / 45 skipped / 0 failed**（首次在本机装齐 torch+music21+
mido+lmdb+tqdm+tensorboard+msgpack 跑完整套件）。

### v0.4.2-fix23 — 增量式 SSF 计算（推理侧 O(T²) → O(T)，已实施）

#### 问题的真正规模

推理侧 `_build_inference_conditioning()` 在**每个 token** 生成后都调用一次
`compute_ssf_causal(all_tokens)`，却只取最后 n 个结果：

```python
for step in range(T):
    rows = compute_ssf_causal(tokens[:step + 1])   # O(t) 的工作量
    use(rows[-n:])                                 # 只用最后 n 个
```

全程 Σ O(t) = **O(T²)**。函数 docstring 其实早已承认这点
（"must be reconstructed from the full token history on every step"）。

实测旧方式的代价：

| 总长 | 耗时 |
|------|------|
| 512  | 4.5s |
| 1024 | 28.4s |
| 2048 | **203s** |

生成一首 2048 token 的曲子，光算 SSF 就要三分半钟。

#### 实现

新增 `scripts/generate_ssf.py::IncrementalSSF`：

- 维护解析后的音符列表与结构状态，`feed()` 只处理新增的那个 token
- `feed_many()` 供训练侧一次性喂入（复用同一实现，保证口径一致）
- 自带容量上限的 prefix LRU 缓存

接入 `_build_inference_conditioning(..., ssf_state=...)`：跨 `_flush_pending`
调用保持增量状态，前缀只追加不回退（回退时自动重建）。

#### 实现中遇到的两个坑

**① `<Note_ON>` 到 `<Duration>` 之间还有 `<Velocity>`**

一次性实现是「先扫全序列得到 notes，再用 `note_tok_i > tok_limit` 判断可见
性」，所以音符在 `<Note_ON>` 自己的位置就已可见。增量实现若等到
`<Duration>` 才登记，`<Note_ON>`/`<Velocity>` 两帧会少算。

解法：`<Note_ON>` 时立即按「至少 1 帧」登记，`<Duration>` 到来时原地更新
时长。

**② 中途遇到 `<TimeSig>` 需要回溯**

一次性实现先扫一遍全序列（拍号已知）再统一算 frame。增量实现是边扫边算，
若 `<TimeSig 6/8>` 出现在序列中途，之前用默认 4/4 算出的 frame 全部失效。

解法：拍号变化时触发 `_recompute_frames()` 做一次 O(T) 回溯。实际曲目拍号
极少中途变化，代价可接受。

#### 效果

**场景 B（逐步生成，推理侧）—— 这是增量的真正价值**：

| 总长 | 旧方式 | 新方式 | 加速 |
|------|--------|--------|------|
| 512  | 4.51s  | 0.038s | **118x** |
| 1024 | 28.45s | 0.154s | **185x** |
| 2048 | 202.98s| 0.613s | **331x** |

**场景 A（一次性喂入，训练侧）**：两者同级，增量版反而略慢（多一层方法
调用开销）。所以训练侧**继续用 `compute_ssf_causal`，不需要增量版**。

这是复杂度改变（O(T²) → O(T)），不是常数优化。

#### 测试与基准

- `scripts/bench_ssf_perf.py`：基准脚本，覆盖 1024/2048/4096/8192 token
  的一次性场景与 512/1024/2048 的逐步场景；`--quick` 供 CI 冒烟。
- 新增 10 项测试（共 27 项）：增量与一次性在 6 类边界场景下逐位一致
  （仅 BOS / 无音符 / 延音跨小节 / 多声部 / 6/8 拍号 / 三段重置）、
  拍号自动识别、`last_rows`、缓存有界、`reset`、基准脚本可运行、
  增量在逐步生成中确实更快。

测试用 `--quick` 跑，全套 27 项 7.2 秒（全量基准版本单跑要 4 分钟）。

### v0.4.2-fix21 — SSF 的三个真实缺陷：转调 / 段落重置 / 缓存碰撞（已实施）

GPT 提出三条质疑，逐条实测核实后**全部成立**。

#### ① 转调后主音锚定错误（最严重，会污染训练信号）

`<Note_ON N>` 的 N 是**相对该音符产生时的主音**：

```python
# converter.py
interval = pitch - current_tonic_midi   # current_tonic_midi 随 <Tonic> 更新
```

但 `_hist()` 直接 `counts[(iv % 12)] += dur`，**没按当前主音换算**。
转调之后，旧音符的 interval 相对的是旧主音，语义已经失效，却仍被当成
有效数据累积进同一张直方图。

实测（4 小节 C 调 + 4 小节 G 调）：G 段开头的 TonicField 里仍混着
C 调时期的音级分布，两组物理上完全不同的音被混为一谈。

修复：每个音符记录 `tonic_pc_at_onset`，`_hist` 先还原绝对音级再相对
当前主音取模：

```python
abs_pc = (tonic_pc_at_onset + iv) % 12
rot    = (abs_pc - cur_tonic_pc) % 12
```

#### ② TonicField 从不按段落重置

`compute_ssf_causal` 的 `section_start_bars` 机制本身正确（实测传入
`[0,4]` 后新段 TonicField 干净重置为 `[1.0, 0, ...]`），但**两个调用方
都不传**：

| 调用方 | 修前 | 后果 |
|--------|------|------|
| `dataset.py` | 固定传 `None` | 内部解释为 `[0]` = 整曲一段，永不重置 |
| `generate.py` | 压根不传 | 同上 |

于是第 5 小节转调后，TonicField 里仍混着前 4 小节旧调的音级。

修复：新增 `TokenDataset._section_start_bars_for()`，从 token 流里的
`<Section xxx>` 解析段落起点（无标记时返回 `None`，退化整曲一段）；
两个调用方都改为传入。

#### ③ SSF 缓存 Key 碰撞（静默污染数据）

```python
key = (len(tokens), hash(tuple(tokens[:16] + tokens[-16:])))
```

只取头 16 + 尾 16 个 token。**实测验证**：两段长度相同、首尾相同、
中段完全不同的序列会命中同一 key。后果是同一首曲子的不同段落、或
首尾相似的两首曲子，返回**错误的 SSF**。

修复：改用 `hash(tuple(tokens))` 覆盖全部内容。SSF 计算本身是 O(T·N)，
多算一次哈希的相对开销可忽略，而错误命中会静默污染训练数据。

#### 测试

新增 8 项（tests/test_ssf_tonic_section_cache.py，不依赖 torch）：
- C 调 C-E-G 与 G 调 G-B-D 的相对音级分布应同构
- 跨转调累积时旧音符必须换算到新主音坐标系
- 传入段落边界后 TonicField 在新段开头重置为 `[1.0, 0, ...]`
- `_section_start_bars_for` 能解析 `[0, 2]`、无标记返回 None
- dataset.py 不得再固定传 `section_start_bars=None`
- 缓存 key 必须覆盖全序列；固化「只取头尾会碰撞」这一历史事实

### v0.4.2-fix20 — 两个数据标注脚本的 grid 16→32 遗留错误（已实施）

评估「离可训练还差什么」时发现，代码侧仅剩这两处阻断数据管线，但它们
错误得很隐蔽 —— 脚本能跑、不报错，只是算出来的东西是错的。

#### ① classify_complexity.py

```python
GRID_SIZE = 16
```

用 16 生成 Position / Duration 的 token 列表，于是：

- Position 只覆盖 0..15 —— 4/4 后半拍、以及所有长于 4/4 的拍号的音**全部丢失**
- Duration 桶只有 16 个，实际有 32
- 溢出判断 `cum_dur + dur > GRID_SIZE + 2` 拿**词表上界**当**小节容量**，
  只在 4/4 上碰巧正确（4/4→16、6/4→24、4/2→32）

这是课程训练 F1~F5 复杂度分级的输入，错了会影响难度排序。

修复：
- `GRID_SIZE = REMITokenizer().grid_size`（消除第二份事实源）
- 新增 `_TIMESIG_VALUES`，扫描时按 `<TimeSig N/D>` 动态更新
  `_bar_capacity_limit`，溢出判断改用 `bar_capacity()` 而非词表上界
- 找不到拍号时退回 `MAX_BAR_CAPACITY=32`（不低估任何拍号）

#### ② annotate_sections_v2.py

```python
REPEAT_TIDS = {386, 387, 388, 389}     # 注释: Repeat start/end/volta
JUMP_TIDS = {390, 391, 392, 393, 394}  # 注释: da_capo/dal_segno/...
POSITION_TIDS = set(range(5, 21))
```

实测这些 ID 在 grid=32 词表里的**真实含义**：

| ID | 实际是 | ID | 实际是 |
|----|--------|----|--------|
| 386 | `<Dynamic p>` | 390 | `<Dynamic ff>` |
| 387 | `<Dynamic mp>` | 391 | `<Dynamic fff>` |
| 388 | `<Dynamic mf>` | 392 | `<Dynamic ffff>` |
| 389 | `<Dynamic f>` | 393 | `<Dynamic sfz>` |
| | | 394 | `<Dynamic sfp>` |

即把**力度记号**当成了反复/跳转记号 —— 段落划分会把「这里有个 forte」
判成「这里有个反复记号」。而段落标注是 section-aware attention (α/β/γ/δ)
的输入，错在这里整条链路都会被污染。

真实 ID 为：`<Repeat start>` 418 / `<Repeat end>` 419 /
`<Repeat volta_1>` 420 / `<Repeat volta_2>` 421 /
`<Jump da_capo>` 422 / `<Jump dal_segno>` 423 / `<Jump segno>` 424 /
`<Jump coda>` 425 / `<Jump fine>` 426。

修复：全部改为 `encode_token` 动态解析。

**顺带发现并防御了一个陷阱**：`encode_token` 对未知 token **不抛异常**，
而是记 warning 并返回 `<MASK>`(=3)。若直接用 `{encode_token(n) for n in
names}`，不存在的记号会全部塌缩成 `{3}`，比原来的硬编码更糟 ——
会对每一处 MASK 都触发边界信号。因此加了 MASK 哨兵 + `decode_token`
反查确认。

测试 9 项（tests/test_annotation_grid_consistency.py，纯 Python 不依赖 torch）：
- classify_complexity 不得再出现字面量 GRID_SIZE
- 溢出判断不得再用 `GRID_SIZE + 2`
- sections 的 token ID 集合必须通过 `_tids()` 解析，不能是字面量
- 必须使用词表里的真实记号名
- 必须有 MASK 哨兵防御
- 端到端验证解析结果是 418~426 且解码回 `<Repeat ...>` / `<Jump ...>`
- 固化「386..394 是 Dynamic」这一历史事实，防止被改回去
- Position 覆盖完整 32 个

### v0.4.2-fix16 — 版本号规范修正（已实施）

分支上曾出现 `v0.5-a1/a2/a3/a4/b/c/d` 这组编号，违反 AGENTS.md 的版本号
规范。映射（内容零改动，仅换标签）：

| 原 | 现 |
|----|----|
| v0.5-a1 | v0.4.2-fix9 |
| v0.5-a2 | v0.4.2-fix10 |
| v0.5-a3 | v0.4.2-fix11 |
| v0.5-a4 | v0.4.2-fix12 |
| v0.5-b | v0.4.2-fix13 |
| v0.5-c | v0.4.2-fix14 |
| v0.5-d | v0.4.2-fix15 |

同时把 docs/V0.5_PLAN.md 改名为 docs/OPTIMIZATION_PLAN.md，并对 8 个提交
的提交信息做历史重写（tree 哈希前后一致，证明只改信息没改内容）。

### v0.4.2-fix17 — B1 乐理硬约束接线（此前完全空转，已实施）

全局审查发现 B1 层存在「实现了但从未被调用」的静默缺陷。

**问题**：`BHardBans` 定义 12 个字段，`merge_all()` 遍历合并它们，但实测
7 个乐理字段填充点全为 0：

| 字段 | 定义 | 被填充 | 被消费 |
|------|------|--------|--------|
| parallel_fifths | ✅ | ❌ 0 处 | ✅ merge_all |
| parallel_octaves | ✅ | ❌ 0 处 | ✅ merge_all |
| voice_crossing | ✅ | ❌ 0 处 | ✅ merge_all |
| out_of_range | ✅ | ❌ 0 处 | ✅ merge_all |
| extreme_leap | ✅ | ❌ 0 处 | ✅ merge_all |
| unresolved_leading_tone | ✅ | ❌ 0 处 | ✅ merge_all |
| contour_violation | ✅ | ❌ 0 处 | ✅ merge_all |
| duration_overflow | ✅ | ✅ | ✅ |

AGENTS.md 声称「B1 — 上下文禁令、声部音域 (VOICE_RANGE)、平行禁止」，
但 **VOICE_RANGE 在代码里根本不存在**，平行禁止也从未生效。

**根因**：`chopinote_abc/constraints.py` 早已实现这些检查，文档明写
「Token 级: 生成时实时检查（B1 层使用）」，但生产代码从未调用它，
只有 tests/test_feedback_enhanced.py 引用。

**顺带修正了约束函数本身的缺陷**（不能直接接线，否则无效或误伤）：

| 函数 | 原缺陷 | 修正 |
|------|--------|------|
| check_parallel_fifths_octaves_tokens | 用 `sorted()` 后按索引配对，抹掉声部身份 → 大量假阳性 | 按 `<Voice N>` 归属配对，并要求两个声部都移动（排除共同保持音） |
| check_voice_crossing_tokens | 返回 `banned_token_ids=[]` 空禁令；判据「相邻升序音跨度 > 12」不是声部交叉定义 | 按 SATB 约定（V0 最高、V3 最低）检测低编号声部音高低于高编号声部，返回真实禁令 |
| check_extreme_jump_tokens | 同样返回空禁令 | 返回真正要禁的 Note_ON token |

**接线**：新增 `use_theory_bans`（默认 True）、`_extract_voice_last_notes()`、
`_apply_theory_bans()`，在 bar 边界（上一小节完成、下一小节将开始）跑
跨小节检查并填进 HardBans。

实测：注入平行五度后 `parallel_fifths` 从 0 变 2 个 token，`has_bans()`
返回 True；合法乐句不产生误伤。

### v0.4.2-fix18 — B2 自适应调节链路修复（此前断裂，已实施）

`BFeedback.on_bar_complete()` 返回的 `adjustments` **恒为 `{}`**，而生成侧

```python
if decision.get('adjustments'):
    gen_params.apply_adjustments(decision['adjustments'])
```

永远不成立。真正计算调整的 `get_development_adjustments()` 从未被调用。

现在在 bar 完成时按情况填充：B1 得分 <0.5 → 降温度；<0.35 → 再降复杂度；
连续空小节 ≥2 → 升温鼓励探索；密度 >14 → 降温收敛。实测 B1=0.4 时产出
`{'temperature': -0.03}`，健康乐句不产生调整。

### v0.4.2-fix19 — diversity_score 不再恒为 0.3（已实施）

`generate.py` 调用 `compute_diversity_bonus(all_tokens, [], tokenizer)`，
而该函数开头就是 `if not previous_generations: return 0.3` —— 指标永远
无信息（注释写着 "use A3 baselines for comparison" 但代码没这么做）。

改为优先用 `seed_tokens` 作为参照（生成结果与种子差异越大 → 多样性越高），
无种子时才退回中性值 0.3。

### v0.4.2-fix15 — 全局一致性审查 + 修复 CI 连续红（已实施）

#### 一、CI 为什么连续三次失败（重要）

`contracts` job 从 `v0.4.2-fix6` 引入起就一直红，三次提交
（`e3b5047` / `0ad9c8d` / `e722853`）死在同一处：

```
ModuleNotFoundError: No module named 'music21'
```

**根因链**：
1. `chopinote_dataset/converter.py` 顶层 `from music21 import (...)`；
2. `chopinote_dataset/__init__.py` 顶层 `from .converter import ...`，
   于是**导入包里任何模块都会连带拉起 music21**；
3. `test_defaults_contract.py` 为了读四个 converter 的默认 grid_size 做了
   真实导入 → 触发 2；
4. `contracts` job 只装 `pytest pyyaml`（设计上就是"轻量、秒级"）→ 失败。

而 `full` job 装齐依赖，一直是绿的——所以很容易被误认为"网络抖动"。
这个文件的设计注释本身就写着「不需要 torch / music21」，实现却违背了它。

**修复（三处）**：
- `chopinote_dataset/__init__.py` 改为 PEP 562 惰性导入：只急切导入
  `tokenizer`，`converter`/`processor` 通过 `__getattr__` 按需加载。
- `test_defaults_contract.py` 的 converter/renderer 默认值检查改为
  **AST 静态解析**（含继承链，因为 `grid_size` 定义在基类 `_BaseREMI`），
  既保住「默认值漂移就失败」的守卫作用，又不需要 music21。
- 新增 2 条轻量性契约测试：导入 tokenizer 不得拉起重依赖、
  `__init__.py` 不得顶层导入 converter/processor。

验证：模拟 CI contracts 环境（无 torch/music21）从 **16 failed → 22 passed**。

#### 二、审查发现并修复的代码缺陷

**1. 推理侧 SSF fallback 语义错配（真实缺陷）**

`generate.py` 在 `compute_ssf_causal` 抛异常时退回旧路径
`ssf_by_bar`。但那是 12 维 func 模板，而 `ssf_dim=36` 时
`_ssf_from_func_id` 会在尾部补 **24 个 0.5** —— 于是 Local/Beat 两路
永远是常数通道。训练时模型看到三个真实概率分布，推理时看到两个常数，
条件分布完全错配。改为退化为 `[1/12]*12 × 3` 的中性均匀分布
（与「空窗口」语义一致）。

**2. 文档与代码不一致（多处）**

| 文件 | 曾写 | 实际 |
|------|------|------|
| `AGENTS.md` / `CLAUDE.md` | `ssf_dim=12`、`nn.Linear(12, d_model)`、`12 MSE` | 36 |
| 同上 | SSF 是 "12-dim chroma field" | 三粒度 × 12 = 36 维因果累积场 |
| 同上 | LocalField 是 "sparse delta (threshold 0.15)" | 绝对值累积分布（fix9 起） |
| `ROADMAP.md` 顶部状态行 | 只写到 fix7 | 补 fix8 与 fix9~fix15 |

#### 三、审查确认无问题的项

- `stability` 用当前 bar 的音级直方图：符合 `_compute_stability` 的语义
  （主音锚定度 + 分布集中度），不是缺陷。
- `_ssf_from_func_id` 系列的 `ssf_dim=12` 默认值：作为模板定义仍正确，
  36 维由调用方传入。
- `harmony_to_ssf()` 返回 12 维：生产代码无调用点（仅定义 + 废弃提示），
  属死代码，不影响一致性。
- 版本号：最新 tag `v0.3.4`，`pyproject.toml` 为 `0.4.0`，符合开发分支状态。

#### 四、测试

- `tests/test_affect_wiring.py` 补 4 项：`_tonic_field_from_intervals`
  的真实直方图、max 归一化、空输入中性回退、负音程取模（此前零覆盖）。
- `tests/test_defaults_contract.py` 补 2 项轻量性契约 + 2 项 AST 解析改造。

变异检验：`__init__.py` 退回顶层导入 converter → 2 项测试立即失败。

验证：**392 passed / 45 skipped**（+6）；CI contracts 环境 22 passed；
`compileall` 全通过。6 个失败仍仅因本地缺 `tensorboard`。

---

## v0.4.3 系列 — Chopinote Bench 公开评测

### v0.4.3 — Chopinote Bench 公开评测（已实施）

新增**模型无关、多维、可复现**的符号音乐续写公开评测，包在
`chopinote_bench/`，数据资产在 `benchmarks/`。v1 只做续写任务。

> **v1.1 增强已实施**：乐理层三子块 + 指标增强（详见下方「v1.1 实施记录」）。

#### 设计决策

| # | 决策 | 落地 |
|---|---|---|
| 1 | 公开领域 + 随机生成 seed；评测随机抽 | 合成 seed 生成器 + PD 导入工具；**seed 采集后补** |
| 2 | 命名 Chopinote Bench | 包 `chopinote_bench`，CLI `chopinote-bench` |
| 3 | 暂只用 DeepSeek，支持多 LLM | 配置化 provider 列表，OpenAI-compatible 客户端（stdlib urllib） |
| 4 | 多维报告，不合成单一总分 | L1~L5 各成一节；report 中**没有** total_score |
| 5 | 保留 token 层指标 | 现有 `chopinote_abc.metrics` 不动；只作可选 internal 诊断 |
| 6 | **bench 自包含** | 不 import 本仓库其他包、不读仓库内数据；自有 IR（`ir.py`）+ 自有乐理规则（`theory_rules.py`）；只依赖 music21（+ 可选 numpy） |
| 7 | **与 C 层分离** | C 层的 `total_score` / token 层指标不进 bench；bench 只做客观计数与统计 |

#### 指标体系（全部在 MusicXML 乐谱层，与 tokenizer 无关）

| 层 | 指标 |
|---|---|
| **L1 合法性**（硬门槛） | bars_exact / has_notes / pitch_range(21-108) / voice_count(≤4) / time_capacity |
| **L2 分布保真度** | 逐特征 JS 散度 + **判别性 AUC**（纯 numpy 逻辑回归 + 5 折 CV；越接近 0.5 越难区分）；基线 = 真实 vs 真实 |
| **L3 乐理规则** | 平行五度/八度、声部交叉/间距、导音解决（bench 自有 `theory_rules.py`）+ 结尾终止式 |
| **L4 续写关系** | 调性/拍号一致、seed vs 续写 JS、密度比、动机/轮廓 3-gram 复现 |
| **L5 LLM 裁判** | 5 维绝对分（1–5）+ 成对比较（vs 真实，A/B 双向）+ 效度检验 |

#### 裁判效度检验

正负对照（真实 vs 故意破坏：随机改音/截断/平行五度）、交换一致、盲辨准确率、
裁判间一致。阈值默认 `control_accuracy>=0.75`、`swap_consistency>=0.75`
（**临时值，需在真实 seed 上重新校准**）。测试用 FakeClient，**不发真实网络请求**。

#### 同时修复的两个 parser 潜伏 bug（bench 暴露的）

| # | 缺陷 | 修复 |
|---|------|------|
| 1 | **`part.getElementsByClass` 不递归**（music21 10.x）：TimeSignature / KeySignature 在 Measure 内 → 返回 0 个 → 拍号永远默认 4/4、调号永远默认 C major | 改用 `part.flatten().getElementsByClass(...)`；实测 bwv846 4/4、op1n3 3/4、h186 A major 全部正确 |
| 2 | `KeySignature.asKey().tonicPitchName` 在 music21 10.x 已移除；且 `asKey()` 对 0 升号永远返回 C major（关系小调丢失） | 优先读 `Key` 对象自身的 `tonic.name` / `mode`（music21 解析 `<mode>minor</mode>` 时返回 `Key`） |

顺带修 `_key_to_tonic` 不识别 music21 的降号写法（`E-` = Eb、`A-` = Ab）——
此前降号调上导音检查静默跳过。

#### 验证

- 新增 bench 测试：seeds 11 / protocol 13 / report 10 / metrics 28 /
  synthetic 13 / notation 14 / judge 32 / demo_e2e 6 / selfcontained 8（共 135）
- 全量 **685 passed / 45 skipped / 0 failed**（原有 550 + 新增 135，无回归）
- contracts job 模拟（屏蔽 music21）：60 passed / 6 skipped（纯 Python 用例可跑）
- `chopinote-bench demo --out /tmp/bench-demo` 离线跑通（合成 seed → 基线 → 报告）
- L5 无 key 时 `available:false, reason:"missing_api_key"`（不伪造分数）

#### 边界（v1 明确不做）

- 真实 PD seed 采集与许可核查（只提供 `seeds import-pd` 导入工具）
- 生成/修复/风格变换任务（后续迭代）
- 在线榜单站点（只产出报告与提交校验）
- 乐句边界终止式检测、不协和音解决率（v1.1 再评估）
- CI 中不真实调用 LLM API

#### 新增文件

```
chopinote_bench/           # 17 个模块 + metrics/ + judge/
├── ir.py                  # bench 自有乐谱 IR（Score/Measure/Note）+ MusicXML 解析
├── theory_rules.py        # bench 自有乐理规则（5 条 Score 级规则）
├── requirements.txt       # 独立依赖声明（music21 + 可选 numpy）
benchmarks/                # README / seeds/README / judge_config.example.yaml
tests/test_bench_*.py      # 9 个测试文件（含自包含守卫）
```

修改：`pyproject.toml`（包注册 + `chopinote-bench` 入口）、
`.github/workflows/tests.yml`（compileall 加 chopinote_bench）、
`.gitignore`（seed 入库例外 + hidden/cache/results 忽略）、
`chopinote_abc/parser.py`（拍号/调号递归提取 + Key 优先）、
`chopinote_abc/constraints.py`（降号映射）。

---

## 待实施

### Voice 槽由模型自主生成（方向 A，未排期）

> 状态：**已勘查，未实施**。层次 1（上一条）已修掉时值抢占这一正确性缺陷；
> 本方向解决的是剩余的**序列形态与训练分布不一致**问题。

### 问题

`A1.build_framework()` 的 `for v in voice_plan` 给每个 position 的每个声部
无条件插入 `<Voice v>`，而 converter 只在声部实际发声处插入。实测
（48 小节 sonata，4 声部）：

| | Voice token/小节 | 说明 |
|---|---|---|
| 生成侧框架 | **59** | 16 position × 4 声部，占框架总量 71% |
| 训练侧 seed | **7.8** | 只在发声处出现 |

生成侧是训练侧的 **7.6 倍**。空槽留下连续的
`<Voice 0><Voice 1><Voice 2><Voice 3>`，而训练数据里 `<Voice v>` 后面总是紧跟
音符——这个形态在训练分布中不存在。

若 Voice 密度降到训练侧水平，48 小节框架从 3951 降到约 1507 tokens。

### 为什么 A1 拍级规划治不了根

训练侧的 `<Voice v>` 是**结果**：converter 先有音符，按音高分配声部，再插标记。
生成侧是**计划**：框架必须在模型采样**之前**预插入。A1 无法预知采样结果——
计划 pos 4 让 V0 发声、模型偏要空着，那个标记仍是空槽。所以"给 A1 补拍级声部
激活计划"只能减少空槽，不能消除。

### 方向 A：把 Voice 交回模型

框架只预插 `<Position>`，把 Voice 加入内容槽合法 token 集合，由模型决定何时
切换声部——它是唯一知道"这里要不要放音符"的一方。

已核实的前提：

| 事实 | 位置 | 含义 |
|------|------|------|
| Voice **不在** `TokenLossMask` | `config.py` | 模型训练时学过预测 Voice |
| Voice 在 `framework_token_ids`，权重 `frame_weight=0.1` | `train.py:1030` | 学过但降权，可能需要调权重 |
| 内容槽 4 种状态的合法集合**均不含** Voice | `generate.py` `_content_ids_for_state` | 当前范式禁止模型输出 Voice |

所以模型**有这个能力**，只是生成时被框架接管了。

### 改动面（实施前需逐项确认）

1. `_content_ids_for_state`：`start` 状态加入 Voice ids
2. `build_framework`：不再预插 Voice，只保留 Position 与其余框架 token
3. 生成循环：Voice 从"框架 token 直接 append"改为"模型采样结果"
4. B1 声部约束：`ban_inactive_voices` / `voice_plan` 过滤改为约束模型输出的 Voice
5. `bar_cum_dur` / `current_voice`：跟随模型输出的 Voice 而非框架给定的
6. `frame_weight`：Voice 不再是框架 token，需重新评估其 loss 权重
7. KV cache 一致性：Voice 位置不再可预测，需重新验证侧信道构造

### 风险

- 模型可能生成不平衡的声部分布（例如全挤在 V0），需 B1 兜底
- Voice 的 loss 权重从 0.1 提到 1.0 会改变训练动态，需消融验证
  （`experiments/suites/loss.yaml` 的 `frame_weight_1.0` 可复用）
- 属于生成范式变更，工作量比层次 1 大一个量级

### 替代方案（均已评估，不推荐）

| 方案 | 结论 |
|------|------|
| A1 拍级计划 + 容忍偏差 | 治不了根，猜错的槽仍是空标记 |
| 保持现状 | 层次 1 已修正确性；空标记只是冗余 token，不再破坏节奏 |

---

### 正式训练（v0.3.5+）

### v0.3.5-train — 课程训练

| # | 内容 | 状态 |
|---|------|------|
| 1 | CurriculumSampler | ❌ |
| 2 | Gate 机制 | ❌ |
| 3 | 三阶段训练 | ❌ |
| 4 | DPO 闭环 | ❌ |

优化方案见: `docs/optimization_mathematics_v0.3.x.md`

### 当前状态 (2026-12-17)

- **稳定代码基线**: `v0.3.4` / `6cfa7c2a`
- **当前版本**: `v0.4.3`（Chopinote Bench 公开评测）
- **v0.4.0-fix1**: 推理 Tensor 契约、KV cache、Tonic 渲染、SSF/功能/声部/段落侧信道、ABC bar 统计与反馈、checkpoint 安全加载已修复
- **数据**: 沿用 v0.3.4 的 1,605,578 token 文件记录；本地不重新认定历史数据处理结果
- **训练**: v0.3.4 正式课程训练尚未启动；当前验证只覆盖 CPU 微型模型和单元/集成测试
- **已补齐的生成侧**: VoicePlan 自动检测/框架应用、Cadence Zone token/温度、Tonic 渲染、框架元数据保留
- **标注管线（fix36~fix43）**: 一键 e2e 管线可跑通（6 首真实钢琴曲，往返 100% 一致）；织体/功能/终止式/主音/C 层指标的质量修复；**参数已从「6 首上限标定」改为语料自校准**（`calibrate_from_corpus` / `calibrate_markov_from_corpus`），验证规模扩到 111 首 / 13269 小节
- **剩余缺口**: `--voices` 用户覆盖、Cadence SSF boost、v0.3.3 opt1/opt3/opt4/opt5 主循环接入、层次化生成、Inpainting、真实大模型 GPU 验收；标注参数需在真实语料上重新校准（111 首 music21 抽样仍是小样本）

---

### Chopinote Bench 指标增强（调研后待排期）

> 状态：**已实施（v1.1）**。基于 GitHub 上现有评测工具/论文的横向调研，
> 结论是**没有定位相同的成熟公开 benchmark**（现有项目多为指标工具库或
> 论文附带评测代码），但有几个维度值得补进 L2/L3/L4。以下 7 项候选均已
> 落地（见下方「v1.1 实施记录」）。

#### 调研来源

| 仓库 | 是什么 | 可借鉴 |
|------|--------|--------|
| [OlyMarco/smg_metric](https://github.com/OlyMarco/smg_metric) | 25 项符号音乐指标工具库（带 PyPI 包） | 和声/调性指标（PCE/SC/PISR/OOK/CHE）、PD/DD 分布重叠、single-file vs pairwise 分类 |
| [slSeanWU/MusDr](https://github.com/slSeanWU/MusDr) | ISMIR 2020，Jazz Transformer 配套指标 | **短时间窗熵**（1/4 小节粒度）、GS 律动相似度、CPI 和声不规则度、SI scape plot |
| [RichardYang40148/mgeval](https://github.com/RichardYang40148/mgeval) | 最早的客观评测工具箱（100★） | 音高/时值**转移矩阵**（12×12）、绝对+相对指标并重 |
| [jryban/frechet-music-distance](https://github.com/jryban/frechet-music-distance) | FMD（符号音乐版 FID） | 分布距离的「绝对值」视角（需 CLaMP 嵌入） |
| [mus-com-psy/aimgef](https://github.com/mus-com-psy/aimgef) | 原创性/抄袭度量（AIMGEF） | symbolic fingerprinting、originality report（比 n-gram 更严谨的记忆检测） |
| [chrsztz/TAMJ](https://github.com/chrsztz/TAMJ) | LLM 裁判（多智能体辩论） | 多角色评审、辩论式打分 |
| [hf-lin/ChatMusician](https://github.com/hf-lin/ChatMusician) | LLM 音乐理解与生成 | 用 ABC 表示做 LLM 输入（与 `notation.py` 同向） |

#### 候选增强项

| # | 项目 | 参考来源 | 优先级 | 说明 |
|---|------|----------|--------|------|
| 1 | **OOK / PISR / SC** 调内音指标 | smg_metric | P1 | 纯数学（Krumhansl 调检测 + 音级统计），**零新依赖**；补「和声调性」量化维度 |
| 2 | **短时间窗（1/4 小节）音级熵** | MusDr H | P1 | 目前 L3 全是全曲统计；短窗熵能抓**局部混乱** |
| 3 | **音级/时值转移矩阵（12×12）** | mgeval | P2 | 比现在的 interval 直方图信息更全 |
| 4 | **PD/DD 分布重叠面积** | smg_metric / muzic | P2 | 与 JS 散度互补：`[0,1]` 重叠面积更易解释（可读作「相似度」） |
| 5 | **FMD**（Frechet Music Distance） | frechet-music-distance | P3 | 符号音乐版 FID；需要 CLaMP 嵌入（torch），作为**可选**加分项 |
| 6 | **symbolic fingerprinting 原创性报告** | aimgef | P2 | 加强 `audit.py` 的 n-gram 记忆检测；几何哈希比 n-gram 更严谨 |
| 7 | **多角色/辩论式裁判** | TAMJ | P3 | 现在 L5 单 prompt 打分；可加多角色评审与辩论汇总 |

#### 明确不做（当前判断）

- 照搬 smg_metric 的依赖栈（muspy/scipy/pretty_midi/mir_eval）—— 会破坏
  「只依赖 music21 + numpy」的轻量设计；**只移植纯数学公式**
- 引入 CLaMP 嵌入做 FMD —— 依赖 torch，与「模型无关」原则冲突，除非作为
  可插拔的可选指标

#### 实施门槛

- 指标 1–4、6 均为纯数学/纯 Python，可直接落进现有 L2/L3 框架
- 任何新增指标必须 **benchmark_version 升版**（`v1.0 → v1.1`）才进入公开比较，
  避免历史分数不可比
- 新增指标需补单元测试（纯 Python 用例进 contracts job）

---

#### 乐理层评测设计（和声稳定性 / 调性稳定性 / 动机多样性）

> 状态：**已实施（v1.1）**。把现有 L3 从「违规计数 + 终止式」扩展为
> **三个子块**：和声稳定性 `harmony_stability`、调性稳定性 `tonal_stability`、
> 动机多样性 `motif_diversity`。不新增 L6，保留 L1–L5 整体结构。
>
> 全部指标遵守：**只用 MusicXML 乐谱层、纯 Python、不用 ML 模型、不依赖语料标定、
> 结果确定**。每个指标必须在「真实曲目 vs 随机合法基线」上能拉开差距，否则不上线。

##### 共用底层（三个子块共享）

| 底层 | 做法 |
|------|------|
| **拍网格** | 按拍号定拍长：2/4、3/4、4/4 一拍 = 四分音符；6/8 一拍 = 附点四分音符。强拍：4/4 在拍 1/3，3/4、2/4 在拍 1，6/8 在拍 1/4。小节长度复用 `measure_length_quarters` |
| **和弦识别** | 每「一拍」为窗口，收集与该窗口重叠的音符 → **时值加权** 12 维 PC 直方图；`cnt/total ≥ 0.1` 的 PC 视为「结构音」，其余当经过/邻音；匹配 12 根 × {maj,min,dim,aug} 三和弦 + {maj7,min7,dom7,dim7,m7b5} 七和弦模板 |
| **调性估计** | Krumhansl-Schmuckler 模板相关：major `[6.35,2.23,3.48,2.33,4.38,4.09,2.52,5.19,2.39,3.66,2.29,2.88]`，minor `[6.33,2.68,3.52,5.38,2.60,3.53,2.54,4.75,3.98,2.69,3.34,3.17]`；12 主音 × 2 模式 Pearson r 取最大。输入为时值加权 PC 直方图 |
| **动机索引** | 每 `(staff, voice)` 非休止音高序列按时间排序；n=4 音滑窗 → 3 个带符号音程 `(Δ1,Δ2,Δ3)` 作为动机类型（移调不变）；dict 一次遍历建索引，O(N) |

##### 1. 和声稳定性 `harmony_stability`

| 指标 | 定义 | 方向 |
|------|------|------|
| `chord_explainability` | 可识别拍窗口（最佳模板覆盖率 ≥0.8）的比例 | 越高越稳 |
| `chord_fit_mean` | 可识别窗口最佳模板覆盖率均值 | 越高越稳 |
| `diatonic_chord_rate` | 和弦根音/三音质量属当前调内和弦（大调 I–vii°，小调含和声小调 V/vii°）的段比例 | 越高越调内 |
| `functional_validity` | 相邻和弦**功能进行**合法比例（只统计两端都调内的转移） | 越高越合法 |
| `harmonic_rhythm_changes_per_bar` | 和弦变化次数 / 小节数 | 描述性（不判好坏） |
| `harmonic_rhythm_strong_beat_rate` | 和弦变化落在强拍的比例 | 越高越合拍 |
| `harmonic_rhythm_interval_cv` | 变化间隔（小节）的 std/mean | 越低越稳定 |

功能映射（写死并公开）：

- 大调：T = {I, iii, vi}；SD = {ii, IV}；D = {V, vii°}
- 小调：T = {i, III, VI}；SD = {ii°, iv}；D = {V, v, vii°, VII}
- 合法转移：`T→{T,SD,D}`、`SD→{SD,D,T}`、`D→{D,T}`（D→SD 不算合法）
- 三音缺失（只有根音+五度）→ 只按根音音级判调内，不强行判质量

数据门槛：窗口需同时满足「≥2 个不同 PC 且 ≥2 个音符重叠」才参与统计；纯单声部
（无同时发声）→ `harmony_stability` 整体 `available:false, reason:"insufficient_polyphony"`。

##### 2. 调性稳定性 `tonal_stability`

| 指标 | 定义 | 方向 |
|------|------|------|
| `key_confidence` | 全曲 K-S 最佳相关 r_max ∈ [-1,1] | 越高越清晰 |
| `key_margin` | r_best − r_second（第一名与第二名差距） | 越大越确定 |
| `window_key_agreement` | 分窗（默认 4 小节，≥8 音）估计的 (tonic, mode) 与全曲估计一致的窗口比例 | 越高越稳定 |
| `window_tonic_agreement` | 同上但只比主音（避开关系大小调 K-S 歧义） | 越高越稳定 |
| `key_signature_agreement` | 全曲估计调 vs 谱面 `key_signature` 是否一致 | 布尔/比例，信息性 |
| `in_key_note_rate` | 音符数落入调内音阶的比例（**小调 = 自然小调 ∪ 和声小调**） | 越高越集中 |
| `out_of_key_step_rate` | OOK：16 分音符步长中含调外音的步数比例 | 越低越集中 |
| `modulation_count` | 窗口调性相对前一窗口发生变化的次数 | 描述性（转调不是错） |
| `related_modulation_rate` | 转调中落到近关系调（属/下属/关系调）的比例 | 信息性 |

与 L4 的分工：这里测**曲内自洽**；L4 的 `key_match` 是「谱面调号与 seed 一致」。
建议在 L4 补一项 `perceived_key_match_rate`（K-S 估计的续写调性 vs seed 调性），
用来发现「调号写对了但实际不在那个调」。

数据门槛：窗口音符不足或 PC 直方图只有 1 个 PC（相关无定义）→ 跳过；有效窗口
<2 → 窗口一致率标 null + reason。

##### 3. 动机多样性 `motif_diversity`

核心原则：多样性不能只看一个数（随机噪声的「多样性」也最高）。**丰富度**与
**重复/结构**必须成对报告。

| 指标 | 定义 | 说明 |
|------|------|------|
| `n_motif_types` / `n_motif_occurrences` | 不同动机类型数 / 总出现数 | 基础计数 |
| `motif_ttr` | n_types / n_occurrences | 丰富度（32 小节固定长度下可比） |
| `motif_norm_entropy` | H(动机分布) / log2(n_types)，∈[0,1] | 分布均匀度；全是同一动机→0，全不重复→1 |
| `motif_types_per_bar` | n_types / 小节数 | 每小节新动机数 |
| `motif_repetition_rate` | 属于「出现 ≥2 次类型」的出现数占比 | 与 TTR 配对：随机≈0，循环≈1 |
| `motif_long_range_rate` | 重复出现中与前次间隔 ≥4 小节的占比 | 是否跨乐句回到动机（有结构） |
| `motif_mean_recurrence_gap_bars` | 重复出现的平均间隔（小节） | 信息性 |
| `motif_transformation_rate` | 重复类型中其**倒影/逆行/逆行倒影**至少一种也出现的比例 | 高 = 动机有发展，不只是复读 |

可选补充（v1.1）：

- `longest_repeated_motif_notes`：重复出现的最大动机长度（音数）
- **样本间多样性**（跨 K=4 个样本，属生成系统多样性）：对同一 seed 的 K 个续写，计算
  动机类型分布两两 JS 散度均值 `sample_motif_js`；接近 0 = 模式塌缩

数据门槛：某声部音符数 <4 无动机；全曲 <4 个音 → `available:false, reason:"too_few_notes"`。

##### 区分度锚点（不是拍脑袋定指标）

对每个新指标跑三组锚点，确认能区分且方向符合预期：

| 锚点 | 期望 |
|------|------|
| 真实续写 / 真实语料 | 和弦可解释率、调性一致率高；动机重复率适中且长程复现 >0 |
| 随机合法基线（`baselines.py`） | chord_explainability 明显低、functional_validity 明显低、key_confidence 低、motif_ttr 高但 repetition≈0 |
| 动机重复基线（`motif`） | repetition 高、transformation 低、ttr 低 |

**任何指标如果在真实 vs 随机上拉不开，就不上线**（写进实现验收标准）。

##### 边界与诚实报告

- 单声部 / 无和声：和声子块 `available:false, reason:"insufficient_polyphony"`；调性、动机仍可算
- 无 key signature：PISR/OOK 用 K-S 全局估计调；`key_signature_agreement` 为 null
- 小调：音阶集必须含和声小调（升七级），否则导音全被判成调外
- 6/8 等复合拍：拍长/强拍从拍号推导，不写死 4/4
- 短曲 / 少音符：逐指标 null + reason，不填 0
- 噪声大的指标并列置信度（如 `window_tonic_agreement` + `key_margin`）
- 报告**不合成总分**：三个子块各自成节

##### 报告结构

`report.json` 的 `L3_theory` 扩展为：

```json
"L3_theory": {
  "available": true,
  "rules": { "parallel_fifths": {}, "parallel_octaves": {} },
  "ending_cadence": {},
  "harmony_stability": { "available": true, "chord_explainability": {}, "diatonic_chord_rate": {} },
  "tonal_stability":   { "available": true, "key_confidence": {}, "window_key_agreement": {} },
  "motif_diversity":   { "available": true, "motif_ttr": {}, "motif_repetition_rate": {} }
}
```

（现有 `parallel_fifths` 等平铺键与 `ending_cadence` 保留；新增三块为子对象。）

##### 版本门槛

- 新指标属**公开指标**：`BENCHMARK_VERSION` 从 `v1.0 → v1.1`，同时升
  `METRICS_VERSION` / `REPORT_SCHEMA_VERSION`，避免历史分数不可比
- 参数（窗口 4 小节、动机 n=4、模板表、功能转移表、K-S 模板、强拍定义）全部写死为
  模块常量并在版本说明里列出；调整参数必须升版本
- 纯 Python 测试进 contracts job：构造 I–IV–V–I 块状和弦验证 `functional_validity=1.0`、
  单声部验证 `available:false`、移调后动机类型不变、倒影被 transformation 捕获、
  C/G 大调分窗验证 agreement、6/8 强拍对齐

##### 建议实施顺序

| 优先级 | 内容 |
|--------|------|
| **P1** | 拍网格 + 和弦识别 + `chord_explainability` / `diatonic_chord_rate` / `functional_validity` |
| **P1** | K-S 引擎 + `key_confidence` / `window_key_agreement` / `PISR` / `OOK` |
| **P1** | 动机 n-gram 索引 + `motif_ttr` / `norm_entropy` / `repetition_rate` / `long_range_rate` |
| **P2** | 和声节奏三项、转调统计、`motif_transformation_rate` |
| **P3** | 样本间多样性 `sample_motif_js`、`longest_repeated_motif_notes`、`perceived_key_match_rate`（L4） |

---

### 待排期（远期 / 备选 / 搁置）

| 方向 | 优先级 | 说明 |
|------|--------|------|
| **Chopinote Bench 指标增强** | P1 | 见上节：乐理层三块（和声稳定性/调性稳定性/动机多样性）+ OOK/PISR/SC + 短时间窗熵 + 转移矩阵 + 原创性报告 |
| **SSF pairwise bias 备选** | P1 | 如果 SSF per-token 注入后和弦连贯性不足，启用 pairwise 余弦相似度 attention bias |
| **REMI-z 轨内连续备选** | P1 | 如果旋律连贯性明显不足，converter 排序改为轨内连续 |
| **B2 蓝图驱动升级** | P2 | A 给完整 blueprint，B2 主动设定每段理想参数区间 |
| **Voice-Stream Transformer** | P3 | 声部分流独立架构，共享底层 + 分流上层 + cross-attention |
| **MuseScore 插件版** | P4 | 轻量版做 MuseScore 插件，一键调用模型续写/生成 |
| **和声色彩编码** | 搁置 | 先看 SSF 能否隐式学到功能和声 |
| **P2: 手动 attention 性能优化** | 搁置 | 等 PyTorch 原生 custom bias API |
| **序列并行 / 多卡训练** | 搁置 | 单卡 48GB 当前够用 |

---

### v1.1 实施记录（已实施，2026-12-18）

Chopinote Bench 指标增强与乐理层评测**已全部落地**，版本号从 `v1.0` 升到
`v1.1`（`METRICS_VERSION=2`、`REPORT_SCHEMA_VERSION=2`）。

#### 新增模块

| 文件 | 内容 |
|---|---|
| `metrics/beatgrid.py` | 拍网格（拍号推导拍长/强拍；6/8 拍长 1.5、两拍都强） |
| `metrics/chords.py` | 和弦识别（12×9 模板 + 固定低音 tie-break）+ 和声稳定性 7 指标 |
| `metrics/tonality.py` | K-S 调性估计 + 调内音（PISR/OOK/SC/PCE）+ 分窗一致 + 转调 + 短窗熵 |
| `metrics/motif_metrics.py` | 动机多样性 10 指标 + 跨样本 `sample_motif_js` |
| `metrics/transitions.py` | 12×12 音级/时值转移矩阵 |
| `metrics/fmd.py` | 可选 FMD（可插拔 embedding，默认 unavailable） |
| `judge/debate.py` | 多角色/辩论式裁判 |
| `audit.py`（扩展） | symbolic fingerprinting 原创性报告 |

#### 接入点

- **L3**：`evaluate_theory_rules` 返回 `harmony_stability` / `tonal_stability` /
  `motif_diversity` 三子块；`aggregate_theory` 聚合为 `{mean,std,n}` 或
  `{rate,count,n}`；`sample_motif_js` 由 runner 传入
- **L2**：`pc_transition_js` / `duration_transition_js` /
  `pitch_distribution_overlap` / `duration_distribution_overlap` / `fmd`
- **L4**：`perceived_key_match_rate`（K-S 感知调性一致率）
- **L5**：`judge_mode="debate"` 走多角色/辩论（成对比较）→ `L5_judge.debate`
- **CLI**：`audit originality`；`evaluate --embedding-provider module:fn`；
  `--judge-mode debate`
- **报告**：`report.md` 渲染三子块与新 L2/L4 字段；仍不输出总分

#### 验证

- 全量 `pytest`：**769 passed / 45 skipped / 0 failed**（原有 686 + 新增 83）
- contracts 环境（屏蔽 music21 + numpy）：**177 passed / 9 skipped**
- `chopinote-bench demo --out /tmp/bench-v11 --n-seeds 4` 离线成功，报告含三子块
- 锚点（`tests/test_bench_theory_anchors.py` 10 项）验证方向：真实类锚点的
  `chord_explainability` / `diatonic_chord_rate` / `key_confidence` /
  `in_key_note_rate` 高于随机；随机 `out_of_key_step_rate` > 0；动机重复锚点
  `motif_repetition_rate=1.0`、`motif_ttr` 低于随机、`transformation_rate=0`；
  功能进行锚点（V→IV 非法）`functional_validity < 1.0`
- 自包含守卫仍通过（`tests/test_bench_selfcontained.py` 9 项）
- 已知诚实性：demo 的单声部续写 → `harmony_stability.available=false
  (insufficient_polyphony)`；4 小节 seed 音符不足 → `perceived_key_match_rate`
  为 None（不伪造）；FMD 无 provider → `available:false`

#### 边界

- 真实 seed 库仍待补充（锚点用合成数据验证）；真实语料锚点校准留到 seed 补齐后
- FMD 需外部 embedding provider（bench 不引入 torch）
- 多角色裁判仍用 FakeClient 测试；真实 API 调用需用户提供 key

---

### 考虑中的优化方向

> 详见 `docs/optimization_mathematics_v0.3.x.md`
>
> 注：Sequence packing、Voice-weighted loss、MTP、Circular SSF loss 已在 v0.3.4-opt1 落地；下表保留为训练验证与后续调优清单。

### 训练优化 (Phase A — 训练前)

| 方向 | 收益 | 工作量 |
|------|------|--------|
| **Sequence packing** | 1.5-2× 加速 | 改 collate_fn |
| **Voice-weighted loss** | 旋律/低音更准 | 改 train.py |
| **Embedding warmup** | fig/cadence 有效训练 | 改 init |
| **DPO 启用** | C 反馈闭环 | 配置 + 管线 |
| **LR range test** | 更优学习率 | 1 次扫描 |

### 架构优化 (Phase B — 训练中期)

| 方向 | 收益 | 工作量 |
|------|------|--------|
| **MTP (2-token)** | 和声连贯性↑ | 加 output head |
| **Circular SSF loss** | 调性重建更准 | 改 loss |
| **Section-gated attention** | 结构感知↑ | 改 sec_bias |
| **GQA** | 推理 1.3× 加速 | 改 attention |

### ABC 数学升级 (Phase C)

| 方向 | 说明 |
|------|------|
| **C→Reward Model** | 可微质量评分 |
| **B2→Contextual Bandit** | 自适应生成参数 |
| **B1→可微约束** | 训练时 soft penalty |

### 待排期（远期 / 备选 / 搁置）

| 方向 | 优先级 | 说明 |
|------|--------|------|
| **SSF pairwise bias** | P1 | 备选 attention bias |
| **REMI-z 轨内连续** | P1 | 备选排序 |
| **B2 蓝图驱动升级** | P2 | A 给完整 blueprint |
| **Voice-Stream Transformer** | P3 | 声部分流架构 |
| **MuseScore 插件** | P4 | 轻量版

---

## 附录

### 版本依赖拓扑

```
v0.3.0 (✅ tag)     v0.3.1 (✅ tag)       v0.3.2 (✅ 已实现)    v0.3.3 (✅ 代码完成)    v0.3.4 (训练)
─────────────────   ─────────────────    ─────────────────    ───────────────────    ────────
SSF + Voice + Fig   Voice Splitting ──→ Framework-C.S. ──→ 标注管线 LMDB ✅ ──→ 课程训练
                        │                    │               opt1 主题发展 ✅
                        ├→ 数据过滤 F1-F5     VoicePlan ⏳    opt2 功能和声 ✅
                        ├→ 五级分类            │               opt3 张力曲线 ✅
                        ├→ DurSat             Cadence Zone ⏳  opt4 对位 ✅
                        └→ Cadence             │               opt5 情感 ✅
                        ┌─────────────────────┘
                        │
                   v0.3.2-fix1~7 ✅
                   v0.3.3-annotate1 ✅
                   标注+作曲能力全完成
```

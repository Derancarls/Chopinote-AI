# Chopinote-AI Roadmap

> 已实现功能按版本号记录。Y 增量为大版本（架构/能力升级），Z 增量为小版本（优化/修复）。
>
> **当前状态 (2026-12-21)**：`v0.3.4` 是稳定代码基线，`v0.4.5` 为当前版本。
> v0.3.4 正式训练仍未启动，实际大模型/GPU 推理尚未验收。
>
> **v0.4.5**：八声部线装配（声部槽 = 原谱声部线，不再按音高排名；vocab 606→654）。
>
> **v0.4.4**：全局一致性审查 + 体量精简（跨包前后一致、静默失效参数接线、死代码/死脚本清理）。
>
> **v0.4.3**：Chopinote Bench 公开评测（模型无关、多维、可复现的续写评测，benchmark v1.1）。
>
> **v0.4.2 系列**（已完成，fix1~fix43）：拍号容量解耦（position 固定十六分、grid 32、
> vocab 606）、因果 SSF（三粒度 × 12 = 36 维，训练/推理同源）、Affect 接线、B1/B2 接线、
> 标注质量与语料自校准（验证规模 111 首 / 13269 小节）。
>
> **v0.4.2 系列关键修复速查**：fix1 空槽不凭空生成 Rest；fix2 position 固定十六分 + grid 32；
> fix3 position clamp 与 dramatic_curve 作用域；fix4/fix5 同步词表与测试；fix6 全局一致性审查
> 8 项 + 默认值契约测试；fix7 四声部手别归属；fix8 预留和声色彩空间接口；**fix9~fix11 SSF 改
> 因果累积滑动场**（消除训练期泄露，训练/推理 parity 已验证）；fix12 SSF 变化率 Δ 验证；
> **fix13 AffectCalculator 12 个死参数接线**；fix14 动机变形按「段 × 段内阶段」规划；
> fix15 CI 连续红修复 + 全局审查；fix16 版本号规范；**fix17 B1 乐理硬约束接线**；fix18 B2
> 自适应调节；fix19 diversity 不再恒 0.3；fix20 标注脚本 grid 16→32；fix21 SSF 转调/段重置/
> 缓存碰撞；fix22 SSF 测试盲区 + 二分优化；fix23 增量式 SSF（O(T²)→O(T)）；fix24 CI 5 项；
> fix25/26 GPT 审查 7 项（含 B1 音域、消融参数）；fix27 3 个顺序 bug + 2 个热路径性能；
> fix28~30 GPT 第二轮 4 项（Packing bool 掩码、Cadence 对比分组、Circular SSF 分组 roll、
> complexity 接线）；fix31/32 GPT 第三轮验收 5 项（Packing 不降级、B1 候选级屏蔽、Circular
> 测试、变拍号逐小节）；fix34 五视角深度审查（推理 SSF 均匀分布等 6 个 P0）；fix35 gen-audit
> 2 个 P0 + 6 个 P1；fix36~fix43 标注质量与普适性。
>
> **一个已勘查未实施的方向**：[Voice 槽由模型自主生成](#voice-槽由模型自主生成方向-a未排期)
> （序列形态与训练分布对齐）。
>
> 当前已知问题见 [`known_issues_v0.4.0.md`](known_issues_v0.4.0.md)。
>
> **历史设计文档说明**：本文提到的 `docs/*.md`（如 `ssf_encoding_v0.3.x.md`、
> `voice_splitting_v0.3.x.md`、`abc_engine_inference_loop.md` 等）为历史设计参考名，
> **多数未随仓库跟踪、可能不存在**；请以当前代码与 [`ARCHITECTURE.md`](ARCHITECTURE.md)
> 为准，不要据此假设其内容。`docs/OPTIMIZATION_PLAN.md` 亦未入库（被 `.gitignore` 忽略）。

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
  - [v0.4.4 系列](#v044-系列--全局一致性审查与体量精简)
  - [v0.4.5 系列](#v045-系列--八声部线装配)
- [待实施](#待实施)
  - [Chopinote Bench 指标增强](#chopinote-bench-指标增强已实施v11)
    - [乐理层评测设计](#乐理层评测设计和声稳定性--调性稳定性--动机多样性)
- [附录](#附录)

---

## 版本历史

---

## 初始阶段（未标记版本）

- **初始提交**：项目仓库初始化；数据集处理模块和配置文件。
- **Beta1.0 — 基础模型管线**：REMI Tokenizer（175 词表，Bar/Position/Track/Note_ON/Velocity/Duration）；
  MusicXML→REMI Converter（双轨钢琴、16 分格对齐、左右手分离）；MusicTransformer（6 层、
  d_model=256、8 头、~5.3M）；mmap 流式加载；gradient accumulation + warmup + cosine 训练；
  top-k + KV cache 推理与 MusicXML 导出。

---

## v0.1.0 系列 — 基础能力建设

- **v0.1.0-Beta5 — 乐谱标记系统**：10 种 token 类型（Clef/Dynamic/Hairpin/Artic/Ornament/
  Pedal/Slur/Repeat/Jump/Tempo）；`chopin` CLI 入口；pyproject 打包。
- **修复批次**：因果掩码、train.py 三项 bug、Loss NaN、KV cache 正确性。

---

## v0.1.1 系列 — 功能完善

- **v0.1.1-Beta4**：Tuplet 连音、TimeSig 拍号、converter priority 排序；词表 236→271。
- **云环境适配（CloudTrain 分支合并）**：setup_cloud.sh 一键部署、PDMX 预处理管道修复。
- **v0.1.1-Beta3**：7 种预设模板、移调增强、多轨保留；`chopin` 重命名、Windows GBK 兼容。
- **FlashAttention + fp16 + 调性标记**：SDPA 替代手动注意力；gradient checkpointing；
  30 个 Key 调性标记，词表 785→815。
- **v0.1.1-Beta5**：PDMX 离线移调增强、TensorBoard 监控；Octave/Arpeggio 标记，
  词表 831→837；乐器级复音上限、subtrack 级音域。

---

## v0.1.2 系列 — 模型升级与训练体系

- **v0.1.2-Beta1**：d_model 768→1024、n_layers 10→12、n_heads 12→16（74M→156M）；
  MIDI→REMI 管道、分层训练、13 个测试文件 87 项单元测试。
- **v0.1.2-alibi**：可学习 position bias → ALiBi；FP8Linear（可选）；词表 815→831。
- **v0.1.2-rope**：RoPE 旋转位置编码 + SDPA `is_causal=True` 快路径（4.1x 加速）。
- **v0.1.2-rope-measure**：`measure_embedding` 恢复小节位置感知（与 RoPE 互补）。
- **v0.1.2-rope1**：per-token-type accuracy；数据增强；Launch Control 点火控制台
  （preflight → launch → monitor → abort）；词表 837→872。
- **v0.1.2-rope2**：scripts 分目录、bs8 优化、预处理管道完善。
- **1.01B → 1.22B 扩参**：RTX 5090 OOM 修复、模型扩至 1.22B（后调为 1.21B）；
  `Trainer.load_checkpoint` 支持 vocab 扩展，自动复用旧 embedding。

---

## v0.1.3 系列 — ABC Engine 前身

- **v0.1.3**：MIDI 转换器、注意力掩码等 4 个 Bug 修复。
- **v0.1.3-eval — 乐谱打分层**：C 阶段前身，两层评分（广义 + 狭义），集成到 `chopin` CLI。
- **修复批次**：转调后音程主音更新、统一 `_infer_genre`、死代码清理。
- **v0.1.3-eval2 — ABC Engine 原型**：**A/B1/B2/C 四阶段闭环**（生成 → 评分 → 退回重写）；
  反馈控制器、多模块修复。

---

## v0.2.0 系列 — 渲染器与 DPO

- **v0.2.1 — 渲染器 + 反馈训练**：完整 REMI→MusicXML 渲染器（13 维同度测试）；
  **DPO 偏好微调** + 退回重写机制；上下文传播机制。

---

## v0.2.2 系列 — 项目结构整理

- **v0.2.2**：scripts 分目录（preprocess/train/generate/analysis）；.gitignore 清理；
  设计文件全历史用 filter-branch 清除、docs/ gitignored 本地保留；CLAUDE.md 重建。
- **v0.2.2-dev2**：tokenizer 微调、渲染器 bug 修复。

---

## v0.2.3 系列 — 段落感知 + 和弦感知架构

> 段落感知（`section_embedding` + `sec_bias` α/β/γ/δ + `SectionPredictionHead`）与
> 和弦感知（18 罗马数字 + 3 转位，vocab 908→929）在此引入。**和弦 token 与
> `chord_embedding`/`chord_bias` 已在 v0.3.0 移除**（由 SSF 承载调性/和声信息）。

- **v0.2.3-dev1 — 段落感知全栈**：section_embedding + type_embedding；sec_bias 四源可学习
  偏置（α 同实例凝聚 / β 同类型跨实例弱连接 / γ 跨类型分离 / δ 边界桥接，带 bar 距离指数
  衰减）；`SectionPredictionHead`（bars 65 / key 31 / type 23 类，后移除 bars 头）；
  `structure_annotator.py` 6 信号融合 + Viterbi；vocab 886→908。
- **v0.2.3-dev2**：段落感知 Bug 修复、CLI 集成与预设系统、测试覆盖。
- **v0.2.3-dev3 — 和弦感知全栈**：Structure→Harmony→Notes 三层层级生成；chord_embedding /
  chord_inv_embedding / ChordPredictionHead / Chord-Aware Attention Bias；三任务 loss；
  `chord_annotator.py` + `parallel_chord_annotate.py`（均已移除，历史脚本）；vocab 908→929。
  （历史设计参考：`functional_harmony_plan.md`，未入库。）
- **v0.2.3-dev4**：段落注意力手动 softmax → SDPA 4D mask（避免 cuDNN math backend OOM）；
  checkpoint 异步保存；loss reduction sum→mean；evaluate 新增 sec/chord accuracy。
- **v0.2.3-dev5 — bias 重算入 checkpoint + detach**：SDPA backward 在 attn_mask 需梯度时会
  物化完整 `(B,nH,T,T)` = 8 GiB；改为从原始 `(B,T)` 数据（~1 MiB）重算 + detach，
  省 6–8 GiB VRAM。
- **v0.2.3-dev6**：`evaluate()` 加 `torch.no_grad()`（eval ~3x、VRAM 31.2 GiB→安全）；
  `val_dataloader pin_memory=False`；CE loss NaN guard；README 双语重写。

---

## v0.2.4 系列 — 训练稳定性 + CLI 配置系统

- **v0.2.4-train1 — 训练稳定性与显存优化**：强制 `PYTORCH_CUDA_ALLOC_CONF`（expandable
  segments 等）+ `set_per_process_memory_fraction(0.85)`；模型直接 bf16 创建；resume
  步数偏移修复（`resume_offset = global_step`）；SDPA 不可用时回退手动 attention；
  optimizer param group 超参保留；eval 阶段 `empty_cache()`。
- **v0.2.4-config1 — CLI 配置文件系统**：`chopinote_cli/generation_config.yaml` 唯一配置
  （20 个生成参数 + 范围 + 说明）；`config.py` 的 `Config`/`load_config`/`validate`/
  `find_config`；优先级 `CLI 参数 > --preset > 配置文件 > 内置默认值`；新增 `--config`、
  `--random-seed`。
- **v0.2.4-dev1 — GPU 自动配置 + 推理优化 + 12 Bug 修复**：`auto_config.py` 硬件检测与
  推理/训练建议；`ModelConfig.from_gpu()`；`load_model()` 应用 dtype/TF32/FP8/compile；
  12 项 Bug 修复（seed 双重偏移、temperature 除零、KV cache 空列表守卫、RoPE cache
  dtype 等）；新增 `--lock-program` / `--rest-penalty` / `--max-polyphony` / `--key-bias`
  / `--prog-switch-*` / `--section-*` 等参数。
- **v0.2.4-train2 — Renderer 和弦修复 + 反馈空小节检测**：`pending_notes` 列表累积
  （音符丢失率 91%→54%）；`empty_measure` 加入 B1/B2 调整规则；`n_section_bars_classes`
  2048→128；sec_bars 从 section loss 移除；CPU 推理支持。
- **v0.2.4-eval — ABC Engine 默认启用 + A 阶段蓝图 + B 段落感知 + C 诊断**：A/B/C 默认
  对生成结果执行；`SectionStyleTarget.from_seed_section()`；`HarmonyContext.seed_contour`；
  B2 段落容忍度；`_cadence_placement_check`；`diagnose_bars()`；新指标
  `_max_polyphony_per_position_tokens` / `_token_type_kl_tokens` 等。
- **v0.2.4-eval2**：bars_head 从 `SectionPredictionHead` 移除（只保留 key_head + type_head）；
  平行五度重写为声部引导算法；B 调整乘入 `section_tolerance` 因子。

---

## v0.2.5 系列 — 模型优化 + ABC Engine v2 设计

- **v0.2.5-dev1**：effective batch 调至 64；DPO 微调自动化脚本；eval batch 增至 100。
- **v0.2.5-dev2 — QK-Norm + 嵌入增强 + 训练特性**：per-head RMSNorm + per-head Q/K
  scaling + attention logit soft-capping(cap=50)；`voice_count_embedding`、
  `measure_in_section_embedding`（zero-init）；Z-loss(1e-4)；EMA(0.999)；dropout 阶梯
  0.15→0.10(47000)→0.08(80000)；FP8 Linear 默认启用(warmup 500)；token 级加权 CE
  （chord ×0.5 / position ×2.0 / 重复 ×1.2）。
- **v0.2.5**：合并到 main。

---

## v0.2.6 系列 — ABC Engine v2 Phase 1

- **v0.2.6-abc1 — 规则实现**：新建 `chopinote_abc/`（零模型依赖）。A1DB（SectionPlan/
  ChordAtBar/SeedContext/StructuralFix、prefix 序列化、C→A1 修复写回）；A2DB + motif.py
  （MotifDNA、landmarks、purify_tokens、extract_dna）；A3DB（BarStats/SectionStats、
  追加式 bar_log、基线、趋势）；`plan_structure`/`plan_harmony`/`reharmonize_from_bar`；
  `BHardBans` 7 类硬约束 + `apply_zone_temperature` 温区退火；`stage3_iterative_generate`。
- **v0.2.6-abc2 — DPO 自动闭环 + C 增强 + 日志 + B1/B2 拆分**：`_run_eval_generation` →
  C 评分 → `write_reward_log`；reward_log ≥20 条自动拉起 DPO（LoRA QKV rank=8，3 epoch，
  merge）；`review_musicxml()` / `compare_tokens_to_xml()` / `CFeedback`；
  `ABCGenerationLogger`；B1/B2 指标分离。
- **v0.2.6-abc3 — 渲染器重写 + 日志重构 + 禁令调优 + FP8 推理**：`_render_raw_xml()` fast
  path（0.01s vs 540s，~100x，旧注释写 54000x 无代码依据）；`AsyncFileHandler`；上下文
  禁令 570→~150；Fallback 从 (96,3) 收紧到 (48,6)；密度 92→24.3 notes/bar；FP8 推理默认启用。
- **当前训练（2026-05-31 运行中）**：1.21B，24L/32H/2048d，RTX 4090 48GB，bs=8×accum2，
  bf16+FP8+checkpointing，VRAM ~22.7 GiB；Phase 1 预训练 step ~51000+/166000（~31%），
  train loss ~0.67；计划 166k 步 → Phase 2 MusicXML 微调 50k 步。

---

## v0.3.1 系列 — 声部拆分 + DurSat + Cadence 感知

> 依赖链：Voice Splitting → Data Filtering → Classification → 训练集拆分；同时补齐模型侧
> DurSat + Cadence 两个新信号注入层。

- **v0.3.1-data1 — 声部拆分（Converter 改造）**：`_voice_split_piano()` 四声部拆分（右手
  高音→V0、其余→V1；左手低音→V3、其余→V2；单音不拆分）；非钢琴数据映射 ❌ 未做。
- **v0.3.1-data2 — 数据过滤 + 分级**：`classify_complexity.py`（F1-F5 过滤 + 四指标
  Texture/Structure/Rhythm/Instr 分类 + 五级训练集拆分）。
- **v0.3.0 已实现（tag v0.3.0）**：词表重构（30 Key→12 Tonic，512 Program→43×4+4 Voice，
  +12 Fig，+5 Cadence，929→542；v0.3.2 per-voice Fig 后为 574，v0.4.2 grid 32 后 606）；
  `ssf_proj` + `SSFReconstructionHead`（当时 12 维，v0.4.2 改 36 维因果场）；voice/fig
  注入与 `_build_*_ids`；审计修复 10+ 项。
- **v0.3.1-model1 — DurSat**：`dur_sat_embedding`（当时 17 桶，v0.4.2 改 33 桶）；按声部
  独立追踪 `cum_dur[4]`；`_build_dur_sat_ids()` 由 dataset 动态算；B1 Rule 1/2/3。
- **v0.3.1-model2 — Cadence**：`cadence_embedding(6, d_model)`；`cadence_ssf_boost()`
  （PAC/IAC boost pos7+pos11、HC pos7、PC pos5、DC 不变）；`cadence_match` 修复。

---

## v0.3.2 系列 — 框架-内容分离 + VoicePlan + 乐句层

> 全部在 generate.py / ABC Engine 中实现，不涉及训练。

- **v0.3.2-gen1 — 框架-内容分离**：A1 `build_framework()` 预插 Bar/Tonic/TimeSig/Tempo/
  Program/Clef/Position/Fig/Cadence/Voice（Section 走侧信道）；内容槽采样禁框架 token；
  B1 禁令 570→6 条；框架 token CE loss ×0.1；旧 Key/Chord 引用清理。
- **v0.3.2-gen2 — VoicePlan**：`detect_active_voices()`（seed 出现 ≥3 次的 Voice）；
  A1 预填活跃声部、B1 兜底禁止 inactive Voice；`--voices 2/3/4` CLI 覆盖 ❌ 未做。
- **v0.3.2-gen3 — 终止式 Zone 生成**：段末 N bar 进终止区并自动插 `<Cad X>`；终止区温区
  （PAC −0.2 / IAC −0.1 / PC −0.15）；终止区 SSF boost ❌（后由 fix13 的
  `use_cadence_boost` 接入）。
- **v0.3.2-gen4 — 乐句层集成**：PhrasePlan + PhraseState；终止式趋近 SSF boost；乐句级
  温度微调；C 乐句评估。
- **v0.3.2-fix1~7 — 预处理路径迁移 + 全局硬编码修复 (2026-06-04)**：fast_converter
  Key→Tonic、降号规范化（Bb→A#）、MIDI Program→43 保留乐器映射、Tonic 剥离调式后缀、
  Dynamic 规范化与 fallback、`tokens_v3`→`tokens_v0.3.4` 全局迁移 + `rerun_all_v4.sh`
  token_lengths 步骤（`rerun_all_v4.sh` 已移除）；CLAUDE.md 新增禁止自动提交 + 版本号规范。

---

## v0.3.3 系列 — LMDB 标注管线 + opt1~5 作曲能力

> 从「生成音符」到「作曲」的结构性升级。opt1~opt5 五个方向 + 标注管线全部代码完成，零训练。

- **v0.3.3-annotate1 — SSF/Fig/Func v3 标注管线 LMDB 化 (2026-06-06)**：文件 JSON → LMDB
  集中存储（350GB map_size、1.6M 文件、11.2M keys、WRITE_CHUNK=100K 防 OOM、断点续跑）；
  `annotate_function.py` v3（尖锐模板 + ratio test + beat 级 + non-func 退化）；
  审计脚本 `audit_ssf_sample.py` / `audit_fig_func_sample.py`；算法一致性 100%、功能拍 65%。
- **v0.3.3-opt1 — 主题发展引擎 ✅**：MotifTransform 8 算子、DNA→Token 渲染、
  B2 发展策略选择器、`apply_motif_guidance`（强度 0.6→0.1 衰减）。
- **v0.3.3-opt2 — 功能化和声语法 ✅**：FunctionField 推断（T/SD/D/SDom/non-func）、
  `.func` LMDB 标注 v3（功能覆盖率 0.5%→65%）；`func_embedding` 与 DataLoader 加载 ❌ 待训练阶段。
- **v0.3.3-opt3 — 长程张力曲线 ✅**：DramaticCurve（曲式模板预置 + Cubic Hermite 插值）、
  B2 沿曲线调参、乐句联动。
- **v0.3.3-opt4 — 对位意识 ✅**：ContourBias（反向 +0.2、平行 −0.15、平行五八度 −1.0、
  解决 +0.15）；Voice Independence 评分。
- **v0.3.3-opt5 — 情感色彩量化系统 ✅**：AffectCalculator 八维（Brightness/Tension/
  Stability/Energy/Warmth/Depth/Motion/Closure）、情绪解析器、`AFFECT_PARAM_MAP`；
  `affect_proj`（需训练）❌ 待训练阶段。
- **运行时说明**：v0.3.3 模块在 Stage3 的接线状态见 `ARCHITECTURE.md` §6.8（v0.4.1 起
  由 `GenerationParams` 开关控制，多数默认 off；CLI 已传 `gen_params`）。

---

## v0.3.4 系列 — 数据预处理 + 渲染器 + 优化

- **v0.3.4 — Hand-based voice split + Cadence side-channel (2026-07-19)**：
  `_split_to_four_voices()` / fast_converter 统一手感知分割；forward 接受 cadence_ids；
  LMDBStore v5；路径统一 v3→v0.3.4。
- **v0.3.4-fix1**：MusicXML/PDMX/MIDI 全部走 `_split_to_four_voices()`（hand-based）。
- **v0.3.4-fix2**：evaluate 路径缺 cadence_ids 传参修复；File-mode cadence_ids 阻塞 fallback。
- **v0.3.4-fix3**：Renderer 4→2 merge（V0+V1→右手、V2+V3→左手）；structure_annotator
  LMDB 模式（`--lmdb-path`）；rerun_all_v4.sh 修复（该脚本已移除）。
- **v0.3.4-opt1 — 五项训练优化 (2026-07-20)**：Circular SSF loss ✅（默认关）、
  Voice-weighted loss ✅、Cadence contrastive loss ✅（默认关）、MTP output heads ✅（默认关）、
  Sequence packing ✅（默认关）——代码实现，待训练验证。
  > v0.4.0-fix1 将辅助输出改为显式 `return_aux=True`：训练路径仍请求 Section/SSF/MTP/
  > Cadence 辅助头；推理默认只返回 logits。
- **预处理管线全量运行 (2026-07-19~20)**：PDMX→token 253,814（60s）；MusicXML→token 4,135
  （283s）；MIDI→token ~1.37M（3h15min）；结构标注 1,614,654；去重+划分 1,605,578 tokens /
  15.3B total；LMDB 迁移与 SSF/Fig 标注后续完成。
- **验证结果**：Token 语法 200 抽样 99.5% 通过；钢琴音符保留率 100%；零空文件/损坏文件。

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

voice_same/samepos 改为 attention bias 并贯穿 KV cache；文档同步词表 574、Section
side-channel、v0.3.4-opt1 状态；AGENTS 同步 v0.4.X；pyproject → 0.4.0；新增 known-issues。

### v0.4.0-fix3 — 第二轮全链路一致性修复

| # | 内容 | 状态 |
|---|------|------|
| 1 | **KV cache**: 多 token chunk 因果掩码、滚动窗口绝对 RoPE 位置、2D padding mask 对齐 | ✅ |
| 2 | **DurSat/Voice**: Position→后随 Voice 查找、双位置注入、packed sequence 边界重置 | ✅ |
| 3 | **Stage3**: 每次重试重建 A2/A3，结构修复后重建 harmony/phrases，C fatal 进入重试/中止 | ✅ |
| 4 | **内容槽语法**: start/note_pending/velocity_seen/rest_pending 状态机 | ✅ |
| 5 | **ABC 审查**: 钢琴双谱表 Token↔XML 映射、跨声部平行五/八度、真实终止式检测 | ✅ |
| 6 | **C→B 禁令**: 绝对 MIDI 转主音相对 Note_ON，持久 pitch/interval/octave bans | ✅ |
| 7 | **框架兼容**: 多 Program Voice→Program 映射、Motif 首音、Fig per-bar reset、旧 checkpoint behavior_version | ✅ |
| 8 | **回归覆盖**: 228 passed / 45 skipped | ✅ |

### v0.4.2-fix1 — 空槽不再凭空生成 Rest（提交 233f06f）

框架在每个 position 为每个声部预留 Voice 槽，模型未出音符的槽原先被补
`<Rest><Duration>`。这既偏离训练分布（converter 只在声部实际发声处产出 token，
其 `<Rest>` 来自源谱显式休止符且不带 Voice 标记），又消耗该声部的时值预算：
`fallback_dur` 最多 4 个 grid 单位，四个凭空的 Rest 就填满 16 格小节，后续 position
全部被 `remaining <= 0` 跳过。用 `lucy_seed_C_major_4bar` 回放：修复前只生成 3/7 个音符，
修复后 7/7，凭空 Rest 从 10 降到 0。模型自己采样的 `<Rest>` 保留。

---

## v0.4.2 系列 — 拍号容量解耦、因果 SSF、情感接线与一致性修复

### v0.4.2-fix36~fix43 — 数据标注质量与普适性（已实施）

> **一句话**：用 music21 自带 MusicXML 跑通全流程，逐条手工核对标注质量，把在 6 首曲子上
> 标定出来的经验参数改为面向任意语料的普适方案。

**验证规模**：端到端 6 首真实钢琴曲（319 小节 / 40227 token，`joplin/maple_leaf_rag`、
`bach/bwv846`、`schumann_clara/polonaise_op1n1`、`schumann_clara/opus17/movement3`、
`cpebach/h186`、`schumann_clara/polonaise_op1n3`）；普适性验证 111 首 / 13269 小节
（music21 分层抽样，26 目录，14~20 世纪，避开 bach 偏斜）。

**一键端到端管线**：`scripts/run_e2e_pipeline.py` — MusicXML → token → LMDB → 5 个标注
（SSF / func / cadence / section / fig）→ 渲染 → 往返检查 → 复杂度分类 → 汇总报告；
往返 100% 一致（渲染后音高数 = 原始 NOTE_ON 数，6 首 1581/601/856/2272/831/966）。

**发现的管线 bug**：

| 脚本 | 问题 | 后果 |
|------|------|------|
| `classify_complexity.py` | `duration_overflow` 用 `cum_dur` 全局累加 | 4 声部各满 16 帧累到 64 必超容量 → overflow_rate 67%~90%，**100% 被 reject**；改用 `current_pos + dur` |
| `annotate_sections_v2.py` | Viterbi 末段无长度约束 | 末段可只有 1 小节（MIN_SECTION_BARS=6 失效）→ 强制 `n - i >= min_bars` |
| `generate_ssf.py` / `annotate_function.py` | 进度文件路径硬编码 `/root/autodl-tmp` | 非 AutoDL 环境崩溃 → `CHOPINOTE_PROGRESS_DIR` 可配置，回退 LMDB 同级 `.progress/` |

**标注质量修复（fix37~fix41）**：
- 织体（`generate_fig.py`）：`_is_alberti` 加三条件（周期内 ≥3 不同音高 + 上下行均衡
  ≥0.7 + 极值音重复，BWV846 94%→88% arpeggio）；`_is_stride` 只统计同小节内 + 强拍在
  低音区；`_is_waltz` 按小节判断；改**全小节合并分类**（合并所有 voice，`bar_figs` 各
  voice 填同值）；拍号感知强拍 `beat_frames_of()`；`block` 改按比例（和弦 position 占比
  ≥50%）；移除 `countermelody` 判据。
- 功能和声（`annotate_function.py`）：模板扩展为调内各级（T: I/iii/vi、SD: ii/IV、
  D: V/vii°、SDom: 各副属），补小调和弦；beat 级保留原单一模板（扩展模板会让单拍窗口
  相似度趋同 → 479 non-func、cadence 从 6 降到 0~2）；bar 级补 `func_distinct`。
- 终止式（`annotate_cadence.py`）：PAC 要求大三和弦三个音齐全、IAC 要求活跃音级 ≥3；
  移除 `ratio>2.5→PAC` fallback；调用方跳过空类型。
- 主音提取（`converter.py`）：`KeySignature.asKey()` 永远解析为大调 → 用 `analyze('key')`
  校正，但只在同调号、不同模式（关系大小调）时采纳。
- C 层指标（`metrics.py`）：`syncopation_ratio` 改统计有音符起音的 position 并用拍内偏移
  量；依赖 `<Chord>` 的 3 个指标诚实跳过；`melodic_contour` 判别力不足跳过；
  `compute_all_metrics` 支持 `seed_tokens`；指标数 27→23。

**普适性改造（fix42~fix43）**：移除过拟合的调外音级规则（6 首上验证的「含升降号→SDom」
在 111 首上使 SDom 从 12% 涨到 44%）；加平局检测（23.6% 小节余弦相似度完全相等 → 判
non-func 更诚实）；`RATIO_THRESHOLD` 1.05 的"精度"被证明是虚假的（1.02~1.05 平坦区）；
Markov 转移概率由手写改为实测分布并降 `_MARKOV_WEIGHT` 0.2→0.1；新增
`calibrate_from_corpus` / `calibrate_markov_from_corpus` 语料自校准。

**已知遗留**：m29 的 C-F-G 判 non-func（信息不足）；BWV846 bar33 PAC 在末小节受
`MIN_SECTION_BARS=6` 约束（终止式在乐曲末尾，不放宽）；111 首仍小样本。

**验证**：`tests/test_audit_fixes_round4.py` 增至 43 项；**550 passed / 45 skipped / 0 failed**；
e2e：319 小节 / 40323 token / 36 段落 / 57 终止式 / 往返一致。

---

### v0.4.2-fix2 — 拍号容量解耦：固定十六分 position（已实施）

**问题**：`quarter_per_position = 4.0 / grid_size` 把 position 时值与 token 数量绑在一起，
隐含"一小节 = 4 quarter"，长于 4/4 的拍号都会截断（5/4 6/4 3/2 4/2 9/8 12/8）。

**解法**：三件事解耦：

```
quarter_per_position = 0.25          # 固定十六分音符，不随 grid 变
grid_size = 32                       # 只控制 Position/Duration 词表大小
bar_capacity = num * 4 / den / 0.25  # 按拍号算：4/4→16, 6/4→24, 4/2→32
```

改动：`REMITokenizer.bar_capacity()`；qpp 固定 0.25（converter/renderer/fast_converter/
roundtrip_test）；grid_size 默认 16→32、vocab 574→606；B1 三个 ban 函数加 `bar_capacity`
参数；生成循环按 TimeSig 更新容量；框架 position 数与 A3 bar_fill 按拍号算；DurSat 桶
17→33；34 处显式 grid_size=16 实例化同步。

**验证**：14 个拍号 bar_capacity 全部正确；6/4、4/2、12/8、5/4、9/8 音符不截断；
6/4 roundtrip 铺满 6 quarter；变异检验（qpp 改回旧公式 → 6 测试失败）；
`tests/test_time_signature_capacity.py` 28 项。

**代价**：vocab 574→606，旧 checkpoint 失效；Position/Duration 语义变化，**LMDB 语料
需全部重新标注**；DurSat embedding 17→33 桶。

---

### v0.4.2-fix3 — 架构说明书提取中发现的两处回归修复（已实施）

撰写 `ARCHITECTURE.md` 时发现并修复：**position_ids clamp(0,15)**（Position 16-31 被压到
15，破坏 6/4、4/2 的 voice_samepos 判定 → 改 `max_grid_position`）；**use_dramatic_curve
启用即 NameError**（`form` 不在 `_stage3_generate_once` 作用域 → 加入签名并由两处调用点
传入）。回归测试 `tests/test_v042_audit_fixes.py`：真实 dramatic_curve 代码块在 5 种 form
下执行 + AST 验证签名与调用点 + clamp 源码断言。变异检验：form 移出签名 → AST 测试失败。

### v0.4.2-fix4 — 同步规范文件与测试配置的过时词表（已实施）

AGENTS/CLAUDE：vocab 574→606、grid 16→32、补充「grid_size 只界定 Position/Duration 词表
上界，小节容量由 bar_capacity 决定」；dataset 描述改 LMDB(v5)+sidecar；renderer 提速按
代码注释改为 ~100x；ABC 接线状态更新。测试：`conftest.py` tokenizer fixture 16→32，
7 处写死 574→606，smoke 脚本期望 logits 形状同步。

### v0.4.2-fix5 — 修正 CI 失败的 converter 默认 grid_size 断言（已实施）

四个 converter 默认 grid_size 改 32 后，`test_smoke.py` 4 处与
`test_midi_and_loss_mask.py` 仍断言 16；保留 `MIDIToREMI(grid_size=16)` 的显式传参断言。
验证：本地 CPU torch 复现 CI full job，302 passed / 45 skipped。

### v0.4.2-fix6 — 全局一致性审查修复（已实施）

静态全局审查（3 个并行只读代理）后修复的 8 项，按危害排序：

| # | 缺陷 | 后果 | 修复 |
|---|------|------|------|
| 1 | **`process_midi_file_fast` 默认 `grid_size=16`**，生产调用方不传参 | MIDI 语料（85%）按 grid-16 生成、ID 在 grid-32 词表里含义全错；`max_id < vocab_size` 断言 573<606 照样通过（静默损坏） | 默认改 32 |
| 2 | `validate_generation._positions_for_time_sig` 用 `num*grid_size//den` 当容量 | grid≥16 后所有拍号都返回 grid_size，4/4 溢出校验失效 | 改用 `bar_capacity_for` |
| 3 | `roundtrip_test` 默认 grid=16 | Position≥16 被压到 15，保真度失真 | 默认改 32 |
| 4 | `bar_capacity` 是 `@staticmethod` 且默认 32 | `REMITokenizer(grid_size=16).bar_capacity('6/4')` 返回 24 但该实例没有 `<Position 16>` | 改实例方法；保留静态版 |
| 5 | `dur_sat_buckets` 与 `grid_size` 隐式耦合 | 旧 checkpoint(17 桶) 配 grid-32 数据静默越界 | 三处统一从 ModelConfig 推导 + 断言 `== grid_size+1` |
| 6 | `decision.py` ban 函数 `grid_size: int = 16` 默认值 | 省略参数时 Duration 17-32 永不进禁集 | 默认 None → 从 tokenizer 推导 |
| 7 | `affect._compute_energy` 用 `p < 16` 硬上界 | Position 16-31 不计入 syncopation，长拍号后半段统计失真 | 改用 `p % 4 != 0` |
| 8 | `test_time_signature_capacity.py` 的 `importorskip('music21')` 在文件中间 | 无 music21 时整文件 28 项全跳过，含 22 项纯 Python 契约测试 | 改 `@requires_music21` 只用于 2 个端到端测试 |

**新增 `tests/test_defaults_contract.py`**：把散落 5 处的默认值收敛成单一真值表，
固化 `dur_sat_buckets == grid_size + 1`。变异检验：默认改回 16 → 2 项立即失败。
**CI 完善**：contracts job 纳入默认值契约测试；两 job 加 pip 缓存；full job 显式报告
CUDA-gated 跳过数（39/43 在 `test_fp8_linear.py`）。

### v0.4.2-fix7 — 四声部拆分的手别归属修复（已实施）

`_split_to_four_voices` 两个硬伤：`n <= 1` 短分支写死 V0（左手低音被标成女高音）；
单 sub 多音按 rank 分配（左手和弦占满 V0/V1/V2）。根因是 `sub` 只是「同一 program 内第
几个 part」，对单谱表/多轨/单手片段不成立。修复：先按各 sub 整体音区中位数判高/低音手，
再在手内分配（单音→V0/V3；单 sub 多音→对应声部对，最低音拿边界声部，多余音并入第二
声部）。新增 `tests/test_voice_split_semantics.py` 18 项；变异检验（单音改回硬编码 V0 →
2 项失败）；验证 340 passed / 45 skipped。

### v0.4.2-fix8 — 预留和声色彩空间接口（只预留，未实现）

三层和声表示的第二层「和声色彩空间」只预留结构：ModelConfig `use_harmony_color=False` /
`harmony_color_dim=0` / `harmony_color_loss_weight=0.1`；`dim>0` 时才创建
`harmony_color_proj = Linear(dim, d_model)` 并注入 forward；契约测试 2 项（默认 0 增量、
启用后增量恰为 `dim × d_model`）。**关键不变量**：默认零参数、零行为变化、旧 checkpoint
完全兼容。未确认项：三维轴定义（张力/温度/方向）未经证实，详见 ARCHITECTURE 附录 D。

### v0.4.2-fix9 — 因果滑动 SSF 核心算法（已实施）

旧实现先统计整段/整小节直方图再平铺给段内每个 token → 位置 t 的输入包含 t 之后才出现的
音符（训练期信息泄露）。新增 `scripts/generate_ssf.py::compute_ssf_causal()`：

```
SSF[t] ∈ R^36 = concat(Tonic[t], Local[t], Beat[t])
窗口 [边界, t] 闭区间（含 t）；统计「在响」音符（onset ≤ t 且 onset+dur > 边界）
权重 = 音符在窗口内的实际响时长（延音跨小节切开各段各算）
归一化 = 概率分布，空窗口 → 均匀 1/12
Tonic[t] 段首→t，段末归零；Local[t] 小节首→t（绝对值，非 delta）；Beat[t] 拍首→t
每拍帧数 = round((4/den)/0.25)：4/4→4, 6/8→2, 4/2→8
```

修掉两个因果漏洞：同帧 token 无法区分先后（引入 token 序位判据）；未完成音符的依赖
（按「至少响 1 帧」兜底）。测试 `tests/test_ssf_causal.py`；变异检验：移除 token 序位
判据 → 因果性测试立即失败。

### v0.4.2-fix10 — SSF 接线到 dataset 与模型（已实施）

`dataset.py` 新增 `_build_ssf_causal()` 从 token 序列现场计算（取代旧
`_build_ssf_from_func_ids` 查模板展开）——保证训练/推理同一路径，省一次 350GB 数据往返；
文件级缓存 key 用内容哈希而非 `id()`。`config.py` ssf_dim 12→36；`ssf_proj` /
`ssf_reconstruction_head` 自动变 36 维。新增 4 项接线测试。

### v0.4.2-fix11 — 推理侧改用同一套因果 SSF（已实施）

推理侧原按小节平铺（`ssf_fields = [ssf_by_bar[bar_ids[i]] ...]`），与训练侧泄露同源。
改为对当前完整前缀调用 `compute_ssf_causal` 取最后 n 个；保留双重兜底（`ssf_dim != 36`
或异常 → 中性均匀分布，不再退回 12 维 func 模板）。新增 parity 测试：n=1/3/8 三种截断下
逐位一致。

### v0.4.2-fix12 — SSF 变化率 Δ 的特征验证（无模型分析，未接入）

| Δ 定义 | 全零行 | 与 SSF 相关 | 判定 |
|--------|-------|------------|------|
| 相邻帧 t-1 | **72.5%** | +0.173 | ❌ 不可用 |
| **一拍前 t-4** | **12.5%** | +0.342 | ✅ **推荐** |
| 两拍前 t-8 | 4.4% | +0.424 | 开始冗余 |
| 一小节前 t-16 | 6.7% | +0.421 | 开始冗余 |

逐粒度 |Δ|（lag=4）：Tonic 0.006 / Local 0.024 / **Beat 0.069**（≈Tonic 11 倍）→ 建议
形态 36 + 24 = 60 维。新增 `scripts/analyze_ssf_delta.py` 五项分析。样本仅 936 token，
结论为方向性参考；**本轮只做分析，不实现接入**。

### v0.4.2-fix13 — AffectCalculator 12 个死参数接线（已实施）

`AffectCalculator` 算 8 维、`apply_affect_bias()` 映射 13 个参数，但实测 13 个里只有
`temperature` 生效。新增 `chopinote_abc/affect_wiring.py`（~300 行）把 12 个参数接到
logits（major_key_bias / dissonance_tolerance / tonic_field_strength /
modulation_allowance / density_ceiling / rest_penalty / register_bias_low/high /
harmonic_rhythm / step_bonus / leap_penalty / cadence_strength）。**关键发现**：
`AffectBias` 字段是**绝对参数值**，第一版当增量用导致中性情感也改变默认行为 → 修正为
「当前值 − 中性基准值」并写成不变量测试。同时修 `tonic_field = [0.5]*12` 硬编码
（改为本 bar 音级直方图）；CLI 补 `--affect-bias` 并传 `gen_params`。测试 17 项
（中性情感零影响、逐参数真的改变 logits、方向正确性、偏置有界、CLI 链路完整）；
变异检验：major_key_bias 失效 → 2 项失败；验证 376 passed / 45 skipped。

### v0.4.2-fix14 — 动机变形按「段 × 段内阶段」规划（已实施）

原实现 `bar_in_section` 写死 0 → 恒选 statement（`transform=None`）再 fallback inversion，
`DEVELOPMENT_STRATEGIES` 5 策略表被完全绕过；整曲只算一次；`action.transpose` 取到未用。
修复为按「段 × 段内阶段」规划：段首 5% statement（原形）/ 段中 50% restatement（属调 +7）
或加权抽变形算子 / 段末 95% closing（fragment）或 climax；引导强度 0.6→0.15 衰减。
测试 10 项（`tests/test_motif_planning.py`）；变异检验：`bar_in_section` 退回写死 0 → 源码
断言失败；验证 386 passed / 45 skipped。

### v0.4.2-fix15 — 全局一致性审查 + 修复 CI 连续红（已实施）

**CI 根因链**：`converter.py` 顶层 import music21 → `__init__.py` 顶层 import converter →
`test_defaults_contract.py` 真实导入 → contracts job（只装 pytest pyyaml）失败。修复：
`chopinote_dataset/__init__.py` 改 PEP 562 惰性导入（只急切导入 tokenizer）；默认值检查改
**AST 静态解析**（含继承链）；新增 2 条轻量性契约测试。验证：模拟 contracts 环境从
16 failed → 22 passed。

**同时修复**：推理侧 SSF fallback 语义错配（退回 12 维 func 模板会在尾部补 24 个 0.5 →
改中性均匀分布）；文档与代码不一致多处（ssf_dim 12→36、LocalField 非 delta 等）。
验证：392 passed / 45 skipped。

### v0.4.2-fix16 — 版本号规范修正（已实施）

分支上 `v0.5-a1/a2/a3/a4/b/c/d` 违反版本号规范 → 映射为 `v0.4.2-fix9~fix15`；同时把
`docs/V0.5_PLAN.md` 改名为 `docs/OPTIMIZATION_PLAN.md`（本地未入库），并对 8 个提交的
提交信息做历史重写（tree 哈希前后一致）。

### v0.4.2-fix17 — B1 乐理硬约束接线（此前完全空转，已实施）

`BHardBans` 定义 12 个字段，但 7 个乐理字段（parallel_fifths / parallel_octaves /
voice_crossing / out_of_range / extreme_leap / unresolved_leading_tone /
contour_violation）填充点全为 0。根因：`constraints.py` 早已实现检查但生产代码从未调用。
顺带修正约束函数缺陷（按 `<Voice N>` 归属配对、SATB 约定检测交叉、返回真实禁令 token）。
新增 `use_theory_bans`（默认 True）、`_extract_voice_last_notes()`、`_apply_theory_bans()`。
实测：注入平行五度后 `parallel_fifths` 从 0 变 2 个 token；合法乐句无误伤。
（注：AGENTS 曾写的 `VOICE_RANGE` 在代码里不存在，实际音域表是 `GM_INSTRUMENT_RANGES`。）

### v0.4.2-fix18 — B2 自适应调节链路修复（此前断裂，已实施）

`BFeedback.on_bar_complete()` 返回的 `adjustments` 恒为 `{}`，`apply_adjustments` 永不
执行。现按情况填充：B1 得分 <0.75 → 降温度、降复杂度；连续空小节 ≥2 → 升温鼓励探索；
密度 >14 → 降温收敛。实测 B1=0.4 时产出 `{'temperature': -0.03}`。

### v0.4.2-fix19 — diversity_score 不再恒为 0.3（已实施）

`compute_diversity_bonus(all_tokens, [], tokenizer)` 因 `previous_generations` 为空永远
返回 0.3。改为优先用 `seed_tokens` 作为参照（与种子差异越大 → 多样性越高），无种子才退回
中性值 0.3。

### v0.4.2-fix20 — 两个数据标注脚本的 grid 16→32 遗留错误（已实施）

`classify_complexity.py` 用 `GRID_SIZE = 16` 生成 Position/Duration 列表（Position 只覆盖
0..15、溢出判断拿词表上界当容量）→ 改 `REMITokenizer().grid_size` + 按 `<TimeSig>` 动态
更新 `_bar_capacity_limit`；`annotate_sections_v2.py` 的 `REPEAT_TIDS={386..389}` /
`JUMP_TIDS={390..394}` / `POSITION_TIDS=range(5,21)` 在 grid-32 词表里实际是
`<Dynamic p..sfp>` → 全部改 `encode_token` 动态解析 + `<MASK>` 哨兵防御。测试 9 项
（`tests/test_annotation_grid_consistency.py`）。

### v0.4.2-fix21 — SSF 的三个真实缺陷：转调 / 段落重置 / 缓存碰撞（已实施）

① 转调后主音锚定错误：每个音符记录 `tonic_pc_at_onset`，`_hist` 先还原绝对音级再相对当前
主音取模；② TonicField 从不按段落重置：新增 `TokenDataset._section_start_bars_for()`，
dataset/generate 两调用方都传入；③ SSF 缓存 key 只取头尾 16 token 会碰撞 → 改用全序列哈希。
测试 8 项（`tests/test_ssf_tonic_section_cache.py`）。

### v0.4.2-fix22 — 补齐 SSF 测试盲区 + 性能优化（已实施）

重写转调测试为精确断言（C 段只弹 C-E-G、转 G 段不弹音，断言最后 TonicField 精确落在
音级 5/9/0）；加 3 段（C→G→D）重置用例；性能优化：按 onset 排序 + 二分查找收窄候选
区间（64 小节 2.509s→1.031s，2.4x）。新增 2 项性能测试；验证新增 6 项（共 14 项）。

### v0.4.2-fix23 — 增量式 SSF 计算（推理侧 O(T²) → O(T)，已实施）

推理侧每步都对完整前缀调 `compute_ssf_causal` 只取最后 n 个 → O(T²)（2048 token 203s）。
新增 `IncrementalSSF`（`feed()`/`feed_many()`/`last_rows()` + prefix LRU 缓存），接入
`_build_inference_conditioning(..., ssf_state=...)`。两个坑：`<Note_ON>` 到 `<Duration>` 之间
还有 `<Velocity>`（Note_ON 立即按 1 帧登记、Duration 到达时更新）；中途 `<TimeSig>` 需回溯
`_recompute_frames()`。效果：2048 token 202.98s→0.613s（331x）；训练侧仍用一次性
`compute_ssf_causal`（增量版略慢）。新增 `scripts/bench_ssf_perf.py`；测试 10 项（共 27 项）。

### v0.4.2-fix24 — 修复 CI 的 5 个失败（误用不存在的 self.tokenizer，已实施）

`TokenDataset` 从未设置 `self.tokenizer`；`_section_start_bars_for` 直接 AttributeError，
`_build_ssf_causal` 静默退化成默认 grid/拍号。修复：两处改为方法内显式创建 tokenizer；
补 `_Fake` 类缺失方法；新增 2 条回归测试（AST 禁止运行时 `self.tokenizer`）。

### v0.4.2-fix25/26 — GPT 全局审查发现的 7 项问题（已实施）

- **P1-1 段落重置对真实训练数据完全失效**：`_section_start_bars_for` 只扫 `<Section>`
  token，而标注管线不修改 token 序列 → 真实语料 TonicField 永不重置、与推理侧不一致。
  修复：优先读 LMDB 侧信道 `section_bar_boundaries`，退化才扫 token；缓存 key 覆盖段落边界。
- **P1-2 IncrementalSSF 并非真 O(T)**：`_hist()` 仍遍历全部历史音符（实测 µs/token 随长度
  上升）→ 诚实标注 docstring 为 O(T·N)，基准脚本新增场景 C 测增长率。
- **P1-3 训练时大量 GPU-CPU 同步**：`build_voice_position_ids()` 在 collate（CPU）阶段
  预计算（4096 token 43.9ms→3.5ms，12.7x，逐位一致）。
- **P1-4 消融参数全部失效（最危险）**：`_GEN_OVERRIDE_KEYS` 13 个 ABC 开关因
  `stage3_iterative_generate` 没收到 `gen_params` 全保持默认 → 新增 `_build_generation_params()`。
- **P2-1 SSF 缓存无界** → OrderedDict 有界 LRU（默认 64）。
- **P2-2 变拍号未处理** → 检测到多拍号发 RuntimeWarning（后由 fix31 改为真正逐小节正确）。
- **P2-3 评分失败伪装成有效分数** → 新增 `score_invalid` 标记，汇总排除、不写 reward_log。
- **附带 B1 收尾**：新增 `_apply_range_bans()`（`GM_INSTRUMENT_RANGES` + 当前主音换算），
  `use_range_bans` 默认开；CLI ABC 开关从 1 个扩到 8 个。
- 验证：新增 18 项测试，475 passed / 45 skipped。

### v0.4.2-fix27 — 全局深度审查：3 个顺序 bug + 2 个热路径性能问题（已实施）

① **B1 乐理约束被 `clear()` 清空**（`_apply_theory_bans` 在 bar 分支开头填、末尾
`clear()` 立刻清掉 → fix17 实际从未生效）→ 移到 `clear()` 之后；② **音域约束有 1 token
延迟**（在 `merge_all()` 之后填）→ 移到之前；③ `_current_program` 生成中不更新 → 在
PROGRAM 分支更新；④ 热路径性能：`_apply_range_bans` 加缓存（18x）、`_apply_c_octave_bans`
改索引赋值（9x）；⑤ 补 ROADMAP 缺的 fix16/fix24 章节。验证：480 passed / 45 skipped。

### v0.4.2-fix28~30 — GPT 第二轮审查：4 项（已实施）

① Sequence Packing 稠密掩码必然 OOM（B=32/T=4096 float32 2.15GB）→ 当轮改为自动降级
（后由 fix31 推翻）；② Cadence 对比损失不按 seq 分组 → 加 `seq_ids` 按 `(seq_id, ctype)`
分组池化；③ Circular SSF Loss 对整个 36 维 roll 会把 Tonic 尾部移进 Local → 改按 3 组 ×
12 维分别 roll；④ `complexity` 参数无实际效果 → 在 logits 偏置处接入（高复杂度压 Rest 与
长时值、低复杂度抬高、5 中性，只作用于 start）。附带发现 `GenerationParams` 多个死参数
（`rest_penalty`/`key_bias_strength`/`max_polyphony`/`lock_*`/`prog_switch_*` 0 读取）。
验证：新增 6 项测试，486 passed / 45 skipped。

### v0.4.2-fix31/32 — GPT 第三轮验收：5 项（已实施）

① **Packing 降级方案本身就是泄漏**（改 A 段内容后 B 段输出变化 0.053）→ 改回不降级，
改用 bool 掩码（B×T×T 仅 0.54GB，上限 1.5GB），模型侧 `torch.where(mask, 0.0, -inf)`；
② **B1 从事后标记改为候选级屏蔽**（`_candidate_theory_bans()` 在采样前回答"当前声部若采出
音程 X 会不会与另一声部形成平行五/八度"）；③ complexity 补可测量性验证（logits 级单调性 +
端到端差异）；④ Circular SSF 补数值级旋转不变性测试；⑤ 变拍号从告警改为真正逐小节正确
（frame = 该小节累计起点 + pos；`IncrementalSSF` 同步逐小节化，与一次性实现逐位一致）。
附带修复 `_current_program` 初始化 NameError。验证：新增 18 项测试，506 passed / 45 skipped。

### v0.4.2-fix34 — 子代理深度审查：5 个并行视角（已实施）

**P0**：① 推理侧 SSF 恒为均匀分布（`all_tokens` NameError 被 except 吞掉 → 216 次
conditioning 调用 SSF 100% 是 36 维 1/12）→ 改 `tokens`；② 跳进禁令跨声部污染
（extreme_leap 共用 set，四声部 union 后 118/121）→ 改为直接改当前步 logits；③
`classify_complexity` 无 `<TimeSig>` 时 UnboundLocalError；④ `compute_ssf_from_tokens`
转调未归一化（污染 func/sections 三条链路）；⑤ Viterbi `MIN_SECTION_BARS` 失效
（back 指针标记错误）→ 重写 DP；⑥ 默认配置显存必然爆炸（`_compute_sec_bias` 8 GiB、
`_compute_boundary_mask_pairs` 6 GiB 等）→ 就地运算 + bool。

**P1（12 项）**：EMA 在 bf16 下失效（副本存 fp32）、空 DataLoader 无限空转、padding mask
只取第 0 行、packed 时 voice/position 不按 seq 边界重置、OOM 后回退更耗显存的
`_manual_attention`、packed bool mask 双重放大、`_compute_weighted_loss` 26 万次同步、
硬编码 Note_ON 区间、拍号表漏 5/8 7/8、`b1_score < 0.35` 不可达、训练入口不传
`use_lmdb`（fig/cadence 恒 0）、候选级声部交叉约束缺失。

**测试有效性（4 个 P0）**：`or True` 断言、子串匹配命中注释行、`_Fake` 带真实类不存在的
`tokenizer` 属性、墙钟计时改确定性操作计数。验证：新增 14 项，521 passed / 45 skipped。

### v0.4.2-fix35 — gen-audit 补充审查：2 个 P0 + 6 个 P1（已实施）

**P0-1** 段切换结构状态被 `enable_c_feedback` 门控（关 C 反馈时 `current_section` 仍是
上一段 → 整段被当终止区、温度永久被压、a3 快照混段）→ 结构状态移出门控；**P0-2**
采样前无 all-(-inf) 守卫（七路掩码叠加后 softmax NaN → multinomial RuntimeError）→
回退状态白名单 + NaN 保险。**P1**：变拍号 `<Bar>`/`<Tonic>` 的 BeatField 不一致、
连续 `<Note_ON>` 让两实现分叉、推理侧段落起点漏加 `seed_bar_count`、`parallel_fifths`
跨声部 union、`bar_cum_dur` 训练/推理口径不一致、retry 复用被污染的 `gen_params`。
验证：`tests/test_audit_fixes_round4.py` 增至 22 项，529 passed / 45 skipped。

---

## v0.4.3 系列 — Chopinote Bench 公开评测

### v0.4.3 — Chopinote Bench 公开评测（已实施）

新增**模型无关、多维、可复现**的符号音乐续写公开评测，包在 `chopinote_bench/`，数据资产在
`benchmarks/`。v1 只做续写任务。协议与指标见 `chopinote_bench/README.md`。

> **v1.1 增强已实施**：乐理层三子块 + 指标增强（详见下方「v1.1 实施记录」）。

**设计决策**：

| # | 决策 | 落地 |
|---|---|---|
| 1 | 公开领域 + 随机生成 seed；评测随机抽 | 合成 seed 生成器 + PD 导入工具；**seed 采集后补** |
| 2 | 命名 Chopinote Bench | 包 `chopinote_bench`，CLI `chopinote-bench` |
| 3 | 暂只用 DeepSeek，支持多 LLM | 配置化 provider 列表，OpenAI-compatible 客户端（stdlib urllib） |
| 4 | 多维报告，不合成单一总分 | L1~L5 各成一节；report 中**没有** total_score |
| 5 | 保留 token 层指标 | 现有 `chopinote_abc.metrics` 不动；只作可选 internal 诊断 |
| 6 | **bench 自包含** | 不 import 本仓库其他包、不读仓库内数据；自有 IR（`ir.py`）+ 自有乐理规则（`theory_rules.py`）；只依赖 music21（+ 可选 numpy） |
| 7 | **与 C 层分离** | C 层的 `total_score` / token 层指标不进 bench；bench 只做客观计数与统计 |

**指标体系（全部在 MusicXML 乐谱层，与 tokenizer 无关）**：

| 层 | 指标 |
|---|---|
| **L1 合法性**（硬门槛） | bars_exact / has_notes / pitch_range(21-108) / voice_count(≤4) / time_capacity |
| **L2 分布保真度** | 逐特征 JS 散度 + **判别性 AUC**（纯 numpy 逻辑回归 + 5 折 CV；越接近 0.5 越难区分）；基线 = 真实 vs 真实 |
| **L3 乐理规则** | 平行五度/八度、声部交叉/间距、导音解决（bench 自有 `theory_rules.py`）+ 结尾终止式 |
| **L4 续写关系** | 调性/拍号一致、seed vs 续写 JS、密度比、动机/轮廓 3-gram 复现 |
| **L5 LLM 裁判** | 5 维绝对分（1–5）+ 成对比较（vs 真实，A/B 双向）+ 效度检验 |

**裁判效度检验**：正负对照（真实 vs 故意破坏：随机改音/截断/平行五度）、交换一致、盲辨
准确率、裁判间一致。阈值默认 `control_accuracy>=0.75`、`swap_consistency>=0.75`
（**临时值，需在真实 seed 上重新校准**）。测试用 FakeClient，**不发真实网络请求**。

**同时修复的两个 parser 潜伏 bug（bench 暴露的）**：① `part.getElementsByClass` 不递归
（music21 10.x）→ 拍号永远默认 4/4、调号永远默认 C major → 改用
`part.flatten().getElementsByClass(...)`；② `KeySignature.asKey().tonicPitchName` 在
music21 10.x 已移除，且 `asKey()` 对 0 升号永远返回 C major → 优先读 `Key` 对象自身
的 `tonic.name` / `mode`。顺带修 `_key_to_tonic` 不识别降号写法（`E-`=Eb、`A-`=Ab）。

**验证**（v0.4.3 当时）：新增 bench 测试 135 项（seeds 11 / protocol 13 / report 10 /
metrics 28 / synthetic 13 / notation 14 / judge 32 / demo_e2e 6 / selfcontained 8）；
全量 **685 passed / 45 skipped / 0 failed**（原有 550 + 新增 135）；`chopinote-bench demo`
离线跑通；L5 无 key 时 `available:false, reason:"missing_api_key"`。

**边界（v1 明确不做）**：真实 PD seed 采集与许可核查（只提供 `seeds import-pd` 工具）；
生成/修复/风格变换任务；在线榜单站点；乐句边界终止式检测、不协和音解决率（v1.1 再评估）；
CI 中不真实调用 LLM API。

**新增文件**：`chopinote_bench/`（17 个模块 + metrics/ + judge/，自有 `ir.py` 与
`theory_rules.py`、独立 `requirements.txt`）；`benchmarks/`（README / seeds/README /
judge_config.example.yaml）；`tests/test_bench_*.py`（当前 **13 个文件 219 项**，含自包含
守卫）。修改：`pyproject.toml`（包注册 + `chopinote-bench` 入口）、
`.github/workflows/tests.yml`（compileall 加 chopinote_bench）、`.gitignore`（seed 入库
例外 + hidden/cache/results 忽略）、`chopinote_abc/parser.py`（拍号/调号递归提取 + Key
优先）、`chopinote_abc/constraints.py`（降号映射）。

**v0.4.3-fix1**：bench 自包含 + 乐理层指标增强（benchmark v1.1，见下节）；
**v0.4.3-fix2**：修 CI contracts 环境的 numpy 依赖（FMD 测试）。

---

## v0.4.4 系列 — 全局一致性审查与体量精简

### v0.4.4 — 全局一致性审查 + 体量精简（已实施，2026-12-18/21）

一次跨包审查（3 个只读审计代理 + 2 个修复代理 + 主控集成），修复前后不一致与静默失效点，
并压缩重复/死代码：

- **降号调 MASK 缺陷**：`_relative_key` 对 F/Bb 等 seed 返回 `Bb` 等降号名，词表只认
  升号主音 → `build_framework` / `build_structure_tokens` 静默产出 `<MASK>`；改为统一
  返回词表升号名（`A#`/`D#`/`G#`），`database.py` 编码处再兜底归一化；
  `KEY_TO_DIATONIC_PITCHES` 补 `A#/D#/G#` 别名。
- **前缀条件被 seed 覆盖**：`--condition-key/time/tempo` 与 `--preset` 放在 seed 前，
  但 `plan_structure` 取最后一个 Tonic/TimeSig/Tempo → 条件等于没生效；新增
  `_prefix_conditions()` 让前缀优先，`_detect_seed_key` 与 legacy 调性扫描同步前缀优先。
- **CLI 参数静默失效**：`prompt_params` 收了 `abc_switches` 形参却从未写入 `params`，
  8 个 ABC 消融开关从 CLI 全部失效；两处 stage3 调用点改经 `_gen_params_from()` 统一
  透传全部 `GenerationParams` 字段；`rest_penalty` 在 stage3 采样处接线（仅 start 状态）。
- **`--target-key` 语义修正**：改为置于 seed 前的 Tonic 前缀（不再末尾追加多渲染一个
  小节/改写末小节调号），支持 `Am`/`Bb`/`F#m` 等写法；帮助文案改为真实语义。
- **配置/校验对齐**：`Config.validate()` 曲式集合补 `free`/`theme_variations` 并与
  `--section-form` choices 同步；`target_key` 用 `normalize_tonic_name` 校验；
  `generation_config.yaml` 版本头与注释更新；删除未用参数 `--local-weight` /
  `--global-weight` / `--retry-threshold` / `--group` 与死字段 `structure_max_tokens`；
  修复 `cfg.target_key` 从未回填 `args.target_key`。
- **精简**：`generate.py` 3463→2924 行（删死函数/死常量/未用导入）；删除 30 个无引用
  脚本 + 1 个孤儿 seed 文件（scripts 现 21 个文件）；`remi_grammar._parse_duration_value`
  删除；文档压缩（AGENTS/README/ARCH/ROADMAP/bench/experiments）。
- **依赖/CI**：`pyproject.toml` tensorboard 对齐 `>=2.16`；`requirements.txt` 补
  `psutil>=5.9`；`.github/workflows/tests.yml` 跳过报告步骤改 `-rs`（全仓无
  `pytest.mark.cuda`，原 `-m "cuda"` 恒收集 0 项）。
- **验证**：新增 `tests/test_v044_consistency.py` 12 项；全量 `pytest tests/ -q` →
  **782 passed / 45 skipped**；裸环境 contracts+defaults 23/4、bench 10 文件 177/9；
  bench demo 与 `run_e2e_pipeline.py` 离线通过。
- **版本号统一为 v0.4.4**（pyproject.toml / AGENTS.md / 文档头 / 配置注释）。

### v0.4.4-fix2 — Chopinote Bench 提交协议完整性与路径安全加固

`protocol.py` 的 `outputs` 声明按 `(seed_id, k, file)` 三元组整体校验：`k` 必须是
JSON 整数且在 `0..K-1` 内，`file` 必须恰好是 `outputs/{seed_id}__k{k}.musicxml`，
`(seed_id, k)` 与 `file` 均不得重复声明；拒绝绝对路径、`..` 穿越、符号链接逃逸/别名
与硬链接别名，不可信内容一律转成校验错误而非异常。runner 改为消费
`load_validated_submission` 返回的规范化结果。测试见 `tests/test_bench_protocol.py`。

### v0.4.4-fix3 — Chopinote Bench L3 乐理规则异常不再被静默吞掉

`metrics/theory.py` 原先把 `theory_rules.SCORE_RULES` 全部放在一个 `try` 里，
`except Exception: pass` 会吞掉任意规则的异常，而 `per_rule` 初始值全是 0 ——
规则失败与「零违规」在报告里完全无法区分；聚合层的 `.get(label, 0)` 与分层聚合
的 `int(...get("parallel_fifths", 0))` 又各自兜了一层默认 0。

修复：每条规则独立 `try/except`，失败规则记 `status="error"` + `error_type`/`error`，
`per_rule` 为 `None`（不是 0），其余规则照常执行；逐样本结果新增 `rule_status` /
`status` / `complete` / `rule_integrity`（`rules_total` / `rules_ok` / `rules_failed` /
`rule_coverage` / `failed_rules`）；聚合后 `L3_theory` 暴露 `status="incomplete"`，
失败规则的 `count` / `per_100_bars` 为 `null`，Markdown 报告顶部标记「L3 数据不完整」
并列出失败规则与错误摘要，规则表新增「状态」列；分层聚合的
`L3_parallel_fifths_per_100_bars` 在规则失败时为 `null`。缺 `rule_status` 的旧结果
按「未执行」处理，不回落成零违规。版本：`METRICS_VERSION` / `REPORT_SCHEMA_VERSION`
2 → 3（`BENCHMARK_VERSION` 不变）。测试见 `tests/test_bench_metrics.py`（mock 规则
注入异常）与 `tests/test_bench_demo_e2e.py`（L3 不完整传递到最终报告）。

---

### v0.4.4-fix4 — 转换/渲染低风险缺陷五项修复

- **调性分段检测恒为空**：`converter.py` 引用不存在的 `music21.analysis.key.KeyAnalyzer`，
  异常被 `except: pass` 吞掉 → `key_changes` 恒为 `[]`，`<Tonic>` 变化从不产出。改为独立的
  `_key_changes_by_measure(score, block_size=4)`：每 4 小节构造音符探针流再 `analyze('key')`，
  连续相同调性折叠；异常改为 `logger.warning`。同时 `_analyze_key_safe` 用音符探针代替
  `score.analyze('key')`，避免 flatten 改写 spanner 锚点偏移（slur 错位）。
- **踏板只发 start**：`PedalMark` 没有 `type` 属性（是 spanner），改成
  `_collect_pedal_events()` 从 `getFirst()`/`getLast()` 分别发 start/end；MIDI/MusicXML
  两条路径共用。renderer 写出 `type="end"` 不是合法 MusicXML → 映射为 `stop`。
- **slur 锚点与小节定位**：锚点小节可能属于另一半谱表（`m is ctx` 失败）→
  `_locate_measure_pos()` 按小节号回退匹配，并用 `getOffsetInHierarchy()` 取相对偏移。
  renderer 的 `_pair_slurs()` 每个声部只留一个 open 项，重叠 slur 互相覆盖 → 改为 per-part
  栈。
- **八度方向反了**：MusicXML `octave-shift` 方向与 music21 `Ottava.type` 相反，
  renderer 按 `'b' in val` 直接写 `up/down` → `8va` 写成 `up`。改为反向映射
  （`8va`/`15ma`→`down`，`8vb`/`15mb`→`up`），并按 `15` 写 size=15。
- **`.tokens` 格式不一致**：数据集侧（`processor`/`fast_converter`/`dataset`/标注脚本）
  读写 JSON 数组，CLI 与 DPO 脚本按空格分隔解析 → 互相读不出。`tokenizer.py` 新增
  `write_token_file`（JSON 数组，作为规范格式）与 `read_token_file`（同时接受 JSON 数组
  与旧空格分隔），CLI / DPO / 标注脚本 / `TokenDataset` 全部改走这两个函数。
- 验证：新增 `tests/test_v044_lowrisk_fixes.py` 11 项；全量 `pytest tests/ -q` →
  **864 passed / 45 skipped**。

---

## v0.4.5 系列 — 八声部线装配

### v0.4.5 — 声部槽从音高排名改为原谱声部线（已实施）

v0.4.4 及之前的转换器 `_split_to_four_voices` 把每个时间点的音**按音高排名**分配到固定
四声部 SATB（V0 最高、V3 最低）。这与真实 MusicXML 记谱不符：

- MusicXML 的 `<voice>` 是**严格单声部**的线性序列（抽样实测按 (staff, voice) 检查
  时间重叠，0 例外），**和弦成员共享同一个 `<voice>`**。按音高重排会把和弦拆开、把
  一条旋律线切碎。
- 4 个槽位不够：抽样 320 首真实曲目，有效声部线 p50=4~5 / p90=6~7 / **max=8**；
  单小节同时活跃线数上限也是 8。

**改动**：

- **槽位 = 一条声部线**。MusicXML 用 `(part_idx, voice.id)`：`_measure_voice_map`
  在 flatten 前建 `id(elem) → voice.id` 映射（`measure.flatten()` 会压平 Voice 层，
  之后 `getContextByClass(stream.Voice)` 只会拿到**最后一个** Voice —— 实测同一小节里
  voice 1 的音符被误报成 voice 2），再由 `_voice_line_id` 查表；无 voice 语境时退回
  `'1'`，不丢音符。
- **MIDI / PDMX** 无原谱 voice，走 `_auto_voice_lines` 启发式：同一 `(prog, sub)` 内，
  同一 onset 上**时值相同**的一组音算一个和弦（一条线）；线按「最近空闲」复用
  （音高最近者），没有空闲才开新线。`fast_converter._voice_split_piano_notes` 同语义。
- **槽号排序**按线平均音高降序（槽 0 最高）。线数 > `MAX_VOICE_SLOTS`(8) 时按音符数
  保留前 8 条，其余并入平均音高最近的已保留槽。
- **词表 606→654**：`<Voice>` 4→8、per-voice `<FigV>` 44→88（`MAX_VOICE_SLOTS`
  单一真值）；`vocab_fingerprint()` 供加载前校验；`n_voice_ids` 5→9；
  `voice_embedding Embedding(9)`；参数量 1,210,872,421 → 1,210,931,790。
- **下游同步**：`renderer._merge_piano_parts` 与 `scoring.compare_tokens_to_xml`
  改为按**实际活跃槽位分半**（不再固定 V0/V1→右手、V2/V3→左手）；ABC 的
  `voice_count_to_plan` / 谱号规则 / `ban_inactive_voices`、`generate` 的
  `VoiceHistory`、`decision`/`database` 的 `cum_dur` 全部按 8 槽；`train.py` 的
  voice_weighted_loss 外声部 = 实际出现过的最高/最低槽；bench L1 `MAX_VOICES` 4→8
  并升 `METRICS_VERSION` → "5"；LMDB `VERSION` 5→6（旧 token 在新词表里会静默错位）。
- **验证**：新增 `tests/test_voice_line_assignment.py` 18 项；重写
  `test_midi_voice_split.py` / `test_voice_split_semantics.py` 为新语义；新增
  `scripts/audit_voice_lines.py`，23 首真实曲目实测线纯度 0.994（19 首 1:1 全程同槽，
  4 首线数 >8 触发合并）。全量 `pytest tests/ -q` → **1217 passed / 45 skipped**。
- **不兼容**：旧 `.tokens` 与旧 checkpoint 全部失效，需重转。

---

## 待实施

### Voice 槽由模型自主生成（方向 A，未排期）

> 状态：**已勘查，未实施**。层次 1（空槽不补 Rest，v0.4.2-fix1）已修掉时值抢占这一
> 正确性缺陷；本方向解决的是剩余的**序列形态与训练分布不一致**问题。

**问题**：`A1.build_framework()` 的 `for v in voice_plan` 给每个 position 的每个声部
无条件插入 `<Voice v>`，而 converter 只在声部实际发声处插入。实测（48 小节 sonata，
4 声部）：生成侧框架 **59** Voice token/小节（16 position × 4 声部，占框架总量 71%），
训练侧 seed **7.8**（只在发声处出现）——生成侧是训练侧的 **7.6 倍**。空槽留下连续的
`<Voice 0><Voice 1><Voice 2><Voice 3>`，而训练数据里 `<Voice v>` 后面总是紧跟音符。
若 Voice 密度降到训练侧水平，48 小节框架从 3951 降到约 1507 tokens。

**为什么 A1 拍级规划治不了根**：训练侧的 `<Voice v>` 是**结果**（converter 先有音符、
按音高分配声部、再插标记）；生成侧是**计划**（框架必须在模型采样**之前**预插入）。
A1 无法预知采样结果——计划 pos 4 让 V0 发声、模型偏要空着，那个标记仍是空槽。

**方向 A：把 Voice 交回模型**——框架只预插 `<Position>`，把 Voice 加入内容槽合法 token
集合，由模型决定何时切换声部。已核实前提：Voice **不在** `TokenLossMask`（训练时学过
预测 Voice）；Voice 在 `framework_token_ids`、权重 `frame_weight=0.1`；内容槽 4 种状态的
合法集合均不含 Voice（当前范式禁止模型输出 Voice）。

**改动面（实施前需逐项确认）**：① `_content_ids_for_state` 的 `start` 状态加入 Voice
ids；② `build_framework` 不再预插 Voice，只保留 Position 与其余框架 token；③ 生成循环
Voice 从"框架 token 直接 append"改为"模型采样结果"；④ B1 声部约束
（`ban_inactive_voices` / `voice_plan`）改为约束模型输出的 Voice；⑤ `bar_cum_dur` /
`current_voice` 跟随模型输出；⑥ `frame_weight` 重新评估；⑦ KV cache 一致性重验。

**风险**：模型可能生成不平衡的声部分布（全挤在 V0，需 B1 兜底）；Voice loss 权重从 0.1
提到 1.0 会改变训练动态（可用 `experiments/suites/loss.yaml` 的 `frame_weight_1.0` 验证）；
属生成范式变更，工作量比层次 1 大一个量级。

**替代方案（均已评估，不推荐）**：A1 拍级计划 + 容忍偏差（治不了根，猜错的槽仍是空标记）；
保持现状（空标记只是冗余 token，不再破坏节奏）。

---

### 正式训练（v0.3.5+）

### v0.3.5-train — 课程训练

| # | 内容 | 状态 |
|---|------|------|
| 1 | CurriculumSampler | ❌ |
| 2 | Gate 机制 | ❌ |
| 3 | 三阶段训练 | ❌ |
| 4 | DPO 闭环（opt-in，默认关） | ❌ |

优化方案见 `docs/OPTIMIZATION_PLAN.md`（**本地未入库**，被 `.gitignore` 的 `docs/*` 忽略；
仓库内无该文件，请以代码与 `config.py` flags 为准）。

**当前状态 (2026-12-18)**：

- **稳定代码基线**：`v0.3.4` / `6cfa7c2a`；**当前版本**：`v0.4.5`（八声部线装配，
  基线 `0f8044d`）
- **数据**：沿用 v0.3.4 的 1,605,578 token 文件记录；本地不重新认定历史数据处理结果
- **训练**：v0.3.4 正式课程训练尚未启动；当前验证只覆盖 CPU 微型模型和单元/集成测试
- **已补齐的生成侧**：VoicePlan 自动检测/框架应用、Cadence Zone token/温度、Tonic 渲染、
  框架元数据保留、B1 乐理/音域硬约束、B2 自适应调节、Affect 12 参数接线、SSF 因果场
- **标注管线（fix36~fix43）**：一键 e2e 管线可跑通（6 首真实钢琴曲，往返 100% 一致）；
  织体/功能/终止式/主音/C 层指标的质量修复；参数已从「6 首上限标定」改为语料自校准
  （`calibrate_from_corpus` / `calibrate_markov_from_corpus`），验证规模扩到 111 首 / 13269 小节
- **剩余缺口**：`--voices` 用户覆盖、层次化生成、Inpainting、真实大模型 GPU 验收；
  标注参数需在真实语料上重新校准（111 首 music21 抽样仍是小样本）；bench 真实 seed 库待填充

---

### Chopinote Bench 指标增强（已实施，v1.1）

> 状态：**已实施（v1.1，2026-12-18）**。基于 GitHub 上现有评测工具/论文的横向调研，
> 结论是**没有定位相同的成熟公开 benchmark**（现有项目多为指标工具库或论文附带评测
> 代码），但有几个维度值得补进 L2/L3/L4。以下 7 项候选均已落地（见下方「v1.1 实施记录」）。

**调研来源**：

| 仓库 | 是什么 | 可借鉴 |
|------|--------|--------|
| [OlyMarco/smg_metric](https://github.com/OlyMarco/smg_metric) | 25 项符号音乐指标工具库 | 和声/调性指标（PCE/SC/PISR/OOK/CHE）、PD/DD 分布重叠 |
| [slSeanWU/MusDr](https://github.com/slSeanWU/MusDr) | ISMIR 2020 指标 | **短时间窗熵**（1/4 小节粒度）、GS 律动相似度、SI scape plot |
| [RichardYang40148/mgeval](https://github.com/RichardYang40148/mgeval) | 最早的客观评测工具箱 | 音高/时值**转移矩阵**（12×12）、绝对+相对指标并重 |
| [jryban/frechet-music-distance](https://github.com/jryban/frechet-music-distance) | FMD（符号音乐版 FID） | 分布距离的「绝对值」视角（需 CLaMP 嵌入） |
| [mus-com-psy/aimgef](https://github.com/mus-com-psy/aimgef) | 原创性/抄袭度量 | symbolic fingerprinting、originality report |
| [chrsztz/TAMJ](https://github.com/chrsztz/TAMJ) | LLM 裁判（多智能体辩论） | 多角色评审、辩论式打分 |
| [hf-lin/ChatMusician](https://github.com/hf-lin/ChatMusician) | LLM 音乐理解与生成 | 用 ABC 表示做 LLM 输入（与 `notation.py` 同向） |

**候选增强项（全部已实施）**：

| # | 项目 | 参考来源 | 优先级 | 说明 |
|---|------|----------|--------|------|
| 1 | **OOK / PISR / SC** 调内音指标 | smg_metric | P1 | 纯数学（Krumhansl 调检测 + 音级统计），零新依赖 |
| 2 | **短时间窗（1/4 小节）音级熵** | MusDr H | P1 | 抓局部混乱 |
| 3 | **音级/时值转移矩阵（12×12）** | mgeval | P2 | 比 interval 直方图信息更全 |
| 4 | **PD/DD 分布重叠面积** | smg_metric / muzic | P2 | 与 JS 散度互补，`[0,1]` 更易解释 |
| 5 | **FMD**（Frechet Music Distance） | frechet-music-distance | P3 | 需 CLaMP 嵌入（torch），作为**可选**加分项 |
| 6 | **symbolic fingerprinting 原创性报告** | aimgef | P2 | 加强 `audit.py` 的 n-gram 记忆检测 |
| 7 | **多角色/辩论式裁判** | TAMJ | P3 | 多角色评审与辩论汇总 |

**明确不做**：照搬 smg_metric 的依赖栈（muspy/scipy/pretty_midi/mir_eval）——会破坏
「只依赖 music21 + numpy」的轻量设计；引入 CLaMP 嵌入做 FMD ——依赖 torch，与「模型无关」
原则冲突，除非作为可插拔的可选指标。

**实施门槛**：任何新增指标必须 **benchmark_version 升版**（`v1.0 → v1.1`）才进入公开比较；
新增指标需补单元测试（纯 Python 用例进 contracts job）。

---

#### 乐理层评测设计（和声稳定性 / 调性稳定性 / 动机多样性）

> 状态：**已实施（v1.1）**。把现有 L3 从「违规计数 + 终止式」扩展为**三个子块**：
> 和声稳定性 `harmony_stability`、调性稳定性 `tonal_stability`、动机多样性
> `motif_diversity`。不新增 L6，保留 L1–L5 整体结构。
>
> 全部指标遵守：**只用 MusicXML 乐谱层、纯 Python、不用 ML 模型、不依赖语料标定、结果
> 确定**。每个指标必须在「真实曲目 vs 随机合法基线」上能拉开差距，否则不上线。

**共用底层（三个子块共享）**：

| 底层 | 做法 |
|------|------|
| **拍网格** | 按拍号定拍长：2/4、3/4、4/4 一拍 = 四分音符；6/8 一拍 = 附点四分音符。强拍：4/4 在拍 1/3，3/4、2/4 在拍 1，6/8 在拍 1/4 |
| **和弦识别** | 每「一拍」为窗口，时值加权 12 维 PC 直方图；`cnt/total ≥ 0.1` 视为结构音；匹配 12 根 × {maj,min,dim,aug} 三和弦 + {maj7,min7,dom7,dim7,m7b5} 七和弦模板 |
| **调性估计** | Krumhansl-Schmuckler 模板相关：major `[6.35,2.23,3.48,2.33,4.38,4.09,2.52,5.19,2.39,3.66,2.29,2.88]`，minor `[6.33,2.68,3.52,5.38,2.60,3.53,2.54,4.75,3.98,2.69,3.34,3.17]`；12 主音 × 2 模式 Pearson r 取最大 |
| **动机索引** | 每 `(staff, voice)` 非休止音高序列按时间排序；n=4 音滑窗 → 3 个带符号音程作为动机类型（移调不变）；dict 一次遍历建索引 O(N) |

**1. 和声稳定性 `harmony_stability`**：`chord_explainability`（可识别拍窗口最佳模板覆盖率
≥0.8 的比例）、`chord_fit_mean`、`diatonic_chord_rate`（根音/三音属当前调内和弦）、
`functional_validity`（相邻和弦功能进行合法比例，只统计两端都调内的转移）、
`harmonic_rhythm_changes_per_bar`、`harmonic_rhythm_strong_beat_rate`、
`harmonic_rhythm_interval_cv`。功能映射（写死并公开）：大调 T={I,iii,vi}、SD={ii,IV}、
D={V,vii°}；小调 T={i,III,VI}、SD={ii°,iv}、D={V,v,vii°,VII}；合法转移
`T→{T,SD,D}`、`SD→{SD,D,T}`、`D→{D,T}`；三音缺失只按根音音级判调内。数据门槛：窗口需
「≥2 个不同 PC 且 ≥2 个音符重叠」；纯单声部 → `available:false,
reason:"insufficient_polyphony"`。

**2. 调性稳定性 `tonal_stability`**：`key_confidence`、`key_margin`（r_best − r_second）、
`window_key_agreement`（分窗默认 4 小节 ≥8 音，与全曲估计一致比例）、
`window_tonic_agreement`、`key_signature_agreement`、`in_key_note_rate`（小调 = 自然小调 ∪
和声小调）、`out_of_key_step_rate`（OOK）、`modulation_count`、`related_modulation_rate`、
`pitch_class_entropy`（PCE）、`scale_consistency`（SC）、`pitch_in_scale_rate`（PISR）、
短窗熵 `window_pc_entropy_beat` / `_1bar` / `_4bar`。与 L4 的分工：这里测**曲内自洽**；
L4 的 `key_match` 是「谱面调号与 seed 一致」，并补 `perceived_key_match_rate`（K-S 估计的
续写调性 vs seed 调性）。数据门槛：音符不足或 PC 直方图只有 1 个 PC → 跳过；有效窗口
<2 → 窗口一致率标 null。

**3. 动机多样性 `motif_diversity`**：核心原则——多样性不能只看一个数（随机噪声的多样性
也最高），**丰富度**与**重复/结构**必须成对报告。`n_motif_types` / `n_motif_occurrences`、
`motif_ttr`、`motif_norm_entropy`、`motif_types_per_bar`、`motif_repetition_rate`、
`motif_long_range_rate`、`motif_mean_recurrence_gap_bars`、`motif_transformation_rate`、
`longest_repeated_motif_notes`；跨样本多样性 `sample_motif_js`（同 seed 的 K 个续写之间）。
数据门槛：某声部音符数 <4 无动机；全曲 <4 个音 → `available:false, reason:"too_few_notes"`。

**区分度锚点**：真实续写/真实语料（和弦可解释率、调性一致率高；动机重复率适中且长程复现
>0）；随机合法基线（chord_explainability 明显低、functional_validity 明显低、
key_confidence 低、motif_ttr 高但 repetition≈0）；动机重复基线（repetition 高、
transformation 低、ttr 低）。**任何指标如果在真实 vs 随机上拉不开，就不上线**。

**边界与诚实报告**：单声部/无和声 → 和声子块 `available:false`；无 key signature →
PISR/OOK 用 K-S 全局估计调、`key_signature_agreement` 为 null；小调音阶集含和声小调；
6/8 等复合拍拍长/强拍从拍号推导；短曲/少音符逐指标 null + reason 不填 0；噪声大的指标
并列置信度；报告**不合成总分**（三个子块各自成节）。

**报告结构**：`report.json` 的 `L3_theory` 扩展为 `rules` / `ending_cadence` /
`harmony_stability` / `tonal_stability` / `motif_diversity`（现有平铺键保留，新增三块为
子对象）。

**版本门槛**：`BENCHMARK_VERSION` 从 `v1.0 → v1.1`，同时升 `METRICS_VERSION` /
`REPORT_SCHEMA_VERSION`；参数（窗口 4 小节、动机 n=4、模板表、功能转移表、K-S 模板、强拍
定义）全部写死为模块常量并在版本说明里列出，调整参数必须升版本；纯 Python 测试进
contracts job。

---

### v1.1 实施记录（已实施，2026-12-18）

Chopinote Bench 指标增强与乐理层评测**已全部落地**，版本号从 `v1.0` 升到 `v1.1`
（`METRICS_VERSION=2`、`REPORT_SCHEMA_VERSION=2`）。

**新增模块**：`metrics/beatgrid.py`（拍网格，6/8 拍长 1.5、两拍都强）；
`metrics/chords.py`（和弦识别 12×9 模板 + 固定低音 tie-break + 和声稳定性 7 指标）；
`metrics/tonality.py`（K-S 调性 + PISR/OOK/SC/PCE + 分窗一致 + 转调 + 短窗熵）；
`metrics/motif_metrics.py`（动机多样性 10 指标 + `sample_motif_js`）；
`metrics/transitions.py`（12×12 音级/时值转移矩阵）；`metrics/fmd.py`（可选 FMD，默认
unavailable）；`judge/debate.py`（多角色/辩论式裁判）；`audit.py`（扩展 symbolic
fingerprinting 原创性报告）。

**接入点**：**L3** `evaluate_theory_rules` 返回三子块、`aggregate_theory` 聚合、
`sample_motif_js` 由 runner 传入；**L2** `pc_transition_js` / `duration_transition_js` /
`pitch_distribution_overlap` / `duration_distribution_overlap` / `fmd`；**L4**
`perceived_key_match_rate`；**L5** `judge_mode="debate"` → `L5_judge.debate`；**CLI**
`audit originality`、`evaluate --embedding-provider module:fn`、`--judge-mode debate`；
**报告** `report.md` 渲染三子块与新 L2/L4 字段，仍不输出总分。

**验证**：全量 `pytest`：**769 passed / 45 skipped / 0 failed**（v0.4.3 的 685 + v1.1 新增
84；bench 测试 13 文件 219 项；v0.4.4 审查后为 782 passed / 45 skipped）；contracts 环境（屏蔽 music21 + numpy）：
**200 passed / 13 skipped**（contracts+defaults 23/4 + bench 10 文件 177/9）；
`chopinote-bench demo --out /tmp/bench-v11 --n-seeds 4` 离线成功，报告含三子块；
锚点 `tests/test_bench_theory_anchors.py` 10 项验证方向；自包含守卫
`tests/test_bench_selfcontained.py` 9 项通过；demo 的单声部续写 →
`harmony_stability.available=false`、4 小节 seed 音符不足 → `perceived_key_match_rate`
为 None、FMD 无 provider → `available:false`。

**边界**：真实 seed 库仍待补充（锚点用合成数据验证）；FMD 需外部 embedding provider；
多角色裁判仍用 FakeClient 测试。

---

### 考虑中的优化方向

> 详见 `docs/OPTIMIZATION_PLAN.md`（**本地未入库**，被 `.gitignore` 忽略；仓库内无该文件）。
>
> **已落地项**（v0.3.4-opt1 起有代码，见 `config.py` flags）：
> **Sequence packing**（`TrainingConfig.use_sequence_packing`，默认 False）、
> **Voice-weighted loss**（`use_voice_weighted_loss`，默认 True，外声部 ×1.5）、
> **MTP**（`num_mtp_heads`，默认 0）、**Circular SSF loss**（`use_circular_ssf_loss`，默认
> False）、**Cadence contrastive**（`use_cadence_contrastive`，默认 False）。
> 下表保留为**训练验证与后续调优清单**——代码已实现不代表 loss 数值、显存与最终音乐质量
> 已验证。

**训练优化 (Phase A — 训练前)**：

| 方向 | 收益 | 工作量 | 现状 |
|------|------|--------|------|
| **Sequence packing** | 1.5-2× 加速 | 改 collate_fn | ✅ 已实现（opt-in，bool 掩码不降级） |
| **Voice-weighted loss** | 旋律/低音更准 | 改 train.py | ✅ 已实现（外声部 ×1.5） |
| **Embedding warmup** | fig/cadence 有效训练 | 改 init | ❌ 待做 |
| **DPO 启用** | C 反馈闭环 | 配置 + 管线 | ✅ 代码就绪，opt-in（`dpo_enabled=False`） |
| **LR range test** | 更优学习率 | 1 次扫描 | ❌ 待做 |

**架构优化 (Phase B — 训练中期)**：

| 方向 | 收益 | 工作量 | 现状 |
|------|------|--------|------|
| **MTP (2-token)** | 和声连贯性↑ | 加 output head | ✅ 已实现（默认关） |
| **Circular SSF loss** | 调性重建更准 | 改 loss | ✅ 已实现（默认关，按三组 12 维 roll） |
| **Section-gated attention** | 结构感知↑ | 改 sec_bias | ❌ 待做 |
| **GQA** | 推理 1.3× 加速 | 改 attention | ❌ 待做 |

**ABC 数学升级 (Phase C)**：

| 方向 | 说明 | 现状 |
|------|------|------|
| **C→Reward Model** | 可微质量评分 | ❌ 待做（当前只有规则评分） |
| **B2→Contextual Bandit** | 自适应生成参数 | ❌ 待做 |
| **B1→可微约束** | 训练时 soft penalty | ❌ 待做 |

---

### 待排期（远期 / 备选 / 搁置）

| 方向 | 优先级 | 说明 |
|------|--------|------|
| **SSF pairwise bias** | P1 | 若 SSF per-token 注入后和弦连贯性不足，启用 pairwise 余弦相似度 attention bias（历史设计参考 `docs/ssf_pairwise_bias_backup.md`，未入库） |
| **REMI-z 轨内连续** | P1 | 若旋律连贯性明显不足，converter 排序改为轨内连续（历史设计参考 `docs/remi_z_track_continuous.md`，未入库） |
| **B2 蓝图驱动升级** | P2 | A 给完整 blueprint，B2 主动设定每段理想参数区间 |
| **Voice-Stream Transformer** | P3 | 声部分流独立架构，共享底层 + 分流上层 + cross-attention |
| **MuseScore 插件版** | P4 | 轻量版做 MuseScore 插件，一键调用模型续写/生成 |
| **和声色彩编码** | 搁置 | 接口已预留（`use_harmony_color`/`harmony_color_dim`），轴定义待确认 |
| **P2: 手动 attention 性能优化** | 搁置 | 等 PyTorch 原生 custom bias API |
| **序列并行 / 多卡训练** | 搁置 | 单卡 48GB 当前够用 |

---

## 附录

### 版本依赖拓扑

```
v0.3.0 (✅ tag)     v0.3.1 (✅ tag)       v0.3.2 (✅ 已实现)    v0.3.3 (✅ 代码完成)    v0.3.4 (训练)
─────────────────   ─────────────────    ─────────────────    ───────────────────    ────────
SSF + Voice + Fig   Voice Splitting ──→ Framework-C.S. ──→ 标注管线 LMDB ✅ ──→ 课程训练
                        │                    │               opt1 主题发展 ✅
                        ├→ 数据过滤 F1-F5     VoicePlan ✅    opt2 功能和声 ✅
                        ├→ 五级分类            │               opt3 张力曲线 ✅
                        ├→ DurSat             Cadence Zone ✅  opt4 对位 ✅
                        └→ Cadence             │               opt5 情感 ✅
                        ┌─────────────────────┘
                        │
                   v0.3.2-fix1~7 ✅
                   v0.3.3-annotate1 ✅
                   标注+作曲能力全完成
                   → v0.4.0~v0.4.4 推理链路 / ABC 闭环 / 因果 SSF / Bench / 全局审查 ✅
```

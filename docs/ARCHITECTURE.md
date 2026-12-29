# Chopinote-AI 系统架构说明书

> **版本**：v0.4.5（基线 `0f8044d`，分支 `chopinote/connection-test`）
> **日期**：2026-12-18
> **性质**：技术架构论文式说明书。所有公式与常量均从当前代码提取，附函数/模块名溯源（行号易漂移，一律以函数名为准）。
> **语言**：主体中文，术语保留英文。
>
> 公开评测（Chopinote Bench）不在本文档正文范围内，见 `chopinote_bench/README.md` 与
> `benchmarks/README.md`。

---

## 摘要

Chopinote-AI 是一个面向古典钢琴音乐续写的符号音乐生成系统。给定数小节 MusicXML
种子，系统生成曲式完整、和声合理、声部清晰的续写，输出标准 MusicXML。其核心是
一个 **按配置可实例化到 1.21B 参数**的 decoder-only Transformer（**该规模从未
完整训练或 GPU 推理，见 §8.2**；当前所有实测都在 CPU 微型模型上完成），
但区别于纯序列预测路线，系统将音乐
理论作为**一等架构先验**显式嵌入：以三粒度 × 12 = 36 维主音锚定半音场（SSF，因果累积）
替代离散调性/和弦 token，以 8 声部线装配建模多声部织体，以段落感知注意力偏置编码
曲式结构，并以一个六层 ABC 认知引擎（感知 A → 生成 → 决策 B → 评价进化 C）在推理时
施加硬约束、动态调参与质量反馈。训练采用多任务损失（next-token + 段落/主音预测 +
SSF 重建 + Z-loss）、两阶段课程；DPO 偏好优化为 opt-in（默认关闭）。本文档以论文式
结构逐模块给出数学原理、参与运算的张量与精确常量，全部公式从当前代码（v0.4.5，
基线 `0f8044d`）提取并附函数/模块名溯源。

**关键词**：符号音乐生成；Decoder-only Transformer；REMI 表示；滑动音阶场（SSF）；认知约束引擎；课程训练；直接偏好优化

---

## 1 引言

### 1.1 问题定义

> **一句话**：给它一个开头，让它把曲子写完，而且写完得像个样子。
>
> **打个比方**：这就像给作曲系学生四个小节的开头说"你接着写"——写得像不像、结构完不
> 完整、有没有犯乐理错误。下面这段是同一个意思的数学写法。

设种子为一段 MusicXML 乐谱 $S$，经符号化得到 token 序列
$\mathbf{x}_{\text{seed}} = (x_1, \dots, x_m)$。系统的目标是自回归地生成续写
$\mathbf{x}_{\text{gen}} = (x_{m+1}, \dots, x_{m+n})$，使得渲染回 MusicXML 后：

1. **风格一致**：与种子在调性、织体、节奏密度上连贯；
2. **曲式完整**：具备可辨识的段落结构（呈示/发展/再现等）与终止式；
3. **理论合法**：满足声部音域、平行五八度禁止、时值不溢出等硬约束；
4. **可编辑**：输出为标准 MusicXML，可在 MuseScore/Finale/Sibelius 中打开。

形式化为带约束的条件序列生成：

$$
\mathbf{x}_{\text{gen}}^{*} = \arg\max_{\mathbf{x}} \; p_\theta(\mathbf{x} \mid \mathbf{x}_{\text{seed}}, \mathcal{C}) \quad \text{s.t.} \; \mathbf{x} \in \mathcal{F}
$$

其中 $\mathcal{C}$ 为侧信道条件（SSF、功能、段落、织体、终止式等），$\mathcal{F}$ 为
ABC 引擎定义的可行域（B1 硬约束）。与无约束语言模型不同，$\mathcal{C}$ 与 $\mathcal{F}$
在**架构层**与**解码层**同时介入，而非仅靠数据隐式学习。

### 1.2 设计哲学：音乐理论作为一等架构先验

主流符号音乐生成将作曲视为纯序列预测，期望模型从数据中隐式习得乐理。Chopinote-AI
采取相反立场：将可形式化的乐理**显式编码为架构组件**，让模型容量专注于无法规则化
的风格与创意部分。具体体现为四类先验：

| 先验 | 架构载体 | 替代的隐式学习负担 |
|------|---------|------------------|
| 调性/和声连续性 | SSF 三粒度 × 12 = 36 维因果主音锚定场（§2.4, §3.1） | 离散 Key/Chord token 的组合爆炸 |
| 多声部织体 | 声部线装配（8 槽）+ voice bias（§2.3, §3.5） | 从单轨序列隐式分离声部 |
| 曲式结构 | 段落感知注意力 α/β/γ/δ（§3.4） | 长程结构依赖 |
| 理论合法性 | ABC 引擎 B1 硬约束 + C 反馈（§6） | 靠 loss 惩罚隐式规避非法输出 |

这一立场的代价是工程复杂度与训练/推理一致性维护成本（本文档 §8 详述已修复与遗留
的一致性缺陷）；收益是可控性、可解释性与小数据下的理论正确性。

### 1.3 系统总览

全链路分五个阶段，数据流如下：

```
MusicXML/MIDI/PDMX
   │  converter（量化 + 主音锚定 + 声部线装配）
   ▼
REMI token 序列（654 词表）
   │  标注管线（SSF → Func → Cadence → Section；Fig 独立）
   ▼
LMDB（v7:<file_id>:<dtype>，9 种数据）
   │  TokenDataset（侧信道构造）
   ▼
MusicTransformer（配置上限 1.21B，未实测；实测为微型模型）
   │  Stage3 推理：A1 框架预插 → 内容槽采样 → B1/B2 约束调参 → C 审查反馈
   ▼
MusicXML（renderer，双谱表）
```

ABC 引擎在推理时环绕 Transformer：A 层（A1 框架记忆 / A2 动机 / A3 统计）感知种子
并预规划；B 层（B1 硬约束 / B2 调参）在解码每一步介入；C 层（评价 / opt-in DPO）在段落与
全曲尺度反馈。Transformer 是生成引擎而非系统全部（§6 详述）。

**评测**：公开评测体系 Chopinote Bench 是独立包（`chopinote_bench/`，自包含、不 import
本仓库其他包），协议与指标见 `chopinote_bench/README.md`，数据资产在 `benchmarks/`。

### 1.4 贡献与局限

**贡献**：
1. 三粒度 SSF 连续调性表示，统一替代离散调性/和弦 token；
2. 声部线装配与 attention 级声部偏置；
3. 段落感知注意力的四标量偏置及其梯度检查点内重建（显存优化）；
4. 六层 ABC 认知闭环，将乐理约束从 loss 层提升到解码层；
5. 框架-内容分离的推理范式，确定性结构 token 不占用模型概率质量。

**局限**（详见 §8）：
- 正式 1.21B 训练与 GPU 推理尚未验收，当前验证基于 CPU 微型模型与单元测试；
- v0.4.2 词表变更（574→606）与 v0.4.5 的 606→654（声部槽 4→8）使旧语料与 checkpoint 失效，需重标注；
- 空 Voice 槽标记与训练分布仍不一致（方向 A 待实施）；
- beat 级功能场为 bar 级降级实现。

### 1.5 怎么读这份文档

> **先读大白话，公式当字典用。** 每一节开头有 **「一句话」＋「打个比方」** 讲清模块
> 在干什么、为什么需要它；之后的公式、常量、函数名是给核对用的，**不需要通读**。
>
> 阅读顺序：乐谱怎么变成数字 → §2.0/§2.1/§2.3；模型怎么"懂"调性和声部 → §2.4/§3.0/
> §3.4/§3.5；怎么训练 → §4.0；怎么续出整首曲子 → §5.0/§5.1/§5.2；ABC 六层 → §6.0；
> 哪些没接上 → §8.2。
>
> 全书用一个比喻贯穿：**把模型当成一位作曲学生，ABC 引擎是他的助教和乐理老师，
> 侧信道是他读谱时手边的参考资料。**

### 1.6 全书用的那个比喻

```
乐谱（MusicXML）→ 翻译（converter）→ 单词序列（token）→ 上课（训练）→
作曲学生（Transformer）→ 写作（推理）→ 助教团（ABC 引擎）→ 誊清（renderer）→ 成品 MusicXML
```

助教团全程盯着写作：**A 层**先读开头、规划整首曲子怎么写（类似列提纲）；**B 层**每写一个
音就在耳边提醒"这个音不准/这里该激动了"；**C 层**写完一段回头批改、把问题反馈回去重写。

**侧信道（side channel）**就是这位学生手边的参考资料：调性图谱、和声标注、段落结构、
织体类型……它们不是他要写的词，而是帮助他写对的提示卡，贴在桌角随时能瞄一眼。

---

## 2 符号表示与数据管线

### 2.0 这一章在干什么（先看这个）

**一句话**：把五线谱翻译成一串模型认得的"单词"，并且顺手给每个词贴上一堆小标签
（什么调、哪个声部、什么织体……），供模型读谱时参考。

**打个比方**：模型不识字谱，只认数字。要先把谱子"念"成一段带注释的口述："第一小节开始，
C 大调，右手高音声部，第 0 个十六分格，弹比主音高 4 个半音的音，力度 mf，持续 4 格……"

**主音相对音程**：同一个音在 C 大调是 G、在 G 大调是 D。改成"相对主音高几个半音"后，
无论什么调主音都是 0、属音都是 7——**调性关系直接变成数字关系**。

**sidecar 标注**：光有音符序列，模型不知道"这一小节是属和弦"、"这里是终止式"。
所以另外算一份标注（SSF/功能/织体/终止式/段落），训练和推理时作为"提示卡"喂给模型——
**它们不占用要预测的词，只贴在旁边**（见 §3.1）。

---

### 2.1 REMI 词表

**一句话**：定义模型"认识哪些词"，一共 654 个。

**打个比方**：像是给模型编一本小词典。词分几大类——

- **结构词**：`<Bar>`（小节线）、`<Position n>`（拍点）、`<Tonic C>`（调性）……
  这些是"标点符号"，告诉模型现在到哪了；
- **内容词**：`<Note_ON 4>`（音符）、`<Velocity 4>`（力度）、`<Duration 4>`（时值）……
  这些是真正被"写"出来的东西；
- **装饰词**：`<Artic staccato>`（跳音）、`<Pedal start>`（踏板）……
  各类表情记号。

**关键理解**：模型**只负责写内容词**。结构词由 ABC 引擎的 A1 提前排好版直接插进去
（见 §5.1），模型不需要浪费脑力去猜"这里该不该有小节线"。

词表由 `REMITokenizer(grid_size=32, velocity_levels=8)` 顺序构建，实测 $V=654$
（`chopinote_dataset/tokenizer.py`；v0.4.5 把声部槽 4→8，voice 与 FigV 各扩
一倍，旧的 606 词表 token 不再兼容）。完整分类与 ID 区间：

| 类别 | 数量 | ID 区间 | 形式 / 语义 |
|------|------|---------|-----------|
| Special | 4 | 0–3 | `<PAD> <BOS> <EOS> <MASK>` |
| Bar | 1 | 4 | `<Bar>` 小节边界 |
| Position | 32 | 5–36 | `<Position 0..31>` 固定十六分格位 |
| Program | 172 | 37–208 | 43 乐器 × 4 subtrack |
| Voice | 8 | 209–216 | `<Voice 0..7>` 声部槽（见 §2.3） |
| Note_ON | 121 | 217–337 | `<Note_ON i>`，$i\in[-60,+60]$ 主音相对半音 |
| Velocity | 8 | 338–345 | `<Velocity 0..7>` |
| Duration | 32 | 346–377 | `<Duration 1..32>` 十六分格数 |
| Clef | 9 | 378–386 | treble/bass/alto/… |
| Dynamic | 19 | 387–405 | pppp…ffff + sfz 等 |
| Hairpin | 2 | 406–407 | cresc/dim |
| Artic | 6 | 408–413 | staccato/accent/… |
| Ornament | 4 | 414–417 | trill/mordent/turn/tremolo |
| Pedal | 2 | 418–419 | start/end |
| Slur | 2 | 420–421 | start/end |
| Repeat | 4 | 422–425 | start/end/volta_1/volta_2 |
| Jump | 5 | 426–430 | da_capo/dal_segno/… |
| Tempo | 22 | 431–452 | `<Tempo b>`，$b\in\{30,40,\dots,240\}$ |
| Tuplet | 21 | 453–473 | 20 比率 + `<TupletEnd>` |
| TimeSig | 14 | 474–487 | 2/4…7/8 |
| Rest | 1 | 488 | `<Rest>` |
| GraceNote | 3 | 489–491 | acciaccatura/appoggiatura/grace |
| Tonic | 12 | 492–503 | `<Tonic X>` 12 主音 |
| Beat | 16 | 504–519 | `<Beat 1..16>` |
| Octave | 5 | 520–524 | 8va/8vb/15ma/15mb/end |
| Arpeggio | 1 | 525 | `<Arpeggio>` |
| Bass | 12 | 526–537 | `<Bass pc>` 低音 pitch class |
| Section | 21 | 538–558 | 13 命名 + '0'..'7' |
| SecSum | 1 | 559 | `<SecSum>` |
| FigV | 88 | 560–647 | `<FigV{v} {type}>` 8 声部 × 11 类 |
| Cadence | 6 | 648–653 | `<Cad X>`，X∈{none,PAC,IAC,HC,DC,PC} |

**grid_size 语义（v0.4.2 关键变更）**：一个 position 恒为 $q=0.25$ quarter（十六分
音符），`grid_size` 只界定 Position/Duration 词表上界，**不再是小节容量**。小节容量
由拍号决定（`tokenizer.py::bar_capacity` / `bar_capacity_for`）：

$$
B(n/d) = \max\!\big(1,\ \min(G,\ \mathrm{round}(16n/d))\big)
$$

实测：4/4→16，3/4→12，6/4→24，4/2→32，12/8→24，9/8→18，7/8→14；不可解析→16。
旧公式 $q=4/G$ 隐含"一小节=4 quarter"，使长拍号无论 $G$ 多大都截断（详见 §8.3）。

**规范化**：降号主音→升号（`_FLAT_TO_SHARP`）；罕见 Program→43 保留乐器；非标力度→
19 标准记号（未知→mf）；未知 token→MASK 并告警（`tokenizer.py::encode_token`）。

### 2.2 量化与主音锚定

**一句话**：把乐谱里"第 3.37 拍"这种连续时间，对齐到最近的十六分格；把音高记成
"比主音高几个半音"。

**打个比方**：这是在给音乐**打格子**——真实演奏的音符位置是连续的，模型只认格子，
所以四舍五入到最近的十六分格（**量化**）。格子的宽度固定为十六分音符，跟拍号无关
（v0.4.2 修掉的坑）。音高也一样：不记"这是 G4"，记"比主音高 7 个半音"，换任何调
同一功能和弦的数字都一样。

**容易搞混的点**：`grid_size=32` 说的是"格子最多有 32 个"，**不是**"一小节一定有 32 格"。
4/4 小节只有 16 个十六分格、6/4 需要 24 格、4/2 需要 32 格，由拍号算（`bar_capacity`）。
早期版本把两者当成一回事，导致长拍号小节后半段被丢掉。

三路径（MusicXML/MIDI/PDMX）共享 `_BaseREMI`，$q=0.25$ 固定（`converter.py::_BaseREMI`）。

**offset→position**：小节容量 $P_m=\max(1,\lfloor \text{measure\_dur}/q\rfloor)$，

$$
pos = \min\!\big(G-1,\ \min(P_m-1,\ \mathrm{round}(\text{offset}/q))\big)
$$

（`converter.py` 的 `_events_to_score` / `_assemble_events`）。

**duration→grid**：$dur=\max(1,\min(G,\mathrm{round}(qL/q)))$；grace 固定 1。

**velocity 128→8 级**：$level=\min(7,\lfloor v/16\rfloor)$，缺省 $v=64$。

**主音相对音程**：$i=\mathrm{clamp}(pitch-\text{tonic\_midi},-60,+60)$。
**无实际移调**——MIDI 音高保持绝对值，仅 Note_ON 以主音为参考编码；中途转调由
KeyAnalyzer 每 4 小节分段检测，在换调小节发新 `<Tonic>`。

**调号提取**：优先 `key.Key`，否则 `KeySignature.asKey()`；
`tonic_midi = tonic_name_to_midi(_key_name_to_tonic(key_name))`，None→60（C）
（`converter.py::_key_name_to_tonic`；`tokenizer.py::tonic_name_to_midi`，八度 4 锚定）。

**每小节上下文注入顺序**：`Bar → Tonic(每小节必发) → TimeSig → Tempo → Clef(活跃声部)`；
Position 变化时发 `Position → Bass(该位置最低 MIDI%12)`；Program/Voice 为 delta 编码，
Bar 处重置强制声明。Tempo 量化 $bpm=10\lfloor\mathrm{clamp}(\mathrm{round}(b),30,240)/10\rfloor$。

### 2.3 声部线装配（v0.4.5）

**一句话**：为每条**声部线**（MusicXML 里一段独立单声部的线性序列）分配一个声部槽，
一共 8 个槽（`<Voice 0..7>`）。槽位 = 一条线，**不再按音高排名重排**。

**为什么改**（v0.4.5 前的做法）：旧实现把每个时间点的音按音高从高到低分给
V0→V3（固定四声部 SATB）。这与真实 MusicXML 记谱不符：

- MusicXML 的 `<voice>` 是**严格单声部**的线性序列（实测按 (staff, voice) 时间重叠
  检查 0 例外），而且和弦成员**共享同一个 `<voice>`**。按音高重排会把和弦拆开、把
  一条旋律线切碎成多个声部。
- 4 个槽位不够：抽样 320 首真实曲目，有效声部线 p50=4~5、p90=6~7、max=8；单小节
  同时活跃线数上限也是 8。

**现在的规则**：

- **MusicXML**：线 key = `(part_idx, voice.id)`（`converter.py::_measure_voice_map`
  建立 `id(elem) → voice.id` 映射，再用 `_voice_line_id` 取）。`measure.flatten()`
  会把 Voice 层压平，`getContextByClass(stream.Voice)` 只会拿到**最后一个** Voice
  （实测同一小节里 voice 1 的音符被误报成 voice 2），所以必须在 flatten 前建映射、
  按对象身份查表。取不到 voice 语境时退回 `'1'`（单声部），不丢音符。
- **MIDI / PDMX**：没有原谱 voice，走启发式 `_auto_voice_lines`——同一
  `(prog, sub)` 内，同一 onset 上**时值相同**的一组音算一个和弦（一条线）；线按
  「最近空闲」复用（音高最近者），没有空闲才开新线。
- **槽号排序**：按线的平均音高降序 → 槽 0 最高、末槽最低（与
  `voice_weighted_loss` 的「外声部」语义一致）。
- **超限压缩**：线数 > `MAX_VOICE_SLOTS`(8) 时，按音符数保留前 8 条，其余线并入
  平均音高最近的已保留槽（`_split_to_four_voices`；抽样 23 首里 4 首触发）。

**"不填 Rest"**：某声部在某位置没弹音就**什么都不写**，不补休止符——补休止符会让一个
声部四个休止符就占满整小节时值预算，后面本该有音符的位置没法写（v0.4.2 修掉的 bug，
§5.2）。空缺就是空缺，模型通过 `voice_count_ids` 感知有几个声部在响。

**priority 排序**：最终键 $(measure,pos,prog,sub,priority)$。MusicXML：TimeSig=0、
标记=1、grace=1.5、note=2、rest=2.5、TupletEnd=3。

**渲染回两行谱表**：`renderer._merge_piano_parts` 按**实际活跃槽位分半**——较高的
前一半槽 → 右手（sub=0, 高音谱号），较低的后一半 → 左手（sub=1, 低音谱号）。旧实现
写死 V0+V1=右手 / V2+V3=左手。`scoring.compare_tokens_to_xml` 用同一规则
（`_collect_piano_voices` 先扫出全部活跃槽再分半）。

> **实现差异**：PDMX 路径 position 仅钳 $G-1$，**无拍号容量钳位**（`converter.py::PDMXToREMI`），
> 与 MusicXML/MIDI 不同（见 §8.2）。`fast_converter.process_midi_file_fast` 的
> `grid_size` 默认值已与类默认对齐为 32（v0.4.2-fix6）。

### 2.4 三粒度滑动音阶场（SSF）

**一句话**：用 3 × 12 = 36 个数字描述"这段音乐的调性色彩"，取代"这是 C 大调/这是 G
和弦"这种离散标签；三组分别看段落、小节、拍，并且每一帧都只统计"已经弹出来的音"。

**打个比方**：想象一个**12 格的色轮**，每格代表一个半音（do、升 do、re……）。
我们统计从某个起点（段首 / 小节首 / 拍首）到当前这一刻为止，每个音被弹了多久，
就得到一张"色彩分布图"——主音那格最亮，属音次之，很少用的音那格很暗。

**为什么比"直接标 C 大调"好**：
- 真实音乐很少老老实实待在一个调里。转调、离调、半音化是常态。离散标签要么对不上，
  要么得切成一堆碎标签。
- 12 格色轮是**连续**的：从 C 大调滑到 G 大调，色轮只是整体转了一下，模型能算出
  "这是同一个东西换了个位置"。
- 主音永远在**第 0 格**。所以不管什么调，属音都在第 7 格、下属音在第 5 格——
  **数字含义恒定，模型不用重新学**。

**为什么要三个粒度**：整首曲子有一个总色调（段落级），但每一小节可能临时偏一下
（小节级），每一拍也可能变（拍级）。像画画的"底色 / 局部色块 / 笔触点染"。

**为什么必须因果**（v0.4.2-fix9 的关键变更）：旧实现先统计整段/整小节直方图再平铺给
段内每个 token，位置 t 的输入包含 t 之后才出现的音符——对自回归 LM 等于把答案贴在
题目旁边，训练 loss 虚低且推理期没有"未来音符"可统计。现在位置 t 只依赖 x[0..t]。

SSF 以 36 维（3 × 12）主音锚定半音场替代离散调性/和弦 token，由
`scripts/generate_ssf.py::compute_ssf_causal` 计算（v0.4.2-fix9）：

```
SSF[t] ∈ R^36 = concat(Tonic[t], Local[t], Beat[t])
窗口 [边界, t] 闭区间（含 t）
统计「在响」音符（onset ≤ t 且 onset+dur > 边界）
权重 = 音符在窗口内的实际响时长（延音跨小节切开，各段各算）
归一化 = 概率分布，空窗口 → 均匀 1/12
```

**TonicField（段落级，12 维）**：段首→t 的时值加权概率分布，段末归零。
**LocalField（小节级，12 维）**：小节首→t 的**绝对值**概率分布，小节末归零（**非 delta**）。
**BeatField（拍级，12 维）**：拍首→t 的概率分布，拍末归零；每拍帧数 =
$\mathrm{round}((4/\text{den})/0.25)$（4/4→4, 6/8→2, 4/2→8）。

**主音锚定**：每个音符记录起音时的主音，换算 $rotated=(abs\_pc-cur\_tonic\_pc)\bmod 12$；
转调后旧音符先还原绝对音级再按当前主音取模（v0.4.2-fix21/fix34）。主音恒在 pos 0——
C 大调与 G 大调的同一和弦是同一连续空间的不同点。

**训练与推理同源**：
- 训练：`dataset.py::_build_ssf_causal` 从 token 序列现场计算，**不再读 LMDB 的 `ssf` 键**；
  旧 `_build_ssf_from_func_ids`（按 bar 级 func 标签查 5 个模板展开）仅作为残留保留，
  生产路径不再调用。
- 推理：`generate.py::_build_inference_conditioning` 调用同一个 `compute_ssf_causal`；
  `IncrementalSSF` 做增量加速（逐步生成时 O(T²)→O(T)，实测 2048 token 203s→0.61s）。
- 两侧有 parity 测试逐位比对；`ssf_dim != 36` 或算法异常时退回 `[1/12]*12 × 3` 中性均匀分布。

**标注仍保留**：`compute_ssf_from_tokens`（`generate_ssf.py`）产出三粒度 `ssf` 标注写进
LMDB（`v5:<id>:ssf`），供 func/cadence 推导与审计脚本使用；其内部用 `compute_tonic_field`
/ `compute_local_field` / `compute_beat_field`（max 归一化、稀疏 delta 语义）是标注口径，
与训练/推理的因果概率分布口径不同，不要混用。

> **实现注意**：因果版三场统一按每个音符起音时的主音锚定（转调逐段正确换算）；
> 变拍号按小节维护容量与起点；`num_bars` 是权威小节数，尾部纯休止小节在
> local/beat_fields 无条目，消费者不得由最大键推断。

### 2.5 功能和声标注（Func v3）

**一句话**：自动判断"这小节是和弦的什么功能"——主功能（T）、下属（SD）、属（D）、
还是下属小和弦（SDom）。

**打个比方**：这是给每小节**贴一个功能标签**，像给文章每段标"起/承/转/合"。

古典音乐的骨架是"主→下属→属→主"这样的功能循环。知道每个位置是什么功能，
模型就懂得"这里该不该紧张"、"接下来该回主和弦了"。

**怎么判断的**：先备好"标准答案卡"（每个功能一组调内和弦模板），把这一小节实际弹的
音和每张卡比对**余弦相似度**，选最像的那张。若第一名和第二名太接近（平局或
`ratio<1.05`），就老实标"不确定"（non-func），不硬猜。再加一个**马尔可夫先验**：
参考上一小节是什么功能给候选加权，救回一些单纯比相似度会判错的模糊情况。

`annotate_function.py` 用尖锐模板 + 余弦相似度 + ratio test 分类四功能。

**FUNCTION_TEMPLATES**（12 维，pos0=主音）：已扩展为「调内各级和弦组」（v0.4.2-fix37/fix40）：
每个功能是一组
12 维模板，取组内最高余弦相似度。大调组：T={I, iii, vi}、SD={ii, IV}、D={V, vii°}、
SDom={V7/V, V7/ii, V7/IV, V7/vi, 减和弦}；小调组并入 T+={i, VI}、SD+={iv, ii°}、D+={v}。
beat 级保留单一原模板（`BEAT_TEMPLATES`），因为单拍窗口只有 1~2 个音，扩展模板会让相似度趋同。

**判定级联**（`annotate_function.py::classify_ssf_vector`）：
1. 空向量（全 0.5 或全 0）→ non-func/`empty`；
2. $best\_sim<0.35$（`SIM_THRESHOLD`）→ non-func/`low_sim`；
3. Markov 调整：$adj_f=sim_f\cdot(1+0.1\cdot P(prev\to f))$（`_MARKOV_WEIGHT=0.1`，
   实测分布校准），重排选 best/second，**ratio 仍用原始 sim**；
4. 平局检测：$best\_sim-second\_sim<10^{-6}$（`TIE_EPSILON`）→ non-func/`tie`；
5. $ratio=\frac{best\_sim}{\max(second\_sim,0.01)}<1.05$（`RATIO_THRESHOLD`）→
   non-func/`ambiguous`；否则输出 func。
   两阈值都可由 `calibrate_from_corpus` / `calibrate_markov_from_corpus` 按语料自校准。

$\mathrm{sim}(a,b)=\frac{a\cdot b}{\|a\|\|b\|}$（范数 0→0）。

**MARKOV_TRANSITION**（v0.4.2-fix43 改为语料实测分布）：T→{T:.43,SD:.24,D:.22,SDom:.12}；
SD→{T:.32,SD:.35,D:.20,SDom:.12}；D→{T:.41,SD:.13,D:.33,SDom:.13}；
SDom→{T:.20,SD:.19,D:.21,SDom:.40}。

**三粒度**：section=classify(TF)；bar 用 $\mathrm{clip}(TF+\delta,0,1)$，
若有 BeatField 改用其逐维均值；beat（主粒度）每 bar 内按 pos 升序、prev 每 bar 重置 'T'。

### 2.6 织体与终止式标注

**一句话**：给每个声部每几小节贴一个"伴奏型"标签（阿尔贝蒂、琶音、跨步低音……），
并标出哪里是终止式（乐句的句号）。

**打个比方**：**织体**＝"伴奏的套路"（阿尔贝蒂低音 do-sol-mi-sol 上下摆动、琶音、
跨步低音、震音……），标出来模型就懂得"这一段右手该跑琶音"；**终止式**＝"乐句的标点符号"
（正格终止 V→I 是句号，半终止停在 V 是逗号，伪终止 V→vi 是问号）。

**为什么织体要看 4 个小节**：伴奏型得看一段时间的规律，就像判断一个人是不是在"走路"，
得看连续几步。**判定方式**：把相邻音的跳进（+4、−3、+12）串起来按模式匹配，从上往下试，
第一个匹配上的就是答案。

**织体（generate_fig.py）**：12 类（0=none, 1=block, 2=alberti, 3=arpeggio, 4=stride,
5=octave_tremolo, 6=walking_bass, 7=countermelody, 8=pedal, 9=waltz, 10=broken_octave,
11=tremolo），`WINDOW_BARS=4` 滑窗（步长 2），不足 4 个有效小节跳过。v0.4.2-fix37/fix38
改为**全小节合并分类**（合并所有 voice 后分类，`bar_figs` 各 voice 填同值）并拍号感知
（`beat_frames_of`：每拍 = 16/den 帧，4/4=4、6/8=2、4/2=8）。`classify_window` 判定级联：

1. block：同 position 音数 ≥3 的 position 占比 ≥50%（不再任一 bar 命中即判）；
2. octave_tremolo / broken_octave / tremolo / alberti（周期 3/4 + 周期内 ≥3 不同音高 +
   上下行均衡 ≥0.7 + 极值音重复）/ stride（同小节内 + 强拍须在低音区）/ waltz（按小节：
   首拍单低音 + 后续和弦 + 低音为最低音）/ walking_bass / pedal；
3. `countermelody` 判据已移除（合并所有 voice 后音高方差必然命中）；
4. 默认 arpeggio。

**终止式（annotate_cadence.py）**：常量 `HC_MIN_RATIO=3.5`、`CADENCE_MIN_CONF=0.42`、
`PAC_TONIC_THRESHOLD=0.4`、`MIN_CADENCE_BARS=4`。基础置信度
$\mathrm{conf}=\min(1,\frac{r_D+r_T}{8})$。PAC/IAC 由 D→T 相邻 + BeatField 主音分量
$bf_0$ 阈值判定（$>0.4$→PAC，$>0.1$→IAC）。上下文乘数 `_context_bonus` 按前后
准备/闭合强度取 {1.3,1.1,0.8,0.35,0.2}。$\mathrm{conf}\ge0.42$ 才收录；同 (bar,type)
去重保最高 conf，距离 <4 bar 的贪心丢弃。

> **与乐理定义的差异**：PAC/IAC 由 func 标签 D→T + chroma 主音强度代理判定；v0.4.2-fix39
> 起 PAC 要求大三和弦三个音齐全、IAC 要求活跃音级 ≥3，并移除 `ratio>2.5→PAC` 的 fallback。
> 生成侧终止区长度 `{PAC:2,IAC:2,HC:1,DC:1,PC:2}`、温度增量
> `{PAC:−0.2,IAC:−0.1,HC:0,DC:0,PC:−0.15}`（`generate.py::CADENCE_ZONE_LENGTH` /
> `CADENCE_TEMPERATURE_DELTA`）。

### 2.7 段落标注与复杂度分级

**一句话**：自动找出"这首曲子从第几小节开始进入发展部"，以及给每首曲子打个难度分。

**打个比方**：**段落划分**＝给文章分段——终止式是句号、调性变化是转折、密度突变是语气
加重，把三类线索各自打分再找一条"最省力"的分界线切开（Viterbi 找全局最优切分，而不是
见个句号就切）。**复杂度分级**＝给曲子打难度星级，用于课程训练（先 L1 再 L5），依据织体
复杂度、结构长度、节奏复杂度、乐器数量。

**段落（annotate_sections_v2.py）**：三层边界信号融合 $signal[bar]=\max(\cdot)$：
Tier1 谱面记号（权重 4.0）；Tier2 终止式（PAC 3.0/IAC 2.5/HC 2.0/DC 0.6/PC 1.5 × conf）；
Tier3 调性变化（$1-\cos>0.2$）+ 密度突变（±4 bar Z-score >2.5）。Viterbi 分段：

$$
dp[i]=\max\big(dp[i-1],\ \max_{j} dp[j]+signal[i]-\lambda(i-j)\big)
$$

$\lambda(L)=0$ 若 $L<36$ 否则 $0.05(L-36)/36$；`MIN_SECTION_BARS=6`、`MAX=48`。

> **v0.4.2-fix20 已修**：此前 Repeat/Jump/Position 的 token ID 硬编码为 grid-16 时代值，
> 实际把 Dynamic 当成反复/跳转记号、Position 只覆盖 0..15；现改为 `encode_token` 动态解析
> 并加 `<MASK>` 哨兵。`section type` 仍是 `(s%22) or 14` 的循环占位符（非语义类型），
> 属已知限制（§8.2）。Viterbi 末段已加 `n - i >= min_bars` 约束。

**复杂度（classify_complexity.py）**：F1-F5 过滤（调性清晰度 peakiness<1.3 拒、
调性稳定性、结构、长度 50-16384、时值越界率>0.05 拒）+ 四指标分级
（Texture/Structure/Rhythm/Instr）→ L1-L5。`GRID_SIZE` 已改为 `REMITokenizer().grid_size`
（v0.4.2-fix20），溢出判断按拍号动态容量；仍读 `.tokens` 文件而非 LMDB。

### 2.8 LMDB 存储与数据流

**一句话**：所有处理好的数据（词序列 + 各种标注）存在一个 LMDB 数据库里，
按"文件名 + 数据类型"索引。

**打个比方**：这是一个**超大型的图书馆书库**。早期"一个文件一个 JSON"攒了 480 万个碎文件，
读取慢到不可用；改成 LMDB 后全部塞进一个库，按"第几号抽屉-第几层-什么类别"编排，
查起来是内存级速度。

**书签的编法**：`v5:<文件id>:<数据类型>`。比如
`v5:chopin_op10_no3:ssf` 就是"肖邦作品10之3 的 SSF 标注"。
开头的 `v5` 是版本号——**数据格式变了就升版本号**，这样旧数据不会被误读
（v0.4.2 改了词表，旧数据必须重做，版本号就是防线）。

**标注之间有依赖顺序**：功能标注要用 SSF 的结果，终止式要用功能的结果，段落又要用
终止式的结果——像做菜，得先切菜才能炒。而且这里还有个**循环依赖**需要注意：
段落标注会反过来覆盖段落信息，而 SSF 又读了段落信息——所以标注完得再跑一遍 SSF
才能对齐。这是当前管线的一个坑。

`VERSION=7`，key=`v7:<file_id>:<dtype>`（`lmdb_store.py::version_prefix`）。dtype 实际 **9 种**：
tokens, len, sec, ssf, fig, func, meta, cadence, **cls**。tokens=uint32 LE（4B/token），
len=uint64 LE，其余 msgpack。`get_tokens_tensor` 经 `np.frombuffer→torch.long` 零 Python list。

**标注依赖拓扑**（含循环）：

```
tokens → ssf(读 sec 边界) → func(读 ssf) → cadence(读 func+ssf) → sections_v2(读 tokens+cadence+ssf, 覆写 sec)
fig 独立（只读 tokens）
```

**sec↔ssf 循环依赖**：generate_ssf 读 sec 的 `section_token_positions`；首轮无 sec 退化
单段；sections_v2 又读旧 ssf 做 Tier3 并覆写 sec——故 ssf→func→cadence→sec 后需重跑 ssf
才与新段对齐。

> **管线注意**：旧文件版脚本（`run_full_annotation.sh` / `resume_v4.sh` /
> `run_annotations.sh`）使用 `--input-dir`，与现行 LMDB 脚本（`--lmdb-path` 必填）不兼容，
> **已移除**；当前管线以 `run_e2e_pipeline.py` 与各脚本的 `--lmdb-path` 为准。

---

## 3 模型架构

### 3.0 这一章在干什么（先看这个）

**一句话**：讲这个 1.21B 参数的 Transformer 是怎么搭起来的——核心是一个很常规的
GPT 式解码器，特别之处在于**"提示卡"（侧信道）怎么贴进去**，以及为了让音乐结构合理
加的几个偏置。

**打个比方**：把模型想成一个**瞎子作曲**的人——手里只有"前文"，要猜下一个音符；
**侧信道**就是他桌角贴满的提示卡（"现在是 C 大调"、"你在第 3 段第 5 小节"……）。
提示卡不是文字，而是**直接混进他的感知里**：技术上把提示向量和词向量**加起来**，
而不是拼成一长串让他逐个处理。

**为什么加偏置**：标准注意力对"两小节有没有关系"一视同仁，但音乐不是——**同段内的音
该互相照应**，**相隔很远的小节关系弱**，**同一时间点的不同声部该协调**。所以在注意力
分数上手工加偏置（§3.4、§3.5），强度**可学习**。

---

### 3.1 总体前向与侧信道注入

**一句话**：把词向量和所有提示卡向量**加起来**，作为模型的输入。

**打个比方**：想象一碗白粥（词向量），往里加各种配料（提示卡向量）——加一勺盐、
一勺糖、几滴香油。加完之后还是一碗粥，但它此刻"同时带着"所有配料的信息。
模型就这么一路往下算。

**为什么要用"相加"而不是"拼接"**：拼接会变长（占位置、占算力），相加不改变维度。
而且这些信息本来就是"修饰"性质的——同一位置该不该紧张、是什么调——加在一起
语义上更自然。

**零初始化**：大部分提示卡初始权重为 **0**，训练刚开始时完全不起作用（就是纯语言模型），
之后才慢慢学会"我该贡献什么"，避免初期随机噪声互相干扰。

**全部侧信道在进入第 0 层之前、以逐元素相加注入 embedding 输出；无拼接、无中间层注入**
（`model.py::MusicTransformer.forward`）。前向：

$$
x_t = E_{tok}[u_t] + E_{meas}[m_t] + E_{mis}[\ell_t] + E_{sec}[s_t] + E_{stype}[\tau_t]
+ E_{vc}[c_t] + W_{ssf}\phi_t + E_{voice}[v_t] + E_{fig}[f_t] + E_{cad}[k_t]
+ E_{dur}[d_t] + E_{fs}[g^s_t] + E_{fb}[g^b_t] + E_{ft}[g^t_t]
$$

随后 $x\leftarrow\mathrm{Dropout}(x)$ → 24 层 Pre-LN block → `ln_f` → `lm_head`。
sec_bias/voice_bias 不加在 $x$ 上，而是作为加性 attention bias 传入**每一层**（同一份）。

| 侧信道 | 模块/形状 | vocab | 初始化 |
|--------|----------|-------|--------|
| token | `Embedding(654,2048)` | 654 | $\mathcal N(0,0.02^2)$，与 lm_head 绑定 |
| measure | `Embedding(257,2048)` | 257 | $\mathcal N(0,0.02^2)$ |
| measure_in_section | `Embedding(33,2048)` | 33 | **全零** |
| section（实例 id） | `Embedding(65,2048)` | 65 | $\mathcal N(0,0.02^2)$，第 0 行置零 |
| section_type | `Embedding(22,2048)` | 22 | $\mathcal N(0,0.02^2)$，第 0 行**不**置零 |
| voice_count | `Embedding(17,2048)` | 17 | **全零** |
| ssf_proj | `Linear(36,2048,bias=False)` | 连续 $\phi_t\in\mathbb R^{36}$ | $\mathcal N(0,0.02^2)$ |
| voice | `Embedding(9,2048)` | 9 | **全零** |
| fig | `Embedding(12,2048)` | 12 | **全零** |
| cadence | `Embedding(6,2048)` | 6 | **全零** |
| dur_sat | `Embedding(33,2048)` | 33 | **全零** |
| func_sec/bar/beat | 各 `Embedding(5,2048)` | 5 | **各自全零** |

零初始化使侧信道从恒等映射开始逐步学习语义，避免训练初期不稳定。measure_ids 缺省时
由 Bar token 累积和推导 $m_t=\mathrm{cumsum}(\mathbb 1[u_t{=}\text{Bar}])-1$，clamp[0,256]。

### 3.2 RoPE 位置编码

**一句话**：让模型知道"这个词在前面第几个位置"，用旋转的方式把位置信息编码进向量里。

**打个比方**：这是给每个词**盖一个"时间戳"**。标准做法是加位置编号向量，但序列长了
会"溢出"；RoPE 换个思路——**不加法，改成旋转**：位置越靠后指针转的角度越大，
两个词"相对位置多远"看**夹角差多少**，**相对距离天然被编码**且不会溢出。
音符的"相对距离"（隔了几个十六分音符）比"绝对第几个词"更有音乐意义。

**KV 滚动**：推理时缓存满了会丢最老的，但 RoPE 记的是**绝对位置**，丢掉的只是数据、
相位没变，相对关系依然正确——这是支持长曲子的原因。

频率 $\theta_i=10000^{-2i/d_h}$，$i=0..31$，$d_h=64$（`model.py::_apply_rope`）。旋转采用
**相邻交错对**（interleaved，非 half-split）：

$$
\begin{pmatrix}x'_{2i}\\x'_{2i+1}\end{pmatrix}=
\begin{pmatrix}\cos p\theta_i & -\sin p\theta_i\\ \sin p\theta_i & \cos p\theta_i\end{pmatrix}
\begin{pmatrix}x_{2i}\\x_{2i+1}\end{pmatrix}
$$

应用顺序：q/k 先 QK-Norm + head scale，**再** RoPE；v 不旋转。

**KV 滚动**：cache 为 `[k, v, position_base]`，`position_base` 是已处理 token 的**绝对
计数**。新 k 用绝对位置 $p_0+t$ 旋转后拼接；超过 4096 时 k/v 截尾保留最后 4096，
**已存 key 保留原绝对相位不重旋转**，`position_base` 单调增长不受截断影响，故相对相位差
$p_q-p_k$ 仍正确（`model.py` 的 KV cache 分支）。

### 3.3 QK-Norm 与逐头缩放

**一句话**：在算"谁该注意谁"之前，先把向量的长度归一化一下，防止数值爆炸。

**打个比方**：这是给注意力机制装**保险丝**。注意力分数是 q 和 k 的点积，向量长度一大
点积就爆，softmax 变成"一个 1 其余全 0"，模型听不进别的信息。QK-Norm 在算点积前
**按均方根把每个头的向量缩放到固定长度**（RMSNorm），无论多深尺度都稳定。
**逐头缩放**再给每个头一个可学习系数，让它自己决定"更锐利还是更平缓"。

**per-head RMSNorm**（沿 $d_h=64$，float32 计算后 cast 回）：

$$
\mathrm{RMSNorm}(x)=\frac{x}{\sqrt{\frac{1}{64}\sum_j x_j^2+\varepsilon}}\odot w,
\quad \varepsilon=10^{-6}
$$

可学习增益 $w\in\mathbb R^{64}$ 初值全 1；q/k 各一套，无 bias、不减均值、非 L2。
`use_qk_norm=False` 时为 Identity（`model.py::RMSNorm`）。

**逐头缩放**：`q_head_scale`/`k_head_scale` 各为 `Parameter(ones(32))`，应用于 RMSNorm
之后、RoPE 之前，等效每头 logit 温度 $z_{ij}^{(h)}\propto s^q_h s^k_h\langle\hat q_i,\hat k_j\rangle$
（`model.py::MusicTransformer` 的 `q_head_scale` / `k_head_scale`）。

### 3.4 段落感知注意力（α/β/γ/δ）

**一句话**：在注意力分数上手工加四项偏置，让模型懂得"同一段落内的音更相关、
段落之间要区分、段落交界处要衔接"。

**打个比方**：这是给模型装了一套**"社交距离规则"**——原本每个音符跟所有人均匀交流，
现在：**α（同段增强）** 同段内的音更热络；**β（距离衰减）** 近的小节交流多
（$e^{-d/16}$，距离越远衰减越慢）；**γ（异类型惩罚）** 呈示部和发展部别混为一谈
（是**惩罚不相似**，不是奖励相似）；**δ（边界桥接）** 跨段但小节距 ≤4 的音符额外关照。
四根旋钮都是**可学习**的（初始 0.5/0.15/0.05/0.2 只是"聊胜于无"的量级）；早期把它们
detach 掉是个 bug——拧死不让学等于白装。

**省显存**：四项偏置要算 $T	imes T$ 矩阵（4096 下每层 256MB、24 层 6GB）。做法是**不存
矩阵，只存原始小数据（约 1MB）**，反传时现场重算。

四个可学习标量初值 **0.5/0.15/0.05/0.2**，使用时 clamp 到 $[0,2]$，`decay_len=16`。
对 query $i$、key $j$（$s$=段实例，$\tau$=段类型，$b$=全局小节号，$d_{ij}=|b_i-b_j|$）：

$$
B^{sec}_{ij}=\tilde\alpha\,\mathbb 1[s_i{=}s_j]
-\tilde\gamma\,\mathbb 1[\tau_i{\neq}\tau_j]
+e^{-d_{ij}/16}\Big(\tilde\beta\,\mathbb 1[s_i{\neq}s_j\wedge\tau_i{=}\tau_j]
+\tilde\delta\,\mathbb 1[s_i{\neq}s_j\wedge d_{ij}\le4]\Big)
$$

**语义澄清**（与命名直觉不同）：
- γ 项是**异类型惩罚**（无同类型加分）；
- δ 项是**边界桥接加分**（跨段且小节距 ≤4），非"重置"；
- 指数衰减只作用于 β、δ 两项。

作为 SDPA 加性 float mask 在 softmax 前加入（$z_{ij}+B_{ij}$）。**detach 已移除**
（commit `6aba38e`），α/β/γ/δ 接收梯度（LR×0.1）。

**梯度检查点重建**：训练时不存成品 $(B,1,T,T)$ bias（B=8,T=4096 时 256MiB/层），改存
7 元组 raw $(B,T)$ 张量（~1MiB），每 block 经 weakref 指回模型，反传时重建 bias 再重算
attention+FFN，24 层共省 ~6GiB（`model.py` 的 `_compute_sec_bias` 与 checkpoint 重建路径）。

### 3.5 声部注意力偏置

**一句话**：让同一时间点的不同声部能"听见彼此"，也让同一声部的历史能延续。

**打个比方**：这是给四个声部之间装**对讲机**——四个声部不是各弹各的，要配合：
**同声部吸引（$w_{same}$）** 女高音该记得自己前面在唱什么旋律，保持线条连贯（像说话
要有上下文）；**同位置跨声部（$w_{pos}$）** 同一时刻的四个音要协调，不能女高弹 C、男低
也弹 C 撞在一起（像四个人同时说话得互相听一下）。

**为什么必须"同小节"**：只有同小节内、同一拍点的音才需要协调；跨到第 5 小节的同一拍点
已是另一个和声环境，硬扯关系反而有害。

**v0.4.2 修的一个坑**：判断"是不是同一拍点"用的位置值被残留的 `clamp(0,15)` 压扁了——
32 格之后第 16-31 格全被当成第 15 格，6/4 后半段音挤在一起判断，声部协调完全失效。

`voice_same_bonus` 初值 **0.3**、`voice_samepos_bonus` 初值 **0.1**，clamp $[0,2]$：

$$
B^{voice}_{ij}=\tilde w_{same}\,\mathbb 1[v_i{=}v_j\wedge v_i,v_j{>}0]
+\tilde w_{pos}\,\mathbb 1[p_i{=}p_j\wedge m_i{=}m_j\wedge v_i{\neq}v_j\wedge v_i,v_j{>}0]
$$

同声部历史吸引 + 同位置（同小节）跨声部协调。与 sec_bias 相加合并，checkpoint 同样重建
（`model.py::_compute_voice_bias`）。

> **v0.4.2 修复**：position_ids 原 `clamp(0,15)` 把 Position 16-31 压到 15，破坏长拍号
> 的 samepos 判定；已改为 `clamp(0, max_grid_position)`（`model.py` 的 voice/position id 构造）。

### 3.6 注意力实现与 logit 软封顶

**一句话**：注意力怎么高效算（挑最快的后端），以及可选的"分数软封顶"防极端。

**打个比方**：**后端选择**像在"手工精算"和"高速公路快算"（FlashAttention）之间按输入
形状自动挑最快路径，快路有限制所以有一串 fallback；**软封顶**像音量限幅器，用 tanh 把
极端分数压一压，**默认关闭**（QK-Norm 已够用）。

**容易踩的坑**：手工路径**没有 attention dropout**，快算路径有 0.15，两条路结果严格说
不一样，切换时要留意。

投影 `qkv=FP8Linear(2048,6144)`、`out_proj=FP8Linear(2048,2048)`，reshape $(B,32,T,64)$。
**4D 加性 mask** = sec/voice bias + padding（左补 0 对齐 cache）+ causal
`triu(-inf, diagonal=T_kv−T+1)`。

**soft-cap**：`attn_logit_cap` 默认 **0=禁用**。>0 时走手工路径
$z\leftarrow c\cdot\tanh(z/c)$（加 mask 前），softmax float32；**手工路径无 attention
dropout**，SDPA 路径训练 dropout=0.15（`model.py` 的 attention 实现）。

**后端**：有 4D mask→[FLASH,EFFICIENT]（cuDNN+4D 退 math→OOM）；无 mask 训练→
[CUDNN,FLASH,EFFICIENT]；SDPA RuntimeError→手工稠密回退（packed 拒绝回退）。

### 3.7 前馈网络与输出头

**一句话**：每层后面接一个"思考层"（FFN），最后接几个"预测头"分别输出
下一个音符、段落类型、调性、SSF 重建。

**打个比方**：**FFN** 是每层里的"消化吸收"环节（先放大 4 倍到 8192 → GELU → 缩回，
像漏斗形加工厂）；**多个输出头**是模型有多个分身：**主头（LM head）** 猜下一个 token
（主任务），**段落头**猜段落类型和调性、**SSF 重建头**把内部表示还原成 36 维调性场
（"辅助作业"，逼它理解结构与调性，而不是碰巧猜对音符）。

**weight tying**：主输出头的权重**和词嵌入表共用一份**（输入时怎么理解一个词、输出时
怎么生成一个词本应是同一张表）——省参数也通常更好，这一项省了 120 万参数。

**FFN 是 GELU（非 SwiGLU）**：`FP8Linear(2048→8192)` → `GELU`（精确 erf）→
`FP8Linear(8192→2048)` → `Dropout(0.15)`，$d_{ff}=4d$。Pre-LN 残差
$x\leftarrow x+\mathrm{Attn}(\mathrm{LN}_1(x))$，$x\leftarrow x+\mathrm{FFN}(\mathrm{LN}_2(x))$。

**输出头**：
- LM head `Linear(2048,654)`，**weight tying**（`token_embedding.weight=lm_head.weight`）；
- SectionPredictionHead：两个**单层线性**——key `Linear(2048,36)`（SSF 回归 MSE）、
  type `Linear(2048,23)`（22+1 类 CE）；
- SSFReconstructionHead：单个 `Linear(2048,36)`（MSE）；
- 可选（默认关）：MTP 头、cadence 对比投影 `Linear(2048,64)→LN→GELU→Linear(64,64)`。

### 3.8 模型规格与参数量构成

**一句话**：这个模型多大、参数都花在哪了。

**打个比方**：**账本**。总账 1.21B，大头是 24 层 Transformer（每层 5035 万，共 12.08 亿，
占 99.8%）；词嵌入表只有 134 万（词表才 654 个词）；所有侧信道 embedding 加起来不到 45 万，
**几乎不占参数**（所以 §7 说侧信道消融的参数变化只有 0.034%）。每层里 attention 占 1677 万、
FFN 占 3356 万——**FFN 是 attention 的两倍**。

核心：$d=2048$，$L=24$，$H=32$（$d_h=64$），$d_{ff}=8192$，$T=4096$，dropout=0.15，
`rope_theta=10000`，`gradient_checkpointing=True`。**ModelConfig 有 19 个 use_\* flag**
（含 2 个预留/opt-in：`use_harmony_color=False`、`use_cadence_contrastive=False`、
`use_circular_ssf_loss=False`），TrainingConfig 另有 use_fp8 / use_sequence_packing / use_lmdb。

**参数量实测合计 1,210,931,790（≈1.2109B）** —— 这是 `ModelConfig` 默认值下
**实例化**的参数量核算，不是已训练/已验证的模型（§8.2 第 1 条）。

| 组件 | 参数量 |
|------|--------|
| token_embedding（=lm_head，tied 计一次）654×2048 | 1,339,392 |
| measure 257×2048 | 526,336 |
| section+type (65+22)×2048 | 178,176 |
| voice+count+fig+cad (9+17+12+6)×2048 | 90,112 |
| measure_in_section+dur_sat (33+33)×2048 | 135,168 |
| func×3 3×5×2048 | 30,720 |
| 每层 50,350,272 ×24 | 1,208,406,528 |
| ssf_proj 36×2048 | 73,728 |
| key_head (13×2048+13) | 26,637 |
| ssf_reconstruction_head (36×2048+36) | 73,764 |
| type_head (23×2048+23) | 47,127 |
| ln_f (2048×2) + 6 个偏置标量 | 4,102 |
| **合计** | **1,210,931,790** |

### 3.9 FP8 线性层

**一句话**：把矩阵乘法用更低精度（8 位浮点）算，换来显存减半、速度提升。

**打个比方**：这是**用更粗的笔写字**——16 位（bf16）换成 8 位（fp8），精度低但矩阵乘法
对精度不敏感，显存直接减半、同样显卡跑更大 batch。**缩放**：8 位数值范围窄，先量这批
数字的最大值整体缩放、算完再放大（scale）。**warmup**：训练最开始权重是随机噪声，前
`fp8_warmup_steps` 步先用高精度稳住再切低精度。

**注意**：这是可选功能（`--use-fp8`），默认在 curriculum 脚本里是关的。

scale $\mathrm{scale}(t)=\max(\mathrm{amax}(|t|)/448,10^{-4})$（448=e4m3 最大正规值），
per-tensor。前向 `torch._scaled_mm(x_fp8, w_fp8, scale_x, scale_w, out_dtype=bf16)`；
权重 bf16 存储、bias fp32。反向经列主序双布局缓存，`optimizer.step()` 后
`invalidate_fp8_caches()`。in/out features 均 %16==0 否则回退 `F.linear`。
warmup：前 `fp8_warmup_steps` 步 BF16，之后启用（`fp8_linear.py`；`train.py` 的 FP8 启用逻辑）。

---

## 4 训练系统

### 4.0 这一章在干什么（先看这个）

**一句话**：怎么把这个模型训练出来——喂什么数据、算什么错误、怎么改参数、
怎么分阶段教、以及怎么让它更符合人类偏好。

**打个比方**：训练一个学生，分几件事：**留作业**（§4.1 损失：主作业猜下一个音符，
附加作业段落/调性/SSF 重建）、**重点照顾**（§4.2 不同 token 权重不同）、
**防跑偏**（§4.3 Z-loss 防止过分自信）、**调整学习步伐**（§4.4–4.5 优化器与学习率，
偏置旋钮要慢调）、**分阶段上课**（§4.7 先 MIDI 骨架后完整乐谱）、
**请老师点评**（§4.8 DPO，opt-in）。

---

### 4.1 多任务损失

**一句话**：总错误 = 主任务错误 + 几个辅助任务的错误，加权求和。

**打个比方**：**综合成绩单**。

主科是"下一个词猜得对不对"（CE loss），这是核心。副科有三门：
"段落类型猜对没"、"调性猜准没"、"能不能把调性场重建出来"。

副科的分数权重很小（0.03、0.1），因为它们的作用不是让模型去做好这件事本身，
而是**逼模型在内部形成正确的音乐理解**。如果权重太大，模型会为了副科而牺牲主科，
反而写不好音符。

$$
\mathcal L=\mathcal L_{\mathrm{CE}}^{w}+\lambda_z\mathcal L_z
+\lambda_{\mathrm{sec}}\mathcal L_{\mathrm{type}}+\lambda_{\mathrm{sec}}\mathcal L_{\mathrm{key}}
+\lambda_{\mathrm{ssf}}\mathcal L_{\mathrm{ssf}}
$$

默认权重：$\lambda_z=10^{-4}$、$\lambda_{\mathrm{sec}}=0.03$（**同时用于 type CE 与 key
MSE**）、$\lambda_{\mathrm{ssf}}=0.1$。可选项默认关：MTP（`num_mtp_heads=0`，
$\lambda^{k+1}$，decay 0.3）、cadence NT-Xent（weight 0.05，温度 0.1）。

- $\mathcal L_{\mathrm{type}}=\mathrm{CE}(\text{type\_head},\text{sec\_types\_target})$，
  仅 section 起始 token 有目标（其余 −1），23 类。
- $\mathcal L_{\mathrm{key}}=\mathrm{CE}(\text{key\_head},\text{sec\_keys\_target})$，
  key_head 输出 **13 类**（0=未知 + 12 主音，`config.n_key_classes=13`），
  逐 token 分类（`train.py::_key_classification_loss`）。
  > 文档漂移修正（W5.5）：此前这里写「36 维 MSE、目标为 ssf_fields」——
  > 那是旧实现。旧实现让 `key_head` 与 `ssf_reconstruction_head` 在同一个
  > hidden state 上优化**完全相同**的目标，而专门的 `sec_keys_target`
  > 从未被使用。现在职责正交：key_head 管离散调性，SSF head 管连续
  > 局部/拍级和声状态。
- $\mathcal L_{\mathrm{ssf}}=\frac{\sum_{t,d}m_t w_d(\hat s_{t,d}-s_{t,d})^2}{\max(1,N\cdot36)}$，
  维度权 $w_0=1.0$（tonic 首维）、其余 $0.5$（`ssf_tonic_weight` / `ssf_local_weight`）。

**SSF/key 目标来自因果现场计算**：`ssf_fields` 由 `dataset.py::_build_ssf_causal` 调用
`scripts/generate_ssf.py::compute_ssf_causal` 生成（v0.4.2-fix9~fix10），每帧只依赖
x[0..t]，因此不会泄露未来音符；旧 `_build_ssf_from_func_ids` 模板展开仅残留。

> **遗留字段**：`sec_bars_loss_weight=0.0` 存在但无 bars 头；`sec_keys_target` 构造后
> 未参与 loss（key MSE 目标是 ssf_fields）。无 chord loss。

### 4.2 Token 级权重与重复惩罚

**一句话**：不是所有 token 的错误都同等重要，手工给每类 token 乘一个权重。

**打个比方**：**批改试卷时的重点标记**——**框架词降权到 0.1**（`<Bar>`/`<Tempo>`/`<Clef>`
这些由 A1 直接插进去的词模型不需要猜，花力气学等于无用功）；**拍点词提权到 2.0**
（`<Position>` 决定节奏骨架，**覆盖**降权）；**重复惩罚 ×1.2**（连续 4 个以上同类型词
加惩罚逼它别单调，前 3 个不罚）；**外声部 ×1.5**（女高音和男低音写错特别明显，内声部
不易察觉）；**密度过滤**（某拍点挤了 >8 个音符 → 整小节不参与训练，避免学坏）。

逐 token CE 用 fp32、`reduction='none'`，最终
$\mathcal L_{\mathrm{CE}}^{w}=\frac{\sum_t w_t\mathrm{CE}_t}{\max(1,|\{t:m_t=1\wedge w_t>0\}|)}$。
$w_t$ 按**顺序**构造（`train.py::Trainer._compute_weighted_loss`）：

1. 初始 $w_t=1$；
2. **框架降权（赋值）**：$y_t\in$ framework_ids $\Rightarrow w_t\leftarrow0.1$；
3. **Position 提权（赋值，覆盖降权）**：position 类型 $\Rightarrow w_t\leftarrow2.0$；
4. **重复惩罚（乘）**：连续同类型 run 长度 $r_t\ge4\Rightarrow w_t\mathrel{*}=1.2$
   （第 4 个及以后逐 token 罚，前 3 个不罚）；
5. **声部加权（乘）**：外声部 $v\in\{0,3\}\Rightarrow\times1.5$，内声部 $\times1.0$，
   仅 voice-scoped 类型（note/velocity/duration/rest/…）；
6. **密度过滤（置零）**：任一 Position 音符数 >8 → 该 bar 全部 $w_t\leftarrow0$ 且剔除分母。

framework 集合 = Bar+Program(172)+Tonic(12)+TimeSig(14)+Tempo(22)+Clef(9)+
Position(32)+Section(22)+Voice(4)+FigV(44)+Cadence(6)+Beat(16)。

### 4.3 Z-loss 与环状 SSF 损失

**一句话**：Z-loss 防止模型"过分自信"；环状损失是处理 12 音循环特性的可选方案。

**打个比方**：**Z-loss**＝给学生一个**"别太绝对"的提醒**——训练久了模型会把某个候选
打到极高、其余压到极低，一旦错了就错得很惨；Z-loss 惩罚"数值整体太大"（对 logits 求
平方均值）。注意教科书上的 Z-loss 常写作 logsumexp 形式，**本项目用的是更简单的 logits
平方均值**。**环状 SSF 损失**＝音阶 12 个音转一圈回到原点，目标向量整体旋转一位时直接
算平方差误差很大；做法是**试遍 12 种旋转取最小误差**。**默认关闭**（当前 SSF 是主音
锚定的，不该允许整体旋转）。

**Z-loss 不是 $\log^2\mathrm{sumexp}$**，实际是 **logits 平方均值**：

$$
\mathcal L_z=\frac1N\sum_t m_t\cdot\frac1V\sum_v z_{t,v}^2
$$

仅在有效 label 位置平均（避免 padding 比例影响 CE:z 比值），代码无 logsumexp。

**Circular SSF loss 默认 off**（SSF 主音锚定，不旋转目标）。开启时不是数值 mod，而是
**对 12 个循环移位取最小误差**：

$$
\mathcal L_{\mathrm{ssf}}^{\mathrm{circ}}=\frac1{\max(1,N)}\sum_t m_t
\min_{r\in\{0..11\}}\frac1{12}\sum_d w_d(\hat s_{t,d}-s_{t,(d-r)\bmod12})^2
$$

（`torch.roll` 逐移位堆叠后 min，按三组 12 维分别 roll，`train.py` 的 SSF loss 分支）。

### 4.4 优化器与参数分组

**一句话**：用 AdamW 更新参数，但不同性质的参数用不同的学习率和正则力度。

**打个比方**：**因材施教，不能一刀切**。**weight decay** 防参数无限膨胀，但**不该施加
在 bias 和归一化层缩放参数上**（它们本就该自由调整，衰减等于强行压向 0）；**辅助头
lr×0.5**（配角学太快会抢主角的戏）；**偏置旋钮 lr×0.1**（α/β/γ/δ 是微调档位，用主 lr
推会剧烈震荡）。

**每 phase 重建 optimizer**：两阶段之间动量状态不该直接继承——第一阶段的动量对第二阶段
是误导，所以重建、resume 状态只消费一次。

**AdamW** betas=(0.9,0.95)、weight_decay=0.1、fused=True（回退非 fused）。每 phase
重建 optimizer/scheduler，resume 状态只消费一次（防 phase 2 继承 phase 1 动量）。

**no-decay 判定**：`p.ndim<2` 或 `name.endswith('.bias')` 或含 `ln_`/`.ln`/`norm`。

**LR 分组**（6 组 = 3 类 × decay{0.1,0}）：
- aux 组（section_head/ssf_reconstruction/ssf_proj/mtp_heads/cadence_proj）：lr×0.5；
- bias 组（sec_bias_/voice_same/voice_samepos）：lr×0.1；
- 其余 backbone lr。

> **与 docstring 不同**：bias 组实际只匹配 sec_bias_/voice_same/voice_samepos；
> voice_embedding、cadence_embedding 走 backbone 组。

梯度裁剪 1.0，NaN/Inf 跳过 step；bf16 autocast 无 GradScaler。

### 4.5 学习率调度与 EMA

**一句话**：学习率先热身再余弦衰减；另外维护一份"平滑版"权重叫 EMA。

**打个比方**：**学习率调度**＝开车起步与到站——前 4000 步线性加速（warmup，参数还是
随机的，大步会飞出去），之后余弦减速到站；没有上下界钳制的话，步数跑超了 lr 会诡异
回升。**EMA**＝给权重拍长曝光照片（新 1%、旧 99% 混合），单步权重有噪声、平滑版通常
泛化更好；**但本项目 EMA 只保存不用于评估**——评估用在线原始权重，EMA 只是顺手存进
checkpoint 备用。

**linear warmup + cosine**：

$$
\eta(s)=\eta_{\mathrm{base}}\cdot\begin{cases}s/\max(1,W) & s<W\\
\frac12(1+\cos\pi p),\ p=\mathrm{clip}(\frac{s-W}{S-W},0,1) & s\ge W\end{cases}
$$

progress clamp 防止超 total_steps 后 cosine 回升。单阶段默认 lr=1.5e-4、W=4000、S=100000。

**EMA** beta=0.999，$\theta^{EMA}\leftarrow\beta\theta^{EMA}+(1-\beta)\theta$，仅遍历
parameters（buffer 不更新）。**EMA 从不用于评估或替换主权重**——evaluate 用在线原始
权重，EMA 只随 checkpoint 保存（`train.py` 的 EMA 更新与 checkpoint 保存路径）。

### 4.6 序列打包与注意力掩码

**一句话**：把多条短序列首尾相接拼成一条长序列，填满 GPU，避免 padding 浪费。
**默认关闭**，因为显存开销大。

**打个比方**：**拼车**。原来 batch 里每条样本长度不同，短的必须 padding 到统一长度，空白
照样占显存/算力；打包让下一条样本直接坐到上一条后面。**代价**：必须精确画出"谁和谁能互相
看见"的边界（**块对角掩码**）——第 1 条样本不能看到第 2 条的词，且每条内部仍要遵守因果
掩码。**实现细节**：**填充行允许"看见自己"**（否则该行全 −∞、softmax 出 NaN）。

默认 **off**（`use_sequence_packing=False`，dense mask 显存验证后 opt-in）。batch 内
样本按序 cat，第 i 个全段 seq_ids=i，切 4096 chunk；末 chunk pad（token=0、label=−100、
seq_id=−1、ssf=0.5）。掩码为 **bool**（True=保留）：

$$
M_{b,ij}=\begin{cases}\text{True} & (s_{b,i}=s_{b,j}\ge0\wedge j\le i)\vee(s_{b,i}<0\wedge i=j)\\
\text{False} & \text{otherwise}\end{cases}
$$

block-diagonal ∧ causal ∧ 非 pad；**pad 行允许自注意**防 softmax NaN，pad 不进 loss。
v0.4.2-fix31 起**不再降级**（降级会让 packed chunk 内不同曲目互相看见，注意力泄漏）：
bool 掩码 1 字节/元素，B=32/T=4096 仅 0.54 GB，上限 1.5 GB（约 1.5e9 元素），超限
MemoryError；模型侧用 `torch.where(mask, 0.0, -inf)` 转成加性掩码。seq_ids 边界重置声部/位置。

> **caveat**：训练总传入 dataset 按整文件算好的 measure_ids，packing 时模型的按 seq
> 重置分支不生效（潜在边界不一致）。

### 4.7 课程训练

**一句话**：分两个阶段教——先学音符骨架（MIDI），再学完整表达（完整乐谱）。

**打个比方**：**先学骨架再学血肉**。弹琴初学者不会一上来就学踏板、装饰音、力度层次；
先学会"什么音、多长、什么节奏"（骨架），再加表情记号（血肉）。Phase 1（MIDI 预训练）把
踏板/力度等 token 的 loss 屏蔽（标 −100）专心学音符骨架；Phase 2（MusicXML 微调）完整
乐谱全量学习。

**"无 gate"**：不是第一阶段指标达标才进第二阶段，而是**固定步数跑完就走下一阶段**——
更可预测，但不会因提前收敛而省时间。

**两阶段，无 gate**（固定步数顺序执行）：
- Phase 1 pretrain（MIDI）：250000 步、lr 2e-4、warmup 5000，`TokenLossMask` mask
  clef/dynamic/hairpin/artic/ornament/pedal/slur/octave/arpeggio/grace/repeat/jump/tuplet
  （bass=False），命中 label 置 −100；
- Phase 2 finetune（MusicXML）：100000 步、lr 1e-4、warmup 2000、全量 loss。

dropout 阶梯按 global_step {0:0.15, 47000:0.10, 80000:0.08}。脚本默认 batch 8×accum 2=16。

> **FP8 默认不一致**：curriculum 脚本 `--use-fp8 False`/warmup 100 覆盖 TrainingConfig
> 的 True/500，以脚本为准。

### 4.8 DPO 偏好优化与 LoRA（opt-in，默认关闭）

**一句话**：让模型生成多个版本，人（或评分器）挑出好的，然后**教模型往好的方向偏**。
用 LoRA 只调一小部分参数，省显存。

> **状态**：DPO 是 **opt-in**。`TrainingConfig.dpo_enabled=False` 默认关闭；
> `run_curriculum_training.py` 需显式 `--dpo-enabled`（配套 `--dpo-interval` 等参数）才启用，
> 生成链路 C2 默认也不做梯度回传。

**打个比方**：**请老师点评作文**。

模型写了 5 篇同类作文，老师挑出最好的和最差的（这叫"偏好对"）。DPO 的学习目标是：
**让"好的那篇"的概率上升，"差的那篇"下降**。

公式里那个 $\log\sigma$ 的意思是：只要好和差的"分数差距"变大就行，不追求具体分数
——这比传统"先训练一个打分模型再强化学习"（RLHF）简单得多，不用两个模型来回折腾。

**reference model（参考模型）是干什么的**：它是一份**冻结的原版模型**。
对比"我现在有多想写这篇"和"原版有多想写这篇"——**看的是相对变化**，不是绝对概率。
这能防止模型为了讨好偏好对而彻底跑偏（比如什么都写成同一首曲子）。

**LoRA 是什么**：不修改原来那个巨大的权重矩阵 $W$，而是在旁边**加一个小补丁**
$\Delta W = BA$。$B$ 和 $A$ 都很瘦（rank=8），参数量极少。训练只更新补丁，
原权重完全冻结。这样 1.2B 的模型只需要训练几百万参数。

**merge（合并）是什么**：训练完后把补丁**焊回原权重**（$W \leftarrow W + \Delta W$），
推理时就是普通模型，没有额外开销。

$$
\mathcal L_{\mathrm{DPO}}=-\mathbb E\Big[\log\sigma\big(\beta[(\log\pi_\theta(y_w|x)-\log\pi_{ref}(y_w|x))-(\log\pi_\theta(y_l|x)-\log\pi_{ref}(y_l|x))]\big)\Big]
$$

β=0.1。序列 log-prob 为 continuation 位置求和；**labels 不再 shift**（seed 段 −100 +
continuation 原样，首个 continuation token 由最后 seed 位置 logits 计分）。

**reference model**：加 LoRA 后 deepcopy（B 零初始化 ⇒ 数值等于基座），eval+冻结。
**LoRA** 仅注意力 qkv：rank=8、alpha=16、scaling=2；A kaiming_uniform、B 零初始化；
$y=Wx+(xA^\top B^\top)\cdot s$。**merge** $\Delta W=(BA)\cdot s$（(out,in) 空间，旧式
$B^\top A$ 是维度错误）。优化 AdamW(lr 1e-4,wd 0.01)、epochs 3、batch 1、max_seq_len 1024。
偏好对：同 seed 按 total_score 取 top 5 两两配对，min_gap 0.15、max_pairs 200。

### 4.9 检查点与可复现性

**一句话**：存盘要存全——不光存权重，还要存优化器状态和**随机数状态**，
否则续训接不上。

**打个比方**：**存档要连"骰子摇到哪了"一起存**。

训练里有大量随机性：数据打乱顺序、dropout 随机丢弃、随机裁剪窗口。如果只存权重，
续训时这些随机序列从头来——模型的训练轨迹就变了，前后对不上。所以要把
Python/NumPy/PyTorch/CUDA 四套随机数生成器的状态一起存下来。

**这也解释了为什么做消融实验必须固定 seed**：不固定的话，两次实验的差异你分不清
是"组件有用"还是"这次骰子摇得不一样"。

`step_{N}.pt`：step、model/optimizer/scheduler state、loss、config(asdict)、
ema_state、**rng_state{torch,numpy,python,cuda}**。behavior_version 随 config 序列化
（非独立键），缺失按 legacy 警告。`best.pt` 仅 model+ema+config（无 optimizer/rng），
原子 tmp→rename。异步线程保存，保留最新 2 个 step。

**DataLoader**：num_workers=0（强制）、pin_memory=False、shuffle=True、drop_last=True、
generator 一次性播种（依赖入口先 torch.manual_seed）。val loader 无 generator。
随机裁剪用 Python random.randint。

---

## 5 推理生成引擎

### 5.0 这一章在干什么（先看这个）

**一句话**：给定一个开头（seed），怎么一步步把整首曲子写出来。

**打个比方**：**老师和学生一起写作文**。让模型从零自由发挥容易跑题（忘调性、忘段落、
忘小节线），所以：**老师先搭骨架**（A1 的 `build_framework`，小节线/换调/拍点/声部位置
全部提前固定）→ **学生只填内容**（每个空槽 `<Position 4> <Voice 0> ___` 里放什么音、多长、
多响）→ **助教在旁边管着**（B 层封掉超音域、时值溢出的音）→ **写完一段回头批改**（C 层，
发现问题重写）。

**"框架-内容分离"是本系统最关键的设计之一**：模型 100% 的注意力都花在"音乐内容"上，
不用浪费在"这里该不该有小节线"这种确定性的事上。

---

### 5.1 框架-内容分离

**一句话**：确定性结构由程序预先插好，模型只负责填音乐内容。

**打个比方**：**填空题 vs 命题作文**——纯自回归要求模型同时决定"写什么"和"怎么排版"，
容易两头顾不上；填空题把排版固定好，学生只需专心填空。

**具体怎么做的**：

```
老师排好的骨架（一次性生成）：
<Bar> <Tonic C> <TimeSig 4/4> <Tempo 120> <Program 0> <Clef treble>
  <Position 0> <Voice 0> <Voice 1> <Voice 2> <Voice 3>
  <Position 1> <Voice 0> <Voice 1> <Voice 2> <Voice 3>
  ...（一共 16 个 Position × 4 个声部）
<Bar> ...

学生要填的：每个 <Voice x> 后面那一小段
```

模型写的时候，遇到骨架词就直接照抄（不采样），遇到空槽才开始发挥。

**代价/遗留问题**：骨架给每个拍点的每个声部都留槽（每小节 64 个），但真实音乐每小节
平均只有十几个音——**大量空槽**。空槽现在什么都不产出（v0.4.2 修掉了"空槽补休止符"），
但仍留着连续的 `<Voice 0><Voice 1>...` 标记，而训练数据里不长这样——这是已知的分布
不一致问题（§8.3 方向 A）。

`stage3_iterative_generate` 全链路：seed → A1 plan_structure/harmony/phrases →
`build_framework` **一次性预插全部框架 token** → 逐 token 消费（fw_idx）→ 内容槽采样 →
retry 循环 → C 审查 → 渲染。

框架 token（Bar/Tonic/TimeSig/Tempo/Clef/Program/Position/Cadence/FigV/Section）
**直接 append 不采样**；Voice 标记后的内容槽由模型采样。确定性结构 token 不占用模型
概率质量，这是框架分离的核心收益。

### 5.2 内容槽状态机

**一句话**：一个空槽里能填什么词是**有语法**的——必须先写音符、再写力度、最后写时值，
不能乱来。用一个"状态机"卡住。

**打个比方**：**填表格的格位顺序**——填一张音符卡片正确顺序是 `音符 → 力度 → 时值`
（"弹 C，力度 mf，持续一拍"），先写时值再写音符就不合法。所以每个空槽维护"当前状态"，
只看允许的下一类词：

| 当前状态 | 下一步只能填 |
|----------|-------------|
| `start`（刚开始） | 音符、休止符、或各种前置标记（力度记号、踏板……） |
| `note_pending`（写了音符） | 力度、或演奏法标记 |
| `velocity_seen`（写了力度） | 时值、或演奏法标记 |
| `rest_pending`（写了休止符） | 时值 |

**`note_pending` 不再允许再写音符**（v0.4.5-fix5）：和弦在语料里写成
`Note_ON/Velocity/Duration` 三元组的**重复**，不是连续 Note_ON。全量 176 首
197,748 个音符实测 `Note_ON` 之后 100% 是 `Velocity`、`Velocity` 之后 100% 是
`Duration`（0 例外）。旧实现放行 `Note_ON`，模型便产出语料里不存在的语法形态
（实测生成 157 个 Note_ON 只配到 59 个 Duration，55 组连续 Note_ON 最长 12 个）。

**一个槽最多写 12 个词**（`_MAX_CONTENT_TOKENS_PER_SLOT`），写到时值就结束。写完 12 个还
没写时值（模型卡住）时**兜底**：有音符就补力度+时值，什么都没写就**直接放弃这个槽**
（v0.4.2 的修复：以前硬塞一个休止符，把声部时值预算吃掉，后面的音全弹不出来）。

`_content_ids_for_state` 四状态合法集合（`generate.py`）：

| 状态 | 合法 token | 大小 |
|------|-----------|------|
| start | Note_ON ∪ Rest ∪ prefix_decoration(55) ∪ note_decoration(10) | 187 |
| note_pending | Velocity ∪ note_decoration | 18 |
| velocity_seen | Duration ∪ note_decoration | 42 |
| rest_pending | Duration | 32 |

状态判定优先级 rest>velocity>note>start。`_MAX_CONTENT_TOKENS_PER_SLOT=12`；采出
Duration 即 break。**空槽不产出任何 token**（v0.4.2-fix1）：模型未出音符的槽直接跳过，
不补 Rest、不占时值。不完整音符补 Velocity/Duration：
`fallback_dur=max(1,min(4,remaining))`。模型主动采样的 Rest 保留（训练分布内）。

> **接线缺口**：`VoicePitchTracker` 只在 seed/Bar/采样内容 token 处 feed，**框架的
> Voice/Position token 不喂 tracker**，故生成区 tracker 的 current_voice/position 停留
> 在 seed 末状态，bar_summary 声部归属失真（影响 ContourBias/Affect，§8.2）。

### 5.3 采样与偏置

**一句话**：从模型给出的概率分布里"抽签"决定写哪个词，抽之前先按各种规则调整概率。

**打个比方**：**抽奖前的规则调整**。抽之前依次：① **挡住违规的**（mask，该槽不允许的词
概率归零）；② **挡住 B1 禁的**（超音域、时值溢出、C 层批评过的音）；③ **加成想鼓励的**
（该收束处给休止符加分、该喘气处给长音加分）；④ **调温度**（高=更随机大胆，低=更保守）；
⑤ **top-k 截断**；⑥ **multinomial 抽签**。

**温度随段落变化**（音乐感的关键）：**温区退火**（每段内冷→热→冷：开头 0.8 倍、中段
1.3 倍以上、结尾 0.7 倍）；**终止区降温**（PAC 降 0.2）；**乐句呼吸**（句首句尾稍稳）；
**呼吸偏置**（接近终止时给休止符和长音加分——像唱歌到句尾换气）。

每步：$\ell=\text{logits}/\max(T,10^{-8})$ → content_mask（状态合法集合外 −inf）→
hard_bans merge → C octave bans → ABC 偏置（ContourBias/motif guidance，仅
start/note_pending）→ 呼吸偏置 → top_k 截断 → softmax → multinomial。

**每 bar 温度管线**（顺序）：温区退火 → 终止区 ΔT → 乐句进度因子（<0.2→×0.9，
>0.7→×0.85）→ dramatic_curve（off，**覆盖**而非叠乘）→ affect_bias（off，×clip）。

**呼吸偏置** `breathing_bias`（按距终止小节数 L）：
$(b_r,b_d)$={(0.8,0.5) L≤0; (0.4,0.2) L=1; (0.15,0.1) L=2∧p>0.5; (0,0) else}。

> **stage3 的 gen_params 消费面**：`temperature`、`top_k`（显式参数）与 `complexity`、
> `rest_penalty` 作用于采样（v0.4.4 起 `rest_penalty` 在 start 状态压低 Rest logit）；
> `use_theory_bans` / `use_range_bans` / `use_contour_bias` / `use_motif_guidance` /
> `use_note_on_range` / `use_dramatic_curve` / `use_affect_bias` / `use_motif_transform` /
> `use_cadence_boost` / `ssf_template` 决定 ABC 接线。
> `key_bias_strength` / `max_polyphony` / `lock_time` / `lock_tempo` / `lock_program` /
> `prog_switch_strength` / `prog_switch_interval` **已接入 stage3 的小节体采样器**（W4.2）：
> `lock_time`/`lock_tempo` 禁止小节体内的拍号/速度变更，`lock_program` 收窄可用音色，
> `max_polyphony` 限制同一槽位的和弦音数，`key_bias_strength` 对调内音加分/调外音减分，
> `prog_switch_*` 在长时间不换音色时抬高被冷落音色的 logits。
> CLI 两个 stage3 调用点已统一经 `_gen_params_from()` 透传 `--complexity` /
> `--rest-penalty` / `--key-bias` 等全部参数；`--complexity` 默认 5.0 中性，
> BFeedback 的 `adjustments['complexity']` 因此在默认路径生效。

### 5.4 KV 缓存与侧信道重建

**一句话**：为了不重复计算，把前面算过的东西缓存起来；但侧信道必须每步重新算。

**打个比方**：**边写边记笔记**。模型每写一个词理论上要把前面所有词重读一遍，太慢；
所以用 KV cache 把前面算过的"阅读笔记"存下来，新词只算增量。

**问题来了**：侧信道（调性、段落、声部……）是**从完整序列算出来的**，缓存只存了模型
中间状态，没存"现在是第几小节、什么调"；所以每写一步都得**回头把整个序列扫一遍重算
提示卡**——这是推理时的主要开销之一。

**缓存满了怎么办**：长曲子超过 4096 时丢掉最老的、只留最近 4096 个；因为 RoPE 记的是
绝对位置（§3.2），丢数据不影响相对关系。

`_flush_pending` 按 `max_seq_len` 切 chunk 喂模型，kv_caches 每层 [k,v,position_base]。
超 4096 时 k/v 截尾，**已存 key 保留绝对 RoPE 相位**，position_base 单调增长。
`_build_inference_conditioning` 每步从全前缀重建侧信道：measure_ids（Bar 累积）、
section_ids/types、measure_in_section、voice_count、voice_ids（前向填充）、
position_ids、dur_sat（Position lookahead Voice）、fig（Voice 处取 bar_figs 前向填充）、
cadence（Bar lookahead）、func_sec/bar/beat、ssf_fields（因果 36 维，`IncrementalSSF`
增量维护，回退时重建）。

**func_beat 降级**：A1 只规划到 bar 级，func_beat_ids 复用 bar 级类别。

### 5.5 Seed 侧信道 parity

**一句话**：开头那几小节（seed）的提示卡，要按训练时的规矩来算，不能随便糊弄。

**打个比方**：**同一个学生的两张考卷要用同一套评分标准**。训练时侧信道是从标注数据里
读出来的（这段是主功能、这个声部是琶音），推理时给 seed 也该这么算；但 seed 是原始乐谱、
没有现成标注，且 seed 里根本没有 `<FigV>` / `<Cad>` token，按"扫 token"算会全是 0
（**训练时有值、推理时是 0**，模型就懵了）。解决办法：推理时**现场跑一遍标注管线**
（与训练同一批函数）把 seed 的 func/fig/cadence 算出来。

**SSF 怎么算**（v0.4.2-fix9~fix11 起）：seed 区与生成区**统一**用
`scripts/generate_ssf.py::compute_ssf_causal` 对当前完整前缀现场计算因果三粒度 36 维场，
与训练侧 `dataset.py::_build_ssf_causal` 逐位一致（有 parity 测试）。旧实现按小节平铺
`ssf_by_bar`（func 模板查表）已降级为 `ssf_dim != 36` 的旧 checkpoint 兜底路径；
`ssf_dim == 36` 时异常兜底为 `[1/12]*12 × 3` 中性均匀分布。

seed 区无 `<FigV>`/`<Cad>` token，token 扫描会全 0。`seed_annotation` 现场用标注管线
纯函数（compute_ssf_from_tokens→annotate_from_ssf→classify_tokens→detect_cadences）
计算 func/fig/cadence，`_build_inference_conditioning` 仅对 seed 区用标注覆盖，生成区
保持 A1 计划。

### 5.6 重试与 C 反馈闭环

**一句话**：写完一遍让 C 层打分，发现问题就重写；同一条批评意见会一直记着，防止
重写时又犯。

**打个比方**：**老师批改作文后让学生重写**。学生写完一整首，C 层（乐理审查）检查段落
比例、终止式、某段是否太空，有问题就列"修改意见单"（structural_fixes），然后**重写整首**
（不是局部改）。C 层还会给出**持久禁令**（"以后不许弹这个八度"），重写时依然生效——
避免重复犯同一个错误。重写时动机库、统计基线、和声规划、乐句规划全部重建（结构可能变了，
旧和声进行对不上新段落划分）。

重试条件：structural_fixes 非空 ∨ retry_requested；max_retries 默认 2。每次重试重建
A2/A3（全新 seed 基线）、harmony/phrases（结构修复改变段边界）、PhraseState。
C fatal：reset_section→retry_requested+aborted；abort→终止。段间
`_apply_section_c_feedback`→apply_c_feedback_to_bans（持久 pitch/interval/octave 禁令）
+ `_apply_c_octave_bans`（每步）。

---

## 6 ABC 认知引擎

### 6.0 这一章在干什么（先看这个）

**一句话**：ABC 是围着 Transformer 转的六个"助教"，分别负责**规划、记动机、
统计数据、卡规矩、调情绪、批作业**。

**打个比方**：Transformer 是**很有天赋但没经验的作曲学生**，ABC 是配备给他的助教团队：

| 层 | 助教 | 干什么 | 类比 |
|----|------|--------|------|
| **A1** | 结构规划师 | 开工前先定"这曲子几段、每段几小节、什么调、和声怎么走" | 写作文前列提纲 |
| **A2** | 主题管理员 | 找出开头那个"动机"（记忆点），后面负责变形重现 | 记住主旋律，后面变奏用 |
| **A3** | 数据统计员 | 记录每小节的音符密度、休止比例、力度，算出"正常水平"是多少 | 记录学生的答题节奏，判断哪题答得太仓促 |
| **B1** | 纪律委员 | 一票否决：音域外的不许弹、时值溢出的不许写、声部不能交叉 | 硬性规矩，违反直接打回 |
| **B2** | 情绪导演 | 调整"大胆程度"：发展部放开写，终止前收住 | 导演说"这场戏演激烈点" |
| **C** | 批卷老师 | 写完检查乐理对错、算分数、提修改意见 | 交作业后批改 |

**运行频率**：**A1/A2/A3 开工前跑一次或按小节跑**，**B1/B2 每写一个音都跑**（影响采样），
**C 写完一段或全曲后跑**。开销差别很大。

**接线程度参差不齐**（§6.8 有完整矩阵）：有些模块做好了但 0 调用点，有些接上了但只用
一部分功能。读代码时要注意区分"设计意图"和"实际在跑的东西"。

全局约定：Note_ON 存主音相对半音程 $[-60,60]$；1 position = 0.25 quarter；
小节容量 $C=B(\text{ts})$。

### 6.1 A1 框架记忆

**一句话**：按曲式模板把整首曲子的段落、调性、和声、终止式全排好。

**打个比方**：**写作文前先列提纲**——奏鸣曲式大概就是"呈示部 35% + 发展部 35% +
再现部 30%"，发展部要转调（去远一点的地方），结尾回主调并给完满终止。

**和声进行是查表来的**：每个段落类型配一套经典和弦进行（主题段用
`I - IV - V - I - vi - ii - V - I`），最后两小节换成终止式所需和弦（V-I 等）。
**"创新预算"**（innovation_budget）：每段分配"允许发挥的额度"，发展部给得多（0.35）、
呈示部给得少（0.10），喂给 B2 决定该段"温度"能有多高。

**曲式模板** `FORM_TEMPLATES`（`planner.py`），条目=(type, ratio, budget)：

| form | 段落 (ratio, innovation_budget) |
|------|-------------------------------|
| sonata | exposition(.35,.10)/development(.35,.35)/recapitulation(.30,.08) |
| binary | a(.50,.10)/b(.50,.15) |
| theme_variations | theme(.20,.05)/variation×3(.20,.25)/coda(.20,.05) |
| free | theme(.25,.08)/development(.50,.30)/coda(.25,.05) |

`plan_structure`：$R=\max(1,\text{target\_bars}-\text{seed\_bars})$，非末段
$n_i=\max(1,\lfloor R r_i/\sum r\rfloor)$，末段拿剩余。调性：development 等→
`_relative_key`（**沿五度圈索引+1，非严格乐理关系调**）；终止式 coda/末段→PAC，
development→HC，其余 IAC。

**和声模板** `_HARMONY_TEMPLATES`（theme1=`I IV V I vi ii V I` 等）；
`tonal_progression_template` 循环填充，bar≥n−2 替换终止对（PAC/IAC=[V,I]，
HC=[ii,V]，DC=[V,vi]，PC=[IV,I]）。段间转调段首和弦被 pivot 替换（恒 'V'）。

**SSF**：推理实际走 §2.4 的因果累积场（`compute_ssf_causal`），A1 的 `harmony` 只供
func_sec/bar/beat 侧信道与 `use_cadence_boost` 增强。`_ssf_for_bar`（`_func_category`
→ `_ssf_from_func_id` 加权模板）只在 `ssf_dim != 36` 的旧 checkpoint 兜底路径与
`ssf_template='binary'` 时使用；`harmony_to_ssf` **0 生产调用点**。

**cadence_ssf_boost**（strength=0.2）：PAC/IAC $s_7{+}{=}\sigma,s_{11}{+}{=}0.75\sigma$；
HC $s_7{+}{=}\sigma$；PC $s_5{+}{=}\sigma$；DC 不变。

**DramaticCurve**：段张力 (t_start,t_end) + peak_pos + smoothness，段内 Cubic Hermite
插值 $H(t)=h_{00}p_0+h_{10}m_0+h_{01}p_1+h_{11}m_1$，$m_0=m_1=(p_1-p_0)\cdot s$；
段边界 crossfade（fade_bars=2）；`get_derivative`=$(c_{b+1}-c_{b-1})/2$。

**build_framework** 每小节只注入**头部**：`Bar→Tonic→TimeSig→Tempo→Clef(活跃声部)→
FigV(per-voice)→Cad(终止区)`（W1.2）。**小节体**（`<Position>`/`<Bass>`/`<Program>`/
`<Voice>`/`<Beat>` 与音符、休止、装饰）全部由模型在 grammar 状态机下采样 —— 语料里
header 中 `<Program>` 出现 0 次、首个体 token 恒为 `<Position 0>`，框架不该替模型写这些。
声部检测：Voice 计数≥3 为活跃。

### 6.2 A2 动机提取与变换

**一句话**：抓住开头那个"记忆点"（动机），把它抽象成一串相对数据，后面用来做变奏。

**打个比方**：**主题与变奏**——贝多芬《命运》开头"短短短长"就是动机，后面整首交响曲都
在变奏它（倒过来弹、拉长、缩短、移调……），但听得出"还是那个东西"。

A2 把动机抽成几组数字：**轮廓（contour）** 相邻音跳进、**节奏（rhythm）** 相对时值、
**音级（scale_degrees）** 调内第几级、**重心（register_centroid）** 大致音区、
**地标（landmarks）** 哪几小节最重要（开头、高潮、最有特点的）。**9 种变形手法**：
倒影、逆行、增值、减值、碎片化、模进……

**容易误解的地方**："重心"记的是**相对音程的平均值**，不是绝对音高——整首曲子可能转调。

**MotifDNA**：contour/rhythm/scale_degrees/strong_beat_mask/register_centroid/ambitus。
`extract_dna`：$\text{contour}_i=p_{i+1}-p_i$；$\text{rhythm}_j=d_j/\max(\bar d,10^{-8})$；
scale_degrees=Deg(p%12)（{0:1,2:2,4:3,5:4,7:5,9:6,11:7}，非调内→0）；
register_centroid=$\frac1N\sum p_i$（**interval 空间均值，非绝对 MIDI**）。

**landmarks**：statement=首 bar；climax=argmax density；distinctive=argmax
$\mathrm{KL}(P_b\|P_{base})$。

**9 算子**（全部无副作用）：

| 算子 | 公式 |
|------|------|
| retrograde | $c'_i=-c_{n-1-i}$，其余逆序 |
| inversion | $c'=-c$ |
| augmentation | $r'=2r$ |
| diminution | $r'=\max(0.25,0.5r)$ |
| retrograde_inversion | retrograde∘inversion |
| fragment | 取前 $\lfloor n\cdot0.5\rfloor$ |
| sequence | $s'=\mathrm{clamp}(s+step,1,7)$，centroid+2step |
| interval_expand | $c'=\mathrm{int}(1.5c)$ |
| rhythmic_vary | 按 [1,.5,1,.5,…] 重采样 |

**渲染** `_motif_start_midi`：$m_0=\text{tonic}+\text{S2D}[\mathrm{clamp}(s_0,1,7)]$，
centroid 八度对齐；逐步 $m_{k+1}=\mathrm{clamp}(m_k+c_k,21,108)$。

### 6.3 A3 统计画像

**一句话**：记录每小节"有多少音、多少休止、多响"，用来判断后面写得是不是太密/太空。

**打个比方**：**仪表盘**——这一小节塞了 20 个音（太密？）、几乎全休止（太干？）、力度
一直很轻（太单调？）。**基线**：开工前先量 seed 的"正常水平"（如平均每小节 12 个音），
之后某小节只有 1 个音、和基线差太远，B2 就报警。**时值容量（DurSat）**：每个声部每小节
有固定时值预算（4/4 是 16 格），累积超过就溢出。

`record_bar`：note_count、density、rest_ratio=$R/\max(1,N+R)$、velocity_mean、
pc_dist（interval%12 归一）、pitch_range。**DurSat**：
$\text{cum}[v]\leftarrow\max(\text{cum}[v],pos)+d$，overflow if cum>$C+2$（**A3 容忍
+2**）；bar_fill_ratio=total/C。`set_baseline` 从 seed 算基线；`get_trend` 最近 8 bar
OLS 斜率；`snapshot_section` 段内均值+标准差。

### 6.4 B1 硬约束

**一句话**：一票否决——违反音乐硬规矩的音，直接在采样前封杀。

**打个比方**：**游戏里的"禁区"**——不是"建议别这么做"，而是**根本点不出来**。B1 每
一小步都跑，把不允许的选项划掉：**时值溢出**（只剩 2 格则禁所有时值>2）、**声部已满**
（连 1 格都放不下则该声部此位置什么都不能弹）、**非活跃声部**（Voice 标记禁用）、
**C 层禁令**（上次批改发现"这个音域不该用"就持续封杀）。

**硬约束均已接线**（v0.4.2-fix17/fix26/fix27/fix31）：`use_theory_bans`（平行五/八度、
声部交叉、极端跳跃）与 `use_range_bans`（声部音域）**默认 True**，且修正了「B1 禁令
被 `clear()` 清空」「音域禁令有 1 token 延迟」两个顺序 bug。音域表是
`GM_INSTRUMENT_RANGES`（按当前 `<Program>` 换算成主音相对音程区间），不是某个
`VOICE_RANGE` 常量（该名字在仓库中不存在）。平行五/八度在**候选级**屏蔽（采样前按
"当前声部若采出音程 X 会不会与另一声部形成平行"算），不再只是事后标记。

- **Rule 1 duration overflow**：remaining=$C-\max(pos,\text{cum}[v])$，禁 $d>$remaining；
- **Rule 2 note_on_if_full**：$pos+1>C\vee$remaining≤0 → 禁全部 Note_ON（空槽跳过）；
- **Rule 3 bar_if_not_full**：$\forall v:\text{cum}[v]\ge C-1$ 否则禁 Bar——**0 调用点**
  （框架分离后 Bar 由 A1 预插）；
- **ban_inactive_voices**：v∉voice_plan 禁；
- **乐理硬约束**（`_apply_theory_bans`，bar 边界、在 `clear()` 之后填）：
  `parallel_fifths` / `parallel_octaves` / `voice_crossing` / `extreme_leap`；
  候选级平行检查在采样前按当前步候选算；
- **音域硬约束**（`_apply_range_bans`，在 `merge_all()` 之前填）：按
  `GM_INSTRUMENT_RANGES` + 当前主音换算成 Note_ON 区间，填 `out_of_range`；
- **C→B 持久禁令**：绝对 MIDI→interval $\mathrm{clamp}(pitch-\text{tonic},-60,60)$，
  入 c_feedback_intervals；八度禁令 $\text{oct}=\lfloor(\text{tonic}+iv)/12\rfloor-1$
  越界→−inf。

> **注意**：`_apply_theory_bans` 在 `hard_bans.clear()` **之后**调用（fix27 修），
> `_apply_range_bans` 在 `hard_bans.merge_all()` **之前**调用；顺序错任何一个都会让
> 对应约束静默失效。

### 6.5 B2 决策调参

**一句话**：根据"现在在曲子的哪个位置、情绪该是什么"，调整采样参数——主要是温度
（大胆程度）。

**打个比方**：**情绪导演**——同一首曲子不同段落演法完全不同（呈示部克制清晰、发展部
放开折腾、高潮激烈、结尾收拢），B2 就是沿途喊话的导演：**温区退火**（每段内冷→热→冷）、
**终止区降温**、**乐句呼吸**、**发展策略**（原样重复还是变形展开、用哪个算子、变调多少）、
**情感偏置**（传八维目标映射成参数）。

**B2 的调参输出**：`on_bar_complete` 的 `adjustments` 已可产出（v0.4.2-fix18）：
B1 得分 <0.75 → 降温度、降复杂度；连续空小节 ≥2 → 升温；密度 >14 → 降温。
生成侧据此调 `gen_params`。`GenerationParams` 里 `temperature`、`complexity`
（fix30）与 `rest_penalty`（v0.4.4 接线，仅 start 状态）真正作用于 logits；
`key_bias_strength` / `max_polyphony` / `lock_*` / `prog_switch_*` 仍只写不读，
属待接线字段（§8.2）。`apply_dramatic_params` / `apply_affect_bias` 也只消费温度。

**温区退火** `apply_zone_temperature`：$a=\max(1,\lfloor0.15n\rfloor)$，$b=n-a$，
$s_{hot}=1.3+$innovation_budget（$n\le3$ 直接返回 base）：

$$
T=T_{base}\cdot\begin{cases}
0.8 & i<a\\
(0.8+s_{hot})/2 & i=a\\
s_{hot} & a<i<b-1\\
(s_{hot}+0.7)/2 & i=b-1\\
0.7 & i\ge b
\end{cases}
$$

叠加终止区 ΔT（PAC −0.2/IAC −0.1/PC −0.15）+ 乐句进度因子（<0.2→×0.9，>0.7→×0.85）。

**on_bar_complete**：`adjustments` 已可产出（见上）；`get_development_adjustments` 0 调用点。
**fatal**：b1_score<0.2 连续 3 bar→reharmonize；density<0.1 连续 4 bar→abort。
**innovation budget**：承认条件 rest≤0.4 ∧ (density>12∨<2) ∧ b1>0.3 ∧
used<budget·bars；surprise=KL(pc_bar‖pc_base)。

**DEVELOPMENT_STRATEGIES**：statement(None,0,.6)/restatement(None,7,.4)/
development(加权随机算子,randint(−5,7),.35)/climax(augmentation,0,.5)/
closing(fragment,0,.15)。v0.4.2-fix14 起按「段 × 段内阶段」规划（段首 statement、
段中 restatement/变形、段末 closing/climax），`action.transpose` 已实际用于移调。

**apply_motif_guidance**：boost=$g\cdot5.0$ 加 target[0]，邻域±1,±2 加 $g\cdot2.0$。
g 硬编码 0.5；`use_note_on_range` 仅启用邻域扩展，**非音域禁令**。

**ContourBias**：反向 **+0.20**、严格平行 **−0.15**、同向不等 **−0.05**；
平行五八度（cur,prev%12∈{(7,7),(0,0)}）**−1.0**；解决（prev∈{3,4,8,9}∧cur∈{0,5,7}）
**+0.15**（⚠️ `_resolution_bonus` 的 `+0.10` 半音解决分支与 `cur_perfect` 条件互斥，
不可达，属待修）。

**apply_dramatic_params**：$T=T_0(0.7+0.6t)$，density=3+12t，dissonance=0.05+0.5t 等。
generate 只消费 temperature。**apply_affect_bias** 8→13 映射；v0.4.2-fix13 起 12 个
非温度参数经 `chopinote_abc/affect_wiring.py::apply_affect_to_logits` 接到 logits
（只加偏置、不做硬禁、中性情感零影响），`use_affect_bias` 开关控制。

### 6.6 情感计算（AffectCalculator）

**一句话**：把一小节的音乐"翻译"成 8 个情感维度分数（明亮、紧张、稳定、能量、
温暖、深度、动感、收束感）。

**打个比方**：**给音乐测性格**——给每小节打 8 个分：**明亮度**（大三度多=明亮）、
**紧张度**（不协和音程多不多）、**稳定性**（调性明确不明确）、**能量**（音多不多）、
**温暖度**（低音区/三六度多不多）、**深度**（固定 0.5，需要段落级信息暂未实现）、
**动感**（级进 vs 大跳）、**收束感**（是不是终止式，PAC 0.95、HC 0.25）。

**怎么用**：可以指定一个目标情感（"我想要紧张一点"），然后反向映射成采样参数。
`temperature` 由调用方单独消费；其余 12 个参数经 `chopinote_abc/affect_wiring.py::
apply_affect_to_logits` 在 `use_affect_bias` 打开时作用于 logits（v0.4.2-fix13；
只加偏置、不做硬禁、中性情感零影响）。

8 维（n=音符数）：
- **brightness**=$0.6k_b+0.4\frac{M_3}{M_3+m_3}$（大三/小三度音对计数比）；
- **tension**=$\mathrm{clamp}(\frac{\sum D(|p|\%12)B(pos)d}{\sum d},0,1)$；
- **stability**=$0.5\frac{tf_0}{\max tf}+0.5(1-\min(1,\frac{\mathrm{MAD}(tf)}{0.3}))$；
- **energy**=$0.5\min(1,n/16)+0.3 r_{offbeat}+0.2 r_{dotted}$；
- **warmth**=$0.4 r_{p<0}+0.4 r_{36}+0.2(1-r_{27})$；
- **depth** bar 级恒 0.5；**motion**=$0.6 r_{step}+0.3(1-r_{leap})+0.1 r_{flip}$；
- **closure**={PAC:.95,IAC:.65,HC:.25,DC:.15,PC:.55}。

`_BEAT_WEIGHTS`={0:1,4:.6,8:1,12:.6}（⚠️ 仅覆盖前 16 的 4 拍位，grid 32 下 16-31 用
缺省 0.3）。段级聚合函数 0 调用点。

### 6.7 C 评价与进化

**一句话**：写完检查乐理、打分、提修改意见、写进日志给后续的 DPO 训练用。

**打个比方**：**批卷老师 + 错题本**。C 层干几件事：① **乐理审查**（音域超了、音符太密、
声部交叉、平行五八度、整小节休止，每项扣分）；② **往返验证（roundtrip）**（把 token 渲染
成乐谱再解析回来，**逐个音比对**小节号、拍位、音高、时值——这就是为什么 §2.6 之后要讨论
onset，早期只比音高和时值，音符全挤到同一拍也能"通过"）；③ **打分**（token 指标 + 乐理
正确性，0-1 分）；④ **提修改意见**（段落比例不对、缺终止式、某段太空……）；⑤ **写错题本
（reward_log）**（分数记进 JSONL，攒够可做 DPO）。

**一个重要的边界**：`evaluate_generation`（那个综合打分函数）**不在生成循环里**，
它是 CLI 或批量评估脚本调用的。生成循环内部用的是更轻量的 `_c_evaluate`。
不要混淆这两个。

**evaluate_generation**：intrinsic=$0.6\,\text{token\_mean}+0.4\,\text{theory}$，
theory=$\max(0,1-0.15n_{err}-0.05n_{warn})$；有 seed：
total=$0.3\,\text{intrinsic}+0.7\,\text{consistency}$，再
$+0.03\,\text{novelty}+0.02\,\text{diversity}$。⚠️ 由 CLI/batch_evaluate 调用，
**不在 generate 采样路径**。

**compare_tokens_to_xml**：键 (bar,pos,pitch,dur) multiset，
content_match=$\frac{|\mathcal M_{tok}\cap\mathcal M_{xml}|}{\max(|\mathcal M_{tok}|,|\mathcal M_{xml}|)}$；
ok=fidelity≥0.7 ∧ content_match≥0.7 ∧ mismatches≤2。

**C→B feedback**：沉默率>0.5→force_switch；交错>30%→octave_below=2；
roundtrip not ok ∧ fidelity<0.5→**fatal=reset_section**；全 part 沉默>80%→**abort**。

**novelty/diversity**：`compute_novelty_bonus` 固定 `legality_violation_rate=0.05`；
diversity 自 v0.4.2-fix19 起以 `seed_tokens` 为参照计算（无种子才退回 0.3）。
`write_reward_log` 在 CLI 与 `batch_evaluate` 两条路径都传了
`total_score=eval_report.total_score`（v0.4.2-fix26 起），只有 dict 形态的 report 在
`total_score==0.0` 时才回退到字段值。

### 6.8 接线状态矩阵

**一句话**：这一节是**"哪些零件真的装上了、哪些只是摆在货架上"的清单**。
读代码前必看，否则会误以为某个功能在跑。

**打个比方**：买了全套健身器材，但有些还没拆包装——这一节就是清点清单。

**三类状态**：

| 状态 | 含义 | 后果 |
|------|------|------|
| ✅ **始终接线** | 没有开关，每次生成都在跑 | 正常发挥作用 |
| 🟡 **开关控制** | 装了，但默认关闭，要显式打开 | 默认行为里不生效 |
| ❌ **0 调用点** | 代码写好了，但没有任何地方调用它 | **完全不起作用**（死代码） |

**CLI 已传 `gen_params`**：`chopinote_cli/main.py` 的两个 stage3 调用点都经
`_gen_params_from(params)` 构造并传入 `GenerationParams`（`_gp` / `_gp2`），其中 8 个
ABC 开关来自 `--theory-bans` / `--range-bans` / `--contour-bias` / `--motif-guidance` /
`--motif-transform` / `--dramatic-curve` / `--cadence-boost` / `--note-on-range`，
`--affect-bias`、`--complexity`、`--rest-penalty`、`--key-bias` 等一并透传。
默认 ABC 路径下这些开关不再被忽略（`abc_switches` 也已写入 `params`，此前只作形参接收）。

**GenerationParams**：`use_contour_bias` / `use_motif_guidance` / `use_note_on_range` /
`use_dramatic_curve` / `use_affect_bias` / `use_motif_transform` / `use_cadence_boost`
默认 **False**；`use_theory_bans` / `use_range_bans` / `enable_a3` / `enable_c_feedback`
默认 **True**；`ssf_template='weighted'`。

| 开关 | 模块 | 状态 |
|------|------|------|
| use_contour_bias | ContourBias | ✅ 接线 |
| use_motif_guidance | apply_motif_guidance | ✅（g 硬编码 0.5） |
| use_note_on_range | build_note_on_range | ✅（仅邻域） |
| use_dramatic_curve | build_dramatic_curve+apply_dramatic_params | ✅（form bug 已修） |
| use_affect_bias | AffectCalculator+apply_affect_bias+apply_affect_to_logits | ✅（温度 + 12 参数 logits 偏置） |
| use_motif_transform | select_development_action+MotifTransform | ✅（段 × 阶段，transpose 生效） |
| use_cadence_boost | cadence_ssf_boost | ✅ |
| use_theory_bans | B1 平行/交叉/跳进硬约束 | ✅ 默认开 |
| use_range_bans | B1 音域硬约束（GM_INSTRUMENT_RANGES） | ✅ 默认开 |
| ssf_template=binary | chord_func_to_ssf | ✅（仅旧兜底路径） |

**始终接线**（无开关）：plan_structure/harmony/phrases、build_framework、A3 baseline/
record_bar、B1 Rule1/2、温区退火、BFeedback fatal/innovation/adjustments、C 评价/feedback/
reward_log、`complexity` logits 偏置。

**0 调用点清单**（生产）：harmony_to_ssf、ban_bar_if_not_full、constraints 三 token 函数
（`check_*_tokens`，已被候选级实现取代）、AffectCalculator 段级聚合、parse_affective_intent、
get_development_adjustments、A2DB.find_similar/archive、A3DB.get_window/compare_to_baseline、
voice_count_to_plan 等。

> **v0.4.2 修复**：`use_dramatic_curve` 原引用不在 `_stage3_generate_once` 作用域的
> `form` → 启用即 NameError；已将 form 加入签名并由两处调用点传入。
> 段推进结构状态已移出 `enable_c_feedback` 门控（fix35），关掉 C 反馈不再冻结段推进。

---

## 7 消融试验框架

**一句话**：一套"关掉某个零件，看效果变差多少"的实验装置，用来搞清楚每部分到底有
没有用、有多大用。

**打个比方**：**拆机测试**。想知道车上某个零件有没有用？把它拆了开着试试。但拆完可能
开不了，且训练一次 1.21B 成本很高。所以设计了三档成本：**便宜的快速筛，贵的精确验证**。

| 档位 | 做什么 | 多久 | 用在哪 |
|------|--------|------|--------|
| `infer` | 不动模型，只改生成时的开关 | 几分钟 | ABC 层（改开关就行） |
| `proxy-s` | 训练一个 3.9M 的迷你模型 | 小时级 | 架构开关（必须重训） |
| `proxy-l` | 训练 19.5M 的中等模型 | 天级 | 复核筛出来的可疑项 |

**为什么要两档代理**：迷你模型里那些"提示卡"的参数量占比会被放大 44 倍
（1.49% vs 全量 0.034%），所以迷你模型上测出来的效果**方向可信、幅度不可信**。
先用便宜的把可疑的挑出来，再用贵一点的复核。

**为什么架构开关必须重训**：关掉一个模块，模型结构就变了，旧权重里对应的参数没地方放。
硬加载会**静默跳过**那些参数（不报错！），结果就是一半参数是随机初始化的，
测出来的东西毫无意义。这是个很隐蔽的坑，所以工具会直接拒绝这种组合。

---

## 8 实现状态与验证

### 8.0 这一章在干什么（先看这个）

**一句话**：诚实地告诉你**哪些验证过了、哪些没验证、哪些是已知的坏掉的地方、
哪些是打算以后做的**。

**打个比方**：**体检报告 + 病历史**。**如果你要基于这个项目继续做事情，先看这一章**——
能避免踩到已知的坑。三类内容：

- **§8.1 已验证**：真跑过、真通过了的东西；
- **§8.2 未验证与已知限制**：没检查过的、已知坏掉的（**最重要的一节**）；
- **§8.3 待实施方向**：想好了但还没动手的。

### 8.1 已验证

> **一句话**：真跑过、真通过了的东西。

> **打个比方**：体检报告里"各项正常"的部分。注意"正常"不等于"优秀"——
> 这里说的是**代码逻辑测过了**，不是**生成质量好**。

- **单元测试**：基线 `0f8044d` 上全量 `pytest tests/ -q` → **769 passed / 45 skipped**；
  v0.4.4 全局审查后 → **782 passed / 45 skipped**；v0.4.5 八声部线装配后 →
  **1217 passed / 45 skipped**（跳过项为 fp8 39 + smoke 3 + rope 2 + section_attention 1，靠
  skipif/pytest.skip）。bench 测试 13 个文件共 219 项；contracts 子集（contracts+defaults+
  bench 10 文件）合计 200 passed / 13 skipped；`test_v044_consistency.py` 12 项
  （裸环境 9 通过 / 3 因 torch 跳过）；`test_voice_line_assignment.py` 18 项；
  以最新全量结果为准。
- **变异检验**：拍号修复（qpp 改回旧公式 → 6 测试失败）、空槽修复（恢复凭空 Rest →
  2 测试失败）、form 作用域修复（form 移出签名 → AST 测试失败）、因果 SSF（移除
  token 序位判据 → 因果性测试失败）、B1 禁令顺序（移回 clear() 之前 → 源码断言失败）
  均经变异验证非空转。
- **CPU 微型模型**跑通 Stage3、KV cache、侧信道、MusicXML 导出。
- 词表 654、bar_capacity 14 拍号、参数量 1,210,931,790（1.2109B）、SSF 36 维、
  DurSat 33 桶经实际实例化/解析核算确认。
- `run_e2e_pipeline.py` 在 6 首真实钢琴曲上往返一致（319 小节 / 40323 token / 往返 100%）。
- 本文档由 5 个并行只读提取代理逐文件核对公式/常量后撰写；提取中发现的两处
  回归缺陷（position clamp、form 作用域）已修复并补回归测试。

### 8.2 未验证与已知限制

**一句话**：**这一节最重要**。它诚实列出"没检查过的"和"已经知道坏掉的"。

**打个比方**：这是**体检报告里的异常项**。看到这里不要慌，但也不能忽略。

**三条"没验证过"的**：

1. **1.21B 大模型从来没真正跑过完整训练和 GPU 推理**。
   所有验证都是在小模型和单元测试上做的。这意味着所有关于"生成质量"的说法
   都是设计意图，不是实测结果。
2. **词表改过两次（574→606、606→654），旧数据全部作废**。LMDB 里 160 万个文件的
   标注得重新跑，旧 checkpoint 也加载不了。v0.4.5 那次的 606→654 来自声部槽
   4→8（`<Voice>` 与 per-voice `<FigV>` 各扩一倍）。
3. **织体标注需要至少 4 小节才有效**。如果 seed 只有 1-2 小节，织体提示卡全是 0。

**当前仍成立的设计限制 / 未接线项**（其余问题与修复状态以 `known_issues_v0.4.0.md`
为单一事实源）：

| 问题 | 后果 |
|------|------|
| 129 个 `<Program N_M>` token 从未被 converter 发出 | 占词表 21.3%，仍在 `framework_token_ids` 里参与降权；**采样器已禁止采样它们**（W4.14）；删除需重标注 + 重训 |
| 框架 token 在长曲目下撑爆 4096 上下文 | 4/4 每 bar ≈91 token，48 小节 4260 > 4096；KV 截尾后全前缀侧信道与缓存不同步 |
| 声部音高追踪器**不接收框架的 Position token**（框架 Voice 已 feed，Position 不 feed） | 生成区 tracker 的 position 停留在 seed 末状态，影响对位偏置/情感计算 |
| ~~`GenerationParams` 的 `key_bias_strength` / `max_polyphony` / `lock_*` / `prog_switch_*` 只写不读~~ | **已修（W4.2）**：7 个参数全部接入 stage3 小节体采样器 |
| `tighten_recap` 写入的 `section.temperature_zone` 从未被读取 | `apply_zone_temperature` 用硬编码系数 |
| ContourBias `+0.10` 半音解决分支不可达 | `semitone_res` 与 `cur_perfect` 检查同一量，互斥 |
| ~~`annotate_sections_v2` 的 section type 是 `(s%22) or 14` 循环占位符~~ | **已修（W2.1）**：改用 `infer_section_types` 从小节特征推断语义段落类型 |
| `classify_complexity` 仍读 `.tokens` 文件而非 LMDB | 与现行 LMDB 数据不直接匹配 |
| `parser._measure_duration_ticks` 引用循环残留对象；onset/duration 两次 beat_unit 抵消 | 最终恒为 quarterLength，注释 6/8→0.75 实为 0.5 |
| PDMX position 无拍号容量钳位（`converter.py::PDMXToREMI`） | 长拍号 PDMX 小节后半段可能被钳到 G−1 |
| `sec↔ssf` 循环依赖 | sections_v2 覆写 sec 后需重跑 ssf 才对齐 |
| `harmony_to_ssf` / `ban_bar_if_not_full` / `get_development_adjustments` 等 0 调用点 | 死代码（见 §6.8 清单） |
| `eval_seeds.txt` 中的绝对路径已修复，但推理仍依赖本地 seed 文件 | 仅影响评估便利性 |

**已修复的关键缺陷**（v0.4.2-fix1~fix43，详见 ROADMAP）：
- 段落标注 token ID 陈旧、复杂度分级 grid-16 建表（fix20）；
- 段推进被 `enable_c_feedback` 门控冻结（fix35）；
- 动机变形 `bar_in_section=0` 固定为 inversion、transpose 被忽略（fix14）；
- `on_bar_complete` 的 adjustments 恒空（fix18）；
- diversity 恒 0.3（fix19）、reward_log total_score 恒 0（fix26）；
- B1 音域/平行硬禁令未接线、禁令被 `clear()` 清空、音域禁令 1 token 延迟（fix17/26/27）；
- 推理侧 SSF 恒为均匀分布、跳进禁令跨声部污染、`compute_ssf_from_tokens` 转调未归一化（fix34）；
- position clamp(0,15) 破坏长拍号 samepos（fix3）；
- `use_dramatic_curve` 启用即 NameError（fix3）；
- SSF 训练目标塌缩为 5 个 func 模板（fix9~fix11）。

### 8.3 待实施方向

**一句话**：想好了但还没动手的一件事（另一件——拍号截断——已在 v0.4.2-fix2 修完，
决策记录见 ROADMAP）。

**Voice 槽让模型自己决定（方向 A）**

**打个比方**：现在是"老师提前在每个空位画好格子说这里可能填"，结果画了太多格子
（每小节 64 个，实际只用十几个）。更好的做法是**让学生自己决定哪里需要新格子**。

难点在于：老师提前画格子是因为"不知道学生会写多长"，而学生自己画格子需要模型
学会"什么时候该换声部"——它训练时其实学过（Voice 不在屏蔽列表里），只是生成时
被框架接管了。

**为什么不能只改 A1**：A1 再聪明也猜不到模型下一秒要写什么。如果 A1 说"这里女高音
该发声"，模型偏不发声，那个标记还是空的。所以必须把决定权交回模型。

**现状与量化**：当前 A1 给每 position 每声部预插 Voice 标记（59/小节），训练侧仅
7.8/小节（7.6×），空槽连续标记是分布外形态。层次 1（空槽不补 Rest，v0.4.2-fix1）
已修正确性，方向 A 解决分布对齐；详见 ROADMAP 的「Voice 槽由模型自主生成（方向 A）」。

**拍号截断的教训（已修，留档）**：长拍号（6/4、4/2、12/8）的小节后半段曾被丢掉，
根因是公式把"格子宽度"和"格子数量"绑死（隐含"每小节都是 4 拍"）。修法是拆开：
格子宽度固定为十六分音符（qpp=0.25），格子数量按拍号算（`bar_capacity`），
`grid_size` 只管词表上界。教训：**看到"截断"问题，先检查是不是有隐含的容量假设**。

---

## 附录 A 符号表

**用途**：读正文时遇到不认识的符号，来这里查。**不需要通读**。

| 符号 | 含义 | 典型值/形状 |
|------|------|-----------|
| $V$ | 词表大小 | 654 |
| $d$ | 隐藏维度 `d_model` | 2048 |
| $L$ | Transformer 层数 | 24 |
| $H$ | 注意力头数 | 32 |
| $d_h$ | 每头维度 $d/H$ | 64 |
| $d_{ff}$ | 前馈中间维度 | 8192 |
| $T$ | 序列长度 / `max_seq_len` | 4096 |
| $G$ | `grid_size`，Position/Duration 词表上界 | 32 |
| $q$ | `quarter_per_position`，每 position 的 quarter 数 | 0.25（固定） |
| $B(\text{sig})$ | 拍号 sig 的小节容量 `bar_capacity` | $4/4\to16,\ 6/4\to24,\ 4/2\to32$ |
| $\mathbf{x}$ | token id 序列 | $(T,)$ |
| $\mathbf{h}^{(\ell)}$ | 第 $\ell$ 层隐藏态 | $(B, T, d)$ |
| $\mathbf{f}_{\text{ssf}}$ | SSF 场向量 | $(12,)$ |
| $\tau$ | 采样温度 | 默认 1.0 |
| $k$ | top-k 截断 | 默认 20 |
| $\alpha,\beta,\gamma,\delta$ | 段落注意力四标量 | 可学习 |
| $w_{\text{same}}, w_{\text{samepos}}$ | 声部注意力两标量 | 可学习 |
| $\lambda_{\bullet}$ | 各 loss 项权重 | 见附录 B |
| $\beta_{\text{DPO}}$ | DPO 温度 | 0.1 |
| $r$ | LoRA rank | 8 |
| $\mathcal{C}$ | 侧信道条件集合 | §3.1 |
| $\mathcal{F}$ | B1 硬约束可行域 | §6.4 |

## 附录 B 超参数全表

**用途**：想知道"系统默认用什么参数"时来查。**不需要通读**。

**先看几个关键参数**（如果只看 5 个）：

| 参数 | 值 | 意味着什么 |
|------|-----|-----------|
| `vocab_size` | 654 | 模型认得 654 个"词" |
| `d_model` | 2048 | 每层内部向量的宽度 |
| `n_layers` | 24 | 叠了 24 层 |
| `max_seq_len` | 4096 | 一次最多处理 4096 个词（约 11 小节） |
| `lr` | 1.5e-4 | 学习步伐，很保守 |

**ModelConfig**（`config.py`）：

| 参数 | 默认 | 参数 | 默认 |
|------|------|------|------|
| vocab_size | 654 | d_model | 2048 |
| n_layers | 24 | n_heads | 32（$d_h$=64） |
| d_ff | 8192 | max_seq_len | 4096 |
| dropout | 0.15 | rope_theta | 10000 |
| gradient_checkpointing | True | behavior_version | 1 |
| max_measures | 256 | max_sections | 64 |
| n_section_types | 22 | max_measures_in_section | 32 |
| ssf_dim | 36 | n_voice_ids | 9 |
| n_fig_types | 12 | n_cadence_types | 6 |
| n_func_types | 5 | dur_sat_buckets | 33 |
| sec_bias α/β/γ/δ | 0.5/0.15/0.05/0.2 | sec_bias_param_max | 2.0 |
| sec_bias_decay_len | 16 | voice_same/samepos | 0.3/0.1 |
| attn_logit_cap | 0.0（禁用） | num_mtp_heads | 0 |
| sec_loss_weight | 0.03 | ssf_loss_weight | 0.1（tonic 1.0/local 0.5） |

19 个 `use_*` flag：多数默认 True；`use_circular_ssf_loss` / `use_cadence_contrastive` /
`use_harmony_color` 默认 False（后两者为 opt-in 预留）。

**TrainingConfig**：

| 参数 | 默认 | 参数 | 默认 |
|------|------|------|------|
| lr | 1.5e-4 | warmup_steps | 4000 |
| total_steps | 100000 | batch_size | 8 |
| grad_accum_steps | 2 | frame_weight | 0.1 |
| position_token_loss_weight | 2.0 | repetition_penalty | 1.2 |
| max_notes_per_position | 8 | z_loss_weight | 1e-4 |
| aux_head_lr_mult | 0.5 | attn_bias_lr_mult | 0.1 |
| ema_beta | 0.999 | use_fp8 | True（脚本覆盖 False） |
| fp8_warmup_steps | 500（脚本 100） | use_sequence_packing | False |
| voice_weighted_loss | True（外×1.5） | dropout 阶梯 | {0:.15,47000:.10,80000:.08} |
| dpo_beta | 0.1 | dpo_lora_rank | 8 |
| eval_interval_steps | 5000 | save_steps | 1000 |

**课程**：Phase1 250000 步/lr 2e-4/warmup 5000；Phase2 100000 步/lr 1e-4/warmup 2000。

## 附录 C 代码溯源索引

**用途**：想直接看代码时，从这张表找到入口文件。**按模块组织，不是调用顺序**。

| 模块 | 主文件 | 关键入口 |
|------|--------|---------|
| 词表/量化 | `chopinote_dataset/tokenizer.py` | `REMITokenizer`, `bar_capacity` |
| 转换 | `chopinote_dataset/converter.py` | `MusicXMLToREMI`, `_split_to_four_voices` |
| 渲染 | `chopinote_dataset/renderer.py` | `REMIToMusicXML` |
| SSF 标注 | `scripts/generate_ssf.py` | `compute_ssf_from_tokens` |
| 功能标注 | `scripts/annotate_function.py` | `annotate_from_ssf` |
| 织体标注 | `scripts/generate_fig.py` | `classify_tokens` |
| 终止式标注 | `scripts/annotate_cadence.py` | `detect_cadences` |
| 模型 | `chopinote_model/model.py` | `MusicTransformer` |
| 配置 | `chopinote_model/config.py` | `ModelConfig`, `TrainingConfig` |
| 训练 | `chopinote_model/train.py` | `Trainer` |
| 数据集 | `chopinote_model/dataset.py` | `TokenDataset`, `collate_fn` |
| 生成 | `chopinote_model/generate.py` | `stage3_iterative_generate` |
| A1/A2/A3 | `chopinote_abc/database.py`, `planner.py`, `motif.py` | `A1DB/A2DB/A3DB` |
| B1/B2 | `chopinote_abc/decision.py` | `BHardBans`, `BFeedback` |
| 情感 | `chopinote_abc/affect.py` | `AffectCalculator` |
| C 评价 | `chopinote_abc/scoring.py` | `evaluate_generation`, `compare_tokens_to_xml` |
| DPO | `scripts/train/dpo_train.py` | `compute_log_probs`, LoRA |
| 消融 | `experiments/tools/` | `run.py`, `summarize.py` |



## 附录 D 和声色彩空间（预留接口，未实现）

**状态**：结构性预留已完成，**数据生产端与训练接线均未实现**。
默认 `harmony_color_dim = 0` → 不创建任何模块、参数量为 0、旧 checkpoint 完全兼容。

### 设计定位

三层和声表示，自下而上：

| 层 | 名称 | 职责 | 状态 |
|----|------|------|------|
| 1 | **SSF 滑动半音阶场** | 最基础的调性观测，控制和声进行 | 已改为因果累积 36 维（§2.4） |
| 2 | **func 功能标签** | 规划层（T/SD/D/SDom） | 已接线 |
| 3 | **和声色彩空间** | 和弦自身的色彩坐标 + 动态进行 | **仅预留** |

SSF 是最底层的地基，不承载全部和声语义；色彩空间是叠在其上的更高层表示。

### 理论来源

参考 `colorharmony.cn`（B站「色彩和声工作室」）的框架，其站点元描述称：

> 把每个和弦抽象为**三维色彩空间中的坐标点**，用「**张力**」与「**温度**」
> 分析静态与动态和声色彩。

该站数据结构中出现的和弦字段（**仅记录观察到的事实，公式未确认**）：

```
consonance    协和度
direction     和弦方向（单位 _rad，弧度）
temperature   静态温度
staticTension 静态张力
lowerPole     下极点音
upperPole     上极点音
tensionGrade  张力等级
tempGrade     温度等级
```

**未确认的推断**：`direction` 单位为弧度，暗示温度可能作半径、方向作极角、张力作高度，
即柱坐标 $(r,\theta,z)$。**这只是从字段名推测，未经证实**——实现前必须先确认轴定义。

### 预留的接口形状

```python
# config.py
use_harmony_color: bool = False        # 总开关
harmony_color_dim: int = 0             # 0=未启用；预计 3
harmony_color_loss_weight: float = 0.1 # 未来辅助 loss 权重

# model.py —— dim>0 且开关打开时才创建
self.harmony_color_proj = nn.Linear(harmony_color_dim, d_model, bias=False)

# forward(..., harmony_color: Optional[Tensor] = None)
x = x + self.harmony_color_proj(harmony_color[:, -T:])
```

**未来启用只需三步**：
1. 把 `harmony_color_dim` 设为目标维数（预计 3）
2. 在 `dataset.py` 补一路 per-token 浮点向量（数据生产端）
3. `forward` 传入 `harmony_color` —— **模型结构无需再改**

### 与 SSF 的区别（为什么不是冗余）

| | SSF | 和声色彩空间 |
|---|---|---|
| 粒度 | 帧（十六分音符） | 和弦事件 |
| 内容 | 在响音符的 36 维三粒度音级分布 | 和弦的三维色彩坐标 |
| 来源 | 从 token 流统计 | 从和弦结构映射 |
| 变化方式 | 逐帧累积滑动 | 和弦切换时跳变 |
| 作用 | 告诉模型"现在偏到哪儿了" | 告诉模型"这个和弦是什么色彩" |

### 契约测试

`tests/test_defaults_contract.py` 锁定两个不变量：
1. 默认配置下**不存在** `harmony_color_proj`，参数量增量为 0
2. 启用后参数量恰好增加 `dim × d_model`，且传/不传输入都不会崩

## 参考文献

1. **REMI**（符号音乐表示）：Hsiao et al., *Compound Word Transformer: Learning to Compose Full-Song Music over Dynamic Directed Hypergraphs*, AAAI 2021.（REMI 表示的后续发展；本系统词表为其变体）
2. **RoPE**：Su et al., *RoFormer: Enhanced Transformer with Rotary Position Embedding*, 2021, arXiv:2104.09864.
3. **Transformer / 注意力**：Vaswani et al., *Attention Is All You Need*, NeurIPS 2017.
4. **DPO**：Rafailov et al., *Direct Preference Optimization: Your Language Model is Secretly a Reward Model*, NeurIPS 2023, arXiv:2305.18290.
5. **LoRA**：Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models*, ICLR 2022, arXiv:2106.09685.
6. **AdamW**：Loshchilov & Hutter, *Decoupled Weight Decay Regularization*, ICLR 2019, arXiv:1711.05101.
7. **Z-loss / PaLM**：Chowdhery et al., *PaLM: Scaling Language Modeling with Pathways*, 2022, arXiv:2204.02311.（logit 正则）
8. **FlashAttention**：Dao et al., *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness*, NeurIPS 2022.
9. **QK-Norm**：Henry et al., *Query-Key Normalization for Transformers*, Findings of EMNLP 2020.
10. **EMA**：Polyak & Juditsky, *Acceleration of Stochastic Approximation by Averaging*, SIAM J. Control Optim. 1992.
11. **MusicXML**：Recordare LLC, *MusicXML Specification*.
12. **music21**：Cuthbert & Ariza, *music21: A Toolkit for Computer-Aided Musical Research*, 2010.

> 注：本系统为独立实现，上述文献仅标示所用方法的学术来源；具体公式以代码为准（附录 C）。

## 附录 E SSF 变化率 Δ 的特征验证（无模型分析）

**结论先行**：`ΔSSF` 确实携带独立信息，**但定义必须选对**——相邻帧差分
（最自然的选择）实测 **72.5% 的帧恒为零**，不可用。推荐用**一拍前**差分。

### 为什么做这个分析

GPT 建议引入「和声运动轨迹」：不只给静态和声状态，还要给变化率。落到本项目就是
SSF 的逐帧差分 $\Delta\text{SSF}[t] = \text{SSF}[t] - \text{SSF}[t-\text{lag}]$。
在把它喂给模型之前，必须回答一个**不需要训练**就能回答的问题：Δ 到底有没有独立信息？
还是会退化成 SSF 的冗余副本、或几乎恒为零？这决定「值不值得增加输入维度」。
分析脚本：`scripts/analyze_ssf_delta.py`。

### 数据来源与规模（重要限制）

| 序列 | 长度 | 说明 |
|------|------|------|
| `lucy_seed_C_major_4bar` | 282 token | 真实 MusicXML 转换 |
| `lucy_seed_Gb_major_4bar` | 274 token | 真实 MusicXML 转换 |
| `synthetic_3colors` | 380 token | 合成的三种和声色彩（明亮/阴影/紧张）|
| **合计** | **936 token** | **样本量很小** |

合成序列的和声变化过于规律（每拍整换和弦），真实音乐不会这么整齐。
**结论只能作为方向性参考**，重标注后应用真实语料复验。

### 核心发现：lag 的选择决定成败

| Δ 定义 | 全零行 | 非零元素 | 平均 \|Δ\| | 与 SSF 相关 |
|--------|-------|---------|-----------|------------|
| 相邻帧 `t-1` | **72.5%** | 11.5% | 0.0089 | +0.173 |
| 半拍前 `t-2` | 45.0% | 23.0% | 0.0178 | +0.245 |
| **一拍前 `t-4`** | **12.5%** | 35.6% | 0.0316 | **+0.342** |
| 两拍前 `t-8` | 4.4% | 39.9% | 0.0456 | +0.424 |
| 一小节前 `t-16` | 6.7% | 37.5% | 0.0494 | +0.421 |

**为什么 `t-1` 不行**：SSF 是**累积分布**，相邻帧只在「有新音加入」时才变化，其余时间
Δ 恒为零——大部分时间在告诉模型「没变化」，信息密度极低。**为什么 `t-4` 最好**：
① 全零行从 72.5% 降到 12.5%；② 与 SSF 相关仍只有 0.342（`t-8`/`t-16` 涨到 0.42 开始
冗余）；③ 一拍是音乐上有意义的单位（「和这一拍相比，和声重心移动了多少」）。

### 逐粒度的 Δ 幅度（lag=4）

| 粒度 | 平均 \|Δ\| | 解读 |
|------|-----------|------|
| Tonic | 0.0060 | 平静（累积窗口长，变化慢）|
| Local | 0.0239 | 中等 |
| **Beat** | **0.0687** | **最剧烈**（窗口短，最敏感），约为 Tonic 的 11 倍 |

**含义**：若接入 Δ，信息主要来自 Beat 和 Local。Tonic 的 Δ 贡献很小，
可以省略以控制维度增长。

### 如果将来要接入，建议的形态

```python
ΔSSF[t] = SSF[t] - SSF[t-4]          # 一拍前
```

维度选择（三选一）：

| 方案 | 维度 | 说明 |
|------|------|------|
| 全接 | 36 + 36 = 72 | 简单但 Tonic 部分近乎无效 |
| **只接 Local+Beat** | 36 + 24 = **60** | **推荐**：去掉贡献最小的 Tonic Δ |
| 只接幅度标量 | 36 + 3 = 39 | 每粒度一个 L1 幅度，丢失方向信息 |

### 边界：这个分析不能回答什么

| 能回答 | 不能回答 |
|--------|---------|
| Δ 是否有信息量 | **接入后对生成质量有没有帮助** |
| Δ 是否与 SSF 冗余 | 模型能否学会利用这个特征 |
| 哪种 lag 信息密度更高 | 增加 24 维带来的过拟合风险 |

**后半部分必须有训练好的模型才能验证**——这也是为什么本阶段只做分析、不实现接入。
复现：`PYTHONPATH=. python3 scripts/analyze_ssf_delta.py`（输出五项：冗余性、稀疏性、
三粒度区分度、结构敏感性、lag 扫描）。

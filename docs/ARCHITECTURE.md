# Chopinote-AI 系统架构说明书

> **版本**：v0.4.2（基线提交 `fedee43`，分支 `chopinote/connection-test`）
> **日期**：2026-12-14
> **性质**：技术架构论文式说明书。所有公式与常量均从当前代码提取，附 `文件:行号` 溯源。
> **语言**：主体中文，术语保留英文。

---

## 摘要

Chopinote-AI 是一个面向古典钢琴音乐续写的符号音乐生成系统。给定数小节 MusicXML
种子，系统生成曲式完整、和声合理、声部清晰的续写，输出标准 MusicXML。其核心是
一个 1.21B 参数的 decoder-only Transformer，但区别于纯序列预测路线，系统将音乐
理论作为**一等架构先验**显式嵌入：以 12 维主音锚定半音场（SSF）替代离散调性/和弦
token，以四声部时间切片建模 SATB 织体，以段落感知注意力偏置编码曲式结构，并以一个
六层 ABC 认知引擎（感知 A → 生成 → 决策 B → 评价进化 C）在推理时施加硬约束、动态
调参与质量反馈。训练采用多任务损失（next-token + 段落/主音预测 + SSF 重建 + Z-loss）、
两阶段课程与 DPO 偏好优化。本文档以论文式结构逐模块给出数学原理、参与运算的张量
与精确常量，全部公式从当前代码（v0.4.2，提交 `fedee43`）提取并附行号溯源。

**关键词**：符号音乐生成；Decoder-only Transformer；REMI 表示；滑动音阶场（SSF）；认知约束引擎；课程训练；直接偏好优化

---

## 1 引言

### 1.1 问题定义

> **一句话**：给它一个开头，让它把曲子写完，而且写完得像个样子。

> **打个比方**：这就像给作曲系学生四个小节的开头，说"你接着写"。
> 写得像不像、结构完不完整、有没有犯乐理错误——这就是我们要解决的问题。
> 下面这段是同一个意思的数学写法，写给需要严格定义的人看。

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
| 调性/和声连续性 | SSF 12 维主音锚定场（§2.4, §3.1） | 离散 Key/Chord token 的组合爆炸 |
| 多声部织体 | 四声部时间切片 + voice bias（§2.3, §3.5） | 从单轨序列隐式分离声部 |
| 曲式结构 | 段落感知注意力 α/β/γ/δ（§3.4） | 长程结构依赖 |
| 理论合法性 | ABC 引擎 B1 硬约束 + C 反馈（§6） | 靠 loss 惩罚隐式规避非法输出 |

这一立场的代价是工程复杂度与训练/推理一致性维护成本（本文档 §8 详述已修复与遗留
的一致性缺陷）；收益是可控性、可解释性与小数据下的理论正确性。

### 1.3 系统总览

全链路分五个阶段，数据流如下：

```
MusicXML/MIDI/PDMX
   │  converter（量化 + 主音锚定 + 四声部拆分）
   ▼
REMI token 序列（606 词表）
   │  标注管线（SSF → Func → Cadence → Section；Fig 独立）
   ▼
LMDB（v5:<file_id>:<dtype>，8 种数据）
   │  TokenDataset（侧信道构造）
   ▼
MusicTransformer（1.21B，多任务训练 / DPO）
   │  Stage3 推理：A1 框架预插 → 内容槽采样 → B1/B2 约束调参 → C 审查反馈
   ▼
MusicXML（renderer，双谱表）
```

ABC 引擎在推理时环绕 Transformer：A 层（A1 框架记忆 / A2 动机 / A3 统计）感知种子
并预规划；B 层（B1 硬约束 / B2 调参）在解码每一步介入；C 层（评价 / DPO）在段落与
全曲尺度反馈。Transformer 是生成引擎而非系统全部（§6 详述）。

### 1.4 贡献与局限

**贡献**：
1. 三粒度 SSF 连续调性表示，统一替代离散调性/和弦 token；
2. 手感知四声部拆分与 attention 级声部偏置；
3. 段落感知注意力的四标量偏置及其梯度检查点内重建（显存优化）；
4. 六层 ABC 认知闭环，将乐理约束从 loss 层提升到解码层；
5. 框架-内容分离的推理范式，确定性结构 token 不占用模型概率质量。

**局限**（详见 §8）：
- 正式 1.21B 训练与 GPU 推理尚未验收，当前验证基于 CPU 微型模型与单元测试；
- v0.4.2 词表变更（574→606）使旧语料与 checkpoint 失效，需重标注；
- 空 Voice 槽标记与训练分布仍不一致（方向 A 待实施）；
- beat 级功能场为 bar 级降级实现。

### 1.5 怎么读这份文档

> **先读大白话，公式当字典用。**
>
> 每一节开头都有一段 **「一句话」＋「打个比方」**，用日常语言讲清这个模块到底在干什么、
> 为什么需要它。之后才是公式、常量和行号——那是给核对用的，**不需要通读**。
>
> 如果你只想搞懂系统怎么工作，按这个顺序看大白话即可：
>
> | 想知道 | 看哪节 |
> |--------|--------|
> | 乐谱怎么变成模型能吃的数字 | §2.0、§2.1、§2.3 |
> | 模型怎么"懂"调性和声部 | §2.4、§3.0、§3.4、§3.5 |
> | 模型怎么被训练出来 | §4.0 |
> | 怎么从一个开头续出整首曲子 | §5.0、§5.1、§5.2 |
> | ABC 引擎六层各自管什么 | §6.0 |
> | 哪些东西其实没接上 | §8.2 |
>
> 全书用一个比喻贯穿：**把模型当成一位作曲学生，ABC 引擎是他的助教和乐理老师，
> 侧信道是他读谱时手边的参考资料。**

### 1.6 全书用的那个比喻

读后面任何一节，都可以套这个框架：

```
乐谱（MusicXML）
  ↓ 翻译（converter）——把音符翻译成模型认得的"单词"
单词序列（token）
  ↓ 上课（训练）——给它海量乐谱，让它学会"下一个词该是什么"
作曲学生（Transformer）
  ↓ 写作（推理）——给它一个开头，它一个词一个词往下写
助教团（ABC 引擎）——写作全程在旁边盯着
  ├─ A 层：先读开头，规划整首曲子大概怎么写（类似列提纲）
  ├─ B 层：每写一个音就在耳边提醒"这个音不准/这里该激动了"
  └─ C 层：写完一段回头批改，把问题反馈回去重写
  ↓ 誊清（renderer）——把"单词"誊回乐谱
成品 MusicXML
```

**侧信道（side channel）**就是这位学生手边的参考资料：调性图谱、和声标注、段落结构、
织体类型……它们不是他要写的词，而是帮助他写对的提示卡，贴在桌角随时能瞄一眼。

---

## 2 符号表示与数据管线

### 2.0 这一章在干什么（先看这个）

**一句话**：把五线谱翻译成一串模型认得的"单词"，并且顺手给每个词贴上一堆小标签
（什么调、哪个声部、什么织体……），供模型读谱时参考。

**打个比方**：模型不识字谱，只认数字。所以要先把谱子"念"出来，就像把一段音乐念成
一段带注释的口述："第一小节开始，C 大调，这是右手高音声部，位置在第 0 个十六分格，
弹一个比主音高 4 个半音的音，力度 mf，持续 4 个十六分格……"——模型就学这些句子。

**为什么要有"主音相对音程"这个设计**：同一个音，在 C 大调里是 G、在 G 大调里是 D。
如果我们直接把音名喂给模型，它得自己学会"这两个其实是同一个东西"。改成
"相对主音高几个半音"之后，无论什么调，主音都是 0、属音都是 7——**调性关系直接变成
数字关系**，模型不用再去悟。

**为什么有 sidecar 标注**：光有音符序列，模型不知道"这一小节是属和弦"、"这里是终止式"。
所以我们另外算了一份标注（SSF/功能/织体/终止式/段落），训练和推理时作为"提示卡"
喂给模型——**它们不占用要预测的词，只贴在旁边**（见 §3.1 的注入方式）。

下面是各个子模块的具体做法。

---

### 2.1 REMI 词表

**一句话**：定义模型"认识哪些词"，一共 606 个。

**打个比方**：像是给模型编一本小词典。词分几大类——

- **结构词**：`<Bar>`（小节线）、`<Position n>`（拍点）、`<Tonic C>`（调性）……
  这些是"标点符号"，告诉模型现在到哪了；
- **内容词**：`<Note_ON 4>`（音符）、`<Velocity 4>`（力度）、`<Duration 4>`（时值）……
  这些是真正被"写"出来的东西；
- **装饰词**：`<Artic staccato>`（跳音）、`<Pedal start>`（踏板）……
  各类表情记号。

**关键理解**：模型**只负责写内容词**。结构词由 ABC 引擎的 A1 提前排好版直接插进去
（见 §5.1），模型不需要浪费脑力去猜"这里该不该有小节线"。

词表由 `REMITokenizer(grid_size=32, velocity_levels=8)` 顺序构建，实测 $V=606$
（`tokenizer.py:244-454`）。完整分类与 ID 区间：

| 类别 | 数量 | ID 区间 | 形式 / 语义 |
|------|------|---------|-----------|
| Special | 4 | 0–3 | `<PAD> <BOS> <EOS> <MASK>` |
| Bar | 1 | 4 | `<Bar>` 小节边界 |
| Position | 32 | 5–36 | `<Position 0..31>` 固定十六分格位 |
| Program | 172 | 37–208 | 43 乐器 × 4 subtrack |
| Voice | 4 | 209–212 | `<Voice 0..3>` SATB |
| Note_ON | 121 | 213–333 | `<Note_ON i>`，$i\in[-60,+60]$ 主音相对半音 |
| Velocity | 8 | 334–341 | `<Velocity 0..7>` |
| Duration | 32 | 342–373 | `<Duration 1..32>` 十六分格数 |
| Clef | 9 | 374–382 | treble/bass/alto/… |
| Dynamic | 19 | 383–401 | pppp…ffff + sfz 等 |
| Hairpin | 2 | 402–403 | cresc/dim |
| Artic | 6 | 404–409 | staccato/accent/… |
| Ornament | 4 | 410–413 | trill/mordent/turn/tremolo |
| Pedal | 2 | 414–415 | start/end |
| Slur | 2 | 416–417 | start/end |
| Repeat | 4 | 418–421 | start/end/volta_1/volta_2 |
| Jump | 5 | 422–426 | da_capo/dal_segno/… |
| Tempo | 22 | 427–448 | `<Tempo b>`，$b\in\{30,40,\dots,240\}$ |
| Tuplet | 21 | 449–469 | 20 比率 + `<TupletEnd>` |
| TimeSig | 14 | 470–483 | 2/4…7/8 |
| Rest | 1 | 484 | `<Rest>` |
| GraceNote | 3 | 485–487 | acciaccatura/appoggiatura/grace |
| Tonic | 12 | 488–499 | `<Tonic X>` 12 主音 |
| Beat | 16 | 500–515 | `<Beat 1..16>` |
| Octave | 5 | 516–520 | 8va/8vb/15ma/15mb/end |
| Arpeggio | 1 | 521 | `<Arpeggio>` |
| Bass | 12 | 522–533 | `<Bass pc>` 低音 pitch class |
| Section | 21 | 534–554 | 13 命名 + '0'..'7' |
| SecSum | 1 | 555 | `<SecSum>` |
| FigV | 44 | 556–599 | `<FigV{v} {type}>` 4 声部 × 11 类 |
| Cadence | 6 | 600–605 | `<Cad X>`，X∈{none,PAC,IAC,HC,DC,PC} |

**grid_size 语义（v0.4.2 关键变更）**：一个 position 恒为 $q=0.25$ quarter（十六分
音符），`grid_size` 只界定 Position/Duration 词表上界，**不再是小节容量**。小节容量
由拍号决定（`tokenizer.py:167-180`）：

$$
B(n/d) = \max\!\big(1,\ \min(G,\ \mathrm{round}(16n/d))\big)
$$

实测：4/4→16，3/4→12，6/4→24，4/2→32，12/8→24，9/8→18，7/8→14；不可解析→16。
旧公式 $q=4/G$ 隐含"一小节=4 quarter"，使长拍号无论 $G$ 多大都截断（详见 §8.3）。

**规范化**：降号主音→升号（`_FLAT_TO_SHARP`）；罕见 Program→43 保留乐器；非标力度→
19 标准记号（未知→mf）；未知 token→MASK 并告警（`tokenizer.py:480-512`）。

### 2.2 量化与主音锚定

**一句话**：把乐谱里"第 3.37 拍"这种连续时间，对齐到最近的十六分格；把音高记成
"比主音高几个半音"。

**打个比方**：这是在给音乐**打格子**。

想象一小节被切成 32 个小格子（就像把一秒钟切成 32 帧动画）。真实演奏里的音符位置是
连续的，但模型只认格子，所以要四舍五入到最近的格子——**这叫量化**。格子的宽度是固定
的十六分音符，跟拍号无关（这就是 v0.4.2 修掉的那个坑，见下面说明）。

音高也一样：不记"这是 G4"，记"这比主音高 7 个半音"。这样换任何调，同一功能和弦的
数字都一样。

**关于格子数的一个容易搞混的点**：`grid_size=32` 说的是"格子最多有 32 个"，
**不是**"一小节一定有 32 格"。4/4 拍的小节只有 16 个十六分格，用掉前 16 格就够了；
6/4 需要 24 格；4/2 需要 32 格。一小节到底用几格，由拍号算（`bar_capacity`）。
**这个区分很关键**——早期版本把它俩当成一回事，导致长拍号的小节后半段被直接丢掉。

三路径（MusicXML/MIDI/PDMX）共享 `_BaseREMI`，$q=0.25$ 固定（`converter.py:51`）。

**offset→position**：小节容量 $P_m=\max(1,\lfloor \text{measure\_dur}/q\rfloor)$，

$$
pos = \min\!\big(G-1,\ \min(P_m-1,\ \mathrm{round}(\text{offset}/q))\big)
$$

（`converter.py:489-491,561-572`；`_assemble_events` 再钳 $\max(0,\min(pos,31))$，234）。

**duration→grid**：$dur=\max(1,\min(G,\mathrm{round}(qL/q)))$（610-611）；grace 固定 1。

**velocity 128→8 级**：$level=\min(7,\lfloor v/16\rfloor)$，缺省 $v=64$（607-608）。

**主音相对音程**：$i=\mathrm{clamp}(pitch-\text{tonic\_midi},-60,+60)$（273）。
**无实际移调**——MIDI 音高保持绝对值，仅 Note_ON 以主音为参考编码；中途转调由
KeyAnalyzer 每 4 小节分段检测，在换调小节发新 `<Tonic>`（356-369, 213-217）。

**调号提取**：优先 `key.Key`，否则 `KeySignature.asKey()`；
`tonic_midi = tonic_name_to_midi(_key_name_to_tonic(key_name))`，None→60（C）
（`converter.py:20-29,353`；`tokenizer.py:103-108`，八度 4 锚定）。

**每小节上下文注入顺序**：`Bar → Tonic(每小节必发) → TimeSig → Tempo → Clef(活跃声部)`；
Position 变化时发 `Position → Bass(该位置最低 MIDI%12)`；Program/Voice 为 delta 编码，
Bar 处重置强制声明（204-247）。Tempo 量化 $bpm=10\lfloor\mathrm{clamp}(\mathrm{round}(b),30,240)/10\rfloor$。

### 2.3 四声部时间切片

**一句话**：把钢琴谱上"一堆同时响的音"，自动分派到四个声部（女高/女低/男高/男低），
让模型关心"每个声部各自怎么走"而不是"这一坨音是什么"。

**打个比方**：这就像把一锅乱炖**分装到四个碗里**。

钢琴谱只有两行（右手、左手），但音乐其实是多声部在对话。左手弹的阿尔贝蒂低音，
其实是"低音 + 中音"两条线在跑。如果直接按两行喂给模型，它很难学会声部进行规则
（平行五八度之类）。

所以要先拆分：**每个时间点上，把手里的音按音高从高到低分给 V0→V1→V2→V3**。
右手的最高音给女高音 V0，剩下的给女低音 V1；左手最低音给男低音 V3，剩下的给男高音 V2。
分完之后，模型看到的是四条独立的旋律线在同时走。

**一个重要的设计选择——"不填 Rest"**：如果某个声部在某个位置没弹任何音，
**我们什么都不写**，而不是补一个休止符。为什么呢？因为如果补休止符，一个声部只要
四个休止符就把整小节的时值预算占满了，后面本该有音符的位置就没法写——这正是
v0.4.2 修掉的那个 bug（§5.2）。空缺就是空缺，模型通过 `voice_count_ids`
（"现在有几个声部在响"）来感知。

`_split_to_four_voices`（`converter.py:72-160`）按 (measure,pos) 分组 kind∈{n,g}：

- **单音**→V0。
- **多 sub（双手/多轨）**：每 sub 平均音高 $\bar p_s$，降序定 right/left sub。
  右手最高音→V0、其余→V1；左手最低音→V3、其余→V2；中间 sub 按
  $p\ge\bar p_{right}-12$→V1 否则→V2。
- **单 sub fallback**：音高降序 rank→$v=\min(rank,3)$，第 5 音及以后并入 V3。
- **不填 Rest**：空缺声部不产生任何 token，模型经 `voice_count_ids` 侧信道感知活跃
  声部数（155-156；`dataset.py:56-69`）。这是 v0.4.2-fix1 修复生成侧凭空补 Rest 的
  训练侧依据（§5.2）。

**priority 排序**：最终键 $(measure,pos,prog,sub,priority)$。MusicXML：TimeSig=0、
标记=1、grace=1.5、note=2、rest=2.5、TupletEnd=3。

> **实现差异**：PDMX 路径 position 仅钳 $G-1$，**无拍号容量钳位**（831-832），与
> MusicXML/MIDI 不同；`fast_converter.process_midi_file_fast` 文件级入口默认
> `grid_size=16` 与类默认 32 不一致（698 vs 39）。见 §8.2。

### 2.4 三粒度滑动音阶场（SSF）

**一句话**：用 12 个数字描述"这段音乐的调性色彩"，取代"这是 C 大调/这是 G 和弦"
这种离散标签。

**打个比方**：想象一个**12 格的色轮**，每格代表一个半音（do、升 do、re……）。
我们统计这段音乐里每个音被弹了多少次，就得到一张"色彩分布图"——主音那格最亮，
属音次之，很少用的音那格很暗。

**为什么比"直接标 C 大调"好**：
- 真实音乐很少老老实实待在一个调里。转调、离调、半音化是常态。离散标签要么对不上，
  要么得切成一堆碎标签。
- 12 格色轮是**连续**的：从 C 大调滑到 G 大调，色轮只是整体转了一下，模型能算出
  "这是同一个东西换了个位置"。
- 主音永远在**第 0 格**。所以不管什么调，属音都在第 7 格、下属音在第 5 格——
  **数字含义恒定，模型不用重新学**。

**为什么要三个粒度**：整首曲子有一个总色调（段落级），但每一小节可能临时偏一下
（小节级），每一拍也可能变（拍级）。像画画的"底色 / 局部色块 / 笔触点染"。

**一个反直觉的实现细节**：训练时喂给模型的 SSF，**不是**从真实音符统计出来的，
而是从"这一小节是什么功能"（T/D/SD）套模板展开的。为什么？因为如果用真实音符统计，
等于把"这一小节有哪些音"提前告诉了模型——那就成作弊了，模型学不到东西。

SSF 以 12 维主音锚定半音场替代离散调性/和弦 token。标注由
`compute_ssf_from_tokens`（`generate_ssf.py:76`）产出三粒度：

**TonicField（段落级）**：对段内 Note_ON 音程集，主音锚定旋转
$rotated=(abs\_pc-tonic\_pc)\bmod 12 = i\bmod 12$，计数 $c_k$，

$$
TF_k=\begin{cases}0.5 & \sum_j c_j=0\ (\text{空段})\\ c_k/\max_j c_j & \text{否则（max 归一化）}\end{cases}
$$

（35-50）。**主音恒在 pos 0**——C 大调与 G 大调的同一和弦是同一连续空间的不同点。

**LocalField（小节级稀疏 delta）**：小节音符数 <3→None；
$\delta_k=LF^{bar}_k-TF^{sec}_k$，**仅当 $\max_k|\delta_k|\ge 0.15$ 才存**
（`LOCAL_DELTA_THRESHOLD=0.15`，53-66）。

**BeatField（Position 级）**：per-position 向量 = 该位置音程集的 TonicField；
无音符→None（69-73）。

**关键设计**：训练侧 SSF **并非标注直方图**，而是
`ssf_fields = _build_ssf_from_func_ids(func_bar_full)`——由 bar 级 func 标签经模板展开
（`dataset.py:224-254,774-782`），避免向模型泄露目标小节的未来音符直方图。标注的三粒度
场主要供 func/cadence 推导与审计。

> **实现注意**：三场统一用扫描末尾 tonic 锚定，中途转调不逐段换锚
> （`generate_ssf.py:146,155,164`）；`num_bars` 是权威小节数，尾部纯休止小节在
> local/beat_fields 无条目，消费者不得由最大键推断（185-188）。

### 2.5 功能和声标注（Func v3）

**一句话**：自动判断"这小节是和弦的什么功能"——主功能（T）、下属（SD）、属（D）、
还是下属小和弦（SDom）。

**打个比方**：这是给每小节**贴一个功能标签**，像给文章每段标"起/承/转/合"。

古典音乐的骨架是"主→下属→属→主"这样的功能循环。知道每个位置是什么功能，
模型就懂得"这里该不该紧张"、"接下来该回主和弦了"。

**怎么判断的**：先备好四张"标准答案卡"（主功能长什么样、属功能长什么样……），
然后把这一小节实际弹的音和每张卡比对**相似度**（余弦相似度，就是看两个向量的方向
夹角）。选最像的那张。但如果第一名和第二名分数太接近（`ratio<1.20`），说明分不清，
就老实标"不确定"（non-func），不硬猜。

**还有一个小技巧**：乐理上功能和弦很少乱跳，主功能后面接属功能很常见，接别的少见。
所以加了一个"马尔可夫先验"——**参考上一小节是什么功能，给合理的下一页加权重**。
这能救回一些单纯比相似度会判错的模糊情况。

`annotate_function.py` 用尖锐模板 + 余弦相似度 + ratio test 分类四功能。

**FUNCTION_TEMPLATES**（12 维，pos0=主音，40-45）：

| f | 和弦音 | 向量特征 |
|---|--------|---------|
| T | I (0,4,7) | pos0=1.0, pos4=0.8, pos7=0.8 |
| SD | IV (5,9,0) | pos5=1.0, pos9=0.8, pos0=0.6 |
| D | V (7,11,2) | pos7=1.0, pos11=0.7, pos2=0.8 |
| SDom | iv (5,8,0) | pos5=1.0, pos8=0.7, pos0=0.5 |

**判定级联**（75-126）：
1. 空向量（全 0.5 或全 0）→ non-func/`empty`；
2. $best\_sim<0.35$（`SIM_THRESHOLD`）→ non-func/`low_sim`；
3. Markov 调整：$adj_f=sim_f\cdot(1+0.2\cdot P(prev\to f))$（`_MARKOV_WEIGHT=0.2`），
   重排选 best/second，**ratio 仍用原始 sim**；
4. $ratio=\frac{best\_sim}{\max(second\_sim,0.01)}<1.20$（`RATIO_THRESHOLD`）→
   non-func/`ambiguous`；否则输出 func。

$\mathrm{sim}(a,b)=\frac{a\cdot b}{\|a\|\|b\|}$（范数 0→0）。

**MARKOV_TRANSITION**（58-63）：T→{T:.25,SD:.40,D:.30,SDom:.05}；
SD→{T:.15,SD:.20,D:.55,SDom:.10}；D→{T:.65,SD:.10,D:.15,SDom:.10}；
SDom→{T:.10,SD:0,D:.80,SDom:.10}。

**三粒度**（151-233）：section=classify(TF)；bar 用 $\mathrm{clip}(TF+\delta,0,1)$，
若有 BeatField 改用其逐维均值；beat（主粒度）每 bar 内按 pos 升序、prev 每 bar 重置 'T'。

### 2.6 织体与终止式标注

**一句话**：给每个声部每几小节贴一个"伴奏型"标签（阿尔贝蒂、琶音、跨步低音……），
并标出哪里是终止式（乐句的句号）。

**打个比方**：

- **织体**＝"伴奏的套路"。就像流行歌里的"柱式和弦弹法"和"分解和弦弹法"是不同的伴奏
  风格。钢琴有几套经典套路：阿尔贝蒂低音（do-sol-mi-sol 上下摆动）、琶音、跨步低音
  （低音-和弦-低音-和弦）、震音……标出来之后，模型就懂得"这一段右手该跑琶音"。
- **终止式**＝"乐句的标点符号"。正格终止（V→I）是句号，半终止（停在 V）是逗号，
  伪终止（V→vi）是问号。标出来模型才知道"这里该收束了"。

**为什么织体要看 4 个小节**：一个伴奏型不是一两个音就能看出来的，得看一段时间的规律。
就像判断一个人是不是在"走路"，得看他连续几步，不能只看一步。

**判定方式**：串成一串"相邻音的跳进"（比如 +4、−3、+12），然后按模式匹配——
"全是大跳八度"→分解八度，"全都只走 1-2 个半音"→行走低音，"固定周期重复"→阿尔贝蒂。
从上往下试，第一个匹配上的就是答案。

**织体（generate_fig.py）**：12 类（0=none…11=tremolo），`WINDOW_BARS=4` 滑窗
（步长 2），per-voice 仅统计有音符的 bar，不足 4 个跳过。`classify_window` 判定级联
（70-128，$\Delta_i=p_{i+1}-p_i$）：

1. block：任一 bar 同 position 音数 ≥3；
2. octave_tremolo：$|\Delta|\ge4$ 且全部 $|\Delta_i|\in\{0,12\}$ 且存在 12；
3. tremolo：$\#\{|\Delta_i|\le1\}\ge0.7|\Delta|$；
4. alberti：周期 $T\in\{3,4\}$ 的音程模式重复（容错 $\lfloor|\Delta|/(3T)\rfloor$）；
5. broken_octave：全部 $|\Delta_i|\in\{0,12\}$；
6. stride：强拍 ≥2 音且相邻强拍跳进 >12；
7. waltz：≥2 position 且最大同位置音数 ≥2；
8. walking_bass：≥4 且全部 $|\Delta_i|\le2$；
9. pedal：不同音高数 ≤2；
10. countermelody：≥8 音且方差 >30；
11. 默认 arpeggio。

**终止式（annotate_cadence.py）**：常量 `HC_MIN_RATIO=3.5`、`CADENCE_MIN_CONF=0.42`、
`PAC_TONIC_THRESHOLD=0.4`、`MIN_CADENCE_BARS=4`。基础置信度
$\mathrm{conf}=\min(1,\frac{r_D+r_T}{8})$。PAC/IAC 由 D→T 相邻 + BeatField 主音分量
$bf_0$ 阈值判定（$>0.4$→PAC，$>0.1$→IAC）。上下文乘数 `_context_bonus` 按前后
准备/闭合强度取 {1.3,1.1,0.8,0.35,0.2}。$\mathrm{conf}\ge0.42$ 才收录；同 (bar,type)
去重保最高 conf，距离 <4 bar 的贪心丢弃。

> **与乐理定义的差异**：PAC/IAC **无显式"V→I 根音位置 / soprano=主音"判定**，是
> func 标签 D→T + chroma 主音强度代理（132-143）。生成侧终止区长度
> `{PAC:2,IAC:2,HC:1,DC:1,PC:2}`、温度增量 `{PAC:−0.2,IAC:−0.1,HC:0,DC:0,PC:−0.15}`
> （`generate.py:1309-1314`）。

### 2.7 段落标注与复杂度分级

**一句话**：自动找出"这首曲子从第几小节开始进入发展部"，以及给每首曲子打个难度分。

**打个比方**：

- **段落划分**＝给文章**分段**。你读一篇文章能看出"这里是引子、这里是高潮、这里是结尾"，
  靠的是转折词、句号、语气突变。音乐也一样：**终止式是句号、调性变化是转折、
  密度突变是语气加重**。我们把这三类"线索"各自打分，再找一条"最省力"的分界线
  把曲子切开（这就是 Viterbi 算法干的事——找全局最优切分，而不是见个句号就切）。
- **复杂度分级**＝给曲子**打难度星级**。用途是训练时安排课程：先学简单的（L1），
  再学复杂的（L5）。判断依据包括织体复杂度、结构长度、节奏复杂度、乐器数量。

**先说明一个已知问题**：段落标注脚本里写死的 token 编号是旧版（16 格）时代的，
现在是 32 格版，编号全错位了——结果是它实际在用"力度记号"当段落边界线索。
这个 bug 记录在 §8.2，尚未修复。**读这段代码时要留意。**

**段落（annotate_sections_v2.py）**：三层边界信号融合 $signal[bar]=\max(\cdot)$：
Tier1 谱面记号（权重 4.0）；Tier2 终止式（PAC 3.0/IAC 2.5/HC 2.0/DC 0.6/PC 1.5 × conf）；
Tier3 调性变化（$1-\cos>0.2$）+ 密度突变（±4 bar Z-score >2.5）。Viterbi 分段：

$$
dp[i]=\max\big(dp[i-1],\ \max_{j} dp[j]+signal[i]-\lambda(i-j)\big)
$$

$\lambda(L)=0$ 若 $L<36$ 否则 $0.05(L-36)/36$；`MIN_SECTION_BARS=6`、`MAX=48`。

> **严重缺陷（§8.2）**：该脚本硬编码 token ID 为 grid-16 时代值——Repeat/Jump 集合
> 落在当前 Dynamic 区、Note_ON 密度范围 197-317 错位（实际 213-333），导致 Tier1 实际
> 由力度记号触发；section type 为 `(s%22) or 14` 循环占位符，非语义类型。

**复杂度（classify_complexity.py）**：F1-F5 过滤（调性清晰度 peakiness<1.3 拒、
调性稳定性、结构、长度 50-16384、时值越界率>0.05 拒）+ 四指标分级
（Texture/Structure/Rhythm/Instr）→ L1-L5。⚠ 该脚本仍按 grid=16 建表且读 `.tokens`
文件非 LMDB，与现行数据不匹配（§8.2）。

### 2.8 LMDB 存储与数据流

**一句话**：所有处理好的数据（词序列 + 各种标注）存在一个 LMDB 数据库里，
按"文件名 + 数据类型"索引。

**打个比方**：这是一个**超大型的图书馆书库**。

早期版本是"一个文件一个 JSON"，结果攒了 480 万个碎文件，读取慢到不可用。改成 LMDB
（一个键值数据库）之后，所有东西都塞进一个库，像把散落一地的卡片全部收进抽屉，按
"第几号抽屉-第几层-什么类别"编排。查起来是内存级速度。

**书签的编法**：`v5:<文件id>:<数据类型>`。比如
`v5:chopin_op10_no3:ssf` 就是"肖邦作品10之3 的 SSF 标注"。
开头的 `v5` 是版本号——**数据格式变了就升版本号**，这样旧数据不会被误读
（v0.4.2 改了词表，旧数据必须重做，版本号就是防线）。

**标注之间有依赖顺序**：功能标注要用 SSF 的结果，终止式要用功能的结果，段落又要用
终止式的结果——像做菜，得先切菜才能炒。而且这里还有个**循环依赖**需要注意：
段落标注会反过来覆盖段落信息，而 SSF 又读了段落信息——所以标注完得再跑一遍 SSF
才能对齐。这是当前管线的一个坑。

`VERSION=5`，key=`v5:<file_id>:<dtype>`（`lmdb_store.py:49,163`）。dtype 实际 **9 种**：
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

> **管线注意**：`run_full_annotation.sh` 仍是旧文件版 CLI（`--input-dir`），与现行
> LMDB 脚本（`--lmdb-path` 必填）不兼容，不能作为当前管线依据（§8.2）。

---

## 3 模型架构

### 3.0 这一章在干什么（先看这个）

**一句话**：讲这个 1.21B 参数的 Transformer 是怎么搭起来的——核心是一个很常规的
GPT 式解码器，特别之处在于**"提示卡"（侧信道）怎么贴进去**，以及为了让音乐结构合理
加的几个偏置。

**打个比方**：把模型想成一个**瞎子作曲**的人。

- 他手里只有"前文"（已经写出来的音符），要猜下一个音符是什么；
- **侧信道**就是他桌角贴满的提示卡：这张写着"现在是 C 大调，主音在 0 号格"，
  那张写着"你正在第 3 段的第 5 小节"，还有"这段是属和弦"……
- **关键**：提示卡不是文字，是**直接混进他的感知里**——就像戴耳机听节拍器的同时
  看谱，不是"别人念给他听"（那会占用他"想音符"的脑力）。技术上就是把提示向量
  和词向量**加起来**，而不是拼成一长串让他逐个处理。

**为什么加偏置**：标准的注意力机制对"这一小节和那一小节有没有关系"一视同仁。
但音乐不是——**同一段落内的音该互相照应**，**相隔很远的小节关系弱**，
**同一时间点的不同声部该协调**。所以我们在注意力分数上手工加了几项偏置
（§3.4、§3.5），并且这些偏置的强度是**可学习**的——模型自己会调。

---

### 3.1 总体前向与侧信道注入

**一句话**：把词向量和所有提示卡向量**加起来**，作为模型的输入。

**打个比方**：想象一碗白粥（词向量），往里加各种配料（提示卡向量）——加一勺盐、
一勺糖、几滴香油。加完之后还是一碗粥，但它此刻"同时带着"所有配料的信息。
模型就这么一路往下算。

**为什么要用"相加"而不是"拼接"**：拼接会变长（占位置、占算力），相加不改变维度。
而且这些信息本来就是"修饰"性质的——同一位置该不该紧张、是什么调——加在一起
语义上更自然。

**零初始化的巧思**：大部分提示卡的初始权重设成 **0**。这意味着**训练刚开始时，
它们完全不起作用**，模型就是一个纯语言模型。随着训练进行，它们才慢慢学会
"我该贡献点什么"。这避免了训练初期一堆随机噪声互相干扰。

**全部侧信道在进入第 0 层之前、以逐元素相加注入 embedding 输出；无拼接、无中间层
注入**（`model.py:901-1160`）。前向：

$$
x_t = E_{tok}[u_t] + E_{meas}[m_t] + E_{mis}[\ell_t] + E_{sec}[s_t] + E_{stype}[\tau_t]
+ E_{vc}[c_t] + W_{ssf}\phi_t + E_{voice}[v_t] + E_{fig}[f_t] + E_{cad}[k_t]
+ E_{dur}[d_t] + E_{fs}[g^s_t] + E_{fb}[g^b_t] + E_{ft}[g^t_t]
$$

随后 $x\leftarrow\mathrm{Dropout}(x)$ → 24 层 Pre-LN block → `ln_f` → `lm_head`。
sec_bias/voice_bias 不加在 $x$ 上，而是作为加性 attention bias 传入**每一层**（同一份）。

| 侧信道 | 模块/形状 | vocab | 初始化 |
|--------|----------|-------|--------|
| token | `Embedding(606,2048)` | 606 | $\mathcal N(0,0.02^2)$，与 lm_head 绑定 |
| measure | `Embedding(257,2048)` | 257 | $\mathcal N(0,0.02^2)$ |
| measure_in_section | `Embedding(33,2048)` | 33 | **全零** |
| section（实例 id） | `Embedding(65,2048)` | 65 | $\mathcal N(0,0.02^2)$，第 0 行置零 |
| section_type | `Embedding(22,2048)` | 22 | $\mathcal N(0,0.02^2)$，第 0 行**不**置零 |
| voice_count | `Embedding(17,2048)` | 17 | **全零** |
| ssf_proj | `Linear(12,2048,bias=False)` | 连续 $\phi_t\in\mathbb R^{12}$ | $\mathcal N(0,0.02^2)$ |
| voice | `Embedding(5,2048)` | 5 | **全零** |
| fig | `Embedding(12,2048)` | 12 | **全零** |
| cadence | `Embedding(6,2048)` | 6 | **全零** |
| dur_sat | `Embedding(33,2048)` | 33 | **全零** |
| func_sec/bar/beat | 各 `Embedding(5,2048)` | 5 | **各自全零** |

零初始化使侧信道从恒等映射开始逐步学习语义，避免训练初期不稳定。measure_ids 缺省时
由 Bar token 累积和推导 $m_t=\mathrm{cumsum}(\mathbb 1[u_t{=}\text{Bar}])-1$，clamp[0,256]。

### 3.2 RoPE 位置编码

**一句话**：让模型知道"这个词在前面第几个位置"，用旋转的方式把位置信息编码进向量里。

**打个比方**：这是给每个词**盖一个"时间戳"**。

标准做法是给每个位置配一个固定的编号向量再加进去，但那样有个毛病：序列长了
编号会"溢出"（超出训练时见过的范围就懵了）。RoPE 换个思路——**不加法，改成旋转**。

想象每个词是一根指针，位置越靠后，指针转的角度越大。两个词"相对位置多远"，
就看它们指针**夹角差多少**。这样做的好处是：**相对距离天然被编码**，而且
位置无限长也不会溢出（一直转下去即可）。

**这对音乐为什么重要**：音符的"相对距离"（隔了几个十六分音符）比"绝对第几个词"
更有音乐意义。

**一个实现细节值得知道**：推理时会缓存前面算过的结果（KV cache），缓存满了会丢掉
最老的。因为 RoPE 记的是**绝对位置**，丢掉的只是数据，位置相位没变——所以剩下的
相对关系依然正确。这是这套设计能支持长曲子的原因。

频率 $\theta_i=10000^{-2i/d_h}$，$i=0..31$，$d_h=64$（`model.py:87-90`）。旋转采用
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
$p_q-p_k$ 仍正确（`model.py:145-183`）。

### 3.3 QK-Norm 与逐头缩放

**一句话**：在算"谁该注意谁"之前，先把向量的长度归一化一下，防止数值爆炸。

**打个比方**：这是给注意力机制装**保险丝**。

注意力分数是"查询向量"和"键向量"的点积。如果向量本身长度很大，点积就会爆掉，
softmax 之后变成"一个 1，其余全 0"——模型就完全听不进别的信息了。深度网络里这个
问题会越滚越严重。

QK-Norm 的办法很直接：**在算点积之前，把每个头里的向量按均方根缩放到固定长度**
（RMSNorm）。这样无论网络多深，输入的尺度都稳定。

**逐头缩放**是额外的微调档位：给每个头一个可学习的系数，让模型自己决定
"这个头该更锐利还是更平缓"。

**per-head RMSNorm**（沿 $d_h=64$，float32 计算后 cast 回）：

$$
\mathrm{RMSNorm}(x)=\frac{x}{\sqrt{\frac{1}{64}\sum_j x_j^2+\varepsilon}}\odot w,
\quad \varepsilon=10^{-6}
$$

可学习增益 $w\in\mathbb R^{64}$ 初值全 1；q/k 各一套，无 bias、不减均值、非 L2。
`use_qk_norm=False` 时为 Identity（`model.py:20-30,64-69`）。

**逐头缩放**：`q_head_scale`/`k_head_scale` 各为 `Parameter(ones(32))`，应用于 RMSNorm
之后、RoPE 之前，等效每头 logit 温度 $z_{ij}^{(h)}\propto s^q_h s^k_h\langle\hat q_i,\hat k_j\rangle$
（`model.py:72-77,142-143`）。

### 3.4 段落感知注意力（α/β/γ/δ）

**一句话**：在注意力分数上手工加四项偏置，让模型懂得"同一段落内的音更相关、
段落之间要区分、段落交界处要衔接"。

**打个比方**：这是给模型装了一套**"社交距离规则"**。

想象一个派对，注意力机制原本让每个音符跟所有人均匀交流。但实际上：

- **α（同段增强）**：同一个段落里的音符应该更热络——它们属于同一个乐思。
- **β（距离衰减）**：靠得近的小节交流多，隔了 40 小节的基本不来往。
  用的是指数衰减 $e^{-d/16}$——距离翻倍，热度不再是线性降，而是衰减得越来越慢。
- **γ（异类型惩罚）**：呈示部和发展部是不同角色，别混为一谈。注意这条是**惩罚
  不相似**，不是奖励相似——两者效果接近但不完全一样。
- **δ（边界桥接）**：段落交界处（比如发展部刚进入再现部）需要平滑过渡，
  所以给跨段但小节距 ≤4 的音符一点额外关照。

**四根旋钮都是可学习的**。初始值（0.5/0.15/0.05/0.2）是"聊胜于无"的量级，
让模型自己决定调大还是调小。**这也是为什么早期版本把它们 detach 掉是个 bug**——
把旋钮拧死不让学，等于白装。

**省显存的一个聪明做法**：这四项偏置要算一个巨大的矩阵（序列长度 × 序列长度）。
4096 长度下每层要 256MB，24 层就是 6GB。做法是**不存这个矩阵，只存算它所需的原始
小数据（约 1MB）**，反向传播需要时现场重算。用一点算力换 6GB 显存。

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
attention+FFN，24 层共省 ~6GiB（`model.py:271-329,1100-1125`）。

### 3.5 声部注意力偏置

**一句话**：让同一时间点的不同声部能"听见彼此"，也让同一声部的历史能延续。

**打个比方**：这是给四个声部之间装**对讲机**。

四个声部（女高、女低、男高、男低）不是各弹各的，它们要配合：

- **同声部吸引（$w_{same}$）**：女高音该记得自己前面在唱什么旋律，
  保持线条连贯。像一个人说话要有上下文。
- **同位置跨声部（$w_{pos}$）**：同一时刻的四个音要协调——不能女高弹 C、男低也弹 C
  撞在一起，要考虑和声。像四个人同时说话，得互相听一下别抢话。

**为什么必须"同小节"**：只有同一小节内、同一拍点的音才需要协调。如果跨到第 5 小节
的同一拍点，那已经是另一个和声环境了，硬扯关系反而有害。

**v0.4.2 修的一个坑**：这里要判断"是不是同一拍点"，用的位置值被一个残留的
`clamp(0,15)` 压扁了。改成 32 格之后，第 16-31 格的所有音都被当成"第 15 格"——
于是 6/4 拍小节后半段的音全都挤在一起判断，声部协调完全失效。这就是写文档时
发现的 bug（§8.2 第 1 条），已修。

`voice_same_bonus` 初值 **0.3**、`voice_samepos_bonus` 初值 **0.1**，clamp $[0,2]$：

$$
B^{voice}_{ij}=\tilde w_{same}\,\mathbb 1[v_i{=}v_j\wedge v_i,v_j{>}0]
+\tilde w_{pos}\,\mathbb 1[p_i{=}p_j\wedge m_i{=}m_j\wedge v_i{\neq}v_j\wedge v_i,v_j{>}0]
$$

同声部历史吸引 + 同位置（同小节）跨声部协调。与 sec_bias 相加合并，checkpoint 同样重建
（`model.py:557-610`）。

> **v0.4.2 修复**：position_ids 原 `clamp(0,15)` 把 Position 16-31 压到 15，破坏长拍号
> 的 samepos 判定；已改为 `clamp(0, max_grid_position)`（`model.py:1020-1024`）。

### 3.6 注意力实现与 logit 软封顶

**一句话**：注意力怎么高效算（挑最快的后端），以及可选的"分数软封顶"防极端。

**打个比方**：

- **后端选择**：同样是算注意力，有"手工精算"和"高速公路快算"（FlashAttention）两种。
  程序会按输入形状自动挑能用的最快路径。快算路线有限制（比如带复杂掩码时不能走某些
  快路），所以有一串 fallback 逻辑。
- **软封顶**：把注意力分数"压进一个软性上限"（用 tanh 函数），防止某个分数飙到
  极端大。像给音量加限幅器——正常范围内不影响，太吵了就压一压。**默认关闭**，
  因为多数情况下 QK-Norm 已经够用了。

**一个容易踩的坑**：手工路径**没有 attention dropout**，快算路径有 0.15。
两条路算出来的结果严格说不一样，切换时要留意。

投影 `qkv=FP8Linear(2048,6144)`、`out_proj=FP8Linear(2048,2048)`，reshape $(B,32,T,64)$。
**4D 加性 mask** = sec/voice bias + padding（左补 0 对齐 cache）+ causal
`triu(-inf, diagonal=T_kv−T+1)`。

**soft-cap**：`attn_logit_cap` 默认 **0=禁用**。>0 时走手工路径
$z\leftarrow c\cdot\tanh(z/c)$（加 mask 前），softmax float32；**手工路径无 attention
dropout**，SDPA 路径训练 dropout=0.15（`model.py:107-127,250`）。

**后端**：有 4D mask→[FLASH,EFFICIENT]（cuDNN+4D 退 math→OOM）；无 mask 训练→
[CUDNN,FLASH,EFFICIENT]；SDPA RuntimeError→手工稠密回退（packed 拒绝回退）。

### 3.7 前馈网络与输出头

**一句话**：每层后面接一个"思考层"（FFN），最后接几个"预测头"分别输出
下一个音符、段落类型、调性、SSF 重建。

**打个比方**：

- **FFN**＝每层里的"消化吸收"环节。注意力负责"看看周围有什么"，FFN 负责
  "消化这些信息、转换成自己的理解"。标准配置是"先放大 4 倍维度（8192），
  过个非线性（GELU），再缩回来"——像一个漏斗形的加工厂。
- **多个输出头**＝模型有**多个分身，同时做几件事**：
  - **主头（LM head）**：猜下一个 token——这是主任务；
  - **段落头**：猜这里是什么段落类型、什么调——这是"辅助作业"，逼它理解结构；
  - **SSF 重建头**：把内部表示还原成 12 维调性场——逼它真的"懂"调性，
    而不是碰巧猜对音符。

**weight tying 是什么意思**：主输出头的权重**和词嵌入表共用一份**。直觉上
"输入时怎么理解一个词"和"输出时怎么生成一个词"应该是同一张表——省参数，也
通常更好。这一项省了 120 万参数。

**辅助任务是干什么的**：就像学生做题，除了要写出答案（下个音符），还要求他
"解释一下这题考什么"（段落类型）、"画个图说说为什么"（SSF 重建）。
这些额外要求**逼他把知识学扎实**，而不是死记硬背。

**FFN 是 GELU（非 SwiGLU）**：`FP8Linear(2048→8192)` → `GELU`（精确 erf）→
`FP8Linear(8192→2048)` → `Dropout(0.15)`，$d_{ff}=4d$。Pre-LN 残差
$x\leftarrow x+\mathrm{Attn}(\mathrm{LN}_1(x))$，$x\leftarrow x+\mathrm{FFN}(\mathrm{LN}_2(x))$。

**输出头**：
- LM head `Linear(2048,606)`，**weight tying**（`token_embedding.weight=lm_head.weight`）；
- SectionPredictionHead：两个**单层线性**——key `Linear(2048,12)`（SSF 回归 MSE）、
  type `Linear(2048,23)`（22+1 类 CE）；
- SSFReconstructionHead：单个 `Linear(2048,12)`（MSE）；
- 可选（默认关）：MTP 头、cadence 对比投影 `Linear(2048,64)→LN→GELU→Linear(64,64)`。

### 3.8 模型规格与参数量构成

**一句话**：这个模型多大、参数都花在哪了。

**打个比方**：**账本**。

总账 1.21B。大头是 24 层 Transformer（每层 5035 万，共 12.08 亿，占 99.8%）。
词嵌入表只有 124 万——因为词表才 606 个词，不算大。所有侧信道 embedding 加起来
不到 45 万，**几乎不占参数**（这也是为什么 §7 说侧信道消融的参数变化只有 0.034%）。

**特别提一下**：24 层的部分，每层里 attention 占 1677 万（qkv 投影 + 输出投影），
FFN 占 3356 万——**FFN 是 attention 的两倍**。这是标准 Transformer 的结构特点。

核心：$d=2048$，$L=24$，$H=32$（$d_h=64$），$d_{ff}=8192$，$T=4096$，dropout=0.15，
`rope_theta=10000`，`gradient_checkpointing=True`。**ModelConfig 有 18 个 use_\* flag**
（非 15），TrainingConfig 另有 2 个（use_fp8、use_sequence_packing）。

**参数量解析核算 ≈ 1.2107B**：

| 组件 | 参数量 |
|------|--------|
| token_embedding（=lm_head，tied 计一次）606×2048 | 1,241,088 |
| measure 257×2048 | 526,336 |
| section+type (65+22)×2048 | 178,176 |
| voice+count+fig+cad (5+17+12+6)×2048 | 81,920 |
| measure_in_section+dur_sat (33+33)×2048 | 135,168 |
| func×3 3×5×2048 | 30,720 |
| 每层 50,350,272 ×24 | 1,208,406,528 |
| ln_f + ssf_proj + recon_head + section_head + 6 标量 | ~125,000 |
| **合计** | **1,210,724,917** |

### 3.9 FP8 线性层

**一句话**：把矩阵乘法用更低精度（8 位浮点）算，换来显存减半、速度提升。

**打个比方**：这是**用更粗的笔写字**。

原来每个数字用 16 位存（bf16），现在用 8 位（fp8）。8 位精度低，但矩阵乘法这种活儿
对精度不敏感——就像记账不需要精确到分。好处是显存直接减半，同样显卡能跑更大的 batch。

**为什么需要"缩放"**：8 位能表示的数值范围很窄。直接存大数字会溢出，存小数字会
全变 0。所以要**先量一下这批数字最大是多少，然后整体缩放到合适范围**，算完再放大回来。
这个"量最大值的缩放系数"就是 scale。

**为什么需要 warmup**：训练最开始，权重还是随机噪声，数值分布很怪，这时候用低精度
容易崩。所以**前 500 步先用高精度稳住，之后再切低精度**。

**注意**：这是可选功能（`--use-fp8`），默认在 curriculum 脚本里是关的。

scale $\mathrm{scale}(t)=\max(\mathrm{amax}(|t|)/448,10^{-4})$（448=e4m3 最大正规值），
per-tensor。前向 `torch._scaled_mm(x_fp8, w_fp8, scale_x, scale_w, out_dtype=bf16)`；
权重 bf16 存储、bias fp32。反向经列主序双布局缓存，`optimizer.step()` 后
`invalidate_fp8_caches()`。in/out features 均 %16==0 否则回退 `F.linear`。
warmup：前 `fp8_warmup_steps` 步 BF16，之后启用（`fp8_linear.py`；`train.py:506-513`）。

---

## 4 训练系统

### 4.0 这一章在干什么（先看这个）

**一句话**：怎么把这个模型训练出来——喂什么数据、算什么错误、怎么改参数、
怎么分阶段教、以及怎么让它更符合人类偏好。

**打个比方**：训练一个学生，分几件事：

1. **留作业**（§4.1 损失函数）：主作业是"猜下一个音符"；附加作业是
   "说说这段是什么段落"、"把调性图还原出来"。做错了要扣分（loss）。
2. **重点照顾**（§4.2 token 权重）：不是所有错误同等重要。写错一个音符比写错
   一个小节线严重得多；外声部（旋律、低音）比内声部重要。
3. **防跑偏**（§4.3 Z-loss）：防止模型变得"过分自信"——对每个选择都给极端概率。
4. **调整学习步伐**（§4.4–4.5 优化器与学习率）：步子太大会迈过头，太小走不动。
   而且有些参数（比如那些偏置旋钮）该慢慢调，不能跟主体参数一个速度。
5. **分阶段上课**（§4.7 课程学习）：先听简单的（单乐器 MIDI），再学复杂的
   （完整乐谱）。
6. **请老师点评**（§4.8 DPO）：生成几版让人/评分器挑哪个好，再用"好在哪里"
   反过来微调。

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
- $\mathcal L_{\mathrm{key}}=\frac{\sum_{t,d}m_t(\hat k_{t,d}-k_{t,d})^2}{\max(1,N\cdot12)}$。
- $\mathcal L_{\mathrm{ssf}}=\frac{\sum_{t,d}m_t w_d(\hat s_{t,d}-s_{t,d})^2}{\max(1,N\cdot12)}$，
  维度权 $w_0=1.0$（tonic）、$w_{1..11}=0.5$。

**SSF/key 目标不是音符直方图**，而是由 `func_bar_ids` 查 5 个固定模板展开
（`dataset.py:224-244,774-782`），避免泄露目标小节的未来音符。

> **遗留字段**：`sec_bars_loss_weight=0.0` 存在但无 bars 头；`sec_bars_target`/
> `sec_keys_target` 构造后未参与 loss（key MSE 目标是 ssf_fields）。无 chord loss。

### 4.2 Token 级权重与重复惩罚

**一句话**：不是所有 token 的错误都同等重要，手工给每类 token 乘一个权重。

**打个比方**：**批改试卷时的重点标记**。

- **框架词降权到 0.1**：`<Bar>`、`<Tempo>`、`<Clef>` 这些由 A1 直接插进去的词，
  模型其实不需要猜。花力气学它们等于做无用功，所以权重降到原来的十分之一。
- **拍点词提权到 2.0**：`<Position>` 例外——它决定了节奏骨架，很重要，
  反而要加倍重视。注意这个提权**覆盖**了上面的降权（先降后提，最终是 2.0）。
- **重复惩罚 ×1.2**：如果模型连续 4 个以上词都是同一类型（比如一直弹音符不换别的），
  给后面的加一点惩罚，**逼它别单调**。前 3 个不罚——连续 3 个音符是正常的。
- **外声部 ×1.5**：女高音（旋律）和男低音（根音）听众注意力集中在这两个上，
  写错了特别明显。内声部写错一点不容易察觉。
- **密度过滤**：某个拍点挤了 8 个以上音符，说明这一段编配可能有问题，
  整小节不参与训练（权重置 0），避免学坏。

逐 token CE 用 fp32、`reduction='none'`，最终
$\mathcal L_{\mathrm{CE}}^{w}=\frac{\sum_t w_t\mathrm{CE}_t}{\max(1,|\{t:m_t=1\wedge w_t>0\}|)}$。
$w_t$ 按**顺序**构造（`train.py:1028-1170`）：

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

**打个比方**：

- **Z-loss**＝给学生一个**"别太绝对"的提醒**。模型预测下一个词时会给每个候选打分，
  理想情况是"我有把握的给高分，没把握的均匀分布"。但训练久了它会变得极端——
  把某个候选打到极高、其余压到极低。这样一旦错了就错得很惨。Z-loss 惩罚"数值整体
  太大"（对 logits 求平方均值），把它拉回来。
  （注：教科书上的 Z-loss 常写作 logsumexp 的形式，**本项目实际用的是更简单的
  logits 平方均值，别被名字误导**。）
- **环状 SSF 损失**＝音阶有 12 个音，转一圈回到原点（12 = 0）。如果目标向量整体
  旋转了一位，理论上"误差"应该很小——但直接算平方差会得到很大误差。
  环状损失的做法是**试遍 12 种旋转，取最小的那个误差**。**默认关闭**，因为当前 SSF
  是"主音锚定"的（主音必须在 0 位），不该允许整体旋转。

**Z-loss 不是 $\log^2\mathrm{sumexp}$**，实际是 **logits 平方均值**：

$$
\mathcal L_z=\frac1N\sum_t m_t\cdot\frac1V\sum_v z_{t,v}^2
$$

仅在有效 label 位置平均（避免 padding 比例影响 CE:z 比值），代码无 logsumexp
（`train.py:627-633`）。

**Circular SSF loss 默认 off**（SSF 主音锚定，不旋转目标）。开启时不是数值 mod，而是
**对 12 个循环移位取最小误差**：

$$
\mathcal L_{\mathrm{ssf}}^{\mathrm{circ}}=\frac1{\max(1,N)}\sum_t m_t
\min_{r\in\{0..11\}}\frac1{12}\sum_d w_d(\hat s_{t,d}-s_{t,(d-r)\bmod12})^2
$$

（`torch.roll` 逐移位堆叠后 min，`train.py:680-696`）。

### 4.4 优化器与参数分组

**一句话**：用 AdamW 更新参数，但不同性质的参数用不同的学习率和正则力度。

**打个比方**：**因材施教，不能一刀切**。

- **weight decay（权重衰减）**＝"别忘了保持简洁"的提醒，防止参数无限膨胀。
  但**不该施加在 bias 和归一化层的缩放参数上**——这些参数本来就该自由调整，
  衰减它们等于强行把它们压向 0，会破坏功能。代码的判断规则是：
  一维及以下的张量、名字含 `bias`、或名字含 `norm` 的，都不衰减。
- **辅助头学习率 ×0.5**：辅助任务（段落预测等）是配角，学太快会抢主角的戏。
- **偏置旋钮 ×0.1**：α/β/γ/δ 这些标量是"微调档位"，变化幅度本来就应该很小。
  用主学习率去推它们会剧烈震荡。

**为什么"每 phase 重建 optimizer"**：两阶段课程之间，动量状态（Adam 里记录的历史
梯度方向）不该直接继承——第一阶段的动量对第二阶段是误导。所以重建，只消费一次
resume 状态。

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

**打个比方**：

- **学习率调度**＝**开车起步与到站**。一开始不能猛踩油门（参数还是随机的，大步会
  飞出去），所以前 4000 步**线性加速**（warmup）。之后**余弦减速**——先快后慢，
  快到终点时慢慢滑行，最后稳稳停下。如果没有这个"上下界钳制"，训练步数跑超了
  学习率会诡异回升。
- **EMA（指数滑动平均）**＝给权重拍**长曝光照片**。把每一步的权重按
  "新 1%、旧 99%"混起来，得到一份平滑版本。单步的权重有噪声，平滑版通常泛化更好。
  **但注意**：本项目的 EMA **只保存不用于评估**——评估用的是在线原始权重，
  EMA 只是顺手存进 checkpoint 备用（这是个可以改进的地方）。

**linear warmup + cosine**：

$$
\eta(s)=\eta_{\mathrm{base}}\cdot\begin{cases}s/\max(1,W) & s<W\\
\frac12(1+\cos\pi p),\ p=\mathrm{clip}(\frac{s-W}{S-W},0,1) & s\ge W\end{cases}
$$

progress clamp 防止超 total_steps 后 cosine 回升。单阶段默认 lr=1.5e-4、W=4000、S=100000。

**EMA** beta=0.999，$\theta^{EMA}\leftarrow\beta\theta^{EMA}+(1-\beta)\theta$，仅遍历
parameters（buffer 不更新）。**EMA 从不用于评估或替换主权重**——evaluate 用在线原始
权重，EMA 只随 checkpoint 保存（`train.py:769-774,1507-1510`）。

### 4.6 序列打包与注意力掩码

**一句话**：把多条短序列首尾相接拼成一条长序列，填满 GPU，避免 padding 浪费。
**默认关闭**，因为显存开销大。

**打个比方**：**拼车**。

原来一个 batch 里每条样本长度不同，短的必须补空白（padding）到统一长度，
补出来的空白照样占显存、占算力——等于空座位。打包就是让下一条样本直接坐到上一条
的后面，不留空位。

**代价**：必须精确画出"谁和谁能互相看见"的边界（**块对角掩码**）——
第 1 条样本不能看到第 2 条的词，而且每条内部仍要遵守"只能看前面"（因果掩码）。
这个掩码矩阵特别大（序列长 × 序列长），所以显存吃紧。

**一个实现细节**：**填充行允许"看见自己"**。如果不允许，那一行全是 −∞，
softmax 会算出 NaN，污染整个 loss。这些行的 loss 本来就被标成忽略，所以让它们
自娱自乐没影响。

默认 **off**（`use_sequence_packing=False`，dense mask 显存验证后 opt-in）。batch 内
样本按序 cat，第 i 个全段 seq_ids=i，切 4096 chunk；末 chunk pad（token=0、label=−100、
seq_id=−1、ssf=0.5）。掩码（加性 0/−∞）：

$$
M_{b,ij}=\begin{cases}0 & (s_{b,i}=s_{b,j}\ge0\wedge j\le i)\vee(s_{b,i}<0\wedge i=j)\\
-\infty & \text{otherwise}\end{cases}
$$

block-diagonal ∧ causal ∧ 非 pad；**pad 行允许自注意**防 softmax NaN，pad 不进 loss。
稠密 mask 上限 $BT^2\le64\times1024^2$，超限 MemoryError。seq_ids 边界重置声部/位置。

> **caveat**：训练总传入 dataset 按整文件算好的 measure_ids，packing 时模型的按 seq
> 重置分支不生效（潜在边界不一致）。

### 4.7 课程训练

**一句话**：分两个阶段教——先学音符骨架（MIDI），再学完整表达（完整乐谱）。

**打个比方**：**先学骨架再学血肉**。

弹琴初学者不会一上来就学踏板、装饰音、力度层次。先学会"什么音、多长、什么节奏"
（骨架），再加表情记号（血肉）。

- **Phase 1（MIDI 预训练）**：MIDI 里本来就没有踏板、力度记号这些细节，
  所以直接把那些 token 的 loss 屏蔽掉（标 −100，不计分），模型专心学音符骨架。
- **Phase 2（MusicXML 微调）**：完整乐谱，全量学习，包括所有表情记号。

**"无 gate"是什么意思**：不是"第一阶段指标达标了才进第二阶段"，而是**固定步数跑完
就走下一阶段**。这让训练更可预测，但也不会因为提前收敛而节省时间。

**两阶段，无 gate**（固定步数顺序执行）：
- Phase 1 pretrain（MIDI）：250000 步、lr 2e-4、warmup 5000，`TokenLossMask` mask
  clef/dynamic/hairpin/artic/ornament/pedal/slur/octave/arpeggio/grace/repeat/jump/tuplet
  （bass=False），命中 label 置 −100；
- Phase 2 finetune（MusicXML）：100000 步、lr 1e-4、warmup 2000、全量 loss。

dropout 阶梯按 global_step {0:0.15, 47000:0.10, 80000:0.08}。脚本默认 batch 8×accum 2=16。

> **FP8 默认不一致**：curriculum 脚本 `--use-fp8 False`/warmup 100 覆盖 TrainingConfig
> 的 True/500，以脚本为准。

### 4.8 DPO 偏好优化与 LoRA

**一句话**：让模型生成多个版本，人（或评分器）挑出好的，然后**教模型往好的方向偏**。
用 LoRA 只调一小部分参数，省显存。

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

**打个比方**：**老师和学生一起写作文**。

如果让模型从零开始自由发挥，它很容易写跑题——忘了调性、忘了段落结构、
写着写着没了小节线。所以这里的做法是：

1. **老师先搭骨架**（A1 的 `build_framework`）：把整首曲子的"格式"先排好——
   这里是小节线、这里换调、这里有 16 个拍点、每个拍点有 4 个声部位置……
   **这些东西全部提前固定**，模型完全不用操心。
2. **学生只填内容**：模型面对的是一个个"空槽"（`<Position 4> <Voice 0> ___`），
   它只需要回答"这个槽里放什么音、多长、多响"。
3. **助教在旁边管着**（B 层）：有些音不能弹（超出音域、时值溢出），直接封掉。
4. **写完一段回头批改**（C 层）：发现问题就**重写这一段**。

**这个"框架-内容分离"是本系统最关键的设计之一**。它的好处是：模型 100% 的
注意力都花在"音乐内容"上，不用浪费在"这里该不该有小节线"这种确定性的事上。

---

### 5.1 框架-内容分离

**一句话**：确定性结构由程序预先插好，模型只负责填音乐内容。

**打个比方**：**填空题 vs 命题作文**。

命题作文（纯自回归）要求模型同时决定"写什么"和"怎么排版"，容易两头顾不上。
填空题把排版固定好，学生只需专心填空。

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

**代价/遗留问题**：这套骨架给每个拍点的每个声部都留了槽（每小节 64 个），
但真实音乐每小节平均只有十几个音——**大量空槽**。这些空槽现在什么都不产出
（v0.4.2 修掉了"空槽补休止符"的 bug），但仍然留着连续的 `<Voice 0><Voice 1>...`
标记，而训练数据里不长这样。这是已知的分布不一致问题（§8.3 方向 A）。

`stage3_iterative_generate` 全链路：seed → A1 plan_structure/harmony/phrases →
`build_framework` **一次性预插全部框架 token** → 逐 token 消费（fw_idx）→ 内容槽采样 →
retry 循环 → C 审查 → 渲染。

框架 token（Bar/Tonic/TimeSig/Tempo/Clef/Program/Position/Cadence/FigV/Section）
**直接 append 不采样**；Voice 标记后的内容槽由模型采样。确定性结构 token 不占用模型
概率质量，这是框架分离的核心收益。

### 5.2 内容槽状态机

**一句话**：一个空槽里能填什么词是**有语法**的——必须先写音符、再写力度、最后写时值，
不能乱来。用一个"状态机"卡住。

**打个比方**：**填表格的格位顺序**。

填一张音符卡片，正确顺序是：`音符 → 力度 → 时值`（像"弹 C，力度 mf，持续一拍"）。
如果你先写时值再写音符，这张卡片就不合法了。

所以每个空槽里维护一个"当前状态"，只看允许的下一类词：

| 当前状态 | 下一步只能填 |
|----------|-------------|
| `start`（刚开始） | 音符、休止符、或各种前置标记（力度记号、踏板……） |
| `note_pending`（写了音符） | 力度、**又一个音符**（和弦堆叠）、或演奏法标记 |
| `velocity_seen`（写了力度） | 时值、或演奏法标记 |
| `rest_pending`（写了休止符） | 时值 |

**为什么 `note_pending` 还能再写音符**：这是键盘乐器的和弦——一个拍点上可以同时
按好几个音，它们是"同时发生"，不是"依次发生"。

**一个槽最多写 12 个词**（`_MAX_CONTENT_TOKENS_PER_SLOT`），写到时值就结束这个槽。
如果写完 12 个还没写时值（模型卡住了），程序会**兜底补上**——有音符就补个力度+时值，
什么都没写就**直接放弃这个槽**（v0.4.2 的修复：以前会硬塞一个休止符，
把整个声部的时值预算吃掉，导致后面的音全弹不出来）。

`_content_ids_for_state` 四状态合法集合（`generate.py:2125-2179`）：

| 状态 | 合法 token | 大小 |
|------|-----------|------|
| start | Note_ON ∪ Rest ∪ prefix_decoration(55) ∪ note_decoration(10) | 187 |
| note_pending | Note_ON ∪ Velocity ∪ note_decoration（允许和弦堆叠） | 139 |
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

**打个比方**：**抽奖前的规则调整**。

模型对每个候选词都给了概率。但在抽之前，我们要：

1. **挡住违规的**（mask）：这个槽不允许的词，概率直接归零（−∞）。
2. **挡住 B1 禁的**（hard_bans）：超出音域、时值会溢出、C 层上次批评过的音，全封掉。
3. **加成想鼓励的**（bias）：该收束的地方给休止符加分、该喘气的地方给长音加分。
4. **调整温度**（temperature）：温度高 = 抽得更随机更大胆，温度低 = 更保守。
   音乐里不同段落的性格不同——呈示部要稳，发展部要野，终止前要收。
5. **top-k 截断**：只从概率最高的 k 个里抽，避免抽到离谱的选项。
6. **抽签**（multinomial）：按概率随机选一个。

**温度是怎么随段落变化的**（这是音乐感的关键）：

- **温区退火**：每段内部走"冷 → 热 → 冷"——开头稳（0.8 倍温度）、
  中段放开发挥（1.3 倍以上，发展部更热）、结尾收回来（0.7 倍）。
- **终止区降温**：快到终止式时把温度再压低（PAC 降 0.2），让收尾更确定。
- **乐句呼吸**：一乐句的开头稍微稳一点、结尾也稳一点，中间放松。
- **呼吸偏置**：接近终止时给休止符和长音加分——就像唱歌到句尾会换气。

每步：$\ell=\text{logits}/\max(T,10^{-8})$ → content_mask（状态合法集合外 −inf）→
hard_bans merge → C octave bans → ABC 偏置（ContourBias/motif guidance，仅
start/note_pending）→ 呼吸偏置 → top_k 截断 → softmax → multinomial。

**每 bar 温度管线**（顺序）：温区退火 → 终止区 ΔT → 乐句进度因子（<0.2→×0.9，
>0.7→×0.85）→ dramatic_curve（off，**覆盖**而非叠乘）→ affect_bias（off，×clip）。

**呼吸偏置** `breathing_bias`（按距终止小节数 L）：
$(b_r,b_d)$={(0.8,0.5) L≤0; (0.4,0.2) L=1; (0.15,0.1) L=2∧p>0.5; (0,0) else}。

> **stage3 无 key_bias/complexity/rest_penalty/音域/复音 mask**——这些全在 legacy
> `generate_with_progress` 路径。stage3 的 `gen_params.key_bias_strength/complexity/
> rest_penalty/lock_*` 不作用于 logits。CLI 小调 key_bias 按**平行大调**处理（'m' 后缀
> 被剥），表中 15 个小调条目不可达。

### 5.4 KV 缓存与侧信道重建

**一句话**：为了不重复计算，把前面算过的东西缓存起来；但侧信道必须每步重新算。

**打个比方**：**边写边记笔记**。

模型每写一个词，理论上要把前面所有词重新读一遍才能判断下一个。这太慢了。
所以用一个缓存（KV cache）把前面算过的"阅读笔记"存下来，新词只算增量。

**问题来了**：侧信道（调性、段落、声部……）是**从完整序列算出来的**。缓存只存了
模型的中间状态，没存"现在是第几小节、什么调"。所以每写一步，都得**回头把整个
序列扫一遍，重新算出这些提示卡**。这是推理时的主要开销之一。

**缓存满了怎么办**：长曲子会超过 4096 的容量。做法是丢掉最老的，只留最近的 4096 个。
因为 RoPE 记的是绝对位置（§3.2），丢数据不影响相对关系。

`_flush_pending` 按 `max_seq_len` 切 chunk 喂模型，kv_caches 每层 [k,v,position_base]。
超 4096 时 k/v 截尾，**已存 key 保留绝对 RoPE 相位**，position_base 单调增长。
`_build_inference_conditioning` 每步从全前缀重建侧信道：measure_ids（Bar 累积）、
section_ids/types、measure_in_section、voice_count、voice_ids（前向填充）、
position_ids、dur_sat（Position lookahead Voice）、fig（Voice 处取 bar_figs 前向填充）、
cadence（Bar lookahead）、func_sec/bar/beat、ssf_fields。

**func_beat 降级**：A1 只规划到 bar 级，func_beat_ids 复用 bar 级类别。

### 5.5 Seed 侧信道 parity

**一句话**：开头那几小节（seed）的提示卡，要按训练时的规矩来算，不能随便糊弄。

**打个比方**：**同一个学生的两张考卷要用同一套评分标准**。

模型训练时，它看到的侧信道是"从标注数据里读出来的"（这段是主功能、这个声部是
琶音）。推理时给 seed 也该这么算。但 seed 是一段**原始乐谱**，没有现成的标注——
而且 seed 里根本没有 `<FigV>`（织体）和 `<Cad>`（终止式）这些 token，
如果按"扫 token"的办法算，结果全是 0。**训练时有值、推理时是 0**，模型就懵了。

解决办法：推理时**现场跑一遍标注管线**（跟训练时用的同一批函数），
把 seed 的 func/fig/cadence 算出来。这样两边口径一致。

**一个细节**：seed 的调性场（SSF）也用"查功能模板"的办法产生，而不是"统计 seed
里有哪些音"——因为后者会造成信息泄露（相当于提前告诉模型答案）。

seed 区无 `<FigV>`/`<Cad>` token，token 扫描会全 0。`seed_annotation` 现场用标注管线
纯函数（compute_ssf_from_tokens→annotate_from_ssf→classify_tokens→detect_cadences）
计算 func/fig/cadence，`_build_inference_conditioning` 仅对 seed 区用标注覆盖，生成区
保持 A1 计划。SSF seed 区用 func 模板（与训练侧 `_build_ssf_from_func_ids` 同源），
非音符直方图。

### 5.6 重试与 C 反馈闭环

**一句话**：写完一遍让 C 层打分，发现问题就重写；同一条批评意见会一直记着，防止
重写时又犯。

**打个比方**：**老师批改作文后让学生重写**。

学生写完一整首，C 层（乐理审查）检查：段落比例不对？终止式缺失？某段太空？
有问题就列一张"修改意见单"（structural_fixes），然后**重写整首**
（注意是整首重来，不是局部改）。

同时 C 层还会给出**持久禁令**：如果它发现"这一段老是弹某个音域外的音"，
就记下"以后不许弹这个八度"。重写的时候，这些禁令依然生效——
**避免重复犯同一个错误**。

**重写时什么要重置**：动机库、统计基线、和声规划、乐句规划全部重建——
因为结构可能已经变了，旧的和声进行对不上新的段落划分。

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

**打个比方**：把 Transformer 想成一个**很有天赋但没经验的作曲学生**，
ABC 就是配备给他的助教团队：

| 层 | 助教 | 干什么 | 类比 |
|----|------|--------|------|
| **A1** | 结构规划师 | 开工前先定"这曲子几段、每段几小节、什么调、和声怎么走" | 写作文前列提纲 |
| **A2** | 主题管理员 | 找出开头那个"动机"（记忆点），后面负责变形重现 | 记住主旋律，后面变奏用 |
| **A3** | 数据统计员 | 记录每小节的音符密度、休止比例、力度，算出"正常水平"是多少 | 记录学生的答题节奏，判断哪题答得太仓促 |
| **B1** | 纪律委员 | 一票否决：音域外的不许弹、时值溢出的不许写、声部不能交叉 | 硬性规矩，违反直接打回 |
| **B2** | 情绪导演 | 调整"大胆程度"：发展部放开写，终止前收住 | 导演说"这场戏演激烈点" |
| **C** | 批卷老师 | 写完检查乐理对错、算分数、提修改意见 | 交作业后批改 |

**重要认知**：这六层里，**A1/A2/A3 是开工前跑一次或按小节跑**，**B1/B2 在每写一个音
时都在跑**（影响采样），**C 是写完一段或全曲后跑**。开销差别很大。

**另外一个必须知道的事实**：这套引擎设计得很完整，但**实际接线程度参差不齐**
（§6.8 有完整矩阵）。有些模块做好了但没接上（0 调用点），有些接上了但只用了它
一小部分功能。读代码时要注意区分"设计意图"和"实际在跑的东西"。

六层闭环：A 感知（A1 框架/A2 动机/A3 统计）→ Transformer 生成 → B 决策（B1 硬约束/
B2 调参）→ C 评价进化。全局约定：Note_ON 存主音相对半音程 $[-60,60]$；1 position=
0.25 quarter；小节容量 $C=B(\text{ts})$。

### 6.1 A1 框架记忆

**一句话**：按曲式模板把整首曲子的段落、调性、和声、终止式全排好。

**打个比方**：**写作文前先列提纲**。

动笔前先想清楚：这是一首奏鸣曲式，那大概就是"呈示部 35% + 发展部 35% + 再现部 30%"。
发展部要转调（去远一点的地方），结尾要回到主调并给一个完满终止。

**和声进行是查表来的**：每个段落类型配了一套经典和弦进行。比如主题段用
`I - IV - V - I - vi - ii - V - I`（非常标准的古典进行）。最后两小节会被换成
终止式所需的和弦（V-I 等等）。

**"创新预算"（innovation_budget）是什么**：每个段落分配一个"允许发挥的额度"。
发展部给得多（0.35），呈示部给得少（0.10）。这个数字会喂给 B2，
决定那一段的"温度"能有多高。

**曲式模板** `FORM_TEMPLATES`（`planner.py:19-54`），条目=(type, ratio, budget)：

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

**SSF**：推理实际走 `_func_category`（T/SD/D/SDom 分类）→ `_ssf_from_func_id` 加权
模板（与 §2.5 FUNCTION_TEMPLATES 数值一致）。`chord_func_to_ssf`（0/1 二值）仅
`ssf_template='binary'` 时用；`harmony_to_ssf` **0 生产调用点**。

**cadence_ssf_boost**（strength=0.2）：PAC/IAC $s_7{+}{=}\sigma,s_{11}{+}{=}0.75\sigma$；
HC $s_7{+}{=}\sigma$；PC $s_5{+}{=}\sigma$；DC 不变。

**DramaticCurve**：段张力 (t_start,t_end) + peak_pos + smoothness，段内 Cubic Hermite
插值 $H(t)=h_{00}p_0+h_{10}m_0+h_{01}p_1+h_{11}m_1$，$m_0=m_1=(p_1-p_0)\cdot s$；
段边界 crossfade（fade_bars=2）；`get_derivative`=$(c_{b+1}-c_{b-1})/2$。

**build_framework** 每小节注入：`Bar→Tonic→TimeSig→Tempo→Program→Clef(活跃声部)→
FigV(per-voice)→Cad(终止区)→C 个 Position×[Program切换+Voice]`。声部检测：Voice
计数≥3 为活跃。

### 6.2 A2 动机提取与变换

**一句话**：抓住开头那个"记忆点"（动机），把它抽象成一串相对数据，后面用来做变奏。

**打个比方**：**主题与变奏**。

贝多芬《命运》开头"短短短长"，就是那个动机。后面整首交响曲都在变奏它：倒过来弹、
拉长、缩短、移调……但你会听出"还是那个东西"。

A2 干的就是这件事：把动机抽成几组数字——

- **轮廓（contour）**：相邻音的跳进（+2, −1, +4……）
- **节奏（rhythm）**：每个音的相对时值
- **音级（scale_degrees）**：在调里是第几级（do/re/mi……）
- **重心（register_centroid）**：大致在哪个音区
- **地标（landmarks）**：哪几个小节最"重要"（开头、高潮、最有特点的）

**9 种变形手法**：倒影（方向翻转）、逆行（倒着弹）、增值（拉长）、减值（缩短）、
碎片化（只取前一半）、模进（整体移高几度）……

**一个容易误解的地方**："重心"记的是**相对音程的平均值**，不是绝对音高。
因为整首曲子可能转调，记绝对音高会失效。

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

**打个比方**：**仪表盘**。

想象开车有个仪表盘：油量、速度、水温。A3 就是给音乐装的仪表盘——
这一小节塞了 20 个音（太密？），这一小节几乎全休止（太干？），
力度一直很轻（太单调？）。

**基线（baseline）怎么用**：开工前先量一下 seed 的"正常水平"（比如 seed 平均每小节
12 个音）。之后写的时候，如果某小节只有 1 个音，和基线差太远，B2 就会报警。

**时值容量（DurSat）也要盯**：每个声部每小节有固定的时值预算（4/4 是小节 16 格）。
累积超过就溢出了，说明节奏写崩了。

`record_bar`：note_count、density、rest_ratio=$R/\max(1,N+R)$、velocity_mean、
pc_dist（interval%12 归一）、pitch_range。**DurSat**：
$\text{cum}[v]\leftarrow\max(\text{cum}[v],pos)+d$，overflow if cum>$C+2$（**A3 容忍
+2**）；bar_fill_ratio=total/C。`set_baseline` 从 seed 算基线；`get_trend` 最近 8 bar
OLS 斜率；`snapshot_section` 段内均值+标准差。

### 6.4 B1 硬约束

**一句话**：一票否决——违反音乐硬规矩的音，直接在采样前封杀。

**打个比方**：**游戏里的"禁区"**。

不是"建议别这么做"，而是**根本点不出来**。B1 在每一小步都跑，把不允许的选项从
候选里划掉：

- **时值溢出**：这个声部在小节里只剩 2 格了，那所有时值大于 2 的选项全禁掉；
- **声部已满**：连一个 1 格的最低时值都放不下了，那这个声部在这个位置什么都不能弹；
- **非活跃声部**：规划里这个声部不参与，那它的 Voice 标记就该被禁用；
- **C 层禁令**：上次批改时发现"这个音域不该用"，就记住并持续封杀。

**一个诚实的说明**：设计文档里还写了"音域限制""平行五八度禁止""声部交叉禁止"这些
规则，但**代码里其实没有接线**——那些禁令的数据结构建好了，却从来没有被填充过
（§8.2）。实际生效的只有"时值溢出""声部已满""C 层持久禁令"这几条。
平行五八度目前只靠 ContourBias 的软偏置在引导，不是硬禁。

- **Rule 1 duration overflow**：remaining=$C-\max(pos,\text{cum}[v])$，禁 $d>$remaining；
- **Rule 2 note_on_if_full**：$pos+1>C\vee$remaining≤0 → 禁全部 Note_ON（空槽跳过）；
- **Rule 3 bar_if_not_full**：$\forall v:\text{cum}[v]\ge C-1$ 否则禁 Bar——**0 调用点**
  （框架分离后 Bar 由 A1 预插）；
- **ban_inactive_voices**：v∉voice_plan 禁；
- **C→B 持久禁令**：绝对 MIDI→interval $\mathrm{clamp}(pitch-\text{tonic},-60,60)$，
  入 c_feedback_intervals；八度禁令 $\text{oct}=\lfloor(\text{tonic}+iv)/12\rfloor-1$
  越界→−inf。

> **未接线**：out_of_range/extreme_leap/parallel_fifths/parallel_octaves/voice_crossing
> 等集合存在但**从无填充代码**；`VOICE_RANGE` 在仓库中**不存在**（AGENTS.md 失实）。
> 平行/音域硬约束实际仅由 ContourBias 软偏置 + C 层持久禁令承担。

### 6.5 B2 决策调参

**一句话**：根据"现在在曲子的哪个位置、情绪该是什么"，调整采样参数——主要是温度
（大胆程度）。

**打个比方**：**情绪导演**。

同一首曲子不同段落的演法完全不同：呈示部要克制清晰，发展部要放开折腾，
高潮要激烈，结尾要收拢。B2 就是沿途喊话的导演：

- **温区退火**：每段内部自己走一个"冷→热→冷"曲线；
- **终止区降温**：快到终止式时压低温度，别在收尾处乱来；
- **乐句呼吸**：乐句开头和结尾稍稳，中间放开；
- **发展策略**：决定这一段该"原样重复"还是"变形展开"，用哪个变形算子，
  变调多少；
- **情感偏置**：可以传一个"我现在想要多紧张/多温暖"的八维目标，映射成温度。

**一个必须知道的现实**：B2 设计了很多调参输出（密度、不协和容忍度、音域、休止惩罚
……），但**生成循环实际只用到了温度这一项**。其余十几项算出来了却没人读。
而且 `on_bar_complete` 本来设计成"根据统计偏差自动调参"，实际返回的调整永远是空字典
（§8.2）。所以当前 B2 的真实作用 = 温度曲线 + 情感温度。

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

**on_bar_complete**：⚠️ **adjustments 恒为空 dict**——无"统计偏差→调参"规则表；
`get_development_adjustments` 0 调用点。**fatal**：b1_score<0.2 连续 3 bar→
reharmonize；density<0.1 连续 4 bar→abort。**innovation budget**：承认条件
rest≤0.4 ∧ (density>12∨<2) ∧ b1>0.3 ∧ used<budget·bars；surprise=KL(pc_bar‖pc_base)。

**DEVELOPMENT_STRATEGIES**：statement(None,0,.6)/restatement(None,7,.4)/
development(加权随机算子,randint(−5,7),.35)/climax(augmentation,0,.5)/
closing(fragment,0,.15)。⚠️ generate 仅首段调用一次，transpose 被忽略。

**apply_motif_guidance**：boost=$g\cdot5.0$ 加 target[0]，邻域±1,±2 加 $g\cdot2.0$。
⚠️ g 硬编码 0.5；`use_note_on_range` 仅启用邻域扩展，**非音域禁令**。

**ContourBias**：反向 **+0.20**、严格平行 **−0.15**、同向不等 **−0.05**；
平行五八度（cur,prev%12∈{(7,7),(0,0)}）**−1.0**；解决（prev∈{3,4,8,9}∧cur∈{0,5,7}）
**+0.15**（⚠️ +0.10 半音解决分支与 cur 条件互斥，不可达）。

**apply_dramatic_params**：$T=T_0(0.7+0.6t)$，density=3+12t，dissonance=0.05+0.5t 等。
⚠️ generate 只消费 temperature。**apply_affect_bias** 8→13 映射，⚠️ 仅温度生效。

### 6.6 情感计算（AffectCalculator）

**一句话**：把一小节的音乐"翻译"成 8 个情感维度分数（明亮、紧张、稳定、能量、
温暖、深度、动感、收束感）。

**打个比方**：**给音乐测性格**。

就像给人格做测试打分，这个模块给每小节打 8 个分：

- **明亮度**：大调色彩浓不浓（大三度多 = 明亮）
- **紧张度**：不协和音程多不多、重拍上放不放得下
- **稳定性**：调性明确不明确
- **能量**：音多不多、节奏密不密
- **温暖度**：低音区多不多、三六度多不多
- **深度**：固定 0.5（这一维需要段落级信息，目前没实现）
- **动感**：级进多不多 vs 大跳多不多
- **收束感**：这里是不是终止式（PAC 给 0.95，HC 只给 0.25）

**怎么用**：可以指定一个目标情感（"我想要紧张一点"），然后反向映射成采样参数
（主要是温度）。**但目前只接了温度这一项**，8 维算出来其他 12 个参数没人用。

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

**打个比方**：**批卷老师 + 错题本**。

C 层干几件事：

1. **乐理审查**：统计上列出的问题——音域超了、音符太密、声部交叉、
   平行五八度、整小节休止。每一项扣分。
2. **往返验证（roundtrip）**：把生成的 token 渲染成乐谱，再解析回来，
   **逐个音比对**：小节号、拍位、音高、时值是否都对得上。
   （这就是为什么 §2.6 之后要讨论 onset ——早期只比音高和时值，
   音符全挤到同一拍也能"通过"。）
3. **打分**：综合 token 指标和乐理正确性给 0-1 分。
4. **提修改意见**：段落比例不对、缺终止式、某段太空……写成修改单。
5. **写错题本（reward_log）**：把分数记进 JSONL，攒够了可以做 DPO 训练，
   让模型学会"什么样的曲子得分高"。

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

**novelty/diversity**：⚠️ generate 固定 violation_rate=0.05、diversity 恒传 []→**恒 0.3**；
reward_log total_score 恒 0（dict 分支不回填）。

### 6.8 接线状态矩阵

**一句话**：这一节是**"哪些零件真的装上了、哪些只是摆在货架上"的清单**。
读代码前必看，否则会误以为某个功能在跑。

**打个比方**：买了全套健身器材，但有些还没拆包装。这一节就是清点清单。

**三类状态**：

| 状态 | 含义 | 后果 |
|------|------|------|
| ✅ **始终接线** | 没有开关，每次生成都在跑 | 正常发挥作用 |
| 🟡 **开关控制** | 装了，但默认关闭，要显式打开 | 默认行为里不生效 |
| ❌ **0 调用点** | 代码写好了，但没有任何地方调用它 | **完全不起作用**（死代码） |

**一个特别需要注意的坑**：7 个 v0.4.1 新开关虽然接好了，但**CLI 调用 stage3 时根本不
传 `gen_params`**——所以从命令行跑生成，这 7 个开关永远是默认值（全关）。
想用它们目前只能写 Python 脚本直接调 API。这是接线遗漏，记录在 §8.2。

**GenerationParams**：7 个 v0.4.1 bool 开关默认 **False** + ssf_template='weighted' +
enable_a3/enable_c_feedback=True。⚠️ **CLI 两个 stage3 调用点均不传 gen_params**，
开关目前只能由 Python API 打开。

| 开关 | 模块 | 状态 |
|------|------|------|
| use_contour_bias | ContourBias | ✅ 接线 |
| use_motif_guidance | apply_motif_guidance | ✅（g 硬编码 0.5） |
| use_note_on_range | build_note_on_range | ✅（仅邻域） |
| use_dramatic_curve | build_dramatic_curve+apply_dramatic_params | ✅（**form bug 已修**） |
| use_affect_bias | AffectCalculator+apply_affect_bias | ✅（仅温度） |
| use_motif_transform | select_development_action+MotifTransform | ✅（仅首段） |
| use_cadence_boost | cadence_ssf_boost | ✅ |
| ssf_template=binary | chord_func_to_ssf | ✅ |

**始终接线**（无开关）：plan_structure/harmony/phrases、build_framework、A3 baseline/
record_bar、B1 Rule1/2、温区退火、BFeedback fatal/innovation、C 评价/feedback/reward_log。

**0 调用点清单**（生产）：harmony_to_ssf、ban_bar_if_not_full、constraints 三 token 函数、
VOICE_RANGE（不存在）、AffectCalculator 段级聚合、parse_affective_intent、
get_development_adjustments、render_dna_to_guidance、A2DB.find_similar/archive、
A3DB.get_window/compare_to_baseline、voice_count_to_plan 等。

> **v0.4.2 修复**：`use_dramatic_curve` 原引用不在 `_stage3_generate_once` 作用域的
> `form` → 启用即 NameError；已将 form 加入签名并由两处调用点传入（`generate.py:1525,
> 1465,1501`）。

---

## 7 消融试验框架

**一句话**：一套"关掉某个零件，看效果变差多少"的实验装置，用来搞清楚每部分到底有
没有用、有多大用。

**打个比方**：**拆机测试**。

想知道车上某个零件有没有用？把它拆了开着试试。但问题是：

- 拆完可能开不了（所以得准备能跑的替代方案）；
- 拆一次成本很高（训练一次 1.21B 要很久很久）。

所以设计了三档成本的方案：**便宜的快速筛，贵的精确验证**。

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

**打个比方**：**体检报告 + 病历史**。

一份好的技术文档不该只写"我们做得多好"，还要写"哪里有问题、哪里没检查"。
这一章就是干这个的。**如果你要基于这个项目继续做事情，先看这一章**——
能避免踩到已知的坑。

三类内容：

- **§8.1 已验证**：真跑过、真通过了的东西；
- **§8.2 未验证与已知限制**：没检查过的、已知坏掉的（**最重要的一节**）；
- **§8.3 待实施方向**：想好了但还没动手的。

### 8.1 已验证

> **一句话**：真跑过、真通过了的东西。

> **打个比方**：体检报告里"各项正常"的部分。注意"正常"不等于"优秀"——
> 这里说的是**代码逻辑测过了**，不是**生成质量好**。

- **单元测试**：68 个本地通过 + 1 个 torch 执行级测试跳过（test_v042_audit_fixes 5、
  test_time_signature_capacity 28、test_empty_slot_no_rest 8、test_seed_parity 6、
  test_contracts 3、test_presets 11、test_voice_pitch_tracker 7）。
- **变异检验**：拍号修复（qpp 改回旧公式 → 6 测试失败）、空槽修复（恢复凭空 Rest →
  2 测试失败）、form 作用域修复（form 移出签名 → AST 测试失败）均经变异验证非空转。
- **CPU 微型模型**跑通 Stage3、KV cache、侧信道、MusicXML 导出。
- 词表 606、bar_capacity 14 拍号、参数量 1.2107B 经实际实例化/解析核算确认。
- 本文档由 5 个并行只读提取代理逐文件核对公式/常量/行号后撰写；提取中发现的两处
  回归缺陷（position clamp、form 作用域）已修复并补回归测试。

### 8.2 未验证与已知限制

**一句话**：**这一节最重要**。它诚实列出"没检查过的"和"已经知道坏掉的"。

**打个比方**：这是**体检报告里的异常项**。看到这里不要慌，但也不能忽略。

**三条"没验证过"的**：

1. **1.21B 大模型从来没真正跑过完整训练和 GPU 推理**。
   所有验证都是在小模型和单元测试上做的。这意味着所有关于"生成质量"的说法
   都是设计意图，不是实测结果。
2. **v0.4.2 改了词表（574→606），旧数据全部作废**。LMDB 里 160 万个文件的标注
   得重新跑，旧 checkpoint 也加载不了。
3. **织体标注需要至少 4 小节才有效**。如果 seed 只有 1-2 小节，织体提示卡全是 0。

**然后是一份"已知坏掉但还没修"的清单**（挑重点说）：

| 问题 | 后果 |
|------|------|
| 段落标注脚本用的是**旧版 token 编号** | 实际在用"力度记号"当段落边界，段落划分不可信 |
| 复杂度分级脚本也是旧编号 | 课程学习的难度分级可能不准 |
| 声部音高追踪器**不接收框架的声部标记** | 生成区的"声部归属"判断失真，影响对位偏置和情感计算 |
| 关掉 C 反馈会让**段落推进冻结** | 因为推进代码写在开关判断内部 |
| 动机变形**永远选"倒影"** | 因为传了 `bar_in_section=0`，策略表被绕过 |
| B2 的自动调参**永远返回空** | 只有温度曲线在真正起作用 |
| 新奇的多样性分**恒为 0.3** | 因为没传历史记录 |
| reward_log 的分数**恒为 0** | 传了错误的数据类型，没回填 |

完整的清单在下面（技术细节）。**如果只记一件事**：这个系统的核心骨架
（词表、Transformer、框架分离、ABC 的 A 层和 B1 规则）是能跑通的，
但周边一圈"锦上添花"的模块有相当一部分还没真正生效。

**未验证**：
- 正式 1.21B 训练与 GPU 推理**尚未验收**（无 checkpoint/GPU 条件）；
- v0.4.2 词表变更（574→606）使旧 LMDB 语料与 checkpoint 失效，**需全部重标注**；
- 多声部 fig 标注需 4 小节窗口（WINDOW_BARS=4），短 seed fig 侧信道为 0（设计限制）。

**本次架构审查发现并修复的缺陷**：
1. **position_ids clamp(0,15)**（v0.4.2 遗留）：Position 16-31 被压到 15，破坏长拍号
   voice_samepos 判定 → 改 `clamp(0,max_grid_position)`（`model.py:1020-1026`）。
2. **use_dramatic_curve 启用即 NameError**（v0.4.1 接线引入）：`form` 不在
   `_stage3_generate_once` 作用域 → 加入签名并由两处调用点传入（`generate.py:1525`）。

**审查发现但未修复的缺陷/限制**（记录待排期）：
- **annotate_sections_v2 硬编码 token ID 陈旧**（grid-16 时代）：Repeat/Jump 集合落在
  Dynamic 区、Note_ON 密度范围 197-317 错位 → Tier1 实际由力度记号触发；section type
  为 `(s%22) or 14` 循环占位符，非语义类型。
- **classify_complexity 仍按 grid=16 建表**且读 `.tokens` 文件非 LMDB，与现行数据不匹配。
- **VoicePitchTracker 不接收框架 Voice/Position token** → 生成区 bar_summary 声部归属失真。
- **enable_c_feedback=False 冻结段推进**（段推进代码在门控块内部）。
- **motif_transform 策略选择被 bar_in_section=0 固定为 inversion**（progress=0<0.1 恒选
  statement，transform=None→fallback inversion），DEVELOPMENT_STRATEGIES 权重表被绕过。
- **BFeedback.on_bar_complete 的 adjustments 恒空**（无规则表），apply_adjustments 通路死代码。
- **diversity 恒 0.3、reward_log total_score 恒 0**（generate 传 dict 不回填）。
- **ContourBias +0.10 半音解决分支不可达**（与 cur∈{0,5,7} 条件互斥）。
- **B1 音域/平行硬禁令未接线**（集合从无填充，VOICE_RANGE 不存在）；实际仅 ContourBias
  软偏置 + C 持久禁令。
- **tighten_recap 的 temperature_zone 从未被读取**（apply_zone_temperature 用硬编码系数）。
- **PDMX position 无拍号容量钳位**；fast_converter 文件级入口默认 grid=16 与类默认 32 不一致。
- **parser `_measure_duration_ticks` 引用循环残留对象**；onset/duration 两次 beat_unit 抵消
  （最终恒 quarterLength，注释 6/8→0.75 实为 0.5）。
- **sec↔ssf 循环依赖**：sections_v2 覆写 sec 后需重跑 ssf 才对齐。
- **run_full_annotation.sh 为旧文件版 CLI**，与现行 LMDB 脚本不兼容。

### 8.3 待实施方向

**一句话**：想好了但还没动手的两件事。

**① Voice 槽让模型自己决定（方向 A）**

**打个比方**：现在是"老师提前在每个空位画好格子说这里可能填"，结果画了太多格子
（每小节 64 个，实际只用十几个）。更好的做法是**让学生自己决定哪里需要新格子**。

难点在于：老师提前画格子是因为"不知道学生会写多长"，而学生自己画格子需要模型
学会"什么时候该换声部"——它训练时其实学过（Voice 不在屏蔽列表里），只是生成时
被框架接管了。

**为什么不能只改 A1**：A1 再聪明也猜不到模型下一秒要写什么。如果 A1 说"这里女高音
该发声"，模型偏不发声，那个标记还是空的。所以必须把决定权交回模型。

**② 拍号截断（已修完，留档说明）**

以前长拍号（6/4、4/2、12/8）的小节后半段会被丢掉。原因是公式把"格子宽度"和
"格子数量"绑死了，隐含假设"每小节都是 4 拍"。修法是拆开：**格子宽度固定为十六分
音符，格子数量按拍号算**。

**这里有个值得记的教训**：我一开始误判成"只要把格子数量调大就行"，改了一轮才
发现公式本身有耦合，全部回滚重做。文档里保留这段是为了提醒后来者：
**看到"截断"问题，先检查是不是有隐含的容量假设**。

**Voice 槽由模型自主生成（方向 A）**：当前 A1 给每 position 每声部预插 Voice 标记
（59/小节），训练侧仅 7.8/小节（7.6×），空槽连续标记是分布外形态。A1 无法预知采样结果，
故拍级规划治不了根；方向 A 把 Voice 交回模型（模型训练时学过预测 Voice，不在
TokenLossMask）。详见 ROADMAP。层次 1（空槽不补 Rest）已修正确性，方向 A 解决分布对齐。

**拍号截断已修复（v0.4.2-fix2）**：position 固定十六分（qpp=0.25），grid_size 只管词表，
小节容量按拍号算（bar_capacity），14 个拍号不再截断。旧公式 qpp=4/grid 隐含"一小节=4
quarter"使长拍号无论 grid 多大都截断；该误判曾导致一次回滚，详见 ROADMAP。

---

## 附录 A 符号表

**用途**：读正文时遇到不认识的符号，来这里查。**不需要通读**。

| 符号 | 含义 | 典型值/形状 |
|------|------|-----------|
| $V$ | 词表大小 | 606 |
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
| `vocab_size` | 606 | 模型认得 606 个"词" |
| `d_model` | 2048 | 每层内部向量的宽度 |
| `n_layers` | 24 | 叠了 24 层 |
| `max_seq_len` | 4096 | 一次最多处理 4096 个词（约 11 小节） |
| `lr` | 1.5e-4 | 学习步伐，很保守 |

**ModelConfig**（`config.py`）：

| 参数 | 默认 | 参数 | 默认 |
|------|------|------|------|
| vocab_size | 606 | d_model | 2048 |
| n_layers | 24 | n_heads | 32（$d_h$=64） |
| d_ff | 8192 | max_seq_len | 4096 |
| dropout | 0.15 | rope_theta | 10000 |
| gradient_checkpointing | True | behavior_version | 1 |
| max_measures | 256 | max_sections | 64 |
| n_section_types | 22 | max_measures_in_section | 32 |
| ssf_dim | 12 | n_voice_ids | 5 |
| n_fig_types | 12 | n_cadence_types | 6 |
| n_func_types | 5 | dur_sat_buckets | 33 |
| sec_bias α/β/γ/δ | 0.5/0.15/0.05/0.2 | sec_bias_param_max | 2.0 |
| sec_bias_decay_len | 16 | voice_same/samepos | 0.3/0.1 |
| attn_logit_cap | 0.0（禁用） | num_mtp_heads | 0 |
| sec_loss_weight | 0.03 | ssf_loss_weight | 0.1（tonic 1.0/local 0.5） |

18 个 use_* flag 默认 True，除 `use_circular_ssf_loss=False`、
`use_cadence_contrastive=False`。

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
| 1 | **SSF 滑动半音阶场** | 最基础的调性观测，控制和声进行 | 待重构（见 §8.2） |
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

**未确认的推断**：`direction` 单位为弧度，暗示温度可能作半径、方向作极角、
张力作高度，即柱坐标 $(r,	heta,z)$。**这只是从字段名推测，未经证实**——
实现前必须先向理论原作者或有相关资料的人确认轴定义。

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
| 内容 | 在响音符的 12 维音级分布 | 和弦的三维色彩坐标 |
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

GPT 建议引入「和声运动轨迹」：不只给静态和声状态，还要给变化率。落到本项目
就是 SSF 的逐帧差分：

$$\Delta\text{SSF}[t] = \text{SSF}[t] - \text{SSF}[t-\text{lag}]$$

但在把它喂给模型之前，必须回答一个**不需要训练**就能回答的问题：

> Δ 到底有没有独立信息？还是会退化成 SSF 的冗余副本，或几乎恒为零？

这直接决定「值不值得增加输入维度」。分析脚本：`scripts/analyze_ssf_delta.py`。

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

**为什么 `t-1` 不行**：SSF 是**累积分布**，相邻帧只在「有新音加入」时才变化。
其余时间 Δ 恒为零——这个特征大部分时间在告诉模型「没变化」，信息密度极低。

**为什么 `t-4` 最好**：同时满足三个条件
1. 全零行从 72.5% 降到 12.5%，绝大部分帧都有信息
2. 与 SSF 相关仍只有 0.342（`t-8`/`t-16` 涨到 0.42 开始冗余）
3. 一拍是音乐上有意义的单位：「和这一拍相比，和声重心移动了多少」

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

**后半部分必须有训练好的模型才能验证。** 这也是为什么本阶段只做分析、
不实现接入——在无模型条件下强行接入，无法判断收益。

### 复现方式

```bash
PYTHONPATH=. python3 scripts/analyze_ssf_delta.py
```

脚本输出五项：冗余性、稀疏性、三粒度区分度、结构敏感性、lag 扫描。

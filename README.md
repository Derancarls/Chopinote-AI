# Chopinote-AI

> Give it a few bars — it finishes the piece.
> 给它几个小节，它还你一首完整的乐曲。

Chopinote-AI is a **decoder-only Transformer** (configurable up to 1.21B parameters; **that scale has never been fully trained or run on GPU** — all measured results are on a CPU micro model, see ARCHITECTURE.md §8.2) that composes classical piano music in the style of your input. Feed it the first few measures of a piece (MusicXML), and it generates a stylistically coherent continuation — with structural awareness of musical form, tonal harmony via SSF encoding, and a six-layer ABC cognitive engine for real-time quality control.

Output is standard MusicXML, editable in MuseScore, Finale, Sibelius, or any notation software.

Chopinote-AI 是一个 **decoder-only Transformer**（12.1 亿参数），能根据输入的音乐片段续写出风格一致的作品。给它几个小节（MusicXML 格式），它就能生成结构完整、和声合理、声部清晰的古典钢琴音乐。输出为标准 MusicXML，可直接在 MuseScore、Finale、Sibelius 等制谱软件中编辑。

---

<div align="center">

**[[English](#english)] [[中文](#中文)]**

</div>

---

# English

## Why Chopinote-AI?

Most music generation models treat composition as a pure sequence prediction problem. Chopinote-AI takes a different approach — it embeds **music theory as first-class architectural priors** rather than hoping the model learns them implicitly.

### 1. SSF (Sliding Scale Field) — Continuous Tonal Encoding

Instead of discrete key/chord tokens, Chopinote-AI uses a **36-dimensional tonic-anchored chroma field** — three granularities × 12 semitones (TonicField / LocalField / BeatField) — that continuously represents harmonic context. Since v0.4.2 it is a **causal cumulative sliding field**: position *t* only depends on tokens x[0..t], and each granularity is a duration-weighted probability distribution accumulated from its own boundary (section / bar / beat) to the current cursor. Modulation, chromaticism, and harmonic ambiguity are encoded naturally as continuous vectors — no discrete vocabulary needed.

```mermaid
flowchart TB
    NT["Notes in sounding window"] --> TF["TonicField<br/>12 semitones · section start → cursor"]
    NT --> LF["LocalField<br/>12 semitones · bar start → cursor (absolute)"]
    NT --> BF["BeatField<br/>12 semitones · beat start → cursor"]
    TF --> CAT["concat → 36-dim SSF"]
    LF --> CAT
    BF --> CAT
    CAT --> PROJ["ssf_proj Injection<br/>Linear(36, d_model)"]
    PROJ --> RECON["SSFReconstructionHead<br/>Auxiliary MSE Regression"]
```

| Field | Scope | Content | Where it is computed |
|-------|-------|---------|----------------------|
| **TonicField** | Section-level | 12-semitone duration-weighted distribution, tonic-anchored at position 0, accumulated from section start to the current token | On the fly (training & inference) |
| **LocalField** | Bar-level | 12-semitone **absolute** distribution from bar start to the current token (not a delta) | On the fly |
| **BeatField** | Beat-level | 12-semitone distribution from beat start to the current token | On the fly |

**Training and inference share one implementation**: `dataset.py::_build_ssf_causal` and `generate.py::_build_inference_conditioning` both call `scripts/generate_ssf.py::compute_ssf_causal` (v0.4.2-fix9~fix11). SSF is no longer read from the LMDB `ssf` key during training; the annotation pipeline still writes it for audit and func/cadence derivation.

**Key insight**: The tonic is ALWAYS at position 0 of each 12-semitone block. A C-major chord and a G-major chord in the key of C are different points in the same continuous space — the model naturally learns their relationship through MSE regression on the 36-dim field, rather than treating them as unrelated discrete symbols.

### 2. Eight-Voice Line Assembly

Eight voice slots (`<Voice 0>` ~ `<Voice 7>`) modeled with per-voice identity, replacing discrete Program tokens with 43 Program × 4 subtracks + 8 Voice tokens. A slot is **one original voice line** (MusicXML `(part, voice)`; MIDI/PDMX heuristic) — not a pitch rank — so chords stay whole and melodies are not fragmented.

```mermaid
flowchart LR
    V0["&lt;Voice 0&gt; line 0 (highest)"] --> N0["Notes..."]
    N0 --> V1["..."]
    V1 --> N1["Notes..."]
    N1 --> V7["&lt;Voice 7&gt; line 7 (lowest)"]
```

| Mechanism | Role |
|-----------|------|
| **Voice Embedding** | Per-voice identity (zero-init for training stability) |
| **Voice Bias** | Same-voice history attraction + same-position cross-voice coordination |
| **Voice Count Embedding** | Number of active voices per bar |

### 3. ABC Engine — Six-Layer Cognitive Architecture

The core innovation: a **perception → generation → decision → evolution** pipeline where the Transformer is the central generation engine, surrounded by three cognitive groups: **A** (A1/A2/A3 perception), **B** (B1/B2 decision), and **C** (C1/C2 evolution).

```mermaid
flowchart TB
    SEED[("Seed Input<br/>MusicXML")]

    subgraph A["A — Perception Layer"]
        direction LR
        A1["A1<br/>Framework Memory<br/>Structure + Harmony Plan"]
        A2["A2<br/>Motif Extraction<br/>DNA + Landmarks"]
        A3["A3<br/>Statistical Profiling<br/>Density + Trends"]
    end

    subgraph CORE["Core — Transformer Decoder"]
        direction TB
        INJ["Field Injection<br/>SSF + Voice + Figuration + Cadence + DurSat"]
        TRANS["Autoregressive Token Generation<br/>RoPE · QK-Norm · Section Bias · Flash Attention"]
    end

    subgraph B["B — Decision Layer"]
        direction LR
        B1["B1<br/>Hard Constraints<br/>Logit Masks"]
        B2["B2<br/>Parameter Tuning<br/>Temperature Zones"]
    end

    subgraph C["C — Evolution Layer"]
        direction LR
        C1["C1<br/>MusicXML Review<br/>Theory Rules"]
        C2["C2<br/>DPO Preference Learning<br/>opt-in, default off"]
    end

    OUT[("Output<br/>MusicXML")]

    SEED --> A1
    SEED --> A2
    SEED --> A3

    A1 -->|"SSF Fields"| INJ
    A2 -->|"Motif DNA"| TRANS
    A3 -->|"Baseline Stats"| B1

    INJ --> TRANS
    TRANS -->|"Token Logits"| B1
    B1 -->|"Filtered Logits"| B2
    B2 -->|"Sampled Token"| TRANS
    B2 -->|"Complete Sequence"| C1

    C1 -->|"Score + Fixes"| C2
    C1 --> OUT
    C2 -.->|"DPO Gradient<br/>(opt-in)"| TRANS
    C2 -.->|"Parameter Feedback"| B2
```

The Transformer sits at the **center** of the ABC Engine — it is the generation engine, not the whole system. A perceives and plans, B constrains and tunes, C reviews and evolves. The Transformer generates autoregressively, with SSF/voice/figuration/cadence fields injected at every layer, while B1 applies logit-level bans in real time.

| Layer | Subsystem | Function |
|-------|-----------|----------|
| **A1** | Framework Memory | Section planning (sonata, binary, theme-variations, free), harmonic progression templates, SSF field pre-computation via `harmony_to_ssf()` |
| **A2** | Motif Extraction | Seed motif DNA (contour, rhythm, register), landmark detection, motif transformation ops (invert, fragment, diminish) |
| **A3** | Statistical Profiling | Baseline per-bar density/rest_ratio, section snapshots, trend detection, duration tracking (DurSat) |
| **B1** | Hard Constraints | Voice range (instrument pitch limits), parallel fifths/octaves, voice crossing, duration overflow guard, note density caps |
| **B2** | Parameter Tuning | Temperature zone annealing (cold→hot→cold per section), innovation budget tracking, fatal signal detection |
| **C** | Evolution | MusicXML legality check, comprehensive theory evaluation, token↔XML cross-modal comparison; DPO preference pairs → LoRA (opt-in: `dpo_enabled=False` by default, enable with `--dpo-enabled`) |

### 4. How Generation Works — End-to-End Pipeline

```mermaid
flowchart LR
    subgraph "1. Input"
        MX["MusicXML Seed"]
    end

    subgraph "2. Tokenize"
        REMI["REMI Tokenizer"]
    end

    subgraph "3. ABC Perceive"
        A1["A1: Plan Structure"]
        A2["A2: Extract Motifs"]
        A3["A3: Profile Stats"]
    end

    subgraph "4. Generate"
        GEN["Transformer<br/>Autoregressive<br/>Token-by-Token"]
    end

    subgraph "5. ABC Decide"
        B1["B1: Ban Invalid Tokens"]
        B2["B2: Tune Temperature"]
    end

    subgraph "6. ABC Evolve"
        C1["C: Review and Score"]
    end

    subgraph "7. Render"
        RENDER["REMI to MusicXML"]
    end

    subgraph "8. Output"
        OUT["Complete Piano Score<br/>MuseScore / Finale / Sibelius"]
    end

    MX --> REMI
    REMI --> A1
    REMI --> A2
    REMI --> A3
    A1 --> GEN
    A2 --> GEN
    A3 --> GEN
    GEN <-->|"logit bans + temperature"| B1
    B1 --> B2
    B2 --> GEN
    GEN --> C1
    C1 -->|"pass"| RENDER
    C1 -->|"fail, retry"| GEN
    RENDER --> OUT
```

### 5. Section-Aware Attention — Musical Form as Learned Bias

Four complementary biases encode the formal structure of music directly into the attention mechanism:

```mermaid
flowchart LR
    A["α Same-Section Boost<br/>Tokens in same section<br/>attend more strongly"]
    B["β Bar-Distance Decay<br/>Nearby bars<br/>matter more"]
    G["γ Section-Type Affinity<br/>Similar section types<br/>attend to each other"]
    D["δ Boundary Reset<br/>Attention resets<br/>at section boundaries"]
```

Each bias is a scalar learned parameter, added to the pre-softmax attention scores. During training, biases are **recomputed inside gradient checkpointing** — only the compact raw section data is checkpointed rather than the full attention bias tensor, dramatically reducing VRAM across all layers.

### 6. Explicit Musical Feature Injection

Instead of treating all tokens equally, Chopinote-AI injects domain-specific features at precise positions:

| Feature | Injection Point | Encoding |
|---------|----------------|----------|
| **SSF Field** | All positions (hidden state) | 36-dim (3 granularities × 12) causal chroma vector projected into hidden state |
| **Voice Identity** | Voice token positions | Per-voice embedding (8 slots + none) |
| **Figuration** | Figuration token positions | Per-texture embedding (11 piano textures + none) |
| **Cadence** | Cadence token positions | Per-cadence embedding (5 types + none) |
| **DurSat** | Position token positions | Per-saturation-bucket embedding (33 buckets, 0..32) |
| **Measure Position** | All positions | Position-within-section embedding |
| **Functional Harmony** | Section/Bar/Beat | Three-granularity parallel embeddings |

All feature embeddings are **zero-initialized** — they start as identity and gradually learn their semantics, preventing training instability at initialization.

### 7. Figuration Encoding — 11 Piano Textures

Piano-specific figuration types are explicitly encoded rather than left for the model to infer. Each is emitted per voice as `<FigV{voice} {type}>`:

```
Block chords  ·  Alberti bass  ·  Arpeggio  ·  Stride  ·  Octave tremolo
Walking bass  ·  Countermelody  ·  Pedal point  ·  Waltz
Broken octave  ·  Tremolo
```

### 8. Cadence Awareness — 5 Types

Five cadence types with dedicated embedding and zone-based SSF boost near cadence positions:

| Type | Description |
|------|-------------|
| **PAC** | Perfect Authentic Cadence (V → I, both in root position, tonic in soprano) |
| **IAC** | Imperfect Authentic Cadence (V → I, non-root or non-tonic soprano) |
| **HC** | Half Cadence (ends on V) |
| **DC** | Deceptive Cadence (V → vi) |
| **PC** | Plagal Cadence (IV → I) |

### 9. DurSat (Duration Saturation)

Per-voice cumulative duration tracking prevents rhythmic overflow. Each voice independently tracks its remaining beat capacity within the semiquaver grid, encoded as saturation buckets and injected at Position token positions. B1 hard constraints block any Duration token that would exceed the grid capacity.

### 10. Multi-Task Training

Three loss terms guide the model beyond next-token prediction:

```mermaid
flowchart LR
    HIDDEN["Hidden State"] --> LM["LM Head<br/>Next-Token CE Loss"]
    HIDDEN --> SEC["SectionPredictionHead<br/>Tonic MSE + Type CE"]
    HIDDEN --> SSF["SSFReconstructionHead<br/>36-dim MSE"]
```

| Task | Head | Purpose |
|------|------|---------|
| Next-token prediction | LM Head (weight-tied with embedding) | Note fluency and style |
| Section type + tonic | SectionPredictionHead | Formal structure awareness |
| SSF reconstruction | SSFReconstructionHead | Chroma field understanding |

### 11. Memory-Efficient Design

| Technique | Benefit |
|-----------|---------|
| **RoPE** | Fast position encoding, cache-friendly |
| **QK-Norm** + per-head scaling | Prevents attention logit explosion |
| **Bias recompute in checkpoint** | Raw data checkpointed instead of full bias tensors, massive VRAM savings |
| **FP8 Linear** | Blackwell-native FP8 inference |
| **BF16 autocast** | No GradScaler needed |
| **Flash / Efficient Attention** | SDPA backends with 4D mask support |

---

## Token Vocabulary (v0.4.5 vocabulary, 654 tokens; v0.4.2 fixed position to a sixteenth note and raised grid 16→32; v0.4.5 raised voice slots 4→8)

| Category | Count | Details |
|----------|-------|---------|
| Special | 4 | PAD, BOS, EOS, MASK |
| Structure | 23 | Bar, SecSum, 21 section types (exposition, development, theme1, …) |
| Tonic | 12 | `<Tonic C>` ~ `<Tonic B>` |
| Voice | 8 | `<Voice 0>` ~ `<Voice 7>` voice slots |
| Position | 32 | Fixed sixteenth-note positions (bar capacity follows the meter) |
| Note_ON | 121 | Tonic-relative intervals −60 ~ +60 |
| Velocity | 8 | Velocity levels |
| Duration | 32 | Sixteenth-note units (1–32) |
| Program | 172 | 43 programs × 4 subtracks |
| TimeSig | 14 | Time signatures |
| Tempo | 22 | Tempo markings |
| Figuration | 88 | Per-voice `<FigV0 …>` ~ `<FigV7 …>` (11 types each) |
| Cadence | 6 | 5 types + none |
| Markings | 44 | Clef, dynamic, hairpin, articulation, ornament, pedal, slur |
| Other | 68 | Rest, Beat, Tuplet, Octave, Arpeggio, Bass, Repeat, Jump, GraceNote |

**Not used**: Key tokens, Anticipate tokens, Chord (func/7th/Inv) tokens, unused Program tokens — replaced by SSF, Voice, Tonic, Figuration, Cadence.

---

## Model Specs

| Parameter | Value |
|-----------|-------|
| Parameters | 1.21B at default config (instantiation-counted; not a trained/verified model) |
| Layers | 24 |
| Attention heads | 32 |
| d_model | 2048 |
| d_ff | 8192 |
| Vocab size | **654** |
| Context length | 4096 tokens |
| Position encoding | RoPE |
| Precision | BF16 training, FP8/BF16 inference |

---

## Quick Start

```bash
# Install
pip install -e .

# Continue a piece
chopin checkpoints/step_N.pt input.musicxml -o output.musicxml

# Generate multiple variants
chopin checkpoints/step_N.pt input.musicxml -n 5

# Custom config with style preset
chopin checkpoints/step_N.pt input.musicxml --config my_cfg.yaml --max-bars 64

# Benchmark: offline end-to-end demo (synthetic seeds + baselines + report)
python -m chopinote_bench demo --out /tmp/bench-demo --n-seeds 8
```

---

## Benchmark — Chopinote Bench

**A model-agnostic, multi-dimensional, reproducible benchmark for symbolic music
continuation.** All public metrics are defined on the **MusicXML score layer** —
they do not depend on the REMI tokenizer or any model internals, so any system
that emits MusicXML can submit.

- **Multi-dimensional, never a single score**: L1 legality (hard gate) /
  L2 distribution fidelity (JS divergence + discriminative AUC) /
  L3 theory rules / L4 seed relationship / L5 LLM-as-Judge
- **Reproducible**: deterministic seed sampling (version + salt + sha256),
  sampling params and code commit recorded in every submission
- **Honest**: missing reference corpus → `available: false`; failed samples are
  reported as a failure rate, never folded into the mean as zeros

See [`chopinote_bench/README.md`](chopinote_bench/README.md) for the protocol,
metric definitions and CLI; data assets live under [`benchmarks/`](benchmarks/README.md).

---

## Key Design Documents

| Document | Topic |
|----------|-------|
| `docs/ARCHITECTURE.md` | System architecture specification (paper-style, per-module math) |
| `docs/ROADMAP.md` | Full roadmap, dependency topology, current status |
| `docs/known_issues_v0.4.0.md` | Known issues |

Per-component design notes (SSF encoding, voice slicing, figuration, cadence, DurSat, framework/content separation, curriculum) are not tracked in this repository. The sections above summarise the current implementation.

---

# 中文

## 为什么选择 Chopinote-AI？

大多数音乐生成模型将作曲视为纯序列预测问题。Chopinote-AI 走了一条不同的路——它将**音乐理论作为一等架构先验**嵌入模型，而不是指望模型隐式地学会它们。

### 1. SSF（滑动音阶场）—— 连续调性编码

Chopinote-AI 用 **36 维主音锚定半音场**（三粒度 × 12 半音：TonicField / LocalField / BeatField）替代离散的调性/和弦 token，连续表示和声语境。v0.4.2 起为**因果累积滑动场**：位置 *t* 只依赖 x[0..t]，三路均为「从本级边界（段 / 小节 / 拍）累积到当前光标」的时值加权概率分布。转调、半音化和和声模糊性自然地编码为连续向量——无需离散词表。

```mermaid
flowchart TB
    NT["在响窗口内的音符"] --> TF["TonicField<br/>12 半音 · 段首 → 光标"]
    NT --> LF["LocalField<br/>12 半音 · 小节首 → 光标（绝对值）"]
    NT --> BF["BeatField<br/>12 半音 · 拍首 → 光标"]
    TF --> CAT["拼接 → 36 维 SSF"]
    LF --> CAT
    BF --> CAT
    CAT --> PROJ["ssf_proj 注入<br/>Linear(36, d_model)"]
    PROJ --> RECON["SSFReconstructionHead<br/>辅助 MSE 回归"]
```

| 场 | 作用域 | 内容 | 计算时机 |
|---|--------|------|----------|
| **TonicField** | 段落级 | 12 半音时值加权分布，主音固定在位置 0，段首累积到当前 token | 训练/推理现场计算 |
| **LocalField** | 小节级 | 12 半音**绝对值**分布（小节首累积到当前 token，**非增量**） | 训练/推理现场计算 |
| **BeatField** | 节拍级 | 12 半音分布（拍首累积到当前 token） | 训练/推理现场计算 |

**训练与推理共用同一实现**：`dataset.py::_build_ssf_causal` 与 `generate.py::_build_inference_conditioning` 都调用 `scripts/generate_ssf.py::compute_ssf_causal`（v0.4.2-fix9~fix11）。训练不再读 LMDB 的 `ssf` 键；标注管线仍写该键供审计与 func/cadence 推导。

**核心洞察**：主音永远在每个 12 半音块的位置 0。C 大调中的 C 大三和弦和 G 大三和弦是同一连续空间中的不同点——模型通过对 36 维场的 MSE 回归自然学习它们的关系，而不是把它们当作无关的离散符号。

### 2. 八声部线装配

八个声部槽（`<Voice 0>` ~ `<Voice 7>`）通过声部身份显式建模，离散 Program token 被 43 Program × 4 子轨 + 8 个 Voice token 替代。槽位 = **一条原谱声部线**（MusicXML `(part, voice)`；MIDI/PDMX 走启发式），不是音高排名 —— 和弦不会被拆开，旋律线不会被切碎。

```mermaid
flowchart LR
    V0["&lt;Voice 0&gt; 线 0（最高）"] --> N0["音符序列..."]
    N0 --> V1["..."]
    V1 --> N1["音符序列..."]
    N1 --> V7["&lt;Voice 7&gt; 线 7（最低）"]
```

| 机制 | 作用 |
|------|------|
| **Voice Embedding** | 每声部独立身份嵌入（零初始化以保证训练稳定性） |
| **Voice Bias** | 同声部历史吸引力 + 同位置跨声部协调 |
| **Voice Count Embedding** | 每小节活跃声部数 |

### 3. ABC 认知引擎 — 六层认知架构

核心创新：**感知 → 生成 → 决策 → 进化** 流水线，Transformer 是中心的生成引擎，被三组认知层环绕：**A**（A1/A2/A3 感知）、**B**（B1/B2 决策）、**C**（C1/C2 进化）。

```mermaid
flowchart TB
    SEED[("种子输入<br/>MusicXML")]

    subgraph A["A — 感知层"]
        direction LR
        A1["A1 框架记忆<br/>段落规划 + 和声进行"]
        A2["A2 动机提取<br/>动机DNA + 地标检测"]
        A3["A3 统计画像<br/>密度 + 趋势跟踪"]
    end

    subgraph CORE["核心 — Transformer 解码器"]
        direction TB
        INJ["场注入<br/>SSF + 声部 + 织体 + 终止式 + DurSat"]
        TRANS["自回归 Token 生成<br/>RoPE · QK-Norm · 段落偏置 · Flash Attention"]
    end

    subgraph B["B — 决策层"]
        direction LR
        B1["B1 硬约束<br/>Logit 屏蔽"]
        B2["B2 参数调谐<br/>温区退火"]
    end

    subgraph C["C — 进化层"]
        direction LR
        C1["C1 MusicXML 审查<br/>理论规则评价"]
        C2["C2 DPO 偏好学习<br/>opt-in，默认关"]
    end

    OUT[("输出<br/>MusicXML")]

    SEED --> A1
    SEED --> A2
    SEED --> A3

    A1 -->|"SSF 场"| INJ
    A2 -->|"动机DNA"| TRANS
    A3 -->|"基线统计"| B1

    INJ --> TRANS
    TRANS -->|"Token Logits"| B1
    B1 -->|"过滤后 Logits"| B2
    B2 -->|"采样 Token"| TRANS
    B2 -->|"完整序列"| C1

    C1 -->|"评分 + 修复"| C2
    C1 --> OUT
    C2 -.->|"DPO 梯度<br/>（opt-in）"| TRANS
    C2 -.->|"参数反馈"| B2
```

Transformer 位于 ABC 引擎的**中心**——它是生成引擎，而非整个系统。A 感知并规划，B 约束并调参，C 审查并进化。Transformer 逐 token 自回归生成，SSF/声部/织体/终止式场在每一层注入，B1 实时施加 logit 级屏蔽。

| 层 | 子系统 | 功能 |
|----|--------|------|
| **A1** | 框架记忆 | 段落规划（奏鸣曲式/二段体/主题变奏/自由），和声进行模板，SSF 场预计算（`harmony_to_ssf()`） |
| **A2** | 动机提取 | 种子动机 DNA（轮廓/节奏/音区），地标检测，动机变换（倒影/片段/减值） |
| **A3** | 统计画像 | 基线逐 bar 密度/休止比，段快照，趋势检测，时值饱和度跟踪（DurSat） |
| **B1** | 硬约束 | 声部音域限制，平行五八度禁止，声部交叉检测，时值溢出防护，音符密度上限 |
| **B2** | 参数调谐 | 温区退火（段内冷→热→冷），创新预算控制，致命信号检测 |
| **C** | 进化层 | MusicXML 合法性检查，全面理论规则评价，Token↔XML 跨模态比对；DPO 偏好对收集 → LoRA（opt-in：`dpo_enabled=False` 默认关，`--dpo-enabled` 开启） |

### 4. 端到端生成流水线

```mermaid
flowchart LR
    subgraph "1. 输入"
        MX["MusicXML 种子"]
    end

    subgraph "2. 分词"
        REMI["REMI 分词器"]
    end

    subgraph "3. ABC 感知"
        A1["A1 规划结构"]
        A2["A2 提取动机"]
        A3["A3 画像统计"]
    end

    subgraph "4. 生成"
        GEN["Transformer<br/>自回归逐 Token 生成"]
    end

    subgraph "5. ABC 决策"
        B1["B1 屏蔽非法 Token"]
        B2["B2 调节温度"]
    end

    subgraph "6. ABC 进化"
        C1["C 审查与评分"]
    end

    subgraph "7. 渲染"
        RENDER["REMI → MusicXML"]
    end

    subgraph "8. 输出"
        OUT["完整钢琴乐谱<br/>MuseScore / Finale / Sibelius"]
    end

    MX --> REMI
    REMI --> A1
    REMI --> A2
    REMI --> A3
    A1 --> GEN
    A2 --> GEN
    A3 --> GEN
    GEN <-->|"logit 屏蔽 + 温度调节"| B1
    B1 --> B2
    B2 --> GEN
    GEN --> C1
    C1 -->|"通过"| RENDER
    C1 -->|"不通过，重试"| GEN
    RENDER --> OUT
```

### 5. 段落感知注意力 — 曲式结构作为学习偏置

```mermaid
flowchart LR
    A["α 同段增强<br/>同段落内 token<br/>互相加强注意力"]
    B["β 小节距离衰减<br/>近的小节<br/>比远的更重要"]
    G["γ 段类型亲和<br/>相似段落类型<br/>互相注意"]
    D["δ 边界重置<br/>注意力在段落<br/>边界处重置"]
```

四个偏置在梯度检查点内**从原始数据重建**——checkpoint 只存紧凑的原始结构数据而非完整的注意力偏置张量，大幅节省显存。

### 6. 显式音乐特征注入

与将所有 token 同等对待不同，Chopinote-AI 在精确位置注入领域特定特征：

| 特征 | 注入位置 | 编码 |
|------|---------|------|
| **SSF 场** | 所有位置（隐藏状态） | 36 维（三粒度 × 12）因果半音向量投影到隐藏状态 |
| **声部身份** | Voice token 位置 | 每声部嵌入（8 槽 + 无） |
| **织体** | Figuration token 位置 | 每织体嵌入（11 类钢琴织体 + 无） |
| **终止式** | Cadence token 位置 | 每终止式嵌入（5 类 + 无） |
| **DurSat** | Position token 位置 | 每饱和度桶嵌入（33 桶，0..32） |
| **小节位置** | 所有位置 | 段内小节位置嵌入 |
| **功能化和声** | 段/小节/节拍 | 三粒度并行嵌入 |

所有特征嵌入**零初始化**——从恒等映射开始逐步学习语义，避免训练初期不稳定。

### 7. 十一类钢琴织体显式编码

每类按声部输出为 `<FigV{声部} {类型}>`：

```
柱式和弦 · 阿尔贝蒂低音 · 琶音 · 跨步低音 · 八度震音
行走低音 · 对位旋律 · 持续音 · 圆舞曲
分解八度 · 震音
```

### 8. 五类终止式感知

| 类型 | 说明 |
|------|------|
| **PAC** | 完满正格终止（V → I，均为根音位置，女高为主音） |
| **IAC** | 不完满正格终止 |
| **HC** | 半终止（停在 V） |
| **DC** | 伪终止（V → vi） |
| **PC** | 变格终止（IV → I） |

### 9. DurSat 时值饱和度

每声部独立追踪剩余时值容量，以饱和度桶编码在 Position token 位置注入。B1 硬约束阻止任何会导致时值溢出的 Duration token。

### 10. 多任务训练

三个损失项引导模型超越单纯的下一 token 预测：

```mermaid
flowchart LR
    HIDDEN["隐藏状态"] --> LM["LM Head<br/>下一Token CE 损失"]
    HIDDEN --> SEC["SectionPredictionHead<br/>主音 MSE + 类型 CE"]
    HIDDEN --> SSF["SSFReconstructionHead<br/>36维 MSE 回归"]
```

| 任务 | 预测头 | 目的 |
|------|--------|------|
| 下一 token 预测 | LM Head（与 embedding 权重绑定） | 音符流畅性与风格 |
| 段落类型 + 主音 | SectionPredictionHead | 曲式结构认知 |
| SSF 重建 | SSFReconstructionHead | 半音场理解 |

### 11. 内存高效设计

| 技术 | 收益 |
|------|------|
| **RoPE** | 高速位置编码 |
| **QK-Norm** + 逐头缩放 | 防止注意力 logit 爆炸 |
| **检查点内偏置重建** | 只存原始数据不存完整偏置张量，大幅省显存 |
| **FP8 Linear** | Blackwell 原生 FP8 推理 |
| **BF16 autocast** | 无需 GradScaler |
| **Flash / Efficient Attention** | SDPA 后端 4D mask 支持 |

---

## 独创设计总结

| 设计 | 创新点 |
|------|--------|
| **SSF 三粒度连续调性场** | 替代所有离散调性/和弦 token，连续空间自然表示转调与半音化 |
| **声部线装配** | 八声部槽身份嵌入 + 同声部/同位置双偏置 |
| **ABC 认知引擎** | 感知→生成→决策→进化三组（A/B/C）闭环，Transformer 在中心 |
| **段落注意力四偏置** | α/β/γ/δ 学习曲式结构，检查点内重建省显存 |
| **织体显式编码** | 11 类钢琴织体专用 embedding |
| **终止式区域感知** | 终止式前位置 SSF 场增强 |
| **DurSat 时值饱和度** | 多桶饱和度 + B1 硬约束防溢出 |
| **三阶段课程训练** | 质量过滤 + 多指标自动分类 + Gate 驱动进阶 |
| **FP8 Linear** | Blackwell 原生 FP8 推理 |

---

## 模型规格

| 参数 | 值 |
|------|-----|
| 参数量 | 12.1 亿 |
| 层数 | 24 |
| 注意力头 | 32 |
| d_model | 2048 |
| d_ff | 8192 |
| 词表 | **654** |
| 上下文长度 | 4096 token |
| 位置编码 | RoPE |
| 精度 | BF16 训练，FP8/BF16 推理 |

---

*Chopinote-AI — 让古典音乐创作从灵感开始，而不是从空白五线谱开始。*
*Chopinote-AI — Composition begins with inspiration, not a blank staff.*

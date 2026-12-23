# AGENTS.md — Chopinote-AI v0.4.5

This file provides guidance to Codex (Codex.ai/code) when working with code in this repository.

## Current State

- **Version**: v0.4.5 (eight-voice line assembly; builds on v0.4.4 global consistency audit)
- **Active branch**: `chopinote/connection-test`
- **v0.2.x**: abandoned at step ~51000/166000
- **v0.3.4 training**: not started — curriculum/data readiness still pending
- **v0.4.0-fix1**: completed inference-contract, KV-cache, Tonic, side-channel and ABC fixes
- **v0.4.0-fix2** (`3adcf5ae`): attention-level voice bias and documentation/version synchronization
- **v0.4.2-fix1~fix43**: pitch-position/grid, causal SSF, affect wiring, B1/B2 constraints, annotation quality and corpus self-calibration (validated on 111 pieces / 13269 bars)
- **v0.4.3**: Chopinote Bench — model-agnostic, multi-dimensional continuation benchmark (`chopinote_bench/`, `benchmarks/`); also fixed two parser bugs it exposed (time/key signature extraction)
- **v0.4.5**: eight-voice line assembly — `<Voice 0..7>` slots (a slot = one source voice line, not a pitch rank), vocab 606→654, `n_voice_ids` 5→9, renderer/bench/scoring half-split by active slots, LMDB VERSION 5→6
- **v0.4.4**: global cross-package consistency audit — flat-key MASK fix, prefix-condition precedence, CLI → Stage3 parameter wiring (`_gen_params_from`), `rest_penalty` sampling, `--target-key` prefix semantics; dead-code/script/doc trimming (30 unused scripts + 1 orphan seed removed, `generate.py` 3463→2924 lines); `tests/test_v044_consistency.py` 12 regression tests
- **Next**: validate a real 1.21B checkpoint on GPU; recalibrate annotation parameters on the real corpus

## Commands

```bash
# install
pip install -e .

# run tests (baseline 0f8044d: 769/45; v0.4.4: 782/45; v0.4.5: 1217 passed / 45 skipped on CPU)
python -m pytest tests/ -v

# ── LMDB 标注管线（读 LMDB → 写回 LMDB，键 v6:<id>:<dtype>）──

# SSF annotation（三粒度 × 12 = 36 维，因果累积；写 v6:<id>:ssf）
python scripts/generate_ssf.py annotate --lmdb-path data/processed/lmdb/chopinote_v0.3.4.lmdb --num-workers 16

# figuration annotation（11 类钢琴织体，per-voice per-bar；写 v6:<id>:fig）
python scripts/generate_fig.py annotate --lmdb-path data/processed/lmdb/chopinote_v0.3.4.lmdb --num-workers 8

# functional harmony annotation（Func v3，beat 级主粒度；写 v6:<id>:func）
python scripts/annotate_function.py annotate --lmdb-path data/processed/lmdb/chopinote_v0.3.4.lmdb --num-workers 16

# cadence annotation（写 v6:<id>:cadence，需要 --file-list）
python scripts/annotate_cadence.py annotate --lmdb-path data/processed/lmdb/chopinote_v0.3.4.lmdb --file-list data/processed/train.txt --num-workers 8

# section annotation v2（读主 LMDB 的 cadence，覆写 v6:<id>:sec）
python scripts/annotate_sections_v2.py annotate --lmdb-path data/processed/lmdb/chopinote_v0.3.4.lmdb --file-list data/processed/train.txt --num-workers 8

# structure annotation（LMDB 模式用 --lmdb-path；文件模式仍可用 --input-dir/--output-dir）
python scripts/structure_annotator.py annotate --lmdb-path data/processed/lmdb/chopinote_v0.3.4.lmdb --num-workers 8

# audit（10 样本抽检）
python scripts/audit_ssf_sample.py --lmdb-path data/processed/lmdb/chopinote_v0.3.4.lmdb --num-samples 10
python scripts/audit_fig_func_sample.py --lmdb-path data/processed/lmdb/chopinote_v0.3.4.lmdb --num-samples 10

# 一键端到端管线（MusicXML → token → LMDB → 5 类标注 → 渲染 → 往返校验）
python scripts/run_e2e_pipeline.py --workdir /tmp/e2e

# training（LMDB 模式必须显式 --use-lmdb，否则 fig/cadence 侧信道为 0）
python scripts/train/run_curriculum_training.py \
    --use-lmdb --lmdb-path data/processed/lmdb/chopinote_v0.3.4.lmdb \
    --midi-train-list data/processed/train_L1.txt \
    --musicxml-train-list data/processed/train_L1.txt \
    --batch-size 8 --phase1-steps 250000 --phase2-steps 100000 \
    --dpo-enabled  # DPO 默认关，需显式开启
```

## Architecture

### Core Design (v0.3.0+)

**SSF (Sliding Scale Field)**: 三粒度 × 12 = **36-dim** tonic-anchored chroma field
(TonicField 段级 / LocalField 小节级 / BeatField 拍级)，取代离散 key/chord token。
v0.4.2-fix9 起为**因果累积滑动场**：位置 t 只依赖 x[0..t]。
- Position 0 = tonic, position i = i semitones from tonic (equivalence classes mod 12)
- 三路均为「从本级边界累积到当前光标」的时值加权概率分布（v0.4.2-fix9）；LocalField 是**绝对值**（非 delta）
- **训练侧现场计算**：`dataset.py::_build_ssf_causal` 调用 `scripts/generate_ssf.py::compute_ssf_causal`，不再读 LMDB `ssf` 键；旧 `_build_ssf_from_func_ids` 模板展开仅残留
- **推理侧同源**：`generate.py::_build_inference_conditioning` 调用同一函数，`IncrementalSSF` 做增量加速
- Injected via `ssf_proj: nn.Linear(36, d_model)` into hidden state
- `SSFReconstructionHead`: d_model → 36 MSE regression (auxiliary task)
- chord_bias (γ/ε/ζ) removed — SSF field carries chroma information

**Eight-Voice Line Assembly (v0.4.5)**: `<Voice 0..7>` slots; a slot = one
original voice line (MusicXML `(part, voice)`; MIDI/PDMX heuristic), not a pitch rank.
- 43 Program × 4 subtracks (172) + 8 Voice tokens (down from 512 Program tokens)
- `voice_embedding: nn.Embedding(9, d_model)` — zero-init per-voice identity
- `voice_same/samepos` bias (2 learnable scalars) — same-voice history + same-position cross-voice

**Figuration (11 types)**: `fig_embedding: nn.Embedding(12, d_model)` — zero-init

**Cadence (5 types)**: `cadence_embedding: nn.Embedding(6, d_model)` — zero-init

**DurSat (v0.4.2)**: `dur_sat_embedding: nn.Embedding(33, d_model)` — 33 buckets (0..32), 上限跟随 `grid_size`

**Vocabulary 演进**: 929 → 542 (v0.3.0) → 574 (v0.3.2 per-voice Fig) → 606 (v0.4.2: grid 16→32)
→ **654** (v0.4.5: voice slots 4→8; FigV 44→88)
- Removed: 30 Key, 30 Anticipate, 21 Chord func/7th/Inv, 508 unused Program
- Added: 12 Tonic, 4 Voice, 12 Fig, 5 Cadence
- v0.4.2 变更：Position 固定为十六分音符（`quarter_per_position=0.25`），`grid_size` 只界定 Position/Duration 词表上界（32），小节容量由 `bar_capacity(timesig)` 按拍号算（4/4→16, 6/4→24, 4/2→32, 9/8→18, 7/8→14）

### Six-Layer ABC Engine v2

```
A1 (框架记忆) → A2 (动机提取) → A3 (统计画像) → B1 (硬约束) → B2 (决策调参) → C (评价层)
```

- **A1** — 段落规划、和声进行、框架回退（`harmony_to_ssf()` 仅定义，0 生产调用点）
- **A2** — 种子分析、动机 DNA 提取、地标管理
- **A3** — 基线统计、逐 bar 密度/rest_ratio、段快照、趋势检测
- **B1** — 上下文禁令、平行五/八度、声部交叉、极端跳跃、**声部音域**（`GM_INSTRUMENT_RANGES`，v0.4.2-fix17/fix26 接线；`use_theory_bans` / `use_range_bans` 默认 True）、DurSat 溢出
- **B2** — 温区退火、创新预算、致命信号检测、参数调节（`on_bar_complete` 的 adjustments 已可产出）
- **C** — MusicXML 审查、Token↔XML 对比、C→B 反馈、reward_log

### Packages

- **`chopinote_model/`** — Decoder-only Transformer:
  - `model.py` — MusicTransformer, 24 layers, 1.21B params (1,210,931,790), RoPE, **QK-Norm**, per-head scaling, **SSF field injection** (ssf_proj 36→d_model), **voice_embedding** (per-voice identity), **voice_bias** (same-voice/same-pos), **fig_embedding**, **cadence_embedding**, sec_bias (α/β/γ/δ), voice_count_embedding, measure_in_section_embedding, SectionPredictionHead (key: **36-dim** regression, type: 23-class), SSFReconstructionHead, weight tying, FP8 Linear, logit soft-capping.
    - **Removed** (v0.3.0): chord_embedding, chord_bias (γ/ε/ζ), ChordPredictionHead, `_compute_chord_bias`
  - `config.py` — ModelConfig (vocab_size=654, use_ssf, ssf_dim=36, n_voice_ids=9, n_fig_types=12, n_cadence_types=6, n_func_types=5, dur_sat_buckets=33), TrainingConfig (FP8, Z-loss, EMA, dropout schedule, SSF loss weight, use_sequence_packing, use_voice_weighted_loss, num_mtp_heads, dpo_enabled=False)
  - `train.py` — Trainer: next_token + sec_type(CE) + key_head(MSE) + SSF_recon(MSE) + Z-loss. No chord loss.
  - `dataset.py` — TokenDataset, reads LMDB (key prefix v6); SSF/fig/cadence 侧信道现场计算（`_build_ssf_causal` 等），不再依赖 `ssf` 标注键；collate_fn pads ssf_fields
  - `generate.py` — maintained Stage3 framework/content engine. It preserves full framework KV context and supplies SSF/function/section/voice/fig/cadence/duration side channels during decoding. Legacy `<Key>` and Chord/Inv generation APIs are removed or explicitly deprecated.

- **`chopinote_dataset/`** — Data:
  - `tokenizer.py` — REMITokenizer, **vocab=654** (grid_size=32, velocity_levels=8; position fixed at one sixteenth note, bar capacity derived per time signature). TONIC_NAMES(12), VOICE_NAMES(8) via `MAX_VOICE_SLOTS`, PROGRAM_NAMES(43), FIGURATION_NAMES(12), CADENCE_NAMES(6), per-voice FigV(88). `framework_token_ids` includes framework Program/Position/Voice tokens. `vocab_fingerprint()` returns the compatibility signature.
  - `converter.py` — MusicXML/PDMX/MIDI→REMI. Emits `<Tonic X>` (not `<Key X>`), `<Program N> <Voice M>` (not `<Program N_M>`), no Anticipate tokens.
  - `renderer.py` — REMI→MusicXML (fast path via ElementTree, ~100x speedup)

- **`chopinote_abc/`** — ABC Engine. v0.4.1 wired the v0.3.3 advanced modules into Stage3 behind `GenerationParams` switches (mostly default off); **CLI 两个 stage3 调用点经 `_gen_params_from()` 统一构造 `GenerationParams`**（8 个 ABC 开关 + `--affect-bias` + `--complexity`/`--rest-penalty`/`--key-bias`/`--max-polyphony`/`--lock-*`/`--prog-switch-*` 全量透传；`rest_penalty` 已在 stage3 采样处生效，`key_bias_strength`/`max_polyphony`/`lock_*`/`prog_switch_*` 仍只在 legacy 路径生效）。
  - `planner.py` — plan_structure, plan_harmony, `harmony_to_ssf()` (ChordAtBar→12-dim，仅定义未接线), chord_func_to_ssf()
  - `decision.py` — B1 hard bans, DurSat overflow rules, B2 temperature/innovation and persistent C-feedback bans
  - `scoring.py` — MusicXML review, cross-voice parallel checks, Token↔XML roundtrip, cadence detection and C feedback
  - `database.py` — A1/A2/A3 state, per-voice Program framework mapping, phrase state and statistics, `write_reward_log`
  - `motif.py` — deterministic DNA extraction/rendering, transformation and contour utilities
  - `affect.py` / `affect_wiring.py` — AffectCalculator + 12-parameter logits wiring

- **`chopinote_bench/`** — Chopinote Bench（模型无关公开评测；自包含，不 import 本仓库其他包；详见 `chopinote_bench/README.md`）

- **`scripts/`** — 标注 / 审计 / 数据 / 训练（全部以 `--lmdb-path` 为主入口）:
  - **标注**: `generate_ssf.py`（SSF 三粒度 36 维）、`generate_fig.py`（11 类织体）、`annotate_function.py`（Func v3）、`annotate_cadence.py`（终止式）、`annotate_sections_v2.py`（段落 v2）、`structure_annotator.py`（结构 6 信号 Viterbi）
  - **审计/分析**: `audit_ssf_sample.py`、`audit_fig_func_sample.py`、`bench_ssf_perf.py`、`analyze_ssf_delta.py`、`classify_complexity.py`
  - **数据**: `preprocess/run_fast_preprocess.py`、`preprocess/generate_token_lengths.py`、`generate/roundtrip_test.py`、`generate/validate_generation.py`、`generate/prepare_corpus.py`
  - **训练/评估**: `train/run_curriculum_training.py`、`train/batch_evaluate.py`、`train/dpo_train.py`、`train/launch_control.py`
  - **端到端**: `run_e2e_pipeline.py`

### Key Constraints

- Vocab: 654 tokens, deterministic given grid_size=32, velocity_levels=8, MAX_VOICE_SLOTS=8
- **grid_size=32 bounds the Position/Duration vocabulary only** — it is NOT the bar
  capacity. A position is a fixed sixteenth note (0.25 quarter); per-bar capacity comes
  from `REMITokenizer.bar_capacity(timesig)` (4/4→16, 6/4→24, 4/2→32, 9/8→18, 7/8→14).
- DPO is **opt-in**: `TrainingConfig.dpo_enabled=False` by default; enable with `--dpo-enabled` on `run_curriculum_training.py`.
- CloudTrain branch: local/remote diverged, write-only push only
- Git commits: `Derancarls <derancarls@foxmail.com>`, **NO** `Co-Authored-By`
- **禁止自动提交**: 未经用户明确要求，不得执行 `git commit`。只有用户明确说"提交"时才能提交
- **Commit message 版本号规范**: 同一版本内的多次修复用递增序号区分，如 `v0.3.2-fix1`, `v0.3.2-fix2`, `v0.3.2-preprocess1`。禁止无序号重复使用同一前缀
- `docs/` directory: NEVER delete from disk
- `chopinote_evaluator/`: deleted, logic absorbed into `chopinote_abc/`
- DataLoader: `num_workers=0` mandatory (multiprocessing crashes on long runs)
- bf16 training: no GradScaler needed
- generate.py: framework/content separation is active; do not reintroduce `<Key>`, Chord/Inv, or implicit tuple-return assumptions.

### Design Documents (v0.3.x)

> 当前仓库只跟踪 `docs/ROADMAP.md`、`docs/ARCHITECTURE.md` 和 `docs/known_issues_v0.4.0.md`；下表是历史设计参考名，若对应文件不在仓库中，不要据此假设其内容。

| Document | Topic |
|----------|-------|
| `docs/ssf_encoding_v0.3.x.md` | SSF tonic-anchored chroma field |
| `docs/voice_time_slicing_v0.3.x.md` | Four-voice time slicing + Voice bias |
| `docs/figuration_encoding_v0.3.x.md` | Piano figuration types (11 classes) |
| `docs/framework_content_separation_v0.3.x.md` | Framework/content separation (v0.3.1) |
| `docs/cadence_awareness_v0.3.x.md` | Cadence zone + embedding |
| `docs/phrase_layer_design_v0.3.x.md` | Phrase layer design + v0.3.x adaptations |
| `docs/duration_saturation_v0.3.x.md` | Duration saturation — 33 buckets, B1 guard |
| `docs/voice_splitting_v0.3.x.md` | Piano 2-track → 4-voice split + VoicePlan (seed detect + user override) |
| `docs/curriculum_training_v0.3.x.md` | F1-F5 quality filter + 4-metric classification + 3-phase curriculum |
| `docs/ssf_pairwise_bias_backup.md` | SSF pairwise similarity bias (backup) |
| `docs/remi_z_track_continuous.md` | REMI-z track-continuous interleaving (backup) |
| `docs/v0.2.6_audit_v0.3.x_gap.md` | v0.2.6 pain points × v0.3.x coverage |

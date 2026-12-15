# v0.4.0 Known Issues

> 基线: `v0.3.4` (`6cfa7c2a`)
> 活动分支: `v0.4.X`
> 更新至: v0.4.2-fix6。架构细节见 [`ARCHITECTURE.md`](ARCHITECTURE.md)，
> 本轮修复清单见 [`ROADMAP.md`](ROADMAP.md#v042-fix6--全局一致性审查修复已实施)。

## Open

1. **真实大模型推理尚未验收**
   - 当前本地环境没有可用的正式 checkpoint/GPU 条件。
   - 已通过 CPU 微型模型跑通 Stage3、KV cache、侧信道和 MusicXML 导出，但不能替代 1.21B 模型验收。

2. **v0.3.4 正式训练尚未启动**
   - Sequence packing、Voice-weighted loss、Cadence contrastive、MTP 和 Circular SSF loss 已有代码实现。
   - 不代表 loss 数值、显存与最终音乐质量已经验证。

3. **v0.4.2 词表变更，旧语料与 checkpoint 失效**
   - position 固定为十六分音符，grid_size 16→32，vocab 574→606，DurSat 桶 17→33。
   - 旧 LMDB 语料需全部重新标注，旧 checkpoint 不可直接加载。

4. **生成侧仍有未完成项**
   - `--voices 2/3/4` 用户显式覆盖尚未接入 CLI。
   - 层次化生成和 Inpainting 仍属于后续阶段。
   - 空 Voice 槽标记仍与训练分布不一致（方向 A 待实施，见 ROADMAP）。

5. **旧 checkpoint 安全加载**
   - 默认使用 `weights_only=True`。
   - 包含未知自定义 pickle 全局对象的旧 checkpoint 默认会被拒绝。
   - 仅在确认文件可信时设置 `CHOPINOTE_ALLOW_INSECURE_CHECKPOINT=1`。
   - 无 `behavior_version` 的旧 checkpoint 在 CLI 推理时保持旧 attention/voice-bias 语义；
     继续训练时日志会明确提示将启用新语义。

6. **Beat-level 功能场仍是降级实现**
   - A1 目前只规划和声到 bar 级，推理时 `func_beat_ids` 明确复用 bar-level 类别；
     真正 Position/beat 级和声规划尚未实现。

7. **旧 token corpus 的 Voice 声明**
   - 当前 converter 会在每小节首个内容事件前显式声明 Voice（包括 Voice 0）。
   - 修复前生成的旧 corpus 可能把默认 Voice 0 隐式省略；若要严格训练 Voice identity/bias，
     需要重新转换，或者在数据侧补齐 Voice marker。

8. **重新标注管线此前会静默产出错语义语料（已修）**
   - `process_midi_file_fast` 曾默认 `grid_size=16`，而唯一生产调用方不传该参数，
     MIDI 语料（占 85%）会按 grid-16 生成；其 ID 在 grid-32 词表里含义全错。
   - 训练侧 `max_id < vocab_size` 断言因 573 < 606 照样通过，无法发现。
   - v0.4.2-fix6 已把默认值改为 32，并由 `tests/test_defaults_contract.py` 锁定。
   - **但如果此前已用旧脚本跑过重标注，该批语料需作废重做。**

9. **四声部的 `sub` 不等于左右手（部分缓解）**
   - `sub` 是「同一 program 内第几个 part」，标准钢琴双谱表恰好 0=右手/1=左手，
     但单谱表、多轨、单手片段不成立。
   - v0.4.2-fix7 已改为按各 sub 整体音区判定手别，单音不再一律 V0；
     但「声部是否真正对应音乐意义上的 SATB」仍无实测支撑（模型未训练）。
   - 重新转换语料后，旧的四声部归属会变化，需与词表变更一并重做。

10. **词表含 129 个从未被发出的 token（未修）**
   - `<Program N_M>`（N=0..42, M=1..3）共 129 行，占词表 21.3%；
     converter 自 v0.3.0 起只发 `<Program N>`，这 129 个从未出现。
   - 它们仍在 `framework_token_ids` 里参与训练降权，属纯浪费。
   - 删除可把 vocab 606 → 477，代价是需要再次重标注（与上一条合并做更划算）。

11. **SSF 训练目标已塌缩为 5 个 func 模板（未修）**
    - 为避免信息泄露，训练侧 SSF 由 `func_bar_ids` 查模板展开，因此只有 5 个不同向量。
    - 12 维连续表示实际等价于 `Embedding(5)`，且与 `func_bar_embedding` 信息完全冗余。
    - key_head MSE / SSFReconHead MSE 三个辅助 loss 因此可被平凡拟合，失去"逼模型理解调性"的作用。
    - 可能的出路：改用"前一 bar 直方图"或"滚动直方图"，既无泄露又保留 12 维信息量。

12. **框架 token 在长曲目下会撑爆 4096 上下文（未修）**
    - 每 position 每声部都开槽，4/4 每 bar 64 Voice + 16 Position ≈ 91 token。
    - 48 小节（eval 默认值）在 4/4 就达 4260 > 4096（104%），4/2 达 196%。
    - 一旦 KV 截尾，`_build_inference_conditioning` 重建的全前缀侧信道与缓存不同步。
    - 这与"方向 A"（Voice 交回模型）是同一问题的两面。

13. **织体标注需 4 小节窗口**
   - `generate_fig.classify_tokens` 的 `WINDOW_BARS=4`：少于 4 个有效小节的声部不产出 fig 标注。
   - 短 seed 的 fig 侧信道因此为 0，属设计限制而非缺陷。

## Resolved In v0.4.0-fix1

- 模型推理默认返回纯 logits；辅助头需显式 `return_aux=True`。
- KV cache 首次预填充恢复正确因果掩码。
- `<Tonic>` 正确参与绝对音高和调号渲染。
- Stage3 补齐小节、段落、SSF、功能、Voice、Fig、Cadence、DurSat 等训练对齐侧信道。
- 框架保留 seed 拍号、速度和 Program，并禁止内容槽采样 Program。
- A3 记录每 bar 统计，C→A1 结构修复可生效。
- VoicePlan 自动检测和 inactive Voice 禁止已接入。
- `voice_same/samepos` 已恢复为真正的 attention bias，而非 token 级加性 bias。
- voice bias 在 KV cache 推理中仍由完整 voice/position 历史侧信道维持。
- Cadence Zone token 和终止区温度已接入。
- 快速 MusicXML 渲染补齐 `<forward>/<backup>` 时间轴。
- Motif 提纯、减值和确定性 DNA 修复。
- 回归测试补齐。

## Resolved In v0.4.0-fix3

- KV cache 支持滚动窗口，绝对 RoPE 位置不因物理 cache 裁剪而重置。
- 多 token cached chunk 恢复因果掩码，2D padding mask 左对齐 cache 历史。
- DurSat 正确读取 Position 后随 Voice，并在 packed sequence 边界重置。
- Stage3 retry 使用全新 A2/A3 seed 基线，结构修复后重建 harmony/phrases。
- Stage3 内容槽加入语法状态机，禁止特殊 token、孤立 Velocity/Duration/Rest 和框架 token。
- B1 Duration 溢出按实际剩余空间判断，避免 gaps/长音组合溢出。
- C 层 pitch/interval/octave 禁令持久进入下一段内容采样。
- Token↔XML 钢琴双谱表不再产生假保真度失败。
- 终止式由最后两个实际 sonority 的根音/低音推断，不再使用恒真占位条件。
- 平行五/八度改为比较不同 voice/staff 的同时发声。
- 多 Program 框架按 Voice 写入对应 Program，避免最后一个 Program 覆盖全部声部。
- Motif 渲染包含首个 scale degree，零 register centroid 不再把音高压到边界。

## Resolved In v0.4.1 / v0.4.2

- 11 个 ABC 模块接入 Stage3（`select_development_action`、`apply_motif_guidance`、
  `build_dramatic_curve`、`apply_dramatic_params`、`ContourBias`、`AffectCalculator`/
  `apply_affect_bias`、`MotifTransform`、`chord_func_to_ssf`、`cadence_ssf_boost`、
  `build_note_on_range`、`VoicePitchTracker`），由 `GenerationParams` 开关控制，默认 off。
- `cadence_ssf_boost` 作用于推理 SSF（`use_cadence_boost`）。
- seed 侧信道与训练侧同源：`seed_annotation` 现场计算 func/fig/cadence 标注。
- 空槽不再凭空生成 Rest（修掉时值抢占）。
- Token↔XML 保真度比较加入 onset（`(bar, position, pitch, duration)`）。
- 拍号容量解耦：position 固定十六分，14 个拍号不再截断（grid 32，vocab 606）。

# v0.4.0 Known Issues

> 基线: `v0.3.4` (`6cfa7c2a`)
> 活动分支: `v0.4.X`

## Open

1. **真实大模型推理尚未验收**
   - 当前本地环境没有可用的正式 checkpoint/GPU 条件。
   - 已通过 CPU 微型模型跑通 Stage3、KV cache、侧信道和 MusicXML 导出，但不能替代 1.21B 模型验收。

2. **v0.3.4 正式训练尚未启动**
   - Sequence packing、Voice-weighted loss、Cadence contrastive、MTP 和 Circular SSF loss 已有代码实现。
   - 不代表 loss 数值、显存与最终音乐质量已经验证。

3. **部分 v0.3.3 作曲能力未接入 Stage3**
   - 尚未接入主采样循环：`select_development_action()`、`apply_motif_guidance()`、`build_dramatic_curve()`、`apply_dramatic_params()`、`ContourBias`、`AffectCalculator`/`apply_affect_bias()`。

4. **生成侧仍有未完成项**
   - `--voices 2/3/4` 用户显式覆盖尚未接入 CLI。
   - `cadence_ssf_boost()` 尚未作用于推理 SSF。
   - 层次化生成和 Inpainting 仍属于后续阶段。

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

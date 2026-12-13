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

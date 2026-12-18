# Seed 库 v1.1（占位）

**当前版本**：`benchmark_version = v1.1`（指标与协议在这一版冻结）。
真实 seed 库**待填充**（先实现代码，seed 后补）——与本目录同级的 `v1.0/`
是历史版本（v1.0 指标定义），不建议用于新评测。

## 本版变更（相对 v1.0）

- 新增乐理层三子块（和声稳定性 / 调性稳定性 / 动机多样性）
- 新增 L2：12×12 转移矩阵 JS、PD/DD 分布重叠、可选 FMD
- 新增 L4：`perceived_key_match_rate`（K-S 感知调性一致率）
- 新增审计：symbolic fingerprinting 原创性报告
- 新增裁判：多角色 / 辩论模式（`--judge-mode debate`）
- 协议常量不变：seed 4 小节 / 续写 32 小节 / 每 seed 4 样本
- 新增指标常量（`KEY_WINDOW_BARS` 等，见 `chopinote_bench/version.py`）

## 用法

```bash
# 生成合成 seed 库（当前可用）
python -m chopinote_bench seeds generate-synthetic --out <目录> --n 16

# 抽样（需要 manifest）
python -m chopinote_bench seeds sample --manifest <manifest.jsonl> \
    --root <root> --salt <salt> --n 50 --out snapshot.json
```

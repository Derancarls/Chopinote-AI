# First Paper — Structure-Aware Autoregressive Modeling for Symbolic Piano Music Generation

论文工程模板。**当前是骨架草稿：没有任何实验结果。** 所有需要证据的句子都是
占位符或 "pending" 标记。

## 目录结构

```
experiments/papers/first_paper/
├── paper.tex                  主文件（article 类，引入九个 section）
├── references.bib             空文件（只有注释）；必须加入真实可核验的文献
├── sections/
│   ├── abstract.tex           摘要（明确说明结果尚未可得）
│   ├── introduction.tex       动机、RQ1–RQ6、planned contributions
│   ├── related_work.tex       主题段落（不含引用）+ CITATIONS PENDING 占位
│   ├── methodology.tex        已实现架构（tokenization、SSF、section attention、voice、side channels、训练目标）
│   ├── experimental_setup.tex 消融协议、成本档、两套评估、统计协议、证据登记纪律
│   ├── results.tex            无结果；只含占位表 + 每个 RQ 的度量计划
│   ├── discussion.tex         假设性讨论（supported / unsupported / proxy / negative）
│   ├── limitations.tex        代理规模失真、seed 少、无听感实验、benchmark seed 资产待定、L5 未跑
│   └── conclusion.tex         工程工作与待做实验的总结
├── tables/
│   └── results_placeholder.tex 每个 RQ 一行，全部 "---"（pending）
├── figures/                   由 experiments/tools/paper_figures.py 生成；当前只有 .gitkeep
└── evidence/
    ├── README.md              证据登记表 schema 与 validator 用法
    └── registry.json          （由实验工具维护，不在本模板内）
```

## 编译

```bash
cd experiments/papers/first_paper
pdflatex paper.tex
bibtex paper
pdflatex paper.tex
pdflatex paper.tex
```

依赖仅限标准 TeX Live 包：`amsmath`、`amssymb`、`booktabs`、`graphicx`、
`hyperref`、`natbib`、`geometry`。`\graphicspath{{figures/}}` 已设置。

说明：

- 当前没有任何图片，所有 `figure` 环境在 `paper.tex` 里**注释掉**，因此可以正常编译。
  等 `paper_figures.py` 产出文件后再取消注释。
- `references.bib` 没有任何条目，所以 `bibtex` 会报 "no \citation" 之类的提示；
  这是预期的，不影响本草稿编译。
- 不要为了凑编译而引入不存在的包或宏。

## 硬规则（禁止编造）

1. **不得编造任何结果、数字、p-value、置信区间、人工评测分数、引用或结论。**
2. **任何结果只能来自 `evidence/registry.json`**，且 `support` 状态不是
   `not_tested`。没有登记条目就写 "not yet tested / evidence pending"。
3. `references.bib` **只能放真实、已核验的文献**。不要凭空写作者、标题、年份、会议。
4. `related_work.tex` 目前不含任何引用，末尾有 `CITATIONS PENDING` 占位段落。
5. 表格里的 `---` 必须由 registry 生成/核对后填写，**不要手填**。

## 图表来源

- 图片：`experiments/tools/paper_figures.py` 输出到 `figures/`（训练/验证 loss 曲线、
  消融对比、和声质量、声部独立性、结构指标、模型规模 vs 质量、训练成本 vs 质量）。
- 表格：`tables/results_placeholder.tex` 是占位表；数值必须从 registry 填充。
- 样本：生成样本以原始 MusicXML + token 文件归档，可追溯到 experiment id、checkpoint、
  seed、sample index、temperature 与生成配置。

## 相关文档

- 实验协议与套件：`experiments/README.md`、`experiments/SCHEMA.md`、`experiments/suites/`
- 证据登记表：`evidence/README.md`
- 校验器：`python experiments/tools/evidence.py validate`

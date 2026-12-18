"""Chopinote Bench 指标（乐谱层，模型无关）。

- ``legality``      L1 合法性与完整性（硬门槛）
- ``distribution``  L2 分布保真度（JS 散度 + 判别性 AUC）
- ``auc``           纯 numpy 逻辑回归 + 交叉验证 AUC
- ``theory``        L3 乐理规则统计（bench 自有规则 ``theory_rules``，自包含）
- ``continuation``  L4 与 seed 的关系（续写场景）
"""

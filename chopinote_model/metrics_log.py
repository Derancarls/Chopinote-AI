"""训练指标 JSONL 记录器（机器可读主来源，TensorBoard 之外的落盘通道）。

每条记录::

    {
      "experiment_id": "...",
      "global_step": 120,
      "phase": "finetune",
      "timestamp": "2026-...Z",
      "record_type": "train" | "validation" | "generation_eval" | "error",
      "metrics": {name: number | "unavailable" | "not_applicable", ...},
      ...
    }

约定：**未启用**的模块写 ``"not_applicable"``，已启用但本次窗口没拿到值写
``"unavailable"``，绝不写 0 冒充有效指标。
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

NOT_APPLICABLE = 'not_applicable'
UNAVAILABLE = 'unavailable'
NON_NUMERIC = (NOT_APPLICABLE, UNAVAILABLE)


class MetricWindow:
    """一个日志窗口内逐 micro-step 指标的均值累加器。"""

    def __init__(self) -> None:
        self._sum: dict[str, float] = {}
        self._count: dict[str, int] = {}

    def add(self, name: str, value: Any) -> None:
        if value is None:
            return
        try:
            v = float(value)
        except (TypeError, ValueError):
            return
        if not math.isfinite(v):
            return
        self._sum[name] = self._sum.get(name, 0.0) + v
        self._count[name] = self._count.get(name, 0) + 1

    def mean(self, name: str, *, enabled: bool = True) -> Any:
        if name in self._sum:
            return self._sum[name] / self._count[name]
        return UNAVAILABLE if enabled else NOT_APPLICABLE

    def reset(self) -> None:
        self._sum.clear()
        self._count.clear()


class MetricsRecorder:
    """追加写 JSONL；每行 flush，进程崩溃时已写出的记录不丢。"""

    def __init__(self, path: str | Path | None, experiment_id: str = ''):
        self.path = Path(path) if path else None
        self.experiment_id = experiment_id or ''
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    @property
    def enabled(self) -> bool:
        return self.path is not None

    def write(self, record_type: str, global_step: int, phase: str,
              metrics: dict[str, Any], **extra: Any) -> None:
        if self.path is None:
            return
        record: dict[str, Any] = {
            'experiment_id': self.experiment_id,
            'global_step': int(global_step),
            'phase': phase or '',
            'timestamp': datetime.now(timezone.utc).isoformat(timespec='seconds'),
            'record_type': record_type,
            'metrics': metrics,
        }
        record.update(extra)
        with open(self.path, 'a', encoding='utf-8') as f:
            f.write(json.dumps(record, ensure_ascii=False, default=str) + '\n')
            f.flush()

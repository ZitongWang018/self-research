from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Mapping, MutableMapping, Sequence


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


@dataclass(frozen=True)
class Hypothesis:
    """实验前写下的可检验陈述。"""

    statement: str
    falsifiable_if: str
    priority: int = 0


@dataclass
class ExperimentSpec:
    """一次实验的输入：参数族、标签、外部命令或占位。"""

    campaign_id: str
    family: str
    params: Mapping[str, Any]
    hypotheses: Sequence[Hypothesis] = ()
    notes: str = ""
    command: Sequence[str] | None = None
    env: Mapping[str, str] | None = None
    tags: Sequence[str] = ()


@dataclass
class RunMetrics:
    """与停止条件、对比相关的指标（可扩展）。"""

    values: MutableMapping[str, float] = field(default_factory=dict)
    extras: MutableMapping[str, Any] = field(default_factory=dict)


@dataclass
class ExperimentRecord:
    """落盘的一条完整记录（猜想 + 统计 + 结构快照）。"""

    experiment_id: str
    campaign_id: str
    family: str
    params: Mapping[str, Any]
    hypotheses: list[dict[str, Any]]
    structure: Mapping[str, Any]
    statistics: Mapping[str, Any]
    metrics: Mapping[str, float]
    metrics_extras: Mapping[str, Any]
    artifacts: list[str]
    started_at: str
    finished_at: str
    notes: str
    success: bool
    error: str | None = None

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "experiment_id": self.experiment_id,
            "campaign_id": self.campaign_id,
            "family": self.family,
            "params": dict(self.params),
            "hypotheses": list(self.hypotheses),
            "structure": dict(self.structure),
            "statistics": dict(self.statistics),
            "metrics": dict(self.metrics),
            "metrics_extras": dict(self.metrics_extras),
            "artifacts": list(self.artifacts),
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "notes": self.notes,
            "success": self.success,
            "error": self.error,
        }

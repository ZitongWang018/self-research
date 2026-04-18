from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Mapping, Sequence


@dataclass(frozen=True)
class MetricGoal:
    """单条门槛：metric_name 与 baseline 或绝对值比较。"""

    metric: str
    op: str  # "gte" | "lte" | "gt" | "lt"
    value: float


@dataclass(frozen=True)
class StopPolicy:
    """
    停止策略（满足任一「终止类」条件则停，具体由 loop 解释）：
    - max_rounds: 外层循环最多轮数（0 表示不限制）
    - max_seconds: 墙钟时间上限（0 表示不限制）
    - goals: 全部满足则视为「目标达成」（可与 max 组合）
    - allow_infinite: 为 true 时允许不设上限（依赖外部中断）
    """

    max_rounds: int = 0
    max_seconds: float = 0.0
    goals: Sequence[MetricGoal] = ()
    require_all_goals: bool = True
    allow_infinite: bool = False

    @staticmethod
    def from_mapping(raw: Mapping[str, Any]) -> "StopPolicy":
        goals: list[MetricGoal] = []
        for g in raw.get("goals") or []:
            if not isinstance(g, Mapping):
                continue
            m = g.get("metric")
            op = str(g.get("op", "gte"))
            val = float(g.get("value", 0.0))
            if isinstance(m, str):
                goals.append(MetricGoal(metric=m, op=op, value=val))
        return StopPolicy(
            max_rounds=int(raw.get("max_rounds") or 0),
            max_seconds=float(raw.get("max_seconds") or 0.0),
            goals=tuple(goals),
            require_all_goals=bool(raw.get("require_all_goals", True)),
            allow_infinite=bool(raw.get("allow_infinite", False)),
        )

    def has_finite_exit(self) -> bool:
        if self.max_rounds > 0 or self.max_seconds > 0:
            return True
        return bool(self.goals)


def _cmp(op: str, left: float, right: float) -> bool:
    if op == "gte":
        return left >= right
    if op == "lte":
        return left <= right
    if op == "gt":
        return left > right
    if op == "lt":
        return left < right
    raise ValueError(f"unsupported op: {op}")


def goals_satisfied(metrics: Mapping[str, float], goals: Sequence[MetricGoal], require_all: bool) -> bool:
    if not goals:
        return False
    results: list[bool] = []
    for g in goals:
        if g.metric not in metrics:
            results.append(False)
            continue
        results.append(_cmp(g.op, metrics[g.metric], g.value))
    if require_all:
        return all(results)
    return any(results)


class StopClock:
    """记录开始时间与轮次。"""

    def __init__(self, started: float | None = None) -> None:
        self._t0 = started if started is not None else time.monotonic()
        self.round_index = 0

    def elapsed(self) -> float:
        return time.monotonic() - self._t0

    def bump_round(self) -> int:
        self.round_index += 1
        return self.round_index


def should_stop(
    policy: StopPolicy,
    clock: StopClock,
    latest_metrics: Mapping[str, float] | None,
) -> tuple[bool, str]:
    """
    返回 (是否停止, 原因)。
    优先级：时间上限 > 轮次上限 > 目标达成（若配置了 goals 且 metrics 齐全）。
    若 goals 所需字段缺失，不因 goals 停止，直至时间/轮次用尽或外部结束。
    相对 baseline 的门槛请在训练脚本中算成单一数值写入 metrics，再对该键设 goals。
    """
    if policy.max_seconds > 0 and clock.elapsed() >= policy.max_seconds:
        return True, "max_seconds"
    if policy.max_rounds > 0 and clock.round_index >= policy.max_rounds:
        return True, "max_rounds"
    if policy.goals and latest_metrics is not None:
        # 若缺指标，不视为达成目标，继续跑直到时间/轮次用尽
        missing = [g.metric for g in policy.goals if g.metric not in latest_metrics]
        if not missing and goals_satisfied(latest_metrics, policy.goals, policy.require_all_goals):
            return True, "goals_met"
    return False, ""

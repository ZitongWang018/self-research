from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Mapping

import yaml

from ..common.models import ExperimentSpec, Hypothesis
from ..common.project_paths import project_root
from ..evolver.adapt import AdaptationState, suggest_next_params
from ..executor.experiment import execute_experiment, load_metrics_from_result
from ..memory_store import MemoryBank
from .stop import StopClock, StopPolicy, should_stop

ExperimentFn = Callable[[Mapping[str, Any]], Mapping[str, Any]]


def load_signals(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    data = yaml.safe_load(text)
    if not isinstance(data, dict):
        raise ValueError("signals 根节点必须是 mapping")
    return data


def run_campaign_loop(
    signals_path: Path,
    run_user_fn: ExperimentFn | None = None,
) -> dict[str, Any]:
    """
    可选的批量调参：从 input 读 signals，按 stop 策略运行。
    必须提供 **experiment.command**（写出 metrics.json）或 **run_user_fn**，否则立即报错，避免空转假数。
    run_user_fn(payload) 应返回 {"record_path": str, "metrics": dict}。
    """
    root = project_root()
    data = load_signals(signals_path)
    policy = StopPolicy.from_mapping(data.get("stop") or {})
    if not policy.has_finite_exit() and not policy.allow_infinite:
        raise ValueError(
            "stop 需至少配置 max_rounds、max_seconds、goals 之一，或设置 allow_infinite: true"
        )
    exp_block = data.get("experiment")
    if not isinstance(exp_block, Mapping):
        exp_block = {}
    cmd_raw = exp_block.get("command")
    has_command = isinstance(cmd_raw, list) and bool(cmd_raw)
    if run_user_fn is None and not has_command:
        raise ValueError(
            "自动化循环需要配置 experiment.command（并在实验目录生成 metrics.json）"
            "或传入 run_user_fn。主研究流程见 docs/research-loop.md，不必使用本命令。"
        )

    campaign_id = str(data.get("campaign_id") or "default")
    family = str(data.get("family") or "default")
    param_space = data.get("param_space") or {}
    bounds = param_space.get("bounds") or {}
    mode = str(param_space.get("mode") or "random")

    meta_dir = root / "_meta" / "runs"
    meta_dir.mkdir(parents=True, exist_ok=True)
    state_path = meta_dir / f"{campaign_id}_adapt.json"
    adapt = AdaptationState.load(state_path)

    bank = MemoryBank()
    clock = StopClock()
    summary: dict[str, Any] = {
        "campaign_id": campaign_id,
        "stopped_reason": "",
        "rounds": 0,
        "last_metrics": {},
    }

    def default_run(payload: Mapping[str, Any]) -> Mapping[str, Any]:
        spec_obj = payload["spec"]
        if not isinstance(spec_obj, ExperimentSpec):
            raise TypeError("payload['spec'] 必须是 ExperimentSpec")
        result_path = execute_experiment(spec_obj, user_runner=None)
        metrics = load_metrics_from_result(result_path)
        return {"record_path": str(result_path), "metrics": metrics}

    runner = run_user_fn or default_run

    while True:
        params = suggest_next_params(bounds, mode, adapt, seed=clock.round_index + 7)

        hy_raw = data.get("hypotheses") or []
        hy_list: list[Hypothesis] = []
        for i, h in enumerate(hy_raw):
            if isinstance(h, dict) and "statement" in h:
                hy_list.append(
                    Hypothesis(
                        statement=str(h["statement"]),
                        falsifiable_if=str(h.get("falsifiable_if", "")),
                        priority=int(h.get("priority", i)),
                    )
                )

        cmd_raw = exp_block.get("command")
        env_raw = exp_block.get("env")
        command: tuple[str, ...] | None = None
        env: dict[str, str] | None = None
        if isinstance(cmd_raw, list) and cmd_raw:
            command = tuple(str(x) for x in cmd_raw)
        if isinstance(env_raw, Mapping):
            env = {str(k): str(v) for k, v in env_raw.items()}

        spec = ExperimentSpec(
            campaign_id=campaign_id,
            family=family,
            params=params,
            hypotheses=tuple(hy_list),
            notes=str(data.get("notes") or ""),
            command=command,
            env=env,
            tags=tuple(data.get("tags") or ()),
        )

        payload: dict[str, Any] = {"spec": spec}
        out = runner(payload)
        metrics_raw = out.get("metrics")
        metrics: dict[str, float] = {}
        if isinstance(metrics_raw, Mapping):
            for k, v in metrics_raw.items():
                if isinstance(v, (int, float)):
                    metrics[str(k)] = float(v)

        adapt.update_from_metrics(metrics)
        adapt.save(state_path)

        record_path = out.get("record_path")
        if record_path:
            bank.append_jsonl(
                "experiments",
                {
                    "campaign_id": campaign_id,
                    "round": clock.round_index,
                    "metrics": metrics,
                    "record_path": record_path,
                },
            )

        idx = bank.read_index()
        campaigns = idx.get("campaigns", {})
        if not isinstance(campaigns, dict):
            campaigns = {}
        if campaign_id not in campaigns:
            campaigns[campaign_id] = {"last_round": 0}
        campaigns[campaign_id]["last_round"] = clock.round_index
        idx["campaigns"] = campaigns
        bank.write_index(idx)

        clock.bump_round()
        summary["rounds"] = clock.round_index
        summary["last_metrics"] = metrics

        stop, reason = should_stop(policy, clock, metrics if metrics else None)
        if stop:
            summary["stopped_reason"] = reason
            snap = {
                "campaign_id": campaign_id,
                "stopped_reason": reason,
                "rounds": clock.round_index,
                "last_metrics": metrics,
            }
            (meta_dir / f"{campaign_id}_last_stop.json").write_text(
                json.dumps(snap, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            break

    return summary

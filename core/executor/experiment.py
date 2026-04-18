from __future__ import annotations

import json
import os
import subprocess
import uuid
from pathlib import Path
from typing import Any, Callable, Mapping

from ..common.models import ExperimentRecord, ExperimentSpec, Hypothesis, utc_now_iso
from ..common.project_paths import project_root

METRICS_JSON = "metrics.json"

Runner = Callable[[ExperimentSpec, Path], tuple[Mapping[str, float], Mapping[str, Any], bool, str | None]]


def _structure_snapshot(params: Mapping[str, Any]) -> dict[str, Any]:
    keys = sorted(str(k) for k in params.keys())
    return {
        "param_keys": keys,
        "param_dtypes": {k: type(params[k]).__name__ for k in params},
    }


def _statistics(params: Mapping[str, Any], metrics: Mapping[str, float]) -> dict[str, Any]:
    if not metrics:
        return {"note": "no_numeric_metrics"}
    vals = [float(v) for v in metrics.values()]
    return {
        "metric_count": len(vals),
        "metric_mean_scalar": sum(vals) / len(vals) if vals else 0.0,
    }


def load_metrics_json(out_dir: Path) -> tuple[dict[str, float], dict[str, Any]]:
    """读取实验目录下的 metrics.json；缺失或损坏则返回空指标与说明。"""
    path = out_dir / METRICS_JSON
    extras: dict[str, Any] = {"metrics_file": METRICS_JSON}
    if not path.is_file():
        extras["error"] = "missing_metrics_json"
        extras["expected_path"] = str(path)
        return {}, extras
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        extras["error"] = "invalid_metrics_json"
        extras["detail"] = str(e)
        return {}, extras
    if not isinstance(raw, dict):
        extras["error"] = "metrics_json_not_object"
        return {}, extras
    out: dict[str, float] = {}
    for k, v in raw.items():
        if isinstance(v, bool):
            continue
        if isinstance(v, (int, float)):
            out[str(k)] = float(v)
    return out, extras


def execute_experiment(
    spec: ExperimentSpec,
    user_runner: Runner | None = None,
) -> Path:
    """
    运行一次实验并写入 experiments/<campaign>/<id>/result.json。

    - 若提供 user_runner：以返回的指标为准。
    - 若配置 spec.command：在实验目录下执行子进程，成功时须存在 **metrics.json**（数字字段），否则 metrics 为空。
    - 若两者皆无：抛出错误，**不生成虚假指标**。
    """
    if user_runner is None and not spec.command:
        raise RuntimeError(
            "未配置 experiment.command 且未提供 user_runner。"
            "本仓库不填充占位指标。请：(1) 在 signals 中配置 command 并在工作目录写出 metrics.json；"
            "或 (2) 使用 python -m core record init 生成骨架后，将真实结果写入 result.json；"
            "或 (3) 在代码中传入 user_runner。"
        )

    root = project_root()
    exp_id = uuid.uuid4().hex[:12]
    out_dir = root / "experiments" / spec.campaign_id / exp_id
    out_dir.mkdir(parents=True, exist_ok=True)
    started = utc_now_iso()
    artifacts: list[str] = []
    err: str | None = None
    success = True
    metrics: dict[str, float] = {}
    extras: dict[str, Any] = {}

    if user_runner is not None:
        metrics_raw, extras, success, err = user_runner(spec, out_dir)
        metrics = {str(k): float(v) for k, v in metrics_raw.items() if isinstance(v, (int, float))}
    elif spec.command:
        env = dict(spec.env or {})
        try:
            proc = subprocess.run(
                list(spec.command),
                cwd=str(out_dir),
                env={**dict(os.environ), **env},
                capture_output=True,
                text=True,
                timeout=3600,
            )
            (out_dir / "stdout.txt").write_text(proc.stdout or "", encoding="utf-8")
            (out_dir / "stderr.txt").write_text(proc.stderr or "", encoding="utf-8")
            artifacts.extend(["stdout.txt", "stderr.txt"])
            success = proc.returncode == 0
            if not success:
                err = f"exit {proc.returncode}"
            loaded, m_ex = load_metrics_json(out_dir)
            metrics = loaded
            extras.update(m_ex)
        except (OSError, subprocess.SubprocessError) as e:
            success = False
            err = str(e)
            extras["subprocess_error"] = str(e)

    stats = _statistics(spec.params, metrics)
    hy_payload = [
        {"statement": h.statement, "falsifiable_if": h.falsifiable_if, "priority": h.priority}
        for h in spec.hypotheses
    ]

    record = ExperimentRecord(
        experiment_id=exp_id,
        campaign_id=spec.campaign_id,
        family=spec.family,
        params=dict(spec.params),
        hypotheses=hy_payload,
        structure=_structure_snapshot(spec.params),
        statistics=stats,
        metrics=metrics,
        metrics_extras=extras,
        artifacts=artifacts,
        started_at=started,
        finished_at=utc_now_iso(),
        notes=spec.notes,
        success=success,
        error=err,
    )
    result_path = out_dir / "result.json"
    result_path.write_text(json.dumps(record.to_json_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    return result_path


def load_metrics_from_result(path: Path) -> dict[str, float]:
    data = json.loads(path.read_text(encoding="utf-8"))
    m = data.get("metrics") or {}
    return {str(k): float(v) for k, v in m.items() if isinstance(v, (int, float))}

import json
from pathlib import Path

import pytest

from core.common.models import ExperimentSpec
from core.executor.experiment import execute_experiment, load_metrics_json


def test_execute_raises_without_command_or_runner() -> None:
    spec = ExperimentSpec(campaign_id="c", family="f", params={})
    with pytest.raises(RuntimeError, match="未配置"):
        execute_experiment(spec)


def test_load_metrics_json(tmp_path: Path) -> None:
    (tmp_path / "metrics.json").write_text(json.dumps({"a": 1.0, "b": 2}), encoding="utf-8")
    m, ex = load_metrics_json(tmp_path)
    assert m == {"a": 1.0, "b": 2.0}
    assert "error" not in ex


def test_load_metrics_json_missing(tmp_path: Path) -> None:
    m, ex = load_metrics_json(tmp_path)
    assert m == {}
    assert ex.get("error") == "missing_metrics_json"

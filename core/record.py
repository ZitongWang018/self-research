from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any, Mapping

from .common.models import ExperimentRecord, utc_now_iso
from .common.project_paths import project_root


def init_result_skeleton(
    campaign_id: str,
    family: str,
    *,
    params: Mapping[str, Any] | None = None,
    hypotheses: list[dict[str, Any]] | None = None,
    notes: str = "",
) -> Path:
    """
    创建 experiments/<campaign>/<id>/result.json 骨架，metrics 为空。
    供 Cursor 或用户在真实跑完后补全 metrics（禁止编造）。
    """
    root = project_root()
    exp_id = uuid.uuid4().hex[:12]
    out_dir = root / "experiments" / campaign_id / exp_id
    out_dir.mkdir(parents=True, exist_ok=True)
    started = utc_now_iso()
    p = params or {}
    keys = sorted(str(k) for k in p.keys())
    structure = {
        "param_keys": keys,
        "param_dtypes": {k: type(p[k]).__name__ for k in p},
    }
    hy = hypotheses or []
    record = ExperimentRecord(
        experiment_id=exp_id,
        campaign_id=campaign_id,
        family=family,
        params=dict(p),
        hypotheses=list(hy),
        structure=structure,
        statistics={"note": "fill_after_real_run"},
        metrics={},
        metrics_extras={"metrics_source": "pending", "expected_file": "metrics.json if using core run with command"},
        artifacts=[],
        started_at=started,
        finished_at=utc_now_iso(),
        notes=notes,
        success=False,
        error="skeleton_only",
    )
    path = out_dir / "result.json"
    path.write_text(json.dumps(record.to_json_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    return path

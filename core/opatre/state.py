from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any

from ..common.project_paths import project_root


class LoopPhase(str, Enum):
    observe = "observe"
    plan = "plan"
    act = "act"
    test = "test"
    reflect = "reflect"
    evolve = "evolve"
    idle = "idle"


@dataclass
class LoopState:
    phase: str
    updated_at: str
    session_id: str
    last_run_md_sha256: str | None
    last_error: str | None
    extra: dict[str, Any]

    def to_json(self) -> dict[str, Any]:
        d = asdict(self)
        return d


def _utc_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def state_path() -> Path:
    return project_root() / "_meta" / "loop_state.json"


def read_loop_state() -> LoopState | None:
    p = state_path()
    if not p.exists():
        return None
    raw = json.loads(p.read_text(encoding="utf-8"))
    return LoopState(
        phase=str(raw.get("phase") or LoopPhase.idle.value),
        updated_at=str(raw.get("updated_at") or _utc_iso()),
        session_id=str(raw.get("session_id") or "default"),
        last_run_md_sha256=raw.get("last_run_md_sha256"),
        last_error=raw.get("last_error"),
        extra=dict(raw.get("extra") or {}),
    )


def write_loop_state(
    phase: LoopPhase | str,
    *,
    session_id: str = "default",
    last_run_md_sha256: str | None = None,
    last_error: str | None = None,
    extra: dict[str, Any] | None = None,
) -> Path:
    p = state_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    ph = phase.value if isinstance(phase, LoopPhase) else str(phase)
    st = LoopState(
        phase=ph,
        updated_at=_utc_iso(),
        session_id=session_id,
        last_run_md_sha256=last_run_md_sha256,
        last_error=last_error,
        extra=extra or {},
    )
    p.write_text(json.dumps(st.to_json(), ensure_ascii=False, indent=2), encoding="utf-8")
    return p

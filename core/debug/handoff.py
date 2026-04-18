from __future__ import annotations

import json
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from ..common.project_paths import project_root


def _debug_dir() -> Path:
    d = project_root() / "_meta" / "debug"
    d.mkdir(parents=True, exist_ok=True)
    return d


def write_handoff(
    exc: BaseException,
    *,
    context: Mapping[str, Any] | None = None,
    extra_stderr: str = "",
) -> Path:
    """
    将异常写入 _meta/debug/，供 Cursor 打开 handoff.md 排查。
    返回 handoff.md 路径。
    """
    root = _debug_dir()
    ts = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    payload: dict[str, Any] = {
        "time_utc": ts,
        "error_type": type(exc).__name__,
        "message": str(exc),
        "traceback": traceback.format_exc(),
        "context": dict(context or {}),
        "stderr_tail": extra_stderr[-8000:] if extra_stderr else "",
    }
    (root / "last_error.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# Debug handoff（给 Cursor）",
        "",
        f"- 时间（UTC）：{ts}",
        f"- 类型：`{type(exc).__name__}`",
        f"- 信息：`{str(exc)}`",
        "",
        "## 上下文",
        "",
        "```json",
        json.dumps(dict(context or {}), ensure_ascii=False, indent=2),
        "```",
        "",
        "## 建议动作",
        "",
        "1. 打开 `last_error.json` 看完整 traceback。",
        "2. 若是缺包：在本仓库根目录执行 `pip install <包名>`（常见映射见 `core/debug/repair.py` 或让助手根据报错选择）。",
        "3. 修复后删除本目录下 `handoff.md` 或运行 `python -m core debug clear`，再重试原命令。",
        "",
        "## Traceback",
        "",
        "```text",
        traceback.format_exc().strip(),
        "```",
        "",
    ]
    if extra_stderr:
        lines.extend(["## 子进程 stderr（节选）", "", "```text", extra_stderr[-4000:], "```", ""])

    path = root / "handoff.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def clear_handoff() -> None:
    root = project_root() / "_meta" / "debug"
    for name in ("handoff.md", "last_error.json"):
        p = root / name
        if p.exists():
            p.unlink()

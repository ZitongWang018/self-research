from __future__ import annotations

import json
import re
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..common.project_paths import project_root

# 常见 ImportError 模块名 → PyPI 包名（仅作建议，由 LLM 最终确认）
_PIP_HINTS: dict[str, str] = {
    "yaml": "PyYAML",
    "numpy": "numpy",
    "matplotlib": "matplotlib",
    "pandas": "pandas",
    "sklearn": "scikit-learn",
    "PIL": "Pillow",
    "cv2": "opencv-python",
    "torch": "torch",
}


def _suggest_pip_lines(text: str) -> list[str]:
    lines: list[str] = []
    for m in re.finditer(r"No module named ['\"]([^'\"]+)['\"]", text):
        mod = m.group(1).split(".")[0]
        pkg = _PIP_HINTS.get(mod, mod)
        lines.append(f"pip install {pkg}   # 缺模块 `{mod}`（请核对包名）")
    if not lines and ("ImportError" in text or "ModuleNotFoundError" in text):
        lines.append("# 未能自动解析模块名，请根据上文 Traceback 自行 pip install")
    return list(dict.fromkeys(lines))


def write_handoff(
    exc: BaseException,
    *,
    context: dict[str, Any] | None = None,
    argv: list[str] | None = None,
    extra_stderr: str | None = None,
) -> tuple[Path, Path]:
    """
    写入 _meta/debug/HANDOFF.md 与 last_failure.json。
    不执行 pip；只给出建议行，由人或 Cursor 决定。
    """
    root = project_root()
    d = root / "_meta" / "debug"
    d.mkdir(parents=True, exist_ok=True)
    tb = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
    now = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    combined_for_hint = tb + "\n" + (extra_stderr or "")
    pip_suggest = _suggest_pip_lines(combined_for_hint)

    payload: dict[str, Any] = {
        "time_utc": now,
        "exception_type": type(exc).__name__,
        "message": str(exc),
        "traceback": tb,
        "argv": list(argv or []),
        "context": dict(context or {}),
        "suggested_pip": pip_suggest,
    }
    if extra_stderr:
        payload["subprocess_stderr"] = extra_stderr

    jpath = d / "last_failure.json"
    jpath.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    md_lines = [
        "# Debug 交接（给 Cursor / LLM）",
        "",
        f"- 时间（UTC）：`{now}`",
        f"- 异常：`{type(exc).__name__}`",
        "",
        "## Traceback",
        "",
        "```text",
        tb.rstrip(),
        "```",
        "",
    ]
    if extra_stderr and extra_stderr.strip():
        md_lines.extend(
            [
                "## 子进程输出（含真实报错，优先读这里）",
                "",
                "```text",
                extra_stderr.rstrip(),
                "```",
                "",
            ]
        )
    md_lines.extend(
        [
            "## 建议的依赖修复（不自动执行）",
            "",
        ]
    )
    if pip_suggest:
        for s in pip_suggest:
            md_lines.append(f"- `{s}`")
    else:
        md_lines.append("- （无自动解析的 pip 行；请读 Traceback）")
    md_lines.extend(
        [
            "",
            "## 由 LLM 决定下一步",
            "",
            "1. 阅读 Traceback，判断是缺包、路径错误还是逻辑 bug。",
            "2. 需要装包时在终端执行你认可的 `pip install …`（或改 `requirements.txt` 后再装）。",
            "3. 修改代码后重试同一命令。",
            "4. 处理完成后可运行：`python -m core debug clear` 清空交接文件。",
            "",
            "## 上下文（argv）",
            "",
            "```json",
            json.dumps(list(argv or []), ensure_ascii=False, indent=2),
            "```",
            "",
        ]
    )
    if context:
        md_lines.extend(["## 附加上下文", "", "```json", json.dumps(context, ensure_ascii=False, indent=2), "```", ""])

    mpath = d / "HANDOFF.md"
    mpath.write_text("\n".join(md_lines), encoding="utf-8")
    return mpath, jpath


def clear_handoff() -> bool:
    root = project_root()
    d = root / "_meta" / "debug"
    removed = False
    for name in ("HANDOFF.md", "last_failure.json"):
        p = d / name
        if p.exists():
            p.unlink()
            removed = True
    return removed

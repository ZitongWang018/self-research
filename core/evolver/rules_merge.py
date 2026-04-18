from __future__ import annotations

import hashlib
import re
from pathlib import Path

from ..common.project_paths import project_root

RULES_HEADER = """---
description: 从实验反思合并的规则（机器或人工追加）
globs: ["**/*"]
alwaysApply: false
---

## 已合并条目

"""

FP_LINE = re.compile(r"^-\s*fp:([a-f0-9]{16})\s")


def _fingerprint(line: str) -> str:
    return hashlib.sha256(line.strip().encode("utf-8")).hexdigest()[:16]


def append_learned_rules(lines: list[str], *, dest: Path | None = None) -> tuple[Path, int]:
    """
    将若干条规则追加到 rules/learned.mdc，按内容去重（同指纹不重复写入）。
    返回 (路径, 新写入条数)。
    """
    root = project_root()
    path = dest or (root / "rules" / "learned.mdc")
    path.parent.mkdir(parents=True, exist_ok=True)

    if not path.exists():
        path.write_text(RULES_HEADER, encoding="utf-8")

    existing = path.read_text(encoding="utf-8")
    fps: set[str] = set()
    for ln in existing.splitlines():
        m = FP_LINE.match(ln.strip())
        if m:
            fps.add(m.group(1))

    added = 0
    block: list[str] = []
    for raw in lines:
        s = raw.strip()
        if not s:
            continue
        fp = _fingerprint(s)
        if fp in fps:
            continue
        fps.add(fp)
        block.append(f"- fp:{fp} — {s}")
        added += 1

    if not block:
        return path, 0

    append_text = "\n".join(block) + "\n"
    with path.open("a", encoding="utf-8") as f:
        f.write(append_text)
    return path, added


def append_from_evolve_yaml(yaml_path: Path) -> tuple[Path, int]:
    import yaml

    raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        return project_root() / "rules" / "learned.mdc", 0
    rs = raw.get("rules")
    if not isinstance(rs, list):
        return project_root() / "rules" / "learned.mdc", 0
    lines = [str(x) for x in rs if isinstance(x, str) and x.strip()]
    return append_learned_rules(lines)

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

from .common.project_paths import project_root


class MemoryBank:
    """向 memory-bank/ 追加结构化记录，供跨轮次检索。"""

    def __init__(self, root: Path | None = None) -> None:
        self._root = (root or project_root()) / "memory-bank"
        self._root.mkdir(parents=True, exist_ok=True)

    @property
    def root(self) -> Path:
        return self._root

    def append_jsonl(self, name: str, payload: Mapping[str, Any]) -> Path:
        path = self._root / f"{name}.jsonl"
        line = json.dumps(payload, ensure_ascii=False) + "\n"
        with path.open("a", encoding="utf-8") as f:
            f.write(line)
        return path

    def write_index(self, data: Mapping[str, Any]) -> Path:
        path = self._root / "index.json"
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        return path

    def read_index(self) -> dict[str, Any]:
        path = self._root / "index.json"
        if not path.exists():
            return {}
        return json.loads(path.read_text(encoding="utf-8"))

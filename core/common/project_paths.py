from __future__ import annotations

from pathlib import Path


def project_root() -> Path:
    """仓库根目录（含 core 包与 input/、memory-bank/）。"""
    return Path(__file__).resolve().parents[2]

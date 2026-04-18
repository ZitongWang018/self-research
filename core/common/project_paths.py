from __future__ import annotations

from pathlib import Path


def project_root() -> Path:
    """仓库根目录（self-evolving-researcher/）。"""
    return Path(__file__).resolve().parents[2]

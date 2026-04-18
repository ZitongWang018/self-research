from __future__ import annotations

from pathlib import Path
from typing import Any


def try_plot_metrics(records: list[dict[str, Any]], out_dir: Path, x_key: str = "lr") -> list[Path]:
    """
    若安装 matplotlib，则对同类记录画简单散点（metric vs 某一参数）。
    未安装则返回空列表。
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return []

    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for r in records:
        params = r.get("params") or {}
        if x_key not in params:
            continue
        break
    else:
        return []

    metrics_keys: set[str] = set()
    for r in records:
        m = r.get("metrics") or {}
        if isinstance(m, dict):
            metrics_keys.update(str(k) for k in m.keys())
    for mk in sorted(metrics_keys):
        xs: list[float] = []
        ys: list[float] = []
        for r in records:
            p = r.get("params") or {}
            m = r.get("metrics") or {}
            if not isinstance(p, dict) or not isinstance(m, dict):
                continue
            if x_key not in p or mk not in m:
                continue
            try:
                xs.append(float(p[x_key]))
                ys.append(float(m[mk]))
            except (TypeError, ValueError):
                continue
        if len(xs) < 2:
            continue
        plt.figure(figsize=(6, 4))
        plt.scatter(xs, ys, alpha=0.7)
        plt.xlabel(x_key)
        plt.ylabel(mk)
        plt.title(f"{mk} vs {x_key}")
        outp = out_dir / f"scatter_{mk}_vs_{x_key}.png"
        plt.tight_layout()
        plt.savefig(outp, dpi=120)
        plt.close()
        written.append(outp)
    return written

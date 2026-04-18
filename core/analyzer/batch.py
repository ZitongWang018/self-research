from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable


def iter_result_files(experiments_root: Path) -> Iterable[Path]:
    if not experiments_root.exists():
        return
    for p in sorted(experiments_root.glob("*/*/result.json")):
        if p.is_file():
            yield p


def load_records(experiments_root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in iter_result_files(experiments_root):
        try:
            rows.append(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, json.JSONDecodeError):
            continue
    return rows


def group_by_campaign(records: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    g: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        cid = str(r.get("campaign_id") or "unknown")
        g[cid].append(r)
    return dict(g)


def group_by_family(records: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    g: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        fam = str(r.get("family") or "default")
        g[fam].append(r)
    return dict(g)


def write_campaign_table(records: list[dict[str, Any]], out_csv: Path) -> None:
    """同类 campaign 合并成一张表：实验 id、参数、主要指标、猜想条数。"""
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    if not records:
        out_csv.write_text("", encoding="utf-8")
        return
    metric_keys: set[str] = set()
    param_keys: set[str] = set()
    for r in records:
        m = r.get("metrics") or {}
        if isinstance(m, dict):
            metric_keys.update(str(k) for k in m.keys())
        p = r.get("params") or {}
        if isinstance(p, dict):
            param_keys.update(str(k) for k in p.keys())
    mk = sorted(metric_keys)
    pk = sorted(param_keys)
    fieldnames = ["experiment_id", "campaign_id", "family", "success", *pk, *mk, "n_hypotheses"]
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in records:
            params = r.get("params") or {}
            metrics = r.get("metrics") or {}
            hy = r.get("hypotheses") or []
            row: dict[str, Any] = {
                "experiment_id": r.get("experiment_id"),
                "campaign_id": r.get("campaign_id"),
                "family": r.get("family"),
                "success": r.get("success"),
                "n_hypotheses": len(hy) if isinstance(hy, list) else 0,
            }
            if isinstance(params, dict):
                for k in pk:
                    row[k] = params.get(k)
            if isinstance(metrics, dict):
                for k in mk:
                    row[k] = metrics.get(k)
            w.writerow(row)


def write_markdown_summary(records: list[dict[str, Any]], out_md: Path) -> None:
    lines: list[str] = ["# 批量对比", ""]
    by_c = group_by_campaign(records)
    for cid, rs in sorted(by_c.items()):
        lines.append(f"## Campaign `{cid}`（{len(rs)} 次）")
        lines.append("")
        best: dict[str, tuple[float, str]] = {}
        for r in rs:
            m = r.get("metrics") or {}
            if not isinstance(m, dict):
                continue
            eid = str(r.get("experiment_id"))
            for k, v in m.items():
                if not isinstance(v, (int, float)):
                    continue
                fv = float(v)
                cur = best.get(str(k))
                if cur is None or fv > cur[0]:
                    best[str(k)] = (fv, eid)
        if best:
            lines.append("| 指标 | 当前最佳 | 实验 id |")
            lines.append("| --- | --- | --- |")
            for k, (val, eid) in sorted(best.items()):
                lines.append(f"| {k} | {val:.6g} | {eid} |")
            lines.append("")
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines), encoding="utf-8")

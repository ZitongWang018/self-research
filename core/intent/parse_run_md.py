from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from ..common.project_paths import project_root


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def split_frontmatter(text: str) -> tuple[dict[str, Any], str]:
    t = text.lstrip("\ufeff").strip()
    if not t.startswith("---"):
        return {}, t
    parts = t.split("---", 2)
    if len(parts) < 3:
        return {}, t
    meta = yaml.safe_load(parts[1])
    body = parts[2].strip()
    if not isinstance(meta, dict):
        return {}, t
    return meta, body


@dataclass
class RunIntent:
    """从 input/run.md 解析出的可执行意图。"""

    raw_frontmatter: dict[str, Any]
    body_markdown: str
    campaign_id: str = "default"
    family: str = "default"
    notes: str = ""
    auto_run: bool = False
    auto_evolve_rules: bool = False
    watch_interval_seconds: float = 0.0
    stop: dict[str, Any] = field(default_factory=dict)
    param_space: dict[str, Any] = field(default_factory=dict)
    experiment: dict[str, Any] = field(default_factory=dict)
    hypotheses: list[dict[str, Any]] = field(default_factory=list)
    evolve_rules: list[str] = field(default_factory=list)
    generated_signals_path: str = "input/signals.generated.yaml"


def parse_run_md(path: Path) -> RunIntent:
    text = path.read_text(encoding="utf-8")
    meta, body = split_frontmatter(text)
    ri = RunIntent(raw_frontmatter=meta, body_markdown=body)
    ri.campaign_id = str(meta.get("campaign_id") or "default")
    ri.family = str(meta.get("family") or "default")
    ri.notes = str(meta.get("notes") or "")
    ri.auto_run = bool(meta.get("auto_run", False))
    ri.auto_evolve_rules = bool(meta.get("auto_evolve_rules", False))
    ri.watch_interval_seconds = float(meta.get("watch_interval_seconds") or 0.0)
    stop = meta.get("stop")
    ri.stop = dict(stop) if isinstance(stop, dict) else {}
    ps = meta.get("param_space")
    ri.param_space = dict(ps) if isinstance(ps, dict) else {}
    ex = meta.get("experiment")
    ri.experiment = dict(ex) if isinstance(ex, dict) else {}
    hy = meta.get("hypotheses")
    if isinstance(hy, list):
        ri.hypotheses = [dict(x) for x in hy if isinstance(x, dict)]
    er = meta.get("evolve_rules")
    if isinstance(er, list):
        ri.evolve_rules = [str(x) for x in er if isinstance(x, str) and x.strip()]
    ri.generated_signals_path = str(meta.get("generated_signals_path") or "input/signals.generated.yaml")
    return ri


def to_signals_dict(intent: RunIntent) -> dict[str, Any]:
    """与 run_campaign_loop 所读 signals 结构对齐。"""
    out: dict[str, Any] = {
        "campaign_id": intent.campaign_id,
        "family": intent.family,
        "notes": intent.notes,
        "hypotheses": intent.hypotheses,
        "param_space": intent.param_space,
        "stop": intent.stop,
    }
    if intent.experiment:
        out["experiment"] = intent.experiment
    tags = intent.raw_frontmatter.get("tags")
    if isinstance(tags, list):
        out["tags"] = tags
    return out


def write_signals_yaml(intent: RunIntent, dest: Path | None = None) -> Path:
    root = project_root()
    path = dest or (root / intent.generated_signals_path.lstrip("/"))
    path.parent.mkdir(parents=True, exist_ok=True)
    data = to_signals_dict(intent)
    path.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return path


def validate_intent_for_auto_run(intent: RunIntent) -> list[str]:
    """返回错误信息列表；空表示可自动跑。"""
    errs: list[str] = []
    cmd = intent.experiment.get("command")
    if intent.auto_run:
        if not isinstance(cmd, list) or not cmd:
            errs.append("auto_run 为 true 时需要 frontmatter.experiment.command 为非空列表，且须写出 metrics.json")
    st = intent.stop
    if intent.auto_run:
        allow_inf = bool(st.get("allow_infinite"))
        has_rounds = int(st.get("max_rounds") or 0) > 0
        has_sec = float(st.get("max_seconds") or 0) > 0
        has_goals = bool(st.get("goals"))
        if not allow_inf and not has_rounds and not has_sec and not has_goals:
            errs.append("自动运行须配置有限 stop（max_rounds / max_seconds / goals）或 allow_infinite: true")
    return errs

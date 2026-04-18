from pathlib import Path

from core.intent.parse_run_md import RunIntent, parse_run_md, to_signals_dict, validate_intent_for_auto_run


def test_parse_run_md(tmp_path: Path) -> None:
    p = tmp_path / "run.md"
    p.write_text(
        """---
campaign_id: c1
family: f1
auto_run: true
stop:
  max_rounds: 1
  goals: []
param_space:
  bounds: {}
experiment:
  command: ["echo", "x"]
hypotheses: []
---
## Observe
hello
""",
        encoding="utf-8",
    )
    ri = parse_run_md(p)
    assert ri.campaign_id == "c1"
    assert ri.auto_run is True
    assert "hello" in ri.body_markdown
    d = to_signals_dict(ri)
    assert d["campaign_id"] == "c1"
    assert d["experiment"]["command"] == ["echo", "x"]


def test_validate_auto_run() -> None:
    ok = RunIntent(
        raw_frontmatter={},
        body_markdown="",
        auto_run=True,
        stop={"max_rounds": 1},
        experiment={"command": ["true"]},
    )
    assert validate_intent_for_auto_run(ok) == []
    bad = RunIntent(
        raw_frontmatter={},
        body_markdown="",
        auto_run=True,
        stop={},
        experiment={},
    )
    assert len(validate_intent_for_auto_run(bad)) >= 1

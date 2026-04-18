import json
from pathlib import Path

from core.analyzer.batch import load_records, write_campaign_table


def test_load_and_table(tmp_path: Path) -> None:
    exp = tmp_path / "experiments" / "c1" / "e1"
    exp.mkdir(parents=True)
    payload = {
        "experiment_id": "e1",
        "campaign_id": "c1",
        "family": "f",
        "params": {"lr": 0.001},
        "metrics": {"benchmark_score": 0.5},
        "hypotheses": [],
        "success": True,
    }
    (exp / "result.json").write_text(json.dumps(payload), encoding="utf-8")
    recs = load_records(tmp_path / "experiments")
    assert len(recs) == 1
    out = tmp_path / "out.csv"
    write_campaign_table(recs, out)
    assert out.exists()

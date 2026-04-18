from core.evolver.rules_merge import append_learned_rules


def test_dedup(tmp_path) -> None:
    p, n = append_learned_rules(["rule a", "rule a"], dest=tmp_path / "learned.mdc")
    assert n == 1
    _, n2 = append_learned_rules(["rule a"], dest=p)
    assert n2 == 0

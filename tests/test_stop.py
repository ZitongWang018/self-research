from core.orchestrator.stop import MetricGoal, StopClock, StopPolicy, goals_satisfied, should_stop


def test_goals_all_met() -> None:
    g = [MetricGoal("a", "gte", 1.0)]
    assert goals_satisfied({"a": 1.0}, g, True) is True
    assert goals_satisfied({"a": 0.5}, g, True) is False


def test_should_stop_rounds() -> None:
    p = StopPolicy(max_rounds=2, max_seconds=0.0, goals=())
    c = StopClock()
    assert should_stop(p, c, {})[0] is False
    c.bump_round()
    assert should_stop(p, c, {})[0] is False
    c.bump_round()
    assert should_stop(p, c, {})[0] is True


def test_policy_finite() -> None:
    assert StopPolicy(max_rounds=1).has_finite_exit() is True
    assert StopPolicy(goals=(MetricGoal("m", "gte", 1.0),)).has_finite_exit() is True
    assert StopPolicy().has_finite_exit() is False

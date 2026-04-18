from core.debug.report import _suggest_pip_lines


def test_suggest_pip_from_traceback() -> None:
    tb = "ModuleNotFoundError: No module named 'numpy'"
    lines = _suggest_pip_lines(tb)
    assert any("numpy" in ln for ln in lines)

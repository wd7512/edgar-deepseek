import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "pareto_grid.py"


def _grid_module():
    spec = importlib.util.spec_from_file_location("pareto_grid", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _item():
    return {"equation": "b + a*cos(theta)", "initial": {"b": 1, "a": 2}, "complexity": 2.5, "parameters": 2}


def test_a_nonfinite_multistart_grid_fit_falls_back_to_one_start(monkeypatch):
    grid = _grid_module()
    calls = []

    def fake_fit(equation, cohort, max_iter, **options):
        calls.append(options.get("starts"))
        if options.get("starts") != 1:
            raise ValueError("Nonfinite fit.")
        return type("Fit", (), {"mse": 2.5, "params": [1.0]})()

    monkeypatch.setattr(grid, "fit_equation", fake_fit)
    equation, result = grid.fit_grid_row(_item(), None, 10)
    assert equation is not None
    assert calls == [10, 1]
    assert result.mse == 2.5


def test_a_grid_row_that_stays_nonfinite_is_skipped(monkeypatch):
    grid = _grid_module()

    def fake_fit(equation, cohort, max_iter, **options):
        raise ValueError("Nonfinite fit.")

    monkeypatch.setattr(grid, "fit_equation", fake_fit)
    equation, result = grid.fit_grid_row(_item(), None, 10)
    assert equation is None and result is None

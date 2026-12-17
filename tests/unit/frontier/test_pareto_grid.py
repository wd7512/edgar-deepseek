import json
import runpy
import sys
from pathlib import Path

import numpy as np
import pytest

from edgar_study.frontier import pareto_grid as grid

SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "pareto_grid.py"


def _item():
    return {"equation": "b + a*cos(theta)", "initial": {"b": 1, "a": 2}, "complexity": 2.5, "parameters": 2}


def test_grid_contrast_pairs_all_cells_on_held_trials_only():
    from edgar_study.frontier.protocol import split_trials

    x = np.tile(np.arange(24, dtype=np.float32), (4, 1))
    y = np.zeros_like(x)
    y[:, split_trials(x)[0]] = 100

    def row(values):
        return dict(
            model=lambda theta, a: theta * 0 + a,
            params=np.array(values)[:, None],
            mse=np.mean(np.square(values)),
        )

    reference = row([1, 2, 3, 4]) | {"starts": 10}
    candidate = row(np.sqrt([2, 5, 10, 17])) | {"starts": 10}
    result = grid.grid_contrasts([candidate], reference, (x, y))[0]
    assert result["delta_mse"] == pytest.approx(1, abs=1e-5)
    np.testing.assert_allclose(result["ci95"], [1, 1], atol=1e-5)
    assert result["cells"] == 4
    assert grid.grid_contrasts([candidate | {"mse": 99}], reference, (x, y)) == [None]
    assert grid.grid_contrasts([candidate | {"starts": 1}], reference, (x, y)) == [None]


def test_a_nonfinite_multistart_grid_fit_falls_back_to_one_start(monkeypatch):
    def fake_fit(equation, cohort, max_iter, **options):
        if options.get("starts") != 1:
            raise ValueError("Nonfinite fit.")
        return type("Fit", (), {"mse": 2.5, "params": [1.0]})()

    monkeypatch.setattr(grid, "fit_equation", fake_fit)
    equation, result = grid.fit_grid_row(_item(), None, 10)
    assert equation is not None
    assert result.mse == 2.5


def test_a_grid_row_that_stays_nonfinite_is_skipped(monkeypatch):
    def fake_fit(equation, cohort, max_iter, **options):
        raise ValueError("Nonfinite fit.")

    monkeypatch.setattr(grid, "fit_equation", fake_fit)
    equation, result = grid.fit_grid_row(_item(), None, 10)
    assert equation is None and result is None


def test_the_script_cli_help_lists_the_grid_options(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["pareto_grid.py", "--help"])
    with pytest.raises(SystemExit) as exited:
        runpy.run_path(str(SCRIPT), run_name="__main__")
    captured = capsys.readouterr()
    assert exited.value.code == 0
    assert "--run" in captured.out
    assert "--output" in captured.out
    assert "--grid-rows" in captured.out


def test_grid_subset_keeps_the_ends_and_the_largest_mse_drops():
    front = [{"equation": f"e{i}", "mse": mse} for i, mse in enumerate([5.0, 4.0, 3.9, 3.0, 2.9, 1.0])]
    assert [row["equation"] for row in grid.grid_subset(front, 5)] == ["e0", "e1", "e2", "e3", "e5"]
    assert [row["equation"] for row in grid.grid_subset(front, 3)] == ["e0", "e1", "e5"]
    assert [row["equation"] for row in grid.grid_subset(front, 10)] == ["e0", "e1", "e2", "e3", "e4", "e5"]


def test_diverse_starts_at_the_hardest_cell_and_spreads_from_there():
    features = np.array(
        [
            [0.0, 0.0, 0.0, 0.0, 0.0],
            [10.0, 0.0, 0.0, 0.0, 5.0],
            [0.0, 10.0, 0.0, 0.0, 10.0],
            [10.0, 10.0, 10.0, 10.0, 0.0],
        ]
    )
    assert grid.diverse(features, 1) == [2]
    assert grid.diverse(features, 3) == [2, 0, 3]


def test_collect_keeps_the_lowest_mse_fit_for_each_equation(tmp_path):
    def wave(equation, mse, initial):
        return {
            "episodes": [
                {
                    "node": "n",
                    "candidates": [
                        {
                            "status": "fitted",
                            "proposal": {"equation": equation, "initial": initial},
                            "metrics": {"mse": mse},
                        }
                    ],
                }
            ]
        }

    runs = []
    for name, fitted in [
        ("r1", wave("a+b", 3.0, {"a": 1, "b": 2})),
        ("r2", wave("a+b", 2.0, {"a": 9, "b": 2})),
        ("r3", wave("a*b", 4.0, {"a": 1, "b": 1})),
    ]:
        run = tmp_path / name
        run.mkdir()
        (run / "wave.json").write_text(json.dumps(fitted))
        runs.append(run)

    rows = grid.collect(runs)
    assert [(row["equation"], row["mse"], row["initial"]) for row in rows] == [
        ("a+b", 2.0, {"a": 9, "b": 2}),
        ("a*b", 4.0, {"a": 1, "b": 1}),
    ]


def test_neuron_features_measures_selectivity_width_and_baseline_error():
    angles = np.linspace(0, 2 * np.pi, 36, endpoint=False)
    x = np.tile(angles, (2, 1))
    y = np.full_like(x, 2.0)
    y[1] = 0.0
    y[1, 0] = 2.0

    def model(theta, b):
        return np.full(np.shape(theta), b)

    features = grid.neuron_features(x, y, [[1.0], [0.0]], model)
    np.testing.assert_allclose(
        features,
        [
            [2.5e-10, 3.21894904, 0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0, 0.0, 4.0 / 36.0],
        ],
        rtol=1e-6,
        atol=1e-6,
    )


def test_plot_writes_the_grid_png(tmp_path):
    angles = np.linspace(0, 2 * np.pi, 36, endpoint=False)
    cohort = (angles[None, :], np.full((1, 36), 1.0))
    rows = [
        {
            "model": lambda theta, b: np.full(np.shape(theta), b),
            "params": [[1.0]],
            "color": "#c2413b",
            "name": "test",
            "mse": 1.0,
        }
    ]
    path = tmp_path / "pareto_grid.png"
    grid.plot(rows, cohort, [0], path)
    assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

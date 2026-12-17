import json

import jax.numpy as jnp
import numpy as np
import pytest

from edgar_study.frontier import benchmark, compare, refit, solver_bench
from edgar_study.frontier.protocol import split_trials


def test_rust_winners_respect_training_band_and_ignore_failed_starts():
    x = np.zeros((2, 8), dtype=np.float32)
    y = np.ones_like(x)
    fits = np.array([[[10], [np.nan]], [[0], [0]]], dtype=np.float32)

    def model(theta, a):
        return a * (1.1 - jnp.cos(theta))

    best, info = solver_bench.select(model, fits, x, y)
    np.testing.assert_equal(best, [[0], [0]])
    assert info["guard_fallback_cells"] == 0
    fits[1, 0] = 11
    best, info = solver_bench.select(model, fits, x, y)
    assert best[0, 0] == 10
    assert info["guard_fallback_cells"] == 1
    fits[1, 1] = np.nan
    with pytest.raises(ValueError, match="no finite"):
        solver_bench.select(model, fits, x, y)


def test_rust_benchmark_preserves_training_split_and_returns_diagnostics():
    x = np.tile(np.linspace(0, 2 * np.pi, 48, endpoint=False), (3, 1)).astype(np.float32)
    y = 2 + np.cos(x)
    proposal = {"equation": "b+a*cos(theta)", "initial": {"a": 0.5, "b": 1}}
    spec = compare.Spec(
        "candidate", "candidate", lambda t, a, b: b + a * jnp.cos(t), lambda x, y: (0.5, 1), ("a", "b")
    )
    first = solver_bench.timed_fit(spec, (x, y), proposal, "rust", 2)
    assert first["mse"] < 1e-8
    assert first["seconds"][0] > 0 and len(first["seconds"]) == 2
    assert first["repeat_max_abs_cell_mse"] == 0
    assert first["diagnostics"]["guard_fallback_cells"] == 0
    json.dumps(first, allow_nan=False)
    y[:, split_trials(x)[1]] += 30
    other = solver_bench.timed_fit(spec, (x, y), proposal, "rust", 1)
    assert first["fitted_params"] == other["fitted_params"]
    assert other["mse"] == pytest.approx(900)
    assert "error" not in benchmark.fit(spec, (x, y), starts=1)


def test_solver_report_pairs_cells_and_refuses_changed_or_incomplete_runs():
    protocol = refit._protocol("synthetic", [42, 87], "trial", "snapshot")
    protocol.update(models=["first", "second"], repeats=1, scorer="jax-float32")

    def summary(settings, seconds, errors):
        return dict(
            protocol=settings,
            shortlist={},
            models={
                key: dict(parameter_names=["a"], cell_mse=values, seconds=[seconds])
                for key, values in zip(settings["models"], errors, strict=True)
            },
        )

    ref = summary(protocol, 6, [[1, 2], [2, 3]])
    alt = summary(protocol | solver_bench.rust_settings(), 2, [[2, 3], [1, 2]])
    report = solver_bench.paired_report(ref, alt)
    assert report["speedup"] == pytest.approx(3)
    assert report["models"]["first"]["delta_mse"] == 1
    assert report["models"]["second"]["delta_mse"] == -1
    assert report["average"]["ci95"] == [0, 0]
    alt["protocol"]["cell_ids"] = [87, 42]
    with pytest.raises(ValueError, match="cell_ids"):
        solver_bench.paired_report(ref, alt)
    alt["protocol"]["cell_ids"] = [42, 87]
    del alt["models"]["first"]
    with pytest.raises(ValueError, match="incomplete"):
        solver_bench.paired_report(ref, alt)

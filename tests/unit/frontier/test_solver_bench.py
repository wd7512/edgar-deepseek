import json

import jax.numpy as jnp
import numpy as np
import pytest

from edgar_study.frontier import benchmark, compare, solver_bench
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

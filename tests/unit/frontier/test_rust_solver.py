import json
from types import SimpleNamespace

import numpy as np
import pytest
import symbfitrs

from edgar_study.frontier import rust_solver


def _model():
    return symbfitrs.compile("a*cos(theta)+b", variables=["theta"], params=["a", "b"])


def _data():
    theta = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    xt = np.tile(theta, (2, 1)).astype(np.float32)
    yt = np.stack([2 * np.cos(theta) + 0.5, -np.cos(theta) + 1.0]).astype(np.float32)
    starts = np.array([[[0.0, 0.0], [0.0, 0.0]], [[1.0, 0.0], [0.5, 0.2]]], dtype=np.float32)
    return xt, yt, starts


def _phase_data():
    theta = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    model = symbfitrs.compile("a*cos(theta-b)", variables=["theta"])
    xt = theta.astype(np.float32)[None, :]
    yt = (2 * np.cos(theta - 0.7)).astype(np.float32)[None, :]
    starts = np.array([[[0.1, 3.0]]], dtype=np.float32)
    return model, xt, yt, starts


def _result(params, status="converged", reason="ftol", loss=0.25, nfev=3, steps=2, message=""):
    return SimpleNamespace(
        params=np.asarray(params, dtype=float),
        status=status,
        reason=reason,
        loss=loss,
        nfev=nfev,
        steps=steps,
        message=message,
    )


class _FakePool:
    respond = staticmethod(lambda job: _result(job[3]))

    def __init__(self, threads=None):
        self.threads = threads

    def fit_many(self, jobs, **kwargs):
        return [type(self).respond(job) for job in jobs]


def _install_fake(monkeypatch, respond):
    _FakePool.respond = staticmethod(respond)
    monkeypatch.setattr(rust_solver.symbfitrs, "Pool", _FakePool)
    return _FakePool


def test_solve_recovers_synthetic_parameters():
    xt, yt, starts = _data()
    xt0, yt0, starts0 = xt.copy(), yt.copy(), starts.copy()
    params, diagnostics = rust_solver.solve(_model(), xt, yt, starts, threads=2)
    assert params.shape == (2, 2, 2)
    assert params.dtype == np.float32
    np.testing.assert_allclose(params[:, 0], [[2.0, 0.5], [2.0, 0.5]], atol=1e-4)
    np.testing.assert_allclose(params[:, 1], [[-1.0, 1.0], [-1.0, 1.0]], atol=1e-4)
    assert diagnostics["jobs"] == 4
    assert diagnostics["failures"] == 0
    assert diagnostics["nonfinite"] == 0
    assert diagnostics["statuses"] == {"converged": 4}
    assert sum(diagnostics["reasons"].values()) == 4
    assert diagnostics["nfev"] > 0
    assert diagnostics["threads"] == 2
    assert diagnostics["max_iter"] == 200
    assert diagnostics["max_steps"] is None
    assert diagnostics["max_nfev"] == 201
    json.dumps(diagnostics, allow_nan=False)
    np.testing.assert_array_equal(xt, xt0)
    np.testing.assert_array_equal(yt, yt0)
    np.testing.assert_array_equal(starts, starts0)


def test_solve_accepts_a_string_expression():
    xt, yt, starts = _data()
    params, diagnostics = rust_solver.solve("a*cos(theta)+b", xt, yt, starts, max_iter=50, threads=1)
    np.testing.assert_allclose(params[:, 0], [[2.0, 0.5], [2.0, 0.5]], atol=1e-4)
    assert diagnostics["failures"] == 0


def test_solve_is_deterministic_across_thread_counts():
    xt, yt, starts = _data()
    first, first_diagnostics = rust_solver.solve(_model(), xt, yt, starts, threads=1)
    second, second_diagnostics = rust_solver.solve(_model(), xt, yt, starts, threads=2)
    third, _ = rust_solver.solve(_model(), xt, yt, starts, threads=1)
    np.testing.assert_array_equal(first, second)
    np.testing.assert_array_equal(first, third)
    assert first_diagnostics["statuses"] == second_diagnostics["statuses"]
    assert first_diagnostics["reasons"] == second_diagnostics["reasons"]
    assert first_diagnostics["nfev"] == second_diagnostics["nfev"]


def test_solve_one_step_budget_limits_work_and_displacement():
    xt, yt, starts = _data()
    params, diagnostics = rust_solver.solve(_model(), xt, yt, starts, max_iter=1)
    assert diagnostics["steps"] <= 4
    assert diagnostics["nfev"] <= 8
    assert np.all(abs(params - starts) <= 0.25 * (1 + abs(starts)))


def test_max_steps_counts_accepted_steps_despite_rejections():
    model, xt, yt, starts = _phase_data()
    legacy_params, legacy = rust_solver.solve(model, xt, yt, starts, max_iter=5, threads=1)
    np.testing.assert_allclose(legacy_params[0, 0], [-0.175, 2.0], atol=1e-4)
    assert legacy["max_iter"] == 5
    assert legacy["max_steps"] is None
    assert legacy["max_nfev"] == 6
    assert legacy["steps"] == 1
    assert legacy["nfev"] == 6
    assert legacy["statuses"] == {"max_nfev": 1}
    params, diagnostics = rust_solver.solve(model, xt, yt, starts, max_steps=5, threads=1)
    np.testing.assert_allclose(params[0, 0], [-0.01327322, 2.25915241], atol=1e-4)
    assert diagnostics["max_steps"] == 5
    assert diagnostics["max_nfev"] is None
    assert diagnostics["steps"] == 5
    assert diagnostics["nfev"] == 11
    assert diagnostics["nfev"] > diagnostics["steps"] + 1
    assert diagnostics["statuses"] == {"max_iterations": 1}
    json.dumps(diagnostics, allow_nan=False)


def test_max_steps_overrides_max_iter_and_converges():
    model, xt, yt, starts = _phase_data()
    params, diagnostics = rust_solver.solve(model, xt, yt, starts, max_iter=1, max_steps=200, threads=1)
    np.testing.assert_allclose(params[0, 0], [-2.0, 3.8415927], atol=1e-4)
    assert diagnostics["steps"] == 18
    assert diagnostics["nfev"] == 25
    assert diagnostics["nfev"] > diagnostics["steps"] + 1
    assert diagnostics["statuses"] == {"converged": 1}
    assert diagnostics["max_steps"] == 200
    assert diagnostics["max_nfev"] is None
    json.dumps(diagnostics, allow_nan=False)


def test_plateau_replays_accepted_steps_without_claiming_saved_work():
    data = _phase_data()
    ten, _ = rust_solver.solve(*data, max_steps=10)
    selected, diag = rust_solver.solve(*data, max_steps=30, plateau=1.0)
    np.testing.assert_array_equal(selected, ten)
    assert diag["selected_steps"] == 10 < diag["steps"]
    assert diag["early_selections"] == 1
    twelve, _ = rust_solver.solve(*data, max_steps=12)
    patient, info = rust_solver.solve(*data, max_steps=30, plateau=1.0, patience=3)
    np.testing.assert_array_equal(patient, twelve)
    assert info["selected_steps"] == 12
    assert info["steps"] == diag["steps"]
    final, diag = rust_solver.solve(*data, max_steps=30, plateau=1e-14)
    assert diag["selected_steps"] == diag["steps"]
    np.testing.assert_allclose(final[0, 0], [-2, 3.8415927], atol=1e-4)


def test_fit_tolerance_is_recorded_and_larger_values_stop_earlier():
    x, y, starts = _data()
    y += 0.1 * np.sin(3 * x)
    model = symbfitrs.compile("a*cos(theta-b)", variables=["theta"])
    _, loose = rust_solver.solve(model, x, y, starts, ftol=1e-4)
    _, tight = rust_solver.solve(model, x, y, starts, ftol=1e-12)
    assert loose["ftol"] == 1e-4
    assert loose["nfev"] < tight["nfev"]


def test_solve_preserves_order_across_large_batches():
    x, y, p = _data()
    xt, yt, starts = np.tile(x, (150, 1)), np.tile(y, (150, 1)), np.tile(p, (1, 150, 1))
    values, diagnostics = rust_solver.solve(_model(), xt, yt, starts, threads=1)
    np.testing.assert_allclose(values[:, ::2, 0], 2, atol=1e-4)
    np.testing.assert_allclose(values[:, 1::2, 0], -1, atol=1e-4)
    assert diagnostics["jobs"] == 600


def test_failed_and_nonfinite_rows_become_nan(monkeypatch):
    outcomes = {
        0: _result([10.0, 11.0], nfev=1),
        1: _result([1.0, 2.0], status="error", reason="", nfev=2, message="broken"),
        2: _result([1.0, 2.0], status="failure", reason="", nfev=3, message="non-finite"),
        3: _result([np.inf, 1.0], nfev=4),
        4: _result([1.0, 2.0], loss=np.inf, nfev=5),
        5: _result([50.0, 51.0], status="max_iterations", reason="", nfev=6),
        6: _result([60.0, 61.0], status="stalled", reason="", nfev=7),
    }
    _install_fake(monkeypatch, lambda job: outcomes[int(job[3][0])])
    xt = np.zeros((7, 4), dtype=np.float32)
    yt = np.ones((7, 4), dtype=np.float32)
    starts = np.array([[[c, 0.0] for c in range(7)]], dtype=np.float32)
    params, diagnostics = rust_solver.solve(_model(), xt, yt, starts, threads=1)
    np.testing.assert_array_equal(params[0, 0], [10.0, 11.0])
    np.testing.assert_array_equal(params[0, 5], [50.0, 51.0])
    np.testing.assert_array_equal(params[0, 6], [60.0, 61.0])
    assert np.isnan(params[0, 1:5]).all()
    assert diagnostics["jobs"] == 7
    assert diagnostics["failures"] == 4
    assert diagnostics["nonfinite"] == 2
    assert diagnostics["nfev"] == 28
    assert diagnostics["statuses"] == {
        "converged": 3,
        "error": 1,
        "failure": 1,
        "max_iterations": 1,
        "stalled": 1,
    }
    assert diagnostics["reasons"] == {"": 4, "ftol": 3}
    json.dumps(diagnostics, allow_nan=False)


def test_real_nonfinite_rows_become_nan():
    xt, yt, starts = _data()
    yt[1] = np.nan
    starts[0, 0, 0] = np.nan
    params, diagnostics = rust_solver.solve(_model(), xt, yt, starts, threads=2)
    assert np.isnan(params[0, 0]).all()
    assert np.isfinite(params[1, 0]).all()
    assert np.isnan(params[:, 1]).all()
    assert diagnostics["failures"] == 3
    assert diagnostics["statuses"]["failure"] == 3
    json.dumps(diagnostics, allow_nan=False)


def test_empty_starts_and_cells_return_empty_parameters():
    params, diagnostics = rust_solver.solve(
        _model(),
        np.empty((0, 4), np.float32),
        np.empty((0, 4), np.float32),
        np.empty((2, 0, 2), np.float32),
        threads=1,
    )
    assert params.shape == (2, 0, 2)
    assert params.dtype == np.float32
    assert diagnostics["jobs"] == 0
    assert diagnostics["failures"] == 0
    assert diagnostics["nfev"] == 0
    params, diagnostics = rust_solver.solve(
        _model(),
        np.empty((2, 4), np.float32),
        np.empty((2, 4), np.float32),
        np.empty((0, 2, 2), np.float32),
        threads=1,
    )
    assert params.shape == (0, 2, 2)
    assert diagnostics["jobs"] == 0


@pytest.mark.parametrize(
    "xt,yt,starts,kwargs",
    [
        (np.empty((2, 4)), np.empty((2, 4)), np.empty((2, 2)), {}),
        (np.empty((2, 4)), np.empty((2, 4)), np.empty((1, 3, 2)), {}),
        (np.empty((2, 4)), np.empty((3, 4)), np.empty((1, 2, 2)), {}),
        (np.empty(4), np.empty(4), np.empty((1, 1, 2)), {}),
        (np.empty((1, 4)), np.empty((1, 4)), np.empty((1, 1, 2)), {"max_iter": -1}),
        (np.empty((1, 4)), np.empty((1, 4)), np.empty((1, 1, 2)), {"max_steps": 0}),
        (np.empty((1, 4)), np.empty((1, 4)), np.empty((1, 1, 2)), {"max_steps": -1}),
        (np.empty((1, 4)), np.empty((1, 4)), np.empty((1, 1, 2)), {"max_steps": 1.5}),
        (np.empty((1, 4)), np.empty((1, 4)), np.empty((1, 1, 2)), {"max_steps": True}),
        (np.empty((1, 4)), np.empty((1, 4)), np.empty((1, 1, 2)), {"max_steps": "5"}),
        (np.empty((1, 4)), np.empty((1, 4)), np.empty((1, 1, 2)), {"threads": 0}),
    ],
)
def test_solve_rejects_misshapen_inputs(xt, yt, starts, kwargs):
    with pytest.raises(ValueError):
        rust_solver.solve(_model(), xt, yt, starts, **kwargs)


def test_solve_rejects_a_start_width_the_expression_does_not_have():
    with pytest.raises(ValueError, match="parameters"):
        rust_solver.solve(_model(), np.ones((1, 4)), np.ones((1, 4)), np.zeros((1, 1, 3)))

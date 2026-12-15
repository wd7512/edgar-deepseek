"""The staged benchmark fit: one spec, native training-only starts, held-out scoring, real iteration cap."""

import inspect
import json
import math

import jax.numpy as jnp
import numpy as np
import pytest

from edgar_study.frontier.benchmark import fit
from edgar_study.frontier.compare import Spec
from edgar_study.frontier.protocol import fit_training, predict, split_trials

SIGMA = 0.05
NAMES = ("b", "a", "m")


def _model(theta, b, a, m):
    return b + a * jnp.cos(theta - m)


def _estimator(theta, response):
    return (
        float(np.mean(response)),
        float((np.max(response) - np.min(response)) / 2),
        float(theta[np.argmax(response)]),
    )


def _spec(model=_model, estimator=_estimator, names=NAMES):
    return Spec("cosine", "candidate", model, estimator, names)


def _cohort(cells=4, trials=48, seed=3):
    rng = np.random.default_rng(seed)
    theta = np.tile(np.linspace(0, 2 * np.pi, trials, endpoint=False), (cells, 1))
    b = rng.uniform(0.2, 0.5, (cells, 1))
    a = rng.uniform(1.0, 2.0, (cells, 1))
    m = rng.uniform(0, 2 * np.pi, (cells, 1))
    clean = b + a * np.cos(theta - m)
    return theta.astype(np.float32), (clean + SIGMA * rng.standard_normal(clean.shape)).astype(np.float32)


def test_fit_recovers_a_synthetic_model_and_reports_held_out_and_training_mse():
    x, y = _cohort()
    result = fit(_spec(), (x, y), starts=3, max_iter=60)
    assert set(result) == {
        "kind",
        "parameters",
        "parameter_names",
        "fitted_params",
        "mse",
        "training_mse",
        "cell_mse",
        "cell_training_mse",
    }
    assert result["kind"] == "candidate"
    assert type(result["parameters"]) is int and result["parameters"] == len(NAMES)
    assert result["parameter_names"] == list(NAMES)
    fitted_params = np.asarray(result["fitted_params"])
    assert fitted_params.shape == (len(x), len(NAMES))
    assert np.isfinite(fitted_params).all()
    assert len(result["cell_mse"]) == len(result["cell_training_mse"]) == len(x)
    assert all(math.isfinite(v) for v in result["cell_mse"] + result["cell_training_mse"])
    assert result["mse"] == pytest.approx(float(np.mean(result["cell_mse"])))
    assert result["training_mse"] == pytest.approx(float(np.mean(result["cell_training_mse"])))
    assert result["training_mse"] < 4 * SIGMA**2
    assert result["mse"] < 4 * SIGMA**2
    json.dumps(result)

    _, held = split_trials(x)
    xh, yh = x[:, held], y[:, held]
    predicted = predict(_model, jnp.asarray(xh), jnp.asarray(fitted_params))
    recomputed_cell_mse = np.mean((np.asarray(predicted) - yh) ** 2, axis=1)
    assert recomputed_cell_mse == pytest.approx(result["cell_mse"], rel=1e-6, abs=1e-12)
    assert (
        np.argsort(recomputed_cell_mse, kind="stable").tolist()
        == np.argsort(result["cell_mse"], kind="stable").tolist()
    )


def test_held_out_responses_never_influence_the_training_fit():
    x, y = _cohort()
    clean = fit(_spec(), (x, y), starts=2, max_iter=40)
    _, held = split_trials(x)
    perturbed = y.copy()
    perturbed[:, held] += 10
    changed = fit(_spec(), (x, perturbed), starts=2, max_iter=40)
    assert changed["fitted_params"] == clean["fitted_params"]
    assert changed["cell_training_mse"] == pytest.approx(clean["cell_training_mse"])
    assert changed["training_mse"] == pytest.approx(clean["training_mse"])
    assert changed["mse"] > clean["mse"] + 10


def test_invalid_inputs_return_an_error_dict_not_an_exception():
    x, y = _cohort(cells=2, trials=12)
    bad_y = y.copy()
    bad_y[0, 0] = np.nan
    cases = [
        ((x, bad_y), {}),
        ((x, y[:, :6]), {}),
        ((x[:, :1], y[:, :1]), {}),
        (None, {}),
        ((x, y), {"starts": 0}),
        ((x, y), {"max_iter": -1}),
    ]
    for cohort, kwargs in cases:
        result = fit(_spec(), cohort, **kwargs)
        assert set(result) == {"kind", "parameters", "error"}
        assert result["kind"] == "candidate"
        assert type(result["parameters"]) is int and result["parameters"] == len(NAMES)
        assert isinstance(result["error"], str) and result["error"]
        json.dumps(result)


def test_a_failing_estimator_is_reported_in_the_error_dict():
    def estimator(theta, response):
        raise ValueError("no start")

    result = fit(_spec(estimator=estimator), _cohort(cells=2, trials=12), starts=1)
    assert set(result) == {"kind", "parameters", "error"}
    assert "no start" in result["error"]


def _slow_model(theta, p, q):
    return jnp.where(theta < 1.0, 1.0 - p, 1e5 * (q - p * p) ** 2)


def _slow_estimator(theta, response):
    return (-1.2, 1.0)


def _slow_cohort():
    x = np.tile(np.array([0.0, 2.0] * 20, dtype=np.float32), (1, 1))
    return x, np.zeros_like(x)


def test_iterations_beyond_the_legacy_limit_of_100_really_improve_the_fit():
    x, y = _slow_cohort()
    spec = _spec(_slow_model, _slow_estimator, ("p", "q"))
    at_legacy_cap = fit(spec, (x, y), starts=1, max_iter=100)
    at_approved_cap = fit(spec, (x, y), starts=1, max_iter=200)
    assert at_legacy_cap["training_mse"] > 0.1
    assert at_approved_cap["training_mse"] < at_legacy_cap["training_mse"] / 10

    train, _ = split_trials(x)
    xt, yt = x[:, train], y[:, train]
    for budget, result in ((100, at_legacy_cap), (200, at_approved_cap)):
        params = fit_training(
            _slow_model,
            _slow_estimator,
            xt,
            yt,
            budget,
            starts=1,
            seed=0,
            fitter="lm-bounded",
            guard=True,
            relative_step=True,
        )
        oracle = float(
            np.mean((np.asarray(predict(_slow_model, jnp.asarray(xt), jnp.asarray(params))) - yt) ** 2)
        )
        assert result["training_mse"] == pytest.approx(oracle)


def test_the_default_budget_is_ten_starts_and_two_hundred_iterations():
    parameters = inspect.signature(fit).parameters
    assert (parameters["starts"].default, parameters["max_iter"].default, parameters["seed"].default) == (
        10,
        200,
        0,
    )

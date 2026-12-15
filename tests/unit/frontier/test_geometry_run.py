import copy
import importlib.util
import json
import sys
import types

import jax.numpy as jnp
import numpy as np
import pytest

if importlib.util.find_spec("edgar_study.frontier.population") is None:
    _stub = types.ModuleType("edgar_study.frontier.population")

    def _missing(*args, **kwargs):
        raise AssertionError("population module is not available in this worktree")

    _stub.empirical = _missing
    _stub.matched = _missing
    _stub.noiseless = _missing
    _stub.metrics = _missing
    sys.modules[_stub.__name__] = _stub

from edgar_study import geometry
from edgar_study.frontier import geometry_run
from edgar_study.frontier.compare import Spec
from edgar_study.frontier.geometry_run import run

DIGEST = "synthetic-digest"
CELL_IDS = [101, 103, 107]
SHORTLIST = {"manual-1": {"equation": "b+a*cos(theta-m)", "initial": {"b": 0.0, "a": 1.0, "m": 0.0}}}


def _cos(theta, b, a, m):
    return b + a * jnp.cos(theta - m)


def _maybe_nan(theta, a):
    return jnp.where(a > 0, jnp.nan, jnp.cos(theta))


def _late_nan(theta, a):
    return jnp.where((a > 0) & (theta > 3.0), jnp.nan, jnp.cos(theta))


def _spec(name, model, names, kind="candidate"):
    return Spec(name, kind, model, lambda *args: (), names)


def _install_specs(monkeypatch, specs):
    def fake_specs(upstream, proposals):
        return list(specs)

    monkeypatch.setattr(geometry_run.compare, "_specs", fake_specs)


@pytest.fixture
def fake_population(monkeypatch):
    def empirical(y, angles, *, seed=0):
        values = np.asarray(y, dtype=float)
        angle_values = np.asarray(angles, dtype=float)
        spectrum = np.array([values.mean(), float(len(angle_values)), float(seed), angle_values.mean()])
        return spectrum, values + float(seed)

    def matched(predictions, angles, noise, *, seed=0):
        values = np.asarray(predictions, dtype=float)
        angle_values = np.asarray(angles, dtype=float)
        combined = values + np.asarray(noise, dtype=float)
        return np.array([combined.mean(), float(values.shape[1]), float(seed), angle_values.mean()])

    def noiseless(curves):
        values = np.asarray(curves, dtype=float)
        return np.array([values.mean(), float(values.shape[1]), values[0, 0], values[-1, -1]])

    def metrics(spectrum):
        values = [float(value) for value in np.asarray(spectrum, dtype=float)[:49]]
        return {
            "alpha": values[0],
            "M": values[1],
            "positive_count": int(sum(value > 0 for value in values)),
            "eigenvalues": values,
        }

    monkeypatch.setattr(geometry_run.population, "empirical", empirical)
    monkeypatch.setattr(geometry_run.population, "matched", matched)
    monkeypatch.setattr(geometry_run.population, "noiseless", noiseless)
    monkeypatch.setattr(geometry_run.population, "metrics", metrics)


def _angles():
    return np.linspace(0.0, 2 * np.pi, 8, endpoint=False)


def _cohort(angles=None, cells=3):
    row = _angles() if angles is None else np.asarray(angles, dtype=float)
    x = np.tile(row, (cells, 1))
    y = np.zeros((cells, len(row)))
    if cells >= 3:
        y[0] = [0.0, 1.0] * (len(row) // 2)
        y[1] = 1.0
        y[2] = 2.0
    return x, y


def _row(spec, params):
    return {
        "kind": spec.kind,
        "parameters": len(spec.names),
        "parameter_names": list(spec.names),
        "fitted_params": np.asarray(params, dtype=float).tolist(),
    }


def _summary(models, cell_ids=CELL_IDS):
    return {
        "models": models,
        "protocol": {
            "protocol": "native",
            "dataset_protocol": "strict-holdout-v1",
            "cohort": "exploration",
            "dataset_sha256": DIGEST,
            "cells": len(cell_ids),
            "cell_ids": list(cell_ids),
        },
        "shortlist": copy.deepcopy(SHORTLIST),
    }


def _assert_metrics(actual, eigenvalues):
    assert set(actual) == {"alpha", "M", "positive_count", "eigenvalues"}
    assert actual["alpha"] == pytest.approx(eigenvalues[0], abs=1e-5)
    assert actual["M"] == pytest.approx(eigenvalues[1], abs=1e-5)
    assert actual["positive_count"] == int(sum(value > 0 for value in eigenvalues))
    assert actual["eigenvalues"] == pytest.approx(list(eigenvalues), abs=1e-5)
    assert type(actual["positive_count"]) is int


def test_run_reports_data_matched_and_noiseless_metrics(monkeypatch, fake_population):
    cosine = _spec("cosine", _cos, ("b", "a", "m"))
    broken = _spec("broken", _cos, ("b", "a", "m"))
    _install_specs(monkeypatch, [cosine, broken])
    cohort = _cohort()
    angles, y = cohort[0][0], cohort[1]
    params = np.array([[1.0, 2.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, np.pi / 2]])
    summary = _summary(
        {
            "cosine": _row(cosine, params),
            "broken": {"kind": "candidate", "parameters": 3, "error": "synthetic boom"},
        }
    )

    result = run(summary, object(), cohort, DIGEST, CELL_IDS, seed=7)

    assert set(result) == {"seed", "protocol", "data", "models"}
    assert result["seed"] == 7
    assert result["protocol"] == summary["protocol"]
    _assert_metrics(result["data"], [y.mean(), len(angles), 7.0, angles.mean()])

    assert list(result["models"]) == ["cosine", "broken"]
    assert result["models"]["broken"] == {"error": "synthetic boom"}

    predicted = params[:, 0:1] + params[:, 1:2] * np.cos(angles[None, :] - params[:, 2:3])
    noise = y + 7.0
    _assert_metrics(
        result["models"]["cosine"]["matched"],
        [(predicted + noise).mean(), len(angles), 7.0, angles.mean()],
    )

    centres = geometry.bin_centres(256)
    curves = params[:, 0:1] + params[:, 1:2] * np.cos(centres[None, :] - params[:, 2:3])
    _assert_metrics(
        result["models"]["cosine"]["noiseless"],
        [curves.mean(), len(centres), curves[0, 0], curves[-1, -1]],
    )
    json.dumps(result, allow_nan=False)


def test_run_turns_nonfinite_predictions_into_a_model_error(monkeypatch, fake_population):
    cosine = _spec("cosine", _cos, ("b", "a", "m"))
    maybe_nan = _spec("maybe_nan", _maybe_nan, ("a",))
    _install_specs(monkeypatch, [cosine, maybe_nan])
    summary = _summary(
        {
            "cosine": _row(cosine, [[0.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 1.0, 0.0]]),
            "maybe_nan": _row(maybe_nan, [[0.0], [1.0], [0.0]]),
        }
    )

    result = run(summary, object(), _cohort(), DIGEST, CELL_IDS)

    assert set(result["models"]["maybe_nan"]) == {"error"}
    assert "nonfinite" in result["models"]["maybe_nan"]["error"]
    assert set(result["models"]["cosine"]) == {"matched", "noiseless"}
    json.dumps(result, allow_nan=False)


def test_run_turns_nonfinite_synthetic_curves_into_a_model_error(monkeypatch, fake_population):
    late_nan = _spec("late_nan", _late_nan, ("a",))
    _install_specs(monkeypatch, [late_nan])
    summary = _summary({"late_nan": _row(late_nan, [[0.0], [1.0], [0.0]])})
    cohort = _cohort(angles=np.linspace(0.0, 1.0, 8, endpoint=False))

    result = run(summary, object(), cohort, DIGEST, CELL_IDS)

    assert set(result["models"]["late_nan"]) == {"error"}
    assert "nonfinite" in result["models"]["late_nan"]["error"]
    json.dumps(result, allow_nan=False)


def test_run_verifies_digest_protocol_cells_names_and_params(monkeypatch, fake_population):
    spec = _spec("cosine", _cos, ("b", "a", "m"))
    _install_specs(monkeypatch, [spec])
    cohort = _cohort()
    valid = _summary({"cosine": _row(spec, [[1.0, 2.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])})

    def rejected(summary, digest=DIGEST, ids=CELL_IDS, data=None, match=""):
        with pytest.raises(ValueError, match=match):
            run(summary, object(), cohort if data is None else data, digest, ids)

    rejected(valid, digest="other-digest", match="dataset digest")
    rejected(valid, ids=list(reversed(CELL_IDS)), match="cell_ids")
    rejected(valid, data=(cohort[0][:2], cohort[1][:2]), match="cohort")

    unshared = (cohort[0].copy(), cohort[1])
    unshared[0][1, 0] += 0.1
    rejected(valid, data=unshared, match="shared")

    cases = []
    summary = copy.deepcopy(valid)
    summary["protocol"]["cohort"] = "confirmation"
    cases.append((summary, "exploration protocol"))

    summary = copy.deepcopy(valid)
    summary["protocol"]["cell_ids"] = list(reversed(CELL_IDS))
    cases.append((summary, "cell_ids"))

    summary = copy.deepcopy(valid)
    summary["protocol"]["cells"] = 2
    cases.append((summary, "cell_ids"))

    summary = copy.deepcopy(valid)
    summary["models"]["extra"] = _row(spec, [[0.0, 1.0, 0.0]] * 3)
    cases.append((summary, "model names"))

    summary = copy.deepcopy(valid)
    summary["models"] = {}
    cases.append((summary, "model names"))

    summary = copy.deepcopy(valid)
    summary["models"]["cosine"]["kind"] = "control"
    cases.append((summary, "kind"))

    summary = copy.deepcopy(valid)
    summary["models"]["cosine"]["parameter_names"] = ["a", "b", "m"]
    cases.append((summary, "parameter_names"))

    summary = copy.deepcopy(valid)
    summary["models"]["cosine"]["parameters"] = 2
    cases.append((summary, "parameters"))

    summary = copy.deepcopy(valid)
    summary["models"]["cosine"]["fitted_params"] = summary["models"]["cosine"]["fitted_params"][:2]
    cases.append((summary, "fitted_params"))

    summary = copy.deepcopy(valid)
    summary["models"]["cosine"]["fitted_params"] = [
        row[:2] for row in summary["models"]["cosine"]["fitted_params"]
    ]
    cases.append((summary, "fitted_params"))

    for summary, match in cases:
        rejected(summary, match=match)

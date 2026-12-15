import copy
import json

import jax.numpy as jnp
import numpy as np
import pytest

from edgar_study.frontier import curve_audit
from edgar_study.frontier.compare import Spec
from edgar_study.frontier.curve_audit import audit

DIGEST = "synthetic-digest"
CELL_IDS = [101, 103, 107]
SHORTLIST = {"manual-1": {"equation": "b+a*cos(theta-m)", "initial": {"b": 0.0, "a": 1.0, "m": 0.0}}}


def _cos(theta, b, a, m):
    return b + a * jnp.cos(theta - m)


def _maybe_nan(theta, a):
    return jnp.where(a > 0, jnp.nan, jnp.cos(theta))


def _skew(theta, height, left, right):
    delta = jnp.arctan2(jnp.sin(theta), jnp.cos(theta))
    slope = jnp.where(delta < 0, height * (1.0 + delta / left), height * (1.0 - delta / right))
    return jnp.maximum(slope, 0.0)


def _power(theta, b, a, m, k):
    return b + a * jnp.abs(jnp.cos(theta - m)) ** k


def _spec(name, model, names, kind="candidate"):
    return Spec(name, kind, model, lambda *args: (), names)


def _install_specs(monkeypatch, specs):
    def fake_specs(upstream, proposals):
        return list(specs)

    monkeypatch.setattr(curve_audit.compare, "_specs", fake_specs)


def _cohort(cells=3):
    x = np.tile(np.linspace(0.0, 2 * np.pi, 8, endpoint=False), (cells, 1)).astype(np.float32)
    y = np.zeros((cells, 8), dtype=np.float32)
    if cells >= 3:
        y[0] = [0.0, 1.0] * 4
        y[1] = 1.0
    return x, y


def _row(spec, params):
    return {
        "kind": spec.kind,
        "parameters": len(spec.names),
        "parameter_names": list(spec.names),
        "fitted_params": np.asarray(params, dtype=np.float32).tolist(),
    }


def _summary(models, cell_ids=CELL_IDS, shortlist=SHORTLIST):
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
        "shortlist": shortlist,
    }


def test_audit_reports_compact_aggregates_and_failed_models(monkeypatch):
    cosine = _spec("cosine", _cos, ("b", "a", "m"))
    broken = _spec("broken", _cos, ("b", "a", "m"))
    upstream = object()
    _install_specs(monkeypatch, [cosine, broken])
    summary = _summary(
        {
            "cosine": _row(cosine, [[1.0, 2.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, np.pi / 2]]),
            "broken": {"kind": "candidate", "parameters": 3, "error": "synthetic boom"},
        }
    )

    result = audit(summary, upstream, _cohort(), DIGEST, CELL_IDS)

    assert list(result) == ["cosine", "broken"]
    assert result["broken"] == {"error": "synthetic boom"}
    cosine_result = result["cosine"]
    assert set(cosine_result) == {
        "n",
        "nonfinite",
        "flat",
        "band_violation_count",
        "max_endpoint_mismatch",
        "max_largest_jump",
        "median_harmonic_1",
        "median_harmonic_2",
        "median_peak_minus_opposite",
        "median_width_degrees",
        "median_abs_asymmetry",
        "tied_peak_count",
        "undefined_width_count",
    }
    assert cosine_result["n"] == 3
    assert cosine_result["nonfinite"] == 0
    assert cosine_result["flat"] == 1
    assert cosine_result["band_violation_count"] == 1
    assert cosine_result["max_endpoint_mismatch"] == pytest.approx(0.0, abs=1e-5)
    assert cosine_result["max_largest_jump"] == pytest.approx(2 * np.sin(2 * np.pi / 7200), rel=1e-3)
    assert cosine_result["median_harmonic_1"] == pytest.approx(0.5, abs=1e-5)
    assert cosine_result["median_harmonic_2"] == pytest.approx(0.0, abs=1e-5)
    assert cosine_result["median_peak_minus_opposite"] == pytest.approx(2.0)
    assert cosine_result["median_width_degrees"] == pytest.approx(180.0, rel=1e-3)
    assert cosine_result["median_abs_asymmetry"] == pytest.approx(0.0, abs=1e-6)
    assert cosine_result["tied_peak_count"] == 1
    assert cosine_result["undefined_width_count"] == 1
    assert all(type(value) in (int, float) for value in cosine_result.values())
    json.dumps(result, allow_nan=False)


def test_audit_counts_nonfinite_curves_and_reports_undefined_aggregates_as_none(monkeypatch):
    spec = _spec("maybe_nan", _maybe_nan, ("a",))
    _install_specs(monkeypatch, [spec])
    cohort = _cohort()

    one_nan = audit(
        _summary({"maybe_nan": _row(spec, [[0.0], [1.0], [0.0]])}), object(), cohort, DIGEST, CELL_IDS
    )
    all_nan = audit(
        _summary({"maybe_nan": _row(spec, [[1.0], [1.0], [1.0]])}), object(), cohort, DIGEST, CELL_IDS
    )

    result = one_nan["maybe_nan"]
    assert result["nonfinite"] == 1
    assert result["flat"] == 0
    assert result["band_violation_count"] == 0
    assert result["max_endpoint_mismatch"] == pytest.approx(0.0, abs=1e-5)
    assert result["median_harmonic_1"] == pytest.approx(0.5, abs=1e-5)
    assert result["median_peak_minus_opposite"] == pytest.approx(2.0)
    assert result["median_width_degrees"] == pytest.approx(180.0, rel=1e-3)
    assert result["median_abs_asymmetry"] == pytest.approx(0.0, abs=1e-6)
    assert result["tied_peak_count"] == 0
    assert result["undefined_width_count"] == 1

    undefined = all_nan["maybe_nan"]
    assert undefined["nonfinite"] == 3
    assert undefined["max_endpoint_mismatch"] is None
    assert undefined["max_largest_jump"] is None
    assert undefined["median_harmonic_1"] is None
    assert undefined["median_harmonic_2"] is None
    assert undefined["median_peak_minus_opposite"] is None
    assert undefined["median_width_degrees"] is None
    assert undefined["median_abs_asymmetry"] is None
    assert undefined["tied_peak_count"] == 0
    assert undefined["undefined_width_count"] == 3
    json.dumps(all_nan, allow_nan=False)


def test_audit_evaluates_models_in_bounded_chunks_on_the_full_grid(monkeypatch):
    spec = _spec("cosine", _cos, ("b", "a", "m"))
    _install_specs(monkeypatch, [spec])
    monkeypatch.setattr(curve_audit, "CHUNK_CELLS", 16)
    cells = 65
    cell_ids = list(range(cells))
    params = np.tile([0.0, 1.0, 0.0], (cells, 1))
    params[-1, 1] = 5
    summary = _summary({"cosine": _row(spec, params)}, cell_ids)

    result = audit(summary, object(), _cohort(cells), DIGEST, cell_ids)

    assert result["cosine"]["n"] == cells
    assert result["cosine"]["max_largest_jump"] == pytest.approx(5 * np.sin(2 * np.pi / 7200), abs=3e-6)


def test_audit_reports_asymmetric_peak_width_aggregates(monkeypatch):
    spec = _spec("skew", _skew, ("height", "left", "right"))
    _install_specs(monkeypatch, [spec])
    summary = _summary({"skew": _row(spec, [[2.0, 1.0, 3.0], [1.0, 2.0, 1.0], [0.0, 1.0, 1.0]])})

    result = audit(summary, object(), _cohort(), DIGEST, CELL_IDS)["skew"]

    assert set(result) == {
        "n",
        "nonfinite",
        "flat",
        "band_violation_count",
        "max_endpoint_mismatch",
        "max_largest_jump",
        "median_harmonic_1",
        "median_harmonic_2",
        "median_peak_minus_opposite",
        "median_width_degrees",
        "median_abs_asymmetry",
        "tied_peak_count",
        "undefined_width_count",
    }
    assert result["flat"] == 1
    assert result["median_width_degrees"] == pytest.approx(100.267614147, rel=1e-3)
    assert result["median_abs_asymmetry"] == pytest.approx(5.0 / 12.0, rel=1e-3)
    assert result["tied_peak_count"] == 1
    assert result["undefined_width_count"] == 1
    assert type(result["tied_peak_count"]) is int
    assert type(result["undefined_width_count"]) is int
    assert type(result["median_width_degrees"]) is float
    assert type(result["median_abs_asymmetry"]) is float
    json.dumps(result, allow_nan=False)


def test_audit_adds_power_audit_only_for_candidate_with_shortlist_equation(monkeypatch):
    power = _spec("pow", _power, ("b", "a", "m", "k"))
    plain = _spec("plain", _cos, ("b", "a", "m"))
    reference = _spec("reference", _cos, ("b", "a", "m"), kind="control")
    _install_specs(monkeypatch, [power, plain, reference])
    shortlist = {
        "pow": {
            "equation": "b+a*abs(cos(theta-m))**k",
            "initial": {"b": 0.0, "a": 1.0, "m": 0.0, "k": 2.0},
        },
        "plain": {"initial": {"b": 0.0, "a": 1.0, "m": 0.0}},
    }
    summary = _summary(
        {
            "pow": _row(power, [[0.0, 1.0, 0.0, -1.0], [0.0, 1.0, 0.0, 0.5], [0.0, 1.0, 0.0, 0.0]]),
            "plain": _row(plain, [[0.0, 1.0, 0.0]] * 3),
            "reference": _row(reference, [[0.0, 1.0, 0.0]] * 3),
        },
        shortlist=shortlist,
    )

    result = audit(summary, object(), _cohort(), DIGEST, CELL_IDS)

    assert result["pow"]["power_audit"] == {
        "checked_terms": 1,
        "negative_exponent_cells": 1,
        "fractional_cusp_cells": 1,
        "zero_exponent_cells": 1,
        "unsupported_powers": 0,
    }
    assert all(type(value) is int for value in result["pow"]["power_audit"].values())
    assert result["pow"]["undefined_width_count"] == 1
    assert "power_audit" not in result["plain"]
    assert "power_audit" not in result["reference"]
    json.dumps(result, allow_nan=False)


def test_audit_accepts_all_response_protocol_only_with_correct_trial_count(monkeypatch):
    spec = _spec("cosine", _cos, ("b", "a", "m"))
    _install_specs(monkeypatch, [spec])
    cohort = _cohort()
    trials = cohort[0].shape[1]
    params = [[1.0, 2.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
    summary = _summary({"cosine": _row(spec, params)})
    summary["protocol"].update({"response_target": "all-trials-d3-scale", "n_trials": trials})

    accepted = audit(summary, object(), cohort, DIGEST, CELL_IDS)["cosine"]
    assert accepted["n"] == 3
    assert accepted["median_width_degrees"] == pytest.approx(180.0, rel=1e-3)
    assert accepted["undefined_width_count"] == 1

    wrong_count = copy.deepcopy(summary)
    wrong_count["protocol"]["n_trials"] = trials - 1
    with pytest.raises(ValueError, match="n_trials"):
        audit(wrong_count, object(), cohort, DIGEST, CELL_IDS)

    missing_count = copy.deepcopy(summary)
    del missing_count["protocol"]["n_trials"]
    with pytest.raises(ValueError, match="n_trials"):
        audit(missing_count, object(), cohort, DIGEST, CELL_IDS)

    wrong_target = copy.deepcopy(summary)
    wrong_target["protocol"]["response_target"] = "all-trials"
    with pytest.raises(ValueError, match="response_target"):
        audit(wrong_target, object(), cohort, DIGEST, CELL_IDS)

    missing_target = copy.deepcopy(summary)
    del missing_target["protocol"]["response_target"]
    with pytest.raises(ValueError, match="response_target"):
        audit(missing_target, object(), cohort, DIGEST, CELL_IDS)


def test_audit_verifies_digest_protocol_cells_names_and_params(monkeypatch):
    spec = _spec("cosine", _cos, ("b", "a", "m"))
    _install_specs(monkeypatch, [spec])
    cohort = _cohort()
    valid = _summary({"cosine": _row(spec, [[1.0, 2.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])})

    def rejected(summary, digest=DIGEST, ids=CELL_IDS, data=None, match=""):
        with pytest.raises(ValueError, match=match):
            audit(summary, object(), cohort if data is None else data, digest, ids)

    rejected(valid, digest="other-digest", match="dataset digest")
    rejected(valid, ids=list(reversed(CELL_IDS)), match="cell_ids")
    rejected(valid, data=(cohort[0][:2], cohort[1][:2]), match="cohort")

    cases = []
    summary = copy.deepcopy(valid)
    summary["protocol"]["cohort"] = "confirmation"
    cases.append((summary, "exploration protocol"))

    summary = copy.deepcopy(valid)
    summary["protocol"]["cell_ids"] = list(reversed(CELL_IDS))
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

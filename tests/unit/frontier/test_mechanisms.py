import copy
import json
import math

import numpy as np
import pytest

from edgar_study import geometry
from edgar_study.frontier import geometry_run, mechanisms
from edgar_study.frontier.mechanisms import compare_runs, run
from edgar_study.paper_models import ai_model, parameter_names

DIGEST = "synthetic-digest"
CELL_IDS = [101, 103, 107]
NAMES = parameter_names(ai_model)


def _params():
    return np.array(
        [
            [0.5, 1.0, 2.0, 1.0, 0.6, 0.5, 0.7, 0.4, 1.5, 2.0, 0.1],
            [1.0, 0.5, 1.5, 0.5, 0.5, 0.6, 0.4, 0.7, 2.0, 1.2, -0.1],
            [2.0, 2.0, 1.0, 2.0, 0.4, 0.7, 0.5, 0.6, 1.1, 1.8, 0.0],
        ],
        dtype=float,
    )


def _summary(params=None):
    params = _params() if params is None else params
    return {
        "models": {
            "paper_equation": {
                "kind": "control",
                "parameters": len(NAMES),
                "parameter_names": list(NAMES),
                "fitted_params": np.asarray(params, dtype=float).tolist(),
            }
        },
        "protocol": {
            "protocol": "native",
            "dataset_protocol": "strict-holdout-v1",
            "cohort": "exploration",
            "dataset_sha256": DIGEST,
            "cells": len(CELL_IDS),
            "cell_ids": list(CELL_IDS),
        },
        "shortlist": {},
    }


def _cohort():
    angles = np.linspace(0.0, 2 * np.pi, 8, endpoint=False)
    x = np.tile(angles, (len(CELL_IDS), 1))
    y = np.zeros_like(x)
    y[0] = [0.0, 1.0] * 4
    y[1] = 1.0
    y[2] = 2.0
    return x, y


def test_run_rejects_digest_protocol_ids_shared_finite_and_bad_paper_row():
    cohort = _cohort()
    valid = _summary()

    def rejected(summary, data=None, digest=DIGEST, ids=CELL_IDS, match=""):
        snapshot = copy.deepcopy(summary)
        cohort_snapshot = copy.deepcopy(data) if data is not None else None
        with pytest.raises(ValueError, match=match):
            run(summary, object(), cohort if data is None else data, digest, ids)
        assert summary == snapshot
        if cohort_snapshot is not None:
            assert np.array_equal(data[0], cohort_snapshot[0], equal_nan=True)
            assert np.array_equal(data[1], cohort_snapshot[1], equal_nan=True)

    rejected(valid, digest="other-digest", match="dataset digest")
    rejected(valid, ids=list(reversed(CELL_IDS)), match="cell_ids")

    summary = copy.deepcopy(valid)
    summary["protocol"]["cohort"] = "confirmation"
    rejected(summary, match="exploration protocol")

    summary = copy.deepcopy(valid)
    summary["protocol"]["cell_ids"] = list(reversed(CELL_IDS))
    rejected(summary, match="cell_ids")

    unshared = (cohort[0].copy(), cohort[1])
    unshared[0][1, 0] += 0.1
    rejected(valid, data=unshared, match="shared")

    nonfinite = (cohort[0].copy(), cohort[1].copy())
    nonfinite[1][0, 0] = np.nan
    rejected(valid, data=nonfinite, match="nonfinite")

    summary = copy.deepcopy(valid)
    del summary["models"]["paper_equation"]
    rejected(summary, match="paper_equation")

    summary = copy.deepcopy(valid)
    summary["models"]["paper_equation"] = {"kind": "control", "parameters": 11, "error": "synthetic boom"}
    rejected(summary, match="failed")

    summary = copy.deepcopy(valid)
    summary["models"]["paper_equation"]["parameter_names"] = list(reversed(NAMES))
    rejected(summary, match="parameter_names")

    summary = copy.deepcopy(valid)
    summary["models"]["paper_equation"]["parameters"] = 10
    rejected(summary, match="parameters")

    summary = copy.deepcopy(valid)
    summary["models"]["paper_equation"]["fitted_params"] = summary["models"]["paper_equation"][
        "fitted_params"
    ][:2]
    rejected(summary, match="fitted_params")


def _metrics(eigenvalues):
    values = list(eigenvalues)
    return {
        "alpha": None,
        "M": None,
        "positive_count": sum(1 for value in values[10:49] if value is not None and value > 0),
        "eigenvalues": values,
    }


def _run(seed, data, models):
    entries = {}
    for name, eigenvalues in models.items():
        if isinstance(eigenvalues, str):
            entries[name] = {"error": "synthetic boom"}
        else:
            entries[name] = {
                "matched": _metrics(eigenvalues),
                "noiseless": _metrics(eigenvalues),
                "harmonics": {},
            }
    return {"seed": seed, "data": _metrics(data), "models": entries}


RANKS_1_49 = np.arange(1, 50, dtype=float)
DATA = RANKS_1_49**-2
SCALED = 3.0 * DATA
CUBIC = RANKS_1_49**-3


def test_compare_runs_uses_common_matched_ranks_11_to_49_for_all_variants_per_seed():
    runs = [
        _run(0, DATA, {"original": SCALED, "gaussian": CUBIC}),
        _run(1, DATA, {"original": DATA, "gaussian": SCALED}),
    ]

    results = compare_runs(runs)

    assert len(results) == 2
    window = RANKS_1_49[10:49]
    sum2 = float(np.sum(window**-2))
    sum3 = float(np.sum(window**-3))
    expected_gaussian = math.sqrt(np.mean((math.log(sum2 / sum3) - np.log(window)) ** 2))
    for result in results:
        assert result["n_ranks"] == 39
        assert result["retained_ranks"] == list(range(11, 50))
        assert result["missing_ranks"] == []
        assert result["coverage"] == pytest.approx(1.0)
        assert result["minimum_coverage"] == pytest.approx(1.0)
        assert result["sufficient_coverage"] is True
    assert results[0]["rms_log_difference"]["original"] == pytest.approx(0.0, abs=1e-12)
    assert results[0]["rms_log_difference"]["gaussian"] == pytest.approx(expected_gaussian)
    assert results[1]["rms_log_difference"] == pytest.approx({"original": 0.0, "gaussian": 0.0}, abs=1e-12)
    json.dumps(results)


def test_compare_runs_common_mask_drops_nonpositive_and_none_ranks_without_mutating_inputs():
    data = DATA.tolist()
    data[12] = None
    gaussian = CUBIC.tolist()
    gaussian[11] = 0.0
    runs = [_run(3, data, {"original": SCALED, "gaussian": gaussian})]
    snapshot = copy.deepcopy(runs)

    results = compare_runs(runs)

    assert runs == snapshot
    [result] = results
    assert result["retained_ranks"] == [rank for rank in range(11, 50) if rank not in (12, 13)]
    assert result["missing_ranks"] == [
        {"rank": 12, "reasons": {"gaussian": "nonpositive"}},
        {"rank": 13, "reasons": {"data": "nonfinite"}},
    ]
    assert result["coverage"] == pytest.approx(37 / 39)
    assert result["sufficient_coverage"] is False
    assert result["rms_log_difference"]["original"] == pytest.approx(0.0, abs=1e-12)
    assert set(result["trace_normalized"]) == {"data", "original", "gaussian"}


def test_compare_runs_excludes_error_variants_per_seed():
    runs = [
        _run(0, DATA, {"original": SCALED, "broken": "error"}),
        _run(1, DATA, {"original": SCALED, "broken": CUBIC}),
    ]

    results = compare_runs(runs)

    assert set(results[0]["rms_log_difference"]) == {"original"}
    assert set(results[1]["rms_log_difference"]) == {"original", "broken"}


def test_compare_runs_rejects_bad_runs():
    with pytest.raises(ValueError, match="runs"):
        compare_runs([])

    with pytest.raises(ValueError, match="data"):
        compare_runs([{"seed": 0, "models": {"original": {"matched": _metrics(DATA)}}}])

    short = _run(0, DATA[:48], {"original": SCALED[:48]})
    with pytest.raises(ValueError, match="49"):
        compare_runs([short])

    with pytest.raises(ValueError, match="matched"):
        compare_runs([_run(0, DATA, {"original": "error"})])


def test_run_evaluates_every_variant_with_matched_noiseless_and_harmonics(monkeypatch):
    paper_ablation = pytest.importorskip("edgar_study.frontier.paper_ablation")
    harmonics = pytest.importorskip("edgar_study.frontier.harmonics")

    def empirical(y, angles, *, seed=0):
        values = np.asarray(y, dtype=float)
        return np.array([values.mean(), float(len(angles)), float(seed)]), values + float(seed)

    def matched(predictions, angles, noise, *, seed=0):
        combined = np.asarray(predictions, dtype=float) + np.asarray(noise, dtype=float)
        return np.array([combined.mean(), float(combined.shape[1]), float(seed)])

    def noiseless(curves):
        values = np.asarray(curves, dtype=float)
        return np.array([values.mean(), float(values.shape[1]), values[0, 0]])

    def metrics(spectrum):
        values = [float(value) for value in np.asarray(spectrum, dtype=float)[:49]]
        return {
            "alpha": values[0],
            "M": values[1],
            "positive_count": int(sum(value > 0 for value in values)),
            "eigenvalues": values,
        }

    monkeypatch.setattr(mechanisms.population, "empirical", empirical)
    monkeypatch.setattr(mechanisms.population, "matched", matched)
    monkeypatch.setattr(mechanisms.population, "noiseless", noiseless)
    monkeypatch.setattr(mechanisms.population, "metrics", metrics)

    summary = _summary()
    snapshot = copy.deepcopy(summary)
    cohort = _cohort()
    angles, y = cohort[0][0], cohort[1]

    result = run(summary, object(), cohort, DIGEST, CELL_IDS, seed=7)

    assert summary == snapshot
    assert set(result) == {"seed", "data", "models"}
    assert result["seed"] == 7
    assert result["data"]["alpha"] == pytest.approx(y.mean())

    variants = paper_ablation.variants(_params(), tuple(NAMES))
    assert len(variants) == 8
    assert list(result["models"]) == list(variants)

    centres = geometry.bin_centres(256)
    for name, params in variants.items():
        entry = result["models"][name]
        assert set(entry) == {"matched", "noiseless", "harmonics"}
        curves = geometry_run._evaluate(ai_model, np.asarray(params, dtype=np.float32), centres)
        assert entry["noiseless"]["alpha"] == pytest.approx(float(curves.mean()))
        predictions = geometry_run._evaluate(ai_model, np.asarray(params, dtype=np.float32), angles)
        assert entry["matched"]["alpha"] == pytest.approx(float((predictions + (y + 7.0)).mean()))
        expected_profile = harmonics.harmonic_profile(curves)
        if isinstance(expected_profile, dict):
            assert entry["harmonics"] == pytest.approx(expected_profile, abs=1e-5)
        else:
            assert entry["harmonics"] is not None

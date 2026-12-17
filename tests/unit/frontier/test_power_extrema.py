import copy
import json
import math

import numpy as np
import pytest

from edgar_study.frontier.power_extrema import audit_power_extrema
from edgar_study.frontier.protocol import split_trials

EQ23 = "0.35+(c+a*cos(theta-m))*abs(cos(theta-m))**k"
EQ24 = "b+(c+a*cos(theta-m))*abs(cos(theta-m))**k"
NAMES23 = ("k", "m", "a", "c")
NAMES24 = ("k", "b", "m", "c", "a")


def _row23(c, a, k, m=0.0):
    return {"c": c, "a": a, "m": m, "k": k}


def _row24(b, c, a, k, m=0.0):
    return {"b": b, "c": c, "a": a, "m": m, "k": k}


def _summary(rows23, rows24):
    def fitted(rows, names):
        return [[float(row[name]) for name in names] for row in rows]

    return {
        "models": {
            "manual-23": {
                "kind": "candidate",
                "parameters": len(NAMES23),
                "parameter_names": list(NAMES23),
                "fitted_params": fitted(rows23, NAMES23),
            },
            "manual-24": {
                "kind": "candidate",
                "parameters": len(NAMES24),
                "parameter_names": list(NAMES24),
                "fitted_params": fitted(rows24, NAMES24),
            },
        },
        "shortlist": {
            "manual-23": {"equation": EQ23},
            "manual-24": {"equation": EQ24},
        },
    }


def _cohort(y):
    y = np.asarray(y, dtype=float)
    x = np.tile(np.linspace(0.0, 2 * np.pi, y.shape[1], endpoint=False), (len(y), 1))
    return x, y


def _half_width(k):
    return math.degrees(math.acos(2 ** (-1.0 / k)))


def test_audit_counts_extrema_with_shuffled_parameter_names_and_training_band():
    rows23 = [
        _row23(c=1.5, a=1.0, k=1.0),
        _row23(c=0.0, a=0.5, k=2.0),
        _row23(c=0.0, a=2.0, k=8.0),
        _row23(c=1.0, a=1.0, k=-0.5),
        _row23(c=1.0, a=1.0, k=0.0),
    ]
    rows24 = [
        _row24(b=0.0, c=0.0, a=0.5, k=1.0),
        _row24(b=0.35, c=1.5, a=1.0, k=3.0),
        _row24(b=0.0, c=0.0, a=1.0, k=-2.0),
        _row24(b=0.0, c=0.0, a=2.0, k=-1.0),
        _row24(b=0.0, c=0.0, a=1.0, k=-0.25),
    ]
    y = np.zeros((5, 6))
    _train, held = split_trials(np.zeros((5, 6)))
    y[0, held] = 100.0

    result = audit_power_extrema(_summary(rows23, rows24), _cohort(y))

    assert list(result) == ["manual-24", "manual-23"]
    assert result["manual-23"] == {
        "positive_cells": 3,
        "exact_band_violations": 2,
        "divergent_cells": 1,
        "other_nonpositive_cells": 1,
        "max_k": 8.0,
        "max_k_half_width_degrees": pytest.approx(_half_width(8.0), rel=1e-9),
    }
    assert result["manual-24"] == {
        "positive_cells": 2,
        "exact_band_violations": 1,
        "divergent_cells": 1,
        "other_nonpositive_cells": 2,
        "max_k": 3.0,
        "max_k_half_width_degrees": pytest.approx(_half_width(3.0), rel=1e-9),
    }
    for values in result.values():
        assert all(
            type(values[key]) is int
            for key in values
            if key.endswith("_cells") or key.endswith("_violations")
        )
        assert type(values["max_k"]) is float
        assert type(values["max_k_half_width_degrees"]) is float
    json.dumps(result, allow_nan=False)


def test_divergent_and_other_nonpositive_cells_without_positive_k():
    rows23 = [
        _row23(c=1.0, a=1.0, k=-0.5),
        _row23(c=0.0, a=1.0, k=-2.0),
        _row23(c=0.0, a=1.0, k=-1.0),
        _row23(c=0.0, a=1.0, k=-0.5),
        _row23(c=2.0, a=100.0, k=0.0),
        _row23(c=0.0, a=0.0, k=-3.0),
    ]
    rows24 = [
        _row24(b=0.0, c=1.0, a=0.0, k=-2.0),
        _row24(b=0.0, c=0.0, a=-1.0, k=-3.0),
        _row24(b=0.0, c=0.0, a=0.0, k=-1.0),
        _row24(b=0.0, c=0.0, a=0.0, k=0.0),
        _row24(b=0.0, c=0.0, a=2.0, k=-0.75),
        _row24(b=0.0, c=0.0, a=0.0, k=-1.5),
    ]

    result = audit_power_extrema(_summary(rows23, rows24), _cohort(np.zeros((6, 6))))

    expected = {
        "positive_cells": 0,
        "exact_band_violations": 0,
        "divergent_cells": 2,
        "other_nonpositive_cells": 4,
        "max_k": None,
        "max_k_half_width_degrees": None,
    }
    assert result == {"manual-24": expected, "manual-23": expected}
    json.dumps(result, allow_nan=False)


def test_half_width_at_max_positive_k_uses_one_sided_cosine_power():
    rows23 = [_row23(c=0.0, a=0.4, k=1.0), _row23(c=0.0, a=0.4, k=2.0)]
    rows24 = [_row24(b=0.0, c=0.0, a=0.4, k=0.5), _row24(b=0.0, c=0.0, a=0.4, k=1.0)]

    result = audit_power_extrema(_summary(rows23, rows24), _cohort(np.zeros((2, 6))))

    assert result["manual-23"]["max_k"] == 2.0
    assert result["manual-23"]["max_k_half_width_degrees"] == pytest.approx(45.0)
    assert result["manual-24"]["max_k"] == 1.0
    assert result["manual-24"]["max_k_half_width_degrees"] == pytest.approx(60.0)
    assert result["manual-23"]["exact_band_violations"] == 0
    assert result["manual-24"]["exact_band_violations"] == 0


def test_narrow_extreme_has_small_half_width():
    rows23 = [_row23(c=0.0, a=0.4, k=72.0)]
    rows24 = [_row24(b=0.0, c=0.0, a=0.4, k=72.0)]

    result = audit_power_extrema(_summary(rows23, rows24), _cohort(np.zeros((1, 6))))

    for values in result.values():
        assert values["max_k"] == 72.0
        assert values["max_k_half_width_degrees"] == pytest.approx(_half_width(72.0), rel=1e-9)
        assert values["max_k_half_width_degrees"] < 10.0


def test_audit_rejects_mismatched_equations_names_params_and_cohort():
    summary = _summary(
        [_row23(c=0.0, a=0.4, k=1.0), _row23(c=0.0, a=0.4, k=2.0)],
        [_row24(b=0.0, c=0.0, a=0.4, k=1.0), _row24(b=0.0, c=0.0, a=0.4, k=2.0)],
    )
    cohort = _cohort(np.zeros((2, 6)))

    def rejected(mutated, data=None, match=""):
        with pytest.raises(ValueError, match=match):
            audit_power_extrema(mutated, cohort if data is None else data)

    mutated = copy.deepcopy(summary)
    mutated["shortlist"]["manual-23"]["equation"] = "0.35+(c+a*cos(theta-m))*abs(cos(theta-m))**2"
    rejected(mutated, match="equation")

    mutated = copy.deepcopy(summary)
    mutated["shortlist"]["manual-24"]["equation"] = EQ23
    rejected(mutated, match="equation")

    mutated = copy.deepcopy(summary)
    del mutated["models"]["manual-24"]
    rejected(mutated, match="manual-24")

    mutated = copy.deepcopy(summary)
    mutated["models"]["manual-24"]["parameter_names"] = ["b", "c", "a", "m"]
    rejected(mutated, match="parameter_names")

    mutated = copy.deepcopy(summary)
    mutated["models"]["manual-23"]["fitted_params"] = mutated["models"]["manual-23"]["fitted_params"][:1]
    rejected(mutated, match="fitted_params")

    mutated = copy.deepcopy(summary)
    mutated["models"]["manual-23"]["fitted_params"][0][0] = np.inf
    rejected(mutated, match="fitted_params")

    rejected(summary, data=(cohort[0], cohort[1][:1]), match="cohort")

    bad_y = cohort[1].copy()
    bad_y[0, 0] = np.inf
    rejected(summary, data=(cohort[0], bad_y), match="cohort")

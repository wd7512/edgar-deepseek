import json

import numpy as np
import pytest

from edgar_study.frontier.domains import power_audit


def test_manual23_negative_off_grid_and_value_categories():
    result = power_audit(
        "0.35+(c+a*cos(theta-m))*abs(cos(theta-m))**k",
        ["m", "a", "k", "c"],
        [
            [0.0, 1.0, -1.37, 2.3],
            [0.0, 1.0, 0.5, 2.3],
            [0.0, 1.0, 0.0, 2.3],
            [0.0, 1.0, 2.37, 2.3],
            [0.0, 1.0, 1.0, 2.3],
        ],
    )

    assert result == {
        "checked_terms": 1,
        "negative_exponent_cells": 1,
        "fractional_cusp_cells": 1,
        "zero_exponent_cells": 1,
        "unsupported_powers": 0,
    }
    assert all(type(value) is int for value in result.values())
    json.dumps(result, allow_nan=False)


def test_swapped_phase_order_and_parameter_order():
    result = power_audit(
        "b+A*abs(sin(phi-theta))**p",
        ["p", "phi", "A", "b"],
        [[-2.5, 0.0, 1.0, 0.0], [0.25, 0.0, 1.0, 0.0], [3.0, 0.0, 1.0, 0.0]],
    )

    assert result == {
        "checked_terms": 1,
        "negative_exponent_cells": 1,
        "fractional_cusp_cells": 1,
        "zero_exponent_cells": 0,
        "unsupported_powers": 0,
    }


def test_repeated_terms_count_distinct_rows_per_category():
    result = power_audit(
        "abs(cos(theta-m))**k+abs(cos(theta-mu))**k+abs(sin(theta-m))**q",
        ["m", "mu", "k", "q"],
        [
            [0.0, 0.0, -1.37, -0.5],
            [0.0, 0.0, 0.5, -2.0],
            [0.0, 0.0, 2.0, 0.0],
        ],
    )

    assert result == {
        "checked_terms": 3,
        "negative_exponent_cells": 2,
        "fractional_cusp_cells": 1,
        "zero_exponent_cells": 1,
        "unsupported_powers": 0,
    }


def test_literal_exponents_and_ordinary_integer_powers():
    result = power_audit(
        "abs(cos(theta-m))**2+abs(sin(theta-m))**0"
        "+abs(cos(theta-m))**-1+abs(sin(theta-m))**0.5"
        "+abs(cos(theta-m))**+3",
        ["m"],
        [[0.0], [1.0], [2.0]],
    )

    assert result == {
        "checked_terms": 5,
        "negative_exponent_cells": 3,
        "fractional_cusp_cells": 3,
        "zero_exponent_cells": 3,
        "unsupported_powers": 0,
    }


def test_unsupported_exponent_structures_count_distinct_rows():
    result = power_audit(
        "abs(cos(theta-m))**(k+1)+abs(sin(theta-m))**abs(k)+abs(cos(theta-m))**unknown+abs(sin(theta-m))**-k",
        ["m", "k"],
        [[0.0, 1.0], [0.0, 2.0], [0.0, 3.0], [0.0, 4.0]],
    )

    assert result == {
        "checked_terms": 4,
        "negative_exponent_cells": 0,
        "fractional_cusp_cells": 0,
        "zero_exponent_cells": 0,
        "unsupported_powers": 4,
    }


def test_unmatched_powers_are_not_checked_terms():
    result = power_audit(
        "b+a*cos(theta-m)+abs(cos(theta-m))+(cos(theta-m))**k+abs(tan(theta-m))**k+abs(cos(theta-m-n))**k",
        ["b", "a", "m", "n", "k"],
        [[0.0, 1.0, 0.0, 0.0, -1.0]],
    )

    assert result == {
        "checked_terms": 0,
        "negative_exponent_cells": 0,
        "fractional_cusp_cells": 0,
        "zero_exponent_cells": 0,
        "unsupported_powers": 0,
    }


def test_tiny_exponents_use_exact_value_comparisons():
    result = power_audit(
        "abs(cos(theta-m))**k",
        ["m", "k"],
        np.array([[0.0, -1e-12], [0.0, 1e-12], [0.0, -0.0]]),
    )

    assert result == {
        "checked_terms": 1,
        "negative_exponent_cells": 1,
        "fractional_cusp_cells": 1,
        "zero_exponent_cells": 1,
        "unsupported_powers": 0,
    }


@pytest.mark.parametrize(
    "equation,names,params,match",
    [
        ("abs(cos(theta-m))**k", ["m", "k"], [[0.0]], "fitted_params"),
        ("abs(cos(theta-m))**k", ["m", "k"], [0.0, 1.0], "fitted_params"),
        ("abs(cos(theta-m))**k", ["m", "k"], None, "fitted_params"),
        ("abs(cos(theta-m))**k", ["m", "k"], [[0.0, np.nan]], "fitted_params"),
        ("abs(cos(theta-m))**k", ["m", "k"], [[0.0, np.inf]], "fitted_params"),
        ("abs(cos(theta-m))**k", ["m", "k"], [[True, False]], "fitted_params"),
        ("abs(cos(theta-m))**k", ["m", "k"], [["x", 1.0]], "fitted_params"),
        ("abs(cos(theta-m))**k", ["m", "m"], [[0.0, 1.0]], "parameter_names"),
        ("abs(cos(theta-m))**k", ["m", 1], [[0.0, 1.0]], "parameter_names"),
        ("abs(cos(theta-m))**k", [], [], "parameter_names"),
        ("abs(cos(theta-m))**k", "mk", [[0.0, 1.0]], "parameter_names"),
        ("abs(cos(theta-m))**", ["m", "k"], [[0.0, 1.0]], "equation"),
        ("", ["m", "k"], [[0.0, 1.0]], "equation"),
        (None, ["m", "k"], [[0.0, 1.0]], "equation"),
    ],
)
def test_power_audit_validates_inputs(equation, names, params, match):
    with pytest.raises(ValueError, match=match):
        power_audit(equation, names, params)

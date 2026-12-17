from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from edgar_study.frontier.grammar import compile_equation
from edgar_study.frontier.protocol import canonical
from edgar_study.frontier.rust_expr import compile_model
from edgar_study.frontier.seed import BASE_NAMES
from edgar_study.paper_models import ai_model, parameter_names
from edgar_study.upstream import import_upstream


def _double_gaussian():
    upstream = import_upstream(Path(__file__).resolve().parents[3])
    return upstream["seed_programs"].neuron_model_2_jax


def _wrapped(theta, centre):
    return np.arctan2(np.sin(theta - centre), np.cos(theta - centre))


def _away_from_antipodes(theta, centres, margin=1e-3):
    theta = np.asarray(theta, dtype=float)
    keep = np.ones(theta.shape, dtype=bool)
    for centre in centres:
        keep &= np.abs(np.abs(_wrapped(theta, centre)) - np.pi) > margin
    return theta[keep]


def _assert_matches(model, reference, theta, params, centres, pred_atol=1e-4, jac_atol=1e-3):
    selected = _away_from_antipodes(theta, centres)
    params = [float(value) for value in params]
    expected = np.asarray(reference(jnp.asarray(selected), *params))
    np.testing.assert_allclose(model.predict(selected, params), expected, atol=pred_atol, rtol=0)
    expected_jacobian = np.asarray(
        jax.jacfwd(lambda values: reference(jnp.asarray(selected), *values))(jnp.asarray(params))
    )
    np.testing.assert_allclose(model.jacobian(selected, params), expected_jacobian, atol=jac_atol, rtol=0)


def _double_centres(params):
    centre = float(np.clip(params[0], 0, 2 * np.pi))
    return [centre, float((centre + np.pi) % (2 * np.pi))]


@pytest.mark.parametrize(
    "params",
    [
        (1.1, 0.2, 2.0, 0.7, 0.5),
        (3.8, 0.36, 0.8, 1.7, 0.91),
        (7.0, -0.5, -1.0, 0.7, 0.001),
    ],
)
def test_double_gaussian_matches_upstream_jax_away_from_exact_antipodes(params):
    model = compile_model("double_gaussian")
    theta = np.linspace(0, 2 * np.pi, 361)
    _assert_matches(model, _double_gaussian(), theta, params, _double_centres(params))


@pytest.mark.parametrize(
    "params",
    [
        (4.1, 0.2, 2.0, 0.6, 0.5, 1.1, 0.8, 0.45, 2.3, 1.6, 0.21),
        (-1.0, -0.3, -0.5, 0.6, 0.001, 1.1, 0.8, 0.45, 20.0, 0.01, -4.0),
    ],
)
def test_paper_equation_matches_jax_away_from_exact_antipodes(params):
    model = compile_model("paper_equation")
    centre = float(np.clip(params[0], 0, 2 * np.pi))
    offset = float(np.clip(params[10], -np.pi, np.pi))
    second = float((centre + np.pi + offset) % (2 * np.pi))
    theta = list((np.arange(360) + 0.5) * (2 * np.pi / 360))
    for exact in (centre, centre + np.pi, centre - np.pi, second, second + np.pi, second - np.pi):
        theta.extend([exact - 0.001, exact + 0.001])
    _assert_matches(model, ai_model, np.array(theta), params, [centre, second])


def test_exact_antipodes_are_loose_for_the_paper_equation_while_nearby_angles_are_tight():
    model = compile_model("paper_equation")
    params = (4.1, 0.2, 2.0, 0.6, 0.5, 1.1, 0.8, 0.45, 2.3, 1.6, 0.21)
    centres = [4.1, float((4.1 + np.pi + 0.21) % (2 * np.pi))]
    exact = np.array([centre + offset for centre in centres for offset in (np.pi, -np.pi)])
    nearby = np.array([point + delta for point in exact for delta in (-0.001, 0.001)])
    _assert_matches(model, ai_model, nearby, params, centres, pred_atol=1e-4, jac_atol=1e-3)
    expected = np.asarray(ai_model(jnp.asarray(exact), *params))
    actual = model.predict(exact, list(params))
    assert np.isfinite(actual).all()
    np.testing.assert_allclose(actual, expected, atol=0.02, rtol=0)


def test_fixed_models_use_compare_parameter_order_and_reference_constructs():
    double = compile_model("double_gaussian")
    assert double.params == list(BASE_NAMES)
    assert double.variables == ["theta"]
    for token in ("clip(", "atan2(sin", "mod(", "abs("):
        assert token in double._expr
    paper = compile_model("paper_equation")
    assert paper.params == list(parameter_names(ai_model))
    assert paper.variables == ["theta"]
    for token in ("clip(", "atan2(sin", "mod(", "where("):
        assert token in paper._expr


def test_candidate_compiles_in_canonical_order_and_matches_the_grammar_model():
    proposal = {
        "equation": "b + a*exp(-0.5*(wrap(theta-m)/s)**2) + k*(wrap(theta-m) >= 0)",
        "initial": {"b": 0.3, "a": 2.0, "m": 1.2, "s": 0.5, "k": 0.4},
    }
    equation = compile_equation(proposal)
    model, _estimator = canonical(equation)
    rust = compile_model("idea-1", proposal)
    assert rust.params == list(equation.canonical_names)
    assert rust.variables == ["theta"]
    params = [equation.initial[name] for name in equation.canonical_names]
    theta = np.linspace(0, 2 * np.pi, 361)
    nearby = np.array([1.2 + np.pi + delta for delta in (-0.001, 0.001)])
    _assert_matches(rust, model, np.concatenate([theta, nearby]), params, [1.2])


def test_candidate_wrap_is_atan2_and_matches_near_an_antipode():
    proposal = {"equation": "b + a*wrap(theta-m)", "initial": {"b": 0.3, "a": 1.7, "m": 1.2}}
    equation = compile_equation(proposal)
    model, _estimator = canonical(equation)
    rust = compile_model("idea-2", proposal)
    assert "atan2(sin" in rust._expr
    assert "tan(" not in rust._expr
    params = [equation.initial[name] for name in equation.canonical_names]
    exact = np.array([1.2 + np.pi, 1.2 - np.pi])
    nearby = np.array([point + delta for point in exact for delta in (-0.001, -0.0001, 0.0001, 0.001)])
    _assert_matches(rust, model, nearby, params, [1.2], pred_atol=1e-4, jac_atol=1e-3)
    assert np.isfinite(rust.predict(exact, params)).all()
    assert np.isfinite(rust.jacobian(exact, params)).all()


@pytest.mark.parametrize(
    "comparison",
    [
        "wrap(theta-m) < w",
        "wrap(theta-m) <= w",
        "wrap(theta-m) > -w",
        "wrap(theta-m) >= -w",
        "w >= wrap(theta-m)",
        "0 < wrap(theta-m) + w",
    ],
)
def test_candidate_soft_comparisons_match_the_grammar_model(comparison):
    proposal = {
        "equation": f"b + a*({comparison})",
        "initial": {"b": 0.3, "a": 1.7, "m": 1.2, "w": 1.0},
    }
    equation = compile_equation(proposal)
    model, _estimator = canonical(equation)
    rust = compile_model("idea-3", proposal)
    params = [equation.initial[name] for name in equation.canonical_names]
    theta = np.linspace(0, 2 * np.pi, 361)
    _assert_matches(rust, model, theta, params, [1.2], pred_atol=1e-4, jac_atol=1e-3)


def test_candidate_requires_a_grammar_valid_proposal():
    with pytest.raises(ValueError):
        compile_model("idea-4")
    with pytest.raises(ValueError):
        compile_model("idea-4", {"equation": "a*theta", "initial": {"a": 1.0}})
    with pytest.raises(ValueError):
        compile_model("idea-4", {"equation": "a*log(theta)", "initial": {"a": 1.0}})
    with pytest.raises(ValueError):
        compile_model("idea-4", {"equation": "a*cos(theta)", "initial": {"a": 1.0, "unused": 1.0}})
    with pytest.raises(ValueError):
        compile_model("", None)

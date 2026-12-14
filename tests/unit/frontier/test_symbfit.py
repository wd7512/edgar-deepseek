import numpy as np
import pytest
import symbfitrs

from edgar_study.frontier.grammar import compile_equation
from edgar_study.frontier.protocol import fit_equation, split_trials
from edgar_study.frontier.seed import BASE
from edgar_study.frontier.symbfit import translate

SIGMA = 0.05
DOUBLE_GAUSSIAN_START = {"m": 3.0, "b": 0.3, "a1": 1.5, "a2": 1.0, "s": 0.6}


def wrap(x):
    return np.arctan2(np.sin(x), np.cos(x))


def double_gaussian_cohort(cells=24, trials=72, seed=1, noise=SIGMA):
    rng = np.random.default_rng(seed)
    theta = np.tile(np.linspace(0, 2 * np.pi, trials, endpoint=False), (cells, 1)).astype(np.float32)
    m, s = rng.uniform(0, 2 * np.pi, cells)[:, None], rng.uniform(0.3, 0.9, cells)[:, None]
    b, a1, a2 = (rng.uniform(lo, hi, cells)[:, None] for lo, hi in ((0.2, 0.5), (1, 2.5), (0.2, 1.5)))
    clean = (
        b
        + a1 * np.exp(-0.5 * (wrap(theta - m) / s) ** 2)
        + a2 * np.exp(-0.5 * (wrap(theta - m - np.pi) / s) ** 2)
    )
    return theta, (clean + noise * rng.standard_normal(clean.shape)).astype(np.float32)


def equation(text=BASE, initial=None):
    return compile_equation({"equation": text, "initial": initial or DOUBLE_GAUSSIAN_START})


def translated_predictions(text, initial, theta):
    names = tuple(initial)
    model = symbfitrs.compile(translate(text), variables=["theta"], params=names)
    return model.predict(theta, [initial[name] for name in names])


@pytest.mark.parametrize(
    ("text", "initial"),
    [
        (BASE, DOUBLE_GAUSSIAN_START),
        ("b + a*cos(theta)", {"b": 0.3, "a": 1.5}),
        ("b + a*exp(-0.5*(wrap(theta-m)/s)**2)", {"b": 0.3, "a": 1.5, "m": 2.4, "s": 0.7}),
        ("a*(theta < c) + b", {"a": 1.5, "c": 50.0, "b": 0.3}),
        ("a*(theta >= c) + b*cos(theta)", {"a": 1.5, "c": 50.0, "b": 0.3}),
    ],
)
def test_the_translated_expression_predicts_what_the_grammar_model_predicts(text, initial):
    eq = equation(text, initial)
    theta = np.linspace(-1.0, 7.0, 101)
    expected = np.asarray(eq.model(theta, *initial.values()))
    np.testing.assert_allclose(translated_predictions(text, initial, theta), expected, rtol=1e-5, atol=1e-5)


def test_a_fit_reaches_the_noise_floor():
    result = fit_equation(equation(), double_gaussian_cohort(), 100, starts=10, fitter="symbfitrs")
    assert result.mse < 1.5 * SIGMA**2
    assert result.training_mse < 1.5 * SIGMA**2


def test_the_fit_is_deterministic():
    cohort = double_gaussian_cohort()
    one = fit_equation(equation(), cohort, 100, fitter="symbfitrs")
    again = fit_equation(equation(), cohort, 100, fitter="symbfitrs")
    np.testing.assert_array_equal(one.params, again.params)


def test_symbfitrs_held_out_responses_never_influence_the_fit():
    theta, y = double_gaussian_cohort()
    _, held = split_trials(theta)
    perturbed = y.copy()
    perturbed[:, held] += 10
    clean = fit_equation(equation(), (theta, y), 100, fitter="symbfitrs")
    changed = fit_equation(equation(), (theta, perturbed), 100, fitter="symbfitrs")
    np.testing.assert_array_equal(clean.params, changed.params)
    assert changed.training_mse == clean.training_mse
    assert changed.mse > clean.mse + 50


def test_symbfitrs_more_starts_never_give_a_worse_training_fit():
    cohort = double_gaussian_cohort()
    costs = [
        fit_equation(equation(), cohort, 100, starts=k, fitter="symbfitrs").training_mse for k in (1, 2, 4)
    ]
    assert all(later <= earlier + 1e-9 for earlier, later in zip(costs, costs[1:], strict=False))


def test_the_parameter_count_and_score_keep_the_shared_convention():
    result = fit_equation(equation(), double_gaussian_cohort(), 100, fitter="symbfitrs")
    assert result.count == 5 == result.params.shape[1]
    assert result.score == pytest.approx(result.mse * 10 + 5 * 0.01, rel=1e-4)


def test_the_default_fitter_is_unchanged():
    from edgar_study.frontier.protocol import DEFAULT_FITTER

    assert DEFAULT_FITTER == "lm-bounded"


def test_start_bounds_are_a_box_around_each_starting_value():
    from edgar_study.frontier.symbfit import start_bounds

    bounds = start_bounds(("a", "s"), {"a": 2.0, "s": 0.5}, span=10)
    assert bounds["a"] == (-28.0, 32.0)
    assert bounds["s"] == (-14.5, 15.5)


def test_a_fit_stays_inside_the_box_its_starting_values_describe():
    from edgar_study.frontier.symbfit import start_bounds

    equation_ = equation()
    result = fit_equation(equation_, double_gaussian_cohort(), 100, starts=10, fitter="symbfitrs")
    bounds = start_bounds(equation_.canonical_names, equation_.initial)
    canonical = result.params[:, [tuple(equation_.initial).index(n) for n in equation_.canonical_names]]
    for name, column in zip(equation_.canonical_names, canonical.T, strict=True):
        low, high = bounds[name]
        assert column.min() >= low - 1e-6
        assert column.max() <= high + 1e-6

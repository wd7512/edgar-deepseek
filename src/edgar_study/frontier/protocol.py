"""One fitting protocol for every equation, so scores are comparable.

Each model brings its own start (its estimator, run on training trials only). Every model then gets the
same budget: the same number of starts, the same seeded jitter and the same iteration cap. Parameters
are put in canonical order first, so equivalent equations get identical fits. Held-out trials are never
used to choose among starts.
"""

import hashlib
import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from edgar_study import fitting
from edgar_study.datasets import TRIAL_SEED
from edgar_study.frontier import symbfit
from edgar_study.upstream import MSE_SCALE, PENALTY

STARTS = 5
JITTER = fitting.MULTISTART_SCALE
RELATIVE_STEP = True
PRUNE_AFTER = None
GUARD = True
FITTERS = ("lm-bounded", "symbfitrs")
DEFAULT_FITTER = "lm-bounded"
SYMBFIT_BUDGET_MS = 5.0


class Fit(NamedTuple):
    score: float
    mse: float
    training_mse: float
    count: int
    params: np.ndarray


def split_trials(x):
    """Return the training and held-out trial indices shared by every fit."""
    order = jax.random.permutation(jax.random.PRNGKey(TRIAL_SEED), jnp.arange(x.shape[1]))
    half = x.shape[1] // 2
    return order[:half], order[half:]


def predict(model, x, params):
    return jax.vmap(model)(x, *params.T)


def jittered_starts(start, xt, yt, starts, seed, scale):
    """The estimator start plus `starts - 1` jittered copies, each cell's jitter drawn from its own data.

    A cell's starts then depend only on that cell and the seed, never on which other cells are fitted
    with it or in what order.
    """
    n = start.shape[1]
    noise = np.stack(
        [
            np.random.default_rng(
                [seed, int.from_bytes(hashlib.sha256(xt[i].tobytes() + yt[i].tobytes()).digest()[:8], "big")]
            ).standard_normal((starts - 1, n))
            for i in range(len(start))
        ],
        axis=1,
    )
    jittered = start[None] + scale * noise * (np.abs(start)[None] + 1)
    return np.concatenate([start[None], jittered.astype(start.dtype)])


def _training_cost(model, xt, yt, params):
    """Each start's mean squared training error per cell, in the model's own float32 arithmetic."""
    params = jnp.asarray(params, dtype=jnp.float32)
    xt, yt = jnp.asarray(xt), jnp.asarray(yt)

    def one_start(p):
        return jax.vmap(lambda row, xc, yc: jnp.mean((model(xc, *row) - yc) ** 2))(p, xt, yt)

    return np.asarray(jax.vmap(one_start)(params))


def fit_training(
    model,
    estimator,
    xt,
    yt,
    max_iter,
    *,
    starts=STARTS,
    seed=0,
    warm=None,
    relative_step=RELATIVE_STEP,
    prune_after=PRUNE_AFTER,
    guard=GUARD,
    fitter=DEFAULT_FITTER,
    expression=None,
    names=None,
    budget_ms=SYMBFIT_BUDGET_MS,
    bounds=None,
):
    """Fit `model` to training trials only and return each cell's parameters.

    Each step is capped at a quarter of (1 + |parameter|), so large amplitudes can travel as far as the
    data needs while parameters near zero keep a cap of about 0.25.

    Starts are the estimator's start plus seeded jitter. `warm` (cells, parameters), when given, replaces
    the last jittered start, so the other starts are the same ones a cold fit with one fewer start would
    use. It is ignored when only one start is allowed.

    With `fitter="symbfitrs"`, the same starts are fitted by symbfitrs, which needs the equation's
    `expression` text and the parameter order `names` of the starts.
    """
    if fitter not in FITTERS:
        raise ValueError(f"Unknown fitter {fitter!r}.")
    xt, yt = np.asarray(xt), np.asarray(yt)
    start = np.stack([np.asarray(estimator(xt[i], yt[i]), dtype=np.float32) for i in range(len(xt))])
    candidates = jittered_starts(start, xt, yt, starts, seed, JITTER)
    if warm is not None and starts > 1:
        warm = np.asarray(warm, dtype=candidates.dtype)
        if warm.shape != start.shape:
            raise ValueError(f"Warm start has shape {warm.shape}, expected {start.shape}.")
        candidates[-1] = warm
    if fitter == "symbfitrs":
        if expression is None or names is None:
            raise ValueError("The symbfitrs fitter needs the equation's expression and parameter names.")
        fitted = symbfit.fit_candidates(
            expression, names, xt, yt, candidates, budget_ms=budget_ms, bounds=bounds
        )
        pool = np.concatenate([candidates, fitted], axis=0)
        costs = _training_cost(model, xt, yt, pool)
        costs = np.where(np.isfinite(costs), costs, np.inf)
        best = np.argmin(costs, axis=0)
        chosen = np.take_along_axis(pool, best[None, :, None], axis=0)[0]
        return np.where(np.isfinite(costs[best, np.arange(costs.shape[1])])[:, None], chosen, candidates[0])
    band = fitting.response_band(yt) if guard else None
    if prune_after is not None:
        return fitting.fit_pruned(
            model,
            candidates,
            xt,
            yt,
            prune_after,
            max_iterations=max_iter,
            relative_step=relative_step,
            band=band,
        ).params
    return fitting.fit_from_starts(
        model, candidates, xt, yt, max_iterations=max_iter, relative_step=relative_step, band=band
    ).params


def fit_model(
    model,
    estimator,
    cohort,
    max_iter,
    *,
    starts=STARTS,
    seed=0,
    warm=None,
    fitter=DEFAULT_FITTER,
    expression=None,
    names=None,
    budget_ms=SYMBFIT_BUDGET_MS,
    bounds=None,
):
    """Fit `model` to every cell's training trials under `fit_training`; score on held-out trials."""
    x, y = cohort
    train, held = split_trials(x)
    xt, yt = np.asarray(x)[:, train], np.asarray(y)[:, train]
    params = jnp.asarray(
        fit_training(
            model,
            estimator,
            xt,
            yt,
            min(max_iter, fitting.LM_ITERATIONS),
            starts=starts,
            seed=seed,
            warm=warm,
            fitter=fitter,
            expression=expression,
            names=names,
            budget_ms=budget_ms,
            bounds=bounds,
        )
    )
    count = int(params.shape[1])

    def error(angles, responses):
        return float(jnp.mean((predict(model, jnp.asarray(angles), params) - jnp.asarray(responses)) ** 2))

    mse = error(np.asarray(x)[:, held], np.asarray(y)[:, held])
    training_mse = error(xt, yt)
    if not (math.isfinite(mse) and math.isfinite(training_mse)):
        raise ValueError("Nonfinite fit.")
    return Fit(mse * MSE_SCALE + count * PENALTY, mse, training_mse, count, np.asarray(params))


def canonical(equation):
    """Return the equation's model and estimator with parameters in canonical order."""
    names = tuple(equation.initial)
    position = [equation.canonical_names.index(name) for name in names]

    def model(theta, *params):
        return equation.model(theta, *(params[i] for i in position))

    def estimator(_theta, _response):
        return tuple(float(equation.initial[name]) for name in equation.canonical_names)

    return model, estimator


def _in_canonical_order(equation, warm):
    if warm is None:
        return None
    names = tuple(equation.initial)
    return np.asarray(warm)[:, [names.index(name) for name in equation.canonical_names]]


def _in_declared_order(equation, params):
    return params[:, [equation.canonical_names.index(name) for name in equation.initial]]


def _response_scale(y):
    values = np.abs(np.asarray(y))
    finite = values[np.isfinite(values)]
    return float(finite.max()) if finite.size else 0.0


def fit_equation(equation, cohort, max_iter, **options):
    """Fit a compiled equation under the shared protocol; parameters come back in its declared order."""
    model, estimator = canonical(equation)
    warm = _in_canonical_order(equation, options.pop("warm", None))
    options.setdefault("expression", equation.text)
    options.setdefault("names", equation.canonical_names)
    if options.get("fitter", DEFAULT_FITTER) == "symbfitrs" and "bounds" not in options:
        options["bounds"] = symbfit.start_bounds(
            equation.canonical_names, equation.initial, scale=_response_scale(cohort[1])
        )
    result = fit_model(model, estimator, cohort, max_iter, warm=warm, **options)
    return result._replace(params=_in_declared_order(equation, result.params))


def fit_equation_training(equation, xt, yt, max_iter, *, warm=None, **options):
    """`fit_training` for a compiled equation; `warm` and the result are in its declared order."""
    model, estimator = canonical(equation)
    options.setdefault("expression", equation.text)
    options.setdefault("names", equation.canonical_names)
    if options.get("fitter", DEFAULT_FITTER) == "symbfitrs" and "bounds" not in options:
        options["bounds"] = symbfit.start_bounds(
            equation.canonical_names, equation.initial, scale=_response_scale(yt)
        )
    params = fit_training(
        model, estimator, xt, yt, max_iter, warm=_in_canonical_order(equation, warm), **options
    )
    return _in_declared_order(equation, np.asarray(params))


def solve(equation, cohort, max_iter, **options):
    """Fit and return `(score, mse, parameter count, parameters)` as the runner and images expect."""
    result = fit_equation(equation, cohort, max_iter, **options)
    return result.score, result.mse, result.count, result.params


def solve_model(model, estimator, cohort, max_iter, **options):
    """`solve` for a model with its own estimator, such as the double Gaussian."""
    result = fit_model(model, estimator, cohort, max_iter, **options)
    return result.score, result.mse, result.count, result.params

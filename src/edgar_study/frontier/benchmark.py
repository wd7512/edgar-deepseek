"""Fit one candidate spec on training trials only and score it on held-out trials.

The spec's estimator supplies the native starts, run on training trials only, and
`protocol.fit_training` is called directly with the requested iteration budget:
unlike `compare.evaluate`, which clamps the bounded LM budget to the legacy limit,
a budget of 200 here really runs for up to 200 iterations. Held-out trials are
scored afterwards and never influence the fit.
"""

import jax.numpy as jnp
import numpy as np

from edgar_study.frontier import compare
from edgar_study.frontier.protocol import fit_training, predict, split_trials


def _cell_mse(model, params, x, y):
    return np.asarray(
        jnp.mean((predict(model, jnp.asarray(x), jnp.asarray(params)) - jnp.asarray(y)) ** 2, axis=1)
    )


def fit(spec: compare.Spec, cohort, *, starts=10, max_iter=200, seed=0) -> dict:
    """Fit `spec` to `cohort`'s training trials and return its held-out and training MSEs.

    On success the result holds the spec's kind, parameter count, parameter names,
    fitted parameters and per-cell and mean MSEs; any invalid input or failed fit
    returns the kind, the parameter count and an error message instead of raising.
    """
    try:
        kind, names = spec.kind, tuple(spec.names)
    except Exception as exc:
        return {"kind": getattr(spec, "kind", None), "parameters": 0, "error": str(exc) or repr(exc)}
    count = len(names)
    try:
        if starts < 1:
            raise ValueError(f"Multi-start needs at least one start, got {starts}.")
        if max_iter < 0:
            raise ValueError(f"max_iter must not be negative, got {max_iter}.")
        x_raw, y_raw = cohort
        x, y = np.asarray(x_raw), np.asarray(y_raw)
        if x.ndim != 2 or y.ndim != 2:
            raise ValueError(f"Cohort arrays must be two-dimensional, got shapes {x.shape} and {y.shape}.")
        if x.shape != y.shape:
            raise ValueError(f"Cohort arrays must have the same shape, got {x.shape} and {y.shape}.")
        if x.shape[0] < 1 or x.shape[1] < 2:
            raise ValueError(f"Cohort needs at least one cell and two trials, got shape {x.shape}.")
        if not (np.isfinite(x).all() and np.isfinite(y).all()):
            raise ValueError("Cohort contains nonfinite values.")
        train, held = split_trials(x)
        xt, yt, xh, yh = x[:, train], y[:, train], x[:, held], y[:, held]
        params = np.asarray(
            fit_training(
                spec.model,
                spec.estimator,
                xt,
                yt,
                max_iter,
                starts=starts,
                seed=seed,
                fitter="lm-bounded",
                guard=True,
                relative_step=True,
                prune_after=None,
            )
        )
        if params.shape != (len(x), count):
            raise ValueError(f"Fitted parameters have shape {params.shape}, expected {(len(x), count)}.")
        if not np.isfinite(params).all():
            raise ValueError("Fitted parameters are nonfinite.")
        cell_mse = _cell_mse(spec.model, params, xh, yh)
        cell_training = _cell_mse(spec.model, params, xt, yt)
        if cell_mse.shape != (len(x),) or cell_training.shape != (len(x),):
            raise ValueError("Per-cell MSEs do not match the cohort's cell count.")
        nonfinite = int((~np.isfinite(cell_mse)).sum() + (~np.isfinite(cell_training)).sum())
        if nonfinite:
            raise ValueError(f"{nonfinite} cells have nonfinite fits")
    except Exception as exc:
        return {"kind": kind, "parameters": count, "error": str(exc) or repr(exc)}
    return {
        "kind": kind,
        "parameters": count,
        "parameter_names": list(spec.names),
        "fitted_params": params.tolist(),
        "mse": float(np.mean(cell_mse)),
        "training_mse": float(np.mean(cell_training)),
        "cell_mse": cell_mse.tolist(),
        "cell_training_mse": cell_training.tolist(),
    }

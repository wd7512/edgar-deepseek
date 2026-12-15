"""Exact extrema audit for the two manual cosine-power models."""

import numpy as np

from edgar_study import fitting
from edgar_study.frontier.protocol import split_trials

_MODELS = (
    ("manual-24", "b+(c+a*cos(theta-m))*abs(cos(theta-m))**k", ("b", "c", "a", "m", "k")),
    ("manual-23", "0.35+(c+a*cos(theta-m))*abs(cos(theta-m))**k", ("c", "a", "m", "k")),
)


def _numeric(raw, label):
    try:
        values = np.asarray(raw)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{label} must be a finite numeric array") from exc
    if values.dtype.kind not in "fiu":
        raise ValueError(f"{label} must be a finite numeric array")
    try:
        numeric = np.asarray(values, dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{label} must be a finite numeric array") from exc
    if not np.isfinite(numeric).all():
        raise ValueError(f"{label} must be finite")
    return numeric


def _names(row, model, required):
    raw = row.get("parameter_names")
    if isinstance(raw, (str, bytes)):
        raise ValueError(f"model {model!r} parameter_names must be a sequence of names")
    try:
        names = tuple(raw)
    except TypeError as exc:
        raise ValueError(f"model {model!r} parameter_names must be a sequence of names") from exc
    if (
        not names
        or any(not isinstance(name, str) for name in names)
        or len(set(names)) != len(names)
        or set(names) != set(required)
    ):
        raise ValueError(f"model {model!r} parameter_names must be exactly {sorted(required)}")
    if "parameters" in row and row["parameters"] != len(names):
        raise ValueError(f"model {model!r} parameters do not match parameter_names")
    return names


def _params(row, model, names, cells):
    if "error" in row:
        raise ValueError(f"model {model!r} summary has error {row['error']!r} and no fitted_params")
    values = _numeric(row.get("fitted_params"), f"model {model!r} fitted_params")
    if values.ndim != 2 or values.shape != (cells, len(names)):
        raise ValueError(
            f"model {model!r} fitted_params have shape {values.shape}, expected {(cells, len(names))}"
        )
    return values


def _cohort(raw):
    try:
        x_raw, y_raw = raw
    except (TypeError, ValueError) as exc:
        raise ValueError("cohort must be an (angles, responses) pair") from exc
    x = _numeric(x_raw, "cohort angles")
    y = _numeric(y_raw, "cohort responses")
    if x.ndim != 2 or y.shape != x.shape or x.shape[0] < 1 or x.shape[1] < 2:
        raise ValueError("cohort arrays must have shape (cells, trials) with at least two trials")
    return x, y


def audit_power_extrema(summary, cohort):
    """Audit exact extrema, band violations and exponent categories for manual-23 and manual-24.

    ``summary`` is a ``refit.fit_all`` summary; only its ``manual-24`` and
    ``manual-23`` entries are used. Their shortlist equations must match
    ``b+(c+a*cos(theta-m))*abs(cos(theta-m))**k`` and
    ``0.35+(c+a*cos(theta-m))*abs(cos(theta-m))**k`` exactly, and fitted
    parameter columns are located by ``parameter_names``. ``cohort`` is an
    ``(angles, responses)`` pair whose row count matches ``fitted_params``.

    For each cell with ``k > 0``, the true minimum and maximum of
    ``offset + (c + a*x) * abs(x)**k`` over ``x = cos(theta - m)`` in
    ``[-1, 1]`` are taken over ``x`` in ``{-1, 0, 1}`` plus the stationary
    point ``x = -k*c / ((k + 1) * a)`` when it lies strictly inside
    ``(-1, 1)``. A cell is an exact band violation when those extrema lie
    outside ``fitting.response_band`` of its training responses, selected
    with ``protocol.split_trials``. Nonpositive exponents are classified as
    divergent when ``k < 0`` and ``c != 0`` or ``k < -1`` and ``a != 0``, and
    as other nonpositive otherwise. ``max_k`` is the largest positive ``k``
    (or ``None``), and ``max_k_half_width_degrees`` is the one-sided
    half-width in degrees of ``abs(cos)**k`` at half maximum there.
    """
    if not isinstance(summary, dict):
        raise ValueError("summary must be the mapping returned by refit.fit_all")
    models, shortlist = summary.get("models"), summary.get("shortlist")
    if not isinstance(models, dict) or not isinstance(shortlist, dict):
        raise ValueError("summary must contain models and shortlist")

    x, y = _cohort(cohort)
    cells = x.shape[0]
    train, _held = split_trials(x)
    band = np.asarray(fitting.response_band(y[:, train]), dtype=float)

    result = {}
    for model, equation, required in _MODELS:
        if model not in models:
            raise ValueError(f"summary must contain model {model!r}")
        if model not in shortlist:
            raise ValueError(f"summary shortlist must contain model {model!r}")
        row = models[model]
        if not isinstance(row, dict):
            raise ValueError(f"model {model!r} summary must be a mapping")
        entry = shortlist[model]
        if not isinstance(entry, dict) or entry.get("equation") != equation:
            raise ValueError(f"model {model!r} equation must be exactly {equation!r}")

        names = _names(row, model, required)
        params = _params(row, model, names, cells)
        index = {name: column for column, name in enumerate(names)}
        a = params[:, index["a"]]
        c = params[:, index["c"]]
        k = params[:, index["k"]]
        offset = params[:, index["b"]] if "b" in index else np.full(cells, 0.35)

        positive = k > 0
        divergent = ((k < 0) & (c != 0)) | ((k < -1) & (a != 0))
        violations = 0
        if np.any(positive):
            a_pos = a[positive]
            c_pos = c[positive]
            k_pos = k[positive]
            offset_pos = offset[positive]
            stationary = np.divide(
                -k_pos * c_pos,
                (k_pos + 1.0) * a_pos,
                out=np.full(a_pos.shape, np.nan),
                where=a_pos != 0,
            )
            interior = (stationary > -1.0) & (stationary < 1.0)
            stationary_values = offset_pos.copy()
            if np.any(interior):
                x_star = stationary[interior]
                stationary_values[interior] = (
                    offset_pos[interior]
                    + (c_pos[interior] + a_pos[interior] * x_star) * np.abs(x_star) ** k_pos[interior]
                )
            values = np.column_stack(
                [
                    offset_pos + (c_pos - a_pos),
                    offset_pos,
                    offset_pos + (c_pos + a_pos),
                    stationary_values,
                ]
            )
            extrema_band = band[positive]
            violations = int(
                np.count_nonzero(
                    (np.min(values, axis=1) < extrema_band[:, 0])
                    | (np.max(values, axis=1) > extrema_band[:, 1])
                )
            )

        if np.any(positive):
            max_k = float(np.max(k[positive]))
            half_width = float(np.degrees(np.arcsin(np.sqrt(-np.expm1(-2.0 * np.log(2.0) / max_k)))))
        else:
            max_k = None
            half_width = None

        result[model] = {
            "positive_cells": int(np.count_nonzero(positive)),
            "exact_band_violations": violations,
            "divergent_cells": int(np.count_nonzero(divergent)),
            "other_nonpositive_cells": int(np.count_nonzero(~positive & ~divergent)),
            "max_k": max_k,
            "max_k_half_width_degrees": half_width,
        }
    return result

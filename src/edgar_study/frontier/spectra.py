"""Common-mask comparison of matched rank spectra.

A rank is retained only when the data spectrum and every model spectrum are
finite and positive there. Each retained spectrum is trace-normalised using
only the retained ranks, and each model is compared with the data by the
root-mean-square difference of their log normalised values. Missing ranks
are reported with the spectrum or spectra responsible; values are never
clipped. ``sufficient_coverage`` only records whether the retained fraction
meets the caller's supplied minimum.
"""

from collections.abc import Mapping

import numpy as np


def _spectrum(name, value):
    try:
        raw = np.asarray(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"spectrum {name!r} must be a one-dimensional numeric array") from exc
    if raw.dtype.kind not in "iuf":
        raise ValueError(f"spectrum {name!r} must be numeric")
    values = raw.astype(float)
    if values.ndim != 1:
        raise ValueError(f"spectrum {name!r} must be one-dimensional")
    if values.size == 0:
        raise ValueError(f"spectrum {name!r} must be nonempty")
    return values


def _ranks(ranks, n_ranks):
    if ranks is None:
        return list(range(1, n_ranks + 1))
    try:
        raw = np.asarray(ranks)
    except (TypeError, ValueError) as exc:
        raise ValueError("ranks must be a one-dimensional array of positive integers") from exc
    if raw.ndim != 1 or raw.size != n_ranks or raw.dtype.kind not in "iuf":
        raise ValueError("ranks must match the spectra and contain positive integers")
    values = raw.astype(float)
    if (
        not np.isfinite(values).all()
        or (values <= 0).any()
        or (values != np.floor(values)).any()
        or (np.diff(values) <= 0).any()
    ):
        raise ValueError("ranks must be positive and strictly increasing")
    return [int(rank) for rank in values]


def compare_spectra(data, models, *, minimum_coverage, ranks=None):
    """Compare model rank spectra with a data rank spectrum on common ranks.

    ``data`` and every value in ``models`` must be one-dimensional spectra of
    the same length. ``minimum_coverage`` is required and must lie in
    ``(0, 1]``; no default or scientific threshold is supplied here. Optional
    ``ranks`` labels the supplied positions (by default ``1..n``).

    Returns retained and missing ranks with reasons, coverage and its
    sufficiency flag, trace-normalised retained values keyed by ``"data"``
    and model name, and the RMS log difference of each model from the data
    (``None`` when no rank is retained).
    """
    if isinstance(minimum_coverage, bool) or not isinstance(
        minimum_coverage, (int, float, np.integer, np.floating)
    ):
        raise ValueError("minimum_coverage must be a number in (0, 1]")
    minimum_coverage = float(minimum_coverage)
    if not np.isfinite(minimum_coverage) or not 0.0 < minimum_coverage <= 1.0:
        raise ValueError("minimum_coverage must be a number in (0, 1]")

    if not isinstance(models, Mapping):
        raise TypeError("models must be a mapping of model name to spectrum")
    if not models:
        raise ValueError("at least one model spectrum is required")
    if "data" in models:
        raise ValueError("model name 'data' is reserved for the data spectrum")

    spectra = {"data": _spectrum("data", data)}
    for name, value in models.items():
        spectra[name] = _spectrum(name, value)

    n_ranks = len(spectra["data"])
    if any(len(values) != n_ranks for values in spectra.values()):
        lengths = ", ".join(f"{name!r} has {len(values)} ranks" for name, values in spectra.items())
        raise ValueError(f"all spectra must have the same length: {lengths}")

    rank_labels = _ranks(ranks, n_ranks)
    stacked = np.stack(list(spectra.values()))
    retained_mask = (np.isfinite(stacked) & (stacked > 0)).all(axis=0)
    retained_ranks = [rank for rank, keep in zip(rank_labels, retained_mask, strict=True) if keep]

    missing_ranks = []
    for index, keep in enumerate(retained_mask):
        if keep:
            continue
        reasons = {}
        for name, values in spectra.items():
            value = values[index]
            if not np.isfinite(value):
                reasons[name] = "nonfinite"
            elif value <= 0:
                reasons[name] = "nonpositive"
        missing_ranks.append({"rank": rank_labels[index], "reasons": reasons})

    coverage = len(retained_ranks) / n_ranks
    trace_normalized = {}
    normalized = {}
    for name, values in spectra.items():
        retained = values[retained_mask]
        if retained.size:
            trace = float(retained.sum())
            if not np.isfinite(trace):
                raise ValueError(f"spectrum {name!r} has a nonfinite trace on the common ranks")
            retained = retained / trace
        normalized[name] = retained
        trace_normalized[name] = [float(value) for value in retained]

    rms_log_difference = {}
    for name in models:
        if not retained_ranks:
            rms_log_difference[name] = None
        else:
            difference = np.log(normalized[name]) - np.log(normalized["data"])
            rms_log_difference[name] = float(np.sqrt(np.mean(difference**2)))

    return {
        "n_ranks": int(n_ranks),
        "retained_count": len(retained_ranks),
        "retained_ranks": retained_ranks,
        "missing_ranks": missing_ranks,
        "coverage": float(coverage),
        "minimum_coverage": minimum_coverage,
        "sufficient_coverage": bool(retained_ranks) and coverage >= minimum_coverage,
        "rms_log_difference": rms_log_difference,
        "trace_normalized": trace_normalized,
    }

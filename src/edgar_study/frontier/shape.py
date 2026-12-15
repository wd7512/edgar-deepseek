"""Exploratory per-cell shape diagnostics for curves on a dense uniform circular grid.

Diagnostics are reported as measured, without thresholding cells into accepted or rejected sets.
"""

import numpy as np


def shape_diagnostics(curves, endpoint=None, band=None):
    """Report shape summaries for each curve row.

    ``curves`` has shape ``(cells, points)`` and is sampled on a uniform grid
    over ``[0, 2*pi)``, with the endpoint at ``2*pi`` excluded. ``endpoint`` is
    the separately evaluated value at ``2*pi``, with shape ``(cells,)``.
    ``band`` is an optional ``(low, high)`` pair whose entries are scalars or
    ``(cells,)`` arrays.

    All returned arrays are per cell. ``opposite_response`` is interpolated at
    half a turn from the grid peak. Harmonic values are the magnitudes of the
    first two Fourier vectors of each curve after subtracting its minimum,
    divided by the sum of absolute values of that shifted curve. Band
    excursions are the largest distances below ``low`` and above ``high`` over
    the grid values plus ``endpoint`` when supplied, and are ``None`` without
    a band. Flat finite rows have undefined harmonics, reported as NaN with
    ``flat`` true. Rows containing a nonfinite grid value or endpoint are
    flagged in ``nonfinite``. A summary is NaN when a value it depends on is
    nonfinite; the literal endpoint mismatch is still reported.
    """
    values = np.asarray(curves, dtype=float)
    if values.ndim != 2:
        raise ValueError("curves must be two-dimensional (cells x points)")
    cells, points = values.shape
    if cells < 1 or points < 4:
        raise ValueError("curves needs at least one cell and at least four points")

    if endpoint is None:
        endpoint_values = None
    else:
        endpoint_values = np.asarray(endpoint, dtype=float)
        if endpoint_values.shape != (cells,):
            raise ValueError(f"endpoint must have shape ({cells},), got {endpoint_values.shape}")

    lows = highs = None
    if band is not None:
        try:
            low_raw, high_raw = band
        except (TypeError, ValueError) as exc:
            raise ValueError("band must be a (low, high) pair") from exc

        def bound(value):
            array = np.asarray(value, dtype=float)
            if array.ndim == 0:
                return np.full(cells, float(array))
            if array.shape == (cells,):
                return array
            raise ValueError("band bounds must be scalars or have shape (cells,)")

        lows, highs = bound(low_raw), bound(high_raw)
        if not (np.isfinite(lows).all() and np.isfinite(highs).all() and (lows <= highs).all()):
            raise ValueError("band bounds must be finite with low <= high in every cell")

    finite_grid = np.isfinite(values).all(axis=1)
    nonfinite = ~finite_grid
    if endpoint_values is not None:
        nonfinite = nonfinite | ~np.isfinite(endpoint_values)
    valid = ~nonfinite
    rows = np.arange(cells)

    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        endpoint_mismatch = None
        if endpoint_values is not None:
            endpoint_mismatch = np.abs(endpoint_values - values[:, 0])

        peak_index = np.argmax(values, axis=1)
        peak_response = values[rows, peak_index]
        position = peak_index + points / 2
        base = np.floor(position).astype(int)
        fraction = position - base
        first = base % points
        opposite_response = (1.0 - fraction) * values[rows, first] + fraction * values[
            rows, (first + 1) % points
        ]
        largest_jump = np.max(np.abs(np.roll(values, -1, axis=1) - values), axis=1)

        shifted = values - np.min(values, axis=1, keepdims=True)
        denominator = np.sum(np.abs(shifted), axis=1)
        flat = finite_grid & (denominator == 0)
        spectrum = np.fft.rfft(shifted, axis=1)
        harmonics = {}
        for order in (1, 2):
            harmonics[order] = np.divide(
                np.abs(spectrum[:, order]),
                denominator,
                out=np.full(cells, np.nan),
                where=finite_grid & (denominator > 0),
            )

        band_below = band_above = None
        if lows is not None:
            included = values if endpoint_values is None else np.hstack([values, endpoint_values[:, None]])
            band_below = np.maximum(0.0, lows - np.min(included, axis=1))
            band_above = np.maximum(0.0, np.max(included, axis=1) - highs)

    def defined(values_array, usable):
        return np.where(usable, values_array, np.nan)

    return {
        "endpoint_mismatch": endpoint_mismatch,
        "nonfinite": nonfinite,
        "band_below": defined(band_below, valid) if band_below is not None else None,
        "band_above": defined(band_above, valid) if band_above is not None else None,
        "peak_response": defined(peak_response, finite_grid),
        "opposite_response": defined(opposite_response, finite_grid),
        "peak_minus_opposite": defined(peak_response - opposite_response, finite_grid),
        "largest_jump": defined(largest_jump, finite_grid),
        "harmonic_1": harmonics[1],
        "harmonic_2": harmonics[2],
        "flat": flat,
    }

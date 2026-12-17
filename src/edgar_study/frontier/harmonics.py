"""Angular Fourier harmonic profile of curve cells."""

import numpy as np


def harmonic_profile(curves):
    """Return the mean angular variance and harmonic tail profile of ``curves``.

    ``curves`` must be a finite two-dimensional numeric array with one row per
    cell and an even number of at least 64 uniformly spaced angles per row,
    with the endpoint excluded. The tail contains Fourier harmonics 6 and
    above, including Nyquist, weighted by Parseval's theorem. Ratios with a
    zero denominator are returned as ``None``.
    """
    try:
        raw = np.asarray(curves)
    except (TypeError, ValueError) as exc:
        raise ValueError("curves must be a two-dimensional numeric array") from exc
    if raw.dtype.kind not in "iuf":
        raise ValueError("curves must be a two-dimensional numeric array")
    values = raw.astype(float)
    if values.ndim != 2:
        raise ValueError("curves must be a two-dimensional numeric array")
    n_cells, n_angles = values.shape
    if n_cells == 0:
        raise ValueError("curves must contain at least one cell")
    if n_angles < 64 or n_angles % 2:
        raise ValueError("curves must have an even number of angles, at least 64")
    if not np.isfinite(values).all():
        raise ValueError("curves must contain only finite values")

    coefficients = np.fft.rfft(values, axis=1)
    weights = np.full(coefficients.shape[1], 2.0)
    weights[0] = 0.0
    weights[-1] = 1.0
    contributions = (coefficients.real**2 + coefficients.imag**2) * weights / n_angles**2
    variance_per_cell = contributions.sum(axis=1)
    tail_per_cell = contributions[:, 6:].sum(axis=1)
    flat = np.ptp(values, axis=1) == 0.0
    variance_per_cell[flat] = 0.0
    tail_per_cell[flat] = 0.0

    total_variance = float(variance_per_cell.mean())
    tail_variance = float(tail_per_cell.mean())
    total_tail = float(tail_per_cell.sum())
    top_count = (n_cells + 99) // 100
    top_percent_tail = float(np.sort(tail_per_cell)[-top_count:].sum())

    return {
        "total_variance": total_variance,
        "tail_variance": tail_variance,
        "tail_fraction": tail_variance / total_variance if total_variance > 0.0 else None,
        "top_cell_share": float(tail_per_cell.max()) / total_tail if total_tail > 0.0 else None,
        "top_percent_share": top_percent_tail / total_tail if total_tail > 0.0 else None,
    }

"""Connected-peak widths for curves on a uniform circular grid."""

import numpy as np


def _crossing_distance(row, peak_index, level, direction):
    steps = np.arange(1, len(row))
    ordered = row[(peak_index + direction * steps) % len(row)]
    first = int(np.argmax(ordered <= level))
    previous = row[peak_index] if first == 0 else ordered[first - 1]
    current = ordered[first]
    fraction = (previous - level) / (previous - current)
    return first + fraction


def peak_widths(curves):
    """Report connected-peak FWHM and flank asymmetry for each curve row.

    ``curves`` has shape ``(cells, points)``, sampled uniformly over a full
    circle with the endpoint excluded. For each finite, nonflat row, the peak
    is the first grid maximum. The half-height level is the row minimum plus
    half the range above it. Widths on each side extend from that peak to the
    nearest crossing of the level, linearly interpolated between grid points
    and traversed around the circle. ``width_degrees`` is the sum of the two
    distances, and ``asymmetry`` is ``(right - left) / (right + left)``.

    ``tied_peak`` is true when a finite row's maximum occurs more than once,
    so a finite flat row is tied. Rows containing a nonfinite value have
    ``nonfinite`` true and ``tied_peak`` false. Width and asymmetry are NaN
    for flat and nonfinite rows.
    """
    values = np.asarray(curves, dtype=float)
    if values.ndim != 2:
        raise ValueError("curves must be two-dimensional (cells x points)")
    cells, points = values.shape
    if cells < 1 or points < 4:
        raise ValueError("curves needs at least one cell and at least four points")

    width_degrees = np.full(cells, np.nan)
    asymmetry = np.full(cells, np.nan)
    tied_peak = np.zeros(cells, dtype=bool)
    flat = np.zeros(cells, dtype=bool)
    nonfinite = ~np.isfinite(values).all(axis=1)
    step_degrees = 360.0 / points

    for cell in np.flatnonzero(~nonfinite):
        row = values[cell]
        peak_index = int(np.argmax(row))
        peak = row[peak_index]
        minimum = np.min(row)
        tied_peak[cell] = np.count_nonzero(row == peak) > 1
        if peak == minimum:
            flat[cell] = True
            continue
        level = minimum + 0.5 * (peak - minimum)
        left = _crossing_distance(row, peak_index, level, -1)
        right = _crossing_distance(row, peak_index, level, 1)
        width_degrees[cell] = (left + right) * step_degrees
        asymmetry[cell] = (right - left) / (right + left)

    return {
        "width_degrees": width_degrees,
        "asymmetry": asymmetry,
        "tied_peak": tied_peak,
        "flat": flat,
        "nonfinite": nonfinite,
    }

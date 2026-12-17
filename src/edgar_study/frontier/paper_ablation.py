"""Paper-model ablations and peak seam jumps for fitted ``ai_model`` parameters."""

import numpy as np

from edgar_study.paper_models import ai_model, parameter_names

_NAMES = tuple(parameter_names(ai_model))
_WIDTH_PAIRS = ((4, 5), (6, 7))


def _clipped(params, names):
    if isinstance(names, (str, bytes)):
        raise ValueError("names must be the ordered ai_model parameter names")
    try:
        ordered = tuple(names)
    except TypeError as exc:
        raise ValueError("names must be the ordered ai_model parameter names") from exc
    if any(not isinstance(name, str) for name in ordered) or ordered != _NAMES:
        raise ValueError("names must be the ordered ai_model parameter names")
    if params is None:
        raise ValueError("params must be a finite numeric array with shape (cells, 11)")
    try:
        values = np.asarray(params)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("params must be a finite numeric array with shape (cells, 11)") from exc
    if values.dtype.kind not in "fiu" or values.ndim != 2 or values.shape[0] < 1 or values.shape[1] != 11:
        raise ValueError("params must be a finite numeric array with shape (cells, 11)")
    try:
        clipped = np.array(values, dtype=float, copy=True)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("params must be a finite numeric array with shape (cells, 11)") from exc
    if not np.isfinite(clipped).all():
        raise ValueError("params must contain only finite values")
    clipped[:, 0] = np.clip(clipped[:, 0], 0, 2 * np.pi)
    clipped[:, 1:4] = np.clip(clipped[:, 1:4], 0, None)
    clipped[:, 4:8] = np.clip(clipped[:, 4:8], 0.01, None)
    clipped[:, 8:10] = np.clip(clipped[:, 8:10], 0.1, 10)
    clipped[:, 10] = np.clip(clipped[:, 10], -np.pi, np.pi)
    return clipped


def variants(params, names):
    """Return clipped ``ai_model`` parameter variants for each ablation.

    ``params`` is a finite ``(cells, 11)`` array and ``names`` its ordered
    ``ai_model`` parameter names. The exact ``ai_model`` clipping is applied
    before any edit. ``symmetric`` replaces each left/right width pair by
    its arithmetic mean, ``gaussian`` sets both exponents to 2, and
    ``antipodal`` sets the second-peak offset to 0; the remaining keys
    combine those edits. Each value is an independent array.
    """
    clipped = _clipped(params, names)

    def build(symmetric=False, gaussian=False, antipodal=False):
        result = clipped.copy()
        if symmetric:
            for left, right in _WIDTH_PAIRS:
                result[:, left : right + 1] = ((clipped[:, left] + clipped[:, right]) / 2)[:, None]
        if gaussian:
            result[:, 8:10] = 2.0
        if antipodal:
            result[:, 10] = 0.0
        return result

    return {
        "original": build(),
        "symmetric": build(symmetric=True),
        "gaussian": build(gaussian=True),
        "antipodal": build(antipodal=True),
        "symmetric_gaussian": build(symmetric=True, gaussian=True),
        "symmetric_antipodal": build(symmetric=True, antipodal=True),
        "gaussian_antipodal": build(gaussian=True, antipodal=True),
        "symmetric_gaussian_antipodal": build(symmetric=True, gaussian=True, antipodal=True),
    }


def seam_jumps(params, names):
    """Return each peak's absolute seam jump as a ``(cells, 2)`` array.

    For each of the two peaks, this is the absolute difference between the
    analytical limits of that individual peak at wrapped distances ``-pi``
    and ``+pi``, using the clipped parameters.
    """
    clipped = _clipped(params, names)
    jumps = np.empty((len(clipped), 2))
    for peak in range(2):
        amplitude = clipped[:, 2 + peak]
        exponent = clipped[:, 8 + peak]
        left = amplitude * np.exp(-0.5 * (np.pi / clipped[:, 4 + 2 * peak]) ** exponent)
        right = amplitude * np.exp(-0.5 * (np.pi / clipped[:, 5 + 2 * peak]) ** exponent)
        jumps[:, peak] = np.abs(left - right)
    return jumps

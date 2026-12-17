"""Empirical, noise-matched and noiseless population spectra built on the geometry utilities."""

import numpy as np

from edgar_study import geometry


def empirical(y, angles, *, seed=0, n_bins=256, n_repeats=6):
    """Return the rcvPCA spectrum of `y` at trial `angles` and its independent repeat noise.

    Trials are binned with `geometry.bin_repeats`; the noise is
    `geometry.independent_noise` applied to each cell's residuals from its repeat mean.
    """
    binned = geometry.bin_repeats(y, angles, n_bins=n_bins, n_repeats=n_repeats, seed=seed)
    noise = geometry.independent_noise(binned - binned.mean(axis=2, keepdims=True))
    return geometry.rcvpca(binned), noise


def matched(predictions, angles, noise, *, seed=0, n_bins=None, n_repeats=None):
    """Return the rcvPCA spectrum of noiseless `predictions` at `angles` plus the provided `noise`.

    Predictions are binned with `geometry.bin_repeats` using the same `seed` as the empirical
    binning, then `noise` (cells × bins × repeats) is added. `n_bins` and `n_repeats` default
    to the corresponding dimensions of `noise`.
    """
    noise = np.asarray(noise)
    if n_bins is None:
        n_bins = noise.shape[1]
    if n_repeats is None:
        n_repeats = noise.shape[2]
    binned = geometry.bin_repeats(predictions, angles, n_bins=n_bins, n_repeats=n_repeats, seed=seed)
    return geometry.rcvpca(binned + noise)


def noiseless(curves):
    """Return the PCA spectrum of noiseless cells × angles tuning `curves`."""
    return geometry.pca_spectrum(np.asarray(curves, dtype=float))


def _fit_slope(fit, spectrum):
    try:
        value = float(fit(spectrum, fit_range=(11, 49), space="log").slope)
    except (ValueError, FloatingPointError, np.linalg.LinAlgError):
        return None
    return value if np.isfinite(value) else None


def metrics(spectrum):
    """Return JSON-safe summary metrics for a rank `spectrum`.

    `alpha` and `M` are the log-space power-law and Gaussian-decay fits over ranks 11-49
    (`None` when a fit is impossible or non-finite). `positive_count` counts the positive
    values in that window and `eigenvalues` lists the first 49 values, including
    nonpositive ones (`None` for non-finite values).
    """
    values = np.asarray(spectrum, dtype=float)
    window = values[10:49]
    positive_count = int(np.count_nonzero(np.isfinite(window) & (window > 0)))
    enough = positive_count >= 2 and np.isfinite(window).all()
    return {
        "alpha": _fit_slope(geometry.fit_power_law, values) if enough else None,
        "M": _fit_slope(geometry.fit_gaussian_decay, values) if enough else None,
        "positive_count": positive_count,
        "eigenvalues": [float(value) if np.isfinite(value) else None for value in values[:49]],
    }

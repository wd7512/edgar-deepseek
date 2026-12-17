import json

import numpy as np
import pytest

from edgar_study import geometry
from edgar_study.frontier import population


def synthetic(n_cells=48, n_bins=16, trials_per_bin=6, seed=7):
    rng = np.random.default_rng(seed)
    centres = (np.arange(n_bins) + 0.5) * 2 * np.pi / n_bins
    jitter = np.linspace(-0.15, 0.15, trials_per_bin)
    angles = (np.repeat(centres, trials_per_bin) + np.tile(jitter, n_bins)) % (2 * np.pi)
    k = np.arange(1, 4, dtype=float)
    coefficients = rng.standard_normal((n_cells, 2 * k.size)) * np.concatenate([k, k]) ** -1.0
    trial_modes = np.concatenate([np.cos(np.outer(angles, k)), np.sin(np.outer(angles, k))], axis=1)
    centre_modes = np.concatenate([np.cos(np.outer(centres, k)), np.sin(np.outer(centres, k))], axis=1)
    predictions = coefficients @ trial_modes.T
    curves = coefficients @ centre_modes.T
    y = predictions + 0.4 * rng.standard_normal(predictions.shape)
    return y, angles, predictions, curves


def test_empirical_returns_rcvpca_spectrum_and_rotated_repeat_noise():
    y, angles, _, _ = synthetic()

    spectrum, noise = population.empirical(y, angles, seed=0, n_bins=16, n_repeats=3)

    binned = geometry.bin_repeats(y, angles, n_bins=16, n_repeats=3, seed=0)
    residuals = binned - binned.mean(axis=2, keepdims=True)
    assert spectrum.shape == (16,)
    assert noise.shape == (48, 16, 3)
    assert np.allclose(spectrum, geometry.rcvpca(binned))
    assert np.allclose(noise, geometry.independent_noise(residuals))
    assert np.allclose(np.sort(noise, axis=1), np.sort(residuals, axis=1))
    assert np.allclose(noise.mean(axis=1), residuals.mean(axis=1))


def test_empirical_of_noiseless_binned_data_has_zero_noise_and_pca_spectrum():
    _, angles, _, curves = synthetic()
    bin_index = np.floor(np.mod(angles, 2 * np.pi) / (2 * np.pi) * 16).astype(int) % 16
    y = curves[:, bin_index]

    spectrum, noise = population.empirical(y, angles, seed=0, n_bins=16, n_repeats=3)

    assert np.allclose(noise, 0.0)
    assert np.allclose(spectrum, geometry.pca_spectrum(curves))


def test_empirical_is_reproducible_for_the_same_seed():
    y, angles, _, _ = synthetic()

    first = population.empirical(y, angles, seed=3, n_bins=16, n_repeats=3)
    second = population.empirical(y, angles, seed=3, n_bins=16, n_repeats=3)

    assert np.allclose(first[0], second[0])
    assert np.allclose(first[1], second[1])


def test_matched_bins_predictions_with_the_same_seed_and_adds_the_provided_noise():
    y, angles, predictions, _ = synthetic()
    _, noise = population.empirical(y, angles, seed=0, n_bins=16, n_repeats=3)

    spectrum = population.matched(predictions, angles, noise, seed=0, n_bins=16, n_repeats=3)
    binned = geometry.bin_repeats(predictions, angles, n_bins=16, n_repeats=3, seed=0)

    assert spectrum.shape == (16,)
    assert np.allclose(spectrum, geometry.rcvpca(binned + noise))
    assert np.allclose(spectrum, population.matched(predictions, angles, noise, seed=0))
    assert not np.allclose(
        population.matched(predictions, angles, np.zeros_like(noise), seed=0),
        spectrum,
        atol=1e-10,
        rtol=1e-10,
    )
    assert not np.allclose(
        population.matched(predictions, angles, noise, seed=1, n_bins=16, n_repeats=3),
        spectrum,
        atol=1e-10,
        rtol=1e-10,
    )


def test_matched_with_zero_noise_equals_empirical_spectrum_of_the_predictions():
    _, angles, predictions, _ = synthetic()
    noise = np.zeros((48, 16, 3))

    spectrum = population.matched(predictions, angles, noise, seed=2, n_bins=16, n_repeats=3)
    empirical_spectrum, _ = population.empirical(predictions, angles, seed=2, n_bins=16, n_repeats=3)

    assert np.allclose(spectrum, empirical_spectrum)


def test_noiseless_recovers_known_variances():
    theta = 2 * np.pi * np.arange(8) / 8
    basis = np.column_stack([np.cos(theta), np.sin(theta)]) / 2.0
    loadings = np.array([[2.0, 1.0], [2.0, -1.0], [-2.0, 1.0], [-2.0, -1.0]])
    curves = loadings @ basis.T + 3.0

    spectrum = population.noiseless(curves)

    assert np.allclose(spectrum, [4.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], atol=1e-12)


def test_metrics_recovers_a_power_law():
    ranks = np.arange(1, 101, dtype=float)
    spectrum = 2.5 * ranks**-3.5

    result = population.metrics(spectrum)

    assert result["alpha"] == pytest.approx(3.5)
    assert isinstance(result["M"], float)
    assert result["positive_count"] == 39
    assert result["eigenvalues"] == pytest.approx(list(spectrum[:49]))
    assert all(isinstance(value, float) for value in result["eigenvalues"])
    assert isinstance(result["positive_count"], int)
    assert json.loads(json.dumps(result, allow_nan=False))["positive_count"] == 39


def test_metrics_recovers_a_gaussian_decay_width():
    ranks = np.arange(1, 101, dtype=float)
    spectrum = 4.0 * np.exp(-(ranks**2) / (2 * 12.0**2))

    result = population.metrics(spectrum)

    assert result["M"] == pytest.approx(12.0)
    assert isinstance(result["alpha"], float)
    assert result["positive_count"] == 39
    json.dumps(result, allow_nan=False)


def test_metrics_keeps_nonpositive_eigenvalues_and_fits_the_positive_ranks():
    ranks = np.arange(1, 101, dtype=float)
    spectrum = ranks**-2.0
    spectrum[19] = -5.0
    spectrum[20] = 0.0

    result = population.metrics(spectrum)

    assert result["alpha"] == pytest.approx(2.0)
    assert result["positive_count"] == 37
    assert result["eigenvalues"][19] == pytest.approx(-5.0)
    assert result["eigenvalues"][20] == pytest.approx(0.0)
    assert len(result["eigenvalues"]) == 49
    json.dumps(result, allow_nan=False)


def test_metrics_reports_none_for_fits_without_enough_positive_ranks():
    spectrum = np.full(100, -1.0)
    spectrum[:10] = np.arange(10, 0, -1, dtype=float)
    spectrum[60] = 1.0

    result = population.metrics(spectrum)

    assert result["alpha"] is None
    assert result["M"] is None
    assert result["positive_count"] == 0
    assert result["eigenvalues"][:10] == pytest.approx(list(spectrum[:10]))
    assert result["eigenvalues"][10:] == pytest.approx([-1.0] * 39)
    json.dumps(result, allow_nan=False)


def test_metrics_reports_none_for_a_single_positive_rank_in_the_window():
    spectrum = np.full(60, -1.0)
    spectrum[10] = 1.0

    result = population.metrics(spectrum)

    assert result["alpha"] is None
    assert result["M"] is None
    assert result["positive_count"] == 1


def test_metrics_reports_none_for_a_gaussian_fit_to_an_increasing_spectrum():
    ranks = np.arange(1, 101, dtype=float)

    result = population.metrics(ranks**2.0)

    assert result["alpha"] == pytest.approx(-2.0)
    assert result["M"] is None
    assert result["positive_count"] == 39
    json.dumps(result, allow_nan=False)


def test_metrics_reports_none_for_nonfinite_window_values_and_stays_json_safe():
    ranks = np.arange(1, 101, dtype=float)
    spectrum = ranks**-3.0
    spectrum[14] = np.inf

    result = population.metrics(spectrum)

    assert result["alpha"] is None
    assert result["M"] is None
    assert result["eigenvalues"][14] is None
    assert result["positive_count"] == 38
    assert json.loads(json.dumps(result, allow_nan=False))["eigenvalues"][14] is None


def test_metrics_accepts_a_short_spectrum():
    result = population.metrics([4.0, 1.0, 0.25, -1.0])

    assert result == {
        "alpha": None,
        "M": None,
        "positive_count": 0,
        "eigenvalues": [4.0, 1.0, 0.25, -1.0],
    }
    json.dumps(result, allow_nan=False)

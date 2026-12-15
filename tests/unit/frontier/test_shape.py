import numpy as np
import pytest

from edgar_study.frontier.shape import shape_diagnostics

N = 360
THETA = np.linspace(0.0, 2 * np.pi, N, endpoint=False)


def test_periodic_curves_report_mismatch_peak_opposite_jump_and_harmonics():
    curves = np.vstack(
        [
            2.0 + 3.0 * np.cos(THETA),
            1.0 + 2.0 * np.cos(2 * THETA),
        ]
    )
    endpoint = np.array([2.0 + 3.0, 1.0 + 2.0])

    result = shape_diagnostics(curves, endpoint)

    np.testing.assert_allclose(result["endpoint_mismatch"], [0.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(result["peak_response"], [5.0, 3.0])
    np.testing.assert_allclose(result["opposite_response"], [-1.0, 3.0])
    np.testing.assert_allclose(result["peak_minus_opposite"], [6.0, 0.0])
    np.testing.assert_allclose(
        result["largest_jump"], [3.0 * np.sin(2 * np.pi / N), 2.0 * np.sin(4 * np.pi / N)]
    )
    np.testing.assert_allclose(result["harmonic_1"], [0.5, 0.0], atol=1e-12)
    np.testing.assert_allclose(result["harmonic_2"], [0.0, 0.5], atol=1e-12)
    np.testing.assert_array_equal(result["nonfinite"], [False, False])
    np.testing.assert_array_equal(result["flat"], [False, False])
    assert result["band_below"] is None
    assert result["band_above"] is None


def test_nonperiodic_endpoint_mismatch_is_reported_without_filtering():
    ramp = THETA / (2 * np.pi)
    result = shape_diagnostics(ramp[None, :], np.array([1.0]))

    np.testing.assert_allclose(result["endpoint_mismatch"], [1.0])
    np.testing.assert_allclose(result["peak_response"], [ramp.max()])
    assert result["largest_jump"][0] > 0.99


def test_band_excursions_and_isolated_spike_jump():
    curve = np.full(64, 0.5)
    curve[10] = 3.0
    curve[42] = -1.0

    result = shape_diagnostics(curve[None, :], np.array([0.5]), band=(0.0, 1.0))

    np.testing.assert_allclose(result["band_below"], [1.0])
    np.testing.assert_allclose(result["band_above"], [2.0])
    np.testing.assert_allclose(result["largest_jump"], [2.5])
    np.testing.assert_allclose(result["peak_response"], [3.0])
    np.testing.assert_allclose(result["opposite_response"], [-1.0])
    np.testing.assert_allclose(result["peak_minus_opposite"], [4.0])


def test_training_band_can_be_per_cell():
    curves = np.full((2, 64), 0.5)
    curves[0, 10] = 3.0
    curves[1, 10] = -1.0
    band = (np.array([0.0, 0.4]), np.array([1.0, 0.6]))

    result = shape_diagnostics(curves, np.full(2, 0.5), band=band)

    np.testing.assert_allclose(result["band_below"], [0.0, 1.4])
    np.testing.assert_allclose(result["band_above"], [2.0, 0.0])


def test_endpoint_counts_toward_band_excursion_when_supplied():
    curve = np.full(64, 0.5)

    result = shape_diagnostics(curve[None, :], np.array([2.0]), band=(0.0, 1.0))

    np.testing.assert_allclose(result["band_above"], [1.0])
    np.testing.assert_allclose(result["band_below"], [0.0])
    np.testing.assert_allclose(result["endpoint_mismatch"], [1.5])


def test_flat_curves_are_explicit_and_harmonics_undefined():
    curves = np.full((1, N), 2.5)

    result = shape_diagnostics(curves, np.array([2.5]))

    np.testing.assert_array_equal(result["flat"], [True])
    assert np.isnan(result["harmonic_1"]).all()
    assert np.isnan(result["harmonic_2"]).all()
    np.testing.assert_allclose(result["peak_response"], [2.5])
    np.testing.assert_allclose(result["opposite_response"], [2.5])
    np.testing.assert_allclose(result["peak_minus_opposite"], [0.0])
    np.testing.assert_allclose(result["largest_jump"], [0.0])


def test_nonfinite_rows_are_flagged_and_derived_metrics_undefined():
    finite = 1.0 + np.cos(THETA)
    with_nan = finite.copy()
    with_nan[17] = np.nan
    with_inf = finite.copy()
    with_inf[23] = np.inf
    curves = np.vstack([finite, with_nan, with_inf, finite])
    endpoint = np.array([2.0, 2.0, 2.0, np.inf])

    result = shape_diagnostics(curves, endpoint, band=(0.0, 2.0))

    np.testing.assert_array_equal(result["nonfinite"], [False, True, True, True])
    np.testing.assert_array_equal(result["flat"], [False, False, False, False])
    for key in ("harmonic_1", "harmonic_2", "peak_response", "opposite_response", "largest_jump"):
        assert np.isnan(result[key][1:3]).all(), key
        assert np.isfinite(result[key][0]) and np.isfinite(result[key][3]), key
    for key in ("band_below", "band_above"):
        assert np.isnan(result[key][1:]).all(), key
        assert np.isfinite(result[key][0]), key
    np.testing.assert_allclose(result["endpoint_mismatch"][:3], [0.0, 0.0, 0.0])
    assert np.isinf(result["endpoint_mismatch"][3])


def test_harmonics_and_circular_summaries_are_shift_invariant():
    curve = 1.0 + 2.0 * np.cos(THETA) + 0.5 * np.cos(2 * THETA - 0.3)
    original = shape_diagnostics(curve[None, :], np.array([curve[0]]))

    rolled = np.roll(curve, 53) + 10.0
    shifted = shape_diagnostics(rolled[None, :], np.array([rolled[0]]), band=(-20.0, 20.0))

    for key in ("harmonic_1", "harmonic_2", "largest_jump", "peak_minus_opposite", "endpoint_mismatch"):
        np.testing.assert_allclose(shifted[key], original[key])
    np.testing.assert_allclose(shifted["peak_response"], original["peak_response"] + 10.0)
    np.testing.assert_allclose(shifted["opposite_response"], original["opposite_response"] + 10.0)


def test_invalid_inputs_raise():
    curves = np.ones((2, 16))
    endpoint = np.ones(2)

    with pytest.raises(ValueError, match="two-dimensional"):
        shape_diagnostics(np.ones(16), np.ones(1))
    with pytest.raises(ValueError, match="endpoint"):
        shape_diagnostics(curves, np.ones(3))
    with pytest.raises(ValueError, match="band"):
        shape_diagnostics(curves, endpoint, band=(2.0, 1.0))
    with pytest.raises(ValueError, match="at least"):
        shape_diagnostics(np.ones((1, 3)), np.ones(1))

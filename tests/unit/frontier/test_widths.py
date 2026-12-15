import warnings

import numpy as np
import pytest

from edgar_study.frontier.widths import peak_widths

N = 360
THETA = np.linspace(0.0, 2 * np.pi, N, endpoint=False)


def _triangle(peak=100, left=30, right=60, height=2.0, baseline=0.0):
    offset = (np.arange(N) - peak + N // 2) % N - N // 2
    curve = np.full(N, baseline)
    rising = (offset >= -left) & (offset <= 0)
    falling = (offset >= 0) & (offset <= right)
    curve[rising] = baseline + height * (1.0 + offset[rising] / left)
    curve[falling] = baseline + height * (1.0 - offset[falling] / right)
    return curve


def test_sinusoid_and_asymmetric_triangles_have_known_widths():
    sinusoid = 2.0 + 3.0 * np.cos(THETA)
    triangle = _triangle()
    interpolated = _triangle(left=33, right=57, height=10.0)
    curves = np.vstack([sinusoid, triangle, interpolated])

    result = peak_widths(curves)

    assert set(result) == {"width_degrees", "asymmetry", "tied_peak", "flat", "nonfinite"}
    np.testing.assert_allclose(result["width_degrees"], [180.0, 45.0, 45.0], atol=1e-9)
    np.testing.assert_allclose(result["asymmetry"], [0.0, 1.0 / 3.0, 4.0 / 15.0], atol=1e-9)
    np.testing.assert_array_equal(result["tied_peak"], [False, False, False])
    np.testing.assert_array_equal(result["flat"], [False, False, False])
    np.testing.assert_array_equal(result["nonfinite"], [False, False, False])


def test_wrap_roll_and_affine_transforms_preserve_widths():
    triangle = _triangle()
    wrapped = _triangle(peak=5)
    rolled = np.roll(triangle, 137)
    affine = -4.0 + 2.5 * np.roll(wrapped, 200)
    curves = np.vstack([triangle, wrapped, rolled, affine])

    result = peak_widths(curves)

    np.testing.assert_allclose(result["width_degrees"], np.full(4, 45.0), atol=1e-9)
    np.testing.assert_allclose(result["asymmetry"], np.full(4, 1.0 / 3.0), atol=1e-9)
    np.testing.assert_array_equal(result["flat"], np.zeros(4, dtype=bool))
    np.testing.assert_array_equal(result["nonfinite"], np.zeros(4, dtype=bool))


def test_first_of_separated_equal_peaks_defines_connected_width():
    narrow = _triangle(peak=50, left=10, right=10, height=10.0)
    broad = _triangle(peak=200, left=30, right=30, height=10.0)

    result = peak_widths((narrow + broad)[None, :])

    np.testing.assert_allclose(result["width_degrees"], [10.0], atol=1e-9)
    np.testing.assert_allclose(result["asymmetry"], [0.0], atol=1e-9)
    np.testing.assert_array_equal(result["tied_peak"], [True])


def test_tied_plateau_uses_first_maximum_for_asymmetry():
    curve = np.zeros(N)
    curve[90:101] = np.linspace(0.0, 10.0, 11)
    curve[101:122] = np.linspace(10.0, 0.0, 21)

    result = peak_widths(curve[None, :])

    np.testing.assert_allclose(result["width_degrees"], [16.0], atol=1e-9)
    np.testing.assert_allclose(result["asymmetry"], [3.0 / 8.0], atol=1e-9)
    np.testing.assert_array_equal(result["tied_peak"], [True])


def test_flat_and_nonfinite_rows_are_flagged_without_warnings():
    finite = _triangle()
    with_nan = finite.copy()
    with_nan[10] = np.nan
    with_inf = finite.copy()
    with_inf[23] = np.inf
    curves = np.vstack([finite, np.full(N, 2.5), with_nan, with_inf, np.full(N, np.nan)])

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = peak_widths(curves)

    np.testing.assert_array_equal(result["nonfinite"], [False, False, True, True, True])
    np.testing.assert_array_equal(result["flat"], [False, True, False, False, False])
    np.testing.assert_array_equal(result["tied_peak"], [False, True, False, False, False])
    assert np.isfinite(result["width_degrees"][0])
    assert np.isnan(result["width_degrees"][1:]).all()
    assert np.isnan(result["asymmetry"][1:]).all()


def test_invalid_peak_width_inputs_raise():
    with pytest.raises(ValueError, match="two-dimensional"):
        peak_widths(np.ones(N))
    with pytest.raises(ValueError, match="at least"):
        peak_widths(np.ones((0, N)))
    with pytest.raises(ValueError, match="at least"):
        peak_widths(np.ones((1, 3)))

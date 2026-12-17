import json

import numpy as np
import pytest

from edgar_study.frontier.harmonics import harmonic_profile

N = 64
THETA = np.linspace(0.0, 2.0 * np.pi, N, endpoint=False)


def mode(k, amplitude=1.0, phase=0.0):
    return amplitude * np.cos(k * THETA + phase)


@pytest.mark.parametrize(("k", "tail"), [(1, 0.0), (5, 0.0), (6, 2.0), (10, 2.0)])
def test_pure_modes(k, tail):
    result = harmonic_profile(np.array([mode(k, amplitude=2.0, phase=0.3)]))

    assert result["total_variance"] == pytest.approx(2.0)
    assert result["tail_variance"] == pytest.approx(tail, abs=1e-12)
    assert result["tail_fraction"] == pytest.approx(tail / 2.0, abs=1e-12)
    json.dumps(result)


def test_mixture():
    curves = np.vstack(
        [
            mode(1, amplitude=2.0) + mode(6, amplitude=3.0),
            mode(2) + mode(10),
        ]
    )
    original = curves.copy()

    result = harmonic_profile(curves)

    assert result["total_variance"] == pytest.approx(3.75)
    assert result["tail_variance"] == pytest.approx(2.5)
    assert result["tail_fraction"] == pytest.approx(2 / 3)
    assert result["top_cell_share"] == pytest.approx(0.9)
    assert result["top_percent_share"] == pytest.approx(0.9)
    assert np.array_equal(curves, original)


def test_scale_and_shift():
    base = np.vstack(
        [
            mode(1, amplitude=2.0) + mode(6, amplitude=3.0),
            mode(2) + mode(10),
        ]
    )

    result = harmonic_profile(3.0 * base + np.array([[10.0], [-4.0]]))

    assert result["total_variance"] == pytest.approx(9 * 3.75)
    assert result["tail_variance"] == pytest.approx(9 * 2.5)
    assert result["tail_fraction"] == pytest.approx(2 / 3)
    assert result["top_cell_share"] == pytest.approx(0.9)
    assert result["top_percent_share"] == pytest.approx(0.9)
    assert all(isinstance(value, float) for value in result.values())


def test_nyquist_counts_once():
    alternating = 2.0 * (-1.0) ** np.arange(N)
    result = harmonic_profile(np.vstack([mode(1) + alternating, alternating]))

    assert result["total_variance"] == pytest.approx(4.25)
    assert result["tail_variance"] == pytest.approx(4.0)
    assert result["tail_fraction"] == pytest.approx(16 / 17)
    assert result["top_cell_share"] == pytest.approx(0.5)


def test_top_percent_share_uses_ceiling_of_one_percent_of_cells():
    curves = np.tile(mode(1), (101, 1))
    curves[0] += mode(6, amplitude=2.0)
    curves[1] += mode(6)

    result = harmonic_profile(curves)

    assert result["total_variance"] == pytest.approx(53 / 101)
    assert result["tail_variance"] == pytest.approx(2.5 / 101)
    assert result["tail_fraction"] == pytest.approx(2.5 / 53)
    assert result["top_cell_share"] == pytest.approx(0.8)
    assert result["top_percent_share"] == pytest.approx(1.0)


def test_flat_curves_have_zero_variance_and_undefined_ratios():
    result = harmonic_profile(np.array([[2.5] * N, [-1.0] * N]))

    assert result == {
        "total_variance": 0.0,
        "tail_variance": 0.0,
        "tail_fraction": None,
        "top_cell_share": None,
        "top_percent_share": None,
    }
    json.dumps(result)


@pytest.mark.parametrize(
    "curves",
    [
        np.ones(N),
        np.ones((0, N)),
        np.ones((2, 62)),
        np.ones((2, 63)),
        np.ones((2, 65)),
        np.ones((2, N, 1)),
        np.array([[np.nan] * N]),
        np.array([[np.inf] * N]),
        np.array([["x"] * N]),
    ],
)
def test_invalid_curves(curves):
    with pytest.raises(ValueError, match="curves"):
        harmonic_profile(curves)

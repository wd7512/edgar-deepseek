import numpy as np
import pytest

from edgar_study.frontier.paper_ablation import seam_jumps, variants
from edgar_study.paper_models import ai_model, parameter_names

NAMES = tuple(parameter_names(ai_model))

RAW = np.array(
    [
        [7.0, -1.0, -2.0, 2.0, -5.0, 0.51, 0.005, 0.41, 20.0, 0.01, 4.0],
        [1.0, 0.2, 3.0, 1.5, 0.3, 0.5, 0.4, 0.8, 1.2, 1.8, 0.3],
    ]
)

CLIPPED = np.array(
    [
        [2 * np.pi, 0.0, 0.0, 2.0, 0.01, 0.51, 0.01, 0.41, 10.0, 0.1, np.pi],
        [1.0, 0.2, 3.0, 1.5, 0.3, 0.5, 0.4, 0.8, 1.2, 1.8, 0.3],
    ]
)

KEYS = (
    "original",
    "symmetric",
    "gaussian",
    "antipodal",
    "symmetric_gaussian",
    "symmetric_antipodal",
    "gaussian_antipodal",
    "symmetric_gaussian_antipodal",
)


def expected(symmetric=False, gaussian=False, antipodal=False):
    result = CLIPPED.copy()
    if symmetric:
        result[:, 4:6] = ((CLIPPED[:, 4] + CLIPPED[:, 5]) / 2)[:, None]
        result[:, 6:8] = ((CLIPPED[:, 6] + CLIPPED[:, 7]) / 2)[:, None]
    if gaussian:
        result[:, 8:10] = 2.0
    if antipodal:
        result[:, 10] = 0.0
    return result


def test_variants_apply_clipping_then_each_ablation():
    result = variants(RAW, NAMES)

    assert tuple(result) == KEYS
    np.testing.assert_allclose(result["original"], CLIPPED)
    np.testing.assert_allclose(result["symmetric"], expected(symmetric=True))
    np.testing.assert_allclose(result["gaussian"], expected(gaussian=True))
    np.testing.assert_allclose(result["antipodal"], expected(antipodal=True))
    np.testing.assert_allclose(result["symmetric_gaussian"], expected(symmetric=True, gaussian=True))
    np.testing.assert_allclose(result["symmetric_antipodal"], expected(symmetric=True, antipodal=True))
    np.testing.assert_allclose(result["gaussian_antipodal"], expected(gaussian=True, antipodal=True))
    np.testing.assert_allclose(
        result["symmetric_gaussian_antipodal"],
        expected(symmetric=True, gaussian=True, antipodal=True),
    )
    for left, right in ((4, 5), (6, 7)):
        np.testing.assert_allclose(
            result["symmetric"][:, left] + result["symmetric"][:, right],
            CLIPPED[:, left] + CLIPPED[:, right],
        )


def test_variant_arrays_are_independent_and_input_is_unchanged():
    raw = RAW.copy()

    result = variants(raw, NAMES)
    result["original"][0, 0] = 999.0
    result["symmetric"][1, 4] = 999.0

    np.testing.assert_array_equal(raw, RAW)
    assert result["gaussian"][0, 0] == pytest.approx(2 * np.pi)
    assert result["antipodal"][1, 4] == pytest.approx(0.3)


def test_symmetric_gaussian_antipodal_variant_is_the_expected_curve():
    params = np.array([[1.0, 0.25, 3.0, 0.0, 0.2, 0.6, 0.4, 0.9, 0.7, 1.3, 0.4]])
    variant = variants(params, NAMES)["symmetric_gaussian_antipodal"][0]
    theta = np.array([1.0, 1.2, 1.7, 2.9])

    curve = np.asarray(ai_model(theta, *variant))
    wanted = 0.25 + 3.0 * np.exp(-0.5 * (np.abs(theta - 1.0) / 0.4) ** 2)

    np.testing.assert_allclose(curve, wanted, atol=1e-6)


@pytest.mark.parametrize(
    "params",
    [
        np.ones(11),
        np.ones((2, 10)),
        np.ones((0, 11)),
        np.full((1, 11), np.nan),
        np.full((1, 11), np.inf),
        [["x"] * 11],
    ],
)
def test_invalid_params_raise(params):
    with pytest.raises(ValueError):
        variants(params, NAMES)
    with pytest.raises(ValueError):
        seam_jumps(params, NAMES)


@pytest.mark.parametrize(
    "names",
    [
        NAMES[::-1],
        NAMES[:10] + ("exponent_2",),
        NAMES[:10],
        NAMES + ("extra",),
        "theta_pref",
        None,
    ],
)
def test_invalid_names_raise(names):
    with pytest.raises(ValueError):
        variants(CLIPPED, names)
    with pytest.raises(ValueError):
        seam_jumps(CLIPPED, names)


def test_seam_jumps_are_the_analytical_peak_limits_at_pi():
    params = np.array(
        [
            [0.7, 9.0, 3.0, 2.0, 1.0, 2.0, 0.5, 0.5, 2.0, 1.0, 0.9],
            [0.0, 0.0, -1.0, 4.0, 1.0, 1.0, 0.0, 2.0, 1.0, 0.01, 0.0],
        ]
    )

    jumps = seam_jumps(params, NAMES)

    first = abs(3.0 * np.exp(-0.5 * np.pi**2) - 3.0 * np.exp(-0.5 * (np.pi / 2) ** 2))
    second = abs(4.0 * np.exp(-0.5 * (np.pi / 0.01) ** 0.1) - 4.0 * np.exp(-0.5 * (np.pi / 2) ** 0.1))
    np.testing.assert_allclose(jumps, [[first, 0.0], [0.0, second]])


def test_seam_jump_matches_ai_model_limits_and_vanishes_when_symmetric():
    params = np.array([[0.7, 0.2, 3.0, 0.0, 1.0, 2.0, 0.5, 0.5, 2.0, 1.0, 0.0]])
    centre, eps = 0.7, 1e-5
    near = np.asarray(ai_model(np.array([centre + np.pi - eps, centre + np.pi + eps]), *params[0]))

    np.testing.assert_allclose(seam_jumps(params, NAMES)[0, 0], abs(near[0] - near[1]), atol=1e-4)
    np.testing.assert_allclose(seam_jumps(variants(params, NAMES)["symmetric"], NAMES), 0.0)

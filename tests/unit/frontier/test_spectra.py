import json
import math

import numpy as np
import pytest

from edgar_study.frontier.spectra import compare_spectra


def test_scaled_power_law_has_zero_rms_and_power_law_shift_has_analytic_rms():
    ranks = np.arange(1, 5, dtype=float)
    data = ranks**-2
    result = compare_spectra(
        data,
        {"scaled": 7.5 * data, "cubic": ranks**-3},
        minimum_coverage=0.75,
    )

    assert result["n_ranks"] == 4
    assert result["retained_ranks"] == [1, 2, 3, 4]
    assert result["missing_ranks"] == []
    assert result["coverage"] == pytest.approx(1.0)
    assert result["minimum_coverage"] == pytest.approx(0.75)
    assert result["sufficient_coverage"] is True
    assert result["rms_log_difference"]["scaled"] == pytest.approx(0.0, abs=1e-12)

    sum2 = 205 / 144
    sum3 = 2035 / 1728
    expected = math.sqrt(np.mean([(math.log(sum2 / sum3) - math.log(rank)) ** 2 for rank in ranks]))
    assert result["rms_log_difference"]["cubic"] == pytest.approx(expected)
    assert result["trace_normalized"]["data"] == pytest.approx(list(data / sum2))
    assert result["trace_normalized"]["scaled"] == pytest.approx(list(data / sum2))
    json.dumps(result)


def test_common_mask_uses_only_ranks_positive_in_data_and_every_model():
    result = compare_spectra(
        [8.0, 4.0, 2.0, 1.0],
        {"first": [4.0, 0.0, 2.0, 1.0], "second": [2.0, 4.0, -3.0, 1.0]},
        minimum_coverage=0.5,
        ranks=[11, 12, 13, 14],
    )

    assert result["retained_ranks"] == [11, 14]
    assert result["missing_ranks"] == [
        {"rank": 12, "reasons": {"first": "nonpositive"}},
        {"rank": 13, "reasons": {"second": "nonpositive"}},
    ]
    assert result["coverage"] == pytest.approx(0.5)
    assert result["sufficient_coverage"] is True
    assert list(result["rms_log_difference"]) == ["first", "second"]
    assert result["trace_normalized"]["data"] == pytest.approx([8 / 9, 1 / 9])
    assert result["trace_normalized"]["first"] == pytest.approx([4 / 5, 1 / 5])
    assert result["trace_normalized"]["second"] == pytest.approx([2 / 3, 1 / 3])
    assert result["rms_log_difference"]["first"] == pytest.approx(
        math.sqrt((math.log(0.9) ** 2 + math.log(1.8) ** 2) / 2)
    )
    assert result["rms_log_difference"]["second"] == pytest.approx(
        math.sqrt((math.log(0.75) ** 2 + math.log(3.0) ** 2) / 2)
    )


def test_nonfinite_and_multiple_reasons_at_one_rank_are_reported_exactly():
    result = compare_spectra(
        [4.0, np.nan, 0.0, 2.0, 1.0],
        {
            "first": [2.0, 1.0, np.inf, 2.0, 1.0],
            "second": [1.0, 1.0, 1.0, -1.0, 1.0],
        },
        minimum_coverage=0.4,
    )

    assert result["retained_ranks"] == [1, 5]
    assert result["missing_ranks"] == [
        {"rank": 2, "reasons": {"data": "nonfinite"}},
        {"rank": 3, "reasons": {"data": "nonpositive", "first": "nonfinite"}},
        {"rank": 4, "reasons": {"second": "nonpositive"}},
    ]
    assert result["coverage"] == pytest.approx(0.4)
    assert result["sufficient_coverage"] is True
    assert result["rms_log_difference"]["second"] == pytest.approx(
        math.sqrt((math.log(0.5 / 0.8) ** 2 + math.log(0.5 / 0.2) ** 2) / 2)
    )


def test_coverage_below_the_supplied_minimum_is_flagged_without_hiding_the_distance():
    result = compare_spectra(
        [8.0, 4.0, 2.0, 1.0],
        {"model": [4.0, 0.0, 2.0, 1.0]},
        minimum_coverage=0.8,
    )

    assert result["retained_ranks"] == [1, 3, 4]
    assert result["coverage"] == pytest.approx(0.75)
    assert result["sufficient_coverage"] is False
    assert result["rms_log_difference"]["model"] == pytest.approx(
        math.sqrt(
            (
                math.log((4 / 7) / (8 / 11)) ** 2
                + math.log((2 / 7) / (2 / 11)) ** 2
                + math.log((1 / 7) / (1 / 11)) ** 2
            )
            / 3
        )
    )


def test_no_common_positive_rank_gives_no_distance_and_is_insufficient():
    result = compare_spectra(
        [0.0, -1.0],
        {"model": [1.0, np.nan]},
        minimum_coverage=0.1,
    )

    assert result["retained_ranks"] == []
    assert result["missing_ranks"] == [
        {"rank": 1, "reasons": {"data": "nonpositive"}},
        {"rank": 2, "reasons": {"data": "nonpositive", "model": "nonfinite"}},
    ]
    assert result["coverage"] == 0.0
    assert result["sufficient_coverage"] is False
    assert result["rms_log_difference"] == {"model": None}
    assert result["trace_normalized"] == {"data": [], "model": []}
    json.dumps(result)


def test_inputs_are_not_mutated():
    data = np.array([8.0, 4.0, 2.0])
    model = np.array([4.0, 2.0, 1.0])
    compare_spectra(data, {"model": model}, minimum_coverage=1.0)
    assert list(data) == [8.0, 4.0, 2.0]
    assert list(model) == [4.0, 2.0, 1.0]


@pytest.mark.parametrize("coverage", [0.0, -0.1, 1.01, np.nan, np.inf, True, "0.5"])
def test_minimum_coverage_must_be_explicitly_supplied_in_the_unit_interval(coverage):
    with pytest.raises(ValueError, match="minimum_coverage"):
        compare_spectra([1.0, 2.0], {"model": [1.0, 2.0]}, minimum_coverage=coverage)


def test_minimum_coverage_has_no_default():
    with pytest.raises(TypeError, match="minimum_coverage"):
        compare_spectra([1.0, 2.0], {"model": [1.0, 2.0]})


@pytest.mark.parametrize(
    ("data", "models", "match"),
    [
        ([1.0, 2.0], {"model": [1.0]}, "same length"),
        ([], {"model": []}, "nonempty"),
        ([[1.0, 2.0]], {"model": [[1.0, 2.0]]}, "one-dimensional"),
        ([1.0], {}, "at least one model"),
        ([1.0], {"data": [1.0]}, "reserved"),
        ([1.0], {"model": ["x"]}, "numeric"),
    ],
)
def test_matched_spectra_are_required(data, models, match):
    with pytest.raises(ValueError, match=match):
        compare_spectra(data, models, minimum_coverage=0.5)


@pytest.mark.parametrize(
    "ranks",
    [[1], [0, 1], [1, 1], [2, 1], [1.5, 2.0], [1, "2"]],
)
def test_supplied_ranks_must_be_positive_and_strictly_increasing(ranks):
    with pytest.raises(ValueError, match="ranks"):
        compare_spectra([1.0, 2.0], {"model": [1.0, 2.0]}, minimum_coverage=0.5, ranks=ranks)

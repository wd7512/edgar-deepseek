import json

import numpy as np
import pytest

from edgar_study.frontier.contrasts import summarize


def _model(cells, *, parameters=5, training_mse=0.25, kind="candidate"):
    cells = [float(cell) for cell in cells]
    return {
        "kind": kind,
        "parameters": parameters,
        "mse": sum(cells) / len(cells),
        "training_mse": training_mse,
        "cell_mse": cells,
        "cell_training_mse": [training_mse] * len(cells),
    }


def _models():
    return {
        "double_gaussian": _model([2, 4, 6, 8], parameters=5, training_mse=1.0, kind="control"),
        "paper_equation": _model([3, 5, 7, 10], parameters=11, training_mse=2.0, kind="control"),
        "candidate": _model([1, 3, 5, 9], parameters=6, training_mse=0.5),
    }


def _expected_ci(diff, draws, seed):
    diff = np.asarray(diff, dtype=float)
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(diff), size=(draws, len(diff)))
    return np.percentile(diff[indices].mean(axis=1), [2.5, 97.5]).tolist()


def test_summarize_reports_scalars_n_and_paired_deltas_against_both_controls():
    result = summarize(_models(), draws=2000, seed=7)
    candidate = result["candidate"]
    assert candidate["mse"] == pytest.approx(4.5)
    assert candidate["training_mse"] == pytest.approx(0.5)
    assert candidate["parameters"] == 6
    assert candidate["n"] == 4
    assert list(candidate["versus"]) == ["double_gaussian", "paper_equation"]
    assert candidate["versus"]["double_gaussian"]["delta_mse"] == pytest.approx(-0.5)
    assert candidate["versus"]["paper_equation"]["delta_mse"] == pytest.approx(-1.75)
    assert result["double_gaussian"]["mse"] == pytest.approx(5.0)
    assert result["double_gaussian"]["training_mse"] == pytest.approx(1.0)
    assert result["double_gaussian"]["parameters"] == 5
    assert result["double_gaussian"]["n"] == 4
    assert result["paper_equation"]["parameters"] == 11
    json.dumps(result)


def test_a_constant_paired_difference_has_a_degenerate_interval_despite_variable_cells():
    models = _models()
    models["paper_equation"] = _model([3, 5, 7, 9], parameters=11, training_mse=2.0, kind="control")
    models["candidate"] = _model([1, 3, 5, 7], parameters=6, training_mse=0.5)
    result = summarize(models, draws=2000, seed=7)
    assert result["candidate"]["versus"]["double_gaussian"] == {
        "delta_mse": pytest.approx(-1.0),
        "ci95": [-1.0, -1.0],
    }
    assert result["candidate"]["versus"]["paper_equation"]["ci95"] == [-2.0, -2.0]
    assert result["double_gaussian"]["versus"]["paper_equation"]["ci95"] == [-1.0, -1.0]


def test_the_interval_is_the_percentile_paired_bootstrap_with_the_given_seed_in_chunks():
    result = summarize(_models(), draws=2500, seed=123)
    versus = result["candidate"]["versus"]["double_gaussian"]
    assert versus["ci95"] == pytest.approx(_expected_ci([-1, -1, -1, 1], draws=2500, seed=123))
    other = result["candidate"]["versus"]["paper_equation"]
    assert other["ci95"] == pytest.approx(_expected_ci([-2, -2, -2, -1], draws=2500, seed=123))
    assert summarize(_models(), draws=2500, seed=123) == result


def test_all_contrasts_share_the_same_index_draws_and_controls_compare_with_each_other_but_not_themselves():
    result = summarize(_models(), draws=2500, seed=99)
    double = result["double_gaussian"]["versus"]
    paper = result["paper_equation"]["versus"]
    assert list(double) == ["paper_equation"]
    assert list(paper) == ["double_gaussian"]
    assert double["paper_equation"]["delta_mse"] == pytest.approx(-1.25)
    assert paper["double_gaussian"]["delta_mse"] == pytest.approx(1.25)
    assert double["paper_equation"]["ci95"] == pytest.approx(_expected_ci([-1, -1, -1, -2], 2500, 99))
    assert paper["double_gaussian"]["ci95"] == pytest.approx(_expected_ci([1, 1, 1, 2], 2500, 99))
    assert paper["double_gaussian"]["ci95"][0] == pytest.approx(-double["paper_equation"]["ci95"][1])
    assert paper["double_gaussian"]["ci95"][1] == pytest.approx(-double["paper_equation"]["ci95"][0])


def test_a_failed_candidate_is_reported_as_an_error_without_blocking_the_controls():
    models = _models()
    models["candidate"] = {"error": "fit failed"}
    result = summarize(models, draws=100, seed=0)
    assert result["candidate"] == {"error": "fit failed"}
    assert result["double_gaussian"]["versus"]["paper_equation"]["delta_mse"] == pytest.approx(-1.25)


@pytest.mark.parametrize("missing", ["double_gaussian", "paper_equation"])
def test_both_controls_are_required(missing):
    models = _models()
    del models[missing]
    with pytest.raises(ValueError, match=missing):
        summarize(models, draws=100, seed=0)


def test_a_failed_control_raises_instead_of_yielding_a_misleading_comparison():
    models = _models()
    models["paper_equation"] = {"error": "paper fit failed"}
    with pytest.raises(ValueError, match="paper_equation"):
        summarize(models, draws=100, seed=0)


def test_a_candidate_with_an_incompatible_cell_count_is_an_error_not_a_comparison():
    models = _models()
    models["candidate"] = _model([1, 3, 5], parameters=6, training_mse=0.5)
    result = summarize(models, draws=100, seed=0)
    assert "error" in result["candidate"]
    assert "versus" not in result["candidate"]
    assert "paper_equation" in result["double_gaussian"]["versus"]


def test_controls_with_incompatible_cell_counts_raise():
    models = _models()
    models["paper_equation"] = _model([3, 5, 7], parameters=11, training_mse=2.0, kind="control")
    with pytest.raises(ValueError, match="cell"):
        summarize(models, draws=100, seed=0)


@pytest.mark.parametrize("mutate", ["nan_cell", "inf_cell", "nan_mse", "missing_cell_training_length"])
def test_nonfinite_or_malformed_candidate_inputs_are_errors_not_comparisons(mutate):
    models = _models()
    if mutate == "nan_cell":
        models["candidate"]["cell_mse"][1] = float("nan")
    elif mutate == "inf_cell":
        models["candidate"]["cell_mse"][1] = float("inf")
    elif mutate == "nan_mse":
        models["candidate"]["mse"] = float("nan")
    else:
        models["candidate"]["cell_training_mse"] = [0.5]
    result = summarize(models, draws=100, seed=0)
    assert "error" in result["candidate"]
    assert "versus" not in result["candidate"]


@pytest.mark.parametrize("mutate", ["nan_cell", "nan_mse"])
def test_nonfinite_control_inputs_raise(mutate):
    models = _models()
    if mutate == "nan_cell":
        models["double_gaussian"]["cell_mse"][0] = float("nan")
    else:
        models["double_gaussian"]["mse"] = float("nan")
    with pytest.raises(ValueError, match="double_gaussian"):
        summarize(models, draws=100, seed=0)


def test_nonpositive_draws_are_refused():
    with pytest.raises(ValueError, match="draws"):
        summarize(_models(), draws=0, seed=0)

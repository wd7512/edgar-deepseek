import copy
import hashlib
import json

import numpy as np
import pytest

from edgar_study.frontier.pilot_report import render


def _model(cells, *, parameters, training_mse, kind="candidate"):
    cells = [float(cell) for cell in cells]
    return {
        "kind": kind,
        "parameters": parameters,
        "mse": sum(cells) / len(cells),
        "training_mse": training_mse,
        "cell_mse": cells,
        "cell_training_mse": [training_mse] * len(cells),
    }


def _protocol(cell_ids):
    return {
        "protocol": "native",
        "fitter": "lm-bounded",
        "starts": 10,
        "max_iter": 200,
        "seed": 0,
        "cohort": "exploration",
        "dataset_protocol": "strict-holdout-v1",
        "dataset_sha256": "dataset-sha-abc",
        "git_sha": "git-sha-xyz",
        "snapshot": "results/discovery/legacy-167d0e0",
        "cells": len(cell_ids),
        "cell_ids": list(cell_ids),
    }


def _entry(complexity):
    return {
        "source_record_id": "record-sentinel",
        "equation": "sentinel-equation-9911",
        "initial": {"secret_parameter": 98765.4321},
        "complexity": complexity,
        "legacy_refit_mse": 9.99,
    }


def _summaries(cell_ids=(101, 202, 303, 404)):
    shortlist = {
        "manual-8": _entry(3.25),
        "manual-46": _entry(42.5),
    }
    primary_models = {
        "double_gaussian": _model([2, 4, 6, 8], parameters=5, training_mse=1.0, kind="control"),
        "paper_equation": _model([3, 5, 7, 10], parameters=11, training_mse=2.0, kind="control"),
        "manual-8": _model([1, 3, 5, 9], parameters=2, training_mse=0.5),
        "manual-46": _model([2, 4, 6, 8], parameters=4, training_mse=0.75),
    }
    repeat_models = {
        name: copy.deepcopy(primary_models[name])
        for name in ("double_gaussian", "paper_equation", "manual-46")
    }
    protocol = _protocol(cell_ids)
    primary = {
        "models": primary_models,
        "protocol": copy.deepcopy(protocol),
        "shortlist": copy.deepcopy(shortlist),
    }
    repeat = {
        "models": repeat_models,
        "protocol": copy.deepcopy(protocol),
        "shortlist": {"manual-46": copy.deepcopy(shortlist["manual-46"])},
    }
    return primary, repeat


def _expected_ci(diff, draws=10000, seed=0):
    diff = np.asarray(diff, dtype=float)
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(diff), size=(draws, len(diff)))
    return np.percentile(diff[indices].mean(axis=1), [2.5, 97.5]).tolist()


def _row(output, name):
    return next(line for line in output.splitlines() if line.startswith(f"| {name} |"))


def _repeat_row(output, name):
    rows = [line for line in output.splitlines() if line.startswith(f"| {name} |")]
    return rows[-1]


def test_render_reports_table_protocol_and_a_repeat_pass():
    primary, repeat = _summaries()

    output = render(primary, repeat)

    assert output.startswith("# ")
    assert "pilot" in output.lower()
    for name in ("double_gaussian", "paper_equation", "manual-8", "manual-46"):
        assert name in output

    double_row = _row(output, "double_gaussian")
    assert "| 5 |" in double_row
    assert "| 11 |" in _row(output, "paper_equation")
    manual_row = _row(output, "manual-8")
    assert "| 2 |" in manual_row
    assert "3.250" in manual_row
    assert "42.500" in _row(output, "manual-46")
    assert "0.500000" in manual_row
    assert "4.500000" in manual_row
    assert "-0.500000" in manual_row
    assert "-1.750000" in manual_row
    low, high = _expected_ci([-1, -1, -1, 1])
    assert f"[{low:+.6f}, {high:+.6f}]" in manual_row
    assert "-1.250000" in double_row

    expected_digest = hashlib.sha256(
        json.dumps([101, 202, 303, 404], separators=(",", ":")).encode()
    ).hexdigest()
    assert "dataset-sha-abc" in output
    assert "git-sha-xyz" in output
    assert "results/discovery/legacy-167d0e0" in output
    assert expected_digest in output
    assert "[101, 202, 303, 404]" not in output
    assert "101, 202" not in output
    assert "sentinel-equation-9911" not in output
    assert "98765.4321" not in output
    assert "record-sentinel" not in output

    assert "DEC-G8" in output
    assert "1e-5" in output
    assert "DEC-G8 verdict: PASS" in output
    assert "BLOCK" not in output
    assert _row(output, "manual-46").count("0.000000") >= 1
    assert "exploration-only" in output
    assert "descriptive" in output
    assert "selection-biased" in output
    assert "PROTOCOL.md#d3-a-frozen-shortlist-pilot" in output
    assert "Repeat held-out MSE is the repeat's mean held MSE" not in output


def test_render_blocks_when_a_repeat_difference_exceeds_the_tolerance():
    primary, repeat = _summaries()
    repeat["models"]["double_gaussian"]["mse"] += 2e-5
    repeat["models"]["double_gaussian"]["cell_mse"] = [
        cell + 2e-5 for cell in repeat["models"]["double_gaussian"]["cell_mse"]
    ]

    output = render(primary, repeat)

    assert "DEC-G8 verdict: BLOCK" in output
    assert "0.000020" in output
    assert "double_gaussian" in output


def test_render_shows_a_failed_candidate_and_blocks_on_incomplete_coverage():
    primary, repeat = _summaries()
    primary["models"]["manual-8"] = {
        "kind": "candidate",
        "parameters": 2,
        "error": "synthetic fit exploded | badly",
    }

    output = render(primary, repeat)

    assert "synthetic fit exploded" in _row(output, "manual-8")
    assert "DEC-G8 verdict: BLOCK" in output
    assert "incomplete coverage" in output.lower()


def test_render_blocks_when_paired_coverage_is_shorter_than_the_protocol_cells():
    primary, repeat = _summaries(cell_ids=(101, 202, 303, 404))
    for summary in (primary, repeat):
        for model in summary["models"].values():
            model["cell_mse"] = model["cell_mse"][:3]
            model["mse"] = sum(model["cell_mse"]) / len(model["cell_mse"])
            model["cell_training_mse"] = model["cell_training_mse"][:3]

    output = render(primary, repeat)

    assert "DEC-G8 verdict: BLOCK" in output
    assert "incomplete coverage" in output.lower()


def test_render_blocks_and_reports_a_failed_repeat_model():
    primary, repeat = _summaries()
    repeat["models"]["manual-46"] = {
        "kind": "candidate",
        "parameters": 4,
        "error": "repeat fit exploded",
    }

    output = render(primary, repeat)

    assert "repeat fit exploded" in output
    assert "DEC-G8 verdict: BLOCK" in output
    assert "incomplete coverage" in output.lower()


def test_render_blocks_when_repeat_cell_mse_is_missing():
    primary, repeat = _summaries()
    del repeat["models"]["manual-46"]["cell_mse"]

    output = render(primary, repeat)

    assert "DEC-G8 verdict: BLOCK" in output
    assert "manual-46" in output
    assert "cell_mse" in output
    assert "| BLOCK |" in _repeat_row(output, "manual-46")


@pytest.mark.parametrize("bad_cell", [float("nan"), float("inf"), float("-inf"), "bad"])
def test_render_blocks_when_repeat_cells_are_nonfinite(bad_cell):
    primary, repeat = _summaries()
    repeat["models"]["paper_equation"]["cell_mse"][1] = bad_cell

    output = render(primary, repeat)

    assert "DEC-G8 verdict: BLOCK" in output
    assert "nonfinite" in output.lower()
    assert "| BLOCK |" in _repeat_row(output, "paper_equation")


def test_render_rejects_duplicate_protocol_cell_ids():
    primary, repeat = _summaries(cell_ids=(101, 101, 303, 404))

    with pytest.raises(ValueError, match="cell_ids.*duplicat|duplicat.*cell_ids"):
        render(primary, repeat)


def test_render_rejects_a_protocol_cells_count_conflicting_with_cell_ids():
    primary, repeat = _summaries()
    for summary in (primary, repeat):
        summary["protocol"]["cells"] = 3

    with pytest.raises(ValueError, match="cells"):
        render(primary, repeat)


@pytest.mark.parametrize("mutate", ["cell_order", "different_seed"])
def test_render_rejects_a_repeat_under_a_different_protocol(mutate):
    primary, repeat = _summaries()
    if mutate == "cell_order":
        repeat["protocol"]["cell_ids"] = list(reversed(repeat["protocol"]["cell_ids"]))
    else:
        repeat["protocol"]["seed"] = 1

    with pytest.raises(ValueError, match="protocol"):
        render(primary, repeat)


def test_render_rejects_primary_models_beyond_the_controls_and_shortlist():
    primary, repeat = _summaries()
    primary["models"]["unexpected"] = _model([1, 1, 1, 1], parameters=1, training_mse=0.1)

    with pytest.raises(ValueError, match="unexpected"):
        render(primary, repeat)


def test_render_rejects_a_shortlist_entry_without_a_primary_model():
    primary, repeat = _summaries()
    del primary["models"]["manual-8"]

    with pytest.raises(ValueError, match="manual-8"):
        render(primary, repeat)


def test_render_rejects_repeat_models_beyond_controls_and_manual_46():
    primary, repeat = _summaries()
    repeat["models"]["manual-8"] = copy.deepcopy(primary["models"]["manual-8"])

    with pytest.raises(ValueError, match="manual-8"):
        render(primary, repeat)


def test_render_rejects_a_repeat_shortlist_beyond_manual_46():
    primary, repeat = _summaries()
    repeat["shortlist"]["manual-8"] = copy.deepcopy(primary["shortlist"]["manual-8"])

    with pytest.raises(ValueError, match="manual-8"):
        render(primary, repeat)


def test_render_rejects_a_changed_manual_46_shortlist_entry():
    primary, repeat = _summaries()
    repeat["shortlist"]["manual-46"]["complexity"] = 43.5

    with pytest.raises(ValueError, match="manual-46"):
        render(primary, repeat)


def test_render_rejects_a_primary_shortlist_without_manual_46():
    primary, repeat = _summaries()
    primary["shortlist"] = {"manual-8": primary["shortlist"]["manual-8"]}
    del primary["models"]["manual-46"]

    with pytest.raises(ValueError, match="manual-46"):
        render(primary, repeat)

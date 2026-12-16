import copy
import re

import numpy as np
import pytest

from edgar_study.frontier.flank_report import render

CELL_IDS = [101, 202, 303, 404]
RANKS = np.arange(11, 50, dtype=float)
MODELS = (
    "double_gaussian",
    "paper_equation",
    "manual-46",
    "split-9",
    "chord-6",
    "skew-7",
    "chord-p7",
    "skew-p8",
    "chord-po8",
    "skew-po9",
)
PAIRS = (
    ("skew-7", "chord-6"),
    ("skew-p8", "chord-p7"),
    ("skew-po9", "chord-po8"),
    ("skew-p8", "skew-7"),
    ("skew-po9", "skew-p8"),
    ("chord-6", "manual-46"),
    ("skew-7", "manual-46"),
    ("chord-p7", "manual-46"),
    ("skew-p8", "manual-46"),
    ("chord-po8", "manual-46"),
    ("skew-po9", "manual-46"),
)
CELLS = {
    "double_gaussian": [9.0, 9.0, 9.0, 9.0],
    "paper_equation": [8.0, 8.0, 8.0, 8.0],
    "manual-46": [5.0, 5.0, 5.0, 5.0],
    "split-9": [4.0, 4.0, 4.0, 4.0],
    "chord-6": [4.0, 3.0, 4.0, 3.0],
    "skew-7": [3.0, 3.0, 3.0, 3.0],
    "chord-p7": [3.0, 2.0, 3.0, 2.0],
    "skew-p8": [2.0, 2.0, 2.0, 2.0],
    "chord-po8": [2.0, 1.0, 2.0, 1.0],
    "skew-po9": [1.0, 0.0, 1.0, 0.0],
}
EXPONENTS = {
    "double_gaussian": (2, 2, 2),
    "paper_equation": (2, 2, 2),
    "manual-46": (2, 2, 2),
    "split-9": (2, 2, 2),
    "chord-6": (3, 2, 3),
    "skew-7": (2, 3, 3),
    "chord-p7": (3, 2, 3),
    "skew-p8": (2, 3, 2),
    "chord-po8": (3, 2, 2),
    "skew-po9": (2, 3, 2),
}


def _protocol(cell_ids=CELL_IDS, *, cells=None):
    return {
        "protocol": "native",
        "dataset_protocol": "strict-holdout-v1",
        "cohort": "exploration",
        "dataset_sha256": "synthetic-digest",
        "git_sha": "synthetic-git",
        "seed": 0,
        "cells": len(cell_ids) if cells is None else cells,
        "cell_ids": list(cell_ids),
    }


def _panel():
    models = {}
    for name in MODELS:
        cells = list(CELLS[name])
        models[name] = {
            "kind": "control" if name in ("double_gaussian", "paper_equation") else "candidate",
            "parameters": 5,
            "parameter_names": ["p0", "p1", "p2", "p3", "p4"],
            "fitted_params": [[98765.4321]],
            "mse": sum(cells) / len(cells),
            "training_mse": 1.0,
            "cell_mse": cells,
            "cell_training_mse": [1.0] * len(cells),
            "equation": "sentinel-equation-9911",
        }
    return {"models": models, "protocol": _protocol(), "shortlist": {"manual-46": {}}}


def _eigenvalues(exponent, *, scale=1.0):
    return [scale * float(rank) ** -float(exponent) for rank in range(1, 50)]


def _metrics(eigenvalues):
    return {"alpha": 1.0, "M": 1.0, "positive_count": 39, "eigenvalues": eigenvalues}


def _runs():
    runs = []
    for seed in (0, 1, 2):
        models = {}
        for name in MODELS:
            models[name] = {
                "matched": _metrics(_eigenvalues(EXPONENTS[name][seed])),
                "noiseless": _metrics(_eigenvalues(9)),
            }
        runs.append(
            {
                "seed": seed,
                "protocol": _protocol(),
                "data": _metrics(_eigenvalues(2)),
                "models": models,
            }
        )
    return runs


def _cells_of(row):
    return [cell.strip() for cell in re.split(r"(?<!\\)\|", row)[1:-1]]


def _pair_rows(output):
    rows = []
    for first, second in PAIRS:
        prefix = f"| {first} vs {second} |"
        rows.append(next(line for line in output.splitlines() if line.startswith(prefix)))
    return rows


def _expected_ci(first, second):
    diff = np.asarray(CELLS[first], dtype=float) - np.asarray(CELLS[second], dtype=float)
    rng = np.random.default_rng(0)
    means = []
    for start in range(0, 10000, 1000):
        indices = rng.integers(0, len(diff), size=(min(start + 1000, 10000) - start, len(diff)))
        means.extend(diff[indices].mean(axis=1).tolist())
    low, high = np.percentile(np.asarray(means), [2.5, 97.5])
    return float(diff.mean()), float(low), float(high)


def _expected_rms(exponent, *, omitted=()):
    keep = np.array([rank not in omitted for rank in RANKS])
    ranks = RANKS[keep]
    data = ranks**-2.0
    model = ranks ** -float(exponent)
    data = data / data.sum()
    model = model / model.sum()
    return float(np.sqrt(np.mean((np.log(model) - np.log(data)) ** 2)))


def _expected_rms_diff(first, second, seed, *, omitted=()):
    return _expected_rms(EXPONENTS[first][seed], omitted=omitted) - _expected_rms(
        EXPONENTS[second][seed], omitted=omitted
    )


def _coverage_line(output, seed):
    return next(line for line in output.splitlines() if line.startswith(f"- seed {seed} matched spectra:"))


def test_render_reports_all_pairs_with_paired_mse_wins_and_seed_rms_differences():
    panel = _panel()
    runs = _runs()
    runs = [runs[2], runs[0], runs[1]]

    output = render(panel, runs)

    assert not any(line.startswith("# ") for line in output.splitlines())
    assert output.startswith("## ")
    assert output.endswith("\n")
    assert "Cells: 4" in output
    assert "complete finite" in output
    assert "[101, 202, 303, 404]" not in output
    assert "98765.4321" not in output
    assert "sentinel-equation-9911" not in output
    assert "| split-9 vs manual-46 |" not in output
    assert "| double_gaussian vs" not in output

    rows = _pair_rows(output)
    assert len(rows) == len(PAIRS)

    for (first, second), row in zip(PAIRS, rows, strict=True):
        cells = _cells_of(row)
        diff = np.asarray(CELLS[first], dtype=float) - np.asarray(CELLS[second], dtype=float)
        delta, low, high = _expected_ci(first, second)
        wins = int(np.count_nonzero(diff < 0))
        ties = int(np.count_nonzero(diff == 0))
        expected_wins = f"{wins}/4" + (f" (ties {ties})" if ties else "")
        assert cells[0] == f"{first} vs {second}"
        assert cells[1] == f"{delta:+.6f} [{low:+.6f}, {high:+.6f}]"
        assert cells[2] == expected_wins
        expected_rms = [_expected_rms_diff(first, second, seed) for seed in (0, 1, 2)]
        assert cells[3:6] == [f"{value:+.6f}" for value in expected_rms]
        spectral_wins = sum(1 for value in expected_rms if value < 0)
        assert cells[6] == f"{spectral_wins}/3"

    first_row = _cells_of(rows[0])
    assert first_row[1].startswith("-0.500000 [")
    assert first_row[2] == "2/4 (ties 2)"
    assert first_row[6] == "1/3"
    assert _cells_of(rows[3])[1] == "-1.000000 [-1.000000, -1.000000]"
    assert _cells_of(rows[3])[6] == "1/3"
    assert _cells_of(rows[4])[6] == "0/3"

    for seed in (0, 1, 2):
        line = _coverage_line(output, seed)
        assert "retained 39/39" in line
        assert "omitted ranks: none" in line
    assert "partial warning" not in output


def test_common_mask_uses_all_panel_models_and_unavailable_models_are_not_silent():
    panel = _panel()
    runs = _runs()
    runs[1]["models"]["split-9"]["matched"]["eigenvalues"][14] = None
    runs[2]["models"]["chord-6"] = {"error": "geometry exploded | badly"}

    output = render(panel, runs)

    seed1 = _coverage_line(output, 1)
    assert "retained 38/39" in seed1
    assert "omitted ranks: 15" in seed1
    assert "partial warning" in seed1

    seed2 = _coverage_line(output, 2)
    assert "retained 39/39" in seed2
    assert "unavailable models: chord-6" in seed2
    assert r"geometry exploded \| badly" in seed2
    assert "partial warning" in seed2

    seed0 = _coverage_line(output, 0)
    assert "omitted ranks: none" in seed0
    assert "partial warning" not in seed0

    rows = _pair_rows(output)
    first_cells = _cells_of(rows[0])
    assert first_cells[3] == f"{_expected_rms_diff('skew-7', 'chord-6', 0):+.6f}"
    assert first_cells[4] == f"{_expected_rms_diff('skew-7', 'chord-6', 1, omitted={15}):+.6f}"
    assert first_cells[5] == "–"
    assert first_cells[6] == "1/2"

    chord_manual = _cells_of(rows[5])
    assert chord_manual[5] == "–"
    assert chord_manual[6] == "0/2"

    skew_manual = _cells_of(rows[6])
    assert skew_manual[5] == f"{_expected_rms_diff('skew-7', 'manual-46', 2):+.6f}"


def test_no_retained_rank_reports_zero_coverage_and_unavailable_differences():
    panel = _panel()
    runs = _runs()
    runs[0]["data"]["eigenvalues"] = [0.0] * 49

    output = render(panel, runs)

    seed0 = _coverage_line(output, 0)
    assert "retained 0/39" in seed0
    assert "partial warning" in seed0
    for rank in range(11, 50):
        assert str(rank) in seed0

    first_cells = _cells_of(_pair_rows(output)[0])
    assert first_cells[3] == "–"
    assert first_cells[6] == "0/2"


def _missing_panel_model(panel, runs):
    del panel["models"]["split-9"]


def _extra_panel_model(panel, runs):
    panel["models"]["extra"] = copy.deepcopy(panel["models"]["split-9"])


def _panel_error(panel, runs):
    panel["models"]["skew-7"] = {"kind": "candidate", "parameters": 7, "error": "fit exploded"}


def _short_cells(panel, runs):
    panel["models"]["skew-7"]["cell_mse"].pop()


def _nonfinite_cells(panel, runs):
    panel["models"]["chord-6"]["cell_mse"][1] = float("inf")


def _missing_cells(panel, runs):
    del panel["models"]["chord-p7"]["cell_mse"]


def _cells_conflict(panel, runs):
    panel["protocol"]["cells"] = 3


def _duplicate_cells(panel, runs):
    panel["protocol"]["cell_ids"] = [101, 101, 303, 404]
    for run in runs:
        run["protocol"]["cell_ids"] = [101, 101, 303, 404]


def _drop_run(panel, runs):
    runs.pop()


def _wrong_seed(panel, runs):
    runs[2]["seed"] = 3


def _duplicate_seed(panel, runs):
    runs[2]["seed"] = 1


def _boolean_seed(panel, runs):
    runs[0]["seed"] = True


def _run_cell_order(panel, runs):
    runs[1]["protocol"] = copy.deepcopy(runs[1]["protocol"])
    runs[1]["protocol"]["cell_ids"] = list(reversed(runs[1]["protocol"]["cell_ids"]))


def _run_protocol_value(panel, runs):
    runs[0]["protocol"] = copy.deepcopy(runs[0]["protocol"])
    runs[0]["protocol"]["dataset_sha256"] = "other-digest"


def _run_models_missing(panel, runs):
    del runs[2]["models"]["manual-46"]


def _run_models_reordered(panel, runs):
    models = runs[0]["models"]
    reordered = {}
    for name in MODELS:
        if name == "skew-7":
            reordered["chord-6"] = models["chord-6"]
        elif name == "chord-6":
            continue
        else:
            reordered[name] = models[name]
    runs[0]["models"] = reordered


def _short_eigenvalues(panel, runs):
    runs[0]["data"]["eigenvalues"] = runs[0]["data"]["eigenvalues"][:48]


def _bad_eigenvalue(panel, runs):
    runs[0]["models"]["manual-46"]["matched"]["eigenvalues"][0] = "bad"


def _missing_matched(panel, runs):
    del runs[0]["models"]["manual-46"]["matched"]


def _missing_data(panel, runs):
    del runs[1]["data"]


@pytest.mark.parametrize(
    ("mutate", "match"),
    [
        (_missing_panel_model, "split-9|models"),
        (_extra_panel_model, "extra|models"),
        (_panel_error, "skew-7.*(coverage|error|finite)|coverage.*skew-7"),
        (_short_cells, "skew-7.*cell|cell.*skew-7"),
        (_nonfinite_cells, "chord-6.*(cell|finite)|finite.*chord-6"),
        (_missing_cells, "chord-p7.*cell|cell.*chord-p7"),
        (_cells_conflict, "cells"),
        (_duplicate_cells, "cell_ids.*duplicat|duplicat.*cell_ids"),
        (_drop_run, "runs"),
        (_wrong_seed, "seed"),
        (_duplicate_seed, "seed"),
        (_boolean_seed, "seed"),
        (_run_cell_order, "protocol.*cell_ids|cell_ids.*protocol"),
        (_run_protocol_value, "protocol"),
        (_run_models_missing, "model names"),
        (_run_models_reordered, "model names"),
        (_short_eigenvalues, "eigenvalues"),
        (_bad_eigenvalue, "eigenvalues"),
        (_missing_matched, "matched"),
        (_missing_data, "data"),
    ],
)
def test_render_rejects_incomplete_or_inconsistent_inputs(mutate, match):
    panel = _panel()
    runs = _runs()
    mutate(panel, runs)

    with pytest.raises(ValueError, match=match):
        render(panel, runs)


def test_flank_report_rejects_missing_top_level_inputs():
    panel = _panel()
    runs = _runs()

    with pytest.raises(ValueError, match="panel"):
        render(None, runs)
    with pytest.raises(ValueError, match="runs"):
        render(panel, None)

    broken = copy.deepcopy(panel)
    del broken["protocol"]
    with pytest.raises(ValueError, match="protocol"):
        render(broken, runs)

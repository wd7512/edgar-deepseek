import copy
import re

import numpy as np
import pytest

from edgar_study.frontier.geometry_report import render

CELL_IDS = [101, 202, 303, 404]
RANKS = np.arange(11, 50, dtype=float)


def _model(cells, *, parameters, training_mse, kind="candidate"):
    cells = [float(cell) for cell in cells]
    return {
        "kind": kind,
        "parameters": parameters,
        "parameter_names": [f"p{i}" for i in range(parameters)],
        "fitted_params": [[98765.4321]],
        "mse": sum(cells) / len(cells),
        "training_mse": training_mse,
        "cell_mse": cells,
        "cell_training_mse": [training_mse] * len(cells),
        "equation": "sentinel-equation-9911",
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


def _summary():
    models = {
        "double_gaussian": _model([2, 4, 6, 8], parameters=5, training_mse=1.0, kind="control"),
        "paper_equation": _model([3, 5, 7, 10], parameters=11, training_mse=2.0, kind="control"),
        "manual-8": _model([1, 3, 5, 7], parameters=2, training_mse=0.5),
        "manual-9": _model([1, 3, 5, 9], parameters=4, training_mse=0.75),
    }
    return {
        "models": models,
        "protocol": _protocol(),
        "shortlist": {"manual-8": {"equation": "sentinel-equation-9911", "complexity": 42.5}},
    }


def _power(checked, negative, zero, fractional, unsupported):
    return {
        "checked_terms": checked,
        "negative_exponent_cells": negative,
        "zero_exponent_cells": zero,
        "fractional_cusp_cells": fractional,
        "unsupported_powers": unsupported,
    }


def _audit_entry(
    *,
    width,
    asymmetry,
    tied,
    undefined,
    nonfinite,
    flat,
    band,
    jump,
    endpoint,
    harmonic_1,
    harmonic_2,
    peak_opposite,
    power,
):
    return {
        "n": 4,
        "nonfinite": nonfinite,
        "flat": flat,
        "band_violation_count": band,
        "max_endpoint_mismatch": endpoint,
        "max_largest_jump": jump,
        "median_harmonic_1": harmonic_1,
        "median_harmonic_2": harmonic_2,
        "median_peak_minus_opposite": peak_opposite,
        "median_width_degrees": width,
        "median_abs_asymmetry": asymmetry,
        "tied_peak_count": tied,
        "undefined_width_count": undefined,
        "power_audit": power,
    }


def _audit():
    return {
        "double_gaussian": _audit_entry(
            width=100.0,
            asymmetry=0.25,
            tied=0,
            undefined=0,
            nonfinite=0,
            flat=0,
            band=1,
            jump=0.125,
            endpoint=0.001,
            harmonic_1=0.5,
            harmonic_2=0.25,
            peak_opposite=2.0,
            power=_power(1, 0, 0, 0, 0),
        ),
        "paper_equation": _audit_entry(
            width=110.5,
            asymmetry=0.375,
            tied=1,
            undefined=1,
            nonfinite=1,
            flat=0,
            band=2,
            jump=0.25,
            endpoint=0.002,
            harmonic_1=0.625,
            harmonic_2=0.375,
            peak_opposite=1.5,
            power=None,
        ),
        "manual-8": _audit_entry(
            width=90.25,
            asymmetry=0.125,
            tied=2,
            undefined=3,
            nonfinite=0,
            flat=1,
            band=2,
            jump=0.375,
            endpoint=0.003,
            harmonic_1=0.75,
            harmonic_2=0.125,
            peak_opposite=1.25,
            power=_power(2, 3, 1, 4, 5),
        ),
        "manual-9": _audit_entry(
            width=80.0,
            asymmetry=0.0,
            tied=0,
            undefined=4,
            nonfinite=2,
            flat=1,
            band=3,
            jump=0.5,
            endpoint=0.004,
            harmonic_1=0.875,
            harmonic_2=0.0,
            peak_opposite=0.75,
            power=_power(0, 0, 0, 0, 0),
        ),
    }


def _eigenvalues(exponent, *, scale=1.0):
    return [scale * float(rank) ** -float(exponent) for rank in range(1, 50)]


def _metrics(eigenvalues, alpha, width_m, positive_count):
    return {
        "alpha": alpha,
        "M": width_m,
        "positive_count": positive_count,
        "eigenvalues": eigenvalues,
    }


def _runs():
    matched_alpha = {"double_gaussian": 4.0, "paper_equation": 5.0, "manual-8": 6.0, "manual-9": 7.0}
    matched_m = {"double_gaussian": 9.0, "paper_equation": 10.0, "manual-8": 11.0, "manual-9": 12.0}
    matched_pos = {"double_gaussian": 39, "paper_equation": 38, "manual-8": 37, "manual-9": 36}
    noiseless_alpha = {"double_gaussian": 4.5, "paper_equation": 5.5, "manual-8": 6.5, "manual-9": 7.5}
    noiseless_m = {"double_gaussian": 9.5, "paper_equation": 10.5, "manual-8": 11.5, "manual-9": 12.5}
    noiseless_pos = {"double_gaussian": 38, "paper_equation": 37, "manual-8": 36, "manual-9": 35}
    matched_scale = {"double_gaussian": 2.0, "paper_equation": 3.0, "manual-8": 1.0, "manual-9": 4.0}
    noiseless_exponent = {"double_gaussian": 2, "paper_equation": 4, "manual-8": 3, "manual-9": 5}

    runs = []
    for seed in (0, 1, 2):
        models = {}
        for name in matched_alpha:
            if name == "manual-8":
                matched_eigenvalues = _eigenvalues(3 + seed)
            else:
                matched_eigenvalues = _eigenvalues(2, scale=matched_scale[name])
            if seed == 0:
                noiseless_eigenvalues = _eigenvalues(noiseless_exponent[name])
                models[name] = {
                    "matched": _metrics(
                        matched_eigenvalues, matched_alpha[name], matched_m[name], matched_pos[name]
                    ),
                    "noiseless": _metrics(
                        noiseless_eigenvalues,
                        noiseless_alpha[name],
                        noiseless_m[name],
                        noiseless_pos[name],
                    ),
                }
            else:
                models[name] = {
                    "matched": _metrics(
                        matched_eigenvalues,
                        matched_alpha[name] + 10 * seed,
                        matched_m[name] + seed,
                        matched_pos[name],
                    ),
                    "noiseless": _metrics(_eigenvalues(9), 90.0 + seed, 90.0 + seed, 1),
                }
        runs.append(
            {
                "seed": seed,
                "protocol": _protocol(),
                "data": _metrics(_eigenvalues(2), 40.0 + seed, None if seed == 0 else 50.0 + seed, 39),
                "models": models,
            }
        )
    return runs


def _inputs():
    return _summary(), _audit(), _runs()


def _row(output, name, occurrence=0):
    rows = [line for line in output.splitlines() if line.startswith(f"| {name} |")]
    return rows[occurrence]


def _cells(row):
    return [cell.strip() for cell in re.split(r"(?<!\\)\|", row)[1:-1]]


def _expected_rms(data_exponent, model_exponent, *, omitted=()):
    keep = np.array([rank not in omitted for rank in RANKS])
    ranks = RANKS[keep]
    data = ranks ** -float(data_exponent)
    model = ranks ** -float(model_exponent)
    data = data / data.sum()
    model = model / model.sum()
    return float(np.sqrt(np.mean((np.log(model) - np.log(data)) ** 2)))


def _expected_ci(diff, draws=10000, seed=0):
    diff = np.asarray(diff, dtype=float)
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(diff), size=(draws, len(diff)))
    low, high = np.percentile(diff[indices].mean(axis=1), [2.5, 97.5])
    return float(low), float(high)


def test_render_reports_fits_shape_and_geometry_in_summary_order():
    summary, audit, runs = _inputs()
    runs = [runs[2], runs[0], runs[1]]

    output = render(summary, audit, runs)

    assert not any(line.startswith("# ") for line in output.splitlines())
    assert output.startswith("## ")
    assert output.endswith("\n")
    assert "no ranking" in output
    assert "cell-level data are not shown" in output
    assert "[101, 202, 303, 404]" not in output
    assert "98765.4321" not in output
    assert "sentinel-equation-9911" not in output

    names = ["double_gaussian", "paper_equation", "manual-8", "manual-9"]
    fit_rows = [_row(output, name) for name in names]
    positions = [output.index(row) for row in fit_rows]
    assert positions == sorted(positions)

    double_row = fit_rows[0]
    assert _cells(double_row)[1:4] == ["5", "1.000000", "5.000000"]
    assert "-1.250000" in double_row
    assert _cells(fit_rows[1])[1] == "11"

    manual8_row = fit_rows[2]
    assert _cells(manual8_row)[1:4] == ["2", "0.500000", "4.000000"]
    assert "-1.000000 [-1.000000, -1.000000]" in manual8_row

    manual9_row = fit_rows[3]
    low, high = _expected_ci([-1, -1, -1, 1])
    assert f"-0.500000 [{low:+.6f}, {high:+.6f}]" in manual9_row
    low, high = _expected_ci([-2, -2, -2, -1])
    assert f"-1.750000 [{low:+.6f}, {high:+.6f}]" in manual9_row

    shape_row = _row(output, "manual-8", 1)
    assert _cells(shape_row)[:8] == [
        "manual-8",
        "90.250",
        "0.125000",
        "2",
        "3",
        "1.250000",
        "0.750000",
        "0.125000",
    ]
    flags = _cells(shape_row)[8]
    assert "nonfinite 0" in flags
    assert "flat 1" in flags
    assert "band 2" in flags
    assert "max jump 0.375" in flags
    assert "powers checked 2" in flags
    assert "neg 3" in flags
    assert "zero 1" in flags
    assert "frac 4" in flags
    assert "unsup 5" in flags
    assert "powers n/a" in _cells(_row(output, "paper_equation", 1))[8]

    data_row = _row(output, "data (recorded)", 0)
    assert _cells(data_row) == ["data (recorded)", "40.000", "–", "39", "–", "–", "–"]

    alpha_row = _row(output, "manual-8", 2)
    assert _cells(alpha_row) == ["manual-8", "6.000", "11.000", "37", "6.500", "11.500", "36"]
    assert "16.000" not in alpha_row
    assert "91.000" not in alpha_row

    matched_row = _row(output, "manual-8", 3)
    expected = [_expected_rms(2, 3 + seed) for seed in (0, 1, 2)]
    assert _cells(matched_row)[1:] == [f"{value:.6f}" for value in expected]
    assert _cells(_row(output, "double_gaussian", 3))[1:] == ["0.000000"] * 3

    for seed in (0, 1, 2):
        line = next(item for item in output.splitlines() if item.startswith(f"- seed {seed}:"))
        assert "retained 39/39" in line
        assert "omitted ranks: none" in line
    assert "partial diagnostic only" not in output

    noiseless_row = _row(output, "manual-9", 4)
    assert _cells(noiseless_row) == [
        "manual-9",
        f"{_expected_rms(2, 5):.6f}",
        f"{_expected_rms(4, 5):.6f}",
    ]
    assert _cells(_row(output, "double_gaussian", 4))[1] == "–"
    assert _cells(_row(output, "paper_equation", 4))[2] == "–"
    assert _cells(_row(output, "double_gaussian", 4))[2] == f"{_expected_rms(4, 2):.6f}"
    for control in ("double_gaussian", "paper_equation"):
        line = next(item for item in output.splitlines() if item.startswith(f"- noiseless vs {control}"))
        assert "retained 39/39" in line
        assert "omitted ranks: none" in line


def test_a_none_matched_eigenvalue_omits_one_rank_for_every_model_in_that_seed():
    summary, audit, runs = _inputs()
    runs[1]["models"]["manual-9"]["matched"]["eigenvalues"][14] = None

    output = render(summary, audit, runs)

    line = next(item for item in output.splitlines() if item.startswith("- seed 1:"))
    assert "retained 38/39" in line
    assert "omitted ranks: 15" in line
    assert "partial diagnostic only" in line
    seed0 = next(item for item in output.splitlines() if item.startswith("- seed 0:"))
    assert "omitted ranks: none" in seed0

    matched_row = _row(output, "manual-8", 3)
    assert _cells(matched_row)[2] == f"{_expected_rms(2, 4, omitted={15}):.6f}"
    assert _cells(matched_row)[1] == f"{_expected_rms(2, 3):.6f}"


def test_a_nonpositive_noiseless_eigenvalue_is_partial_for_both_control_comparisons():
    summary, audit, runs = _inputs()
    runs[0]["models"]["manual-8"]["noiseless"]["eigenvalues"][19] = 0.0

    output = render(summary, audit, runs)

    for control in ("double_gaussian", "paper_equation"):
        line = next(item for item in output.splitlines() if item.startswith(f"- noiseless vs {control}"))
        assert "retained 38/39" in line
        assert "omitted ranks: 20" in line
        assert "partial diagnostic only" in line

    row = _row(output, "manual-8", 4)
    assert _cells(row)[1] == f"{_expected_rms(2, 3, omitted={20}):.6f}"
    assert _cells(row)[2] == f"{_expected_rms(4, 3, omitted={20}):.6f}"


def test_render_handles_none_aggregates_and_absent_power_audit_explicitly():
    summary, audit, runs = _inputs()
    entry = audit["manual-8"]
    for key in (
        "median_width_degrees",
        "median_abs_asymmetry",
        "tied_peak_count",
        "undefined_width_count",
        "max_largest_jump",
        "max_endpoint_mismatch",
        "median_harmonic_1",
        "median_harmonic_2",
        "median_peak_minus_opposite",
    ):
        entry[key] = None
    del entry["power_audit"]
    runs[0]["models"]["manual-8"]["matched"]["alpha"] = None
    runs[0]["models"]["manual-8"]["noiseless"]["M"] = None

    output = render(summary, audit, runs)

    shape_cells = _cells(_row(output, "manual-8", 1))
    assert shape_cells[1:8] == ["–"] * 7
    assert "max jump –" in shape_cells[8]
    assert "powers n/a" in shape_cells[8]
    alpha_cells = _cells(_row(output, "manual-8", 2))
    assert alpha_cells[1] == "–"
    assert alpha_cells[5] == "–"


def test_render_shows_summary_audit_and_geometry_errors_in_their_tables():
    summary, audit, runs = _inputs()
    summary["models"]["manual-9"] = {
        "kind": "candidate",
        "parameters": 4,
        "error": "fit exploded | badly",
    }
    audit["manual-9"] = {"error": "audit exploded | badly"}
    runs[0]["models"]["manual-9"] = {"error": "geometry exploded | badly"}

    output = render(summary, audit, runs)

    assert _cells(_row(output, "manual-9", 0))[3] == r"Error: fit exploded \| badly"
    assert r"Error: audit exploded \| badly" in _cells(_row(output, "manual-9", 1))[8]
    assert _cells(_row(output, "manual-9", 2))[1] == r"Error: geometry exploded \| badly"
    matched_cells = _cells(_row(output, "manual-9", 3))
    assert matched_cells[1] == r"Error: geometry exploded \| badly"
    assert matched_cells[2] == "0.000000"
    noiseless_cells = _cells(_row(output, "manual-9", 4))
    assert noiseless_cells[1] == r"Error: geometry exploded \| badly"
    assert noiseless_cells[2] == r"Error: geometry exploded \| badly"


def _drop_run(summary, audit, runs):
    runs.pop()


def _wrong_seed(summary, audit, runs):
    runs[2]["seed"] = 3


def _duplicate_seed(summary, audit, runs):
    runs[2]["seed"] = 1


def _boolean_seed(summary, audit, runs):
    runs[0]["seed"] = True


def _run_cell_order(summary, audit, runs):
    runs[1]["protocol"] = copy.deepcopy(runs[1]["protocol"])
    runs[1]["protocol"]["cell_ids"] = list(reversed(runs[1]["protocol"]["cell_ids"]))


def _run_protocol_value(summary, audit, runs):
    runs[0]["protocol"] = copy.deepcopy(runs[0]["protocol"])
    runs[0]["protocol"]["dataset_sha256"] = "other-digest"


def _audit_missing(summary, audit, runs):
    del audit["manual-8"]


def _audit_extra(summary, audit, runs):
    audit["extra"] = {}


def _run_models_missing(summary, audit, runs):
    del runs[2]["models"]["manual-8"]


def _short_eigenvalues(summary, audit, runs):
    runs[0]["data"]["eigenvalues"] = runs[0]["data"]["eigenvalues"][:48]


def _bad_eigenvalue(summary, audit, runs):
    runs[0]["models"]["manual-8"]["matched"]["eigenvalues"][0] = "bad"


def _missing_arm(summary, audit, runs):
    del runs[0]["models"]["manual-8"]["noiseless"]


def _missing_control(summary, audit, runs):
    del summary["models"]["paper_equation"]
    del audit["paper_equation"]
    for run in runs:
        del run["models"]["paper_equation"]


def _duplicate_cells(summary, audit, runs):
    for protocol in [summary["protocol"], *(run["protocol"] for run in runs)]:
        protocol["cell_ids"] = [101, 101, 303, 404]


def _cells_conflict(summary, audit, runs):
    for protocol in [summary["protocol"], *(run["protocol"] for run in runs)]:
        protocol["cells"] = 3


@pytest.mark.parametrize(
    ("mutate", "match"),
    [
        (_drop_run, "runs"),
        (_wrong_seed, "seed"),
        (_duplicate_seed, "seed"),
        (_boolean_seed, "seed"),
        (_run_cell_order, "protocol.*cell_ids|cell_ids.*protocol"),
        (_run_protocol_value, "protocol"),
        (_audit_missing, "audit.*model|model.*audit"),
        (_audit_extra, "audit.*model|model.*audit"),
        (_run_models_missing, "model names"),
        (_short_eigenvalues, "eigenvalues"),
        (_bad_eigenvalue, "eigenvalues"),
        (_missing_arm, "noiseless"),
        (_missing_control, "controls.*paper_equation|paper_equation.*controls"),
        (_duplicate_cells, "cell_ids.*duplicat|duplicat.*cell_ids"),
        (_cells_conflict, "cells"),
    ],
)
def test_render_rejects_inconsistent_inputs(mutate, match):
    summary, audit, runs = _inputs()
    mutate(summary, audit, runs)

    with pytest.raises(ValueError, match=match):
        render(summary, audit, runs)


def test_render_rejects_missing_top_level_inputs():
    summary, audit, runs = _inputs()

    with pytest.raises(ValueError, match="summary"):
        render(None, audit, runs)
    with pytest.raises(ValueError, match="audit"):
        render(summary, None, runs)
    with pytest.raises(ValueError, match="runs"):
        render(summary, audit, None)

    broken = copy.deepcopy(summary)
    del broken["protocol"]
    with pytest.raises(ValueError, match="protocol"):
        render(broken, audit, runs)

import hashlib
import json
import logging
import shutil
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from edgar_study.frontier import refit
from edgar_study.frontier.compare import Spec
from edgar_study.frontier.complexity import complexity
from edgar_study.frontier.journals import replay
from edgar_study.frontier.protocol import JITTER

ROOT = Path(__file__).resolve().parents[3]


def _manual_row(trial, equation, initial, refit_mse, **overrides):
    row = {
        "trial": trial,
        "equation": equation,
        "initial": initial,
        "parameters": len(initial),
        "complexity": 9.9,
        "refit_mse": refit_mse,
        "training_mse": refit_mse + 0.1,
    }
    row.update(overrides)
    return row


def _pareto_row(equation, initial, recorded_mse, refit_mse, **overrides):
    row = {
        "run": "run-a",
        "node": "idea-1",
        "probe": [0, 1],
        "equation": equation,
        "initial": initial,
        "parameters": len(initial),
        "complexity": 1.11,
        "recorded_mse": recorded_mse,
        "refit_mse": refit_mse,
    }
    row.update(overrides)
    return row


def _write_snapshot(tmp_path, manual_rows, pareto_rows):
    snapshot = tmp_path / "snapshot"
    experiments = snapshot / "experiments"
    experiments.mkdir(parents=True)
    (experiments / "manual-trials.jsonl").write_text("".join(f"{json.dumps(row)}\n" for row in manual_rows))
    (experiments / "pareto-equations.jsonl").write_text(
        "".join(f"{json.dumps(row)}\n" for row in pareto_rows)
    )
    lines = []
    for name in ("manual-trials.jsonl", "pareto-equations.jsonl"):
        digest = hashlib.sha256((experiments / name).read_bytes()).hexdigest()
        lines.append(f"{digest}  experiments/{name}")
    hashes = tmp_path / "legacy.sha256"
    hashes.write_text("\n".join(lines) + "\n")
    return snapshot, hashes


def _synthetic_snapshot(tmp_path):
    simple = "b+a*cos(theta)"
    exponential = "b+a*exp(-k*sin(theta)**2)"
    manual = [
        _manual_row(1, simple, {"b": 0.3, "a": 1.0}, 0.1, control=True),
        _manual_row(2, simple, {"b": 0.3, "a": 1.0}, 3.0),
        _manual_row(3, exponential, {"b": 0.3, "a": 1.0, "k": 0.5}, 2.0),
        _manual_row(4, exponential, {"b": 0.3, "a": 1.0, "k": 0.5}, 2.5),
    ]
    pareto = [
        _pareto_row(
            "b+a*cos(theta)+c*sin(theta)",
            {"b": 0.3, "a": 1.0, "c": 0.2},
            recorded_mse=3.1,
            refit_mse=2.8,
        ),
        _pareto_row(
            "b+a*cos(theta)+c*sin(theta)+d*cos(2*theta)",
            {"b": 0.3, "a": 1.0, "c": 0.2, "d": 0.1},
            recorded_mse=3.2,
            refit_mse=2.9,
        ),
    ]
    return _write_snapshot(tmp_path, manual, pareto)


def test_shortlist_rebuilds_the_front_from_recomputed_complexity(tmp_path):
    snapshot, hashes = _synthetic_snapshot(tmp_path)

    chosen = refit.shortlist(snapshot, hashes_path=hashes)

    assert list(chosen) == ["manual-2", "pareto-1", "manual-3"]
    manual = chosen["manual-2"]
    assert set(manual) == {
        "source_record_id",
        "equation",
        "initial",
        "complexity",
        "legacy_refit_mse",
    }
    assert manual["equation"] == "b+a*cos(theta)"
    assert manual["initial"] == {"b": 0.3, "a": 1.0}
    assert manual["complexity"] == pytest.approx(complexity(manual["equation"], 2))
    assert manual["complexity"] != pytest.approx(9.9)
    assert manual["legacy_refit_mse"] == pytest.approx(3.0)
    replayed = replay(snapshot / "experiments" / "manual-trials.jsonl", "manual")
    assert manual["source_record_id"] == replayed[1]["source_record_id"]

    pareto = chosen["pareto-1"]
    assert pareto["legacy_refit_mse"] == pytest.approx(2.8)
    assert pareto["recorded_mse"] == pytest.approx(3.1)
    assert pareto["complexity"] == pytest.approx(complexity(pareto["equation"], 3))


def test_shortlist_rejects_a_hash_mismatch(tmp_path):
    snapshot, hashes = _synthetic_snapshot(tmp_path)
    lines = hashes.read_text().splitlines()
    lines[0] = "0" * 64 + "  experiments/manual-trials.jsonl"
    hashes.write_text("\n".join(lines) + "\n")

    with pytest.raises(ValueError, match="manual-trials"):
        refit.shortlist(snapshot, hashes_path=hashes)


def test_shortlist_of_the_tracked_journals_has_twenty_points(tmp_path):
    snapshot = tmp_path / "snapshot"
    experiments = snapshot / "experiments"
    experiments.mkdir(parents=True)
    for name in ("manual-trials.jsonl", "pareto-equations.jsonl"):
        shutil.copyfile(ROOT / "experiments" / name, experiments / name)

    replayed = replay(experiments / "manual-trials.jsonl", "manual") + replay(
        experiments / "pareto-equations.jsonl", "pareto"
    )
    assert sum(not row["control"] for row in replayed) == 145

    chosen = refit.shortlist(snapshot)

    assert len(chosen) == 20
    assert list(chosen) == [
        "manual-8",
        "manual-12",
        "manual-61",
        "manual-14",
        "manual-60",
        "manual-70",
        "manual-56",
        "manual-19",
        "manual-55",
        "manual-23",
        "manual-75",
        "manual-24",
        "manual-76",
        "manual-32",
        "manual-79",
        "pareto-65",
        "manual-36",
        "manual-39",
        "manual-47",
        "manual-46",
    ]
    assert "manual-1" not in chosen and "manual-7" not in chosen
    for key, entry in chosen.items():
        assert entry["complexity"] == pytest.approx(complexity(entry["equation"], len(entry["initial"])))
        assert entry["source_record_id"]
        expected = {
            "source_record_id",
            "equation",
            "initial",
            "complexity",
            "legacy_refit_mse",
        }
        if key.startswith("pareto-"):
            expected.add("recorded_mse")
            assert entry["recorded_mse"] >= 0
        assert set(entry) == expected


def _spec(name, kind="candidate"):
    return Spec(name, kind, lambda *args: 0.0, lambda *args: (), ("p",))


def _cohort(cells=791):
    return (
        np.zeros((cells, 4), dtype=np.float32),
        np.zeros((cells, 4), dtype=np.float32),
    )


def _fake_fit(calls, output=None, seen=None):
    def fit(spec, cohort, *, starts, max_iter, seed):
        calls.append((spec.name, starts, max_iter, seed))
        if seen is not None:
            summary = json.loads((output / "summary.json").read_text())
            seen.append((spec.name, list(summary["models"])))
        if spec.name == "boom":
            raise RuntimeError("synthetic boom")
        if spec.name == "bad":
            return {"kind": spec.kind, "error": "synthetic bad fit"}
        cells = len(cohort[0])
        return {
            "kind": spec.kind,
            "parameters": 1,
            "mse": 1.25,
            "training_mse": 1.0,
            "score": 12.51,
            "cell_mse": [1.25] * cells,
            "cell_training_mse": [1.0] * cells,
        }

    return fit


def test_fit_all_checkpoints_after_each_model_and_keeps_errors(tmp_path, caplog):
    output = tmp_path / "out"
    specs = [
        _spec("double_gaussian", "control"),
        _spec("bad"),
        _spec("boom"),
        _spec("manual-2"),
    ]
    protocol = {"git_sha": "abc", "cells": 791, "cell_ids": list(range(791))}
    chosen = {"manual-2": {"equation": "b+a*cos(theta)", "initial": {"b": 0.3, "a": 1.0}}}
    calls, seen = [], []
    fit = _fake_fit(calls, output, seen)

    with caplog.at_level(logging.INFO, logger="edgar_study.frontier.refit"):
        summary = refit.fit_all(specs, _cohort(), output, protocol, chosen, fit_fn=fit)

    assert calls == [
        ("double_gaussian", 10, 200, 0),
        ("bad", 10, 200, 0),
        ("boom", 10, 200, 0),
        ("manual-2", 10, 200, 0),
    ]
    assert seen == [
        ("double_gaussian", []),
        ("bad", ["double_gaussian"]),
        ("boom", ["double_gaussian", "bad"]),
        ("manual-2", ["double_gaussian", "bad", "boom"]),
    ]
    loaded = json.loads((output / "summary.json").read_text())
    assert summary == loaded
    assert list(loaded) == ["models", "protocol", "shortlist"]
    assert loaded["protocol"] == protocol
    assert loaded["shortlist"] == chosen
    assert list(loaded["models"]) == ["double_gaussian", "bad", "boom", "manual-2"]
    assert loaded["models"]["bad"]["error"] == "synthetic bad fit"
    assert loaded["models"]["boom"]["error"] == "synthetic boom"
    assert loaded["models"]["boom"]["kind"] == "candidate"
    assert loaded["models"]["manual-2"]["mse"] == pytest.approx(1.25)
    assert len(loaded["models"]["manual-2"]["cell_mse"]) == 791
    assert set(loaded["models"]["manual-2"]) == {
        "kind",
        "parameters",
        "mse",
        "training_mse",
        "score",
        "cell_mse",
        "cell_training_mse",
    }
    assert set(loaded["models"]["boom"]) == {"kind", "parameters", "error"}
    assert [path.name for path in output.iterdir()] == ["summary.json"]
    assert "double_gaussian" in caplog.text and "manual-2" in caplog.text
    assert "done in" in caplog.text and "failed in" in caplog.text


def test_fit_all_rejects_an_existing_output(tmp_path):
    output = tmp_path / "out"
    output.mkdir()
    sentinel = output / "summary.json"
    sentinel.write_text("keep me\n")
    calls = []

    with pytest.raises(FileExistsError, match="already exists"):
        refit.fit_all(
            [_spec("double_gaussian", "control")],
            _cohort(),
            output,
            {},
            {},
            fit_fn=_fake_fit(calls),
        )

    assert calls == []
    assert sentinel.read_text() == "keep me\n"


def test_fit_all_enforces_791_cells(tmp_path):
    output = tmp_path / "out"
    calls = []

    with pytest.raises(ValueError, match="791"):
        refit.fit_all(
            [_spec("double_gaussian", "control")],
            _cohort(3),
            output,
            {},
            {},
            fit_fn=_fake_fit(calls),
        )

    assert calls == []
    assert not output.exists()


def test_run_rejects_existing_output_before_loading_anything(tmp_path):
    output = tmp_path / "out"
    output.mkdir()
    args = SimpleNamespace(
        dataset=tmp_path / "missing.npy",
        output=output,
        snapshot=tmp_path / "missing-snapshot",
        upstream=ROOT,
    )

    with pytest.raises(FileExistsError, match="already exists"):
        refit.run(args)

    assert list(output.iterdir()) == []


def test_run_refuses_a_cohort_that_is_not_the_791_exploration_cells(tmp_path, monkeypatch):
    output = tmp_path / "out"
    monkeypatch.setattr(refit, "shortlist", lambda snapshot: {})
    monkeypatch.setattr(
        refit,
        "_load_exploration",
        lambda dataset, upstream: (object(), _cohort(3), "dataset-sha", [1, 2, 3]),
    )
    args = SimpleNamespace(
        dataset=Path("dataset.npy"),
        output=output,
        snapshot=Path("snapshot"),
        upstream=Path("."),
    )

    with pytest.raises(ValueError, match="791"):
        refit.run(args)

    assert not output.exists()


def test_run_writes_the_pinned_protocol_and_every_model(tmp_path, monkeypatch):
    output = tmp_path / "out"
    cohort = _cohort()
    specs = [
        _spec("double_gaussian", "control"),
        _spec("paper_equation", "control"),
        _spec("manual-2"),
    ]
    chosen = {
        "manual-2": {
            "source_record_id": "record-2",
            "equation": "b+a*cos(theta)",
            "initial": {"b": 0.3, "a": 1.0},
            "complexity": 2.5,
            "legacy_refit_mse": 3.0,
        }
    }
    seen = {}

    def fake_load(dataset, upstream):
        return object(), cohort, "dataset-sha", list(range(791))

    def build_specs(up, proposals):
        seen["proposals"] = proposals
        return specs

    def fake_fit(spec, data, *, starts, max_iter, seed):
        cells = len(data[0])
        return {
            "kind": spec.kind,
            "parameters": len(spec.names),
            "mse": 2.0,
            "cell_mse": [2.0] * cells,
        }

    benchmark = types.ModuleType("edgar_study.frontier.benchmark")
    benchmark.fit = fake_fit

    monkeypatch.setattr(refit, "shortlist", lambda snapshot: chosen)
    monkeypatch.setattr(refit, "_load_exploration", fake_load)
    monkeypatch.setattr(refit, "_git_sha", lambda root: "test-git-sha")
    monkeypatch.setattr(refit.compare, "_specs", build_specs)
    monkeypatch.setattr(refit, "benchmark", benchmark)

    args = SimpleNamespace(
        dataset=Path("dataset.npy"),
        output=output,
        snapshot=Path("snapshot"),
        upstream=Path("."),
    )
    refit.run(args)

    loaded = json.loads((output / "summary.json").read_text())
    assert seen["proposals"] == chosen
    assert list(loaded["models"]) == ["double_gaussian", "paper_equation", "manual-2"]
    assert loaded["shortlist"] == chosen
    protocol = loaded["protocol"]
    assert protocol["git_sha"] == "test-git-sha"
    assert protocol["dataset_sha256"] == "dataset-sha"
    assert protocol["cell_ids"] == list(range(791))
    assert protocol["cells"] == 791
    assert protocol["cohort"] == "exploration"
    assert protocol["dataset_protocol"] == "strict-holdout-v1"
    assert protocol["protocol"] == "native"
    assert protocol["fitter"] == "lm-bounded"
    assert protocol["starts"] == 10
    assert protocol["max_iter"] == 200
    assert protocol["seed"] == 0
    assert protocol["jitter"] == pytest.approx(JITTER)
    assert protocol["guarded"] is True
    assert protocol["guard_points"] == 7200
    assert protocol["relative_step"] is True
    assert protocol["max_step"] == pytest.approx(0.25)
    assert protocol["tolerance"] == pytest.approx(1e-4)
    assert protocol["trial_seed"] == 0
    assert protocol["discovery_partition_seed"] == 881


def test_parser_defaults_to_the_legacy_snapshot():
    args = refit.build_parser().parse_args(["--dataset", "data.npy", "--output", "out"])

    assert args.snapshot == Path("results/discovery/legacy-167d0e0")
    assert args.upstream == Path(".")

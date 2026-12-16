import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from edgar_study.frontier import manual
from edgar_study.frontier.complexity import complexity, fitted_rows
from edgar_study.frontier.manual import history, run, save, submit
from edgar_study.frontier.viewer import render, render_index, render_pareto_all


def _fake_backend(monkeypatch):
    cohort = ([[0.0, 1.0]] * 3, [[1.0, 2.0]] * 3)
    monkeypatch.setattr(manual, "_load_cohort", lambda dataset, upstream: (cohort, "sha123"))
    monkeypatch.setattr(
        manual,
        "_fit_equation",
        lambda eq, cohort: SimpleNamespace(mse=2.5, training_mse=2.0, params=[[1.5]]),
    )


def test_manual_history_replays_and_rebuilds_with_best_repeat(tmp_path):
    log = tmp_path / "trials.jsonl"
    output = tmp_path / "manual"
    trial = dict(equation="a*cos(theta)", initial={"a": 1}, refit_mse=3.1, training_mse=3)
    save(log, output, trial)
    save(log, output, {**trial, "initial": {"a": 2}, "refit_mse": 2.9})
    path = output / "wave.json"
    path.unlink()
    save(log, output)
    wave = json.loads(path.read_text())
    assert len(log.read_text().splitlines()) == 2
    assert list(fitted_rows(wave, 1))[0]["mse"] == 3.1
    assert [r["mse"] for r in fitted_rows(wave)] == [2.9]
    assert "Batch 1 / 2" in render(wave, step=1)
    assert "Batch 2 / 2" in render(wave)
    index = render_index([dict(wave=wave, slug="manual", label="manual")])
    assert 'href="/manual/">Manually tested equations</a>' in index
    assert "Best MSE 2.9000" in index
    assert "a*cos(theta)" in render_pareto_all([wave])


def test_bad_trial_does_not_replace_results(tmp_path):
    log = tmp_path / "trials.jsonl"
    output = tmp_path / "manual"
    trial = dict(equation="b+0*theta", initial={"b": 1}, refit_mse=4, training_mse=3, control=True)
    save(log, output, trial)
    path = output / "wave.json"
    before = path.read_bytes()
    assert not list(fitted_rows(json.loads(before)))
    with pytest.raises(ValueError):
        save(log, output, {**trial, "refit_mse": float("nan")})
    assert path.read_bytes() == before
    assert len(log.read_text().splitlines()) == 1


def test_manual_rejects_replacing_lost_journal_with_identical_fit(tmp_path):
    journal = tmp_path / "trials.jsonl"
    trial = dict(equation="a*cos(theta)", initial={"a": 1}, refit_mse=3.1, training_mse=3)
    save(journal, tmp_path, trial)
    journal.write_text("")
    with pytest.raises(ValueError, match="diverges"):
        save(journal, tmp_path, trial)
    assert journal.read_text() == ""


def test_submit_returns_saved_trial_and_persists_protocol(tmp_path, monkeypatch):
    _fake_backend(monkeypatch)
    log = tmp_path / "trials.jsonl"
    output = tmp_path / "manual"
    proposal = dict(
        equation="a*cos(theta)",
        initial={"a": 1},
        refit_mse=0.0,
        trial=99,
        complexity=0.0,
        parameters=99,
        control=True,
        protocol={"bogus": True},
    )
    saved = submit(
        proposal,
        journal=log,
        output=output,
        dataset=Path("fake.npy"),
        upstream=Path("fake-upstream"),
    )
    protocol = dict(
        cohort="exploration",
        cells=3,
        dataset_sha256="sha123",
        split="strict-holdout-v1",
        fitter="lm-bounded",
        starts=10,
        max_iter=100,
        seed=0,
        trial_seed=0,
        discovery_partition_seed=881,
        metric="mse",
    )
    assert saved == dict(
        equation="a*cos(theta)",
        initial={"a": 1},
        refit_mse=2.5,
        training_mse=2.0,
        example_parameters=[1.5],
        protocol=protocol,
        trial=1,
        parameters=1,
        complexity=complexity("a*cos(theta)", 1),
    )
    assert json.loads(json.dumps(saved)) == saved
    assert history(log) == [saved]
    wave = json.loads((output / "wave.json").read_text())
    assert wave["episodes"][0]["candidates"][0]["protocol"] == protocol
    assert wave["episodes"][0]["control"] is False
    second = submit(
        dict(equation="a*sin(theta)", initial={"a": 2}),
        journal=log,
        output=output,
        dataset=Path("fake.npy"),
        upstream=Path("fake-upstream"),
    )
    assert second["trial"] == 2
    assert history(log) == [saved, second]


def test_submit_rejects_incomplete_proposal_without_writing(tmp_path, monkeypatch):
    _fake_backend(monkeypatch)
    log = tmp_path / "trials.jsonl"
    with pytest.raises(ValueError):
        submit(
            {"equation": "a*cos(theta)"},
            journal=log,
            output=tmp_path / "manual",
            dataset=Path("fake.npy"),
            upstream=Path("fake-upstream"),
        )
    assert not log.exists()


def test_history_missing_journal_is_empty_and_not_created(tmp_path):
    log = tmp_path / "missing.jsonl"
    assert history(log) == []
    assert not log.exists()


def test_legacy_save_rows_have_no_protocol_and_history_matches(tmp_path):
    log = tmp_path / "trials.jsonl"
    output = tmp_path / "manual"
    trial = dict(equation="a*cos(theta)", initial={"a": 1}, refit_mse=3.1, training_mse=3)
    assert save(log, output, trial) == 1
    wave = json.loads((output / "wave.json").read_text())
    assert "protocol" not in wave["episodes"][0]["candidates"][0]
    rows = history(log)
    assert rows[0]["trial"] == 1
    assert rows[0]["complexity"] == complexity("a*cos(theta)", 1)


def test_empty_journal_cannot_overwrite_existing_manual_wave(tmp_path):
    log = tmp_path / "trials.jsonl"
    output = tmp_path / "manual"
    save(log, output, dict(equation="a*cos(theta)", initial={"a": 1}, refit_mse=3.1, training_mse=3))
    path = output / "wave.json"
    before = path.read_bytes()
    empty = tmp_path / "empty.jsonl"
    empty.touch()
    with pytest.raises(ValueError):
        save(empty, output)
    assert path.read_bytes() == before


def test_divergent_journal_cannot_overwrite_existing_manual_wave(tmp_path):
    log = tmp_path / "trials.jsonl"
    output = tmp_path / "manual"
    save(log, output, dict(equation="a*cos(theta)", initial={"a": 1}, refit_mse=3.1, training_mse=3))
    path = output / "wave.json"
    before = path.read_bytes()
    other_log = tmp_path / "other.jsonl"
    save(
        other_log,
        tmp_path / "other-manual",
        dict(equation="a*sin(theta)", initial={"a": 1}, refit_mse=1.0, training_mse=1.0),
    )
    with pytest.raises(ValueError):
        save(
            other_log,
            output,
            dict(equation="b*cos(theta)", initial={"b": 1}, refit_mse=2.0, training_mse=2.0),
        )
    assert path.read_bytes() == before
    assert len(other_log.read_text().splitlines()) == 1


def test_run_default_and_json_output(tmp_path, monkeypatch, capsys):
    _fake_backend(monkeypatch)
    log = tmp_path / "trials.jsonl"
    output = tmp_path / "manual"
    base = dict(journal=log, output=output, dataset=Path("fake.npy"), upstream=Path("fake-upstream"))
    run(SimpleNamespace(equation="a*cos(theta)", initial={"a": 1}, **base))
    assert f"{output / 'wave.json'} · 1 trials · held-out MSE 2.500000" in capsys.readouterr().out
    run(SimpleNamespace(equation="a*sin(theta)", initial={"a": 1}, json=True, **base))
    payload = json.loads(capsys.readouterr().out)
    assert payload["trial"] == 2
    assert payload["complexity"] == complexity("a*sin(theta)", 1)
    assert payload["protocol"]["cohort"] == "exploration"
    run(SimpleNamespace(equation=None, initial=None, json=True, **base))
    assert json.loads(capsys.readouterr().out) == {"trials": 2, "wave": str(output / "wave.json")}
    run(SimpleNamespace(equation=None, initial=None, **base))
    assert "2 trials" in capsys.readouterr().out

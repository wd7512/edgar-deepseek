import json

import pytest

from edgar_study.frontier.complexity import fitted_rows
from edgar_study.frontier.manual import save
from edgar_study.frontier.viewer import render, render_index, render_pareto_all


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

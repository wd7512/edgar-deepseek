import io
import json
from types import SimpleNamespace

import numpy as np
import pytest

from edgar_study.frontier import playground

PROPOSAL = {"equation": "b+a*cos(theta)", "initial": {"a": 2, "b": 1}}


def workspace(tmp_path):
    return playground.Workspace(tmp_path, tmp_path / "missing.npy", tmp_path)


def test_playground_initial_curve_and_agent_output_agree(tmp_path, capsys):
    space = workspace(tmp_path)
    args = SimpleNamespace(
        output=tmp_path, dataset=space.dataset, upstream=space.upstream, action="preview", **PROPOSAL
    )
    playground.run(args)
    preview = json.loads(capsys.readouterr().out)
    assert preview == playground.preview(PROPOSAL)
    assert preview["parameters"] == 2
    assert preview["complexity"] >= 2
    assert preview["angles"][0] == 0
    assert preview["angles"][-1] == pytest.approx(2 * np.pi)
    np.testing.assert_allclose(preview["values"], 1 + 2 * np.cos(preview["angles"]), atol=1e-6)
    assert not list(tmp_path.iterdir())


def request(space, path, body=PROPOSAL, *, host="127.0.0.1:8765", origin="http://127.0.0.1:8765", key="1"):
    payload = json.dumps(body).encode()
    headers = {
        "Host": host,
        "Origin": origin,
        "X-Playground": key,
        "Content-Type": "application/json",
        "Content-Length": str(len(payload)),
    }
    return space.post(path, headers, io.BytesIO(payload), 8765)


def test_playground_preview_and_rejected_fits_never_create_files(tmp_path):
    space = workspace(tmp_path)
    assert request(space, "/api/playground/preview") == (200, playground.preview(PROPOSAL))
    for body in ([], {}, {**PROPOSAL, "output": "elsewhere"}, {**PROPOSAL, "equation": "bad(theta)"}):
        status, result = request(space, "/api/playground/trials", body)
        assert status == 400 and result["error"]
    assert request(space, "/api/playground/trials", key="")[0] == 403
    assert request(space, "/api/playground/trials", origin="https://other.test")[0] == 403
    assert request(space, "/api/playground/trials", host="other.test")[0] == 403
    assert request(space, "/api/playground/trials", "x" * 20000)[0] == 413
    assert request(space, "/api/playground/unknown")[0] == 404
    assert not list(tmp_path.iterdir())


def test_playground_history_reopens_manual_trials_without_dataset(tmp_path, capsys):
    from edgar_study.frontier.manual import save

    space = workspace(tmp_path)
    save(space.journal, tmp_path, dict(PROPOSAL, refit_mse=0.5, training_mse=0.4))
    args = SimpleNamespace(
        output=tmp_path,
        dataset=space.dataset,
        upstream=space.upstream,
        action="history",
        equation=None,
        initial=None,
    )
    playground.run(args)
    rows = json.loads(capsys.readouterr().out)
    assert rows[0]["trial"] == 1 and rows[0]["refit_mse"] == 0.5
    assert rows == space.execute("history")
    args.trial = 1
    playground.run(args)
    assert json.loads(capsys.readouterr().out) == rows[0]
    assert space.execute("preview", {"trial": 1}) == playground.preview(PROPOSAL)
    assert request(space, "/api/playground/preview", {"trial": 1}) == (200, playground.preview(PROPOSAL))
    with pytest.raises(ValueError, match="trial"):
        space.execute("preview", {"trial": 0})
    with pytest.raises(ValueError, match="trial"):
        space.execute("preview", {"trial": 2})
    with pytest.raises(ValueError):
        space.execute("fit", {"trial": 1, **PROPOSAL})


def test_playground_chart_replay_and_example_curve_share_the_viewer_snapshot(tmp_path):
    from edgar_study.frontier.manual import save
    from edgar_study.frontier.viewer import render_charts

    space = workspace(tmp_path)
    trial = dict(PROPOSAL, refit_mse=0.5, training_mse=0.4, example_parameters=[3.0, 2.0])
    save(space.journal, tmp_path, trial)
    save(space.journal, tmp_path, dict(trial, refit_mse=0.3))
    wave = json.loads((tmp_path / "wave.json").read_text())
    for step, best in [(1, 0.5), (2, 0.3)]:
        chart = space.execute("charts", {"step": step})
        page = render_charts(wave, step=step)
        embedded = page.split('id="data">')[1].split("</script>")[0]
        assert json.loads(json.dumps(chart)) == json.loads(embedded)
        assert chart["records"][0]["recorded_source"] == "refit-source"
        assert chart["records"][0]["probe"] == (step, 1)
        assert next(t for t in chart["traces"] if t.get("mode") == "lines+markers")["text"] == [best]
    example = space.execute("curve", {"probe": "1-1"})
    assert example["y"][0] == pytest.approx(5)
    assert "First exploration neuron" in example["label"]
    with pytest.raises(ValueError):
        space.execute("curve", {"probe": "6-1"})


def test_playground_browser_and_cli_fit_same_synthetic_cells(tmp_path, monkeypatch, capsys):
    from edgar_study.frontier import manual

    x = np.tile(np.linspace(0, 2 * np.pi, 48, endpoint=False), (2, 1))
    y = 2 + np.cos(x)
    monkeypatch.setattr(manual, "_load_cohort", lambda dataset, upstream: ((x, y), "synthetic"))
    space = workspace(tmp_path)
    status, first = request(space, "/api/playground/trials")
    assert status == 201 and first["trial"] == 1
    assert first["refit_mse"] < 1e-8
    args = SimpleNamespace(
        output=tmp_path,
        dataset=space.dataset,
        upstream=space.upstream,
        action="fit",
        trial=1,
        equation=None,
        initial=None,
    )
    playground.run(args)
    second = json.loads(capsys.readouterr().out)
    assert second == dict(first, trial=2)
    assert space.execute("history") == [first, second]
    assert len(json.loads((tmp_path / "wave.json").read_text())["episodes"]) == 2


def test_rust_playground_records_solver_and_declared_order_and_refuses_mixed_runs(tmp_path, monkeypatch):
    from edgar_study.frontier import manual

    x = np.tile(np.linspace(0, 2 * np.pi, 48, endpoint=False), (2, 1)).astype(np.float32)
    monkeypatch.setattr(manual, "_load_cohort", lambda dataset, upstream: ((x, 2 + np.cos(x)), "fake"))
    space = playground.Workspace(tmp_path, tmp_path / "unused", tmp_path, solver="rust")
    proposal = dict(equation="b+a*cos(theta)", initial={"b": 1, "a": 2})
    status, row = request(space, "/api/playground/trials", proposal)
    assert status == 201 and row["refit_mse"] < 1e-7
    np.testing.assert_allclose(row["example_parameters"], [2, 1], atol=1e-4)
    assert row["protocol"]["fitter"] == "symbfitrs"
    assert row["protocol"]["max_nfev"] == 201
    assert row["diagnostics"]["jobs"] == 20
    assert space.execute("charts")["provenance"]["fitter"] == "symbfitrs"
    with pytest.raises(ValueError, match="separate"):
        workspace(tmp_path).execute("fit", proposal)
    assert space.execute("history") == [row]

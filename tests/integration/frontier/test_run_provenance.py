import json
import uuid
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from edgar_study.frontier import runner as frontier_runner
from edgar_study.frontier.identity import candidate_id
from edgar_study.frontier.images import FrontierImages
from edgar_study.frontier.provenance import EVALUATOR_VERSION
from edgar_study.frontier.runner import run

ROOT = Path(__file__).resolve().parents[3]
REPLY = json.dumps(
    {
        "idea": {"title": "Harmonic", "mechanism": "harmonic", "change": "Add a cosine."},
        "equations": [{"equation": "b + a*cos(theta)", "initial": {"b": 2, "a": 1}}],
    }
)
FREE = {
    "cost": {"text": {"input": {"price": 0}, "output": {"price": 0}}},
    "modalities": {"input": ["text", "image/png"]},
}


def _args(output, resume=False):
    return SimpleNamespace(
        output=output,
        resume=resume,
        upstream=ROOT,
        dataset=Path("synthetic.npy"),
        exploration_only=True,
        batches=1,
        k=1,
        seed=0,
        new_probability=1,
    )


def _install(monkeypatch):
    angles = np.tile(np.linspace(0, 2 * np.pi, 48, endpoint=False), (20, 1))
    responses = 2 + np.cos(angles)

    class FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        async def chat(self, model, prompt, **kwargs):
            return REPLY

        async def close(self):
            pass

    real_execute = frontier_runner.execute

    async def fast_execute(*args, **kwargs):
        return await real_execute(*args, **{**kwargs, "max_iter": 0})

    monkeypatch.setattr(frontier_runner, "load_dataset", lambda path, extractor: (None, None, "synthetic"))
    monkeypatch.setattr(
        frontier_runner,
        "prepare",
        lambda response, raw, cohort: (
            angles,
            responses,
            {},
            {"eligible_cell_ids": np.arange(20)},
        ),
    )
    monkeypatch.setattr(
        frontier_runner, "discovery_partition", lambda groups: (np.arange(16), np.arange(16, 20))
    )
    monkeypatch.setattr(frontier_runner, "fetch_models", lambda key, provider="go": {"hy4-flash-free": FREE})
    monkeypatch.setattr(frontier_runner, "load_key", lambda provider="go": "test-key")
    monkeypatch.setattr(frontier_runner, "ChatClient", FakeClient)
    monkeypatch.setattr(frontier_runner, "execute", fast_execute)
    monkeypatch.setattr(FrontierImages, "images", property(lambda self: (b"png",)))


def _fresh(output):
    run(_args(output))
    return output


def _rows(output):
    return [
        json.loads(line) for line in (output / "provenance.jsonl").read_text().splitlines() if line.strip()
    ]


def test_fresh_exploration_only_run_writes_a_linked_provenance_sidecar(tmp_path, monkeypatch):
    _install(monkeypatch)
    output = _fresh(tmp_path / "run")

    rows = _rows(output)
    header, records = rows[0], rows[1:]
    assert header["kind"] == "run"
    assert uuid.UUID(header["run_id"]).version == 4
    assert isinstance(header["metadata"], dict) and header["metadata"]
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["provenance_run_id"] == header["run_id"]
    wave = json.loads((output / "wave.json").read_text())
    assert wave["status"] == "exploration_complete"
    assert wave["episodes"][0]["candidates"][0]["status"] == "fitted"
    assert all(row["schema_version"] == 1 for row in rows)
    assert all(row["run_id"] == header["run_id"] for row in records)
    record_ids = [row["record_id"] for row in records]
    assert len(record_ids) == len(set(record_ids))
    attempts = [row for row in records if row["kind"] == "attempt"]
    evaluations = [row for row in records if row["kind"] == "evaluation"]
    assert attempts and evaluations
    expected = candidate_id("b + a*cos(theta)", EVALUATOR_VERSION, ["b", "a"])
    fitted = [row for row in attempts if row["candidate_id"] == expected and row["status"] == "fitted"]
    assert fitted
    assert fitted[0]["equation"] == "b + a*cos(theta)"
    assert any(row["attempt_id"] == fitted[0]["record_id"] for row in evaluations)


def test_resume_restores_a_missing_complete_tail_row_exactly_without_duplicates(tmp_path, monkeypatch):
    _install(monkeypatch)
    output = _fresh(tmp_path / "run")
    path = output / "provenance.jsonl"
    original = path.read_bytes()
    lines = original.splitlines(keepends=True)
    assert len(lines) > 2
    path.write_bytes(b"".join(lines[:-1]))

    run(_args(output, resume=True))
    assert path.read_bytes() == original

    run(_args(output, resume=True))
    assert path.read_bytes() == original


@pytest.mark.parametrize("mode", ["missing", "mismatched", "orphan"])
def test_resume_fails_without_a_usable_sidecar(tmp_path, monkeypatch, mode):
    _install(monkeypatch)
    output = _fresh(tmp_path / "run")
    path = output / "provenance.jsonl"
    wave_before = (output / "wave.json").read_bytes()
    untouched = None
    if mode == "missing":
        path.unlink(missing_ok=True)
    else:
        manifest_path = output / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        if mode == "mismatched":
            manifest["provenance_run_id"] = uuid.uuid4().hex
        else:
            manifest.pop("provenance_run_id", None)
        manifest_path.write_text(json.dumps(manifest))
        untouched = path.read_bytes() if path.exists() else None

    with pytest.raises((SystemExit, ValueError, FileNotFoundError)):
        run(_args(output, resume=True))

    assert (output / "wave.json").read_bytes() == wave_before
    assert path.exists() == (mode != "missing")
    if untouched is not None:
        assert path.read_bytes() == untouched


def test_legacy_exploration_only_run_without_a_provenance_id_needs_no_sidecar(tmp_path, monkeypatch):
    _install(monkeypatch)
    output = _fresh(tmp_path / "run")
    (output / "provenance.jsonl").unlink(missing_ok=True)
    manifest_path = output / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest.pop("provenance_run_id", None)
    manifest_path.write_text(json.dumps(manifest))
    wave_before = (output / "wave.json").read_bytes()

    run(_args(output, resume=True))

    assert not (output / "provenance.jsonl").exists()
    assert "provenance_run_id" not in json.loads(manifest_path.read_text())
    assert (output / "wave.json").read_bytes() == wave_before

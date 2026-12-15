import copy
import hashlib
import json
from pathlib import Path

import pytest

from edgar_study.frontier.identity import SCHEMA_VERSION
from edgar_study.frontier.journals import replay

ROOT = Path(__file__).resolve().parents[3]
MANUAL = ROOT / "experiments" / "manual-trials.jsonl"
PARETO = ROOT / "experiments" / "pareto-equations.jsonl"

ROW_KEYS = {
    "schema_version",
    "source",
    "source_file_sha256",
    "source_line",
    "source_record_id",
    "equation",
    "initial",
    "parameter_names",
    "parameters",
    "complexity",
    "trial",
    "control",
    "run",
    "node",
    "probe",
    "observations",
    "provenance",
}
OBSERVATION_KEYS = {"evidence_id", "label", "metric", "value", "source_field"}
UNKNOWN_PROVENANCE = {
    "evaluator_id": None,
    "candidate_id": None,
    "run_id": None,
    "fit_attempt_id": None,
    "dataset_id": None,
    "split_id": None,
    "protocol_id": None,
    "independence_claimed": False,
}


def _manual_row(**overrides):
    row = {
        "trial": 1,
        "equation": "b + a*cos(theta)",
        "initial": {"b": 0.3, "a": 1.0},
        "parameters": 2,
        "complexity": 2.5,
        "refit_mse": 3.0,
        "training_mse": 2.9,
    }
    row.update(overrides)
    return row


def _pareto_row(**overrides):
    row = {
        "run": "run-a",
        "node": "idea-1",
        "probe": [0, 1],
        "equation": "b + a*cos(theta)",
        "initial": {"b": 0.3, "a": 1.0},
        "parameters": 2,
        "complexity": 2.5,
        "recorded_mse": 3.0,
        "refit_mse": 2.9,
    }
    row.update(overrides)
    return row


def _write_lines(path, lines):
    path.write_text("".join(f"{line}\n" for line in lines))
    return path


def _write_rows(path, rows):
    return _write_lines(path, [json.dumps(row) for row in rows])


def _source_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def _observations(row):
    return {observation["label"]: observation for observation in row["observations"]}


def test_manual_journal_replays_all_tracked_rows():
    rows = replay(MANUAL, "manual")
    source = _source_rows(MANUAL)

    assert len(rows) == 79
    assert [row["source_line"] for row in rows] == list(range(1, 80))
    assert {row["source"] for row in rows} == {"manual"}
    assert {row["source_file_sha256"] for row in rows} == {hashlib.sha256(MANUAL.read_bytes()).hexdigest()}
    assert len({row["source_record_id"] for row in rows}) == 79
    for row, expected in zip(rows, source, strict=True):
        assert set(row) == ROW_KEYS
        assert row["schema_version"] == SCHEMA_VERSION
        assert type(row["schema_version"]) is int
        assert row["equation"] == expected["equation"]
        assert row["initial"] == expected["initial"]
        assert list(row["initial"]) == list(expected["initial"])
        assert row["parameter_names"] == list(expected["initial"])
        assert row["parameters"] == expected["parameters"]
        assert row["complexity"] == expected["complexity"]
        assert row["trial"] == expected["trial"]
        assert row["control"] == expected.get("control", False)
        assert row["run"] is None
        assert row["node"] is None
        assert row["probe"] is None
        assert row["provenance"] == UNKNOWN_PROVENANCE
        assert [item["label"] for item in row["observations"]] == ["refit", "training"]
        for observation in row["observations"]:
            assert set(observation) == OBSERVATION_KEYS
            assert observation["metric"] == "mse"
        observations = _observations(row)
        assert observations["refit"]["source_field"] == "refit_mse"
        assert observations["refit"]["value"] == expected["refit_mse"]
        assert observations["training"]["source_field"] == "training_mse"
        assert observations["training"]["value"] == expected["training_mse"]
    assert [row["trial"] for row in rows if row["control"]] == [1, 7]
    evidence_ids = [item["evidence_id"] for row in rows for item in row["observations"]]
    assert len(evidence_ids) == 158
    assert len(set(evidence_ids)) == 158


def test_pareto_journal_replays_all_tracked_rows():
    rows = replay(PARETO, "pareto")
    source = _source_rows(PARETO)

    assert len(rows) == 68
    assert [row["source_line"] for row in rows] == list(range(1, 69))
    assert {row["source"] for row in rows} == {"pareto"}
    assert {row["source_file_sha256"] for row in rows} == {hashlib.sha256(PARETO.read_bytes()).hexdigest()}
    assert len({row["source_record_id"] for row in rows}) == 68
    for row, expected in zip(rows, source, strict=True):
        assert set(row) == ROW_KEYS
        assert row["schema_version"] == SCHEMA_VERSION
        assert type(row["schema_version"]) is int
        assert row["equation"] == expected["equation"]
        assert row["initial"] == expected["initial"]
        assert list(row["initial"]) == list(expected["initial"])
        assert row["parameter_names"] == list(expected["initial"])
        assert row["parameters"] == expected["parameters"]
        assert row["complexity"] == expected["complexity"]
        assert row["trial"] is None
        assert row["control"] is None
        assert row["run"] == expected["run"]
        assert row["node"] == expected["node"]
        assert row["probe"] == expected["probe"]
        assert row["provenance"] == UNKNOWN_PROVENANCE
        assert [item["label"] for item in row["observations"]] == ["recorded", "refit"]
        for observation in row["observations"]:
            assert set(observation) == OBSERVATION_KEYS
            assert observation["metric"] == "mse"
        observations = _observations(row)
        assert observations["recorded"]["source_field"] == "recorded_mse"
        assert observations["recorded"]["value"] == expected["recorded_mse"]
        assert observations["refit"]["source_field"] == "refit_mse"
        assert observations["refit"]["value"] == expected["refit_mse"]
    evidence_ids = [item["evidence_id"] for row in rows for item in row["observations"]]
    assert len(evidence_ids) == 136
    assert len(set(evidence_ids)) == 136


def test_tracked_repeated_candidates_keep_distinct_source_records():
    manual_rows = replay(MANUAL, "manual")
    assert manual_rows[23]["trial"] == 24
    assert manual_rows[53]["trial"] == 54
    assert manual_rows[23]["equation"] == manual_rows[53]["equation"]
    assert manual_rows[23]["source_record_id"] != manual_rows[53]["source_record_id"]
    assert (
        _observations(manual_rows[23])["refit"]["value"] != _observations(manual_rows[53])["refit"]["value"]
    )

    pareto_rows = replay(PARETO, "pareto")
    first, repeated = pareto_rows[1], pareto_rows[22]
    assert (first["source_line"], repeated["source_line"]) == (2, 23)
    assert first["equation"] == repeated["equation"]
    assert first["initial"] == repeated["initial"]
    assert first["parameter_names"] == repeated["parameter_names"]
    assert first["source_record_id"] != repeated["source_record_id"]
    assert (first["run"], first["node"], first["probe"]) != (
        repeated["run"],
        repeated["node"],
        repeated["probe"],
    )
    assert _observations(first)["recorded"]["value"] != _observations(repeated)["recorded"]["value"]
    assert _observations(first)["refit"]["value"] == _observations(repeated)["refit"]["value"]
    assert _observations(first)["refit"]["evidence_id"] != _observations(repeated)["refit"]["evidence_id"]


def test_replay_is_stable_across_locations_and_repeats(tmp_path):
    for source, tracked in (("manual", MANUAL), ("pareto", PARETO)):
        copied = tmp_path / "elsewhere" / f"copy-{source}.jsonl"
        copied.parent.mkdir(parents=True, exist_ok=True)
        copied.write_bytes(tracked.read_bytes())
        assert replay(copied, source) == replay(tracked, source) == replay(copied, source)


def test_identical_source_lines_are_distinct_observations(tmp_path):
    path = _write_lines(tmp_path / "manual.jsonl", [json.dumps(_manual_row())] * 2)
    rows = replay(path, "manual")

    assert len(rows) == 2
    assert [row["source_line"] for row in rows] == [1, 2]
    assert rows[0]["equation"] == rows[1]["equation"]
    assert rows[0]["initial"] == rows[1]["initial"]
    assert rows[0]["source_record_id"] != rows[1]["source_record_id"]
    evidence_ids = [item["evidence_id"] for row in rows for item in row["observations"]]
    assert len(set(evidence_ids)) == 4


def test_equal_recorded_and_refit_values_stay_separate(tmp_path):
    path = _write_rows(tmp_path / "pareto.jsonl", [_pareto_row(recorded_mse=2.5, refit_mse=2.5)])
    rows = replay(path, "pareto")

    assert [(item["label"], item["value"]) for item in rows[0]["observations"]] == [
        ("recorded", 2.5),
        ("refit", 2.5),
    ]
    assert rows[0]["observations"][0]["evidence_id"] != rows[0]["observations"][1]["evidence_id"]


def test_initial_parameter_order_is_preserved_and_significant(tmp_path):
    first = _write_rows(tmp_path / "first.jsonl", [_manual_row(initial={"z": 1.0, "a": 2.0})])
    second = _write_rows(tmp_path / "second.jsonl", [_manual_row(initial={"a": 2.0, "z": 1.0})])

    first_rows = replay(first, "manual")
    second_rows = replay(second, "manual")

    assert list(first_rows[0]["initial"]) == ["z", "a"]
    assert first_rows[0]["parameter_names"] == ["z", "a"]
    assert list(second_rows[0]["initial"]) == ["a", "z"]
    assert second_rows[0]["parameter_names"] == ["a", "z"]
    assert first_rows[0]["source_record_id"] != second_rows[0]["source_record_id"]


def test_provenance_stays_explicitly_unknown(tmp_path):
    manual = replay(_write_rows(tmp_path / "manual.jsonl", [_manual_row()]), "manual")
    pareto = replay(_write_rows(tmp_path / "pareto.jsonl", [_pareto_row()]), "pareto")

    assert manual[0]["provenance"] == UNKNOWN_PROVENANCE
    assert pareto[0]["provenance"] == UNKNOWN_PROVENANCE
    assert pareto[0]["run"] == "run-a"
    assert pareto[0]["provenance"]["run_id"] is None


def test_only_whitelisted_fields_are_emitted(tmp_path):
    row = _manual_row(
        provider_payload={"token": "sentinel-secret"},
        raw_response="sentinel-secret",
        example_parameters=[9.0, 9.0],
    )
    rows = replay(_write_rows(tmp_path / "manual.jsonl", [row]), "manual")

    assert set(rows[0]) == ROW_KEYS
    assert "sentinel-secret" not in json.dumps(rows)
    assert "provider_payload" not in json.dumps(rows)
    assert "example_parameters" not in rows[0]


def test_optional_recorded_count_and_control_default(tmp_path):
    manual = _manual_row()
    del manual["parameters"], manual["complexity"]
    pareto = _pareto_row()
    del pareto["parameters"], pareto["complexity"]

    manual_rows = replay(_write_rows(tmp_path / "manual.jsonl", [manual]), "manual")
    pareto_rows = replay(_write_rows(tmp_path / "pareto.jsonl", [pareto]), "pareto")

    assert manual_rows[0]["control"] is False
    assert manual_rows[0]["parameters"] == 2
    assert manual_rows[0]["complexity"] is None
    assert pareto_rows[0]["parameters"] == 2
    assert pareto_rows[0]["complexity"] is None


def test_blank_lines_do_not_shift_source_lines(tmp_path):
    path = tmp_path / "manual.jsonl"
    lines = [
        json.dumps(_manual_row(trial=1)),
        "",
        json.dumps(_manual_row(trial=2)),
    ]
    _write_lines(path, lines)

    assert [row["source_line"] for row in replay(path, "manual")] == [1, 3]


@pytest.mark.parametrize("text", ["", "\n\n"])
def test_empty_journal_replays_to_no_rows(tmp_path, text):
    path = tmp_path / "empty.jsonl"
    path.write_text(text)
    assert replay(path, "manual") == []


def test_unknown_source_is_rejected(tmp_path):
    path = _write_rows(tmp_path / "manual.jsonl", [_manual_row()])
    with pytest.raises(ValueError):
        replay(path, "seed")
    with pytest.raises(ValueError):
        replay(path, "MANUAL")


def test_missing_file_is_rejected(tmp_path):
    with pytest.raises(OSError):
        replay(tmp_path / "missing.jsonl", "manual")


def test_malformed_second_line_reports_its_line(tmp_path):
    path = _write_lines(
        tmp_path / "manual.jsonl", [json.dumps(_manual_row()), json.dumps(_manual_row(trial=2))]
    )
    malformed = _manual_row(trial=3)
    del malformed["equation"]
    path.write_text(path.read_text() + json.dumps(malformed) + "\n")

    with pytest.raises(ValueError, match="line 3"):
        replay(path, "manual")


def _without(row, key):
    changed = copy.deepcopy(row)
    del changed[key]
    return changed


def test_malformed_rows_are_rejected(tmp_path):
    manual = _manual_row()
    pareto = _pareto_row()
    cases = [
        ("manual", "{not json"),
        ("manual", "[]"),
        ("manual", json.dumps(_without(manual, "trial"))),
        ("manual", json.dumps(_manual_row(trial=0))),
        ("manual", json.dumps(_manual_row(trial=True))),
        ("manual", json.dumps(_manual_row(trial="1"))),
        ("manual", json.dumps(_manual_row(control="yes"))),
        ("manual", json.dumps(_without(manual, "equation"))),
        ("manual", json.dumps(_manual_row(equation=""))),
        ("manual", json.dumps(_manual_row(equation="   "))),
        ("manual", json.dumps(_manual_row(equation=7))),
        ("manual", json.dumps(_without(manual, "initial"))),
        ("manual", json.dumps(_manual_row(initial={}, parameters=0))),
        ("manual", json.dumps(_manual_row(initial=[], parameters=0))),
        ("manual", json.dumps(_manual_row(initial={"b": "x"}, parameters=1))),
        ("manual", json.dumps(_manual_row(initial={"b": True}, parameters=1))),
        ("manual", json.dumps(_manual_row(initial={"b": float("inf")}, parameters=1))),
        ("manual", json.dumps(_manual_row(parameters=3))),
        ("manual", json.dumps(_manual_row(parameters=True))),
        ("manual", json.dumps(_manual_row(complexity=-1.0))),
        ("manual", json.dumps(_manual_row(complexity="2.5"))),
        ("manual", json.dumps(_without(manual, "refit_mse"))),
        ("manual", json.dumps(_manual_row(refit_mse=-1.0))),
        ("manual", json.dumps(_manual_row(refit_mse=True))),
        ("manual", json.dumps(_manual_row(refit_mse=float("nan")))),
        ("manual", json.dumps(_manual_row(refit_mse=10**400))),
        ("manual", json.dumps(_without(manual, "training_mse"))),
        ("pareto", json.dumps(_without(pareto, "run"))),
        ("pareto", json.dumps(_pareto_row(run=""))),
        ("pareto", json.dumps(_pareto_row(run=1))),
        ("pareto", json.dumps(_without(pareto, "node"))),
        ("pareto", json.dumps(_pareto_row(node=""))),
        ("pareto", json.dumps(_without(pareto, "probe"))),
        ("pareto", json.dumps(_pareto_row(probe=[0]))),
        ("pareto", json.dumps(_pareto_row(probe=[0, 1, 2]))),
        ("pareto", json.dumps(_pareto_row(probe=[-1, 1]))),
        ("pareto", json.dumps(_pareto_row(probe=[0, 0]))),
        ("pareto", json.dumps(_pareto_row(probe=[True, 1]))),
        ("pareto", json.dumps(_pareto_row(probe=[0, 1.5]))),
        ("pareto", json.dumps(_pareto_row(probe="0,1"))),
        ("pareto", json.dumps(_without(pareto, "recorded_mse"))),
        ("pareto", json.dumps(_pareto_row(recorded_mse=float("inf")))),
        ("pareto", json.dumps(_without(pareto, "refit_mse"))),
        ("pareto", json.dumps(_pareto_row(refit_mse="2.9"))),
    ]
    for index, (source, line) in enumerate(cases):
        path = _write_lines(tmp_path / f"bad{index}.jsonl", [line])
        with pytest.raises(ValueError):
            replay(path, source)

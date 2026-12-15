import hashlib
import json

import pytest

from edgar_study.frontier.identity import SCHEMA_VERSION, fingerprint
from edgar_study.frontier.wave_evidence import replay_wave

SECRETS = (
    "SECRET_SEED_LABEL",
    "SECRET_SEED_TEXT",
    "SECRET_SEED_RAW",
    "SECRET_EPISODE_PROMPT",
    "SECRET_IDEA_TEXT",
    "SECRET_TURN_INSTRUCTION",
    "SECRET_RAW_REPLY",
    "SECRET_PROPOSAL_RAW",
    "SECRET_KEY",
    "SECRET_CANDIDATE_ID",
    "SECRET_ERROR",
    "SECRET_INVALID_ERROR",
    "SECRET_FIT_ERROR",
    "SECRET_RAW_PROPOSAL_STRING",
    "SECRET_CONFIRMATION",
    "SECRET_SELECTION",
    "SECRET_SHORTLIST_EQUATION",
    "SECRET_DATASET_SHA",
    "SECRET_ACTIVE_LABEL",
    "SECRET_ACTIVE_PROMPT",
)

IGNORED_NUMBERS = ("987001", "987002", "987003", "987004", "987005", "987006", "987007", "987008", "987009")


def _write(tmp_path, wave):
    path = tmp_path / "wave.json"
    path.write_text(json.dumps(wave), encoding="utf-8")
    return path


def _rich_wave():
    return {
        "version": 4,
        "status": "complete",
        "dataset_sha256": "SECRET_DATASET_SHA",
        "baseline_exploration": {"mse": 987010.0, "score": 987010.0},
        "confirmation": [{"node": "idea-1", "outcome": "SECRET_CONFIRMATION", "metrics": {"mse": 987011.0}}],
        "selection": {"winner": "SECRET_SELECTION", "metrics": {"idea-1": {"mse": 987012.0}}},
        "locked": {"idea-1": {"mse": 987013.0}},
        "shortlist": {"idea-1": {"equation": "SECRET_SHORTLIST_EQUATION", "exploration": {"mse": 987014.0}}},
        "config": {
            "seed_ideas": [
                {
                    "node": "seed-P1",
                    "label": "SECRET_SEED_LABEL",
                    "text": "SECRET_SEED_TEXT",
                    "raw_reply": "SECRET_SEED_RAW",
                    "equation": "b + a*cos(theta)",
                    "initial": {"b": 2, "a": 1},
                },
                {
                    "node": "seed-P2",
                    "equation": "b + a*sin(theta)",
                    "initial": {"a": 1, "b": 2},
                },
            ]
        },
        "seed_metrics": {
            "seed-P1": {
                "mse": 0.25,
                "score": 987001.0,
                "training_mse": 987002.0,
                "example_parameters": [987003.0],
                "angle_mse": [987004.0],
            },
            "seed-P2": {"mse": 0.5, "score": 987001.0},
        },
        "episodes": [
            {
                "node": "idea-1",
                "parents": ["double_gaussian", "seed-P1"],
                "prompt": "SECRET_EPISODE_PROMPT",
                "idea": {"text": "SECRET_IDEA_TEXT"},
                "turns": [{"instruction": "SECRET_TURN_INSTRUCTION", "reply": "SECRET_RAW_REPLY"}],
                "candidates": [
                    {
                        "proposal": {
                            "equation": "b + a*cos(theta)",
                            "initial": {"b": 1, "a": 2},
                            "raw_reply": "SECRET_PROPOSAL_RAW",
                            "api_key": "SECRET_KEY",
                        },
                        "status": "fitted",
                        "candidate_id": "SECRET_CANDIDATE_ID",
                        "error": "SECRET_ERROR",
                        "metrics": {
                            "mse": 0.125,
                            "score": 987005.0,
                            "example_parameters": [987006.0],
                        },
                    },
                    {
                        "proposal": {"equation": "b + a*cos(theta)", "initial": {"b": 1, "a": 2}},
                        "status": "fitted",
                        "metrics": {"mse": 0.75},
                    },
                    {
                        "proposal": {"equation": "a*log(theta) + b", "initial": {"b": 1, "a": 1}},
                        "status": "invalid",
                        "reason_code": "unsupported_operator",
                        "error": "SECRET_INVALID_ERROR",
                        "metrics": {"mse": 987007.0},
                    },
                    {
                        "proposal": {
                            "equation": "b + a*exp(60*sin(theta))",
                            "initial": {"b": 7, "a": 1},
                        },
                        "equation": "b + a*exp(60*sin(theta))",
                        "status": "fit_failed",
                        "error": "SECRET_FIT_ERROR",
                        "metrics": {"mse": 987008.0},
                    },
                    {"proposal": "SECRET_RAW_PROPOSAL_STRING", "status": "invalid"},
                ],
            },
            {
                "node": "idea-1",
                "parents": ["seed-P1"],
                "candidates": [
                    {
                        "proposal": {"equation": "b + a*cos(theta)", "initial": {"b": 1, "a": 2}},
                        "status": "duplicate",
                        "metrics": {"mse": 987009.0},
                    }
                ],
            },
        ],
    }


def _summary(rows):
    return [
        (
            row["batch"],
            row["index"],
            row["node"],
            row["status"],
            row["equation"],
            row["initials"],
            row["parents"],
            row["exploration_mse"],
        )
        for row in rows
    ]


def test_replay_projects_seeds_and_episode_candidates_without_dedup_or_leaks(tmp_path):
    path = _write(tmp_path, _rich_wave())

    rows = replay_wave(path)

    assert _summary(rows) == [
        (0, 1, "seed-P1", "fitted", "b + a*cos(theta)", [["b", 2], ["a", 1]], [], 0.25),
        (0, 2, "seed-P2", "fitted", "b + a*sin(theta)", [["a", 1], ["b", 2]], [], 0.5),
        (
            1,
            1,
            "idea-1",
            "fitted",
            "b + a*cos(theta)",
            [["b", 1], ["a", 2]],
            ["double_gaussian", "seed-P1"],
            0.125,
        ),
        (
            1,
            2,
            "idea-1",
            "fitted",
            "b + a*cos(theta)",
            [["b", 1], ["a", 2]],
            ["double_gaussian", "seed-P1"],
            0.75,
        ),
        (
            1,
            3,
            "idea-1",
            "invalid",
            "a*log(theta) + b",
            [["b", 1], ["a", 1]],
            ["double_gaussian", "seed-P1"],
            None,
        ),
        (
            1,
            4,
            "idea-1",
            "fit_failed",
            "b + a*exp(60*sin(theta))",
            [["b", 7], ["a", 1]],
            ["double_gaussian", "seed-P1"],
            None,
        ),
        (1, 5, "idea-1", "invalid", None, None, ["double_gaussian", "seed-P1"], None),
        (2, 1, "idea-1", "duplicate", "b + a*cos(theta)", [["b", 1], ["a", 2]], ["seed-P1"], None),
    ]
    assert rows[2]["equation"] == rows[3]["equation"] == rows[7]["equation"]
    assert rows[2]["observation_id"] != rows[3]["observation_id"] != rows[7]["observation_id"]
    assert [row["location"] for row in rows] == [
        ["config", "seed_ideas", 0],
        ["config", "seed_ideas", 1],
        ["episodes", 0, "candidates", 0],
        ["episodes", 0, "candidates", 1],
        ["episodes", 0, "candidates", 2],
        ["episodes", 0, "candidates", 3],
        ["episodes", 0, "candidates", 4],
        ["episodes", 1, "candidates", 0],
    ]

    source_sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
    expected_keys = {
        "schema_version",
        "observation_id",
        "source_sha256",
        "location",
        "run_id",
        "candidate_id",
        "attempt_id",
        "wave_status",
        "status",
        "node",
        "batch",
        "index",
        "equation",
        "initials",
        "parents",
        "exploration_mse",
        "complete",
    }
    for row in rows:
        assert set(row) == expected_keys
        assert row["schema_version"] == SCHEMA_VERSION
        assert row["source_sha256"] == source_sha256
        assert row["observation_id"] == fingerprint(
            "wave_source_observation",
            {"source_sha256": source_sha256, "location": row["location"]},
        )
        assert row["run_id"] is None
        assert row["candidate_id"] is None
        assert row["attempt_id"] is None
        assert row["wave_status"] == "complete"
        assert row["complete"] is True

    exported = json.dumps(rows, sort_keys=True)
    assert not any(secret in exported for secret in SECRETS)
    assert not any(number in exported for number in IGNORED_NUMBERS)
    assert "987010" not in exported and "987011" not in exported
    assert "987012" not in exported and "987013" not in exported and "987014" not in exported
    assert replay_wave(path) == rows


def test_interrupted_wave_with_active_probe_is_incomplete_and_invents_no_attempt(tmp_path):
    wave = _rich_wave()
    wave["status"] = "exploring"
    wave["planned_batches"] = 3
    wave["active_probe"] = {
        "batch": 3,
        "node": "idea-next",
        "label": "SECRET_ACTIVE_LABEL",
        "prompt": "SECRET_ACTIVE_PROMPT",
    }
    wave["episodes"] = wave["episodes"][:1]

    rows = replay_wave(_write(tmp_path, wave))

    assert [(row["batch"], row["index"]) for row in rows] == [
        (0, 1),
        (0, 2),
        (1, 1),
        (1, 2),
        (1, 3),
        (1, 4),
        (1, 5),
    ]
    assert all(row["complete"] is False for row in rows)
    assert [row["wave_status"] for row in rows] == ["exploring"] * len(rows)
    exported = json.dumps(rows, sort_keys=True)
    assert "SECRET_ACTIVE_LABEL" not in exported
    assert "SECRET_ACTIVE_PROMPT" not in exported
    assert "idea-next" not in exported


def test_inherited_seed_without_recorded_metrics_is_not_invented_as_fitted(tmp_path):
    wave = {
        "version": 4,
        "status": "exploring",
        "config": {
            "seed_ideas": [
                {"node": "seed-P1", "equation": "b + a*cos(theta)", "initial": {"b": 2, "a": 1}},
                {"node": "seed-P2", "equation": "b + a*sin(theta)", "initial": {"a": 1, "b": 2}},
            ]
        },
        "seed_metrics": {"seed-P1": {"mse": 0.25}},
        "episodes": [],
    }

    rows = replay_wave(_write(tmp_path, wave))

    assert _summary(rows) == [
        (0, 1, "seed-P1", "fitted", "b + a*cos(theta)", [["b", 2], ["a", 1]], [], 0.25),
        (0, 2, "seed-P2", None, "b + a*sin(theta)", [["a", 1], ["b", 2]], [], None),
    ]
    assert [row["wave_status"] for row in rows] == ["exploring", "exploring"]
    assert [row["complete"] for row in rows] == [False, False]

    del wave["seed_metrics"]
    other = tmp_path / "again"
    other.mkdir()
    rows = replay_wave(_write(other, wave))
    assert [row["status"] for row in rows] == [None, None]
    assert [row["exploration_mse"] for row in rows] == [None, None]


def test_fitted_candidate_without_recorded_mse_keeps_status_without_inventing_mse(tmp_path):
    wave = {
        "version": 4,
        "status": "exploring",
        "episodes": [
            {
                "node": "idea-1",
                "parents": [],
                "candidates": [
                    {
                        "proposal": {"equation": "b + a*cos(theta)", "initial": {"b": 1, "a": 2}},
                        "status": "fitted",
                    },
                    {
                        "equation": "b + a*sin(theta)",
                        "metrics": {"mse": 987015.0},
                    },
                ],
            }
        ],
    }

    rows = replay_wave(_write(tmp_path, wave))

    assert _summary(rows) == [
        (1, 1, "idea-1", "fitted", "b + a*cos(theta)", [["b", 1], ["a", 2]], [], None),
        (1, 2, "idea-1", None, "b + a*sin(theta)", None, [], None),
    ]
    assert [row["wave_status"] for row in rows] == ["exploring", "exploring"]
    assert [row["complete"] for row in rows] == [False, False]
    assert "987015" not in json.dumps(rows)


@pytest.mark.parametrize(
    ("stored_status", "wave_status", "has_active_probe", "expected_complete"),
    [
        ("complete", "complete", False, True),
        ("exploration_complete", "exploration_complete", False, True),
        ("complete", "complete", True, False),
        ("exploration_complete", "exploration_complete", True, False),
        ("exploring", "exploring", False, False),
        ("exploring", "exploring", True, False),
        ("request_budget_exhausted", "request_budget_exhausted", False, False),
        ("request_budget_exhausted", "request_budget_exhausted", True, False),
        ("confirming", "confirming", False, False),
        ("no_fitted_equations", "no_fitted_equations", False, False),
        (None, None, False, False),
        (123, None, False, False),
    ],
)
def test_wave_status_is_preserved_separately_and_complete_requires_terminal_status(
    tmp_path, stored_status, wave_status, has_active_probe, expected_complete
):
    wave = {
        "version": 4,
        "config": {
            "seed_ideas": [{"node": "seed-P1", "equation": "b + a*cos(theta)", "initial": {"b": 2, "a": 1}}]
        },
        "seed_metrics": {"seed-P1": {"mse": 0.25}},
        "episodes": [
            {
                "node": "idea-1",
                "parents": [],
                "candidates": [
                    {
                        "proposal": {"equation": "b + a*sin(theta)", "initial": {"b": 1, "a": 2}},
                        "status": "fit_failed",
                        "metrics": {"mse": 987016.0},
                    }
                ],
            }
        ],
    }
    if stored_status is not None:
        wave["status"] = stored_status
    if has_active_probe:
        wave["active_probe"] = {"batch": 2, "node": "idea-next"}

    rows = replay_wave(_write(tmp_path, wave))

    assert [row["wave_status"] for row in rows] == [wave_status, wave_status]
    assert [row["status"] for row in rows] == ["fitted", "fit_failed"]
    assert [row["complete"] for row in rows] == [expected_complete, expected_complete]
    assert "987016" not in json.dumps(rows)


@pytest.mark.parametrize(
    "wave",
    [
        {},
        {"version": 3},
        {"version": 5},
        {"version": "4"},
        {"version": 4.0},
        {"version": True},
        {"version": None},
        [],
        "wave",
    ],
)
def test_replay_rejects_unsupported_wave_versions(tmp_path, wave):
    path = _write(tmp_path, wave)

    with pytest.raises(ValueError, match="unsupported wave version"):
        replay_wave(path)

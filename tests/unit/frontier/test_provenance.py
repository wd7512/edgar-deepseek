import copy
import hashlib
import json

import pytest

from edgar_study.datasets import TRIAL_SEED
from edgar_study.frontier.identity import SCHEMA_VERSION, candidate_id, fingerprint
from edgar_study.frontier.provenance import EVALUATOR_VERSION, records, run_metadata

FIT_PROTOCOL = "warm_multistart_v3"
METRIC = {
    "name": "mse",
    "version": 1,
    "stage": "exploration",
    "held_out_field": "mse",
    "training_field": "training_mse",
    "trial_seed": TRIAL_SEED,
}
SECRETS = (
    "SECRET_PROMPT",
    "SECRET_KEY",
    "SECRET_GRAPH_TEXT",
    "SECRET_SEED_TEXT",
    "SECRET_SEED_LABEL",
    "SECRET_DATASET_SHA",
    "SECRET_TOP_PROMPT",
    "SECRET_EPISODE_PROMPT_1",
    "SECRET_EPISODE_PROMPT_2",
    "SECRET_IDEA_TEXT",
    "SECRET_TURN",
    "SECRET_REPLY",
    "SECRET_PROPOSAL_RAW",
    "SECRET_SOURCE_CANDIDATE_ID",
    "SECRET_ERROR",
    "SECRET_INVALID_ERROR",
    "SECRET_FIT_ERROR",
    "SECRET_RAW_PROPOSAL_STRING",
    "SECRET_ACTIVE_NODE",
    "SECRET_ACTIVE_LABEL",
    "SECRET_ACTIVE_PROMPT",
    "SECRET_CONFIRMATION",
    "SECRET_SELECTION",
    "SECRET_LOCKED",
    "SECRET_SHORTLIST",
)
IGNORED_NUMBERS = tuple(str(987001 + offset) for offset in range(15))


def _manifest():
    return {
        "evaluator": EVALUATOR_VERSION,
        "dataset_sha256": "d" * 64,
        "discovery_partition_seed": 881,
        "exploration_cells": [987001, 2, 3],
        "confirmation_cells": [987002, 4],
        "provider": "go",
        "model": "test-model-v1",
        "seed": 7,
        "batches": 2,
        "waves": 3,
        "k": 4,
        "patience": 5,
        "max_requests": 10,
        "starts": 5,
        "fitter": "lm-bounded",
        "fit_protocol": FIT_PROTOCOL,
        "fit_budget_ms": 5.0,
        "max_iter": 2000,
        "complexity_score": False,
        "exploration_only": True,
        "spawn": "double-gaussian",
        "idea_source": "generated",
        "new_probability": 0.8,
        "temperature": None,
        "rank_bias": None,
        "finalize": False,
        "graph": [
            {
                "node": "root-1",
                "text": "SECRET_GRAPH_TEXT",
                "equation": "b + a*cos(theta)",
                "initial": {"b": 1, "a": 2},
            }
        ],
        "seed_ideas": [
            {
                "node": "seed-P1",
                "text": "SECRET_SEED_TEXT",
                "equation": "b + a*cos(theta)",
                "initial": {"b": 2, "a": 1},
            }
        ],
        "prompt": "SECRET_PROMPT",
        "api_key": "SECRET_KEY",
        "raw_cells_array": [987003],
    }


def _wave():
    return {
        "version": 4,
        "status": "exploration_complete",
        "exploration_only": True,
        "evaluator": EVALUATOR_VERSION,
        "fit_protocol": FIT_PROTOCOL,
        "dataset_sha256": "SECRET_DATASET_SHA",
        "prompt": "SECRET_TOP_PROMPT",
        "baseline_exploration": {"mse": 987010.0},
        "confirmation": [{"node": "idea-1", "outcome": "SECRET_CONFIRMATION", "metrics": {"mse": 987011.0}}],
        "selection": {"winner": "SECRET_SELECTION", "metrics": {"idea-1": {"mse": 987012.0}}},
        "locked": {"idea-1": {"mse": 987013.0, "outcome": "SECRET_LOCKED"}},
        "shortlist": {"idea-1": {"equation": "SECRET_SHORTLIST", "exploration": {"mse": 987014.0}}},
        "confirmation_baseline": {"mse": 987015.0},
        "config": {
            "exploration_only": True,
            "seed_ideas": [
                {
                    "node": "seed-P1",
                    "label": "SECRET_SEED_LABEL",
                    "text": "SECRET_SEED_TEXT",
                    "equation": "b + a*cos(theta)",
                    "initial": {"b": 2, "a": 1},
                },
                {"node": "seed-P2", "equation": "b + a*sin(theta)", "initial": {"c": 3, "a": 1}},
            ],
        },
        "seed_metrics": {
            "seed-P1": {
                "mse": 0.25,
                "training_mse": 0.2,
                "score": 987001.0,
                "example_parameters": [987002.0],
            }
        },
        "active_probe": {
            "batch": 99,
            "node": "SECRET_ACTIVE_NODE",
            "label": "SECRET_ACTIVE_LABEL",
            "prompt": "SECRET_ACTIVE_PROMPT",
        },
        "episodes": [
            {
                "node": "idea-1",
                "parents": ["double_gaussian", "seed-P1"],
                "prompt": "SECRET_EPISODE_PROMPT_1",
                "image_seed": 41,
                "idea": {"text": "SECRET_IDEA_TEXT"},
                "turns": [{"instruction": "SECRET_TURN", "reply": "SECRET_REPLY"}],
                "candidates": [
                    {
                        "proposal": {
                            "equation": "b + a*cos(theta)",
                            "initial": {"b": 1, "a": 2},
                            "raw_reply": "SECRET_PROPOSAL_RAW",
                            "api_key": "SECRET_KEY",
                        },
                        "status": "fitted",
                        "candidate_id": "SECRET_SOURCE_CANDIDATE_ID",
                        "error": "SECRET_ERROR",
                        "metrics": {
                            "mse": 0.125,
                            "training_mse": 0.25,
                            "score": 987003.0,
                            "example_parameters": [987004.0],
                            "angle_mse": [987005.0],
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
                        "metrics": {"mse": 987006.0},
                    },
                    {
                        "proposal": {"equation": "b + a*cos(theta)", "initial": {"b": 9, "a": 2}},
                        "status": "duplicate",
                        "metrics": {"mse": 987007.0},
                    },
                    {
                        "proposal": {"equation": "b + a*exp(60*sin(theta))", "initial": {"b": 7, "a": 1}},
                        "status": "fit_failed",
                        "error": "SECRET_FIT_ERROR",
                        "metrics": {"mse": 987008.0},
                    },
                    {"proposal": "SECRET_RAW_PROPOSAL_STRING", "status": "invalid"},
                ],
            },
            {
                "node": "idea-2",
                "parents": [],
                "prompt": "SECRET_EPISODE_PROMPT_2",
                "image_seed": 42,
                "candidates": [
                    {
                        "proposal": {"equation": "c + a*sin(theta)", "initial": {"a": 1, "c": 3}},
                        "status": "fitted",
                        "metrics": {"mse": 0.5, "training_mse": 0.45},
                    }
                ],
            },
        ],
    }


def _attempts(rows):
    return [row for row in rows if row["kind"] == "attempt"]


def _evaluations(rows):
    return [row for row in rows if row["kind"] == "evaluation"]


def _no_lists(value):
    return (
        all(not isinstance(item, (list, tuple)) and _no_lists(item) for item in value.values())
        if isinstance(value, dict)
        else True
    )


def test_run_metadata_fingerprints_components_and_redacts_raw_values():
    manifest = _manifest()
    meta = run_metadata(manifest, "abc123rev")

    assert EVALUATOR_VERSION == "frontier-grammar-v1"
    assert meta["schema_version"] == SCHEMA_VERSION
    assert meta["kind"] == "run_metadata"
    assert meta["revision"] == "abc123rev"
    assert meta["evaluator"] == EVALUATOR_VERSION
    assert meta["evaluator_id"] == fingerprint("evaluator", {"evaluator": EVALUATOR_VERSION})
    assert meta["metric"] == METRIC
    assert meta["metric_id"] == fingerprint("metric", METRIC)
    assert meta["trial_seed"] == TRIAL_SEED
    assert meta["dataset_sha256"] == "d" * 64
    assert meta["dataset_id"] == fingerprint("dataset", {"dataset_sha256": "d" * 64})
    assert meta["discovery_partition_seed"] == 881
    assert meta["partition_id"] == fingerprint(
        "dataset_partition",
        {
            "discovery_partition_seed": 881,
            "exploration_cells": [987001, 2, 3],
            "confirmation_cells": [987002, 4],
        },
    )
    expected_fit = {
        "fit_protocol": FIT_PROTOCOL,
        "fitter": "lm-bounded",
        "starts": 5,
        "max_iter": 2000,
        "fit_budget_ms": 5.0,
        "complexity_score": False,
    }
    expected_budget = {"batches": 2, "waves": 3, "k": 4, "patience": 5, "max_requests": 10}
    expected_policy = {
        "exploration_only": True,
        "spawn": "double-gaussian",
        "idea_source": "generated",
        "new_probability": 0.8,
        "temperature": None,
        "rank_bias": None,
        "finalize": False,
    }
    assert meta["fit"] == expected_fit
    assert meta["fit_settings_id"] == fingerprint("fit_settings", expected_fit)
    assert meta["model"] == "test-model-v1" and meta["provider"] == "go"
    assert meta["model_id"] == fingerprint("model", {"model": "test-model-v1", "provider": "go"})
    assert meta["seed"] == 7
    assert meta["budget"] == expected_budget
    assert meta["budget_id"] == fingerprint("budget", expected_budget)
    assert meta["policy"] == expected_policy
    assert meta["policy_id"] == fingerprint("policy", expected_policy)
    assert isinstance(meta["root_snapshot_id"], str) and len(meta["root_snapshot_id"]) == 64

    exported = json.dumps(meta, sort_keys=True)
    assert not any(secret in exported for secret in SECRETS[:4])
    assert not any(number in exported for number in IGNORED_NUMBERS[:3])
    assert _no_lists(meta)
    assert run_metadata(copy.deepcopy(manifest), "abc123rev") == meta

    def changed(mutate):
        copied = copy.deepcopy(manifest)
        mutate(copied)
        return run_metadata(copied, "abc123rev")

    assert changed(lambda m: m.update(model="other"))["model_id"] != meta["model_id"]
    assert changed(lambda m: m.update(exploration_cells=[1, 2]))["partition_id"] != meta["partition_id"]
    assert (
        changed(lambda m: m["seed_ideas"][0].update(text="other"))["root_snapshot_id"]
        != meta["root_snapshot_id"]
    )
    for key, value in (("fitter", "adam"), ("fit_protocol", "train_only_v4")):
        changed_meta = changed(lambda m, k=key, v=value: m.update({k: v}))
        assert changed_meta["evaluator_id"] == meta["evaluator_id"]
        assert changed_meta["fit_settings_id"] != meta["fit_settings_id"]

    reordered_initial = changed(lambda m: m["seed_ideas"][0].update(initial={"a": 1, "b": 2}))
    assert reordered_initial["root_snapshot_id"] != meta["root_snapshot_id"]
    reordered_entry = changed(
        lambda m: m["seed_ideas"].__setitem__(0, dict(reversed(list(m["seed_ideas"][0].items()))))
    )
    assert reordered_entry["root_snapshot_id"] == meta["root_snapshot_id"]


def test_run_metadata_unknown_components_are_none_not_fabricated():
    meta = run_metadata({"fit_protocol": FIT_PROTOCOL, "fitter": "lm-bounded"}, None)

    assert meta["evaluator"] is None and meta["evaluator_id"] is None
    assert meta["fit"] == {"fit_protocol": FIT_PROTOCOL, "fitter": "lm-bounded"}
    assert meta["fit_settings_id"] is not None
    assert meta["trial_seed"] == TRIAL_SEED
    assert meta["metric"] == METRIC and meta["metric_id"] == fingerprint("metric", METRIC)
    assert meta["budget"] == meta["policy"] == {}
    unknown = (
        "revision",
        "dataset_sha256",
        "dataset_id",
        "discovery_partition_seed",
        "partition_id",
        "model",
        "provider",
        "model_id",
        "seed",
        "budget_id",
        "policy_id",
        "root_snapshot_id",
    )
    assert all(meta[key] is None for key in unknown)


@pytest.mark.parametrize("manifest,revision", [([], None), ("x", None), ({}, 123), ({}, ["rev"])])
def test_run_metadata_rejects_bad_inputs(manifest, revision):
    with pytest.raises(ValueError):
        run_metadata(manifest, revision)


def test_records_seed_roots_then_candidates_with_linked_evaluations():
    rows = records(_wave(), "run-1")
    attempts, evaluations = _attempts(rows), _evaluations(rows)

    assert [row["kind"] for row in rows] == [
        "attempt",
        "evaluation",
        "attempt",
        "attempt",
        "evaluation",
        "attempt",
        "evaluation",
        "attempt",
        "attempt",
        "attempt",
        "attempt",
        "attempt",
        "evaluation",
    ]
    assert all(row["schema_version"] == SCHEMA_VERSION and row["run_id"] == "run-1" for row in rows)
    assert len({row["record_id"] for row in rows}) == len(rows)
    for attempt in attempts:
        expected_id = fingerprint("attempt", {"run_id": "run-1", "location": attempt["location"]})
        assert attempt["attempt_id"] == attempt["record_id"] == expected_id
        assert attempt["evaluator"] == EVALUATOR_VERSION
    for evaluation in evaluations:
        assert evaluation["record_id"] == fingerprint(
            "evaluation", {"run_id": "run-1", "attempt_id": evaluation["attempt_id"]}
        )
        assert evaluation["stage"] == "exploration"

    assert [(r["source"], r["batch"], r["index"], r["node"], r["status"]) for r in attempts] == [
        ("seed_root", 0, 1, "seed-P1", "fitted"),
        ("seed_root", 0, 2, "seed-P2", None),
        ("candidate", 1, 1, "idea-1", "fitted"),
        ("candidate", 1, 2, "idea-1", "fitted"),
        ("candidate", 1, 3, "idea-1", "invalid"),
        ("candidate", 1, 4, "idea-1", "duplicate"),
        ("candidate", 1, 5, "idea-1", "fit_failed"),
        ("candidate", 1, 6, "idea-1", "invalid"),
        ("candidate", 2, 1, "idea-2", "fitted"),
    ]
    assert [r["equation"] for r in attempts] == [
        "b + a*cos(theta)",
        "b + a*sin(theta)",
        "b + a*cos(theta)",
        "b + a*cos(theta)",
        None,
        "b + a*cos(theta)",
        "b + a*exp(60*sin(theta))",
        None,
        "c + a*sin(theta)",
    ]
    assert attempts[0]["initial"] == [["b", 2], ["a", 1]] and attempts[0]["parameters"] == ["b", "a"]
    assert attempts[0]["candidate_id"] == candidate_id("b + a*cos(theta)", EVALUATOR_VERSION, ["b", "a"])
    assert attempts[1]["candidate_id"] == candidate_id("b + a*sin(theta)", EVALUATOR_VERSION, ["c", "a"])
    assert attempts[0]["parents"] == []
    assert attempts[0]["prompt_sha256"] is None and attempts[0]["image_seed"] is None
    assert attempts[2]["prompt_sha256"] == hashlib.sha256(b"SECRET_EPISODE_PROMPT_1").hexdigest()
    assert attempts[2]["image_seed"] == 41
    assert attempts[2]["parents"] == ["double_gaussian", "seed-P1"]
    assert attempts[2]["initial"] == [["b", 1], ["a", 2]]
    assert attempts[8]["prompt_sha256"] == hashlib.sha256(b"SECRET_EPISODE_PROMPT_2").hexdigest()
    assert attempts[8]["image_seed"] == 42

    repeated = candidate_id("b + a*cos(theta)", EVALUATOR_VERSION, ["b", "a"])
    assert (
        attempts[2]["candidate_id"] == attempts[3]["candidate_id"] == attempts[5]["candidate_id"] == repeated
    )
    assert attempts[6]["candidate_id"] == candidate_id(
        "b + a*exp(60*sin(theta))", EVALUATOR_VERSION, ["b", "a"]
    )
    assert attempts[2]["record_id"] != attempts[3]["record_id"]
    assert attempts[4]["candidate_id"] is attempts[7]["candidate_id"] is None
    assert attempts[7]["initial"] is attempts[7]["parameters"] is None

    linked = (attempts[0], attempts[2], attempts[3], attempts[8])
    assert [e["attempt_id"] for e in evaluations] == [a["record_id"] for a in linked]
    assert [e["candidate_id"] for e in evaluations] == [a["candidate_id"] for a in linked]
    assert [e["measurements"] for e in evaluations] == [
        [
            {"label": "held_out_mse", "metric": "mse", "value": 0.25},
            {"label": "training_mse", "metric": "training_mse", "value": 0.2},
        ],
        [
            {"label": "held_out_mse", "metric": "mse", "value": 0.125},
            {"label": "training_mse", "metric": "training_mse", "value": 0.25},
        ],
        [{"label": "held_out_mse", "metric": "mse", "value": 0.75}],
        [
            {"label": "held_out_mse", "metric": "mse", "value": 0.5},
            {"label": "training_mse", "metric": "training_mse", "value": 0.45},
        ],
    ]


def test_records_are_deterministic_and_prefix_stable_when_episodes_are_appended():
    wave = _wave()
    full = records(wave, "run-1")

    for count in (1, 0):
        truncated = copy.deepcopy(wave)
        truncated["episodes"] = truncated["episodes"][:count]
        prefix = records(truncated, "run-1")
        assert full[: len(prefix)] == prefix
    assert records(copy.deepcopy(wave), "run-1") == full

    without_probe = copy.deepcopy(wave)
    del without_probe["active_probe"]
    assert records(without_probe, "run-1") == full


def test_records_redact_raw_content_and_exclude_other_cohorts():
    rows = records(_wave(), "run-1")
    exported = json.dumps(rows, sort_keys=True)

    assert not any(secret in exported for secret in SECRETS)
    assert not any(number in exported for number in IGNORED_NUMBERS)
    assert "a*log(theta) + b" not in exported
    for key in ('"prompt":', '"proposal":', '"error":', '"raw_reply":'):
        assert key not in exported
    assert {row["kind"] for row in rows} == {"attempt", "evaluation"}
    assert all(row.get("stage", "exploration") == "exploration" for row in rows)


def test_records_do_not_fabricate_evaluator_metrics_or_evaluations():
    wave = {
        "version": 4,
        "exploration_only": True,
        "fit_protocol": FIT_PROTOCOL,
        "config": {
            "seed_ideas": [{"node": "seed-P1", "equation": "b + a*cos(theta)", "initial": {"b": 2, "a": 1}}]
        },
        "seed_metrics": {"seed-P1": {"training_mse": 0.3}},
        "episodes": [
            {
                "node": "idea-1",
                "parents": [],
                "candidates": [
                    {
                        "proposal": {"equation": "b + a*cos(theta)", "initial": {"b": 1, "a": 2}},
                        "status": "fitted",
                        "metrics": {"training_mse": 987001.0},
                    },
                    {
                        "proposal": {"equation": "b + a*sin(theta)", "initial": {"b": 1, "a": 2}},
                        "status": "fitted",
                        "metrics": {"mse": 0.9, "training_mse": "987002"},
                    },
                ],
            }
        ],
    }

    rows = records(wave, "run-2")
    attempts, evaluations = _attempts(rows), _evaluations(rows)

    assert all(row["candidate_id"] is None and row["evaluator"] is None for row in attempts)
    assert [r["equation"] for r in attempts] == [
        "b + a*cos(theta)",
        "b + a*cos(theta)",
        "b + a*sin(theta)",
    ]
    assert attempts[0]["status"] == "fitted"
    assert [e["attempt_id"] for e in evaluations] == [attempts[2]["record_id"]]
    assert evaluations[0]["candidate_id"] is None
    assert evaluations[0]["measurements"] == [{"label": "held_out_mse", "metric": "mse", "value": 0.9}]
    exported = json.dumps(rows)
    assert "987001" not in exported and "987002" not in exported


@pytest.mark.parametrize(
    "wave",
    [
        {},
        {"version": 3, "exploration_only": True},
        {"version": 5, "exploration_only": True},
        {"version": "4", "exploration_only": True},
        {"version": 4.0, "exploration_only": True},
        {"version": True, "exploration_only": True},
        [],
        "wave",
    ],
)
def test_records_reject_unsupported_wave_versions(wave):
    with pytest.raises(ValueError, match="unsupported wave version"):
        records(wave, "run-1")


def test_records_reject_bad_run_id_and_ignore_non_exploration_cohorts():
    for run_id in ("", None, 123):
        with pytest.raises(ValueError):
            records(_wave(), run_id)

    wave = _wave()
    wave["exploration_only"] = False
    wave["config"]["exploration_only"] = False
    assert records(wave, "run-1") == records(_wave(), "run-1")

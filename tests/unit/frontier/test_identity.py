import math

import pytest

from edgar_study.frontier.identity import SCHEMA_VERSION, candidate_id, fingerprint, validate_schema


def test_fingerprint_is_deterministic_and_ignores_dict_key_order():
    payload = {"b": {"y": 2, "x": 1}, "a": [1, 2]}
    reordered = {"a": [1, 2], "b": {"x": 1, "y": 2}}
    assert fingerprint("kind", payload) == fingerprint("kind", reordered)


def test_fingerprint_separates_kind_and_payload():
    assert fingerprint("one", {"a": 1}) != fingerprint("two", {"a": 1})
    assert fingerprint("kind", {"a": 1}) != fingerprint("kind", {"a": 2})
    assert fingerprint("kind", {"a": 1}) != fingerprint("kind", {"a": 1, "b": 2})


def test_fingerprint_preserves_list_order_and_value_types():
    assert fingerprint("kind", {"a": [1, 2]}) != fingerprint("kind", {"a": [2, 1]})
    assert fingerprint("kind", {"a": 1}) != fingerprint("kind", {"a": "1"})
    assert fingerprint("kind", {"a": 1}) != fingerprint("kind", {"a": True})
    assert fingerprint("kind", {"a": None}) != fingerprint("kind", {"a": 0})


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_fingerprint_rejects_non_finite_floats(value):
    with pytest.raises(ValueError):
        fingerprint("kind", {"a": value})
    with pytest.raises(ValueError):
        fingerprint("kind", {"a": [value]})
    with pytest.raises(ValueError):
        fingerprint("kind", {"a": {"nested": value}})


@pytest.mark.parametrize(
    "payload",
    [
        {1: "x"},
        {True: "x"},
        {None: "x"},
        {"a": {2: "x"}},
        {"a": [{3: "x"}]},
    ],
)
def test_fingerprint_rejects_non_string_keys(payload):
    with pytest.raises(ValueError):
        fingerprint("kind", payload)


@pytest.mark.parametrize("payload", [[1, 2], "x", 1, None])
def test_fingerprint_rejects_non_dict_payload(payload):
    with pytest.raises(ValueError):
        fingerprint("kind", payload)


def test_candidate_id_is_none_for_unknown_evaluator():
    assert candidate_id("a+b", None, ["a", "b"]) is None
    assert candidate_id("a+b", "", ["a", "b"]) is None
    assert candidate_id("a+b", "   ", ["a", "b"]) is None


def test_candidate_id_v1_reference_vector():
    result = candidate_id("a+b", "evaluator-v1", ["a", "b"])
    assert result == "74636ec4b0b170d716c43c9cae570de1422db450c858e387eb14e198c702cf78"


def test_candidate_id_uses_exact_expression_text():
    base = candidate_id("a+b", "evaluator-v1", ["a", "b"])
    assert candidate_id("a + b", "evaluator-v1", ["a", "b"]) != base
    assert candidate_id("A+b", "evaluator-v1", ["a", "b"]) != base
    assert candidate_id("a+b ", "evaluator-v1", ["a", "b"]) != base


def test_candidate_id_uses_explicit_evaluator_and_ordered_parameters():
    base = candidate_id("a+b", "evaluator-v1", ["a", "b"])
    assert candidate_id("a+b", "evaluator-v2", ["a", "b"]) != base
    assert candidate_id("a+b", "evaluator-v1", ["b", "a"]) != base
    assert candidate_id("a+b", "evaluator-v1", ["a", "b", "b"]) != base
    assert candidate_id("a+b", "evaluator-v1", []) != base


def test_validate_schema_accepts_current_version():
    assert validate_schema({"schema_version": SCHEMA_VERSION}) is None
    assert validate_schema({"schema_version": 1, "other": "ignored"}) is None


@pytest.mark.parametrize(
    "record",
    [
        {},
        {"other": 1},
        {"schema_version": 0},
        {"schema_version": 2},
        {"schema_version": -1},
        {"schema_version": "1"},
        {"schema_version": 1.0},
        {"schema_version": True},
        {"schema_version": False},
        {"schema_version": None},
    ],
)
def test_validate_schema_rejects_missing_or_unsupported_versions(record):
    with pytest.raises(ValueError):
        validate_schema(record)


@pytest.mark.parametrize("record", [[("schema_version", 1)], "schema_version=1", 1, None])
def test_validate_schema_rejects_non_dict_records(record):
    with pytest.raises(ValueError):
        validate_schema(record)

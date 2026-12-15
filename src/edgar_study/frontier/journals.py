"""Replay tracked legacy journals as versioned evidence rows."""

import hashlib
import json
import math
from pathlib import Path

from edgar_study.frontier.identity import SCHEMA_VERSION, fingerprint

_MANUAL_OBSERVATIONS = (("refit_mse", "refit"), ("training_mse", "training"))
_PARETO_OBSERVATIONS = (("recorded_mse", "recorded"), ("refit_mse", "refit"))


def _fail(source, line, message):
    raise ValueError(f"{source} line {line}: {message}")


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _required(record, field, source, line):
    if field not in record:
        _fail(source, line, f"missing {field}")
    return record[field]


def _finite_number(value, field, source, line):
    try:
        finite = _is_number(value) and math.isfinite(value)
    except OverflowError:
        finite = False
    if not finite:
        _fail(source, line, f"{field} must be a finite number")
    return value


def _mse_value(record, field, source, line):
    value = _finite_number(_required(record, field, source, line), field, source, line)
    if value < 0:
        _fail(source, line, f"{field} must be non-negative")
    return float(value)


def _initial_values(record, source, line):
    value = _required(record, "initial", source, line)
    if not isinstance(value, dict) or not value:
        _fail(source, line, "initial must be a non-empty object")
    for name, item in value.items():
        if not isinstance(name, str) or not name:
            _fail(source, line, "initial parameter names must be non-empty strings")
        _finite_number(item, f"initial[{name!r}]", source, line)
    return dict(value)


def _parameter_count(record, initial, source, line):
    if "parameters" not in record:
        return len(initial)
    value = record["parameters"]
    if not _is_int(value):
        _fail(source, line, "parameters must be an integer")
    if value != len(initial):
        _fail(source, line, f"parameters must equal the {len(initial)} initial values")
    return value


def _complexity(record, source, line):
    if "complexity" not in record:
        return None
    value = _finite_number(record["complexity"], "complexity", source, line)
    if value < 0:
        _fail(source, line, "complexity must be non-negative")
    return value


def _manual_locator(record, source, line):
    trial = _required(record, "trial", source, line)
    if not _is_int(trial) or trial < 1:
        _fail(source, line, "trial must be a positive integer")
    control = record.get("control", False)
    if not isinstance(control, bool):
        _fail(source, line, "control must be a boolean")
    return {"trial": trial, "control": control, "run": None, "node": None, "probe": None}


def _pareto_locator(record, source, line):
    run = _required(record, "run", source, line)
    if not isinstance(run, str) or not run.strip():
        _fail(source, line, "run must be a non-empty string")
    node = _required(record, "node", source, line)
    if not isinstance(node, str) or not node.strip():
        _fail(source, line, "node must be a non-empty string")
    probe = _required(record, "probe", source, line)
    if not isinstance(probe, list) or len(probe) != 2 or any(not _is_int(item) for item in probe):
        _fail(source, line, "probe must be a pair of integers")
    if probe[0] < 0 or probe[1] < 1:
        _fail(source, line, "probe must be [non-negative batch, positive candidate]")
    return {"trial": None, "control": None, "run": run, "node": node, "probe": list(probe)}


def _provenance():
    return {
        "evaluator_id": None,
        "candidate_id": None,
        "run_id": None,
        "fit_attempt_id": None,
        "dataset_id": None,
        "split_id": None,
        "protocol_id": None,
        "independence_claimed": False,
    }


def replay(path: Path, source: str) -> list[dict]:
    """Replay one legacy journal as evidence rows, without fitting or merging records."""
    if source not in ("manual", "pareto"):
        raise ValueError(f"unknown journal source {source!r}; expected 'manual' or 'pareto'")
    data = Path(path).read_bytes()
    source_file_sha256 = hashlib.sha256(data).hexdigest()
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"{source} journal is not valid UTF-8") from exc
    rows = []
    for line_number, raw in enumerate(text.splitlines(), 1):
        if not raw.strip():
            continue
        try:
            record = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{source} line {line_number}: invalid JSON") from exc
        if not isinstance(record, dict):
            _fail(source, line_number, "expected a JSON object")
        equation = _required(record, "equation", source, line_number)
        if not isinstance(equation, str) or not equation.strip():
            _fail(source, line_number, "equation must be a non-empty string")
        initial = _initial_values(record, source, line_number)
        parameters = _parameter_count(record, initial, source, line_number)
        complexity = _complexity(record, source, line_number)
        if source == "manual":
            locator = _manual_locator(record, source, line_number)
            specifications = _MANUAL_OBSERVATIONS
        else:
            locator = _pareto_locator(record, source, line_number)
            specifications = _PARETO_OBSERVATIONS
        semantics = [
            {
                "label": label,
                "metric": "mse",
                "value": _mse_value(record, field, source, line_number),
                "source_field": field,
            }
            for field, label in specifications
        ]
        fields = {
            "source": source,
            "source_line": line_number,
            "equation": equation,
            "initial": initial,
            "parameter_names": list(initial),
            "parameters": parameters,
            "complexity": complexity,
            **locator,
        }
        source_record_id = fingerprint("source_record", {**fields, "observations": semantics})
        observations = [
            {
                "evidence_id": fingerprint(
                    "mse_evidence", {"source_record_id": source_record_id, **semantic}
                ),
                **semantic,
            }
            for semantic in semantics
        ]
        rows.append(
            {
                "schema_version": SCHEMA_VERSION,
                **fields,
                "source_file_sha256": source_file_sha256,
                "source_record_id": source_record_id,
                "observations": observations,
                "provenance": _provenance(),
            }
        )
    return rows

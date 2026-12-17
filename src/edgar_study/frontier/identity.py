import hashlib
import json

SCHEMA_VERSION = 1


def _validate_value(value: object) -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError("payload keys must be strings")
            _validate_value(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _validate_value(item)
    elif value is None or isinstance(value, (str, bool, int, float)):
        return
    else:
        raise ValueError(f"unsupported payload value type: {type(value).__name__}")


def canonical_json(value: object) -> str:
    """Encode versioned evidence with deterministic object order and finite numbers."""
    _validate_value(value)
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def fingerprint(kind: str, payload: dict) -> str:
    """Return a deterministic SHA256 fingerprint of a payload under a domain kind."""
    if not isinstance(kind, str):
        raise ValueError("kind must be a string")
    if not isinstance(payload, dict):
        raise ValueError("payload must be a dict")
    envelope = {"kind": kind, "payload": payload, "schema_version": SCHEMA_VERSION}
    canonical = canonical_json(envelope)
    return hashlib.sha256(b"edgar-deepseek.identity\x00" + canonical.encode("utf-8")).hexdigest()


def candidate_id(expression: str, evaluator: str | None, parameters: list[str]) -> str | None:
    """Return an identity for a candidate, or None when the evaluator is unknown."""
    if not isinstance(evaluator, str) or not evaluator.strip():
        return None
    if not isinstance(expression, str):
        raise ValueError("expression must be a string")
    if not isinstance(parameters, list) or any(not isinstance(name, str) for name in parameters):
        raise ValueError("parameters must be a list of strings")
    return fingerprint(
        "candidate",
        {"expression": expression, "evaluator": evaluator, "parameters": list(parameters)},
    )


def validate_schema(record: dict) -> None:
    """Require a record to carry the current integer schema version."""
    if not isinstance(record, dict):
        raise ValueError("record must be a dict")
    version = record.get("schema_version")
    if isinstance(version, bool) or not isinstance(version, int) or version != SCHEMA_VERSION:
        raise ValueError(f"unsupported or missing schema_version: {version!r}")

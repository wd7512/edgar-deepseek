"""Append-only JSONL sidecar holding the committed records of one run."""

import json
import os
import uuid
from pathlib import Path

from edgar_study.frontier.identity import SCHEMA_VERSION, validate_schema
from edgar_study.frontier.identity import canonical_json as _canonical

_HEADER_KEYS = {"schema_version", "kind", "run_id", "metadata"}


def _parse_line(raw, line_number):
    if not raw.endswith(b"\n"):
        raise ValueError(f"line {line_number}: incomplete line without a trailing newline")
    if not raw.strip():
        raise ValueError(f"line {line_number}: blank line")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"line {line_number}: not valid UTF-8") from exc
    try:
        value = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"line {line_number}: invalid JSON: {exc.msg}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"line {line_number}: expected a JSON object")
    return value


def _validate_header(record, metadata_canonical):
    validate_schema(record)
    if set(record) != _HEADER_KEYS:
        raise ValueError(f"malformed run header keys: {sorted(record)}")
    if record["kind"] != "run":
        raise ValueError(f"malformed run header kind: {record['kind']!r}")
    run_id = record["run_id"]
    if not isinstance(run_id, str) or not run_id:
        raise ValueError(f"malformed run header run_id: {run_id!r}")
    metadata = record["metadata"]
    if not isinstance(metadata, dict):
        raise ValueError("malformed run header metadata: expected an object")
    if _canonical(metadata) != metadata_canonical:
        raise ValueError("run header metadata does not match the supplied header")
    return run_id


def _record_id(record):
    if "record_id" not in record:
        raise ValueError("record is missing record_id")
    record_id = record["record_id"]
    if isinstance(record_id, bool) or not isinstance(record_id, (str, int)):
        raise ValueError(f"record_id must be a string or integer: {record_id!r}")
    if isinstance(record_id, str) and not record_id:
        raise ValueError("record_id must not be empty")
    return record_id


def _validate_record(record, run_id, seen_record_ids):
    validate_schema(record)
    kind = record.get("kind")
    if not isinstance(kind, str) or not kind:
        raise ValueError(f"record kind must be a non-empty string: {kind!r}")
    if record.get("run_id") != run_id:
        raise ValueError("record run_id does not match this run")
    record_id = _record_id(record)
    if record_id in seen_record_ids:
        raise ValueError(f"duplicate record_id: {record_id!r}")
    seen_record_ids.add(record_id)
    return _canonical(record)


class Sidecar:
    """A JSONL sidecar for one run, used under the existing single-writer run lock.

    A fresh sidecar is created exclusively and starts with a ``run`` header
    carrying a new ``run_id``. A resumed sidecar keeps that ``run_id`` and
    requires the supplied header metadata to match the stored header exactly.
    """

    def __init__(self, path: Path, *, resume: bool, header: dict):
        """Create a fresh sidecar, or open and validate an existing one for resume."""
        if not isinstance(header, dict):
            raise ValueError("header must be a dict")
        self._metadata_canonical = _canonical(header)
        self.path = Path(path)
        if resume:
            self.run_id = self._resume()
        else:
            self.run_id = uuid.uuid4().hex
            self._create()

    def _create(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        header = {
            "schema_version": SCHEMA_VERSION,
            "kind": "run",
            "run_id": self.run_id,
            "metadata": json.loads(self._metadata_canonical),
        }
        line = (_canonical(header) + "\n").encode("utf-8")
        with self.path.open("xb") as stream:
            stream.write(line)
            stream.flush()
            os.fsync(stream.fileno())

    def _read_header(self, stream):
        first = stream.readline()
        if not first:
            raise ValueError("sidecar is empty: missing run header")
        return _validate_header(_parse_line(first, 1), self._metadata_canonical)

    def _resume(self):
        with self.path.open("rb") as stream:
            run_id = self._read_header(stream)
            seen_record_ids = set()
            for line_number, raw in enumerate(stream, 2):
                record = _parse_line(raw, line_number)
                _validate_record(record, run_id, seen_record_ids)
        return run_id

    def _existing_prefix_length(self, records):
        with self.path.open("rb") as stream:
            run_id = self._read_header(stream)
            if run_id != self.run_id:
                raise ValueError("run header run_id does not match this sidecar")
            seen_record_ids = set()
            count = 0
            for line_number, raw in enumerate(stream, 2):
                record = _parse_line(raw, line_number)
                existing_canonical = _validate_record(record, self.run_id, seen_record_ids)
                if count >= len(records):
                    raise ValueError("sidecar is ahead of the supplied records")
                if existing_canonical != _canonical(records[count]):
                    raise ValueError(
                        f"line {line_number}: existing record conflicts with the supplied records"
                    )
                count += 1
            return count

    def reconcile(self, records: list[dict]) -> int:
        """Append the missing tail of ``records`` after verifying the existing prefix.

        ``records`` is the complete, ordered list of committed records for this
        run. The records already in the sidecar must be an exact prefix of it;
        only the missing tail is appended and fsynced. Returns the number of
        records appended.
        """
        if not isinstance(records, (list, tuple)):
            raise ValueError("records must be a list of dicts")
        seen_record_ids = set()
        for record in records:
            if not isinstance(record, dict):
                raise ValueError("each record must be a dict")
            _validate_record(record, self.run_id, seen_record_ids)
        existing = self._existing_prefix_length(records)
        tail = records[existing:]
        if not tail:
            return 0
        with self.path.open("ab") as stream:
            for record in tail:
                stream.write((_canonical(record) + "\n").encode("utf-8"))
            stream.flush()
            os.fsync(stream.fileno())
        return len(tail)

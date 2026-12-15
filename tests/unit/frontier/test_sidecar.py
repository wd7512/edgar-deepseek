import json
import uuid

import pytest

from edgar_study.frontier.sidecar import Sidecar

HEADER = {"model": "test-model", "seed": 7, "nested": {"flag": True, "values": [1, 2]}}


def _record(run_id, record_id, **extra):
    return {
        "schema_version": 1,
        "kind": "candidate",
        "run_id": run_id,
        "record_id": record_id,
        **extra,
    }


def _records(run_id, count=3):
    return [
        _record(run_id, f"r{i}", value=i, label=f"café-{i}", nested={"items": [i, float(i)]})
        for i in range(1, count + 1)
    ]


def _lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _header_line(path):
    return _lines(path)[0]


def _rewrite(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def test_fresh_creates_header_line_with_uuid_and_exact_metadata(tmp_path):
    path = tmp_path / "run.jsonl"
    sidecar = Sidecar(path, resume=False, header=HEADER)

    assert sidecar.path == path
    assert sidecar.run_id == uuid.UUID(sidecar.run_id).hex
    assert uuid.UUID(sidecar.run_id).version == 4
    text = path.read_text(encoding="utf-8")
    assert text.endswith("\n")
    assert _lines(path) == [
        {
            "schema_version": 1,
            "kind": "run",
            "run_id": sidecar.run_id,
            "metadata": HEADER,
        }
    ]


def test_fresh_refuses_to_overwrite_an_existing_file(tmp_path):
    path = tmp_path / "run.jsonl"
    Sidecar(path, resume=False, header=HEADER)
    before = path.read_bytes()

    with pytest.raises(FileExistsError):
        Sidecar(path, resume=False, header=HEADER)

    assert path.read_bytes() == before


def test_fresh_rejects_a_non_dict_or_non_json_header_without_creating_the_file(tmp_path):
    for header in (["x"], {"seed": float("nan")}, {1: "x"}):
        path = tmp_path / "run.jsonl"
        with pytest.raises(ValueError):
            Sidecar(path, resume=False, header=header)
        assert not path.exists()
        path.unlink(missing_ok=True)


def test_fresh_creates_missing_parent_directories(tmp_path):
    path = tmp_path / "nested" / "run.jsonl"
    sidecar = Sidecar(path, resume=False, header=HEADER)

    assert _header_line(path)["run_id"] == sidecar.run_id


def test_resume_requires_an_existing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        Sidecar(tmp_path / "missing.jsonl", resume=True, header=HEADER)


def test_resume_keeps_the_run_id_and_requires_exact_header_metadata(tmp_path):
    path = tmp_path / "run.jsonl"
    created = Sidecar(path, resume=False, header=HEADER)

    resumed = Sidecar(
        path,
        resume=True,
        header={"nested": {"values": [1, 2], "flag": True}, "seed": 7, "model": "test-model"},
    )
    assert resumed.run_id == created.run_id

    for header in ({**HEADER, "seed": 8}, {**HEADER, "extra": 1}, {"model": "test-model"}):
        with pytest.raises(ValueError):
            Sidecar(path, resume=True, header=header)


def test_reconcile_appends_the_complete_record_list_after_the_header(tmp_path):
    path = tmp_path / "run.jsonl"
    sidecar = Sidecar(path, resume=False, header=HEADER)
    records = _records(sidecar.run_id)

    assert sidecar.reconcile(records) == 3

    text = path.read_text(encoding="utf-8")
    assert text.endswith("\n")
    assert _lines(path) == [
        {"schema_version": 1, "kind": "run", "run_id": sidecar.run_id, "metadata": HEADER},
        *records,
    ]


def test_reconcile_appends_only_the_missing_tail_and_is_idempotent(tmp_path):
    path = tmp_path / "run.jsonl"
    sidecar = Sidecar(path, resume=False, header=HEADER)
    records = _records(sidecar.run_id)

    assert sidecar.reconcile(records[:2]) == 2
    after_two = path.read_bytes()
    assert sidecar.reconcile(records) == 1
    assert path.read_bytes().startswith(after_two)
    after_all = path.read_bytes()

    assert sidecar.reconcile(records) == 0
    assert path.read_bytes() == after_all
    assert _lines(path)[1:] == records


def test_restart_after_a_missing_suffix_appends_only_that_suffix(tmp_path):
    path = tmp_path / "run.jsonl"
    created = Sidecar(path, resume=False, header=HEADER)
    records = _records(created.run_id)
    created.reconcile(records)

    complete_lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    truncated = "".join(complete_lines[:3])
    path.write_text(truncated, encoding="utf-8")

    resumed = Sidecar(path, resume=True, header=HEADER)
    assert resumed.run_id == created.run_id
    assert resumed.reconcile(records) == 1

    text = path.read_text(encoding="utf-8")
    assert text.startswith(truncated)
    assert [json.loads(line) for line in text.splitlines()][1:] == records


def test_two_fresh_runs_get_distinct_run_ids_and_independent_files(tmp_path):
    first_path = tmp_path / "first.jsonl"
    second_path = tmp_path / "second.jsonl"
    first = Sidecar(first_path, resume=False, header=HEADER)
    second = Sidecar(second_path, resume=False, header=HEADER)

    assert first.run_id != second.run_id
    first_records = _records(first.run_id, count=1)
    second_records = _records(second.run_id, count=2)
    first.reconcile(first_records)
    second.reconcile(second_records)

    assert _lines(first_path)[1:] == first_records
    assert _header_line(first_path)["run_id"] == first.run_id
    assert _lines(second_path)[1:] == second_records
    assert _header_line(second_path)["run_id"] == second.run_id


def test_reconcile_empty_list_on_a_header_only_file_is_a_noop(tmp_path):
    path = tmp_path / "run.jsonl"
    sidecar = Sidecar(path, resume=False, header=HEADER)
    before = path.read_bytes()

    assert sidecar.reconcile([]) == 0
    assert path.read_bytes() == before


def test_reconcile_rejects_a_conflicting_existing_record_without_appending(tmp_path):
    path = tmp_path / "run.jsonl"
    sidecar = Sidecar(path, resume=False, header=HEADER)
    records = _records(sidecar.run_id)
    sidecar.reconcile(records[:2])

    rows = _lines(path)
    rows[2]["value"] = 999
    _rewrite(path, rows)
    before = path.read_bytes()

    with pytest.raises(ValueError):
        sidecar.reconcile(records)

    assert path.read_bytes() == before


def test_reconcile_rejects_when_the_existing_file_is_ahead_of_the_records(tmp_path):
    path = tmp_path / "run.jsonl"
    sidecar = Sidecar(path, resume=False, header=HEADER)
    records = _records(sidecar.run_id)
    sidecar.reconcile(records)
    before = path.read_bytes()

    with pytest.raises(ValueError):
        sidecar.reconcile(records[:1])
    with pytest.raises(ValueError):
        sidecar.reconcile([])

    assert path.read_bytes() == before


def test_reconcile_rejects_a_truncated_existing_tail_without_appending(tmp_path):
    path = tmp_path / "run.jsonl"
    sidecar = Sidecar(path, resume=False, header=HEADER)
    records = _records(sidecar.run_id)
    sidecar.reconcile(records[:1])
    with path.open("ab") as stream:
        stream.write(b'{"schema_version":1,"kind":"candidate","run_id":')
    before = path.read_bytes()

    with pytest.raises(ValueError):
        sidecar.reconcile(records)

    assert path.read_bytes() == before


def test_reconcile_accepts_the_same_records_with_different_json_formatting(tmp_path):
    path = tmp_path / "run.jsonl"
    sidecar = Sidecar(path, resume=False, header=HEADER)
    records = _records(sidecar.run_id)
    sidecar.reconcile(records[:2])

    rows = _lines(path)
    reformatted = [dict(reversed(list(row.items()))) for row in rows]
    _rewrite(path, reformatted)
    before = path.read_bytes()

    resumed = Sidecar(path, resume=True, header=HEADER)
    assert resumed.reconcile(records[:2]) == 0
    assert path.read_bytes() == before
    assert resumed.reconcile(records) == 1
    assert _lines(path)[1:] == records


def test_reconcile_distinguishes_int_and_float_values_in_the_existing_prefix(tmp_path):
    path = tmp_path / "run.jsonl"
    sidecar = Sidecar(path, resume=False, header=HEADER)
    records = [_record(sidecar.run_id, "r1", value=1)]
    sidecar.reconcile(records)

    rows = _lines(path)
    rows[1]["value"] = 1.0
    _rewrite(path, rows)
    before = path.read_bytes()

    with pytest.raises(ValueError):
        sidecar.reconcile(records)
    assert path.read_bytes() == before


@pytest.mark.parametrize(
    "mutate",
    [
        lambda record: record.update(run_id="another-run"),
        lambda record: record.update(schema_version=2),
        lambda record: record.pop("record_id"),
        lambda record: record.update(record_id=""),
        lambda record: record.pop("kind"),
        lambda record: record.update(value=float("nan")),
    ],
)
def test_reconcile_rejects_an_invalid_record_without_appending(tmp_path, mutate):
    path = tmp_path / "run.jsonl"
    sidecar = Sidecar(path, resume=False, header=HEADER)
    records = _records(sidecar.run_id, count=2)
    mutate(records[1])
    before = path.read_bytes()

    with pytest.raises(ValueError):
        sidecar.reconcile(records)

    assert path.read_bytes() == before


def test_reconcile_rejects_duplicate_record_ids_without_appending(tmp_path):
    path = tmp_path / "run.jsonl"
    sidecar = Sidecar(path, resume=False, header=HEADER)
    records = _records(sidecar.run_id, count=2)
    records[1]["record_id"] = records[0]["record_id"]
    before = path.read_bytes()

    with pytest.raises(ValueError):
        sidecar.reconcile(records)

    assert path.read_bytes() == before


def test_reconcile_rejects_a_non_dict_record_without_appending(tmp_path):
    path = tmp_path / "run.jsonl"
    sidecar = Sidecar(path, resume=False, header=HEADER)
    before = path.read_bytes()

    with pytest.raises(ValueError):
        sidecar.reconcile(["not-a-record"])

    assert path.read_bytes() == before


def test_integer_record_ids_are_accepted_and_must_be_unique(tmp_path):
    path = tmp_path / "run.jsonl"
    sidecar = Sidecar(path, resume=False, header=HEADER)
    records = [_record(sidecar.run_id, 1), _record(sidecar.run_id, 2)]

    assert sidecar.reconcile(records) == 2
    assert _lines(path)[1:] == records

    duplicate = tmp_path / "duplicate.jsonl"
    other = Sidecar(duplicate, resume=False, header=HEADER)
    with pytest.raises(ValueError):
        other.reconcile([_record(other.run_id, 1), _record(other.run_id, 1)])


@pytest.mark.parametrize(
    "corrupt",
    [
        lambda data: data + b'{"schema_version":1,"kind":"candidate",',
        lambda data: data + b"\n",
        lambda data: data + b"not json\n",
    ],
)
def test_resume_rejects_malformed_data_after_a_valid_prefix(tmp_path, corrupt):
    path = tmp_path / "run.jsonl"
    sidecar = Sidecar(path, resume=False, header=HEADER)
    sidecar.reconcile(_records(sidecar.run_id, count=1))
    path.write_bytes(corrupt(path.read_bytes()))

    with pytest.raises(ValueError):
        Sidecar(path, resume=True, header=HEADER)


def test_resume_rejects_an_existing_record_from_another_run(tmp_path):
    path = tmp_path / "run.jsonl"
    sidecar = Sidecar(path, resume=False, header=HEADER)
    sidecar.reconcile(_records(sidecar.run_id, count=1))

    rows = _lines(path)
    rows[1]["run_id"] = "another-run"
    _rewrite(path, rows)

    with pytest.raises(ValueError):
        Sidecar(path, resume=True, header=HEADER)


def test_resume_rejects_a_complete_looking_line_without_a_final_newline(tmp_path):
    path = tmp_path / "run.jsonl"
    sidecar = Sidecar(path, resume=False, header=HEADER)
    record = _records(sidecar.run_id, count=1)[0]
    with path.open("ab") as stream:
        stream.write(json.dumps(record).encode())

    with pytest.raises(ValueError):
        Sidecar(path, resume=True, header=HEADER)


@pytest.mark.parametrize(
    "content",
    [
        b"",
        b'{"schema_version":1,"kind":"run"',
        b'{"schema_version":2,"kind":"run","run_id":"x","metadata":{}}\n',
        b'{"schema_version":1,"kind":"other","run_id":"x","metadata":{}}\n',
        b'{"schema_version":1,"kind":"run","metadata":{}}\n',
        b'{"schema_version":1,"kind":"run","run_id":"","metadata":{}}\n',
        b"[]\n",
    ],
)
def test_resume_rejects_a_malformed_header(tmp_path, content):
    path = tmp_path / "run.jsonl"
    path.write_bytes(content)

    with pytest.raises(ValueError):
        Sidecar(path, resume=True, header={})


def test_resume_rejects_a_non_finite_value_in_the_existing_file(tmp_path):
    path = tmp_path / "run.jsonl"
    sidecar = Sidecar(path, resume=False, header=HEADER)
    record = _record(sidecar.run_id, "r1", value=float("nan"))
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record) + "\n")

    with pytest.raises(ValueError):
        Sidecar(path, resume=True, header=HEADER)


def test_resume_rejects_duplicate_record_ids_in_the_existing_file(tmp_path):
    path = tmp_path / "run.jsonl"
    sidecar = Sidecar(path, resume=False, header=HEADER)
    record = _records(sidecar.run_id, count=1)[0]
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record) + "\n")
        stream.write(json.dumps(record) + "\n")

    with pytest.raises(ValueError):
        Sidecar(path, resume=True, header=HEADER)

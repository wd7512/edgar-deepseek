"""Offline checks for the durable per-run HTTP transport budget."""

import asyncio
import hashlib
import json

import httpx
import pytest

from edgar_study.go_client import BudgetExhausted, ChatClient, Ledger, RequestBudgetExhausted

MODEL = "test-model"
SECRET_PROMPT = "SECRET-PROMPT-do-not-store-me"


def ok(text="reply"):
    return 200, {
        "model": MODEL,
        "choices": [{"message": {"content": text}}],
        "usage": {"completion_tokens": 3, "opencode": {"list_cost": 0.0}},
    }


def queue_handler(replies, seen, snapshots=None, ledger_path=None):
    def handler(request):
        seen.append(json.loads(request.content))
        if snapshots is not None:
            snapshots.append([json.loads(line) for line in ledger_path.read_text().splitlines()])
        status, payload = replies.pop(0)
        return httpx.Response(status, json=payload)

    return handler


def make_client(directory, monkeypatch, *, max_requests=None, resume=False, max_concurrency=16):
    monkeypatch.delenv("OPENCODE_API_KEY_FILE", raising=False)
    monkeypatch.setenv("OPENCODE_API_KEY", "test-key")
    client = ChatClient(
        directory,
        Ledger(directory / "spend.jsonl"),
        "test",
        [MODEL],
        max_concurrency=max_concurrency,
        max_requests=max_requests,
        resume=resume,
    )
    client.retry_delay_s = 0
    return client


async def install_transport(client, handler):
    await client.close()
    client._http = httpx.AsyncClient(
        base_url="https://example.invalid", transport=httpx.MockTransport(handler)
    )


def ledger_rows(directory):
    return [json.loads(line) for line in (directory / "requests.jsonl").read_text().splitlines()]


def test_capped_client_reserves_before_each_post_including_retries(tmp_path, monkeypatch):
    async def run():
        seen = []
        snapshots = []
        replies = [(500, {"error": "boom"}), ok("second"), ok("third")]
        client = make_client(tmp_path, monkeypatch, max_requests=3)

        def handler(request):
            return queue_handler(replies, seen, snapshots, tmp_path / "requests.jsonl")(request)

        await install_transport(client, handler)
        try:
            assert client.requests_used == 0
            assert await client.chat(MODEL, SECRET_PROMPT) == "second"
            assert await client.chat(MODEL, SECRET_PROMPT) == "third"
            assert client.requests_used == 3
            with pytest.raises(RequestBudgetExhausted):
                await client.chat(MODEL, SECRET_PROMPT)
            assert client.requests_used == 3
        finally:
            await client.close()
        return seen, snapshots

    seen, snapshots = asyncio.run(run())
    assert len(seen) == 3
    assert [len(rows) for rows in snapshots] == [1, 2, 3]
    rows = ledger_rows(tmp_path)
    assert [row["ordinal"] for row in rows] == [1, 2, 3]
    assert [row["limit"] for row in rows] == [3, 3, 3]
    assert [row["model"] for row in rows] == [MODEL] * 3
    expected_hash = hashlib.sha256(SECRET_PROMPT.encode()).hexdigest()
    assert [row["prompt_sha256"] for row in rows] == [expected_hash] * 3
    assert all(set(row) == {"ordinal", "model", "prompt_sha256", "limit", "time"} for row in rows)
    assert SECRET_PROMPT not in (tmp_path / "requests.jsonl").read_text()
    calls = [json.loads(line) for line in (tmp_path / "api_calls.jsonl").read_text().splitlines()]
    assert [row["status"] for row in calls] == [500, 200, 200]


def test_denied_retry_raises_without_a_second_transport(tmp_path, monkeypatch):
    async def run():
        seen = []
        client = make_client(tmp_path, monkeypatch, max_requests=1)
        await install_transport(client, queue_handler([(500, {"error": "boom"}), ok()], seen))
        try:
            with pytest.raises(RequestBudgetExhausted):
                await client.chat(MODEL, "prompt")
            assert client.requests_used == 1
            assert len(ledger_rows(tmp_path)) == 1
        finally:
            await client.close()
        return seen

    assert len(asyncio.run(run())) == 1


def test_history_repair_calls_share_the_same_cap(tmp_path, monkeypatch):
    async def run():
        seen = []
        client = make_client(tmp_path, monkeypatch, max_requests=2)
        await install_transport(client, queue_handler([(401, {"error": "bad key"}), ok("repaired")], seen))
        try:
            assert await client.chat(MODEL, "first") is None
            assert await client.chat(MODEL, "again", history=[("previous", "repair please")]) == "repaired"
            with pytest.raises(RequestBudgetExhausted):
                await client.chat(MODEL, "one too many")
        finally:
            await client.close()
        return seen

    seen = asyncio.run(run())
    assert len(seen) == 2
    assert seen[1]["messages"][-1] == {"role": "user", "content": "repair please"}
    assert [row["ordinal"] for row in ledger_rows(tmp_path)] == [1, 2]


def test_timeout_counts_and_its_retry_counts_separately(tmp_path, monkeypatch):
    async def run():
        attempts = []

        def handler(request):
            attempts.append(request)
            if len(attempts) == 1:
                raise httpx.ConnectTimeout("timed out", request=request)
            status, payload = ok("after timeout")
            return httpx.Response(status, json=payload)

        client = make_client(tmp_path, monkeypatch, max_requests=2)
        await install_transport(client, handler)
        try:
            assert await client.chat(MODEL, "prompt") == "after timeout"
            assert client.requests_used == 2
        finally:
            await client.close()
        return attempts

    assert len(asyncio.run(run())) == 2
    assert [row["ordinal"] for row in ledger_rows(tmp_path)] == [1, 2]


def test_cancelled_post_still_counts(tmp_path, monkeypatch):
    async def run():
        entered = asyncio.Event()
        release = asyncio.Event()
        attempts = []

        async def handler(request):
            attempts.append(request)
            entered.set()
            await release.wait()
            status, payload = ok("late")
            return httpx.Response(status, json=payload)

        client = make_client(tmp_path, monkeypatch, max_requests=2)
        await install_transport(client, handler)
        try:
            task = asyncio.ensure_future(client.chat(MODEL, "prompt"))
            await asyncio.wait_for(entered.wait(), 1)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert len(attempts) == 1
            assert client.requests_used == 1
            assert [row["ordinal"] for row in ledger_rows(tmp_path)] == [1]
            release.set()
            assert await client.chat(MODEL, "prompt") == "late"
            assert client.requests_used == 2
        finally:
            release.set()
            await client.close()
        return attempts

    assert len(asyncio.run(run())) == 2


def test_concurrent_chats_never_exceed_the_shared_cap(tmp_path, monkeypatch):
    async def run():
        seen = []

        def handler(request):
            seen.append(request)
            status, payload = ok("reply")
            return httpx.Response(status, json=payload)

        client = make_client(tmp_path, monkeypatch, max_requests=3, max_concurrency=16)
        await install_transport(client, handler)
        try:
            results = await asyncio.gather(
                *(client.chat(MODEL, "prompt") for _ in range(8)), return_exceptions=True
            )
            assert client.requests_used == 3
        finally:
            await client.close()
        return seen, results

    seen, results = asyncio.run(run())
    assert len(seen) == 3
    assert [result for result in results if result == "reply"] == ["reply"] * 3
    denied = [result for result in results if isinstance(result, RequestBudgetExhausted)]
    assert len(denied) == 5
    assert all(isinstance(result, BudgetExhausted) for result in denied)
    assert [row["ordinal"] for row in ledger_rows(tmp_path)] == [1, 2, 3]


def test_restart_with_resume_continues_the_same_budget(tmp_path, monkeypatch):
    async def run():
        first_seen = []
        client = make_client(tmp_path, monkeypatch, max_requests=3)
        await install_transport(
            client, queue_handler([(500, {"error": "boom"}), ok("first run")], first_seen)
        )
        assert await client.chat(MODEL, "first prompt") == "first run"
        assert client.requests_used == 2
        await client.close()

        second_seen = []
        resumed = make_client(tmp_path, monkeypatch, max_requests=3, resume=True)
        assert resumed.requests_used == 2
        await install_transport(resumed, queue_handler([ok("resumed")], second_seen))
        try:
            assert await resumed.chat(MODEL, "resumed prompt") == "resumed"
            assert resumed.requests_used == 3
            with pytest.raises(RequestBudgetExhausted):
                await resumed.chat(MODEL, "over budget")
        finally:
            await resumed.close()
        return first_seen, second_seen

    first_seen, second_seen = asyncio.run(run())
    assert len(first_seen) == 2
    assert len(second_seen) == 1
    rows = ledger_rows(tmp_path)
    assert [row["ordinal"] for row in rows] == [1, 2, 3]
    assert rows[2]["prompt_sha256"] == hashlib.sha256(b"resumed prompt").hexdigest()


def test_fresh_creation_is_exclusive_and_resume_requires_an_existing_ledger(tmp_path, monkeypatch):
    client = make_client(tmp_path, monkeypatch, max_requests=2)
    try:
        assert (tmp_path / "requests.jsonl").exists()
        assert client.requests_used == 0
    finally:
        asyncio.run(client.close())

    with pytest.raises(FileExistsError):
        make_client(tmp_path, monkeypatch, max_requests=2)

    missing = tmp_path / "missing"
    missing.mkdir()
    with pytest.raises(FileNotFoundError):
        make_client(missing, monkeypatch, max_requests=2, resume=True)


def _generated_ledger(directory, monkeypatch):
    async def run():
        client = make_client(directory, monkeypatch, max_requests=3)
        await install_transport(client, queue_handler([ok()], []))
        try:
            assert await client.chat(MODEL, "prompt") == "reply"
        finally:
            await client.close()

    asyncio.run(run())
    return directory / "requests.jsonl"


def _mutate(path, mutation):
    if mutation == "cap_mismatch":
        return 4
    text = path.read_text()
    row = json.loads(text)
    if mutation == "garbage":
        path.write_text(text + "not json\n")
    elif mutation == "truncated":
        path.write_text(text + '{"ordinal":2,"mod')
    elif mutation == "blank_line":
        path.write_text(text + "\n")
    elif mutation == "truncated_to_empty":
        path.write_text("")
    elif mutation == "missing_newline":
        path.write_text(text.removesuffix("\n"))
    elif mutation == "over_cap":
        path.write_text("".join(json.dumps({**row, "ordinal": ordinal}) + "\n" for ordinal in (1, 2, 3, 4)))
    elif mutation == "missing_model":
        del row["model"]
        path.write_text(json.dumps(row) + "\n")
    else:
        changes = {
            "wrong_limit": ("limit", 99),
            "ordinal_gap": ("ordinal", 7),
            "bad_hash": ("prompt_sha256", "xyz"),
            "model_mismatch": ("model", "other-model"),
        }
        key, value = changes[mutation]
        row[key] = value
        path.write_text(json.dumps(row) + "\n")
    return 3


@pytest.mark.parametrize(
    "mutation",
    [
        "cap_mismatch",
        "garbage",
        "truncated",
        "truncated_to_empty",
        "missing_newline",
        "blank_line",
        "wrong_limit",
        "ordinal_gap",
        "missing_model",
        "bad_hash",
        "model_mismatch",
        "over_cap",
    ],
)
def test_resume_fails_closed_on_cap_mismatch_or_a_malformed_ledger(tmp_path, monkeypatch, mutation):
    path = _generated_ledger(tmp_path, monkeypatch)
    cap = _mutate(path, mutation)
    with pytest.raises(ValueError):
        make_client(tmp_path, monkeypatch, max_requests=cap, resume=True)


def test_resume_accepts_a_genuine_empty_ledger_when_no_provider_outcomes(tmp_path, monkeypatch):
    client = make_client(tmp_path, monkeypatch, max_requests=2)
    asyncio.run(client.close())
    assert (tmp_path / "requests.jsonl").read_text() == ""
    assert not (tmp_path / "api_calls.jsonl").exists()

    resumed = make_client(tmp_path, monkeypatch, max_requests=2, resume=True)
    try:
        assert resumed.requests_used == 0
    finally:
        asyncio.run(resumed.close())


def test_resume_accepts_reservations_ahead_of_the_provider_log(tmp_path, monkeypatch):
    path = _generated_ledger(tmp_path, monkeypatch)
    row = json.loads(path.read_text())
    path.write_text(path.read_text() + json.dumps({**row, "ordinal": 2}) + "\n")

    resumed = make_client(tmp_path, monkeypatch, max_requests=3, resume=True)
    try:
        assert resumed.requests_used == 2
    finally:
        asyncio.run(resumed.close())


@pytest.mark.parametrize("max_requests", [0, -1, True, 1.5, "3"])
def test_invalid_max_requests_fails_closed(tmp_path, monkeypatch, max_requests):
    with pytest.raises(ValueError):
        make_client(tmp_path, monkeypatch, max_requests=max_requests)
    assert not (tmp_path / "requests.jsonl").exists()


def test_uncapped_client_preserves_behaviour_and_creates_no_ledger(tmp_path, monkeypatch):
    async def run():
        seen = []
        client = make_client(tmp_path, monkeypatch)
        await install_transport(
            client,
            queue_handler([(500, {"error": "boom"}), ok("second"), ok("third")], seen),
        )
        try:
            assert await client.chat(MODEL, "prompt") == "second"
            assert await client.chat(MODEL, "prompt") == "third"
            assert client.requests_used == 3
        finally:
            await client.close()
        return seen

    assert len(asyncio.run(run())) == 3
    assert not (tmp_path / "requests.jsonl").exists()
    calls = [json.loads(line) for line in (tmp_path / "api_calls.jsonl").read_text().splitlines()]
    assert [row["status"] for row in calls] == [500, 200, 200]

"""Offline checks for the Go client, spend ledger, transport budget, paid-model guard and tier mapping."""

import asyncio
import base64
import hashlib
import json
import os
import types

import httpx
import pytest

from edgar_study.engine import install
from edgar_study.frontier.images import FrontierImages
from edgar_study.go_client import (
    BudgetExhausted,
    GoClient,
    Ledger,
    RequestBudgetExhausted,
    is_free,
    is_zero_priced,
    load_key,
    role,
)


def fake_transport(replies, bodies, snapshots=None, requests_path=None):
    def handler(request):
        bodies.append(json.loads(request.content))
        if snapshots is not None:
            snapshots.append([json.loads(line) for line in requests_path.read_text().splitlines()])
        status, payload = replies.pop(0)
        return httpx.Response(status, json=payload)

    return httpx.MockTransport(handler)


def ok(text, list_cost=0.0):
    return 200, {
        "model": "m",
        "choices": [{"message": {"content": text}}],
        "usage": {"completion_tokens": 3, "opencode": {"list_cost": list_cost}},
    }


def fake_upstream():
    """Just enough of the upstream modules for engine.install to patch."""

    async def coroutine(*args, **kwargs):
        return None, None

    utils = types.SimpleNamespace(
        create_program_prompt=None, create_parameter_estimator_prompt=None, create_linked_prompt=None
    )
    engine = types.SimpleNamespace(
        genai=types.SimpleNamespace(Client=None),
        translate_to_jax=coroutine,
        generate_new_neuron_model=coroutine,
        generate_new_parameter_estimator=coroutine,
    )
    return engine, utils


async def check_client(directory):
    os.environ.pop("OPENCODE_API_KEY_FILE", None)
    os.environ["OPENCODE_API_KEY"] = "test-key"
    ledger = Ledger(directory / "spend.jsonl", cap=1.0)
    go = GoClient(directory, ledger, session_id="test", free_models=["hy4-flash-free"])
    go.retry_delay_s = 0
    replies = [
        ok("```python\ndef neuron_model(theta): return theta\n```"),
        (500, {"error": "boom"}),
        ok("second try"),
        (401, {"error": "bad key"}),
        ok(""),
    ]
    bodies = []
    go._http = httpx.AsyncClient(
        base_url="https://example.invalid", transport=fake_transport(replies, bodies)
    )

    # Upstream's tiers and temperatures are mapped once, in the patched call_llm_async.
    engine, utils = fake_upstream()
    install(engine, utils, go, default_effort="none", temperature_scale=0.5)
    role.set("translation")
    assert "neuron_model" in await utils.call_llm_async("prompt", model_name="hy4-flash-free", temperature=0)
    assert (
        await utils.call_llm_async(
            "prompt", model_name="hy4-flash-free#high", temperature=1.8, img_bytes=b"png"
        )
        == "second try"
    )  # retried 5xx
    assert await go.chat("hy4-flash-free", "prompt") is None  # 401 is not retried
    assert await go.chat("hy4-flash-free", "prompt") is None  # empty content counts as failure
    assert bodies[0]["reasoning_effort"] == "none" and bodies[0]["temperature"] == 0
    assert bodies[1]["model"] == "hy4-flash-free" and bodies[1]["reasoning_effort"] == "high"
    assert bodies[1]["temperature"] == 0.9
    try:
        await go.chat("deepseek-v4.1-flash", "prompt")
        raise AssertionError("paid model should be refused without --allow-paid")
    except BudgetExhausted:
        pass

    rows = [json.loads(line) for line in (directory / "api_calls.jsonl").read_text().splitlines()]
    assert [row["status"] for row in rows] == [200, 500, 200, 401, 200]
    assert rows[0]["role"] == "translation" and rows[1]["image"] is True
    assert rows[1]["temperature_upstream"] == 1.8
    assert "test-key" not in (directory / "api_calls.jsonl").read_text()

    # The ledger refuses new requests once list-equivalent spend reaches the cap, across instances.
    ledger.add(1.0, model="x")
    try:
        Ledger(directory / "spend.jsonl", cap=1.0).check()
        raise AssertionError("ledger should be exhausted")
    except BudgetExhausted:
        pass
    await go.close()


def test_client_ledger_and_tier_mapping(tmp_path):
    asyncio.run(check_client(tmp_path))


def test_muse_image_retry_uses_the_configured_endpoint_and_model(tmp_path, monkeypatch):
    from edgar_study.frontier.runner import _Live
    from edgar_study.go_client import MUSE_URL, ChatClient

    monkeypatch.delenv("MUSE_API_KEY_FILE", raising=False)
    monkeypatch.setenv("MUSE_API_KEY", "fake")
    bodies = []

    async def submit():
        client = ChatClient(
            tmp_path, Ledger(tmp_path / "spend.jsonl"), "test", ["muse-ember-1.1"], provider="muse"
        )
        assert str(client._http.base_url).rstrip("/") == MUSE_URL
        assert client._http.headers["authorization"] == "Bearer fake"
        await client.close()
        client._http = httpx.AsyncClient(base_url=MUSE_URL, transport=fake_transport([ok("answer")], bodies))
        batch = FrontierImages((), (), (b"png",))
        result = await _Live(client, "muse-ember-1.1").retry(batch, "question", [("first", "again")])
        await client.close()
        return result

    assert asyncio.run(submit()) == "answer"
    assert bodies[0]["model"] == "muse-ember-1.1" and bodies[0]["reasoning_effort"] == "low"
    assert bodies[0]["messages"][0]["content"][1]["type"] == "image_url"
    assert bodies[0]["messages"][-1]["content"] == "again"


def test_sends_eighty_images_with_one_prompt_in_order(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENCODE_API_KEY_FILE", raising=False)
    monkeypatch.setenv("OPENCODE_API_KEY", "test-key")
    bodies = []
    images = tuple(f"attachment {i}".encode() for i in range(80))

    async def run():
        go = GoClient(tmp_path, Ledger(tmp_path / "spend.jsonl"), "test", ["hy4-flash-free"])
        await go.close()
        go._http = httpx.AsyncClient(
            base_url="https://example.invalid", transport=fake_transport([ok("equations"), ok("new")], bodies)
        )
        try:
            batch = FrontierImages(tuple(range(10)), ("a", "b", "c", "d"), images)
            reply = await batch.submit(go, "Combine the ideas.")
            assert reply == "equations"
            history = [(reply, "Suggest another equation."), ("more", "Check this one.")]
            return await batch.submit(go, "Combine the ideas.", history=history)
        finally:
            await go.close()

    assert asyncio.run(run()) == "new"
    content = bodies[0]["messages"][0]["content"]
    assert bodies[0]["model"] == "hy4-flash-free"
    assert content[0] == {
        "type": "text",
        "text": "Combine the ideas.\nParent image blocks, in order: a, b, c, d."
        "\nEach neuron has two images: response and fit, then residuals by angle.",
    }
    assert [base64.b64decode(p["image_url"]["url"].split(",", 1)[1]) for p in content[1:]] == list(images)
    assert bodies[1]["messages"] == [
        bodies[0]["messages"][0],
        {"role": "assistant", "content": "equations"},
        {"role": "user", "content": "Suggest another equation."},
        {"role": "assistant", "content": "more"},
        {"role": "user", "content": "Check this one."},
    ]
    rows = [json.loads(line) for line in (tmp_path / "api_calls.jsonl").read_text().splitlines()]
    assert all(row["image_count"] == 80 and row["image"] is True for row in rows)


def client(directory, handler, max_concurrency=16, *, max_requests=None, resume=False):
    os.environ.pop("OPENCODE_API_KEY_FILE", None)
    os.environ["OPENCODE_API_KEY"] = "test-key"
    go = GoClient(
        directory,
        Ledger(directory / "spend.jsonl"),
        session_id="test",
        free_models=["hy4-flash-free"],
        max_concurrency=max_concurrency,
        max_requests=max_requests,
        resume=resume,
    )
    go.retry_delay_s = 0
    transport = handler if isinstance(handler, httpx.MockTransport) else httpx.MockTransport(handler)
    go._http = httpx.AsyncClient(base_url="https://example.invalid", transport=transport)
    return go


async def check_queue(directory):
    release = asyncio.Event()

    async def handler(request):
        await release.wait()
        status, payload = ok("reply")
        return httpx.Response(status, json=payload)

    go = client(directory, handler, max_concurrency=1)
    calls = [asyncio.ensure_future(go.chat("hy4-flash-free", "prompt")) for _ in range(3)]
    await asyncio.sleep(0.05)
    assert go.queued == 2
    release.set()
    assert await asyncio.gather(*calls) == ["reply"] * 3
    assert go.queued == 0
    await go.close()


def test_the_client_counts_requests_waiting_for_a_slot(tmp_path):
    asyncio.run(check_queue(tmp_path))


async def check_blocked(directory):
    go = client(directory, None)

    async def handler(request):
        go.blocked_s += 2.5
        status, payload = ok("reply")
        return httpx.Response(status, json=payload)

    go._http = httpx.AsyncClient(base_url="https://example.invalid", transport=httpx.MockTransport(handler))
    await go.chat("hy4-flash-free", "prompt")
    await go.close()
    row = json.loads((directory / "api_calls.jsonl").read_text().splitlines()[-1])
    assert row["blocked_s"] == 2.5


def test_each_call_records_how_long_the_event_loop_was_blocked_during_it(tmp_path):
    asyncio.run(check_blocked(tmp_path))


BUDGET_MODEL = "hy4-flash-free"
SECRET_PROMPT = "SECRET-PROMPT-do-not-store-me"


def budget_client(directory, *, max_requests=None, resume=False):
    return client(directory, None, max_requests=max_requests, resume=resume)


def budget_ledger_rows(directory):
    return [json.loads(line) for line in (directory / "requests.jsonl").read_text().splitlines()]


def test_capped_client_reserves_before_each_post_including_retries(tmp_path):
    async def run():
        seen = []
        snapshots = []
        replies = [(500, {"error": "boom"}), ok("second"), ok("third")]
        go = client(
            tmp_path,
            fake_transport(replies, seen, snapshots, tmp_path / "requests.jsonl"),
            max_requests=3,
        )
        try:
            assert go.requests_used == 0
            assert await go.chat(BUDGET_MODEL, SECRET_PROMPT) == "second"
            assert await go.chat(BUDGET_MODEL, SECRET_PROMPT) == "third"
            assert go.requests_used == 3
            with pytest.raises(RequestBudgetExhausted):
                await go.chat(BUDGET_MODEL, SECRET_PROMPT)
            assert go.requests_used == 3
        finally:
            await go.close()
        return seen, snapshots

    seen, snapshots = asyncio.run(run())
    assert len(seen) == 3
    assert [len(rows) for rows in snapshots] == [1, 2, 3]
    rows = budget_ledger_rows(tmp_path)
    assert [row["ordinal"] for row in rows] == [1, 2, 3]
    assert [row["limit"] for row in rows] == [3, 3, 3]
    assert [row["model"] for row in rows] == [BUDGET_MODEL] * 3
    expected_hash = hashlib.sha256(SECRET_PROMPT.encode()).hexdigest()
    assert [row["prompt_sha256"] for row in rows] == [expected_hash] * 3
    assert all(set(row) == {"ordinal", "model", "prompt_sha256", "limit", "time"} for row in rows)
    assert SECRET_PROMPT not in (tmp_path / "requests.jsonl").read_text()
    calls = [json.loads(line) for line in (tmp_path / "api_calls.jsonl").read_text().splitlines()]
    assert [row["status"] for row in calls] == [500, 200, 200]


def test_denied_retry_raises_without_a_second_transport(tmp_path):
    async def run():
        seen = []
        go = client(tmp_path, fake_transport([(500, {"error": "boom"}), ok("reply")], seen), max_requests=1)
        try:
            with pytest.raises(RequestBudgetExhausted):
                await go.chat(BUDGET_MODEL, "prompt")
            assert go.requests_used == 1
            assert len(budget_ledger_rows(tmp_path)) == 1
        finally:
            await go.close()
        return seen

    assert len(asyncio.run(run())) == 1


def test_history_repair_calls_share_the_same_cap(tmp_path):
    async def run():
        seen = []
        go = client(
            tmp_path,
            fake_transport([(401, {"error": "bad key"}), ok("repaired")], seen),
            max_requests=2,
        )
        try:
            assert await go.chat(BUDGET_MODEL, "first") is None
            assert await go.chat(BUDGET_MODEL, "again", history=[("previous", "repair please")]) == "repaired"
            with pytest.raises(RequestBudgetExhausted):
                await go.chat(BUDGET_MODEL, "one too many")
        finally:
            await go.close()
        return seen

    seen = asyncio.run(run())
    assert len(seen) == 2
    assert seen[1]["messages"][-1] == {"role": "user", "content": "repair please"}
    assert [row["ordinal"] for row in budget_ledger_rows(tmp_path)] == [1, 2]


def test_timeout_counts_and_its_retry_counts_separately(tmp_path):
    async def run():
        attempts = []

        def handler(request):
            attempts.append(request)
            if len(attempts) == 1:
                raise httpx.ConnectTimeout("timed out", request=request)
            status, payload = ok("after timeout")
            return httpx.Response(status, json=payload)

        go = client(tmp_path, handler, max_requests=2)
        try:
            assert await go.chat(BUDGET_MODEL, "prompt") == "after timeout"
            assert go.requests_used == 2
        finally:
            await go.close()
        return attempts

    assert len(asyncio.run(run())) == 2
    assert [row["ordinal"] for row in budget_ledger_rows(tmp_path)] == [1, 2]


def test_cancelled_post_still_counts(tmp_path):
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

        go = client(tmp_path, handler, max_requests=2)
        try:
            task = asyncio.ensure_future(go.chat(BUDGET_MODEL, "prompt"))
            await asyncio.wait_for(entered.wait(), 1)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert len(attempts) == 1
            assert go.requests_used == 1
            assert [row["ordinal"] for row in budget_ledger_rows(tmp_path)] == [1]
            release.set()
            assert await go.chat(BUDGET_MODEL, "prompt") == "late"
            assert go.requests_used == 2
        finally:
            release.set()
            await go.close()
        return attempts

    assert len(asyncio.run(run())) == 2


def test_concurrent_chats_never_exceed_the_shared_cap(tmp_path):
    async def run():
        seen = []

        def handler(request):
            seen.append(request)
            status, payload = ok("reply")
            return httpx.Response(status, json=payload)

        go = client(tmp_path, handler, max_requests=3, max_concurrency=16)
        try:
            results = await asyncio.gather(
                *(go.chat(BUDGET_MODEL, "prompt") for _ in range(8)), return_exceptions=True
            )
            assert go.requests_used == 3
        finally:
            await go.close()
        return seen, results

    seen, results = asyncio.run(run())
    assert len(seen) == 3
    assert [result for result in results if result == "reply"] == ["reply"] * 3
    denied = [result for result in results if isinstance(result, RequestBudgetExhausted)]
    assert len(denied) == 5
    assert all(isinstance(result, BudgetExhausted) for result in denied)
    assert [row["ordinal"] for row in budget_ledger_rows(tmp_path)] == [1, 2, 3]


def test_restart_with_resume_continues_the_same_budget(tmp_path):
    async def run():
        first_seen = []
        go = client(
            tmp_path,
            fake_transport([(500, {"error": "boom"}), ok("first run")], first_seen),
            max_requests=3,
        )
        assert await go.chat(BUDGET_MODEL, "first prompt") == "first run"
        assert go.requests_used == 2
        await go.close()

        second_seen = []
        resumed = client(
            tmp_path,
            fake_transport([ok("resumed")], second_seen),
            max_requests=3,
            resume=True,
        )
        assert resumed.requests_used == 2
        try:
            assert await resumed.chat(BUDGET_MODEL, "resumed prompt") == "resumed"
            assert resumed.requests_used == 3
            with pytest.raises(RequestBudgetExhausted):
                await resumed.chat(BUDGET_MODEL, "over budget")
        finally:
            await resumed.close()
        return first_seen, second_seen

    first_seen, second_seen = asyncio.run(run())
    assert len(first_seen) == 2
    assert len(second_seen) == 1
    rows = budget_ledger_rows(tmp_path)
    assert [row["ordinal"] for row in rows] == [1, 2, 3]
    assert rows[2]["prompt_sha256"] == hashlib.sha256(b"resumed prompt").hexdigest()


def test_fresh_creation_is_exclusive_and_resume_requires_an_existing_ledger(tmp_path):
    go = budget_client(tmp_path, max_requests=2)
    try:
        assert (tmp_path / "requests.jsonl").exists()
        assert go.requests_used == 0
    finally:
        asyncio.run(go.close())

    with pytest.raises(FileExistsError):
        budget_client(tmp_path, max_requests=2)

    missing = tmp_path / "missing"
    missing.mkdir()
    with pytest.raises(FileNotFoundError):
        budget_client(missing, max_requests=2, resume=True)


def _generated_budget_ledger(directory):
    async def run():
        go = client(directory, fake_transport([ok("reply")], []), max_requests=3)
        try:
            assert await go.chat(BUDGET_MODEL, "prompt") == "reply"
        finally:
            await go.close()

    asyncio.run(run())
    return directory / "requests.jsonl"


def _corrupt_budget_ledger(path, mutation):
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
def test_resume_fails_closed_on_cap_mismatch_or_a_malformed_ledger(tmp_path, mutation):
    path = _generated_budget_ledger(tmp_path)
    cap = _corrupt_budget_ledger(path, mutation)
    with pytest.raises(ValueError):
        budget_client(tmp_path, max_requests=cap, resume=True)


def test_resume_accepts_a_genuine_empty_ledger_when_no_provider_outcomes(tmp_path):
    go = budget_client(tmp_path, max_requests=2)
    asyncio.run(go.close())
    assert (tmp_path / "requests.jsonl").read_text() == ""
    assert not (tmp_path / "api_calls.jsonl").exists()

    resumed = budget_client(tmp_path, max_requests=2, resume=True)
    try:
        assert resumed.requests_used == 0
    finally:
        asyncio.run(resumed.close())


def test_resume_accepts_reservations_ahead_of_the_provider_log(tmp_path):
    path = _generated_budget_ledger(tmp_path)
    row = json.loads(path.read_text())
    path.write_text(path.read_text() + json.dumps({**row, "ordinal": 2}) + "\n")

    resumed = budget_client(tmp_path, max_requests=3, resume=True)
    try:
        assert resumed.requests_used == 2
    finally:
        asyncio.run(resumed.close())


@pytest.mark.parametrize("max_requests", [0, -1, True, 1.5, "3"])
def test_invalid_max_requests_fails_closed(tmp_path, max_requests):
    with pytest.raises(ValueError):
        budget_client(tmp_path, max_requests=max_requests)
    assert not (tmp_path / "requests.jsonl").exists()


def test_uncapped_client_preserves_behaviour_and_creates_no_ledger(tmp_path):
    async def run():
        seen = []
        go = client(
            tmp_path,
            fake_transport([(500, {"error": "boom"}), ok("second"), ok("third")], seen),
        )
        try:
            assert await go.chat(BUDGET_MODEL, "prompt") == "second"
            assert await go.chat(BUDGET_MODEL, "prompt") == "third"
            assert go.requests_used == 3
        finally:
            await go.close()
        return seen

    assert len(asyncio.run(run())) == 3
    assert not (tmp_path / "requests.jsonl").exists()
    calls = [json.loads(line) for line in (tmp_path / "api_calls.jsonl").read_text().splitlines()]
    assert [row["status"] for row in calls] == [500, 200, 200]


def zero_priced_entry(**text_charges):
    text = {"input": {"price": 0}, "output": {"price": 0.0}, **text_charges}
    return {"cost": {"text": text}}


@pytest.mark.parametrize(
    "entry",
    [
        zero_priced_entry(),
        zero_priced_entry(cache_read={"price": 0}, cache_write={"price": 0.0}),
        {
            "cost": {
                "text": zero_priced_entry()["cost"]["text"],
                "audio": {"input": {"price": 0}, "output": {"price": 0}},
                "image": {"input": {"price": 0.0}},
            }
        },
        zero_priced_entry(input={"price": 0, "cache_read": {"price": 0}}),
    ],
)
def test_zero_priced_accepts_only_explicitly_zero_listed_charges(entry):
    assert is_zero_priced(entry) is True


@pytest.mark.parametrize(
    "entry",
    [
        None,
        [],
        {},
        {"cost": None},
        {"cost": {}},
        {"cost": {"image": {"input": {"price": 0}, "output": {"price": 0}}}},
        {"cost": {"text": None}},
        {"cost": {"text": {}}},
        {"cost": {"text": {"input": {"price": 0}}}},
        {"cost": {"text": {"output": {"price": 0}}}},
        {"cost": {"text": {"input": 0, "output": {"price": 0}}}},
        {"cost": {"text": {"input": {"price": 0}, "output": 0}}},
        {"cost": {"text": {"input": {}, "output": {"price": 0}}}},
        zero_priced_entry(input={"price": 0.1}),
        zero_priced_entry(output={"price": 1}),
        zero_priced_entry(cache_read={"price": 0.01}),
        zero_priced_entry(cache_write={"price": 2}),
        {"cost": {"text": zero_priced_entry()["cost"]["text"], "image": {"input": {"price": 0.01}}}},
        {"cost": {"text": zero_priced_entry()["cost"]["text"], "audio": {"output": {"price": 0.5}}}},
        zero_priced_entry(output={"price": 0, "tiers": [{"price": 0.01}]}),
        zero_priced_entry(input={"price": "0"}),
        zero_priced_entry(output={"price": False}),
        zero_priced_entry(input={"price": True}),
        zero_priced_entry(input={"price": None}),
        zero_priced_entry(input={"price": float("nan")}),
        zero_priced_entry(input={"price": float("inf")}),
        zero_priced_entry(input={"price": -0.1}),
        zero_priced_entry(input={"price": [0]}),
        zero_priced_entry(input={"price": {"value": 0}}),
        zero_priced_entry(cache_read={"price": "0"}),
        zero_priced_entry(cache_read={"price": [0]}),
        zero_priced_entry(cache_read="free"),
        zero_priced_entry(cache_read=None),
        zero_priced_entry(input={"price": 0, "unit": "USD"}),
    ],
)
def test_zero_priced_fails_closed_on_missing_positive_or_malformed_charges(entry):
    assert is_zero_priced(entry) is False


def test_legacy_is_free_still_uses_only_text_input_and_output_prices():
    entry = zero_priced_entry(cache_read={"price": 0.01})
    assert is_free(entry) is True
    assert is_zero_priced(entry) is False
    assert is_free(zero_priced_entry(output={"price": 0.01})) is False


def test_the_key_can_come_from_the_environments_stored_variable(monkeypatch):
    for name in ("OPENCODE_API_KEY_FILE", "OPENCODE_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("opencode_key", "stored-key")
    assert load_key() == "stored-key"
    monkeypatch.delenv("opencode_key")
    with pytest.raises(RuntimeError, match="opencode_key"):
        load_key()

import asyncio
import base64
import json
import os

import httpx
import pytest

from edgar_study.muse_client import DEFAULT_MODEL, MuseClient, load_key


def fake_transport(replies, bodies):
    def handler(request):
        bodies.append(json.loads(request.content))
        status, payload = replies.pop(0)
        return httpx.Response(status, json=payload)

    return httpx.MockTransport(handler)


def ok(text):
    return 200, {
        "model": DEFAULT_MODEL,
        "choices": [{"message": {"content": text}}],
        "usage": {"completion_tokens": 3},
    }


def client(directory, replies, bodies):
    os.environ.pop("MUSE_API_KEY_FILE", None)
    os.environ["MUSE_API_KEY"] = "test-key"
    muse = MuseClient(directory, "test")
    muse.retry_delay_s = 0
    muse._http = httpx.AsyncClient(
        base_url="https://example.invalid", transport=fake_transport(replies, bodies)
    )
    return muse


async def check_client(directory):
    muse = client(
        directory,
        [ok("first"), (500, {"error": "boom"}), ok("second try"), (401, {"error": "bad key"}), ok("")],
        bodies := [],
    )
    assert await muse.chat(DEFAULT_MODEL, "prompt", effort="none", temperature=0.5) == "first"
    assert await muse.chat(DEFAULT_MODEL, "prompt", images=(b"one", b"two")) == "second try"
    assert await muse.chat(DEFAULT_MODEL, "prompt") is None
    assert await muse.chat(DEFAULT_MODEL, "prompt") is None
    assert bodies[0]["reasoning_effort"] == "low"
    assert bodies[0]["temperature"] == 0.5
    content = bodies[1]["messages"][0]["content"]
    assert [base64.b64decode(part["image_url"]["url"].split(",", 1)[1]) for part in content[1:]] == [
        b"one",
        b"two",
    ]
    rows = [json.loads(line) for line in (directory / "muse_calls.jsonl").read_text().splitlines()]
    assert [row["status"] for row in rows] == [200, 500, 200, 401, 200]
    assert rows[1]["image_count"] == 2
    assert "test-key" not in (directory / "muse_calls.jsonl").read_text()
    await muse.close()


def test_client_sends_images_and_retries_only_transient_errors(tmp_path):
    asyncio.run(check_client(tmp_path))


def test_history_is_sent_as_alternating_messages(tmp_path):
    bodies = []

    async def run():
        muse = client(tmp_path, [ok("new")], bodies)
        try:
            return await muse.chat(
                DEFAULT_MODEL,
                "again",
                history=[("old reply", "instruction"), ("more", "check")],
            )
        finally:
            await muse.close()

    assert asyncio.run(run()) == "new"
    assert bodies[0]["messages"] == [
        {"role": "user", "content": "again"},
        {"role": "assistant", "content": "old reply"},
        {"role": "user", "content": "instruction"},
        {"role": "assistant", "content": "more"},
        {"role": "user", "content": "check"},
    ]


def test_the_key_comes_from_the_environment(monkeypatch):
    monkeypatch.delenv("MUSE_API_KEY_FILE", raising=False)
    monkeypatch.delenv("MUSE_DOTENV", raising=False)
    monkeypatch.setenv("MUSE_API_KEY", "from-env")
    assert load_key() == "from-env"
    monkeypatch.delenv("MUSE_API_KEY")
    with pytest.raises(RuntimeError, match="MUSE_API_KEY"):
        load_key()

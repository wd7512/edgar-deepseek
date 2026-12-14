"""Minimal Meta Muse chat-completions client, OpenAI-compatible."""

import asyncio
import base64
import contextlib
import json
import os
import time
from pathlib import Path
from typing import Any

import httpx

from edgar_study.upstream import code_key

BASE_URL = "https://api.meta.ai/v1"
DEFAULT_MODEL = "muse-ember-1.1"
USER_AGENT = "edgar-deepseek/0.1"
STORED_KEY_VARIABLE = "MUSE_API_KEY"


def load_key():
    path = os.environ.get("MUSE_API_KEY_FILE")
    if path:
        return Path(path).read_text().strip()
    key = os.environ.get(STORED_KEY_VARIABLE)
    if key:
        return key
    dotenv = os.environ.get("MUSE_DOTENV")
    if dotenv and Path(dotenv).is_file():
        from dotenv import dotenv_values

        key = dotenv_values(dotenv).get(STORED_KEY_VARIABLE)
        if key:
            return key
    raise RuntimeError("Set MUSE_API_KEY_FILE, MUSE_API_KEY or MUSE_DOTENV.")


def headers(key):
    return {"Authorization": f"Bearer {key}", "User-Agent": USER_AGENT}


def fetch_models(key):
    """The Muse model list, keyed by model ID."""
    listing = httpx.get(f"{BASE_URL}/models", headers=headers(key), timeout=30).json()
    return {entry["id"]: entry for entry in listing["data"]}


class MuseClient:
    retry_delay_s = 5.0

    def __init__(
        self,
        run_dir,
        session_id,
        model=DEFAULT_MODEL,
        max_concurrency=4,
        max_tokens=32_000,
        timeout_s=900,
    ):
        self.calls_path = Path(run_dir) / "muse_calls.jsonl"
        self.calls_path.parent.mkdir(parents=True, exist_ok=True)
        self.model = model
        self.session_id = session_id
        self.semaphore = asyncio.Semaphore(max_concurrency)
        self.queued = 0
        self.blocked_s = 0.0
        self.max_tokens = max_tokens
        self._http = httpx.AsyncClient(
            base_url=BASE_URL,
            timeout=timeout_s,
            headers={**headers(load_key()), "x-opencode-session": session_id},
        )

    async def chat(
        self,
        model,
        prompt,
        temperature=None,
        effort=None,
        img_bytes=None,
        *,
        images=(),
        history=(),
        **meta,
    ):
        """Return the reply text, or None on failure (the frontier scores None as a failed program)."""
        attachments = tuple(images)
        if img_bytes is not None:
            if attachments:
                raise ValueError("Use either img_bytes or images, not both.")
            attachments = (img_bytes,)
        content = prompt
        if attachments:
            content = [
                {"type": "text", "text": prompt},
                *[
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{base64.b64encode(data).decode()}"},
                    }
                    for data in attachments
                ],
            ]
        body = {
            "model": model,
            "messages": [{"role": "user", "content": content}],
            "max_tokens": self.max_tokens,
        }
        for previous_reply, instruction in history:
            body["messages"].extend(
                [{"role": "assistant", "content": previous_reply}, {"role": "user", "content": instruction}]
            )
        if temperature is not None:
            body["temperature"] = temperature
        if effort:
            body["reasoning_effort"] = "low" if effort == "none" else effort
        record = {
            "model": model,
            "reasoning_effort": body.get("reasoning_effort"),
            "temperature": temperature,
            **meta,
            "image": bool(attachments),
            "image_count": len(attachments),
            "prompt_sha256": code_key(prompt),
        }

        for attempt in (1, 2):
            async with self._slot():
                started, blocked_at_start = time.time(), self.blocked_s
                try:
                    response = await self._http.post("/chat/completions", json=body)
                    payload: Any
                    status, payload = response.status_code, response.json()
                except (httpx.HTTPError, ValueError) as error:
                    status, payload = None, {"error": f"{type(error).__name__}: {error}"}
                finished, blocked = time.time(), self.blocked_s - blocked_at_start
            usage = payload.get("usage") or {}
            choice: Any = (payload.get("choices") or [{}])[0]
            text = (choice.get("message") or {}).get("content") or None
            self._log(
                {
                    **record,
                    "attempt": attempt,
                    "status": status,
                    "latency_s": round(finished - started, 3),
                    "blocked_s": round(blocked, 3),
                    "served_model": payload.get("model"),
                    "usage": usage,
                    "finish_reason": choice.get("finish_reason"),
                    "content_chars": len(text or ""),
                    "error": None if status == 200 else str(payload.get("error", payload))[:500],
                }
            )
            if status == 200:
                return text
            retry = status is None or status >= 500 or status == 429
            if not retry or attempt == 2:
                return None
            await asyncio.sleep(self.retry_delay_s)

    @contextlib.asynccontextmanager
    async def _slot(self):
        """Hold one of the concurrent-request slots, counting requests that wait for one."""
        self.queued += 1
        try:
            await self.semaphore.acquire()
        finally:
            self.queued -= 1
        try:
            yield
        finally:
            self.semaphore.release()

    def _log(self, row):
        with self.calls_path.open("a") as stream:
            stream.write(json.dumps(row) + "\n")

    async def close(self):
        await self._http.aclose()

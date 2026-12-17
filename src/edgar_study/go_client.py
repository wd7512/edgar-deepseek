"""Shared chat-completions transport with a spend ledger and model allowlist."""

import asyncio
import base64
import collections.abc
import contextlib
import contextvars
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import httpx

from edgar_study.upstream import code_key

BASE_URL = "https://opencode.ai/inference/go/openai/v1"
MUSE_URL = "https://api.meta.ai/v1"
ENDPOINTS = {"go": BASE_URL, "muse": MUSE_URL}
USER_AGENT = "edgar-deepseek/0.1"
SPEND_CAP_USD = 9.50
STORED_KEY_VARIABLE = "opencode_key"

# Set by wrappers around the upstream call sites, so each request records its role.
role = contextvars.ContextVar("role", default="unknown")


class BudgetExhausted(RuntimeError):
    pass


class RequestBudgetExhausted(BudgetExhausted):
    pass


def load_key(provider="go"):
    if provider == "muse":
        from dotenv import dotenv_values

        if path := os.getenv("MUSE_API_KEY_FILE"):
            return Path(path).read_text().strip()
        key = os.getenv("MUSE_API_KEY")
        if not key and (dotenv := os.getenv("MUSE_DOTENV")):
            key = dotenv_values(dotenv).get("MUSE_API_KEY")
        if not key:
            raise RuntimeError("Set MUSE_API_KEY_FILE, MUSE_API_KEY or MUSE_DOTENV.")
        return key
    path = os.environ.get("OPENCODE_API_KEY_FILE")
    if path:
        return Path(path).read_text().strip()
    key = os.environ.get("OPENCODE_API_KEY") or os.environ.get(STORED_KEY_VARIABLE)
    if not key:
        raise RuntimeError("Set OPENCODE_API_KEY_FILE (preferred), OPENCODE_API_KEY or opencode_key.")
    return key


def headers(key):
    return {"Authorization": f"Bearer {key}", "User-Agent": USER_AGENT}


def fetch_models(key, provider="go"):
    """The provider's model list, keyed by model ID."""
    listing = (
        httpx.get(f"{ENDPOINTS[provider]}/models", headers=headers(key), timeout=30).raise_for_status().json()
    )
    return {entry["id"]: entry for entry in listing["data"]}


def is_free(entry):
    price = entry["cost"]["text"]
    return price["input"]["price"] == 0 and price["output"]["price"] == 0


def _is_zero_rate(node):
    return not isinstance(node, bool) and isinstance(node, (int, float)) and node == 0


def _zero_priced_node(node):
    if isinstance(node, collections.abc.Mapping):
        if "price" in node and not _is_zero_rate(node["price"]):
            return False
        return bool(node) and all(_zero_priced_node(value) for value in node.values())
    if isinstance(node, (list, tuple)):
        return bool(node) and all(_zero_priced_node(value) for value in node)
    return _is_zero_rate(node)


def is_zero_priced(entry):
    """True only when every listed charge in a models entry is explicitly zero.

    Accepted schema: ``entry["cost"]["text"]["input"]`` and ``["output"]`` are mappings
    carrying an explicit numeric zero ``price``, and every other charge listed under
    ``entry["cost"]`` (any modality, charge kind or tier list under it) is a non-empty
    mapping/list structure whose leaves are all numeric zero. Missing, positive,
    negative, non-finite, boolean, string or otherwise malformed rates fail closed.
    """
    if not isinstance(entry, collections.abc.Mapping):
        return False
    cost = entry.get("cost")
    if not isinstance(cost, collections.abc.Mapping) or not cost:
        return False
    text = cost.get("text")
    if not isinstance(text, collections.abc.Mapping) or not text:
        return False
    if not all(
        isinstance(text.get(kind), collections.abc.Mapping) and _is_zero_rate(text[kind].get("price"))
        for kind in ("input", "output")
    ):
        return False
    try:
        return _zero_priced_node(cost)
    except RecursionError:
        return False


def list_cost(usage):
    """List-equivalent USD for one response's `usage` object."""
    return float((usage.get("opencode") or {}).get("list_cost") or usage.get("cost") or 0.0)


class Ledger:
    """Append-only record of list-equivalent spend, shared by every run."""

    def __init__(self, path, cap=SPEND_CAP_USD):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.cap = cap
        self.total = 0.0
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                self.total += json.loads(line)["usd"]

    def check(self):
        if self.total >= self.cap:
            raise BudgetExhausted(f"Spend ledger at ${self.total:.4f} reached cap ${self.cap:.2f}.")

    def add(self, usd, **meta):
        self.total += usd
        with self.path.open("a") as stream:
            stream.write(json.dumps({"usd": usd, "time": time.time(), **meta}) + "\n")


class ChatClient:
    retry_delay_s = 5.0

    def __init__(
        self,
        run_dir,
        ledger,
        session_id,
        allowed_models,
        allow_paid=False,
        max_concurrency=16,
        max_tokens=32_000,
        timeout_s=600,
        *,
        provider="go",
        max_requests=None,
        resume=False,
    ):
        self.calls_path = Path(run_dir) / ("muse_calls.jsonl" if provider == "muse" else "api_calls.jsonl")
        self.calls_path.parent.mkdir(parents=True, exist_ok=True)
        self.allowed_models = set(allowed_models)
        self.requests_path = self.calls_path.parent / "requests.jsonl"
        self.max_requests = max_requests
        self.requests_used = 0
        if max_requests is not None:
            if isinstance(max_requests, bool) or not isinstance(max_requests, int) or max_requests <= 0:
                raise ValueError("max_requests must be a positive int or None.")
            if resume:
                if not self.requests_path.exists():
                    raise FileNotFoundError(
                        f"Resume requires an existing request ledger: {self.requests_path}."
                    )
                self.requests_used = self._request_ledger_count()
            else:
                try:
                    with self.requests_path.open("x"):
                        pass
                except FileExistsError:
                    raise FileExistsError(f"Request ledger already exists: {self.requests_path}.") from None
        self.ledger = ledger
        self.session_id = session_id
        self.allow_paid = allow_paid
        self.semaphore = asyncio.Semaphore(max_concurrency)
        self.queued = 0
        self.blocked_s = 0.0
        self.max_tokens = max_tokens
        self._http = httpx.AsyncClient(
            base_url=ENDPOINTS[provider],
            timeout=timeout_s,
            headers={**headers(load_key(provider)), "x-opencode-session": session_id},
        )

    def _request_ledger_count(self):
        content = self.requests_path.read_text()
        if content and not content.endswith("\n"):
            raise ValueError(f"Malformed request ledger {self.requests_path}: missing trailing newline.")
        used = 0
        for line in content.splitlines():
            used += 1
            try:
                row = json.loads(line)
            except ValueError as error:
                raise ValueError(f"Malformed request ledger: {self.requests_path}.") from error
            if not isinstance(row, dict):
                raise ValueError(f"Malformed request ledger: {self.requests_path}.")
            limit = row.get("limit")
            if isinstance(limit, bool) or not isinstance(limit, int) or limit != self.max_requests:
                raise ValueError(
                    f"Request ledger {self.requests_path} has a limit mismatch for max_requests={self.max_requests}."
                )
            ordinal = row.get("ordinal")
            model = row.get("model")
            prompt_sha256 = row.get("prompt_sha256")
            valid_hash = (
                isinstance(prompt_sha256, str)
                and len(prompt_sha256) == 64
                and all(character in "0123456789abcdefABCDEF" for character in prompt_sha256)
            )
            reserved_at = row.get("time")
            valid_time = "time" not in row or (
                not isinstance(reserved_at, bool)
                and isinstance(reserved_at, (int, float))
                and math.isfinite(reserved_at)
            )
            if (
                isinstance(ordinal, bool)
                or not isinstance(ordinal, int)
                or ordinal != used
                or ordinal > self.max_requests
                or not isinstance(model, str)
                or not model
                or model not in self.allowed_models
                or not valid_hash
                or not valid_time
            ):
                raise ValueError(f"Malformed request ledger: {self.requests_path}.")
        provider_entries = 0
        if self.calls_path.exists():
            provider_entries = sum(1 for line in self.calls_path.read_text().splitlines() if line.strip())
        if provider_entries > used:
            raise ValueError(
                f"Request ledger {self.requests_path} has {used} reservations but provider log "
                f"{self.calls_path} has {provider_entries} entries."
            )
        return used

    def _reserve_request(self, model, prompt_sha256):
        if self.max_requests is None:
            self.requests_used += 1
            return
        if self.requests_used >= self.max_requests:
            raise RequestBudgetExhausted(
                f"Request budget exhausted: {self.requests_used} of {self.max_requests} requests already reserved."
            )
        ordinal = self.requests_used + 1
        row = {
            "ordinal": ordinal,
            "model": model,
            "prompt_sha256": prompt_sha256,
            "limit": self.max_requests,
            "time": time.time(),
        }
        with self.requests_path.open("a") as stream:
            stream.write(json.dumps(row) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        self.requests_used = ordinal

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
        """Return the reply text, or None on failure (upstream scores None as a failed program)."""
        if model not in self.allowed_models and not self.allow_paid:
            raise BudgetExhausted(f"{model} is not a free model; pass --allow-paid to use it.")
        self.ledger.check()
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
            body["reasoning_effort"] = effort
        record = {
            "role": role.get(),
            "model": model,
            "reasoning_effort": effort,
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
                    self._reserve_request(model, record["prompt_sha256"])
                    response = await self._http.post("/chat/completions", json=body)
                    payload: Any
                    status, payload = response.status_code, response.json()
                except (httpx.HTTPError, ValueError) as error:
                    status, payload = None, {"error": f"{type(error).__name__}: {error}"}
                finished, blocked = time.time(), self.blocked_s - blocked_at_start
            usage = payload.get("usage") or {}
            self.ledger.add(list_cost(usage), model=model, role=record["role"], session=self.session_id)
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
            retry = status is None or status >= 500 or (status == 429 and "quota" not in str(payload).lower())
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


class GoClient(ChatClient):
    def __init__(self, run_dir, ledger, session_id, free_models, *args, **kwargs):
        super().__init__(run_dir, ledger, session_id, free_models, *args, **kwargs)

"""Offline frontier CLI, conversation and request-budget integration checks."""

import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from edgar_study import cli as cli_module
from edgar_study.frontier.runner import Search, _Live, execute, run, settings
from edgar_study.go_client import RequestBudgetExhausted
from edgar_study.upstream import import_upstream

ROOT = Path(__file__).resolve().parents[3]
GOOD = {"equation": "b+a*cos(theta)", "initial": {"b": 2, "a": 1}}
IDEA = {"title": "Harmonic", "mechanism": "harmonic", "change": "Add a cosine."}


def cohort():
    x = np.tile(np.linspace(0, 2 * np.pi, 48, endpoint=False), (10, 1))
    return x, 2 + np.cos(x)


def test_max_requests_is_positive_persisted_and_immutable_on_resume():
    options = settings(SimpleNamespace(max_requests=7))
    assert options["max_requests"] == 7
    assert settings(SimpleNamespace(), options) == options
    assert settings(SimpleNamespace(max_requests=7), options) == options
    with pytest.raises(SystemExit, match="same"):
        settings(SimpleNamespace(max_requests=8), options)
    with pytest.raises(SystemExit, match="positive"):
        settings(SimpleNamespace(max_requests=0))
    with pytest.raises(ValueError, match="positive"):
        Search(max_requests=0)
    with pytest.raises(ValueError, match="positive"):
        Search(max_requests=-2)
    with pytest.raises(ValueError, match="positive"):
        Search(max_requests=1.5)
    uncapped = {key: value for key, value in settings(SimpleNamespace()).items() if key != "max_requests"}
    assert settings(SimpleNamespace(), uncapped)["max_requests"] is None
    with pytest.raises(SystemExit, match="same"):
        settings(SimpleNamespace(max_requests=3), uncapped)


def test_frontier_cli_parses_optional_positive_max_requests(tmp_path, monkeypatch):
    captured = {}
    monkeypatch.setattr(
        cli_module, "_load", lambda module, name: lambda args: captured.__setitem__("args", args)
    )
    base = ["edgar", "frontier", "--dataset", "data.npy", "--output", str(tmp_path / "run")]
    monkeypatch.setattr(sys, "argv", [*base, "--max-requests", "5"])
    cli_module.main()
    assert captured["args"].max_requests == 5
    assert settings(captured["args"])["max_requests"] == 5
    monkeypatch.setattr(sys, "argv", base)
    cli_module.main()
    assert settings(captured["args"])["max_requests"] is None
    monkeypatch.setattr(sys, "argv", [*base, "--max-requests", "0"])
    with pytest.raises(SystemExit) as excinfo:
        cli_module.main()
    assert excinfo.value.code == 2


def _denied_repair_run(output):
    class DeniedRepair:
        def __init__(self):
            self.requests_used = 0
            self.calls = []

        async def submit(self, batch, prompt):
            self.calls.append("submit")
            self.requests_used = 1
            invalid = {"equation": "a*log(theta)", "initial": {"a": 1}}
            self.first_reply = json.dumps({"idea": IDEA, "equations": [GOOD, invalid]})
            return self.first_reply

        async def retry(self, batch, prompt, history):
            self.calls.append("retry")
            raise RequestBudgetExhausted("request budget exhausted")

    stub = DeniedRepair()
    x, y = cohort()
    result = asyncio.run(
        execute(
            import_upstream(ROOT),
            stub,
            (x, y),
            (x, y),
            output,
            batches=3,
            k=2,
            max_iter=0,
            max_requests=1,
        )
    )
    return result, stub


def test_denied_repair_preserves_partial_episode_and_stops_terminally(tmp_path):
    result, stub = _denied_repair_run(tmp_path)
    assert stub.calls == ["submit", "retry"]
    assert result["status"] == "request_budget_exhausted"
    assert result["config"]["max_requests"] == 1
    assert result["requests_used"] == 1
    assert len(result["episodes"]) == 1
    event = result["episodes"][0]
    assert event["ended"] == "request_budget_exhausted"
    assert event["reply"] == stub.first_reply
    assert event["turns"] == []
    assert [row["status"] for row in event["candidates"]] == ["fitted", "invalid"]
    assert result["shortlist"]["idea-1"]["equation"] == GOOD["equation"]
    assert result["confirmation"] == []
    for key in ("confirmation_baseline", "claims", "selection", "locked"):
        assert key not in result
    assert "active_probe" not in result
    assert json.loads((tmp_path / "wave.json").read_text()) == result


def test_denied_repair_after_completed_check_turn_preserves_reply_and_turn(tmp_path):
    class DeniedAfterCheck:
        def __init__(self):
            self.requests_used = 0
            self.calls = []
            statement = {"equation": "y = b + a*cos(theta)", "initial": {"b": 2, "a": 1}}
            self.first_reply = json.dumps({"check": [statement, GOOD]})
            invalid = {"equation": "a*log(theta)", "initial": {"a": 1}}
            self.second_reply = json.dumps({"idea": IDEA, "equations": [GOOD, invalid]})

        async def submit(self, batch, prompt):
            self.calls.append("submit")
            self.requests_used = 1
            return self.first_reply

        async def retry(self, batch, prompt, history):
            self.calls.append("retry")
            if len(history) == 1:
                self.requests_used = 2
                return self.second_reply
            raise RequestBudgetExhausted("request budget exhausted")

    stub = DeniedAfterCheck()
    x, y = cohort()
    result = asyncio.run(
        execute(
            import_upstream(ROOT),
            stub,
            (x, y),
            (x, y),
            tmp_path,
            batches=1,
            k=2,
            max_iter=0,
            max_requests=2,
        )
    )
    assert stub.calls == ["submit", "retry", "retry"]
    assert result["status"] == "request_budget_exhausted"
    assert result["requests_used"] == 2
    event = result["episodes"][0]
    assert event["reply"] == stub.first_reply
    assert event["ended"] == "request_budget_exhausted"
    assert len(event["turns"]) == 1
    turn = event["turns"][0]
    assert turn["kind"] == "check"
    assert "Check results:" in turn["instruction"]
    assert turn["reply"] == stub.second_reply
    assert [row["status"] for row in event["candidates"]] == ["fitted", "invalid"]
    assert result["shortlist"]["idea-1"]["equation"] == GOOD["equation"]
    assert result["confirmation"] == []


def test_exhausted_checkpoint_resumes_terminally_without_calls(tmp_path):
    result, _ = _denied_repair_run(tmp_path)

    class Fail:
        async def submit(self, batch, prompt):
            raise AssertionError("terminal resume called the proposer")

        async def retry(self, batch, prompt, history):
            raise AssertionError("terminal resume called the proposer")

    x, y = cohort()
    resumed = asyncio.run(
        execute(
            import_upstream(ROOT),
            Fail(),
            (x, y),
            (x, y),
            tmp_path,
            batches=3,
            k=2,
            max_iter=0,
            max_requests=1,
            resume=True,
        )
    )
    assert resumed == result
    with pytest.raises(ValueError, match="configuration"):
        asyncio.run(
            execute(
                import_upstream(ROOT),
                Fail(),
                (x, y),
                (x, y),
                tmp_path,
                batches=3,
                k=2,
                max_iter=0,
                max_requests=2,
                resume=True,
            )
        )


def test_successful_last_request_completes(tmp_path):
    class LastRequest:
        def __init__(self):
            self.requests_used = 0

        async def submit(self, batch, prompt):
            self.requests_used = 1
            return json.dumps({"idea": IDEA, "equations": [GOOD]})

        async def retry(self, batch, prompt, history):
            raise AssertionError("no repair turn should be needed")

    x, y = cohort()
    result = asyncio.run(
        execute(
            import_upstream(ROOT),
            LastRequest(),
            (x, y),
            (x, y),
            tmp_path,
            batches=1,
            k=1,
            max_iter=0,
            max_requests=1,
        )
    )
    assert result["status"] == "complete"
    assert result["requests_used"] == 1
    assert result["config"]["max_requests"] == 1
    assert result["confirmation"]


def test_legacy_wave_without_max_requests_resumes_uncapped_only(tmp_path):
    class Flaky:
        def __init__(self):
            self.calls = 0

        async def submit(self, batch, prompt):
            self.calls += 1
            if self.calls == 1:
                return json.dumps({"idea": IDEA, "equations": [GOOD]})
            raise InterruptedError

        async def retry(self, batch, prompt, history):
            raise AssertionError("no repair turn expected")

    x, y = cohort()
    options = dict(batches=2, k=1, max_iter=0, new_probability=0)
    with pytest.raises(InterruptedError):
        asyncio.run(execute(import_upstream(ROOT), Flaky(), (x, y), (x, y), tmp_path, **options))
    paused = json.loads((tmp_path / "wave.json").read_text())
    paused["config"].pop("max_requests", None)
    paused.pop("requests_used", None)
    (tmp_path / "wave.json").write_text(json.dumps(paused))

    class Fail:
        async def submit(self, batch, prompt):
            raise AssertionError("mismatched resume called the proposer")

        async def retry(self, batch, prompt, history):
            raise AssertionError("mismatched resume called the proposer")

    with pytest.raises(ValueError, match="configuration"):
        asyncio.run(
            execute(
                import_upstream(ROOT),
                Fail(),
                (x, y),
                (x, y),
                tmp_path,
                resume=True,
                max_requests=5,
                **options,
            )
        )

    class ResumeStub:
        async def submit(self, batch, prompt):
            return json.dumps([{"equation": "b+a*sin(theta)", "initial": {"b": 2, "a": 1}}])

        async def retry(self, batch, prompt, history):
            raise AssertionError("no repair turn expected")

    result = asyncio.run(
        execute(import_upstream(ROOT), ResumeStub(), (x, y), (x, y), tmp_path, resume=True, **options)
    )
    assert result["status"] == "complete"
    assert result["config"]["max_requests"] is None
    assert "requests_used" not in result


def test_denied_first_submit_of_later_batch_preserves_completed_episodes(tmp_path):
    class DeniedSecond:
        def __init__(self):
            self.requests_used = 0
            self.calls = []

        async def submit(self, batch, prompt):
            self.calls.append("submit")
            if self.calls.count("submit") == 1:
                self.requests_used = 1
                return json.dumps({"idea": IDEA, "equations": [GOOD]})
            raise RequestBudgetExhausted("request budget exhausted")

        async def retry(self, batch, prompt, history):
            raise AssertionError("denied submit should not reach retry")

    x, y = cohort()
    result = asyncio.run(
        execute(
            import_upstream(ROOT),
            DeniedSecond(),
            (x, y),
            (x, y),
            tmp_path,
            batches=2,
            k=1,
            max_iter=0,
            max_requests=1,
        )
    )
    assert result["status"] == "request_budget_exhausted"
    assert result["requests_used"] == 1
    assert len(result["episodes"]) == 2
    assert result["episodes"][0]["candidates"][0]["status"] == "fitted"
    assert result["episodes"][1]["candidates"] == []
    assert result["episodes"][1]["reply"] is None
    assert result["episodes"][1]["turns"] == []
    assert result["episodes"][1]["ended"] == "request_budget_exhausted"
    assert set(result["shortlist"]) == {"idea-1"}
    assert result["confirmation"] == []


def test_capped_interrupted_run_resumes_with_same_cap_and_completes_on_last_request(tmp_path):
    class Flaky:
        def __init__(self):
            self.requests_used = 0
            self.calls = 0

        async def submit(self, batch, prompt):
            self.calls += 1
            if self.calls == 1:
                self.requests_used = 1
                return json.dumps({"idea": IDEA, "equations": [GOOD]})
            raise InterruptedError

        async def retry(self, batch, prompt, history):
            raise AssertionError("no repair turn expected")

    x, y = cohort()
    options = dict(batches=2, k=1, max_iter=0, new_probability=0, max_requests=2)
    with pytest.raises(InterruptedError):
        asyncio.run(execute(import_upstream(ROOT), Flaky(), (x, y), (x, y), tmp_path, **options))
    paused = json.loads((tmp_path / "wave.json").read_text())
    assert paused["status"] == "exploring"
    assert paused["config"]["max_requests"] == 2
    assert paused["requests_used"] == 1
    assert len(paused["episodes"]) == 1

    class Fail:
        async def submit(self, batch, prompt):
            raise AssertionError("mismatched resume called the proposer")

        async def retry(self, batch, prompt, history):
            raise AssertionError("mismatched resume called the proposer")

    with pytest.raises(ValueError, match="configuration"):
        asyncio.run(
            execute(
                import_upstream(ROOT),
                Fail(),
                (x, y),
                (x, y),
                tmp_path,
                resume=True,
                **{**options, "max_requests": 3},
            )
        )

    class ResumeStub:
        def __init__(self):
            self.requests_used = 1

        async def submit(self, batch, prompt):
            self.requests_used = 2
            return json.dumps([{"equation": "b+a*sin(theta)", "initial": {"b": 2, "a": 1}}])

        async def retry(self, batch, prompt, history):
            raise AssertionError("no repair turn expected")

    result = asyncio.run(
        execute(import_upstream(ROOT), ResumeStub(), (x, y), (x, y), tmp_path, resume=True, **options)
    )
    assert result["status"] == "complete"
    assert result["requests_used"] == 2
    assert len(result["episodes"]) == 2


def test_live_exposes_client_requests_used_including_denied_retry():
    class Client:
        requests_used = 0

    class Batch:
        async def submit(self, client, prompt, **kwargs):
            client.requests_used += 1
            if prompt == "again":
                raise RequestBudgetExhausted("request budget exhausted")
            return "reply"

    client = Client()
    live = _Live(client, "model")
    assert asyncio.run(live.submit(Batch(), "question")) == "reply"
    assert live.requests_used == 1
    with pytest.raises(RequestBudgetExhausted):
        asyncio.run(live.retry(Batch(), "again", [("reply", "again")]))
    assert live.requests_used == 2


def test_run_passes_budget_to_client_only_when_capped_and_exits_nonzero(tmp_path, monkeypatch):
    from edgar_study.frontier import runner as frontier_runner

    captured = {}
    state = {"status": "request_budget_exhausted"}

    class FakeClient:
        def __init__(self, *args, **kwargs):
            captured["client_kwargs"] = kwargs
            self.requests_used = kwargs.get("max_requests", 0)

        async def close(self):
            pass

    async def fake_execute(*args, **kwargs):
        captured["execute_kwargs"] = kwargs
        return {"status": state["status"]}

    free_entry = {
        "cost": {"text": {"input": {"price": 0}, "output": {"price": 0}}},
        "modalities": {"input": ["text", "image/png"]},
    }
    monkeypatch.setattr(
        frontier_runner, "fetch_models", lambda key, provider="go": {"hy4-flash-free": free_entry}
    )
    monkeypatch.setattr(frontier_runner, "load_key", lambda provider="go": "test-key")
    monkeypatch.setattr(
        frontier_runner,
        "import_upstream",
        lambda path: {"utils": SimpleNamespace(extract_stimulus_related_response=None)},
    )
    monkeypatch.setattr(frontier_runner, "load_dataset", lambda path, extractor: (None, None, "synthetic"))
    monkeypatch.setattr(
        frontier_runner,
        "prepare",
        lambda response, angles, cohort_name: (
            np.zeros((3, 1)),
            np.zeros((3, 1)),
            {},
            {"eligible_cell_ids": np.array([10, 11, 12])},
        ),
    )
    monkeypatch.setattr(frontier_runner, "discovery_partition", lambda groups: (np.array([0]), np.array([1])))
    monkeypatch.setattr(frontier_runner, "ChatClient", FakeClient)
    monkeypatch.setattr(frontier_runner, "execute", fake_execute)

    output = tmp_path / "capped"
    args = SimpleNamespace(
        output=output, resume=False, upstream=Path("upstream"), dataset=Path("data.npy"), max_requests=4
    )
    with pytest.raises(SystemExit) as excinfo:
        run(args)
    assert excinfo.value.code == 1
    assert captured["client_kwargs"]["max_requests"] == 4
    assert captured["client_kwargs"]["resume"] is False
    assert captured["execute_kwargs"]["max_requests"] == 4
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["max_requests"] == 4
    (output / "wave.json").write_text("{}")

    with pytest.raises(SystemExit, match="same"):
        run(
            SimpleNamespace(
                output=output,
                resume=True,
                upstream=Path("upstream"),
                dataset=Path("data.npy"),
                max_requests=9,
            )
        )
    state["status"] = "complete"
    run(SimpleNamespace(output=output, resume=True, upstream=Path("upstream"), dataset=Path("data.npy")))
    assert captured["client_kwargs"]["max_requests"] == 4
    assert captured["client_kwargs"]["resume"] is True
    assert captured["execute_kwargs"]["max_requests"] == 4

    uncapped = tmp_path / "uncapped"
    state["status"] = "complete"
    run(SimpleNamespace(output=uncapped, resume=False, upstream=Path("upstream"), dataset=Path("data.npy")))
    assert "max_requests" not in captured["client_kwargs"]
    assert "resume" not in captured["client_kwargs"]
    assert captured["execute_kwargs"]["max_requests"] is None
    assert json.loads((uncapped / "manifest.json").read_text())["max_requests"] is None

import sys

import pytest

from edgar_study import cli


def frontier_args(monkeypatch, *extra):
    captured = {}

    def fake_load(module, name):
        def command(args):
            captured["args"] = args

        return command

    monkeypatch.setattr(cli, "_load", fake_load)
    monkeypatch.setattr(
        sys, "argv", ["edgar", "frontier", "--dataset", "data.npy", "--output", "run", *extra]
    )
    cli.main()
    return captured["args"]


def test_frontier_defaults_to_the_existing_confirming_run(monkeypatch):
    args = frontier_args(monkeypatch)
    assert getattr(args, "exploration_only", False) is False
    assert getattr(args, "finalize", False) is False


def test_frontier_exploration_only_is_an_explicit_flag(monkeypatch):
    args = frontier_args(monkeypatch, "--exploration-only")
    assert args.exploration_only is True


def test_frontier_rejects_exploration_only_with_finalize(monkeypatch):
    with pytest.raises(SystemExit):
        frontier_args(monkeypatch, "--exploration-only", "--finalize")


def test_frontier_finalize_still_selects_the_downstream_stages(monkeypatch):
    args = frontier_args(monkeypatch, "--finalize")
    assert args.finalize is True
    assert getattr(args, "exploration_only", False) is False

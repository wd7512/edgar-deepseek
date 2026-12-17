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


def test_solver_step_budget_is_opt_in():
    parser = cli.build_parser()
    args = ["solver-bench", "--output", "out", "--solver", "rust"]
    assert parser.parse_args(args).max_steps is None
    assert parser.parse_args([*args, "--max-steps", "20"]).max_steps == 20
    assert parser.parse_args([*args, "--max-steps", "30", "--plateau", "0.001"]).plateau == 0.001
    assert (
        parser.parse_args([*args, "--max-steps", "30", "--plateau", "0.003", "--patience", "3"]).patience == 3
    )


@pytest.mark.parametrize(
    "extra",
    [["--ftol", "0.01"], ["--max-steps", "9", "--plateau", "0.01"], ["--max-steps", "30", "--ftol", "nan"]],
)
def test_reject_invalid_stopping_rules(extra, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["edgar", "solver-bench", "--solver", "rust", "--output", "out", *extra])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 2
    assert "unrecognized" not in capsys.readouterr().err


@pytest.mark.parametrize("solver,steps", [("jax", "5"), ("rust", "0"), ("rust", "-1"), ("rust", "1.5")])
def test_invalid_step_budget_fails_before_loading_data(solver, steps, monkeypatch, capsys):
    args = ["edgar", "solver-bench", "--output", "out", "--solver", solver, "--max-steps", steps]
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 2
    assert "--max-steps" in capsys.readouterr().err

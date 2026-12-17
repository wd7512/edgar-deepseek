import sys

import pytest

from edgar_study import cli


def parse_solver_bench(*extra):
    return cli.build_parser().parse_args(["solver-bench", "--output", "out", *extra])


def test_solver_bench_max_steps_defaults_to_none():
    assert parse_solver_bench("--solver", "rust").max_steps is None
    assert parse_solver_bench("--solver", "jax").max_steps is None


def test_solver_bench_max_steps_accepts_positive_int_for_rust():
    args = parse_solver_bench("--solver", "rust", "--max-steps", "7")
    assert args.max_steps == 7
    assert isinstance(args.max_steps, int)


@pytest.mark.parametrize("value", ["0", "-1", "-5"])
def test_solver_bench_max_steps_rejects_non_positive_values(value, monkeypatch, capsys):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "edgar",
            "solver-bench",
            "--dataset",
            "missing.npy",
            "--output",
            "out",
            "--solver",
            "rust",
            "--max-steps",
            value,
        ],
    )
    with pytest.raises(SystemExit) as excinfo:
        cli.main()
    assert excinfo.value.code == 2
    error = capsys.readouterr().err
    assert "--max-steps" in error
    assert "must be a positive integer" in error


@pytest.mark.parametrize("value", ["abc", "1.5", "1e3"])
def test_solver_bench_max_steps_rejects_non_integer_values(value, monkeypatch, capsys):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "edgar",
            "solver-bench",
            "--dataset",
            "missing.npy",
            "--output",
            "out",
            "--solver",
            "rust",
            "--max-steps",
            value,
        ],
    )
    with pytest.raises(SystemExit) as excinfo:
        cli.main()
    assert excinfo.value.code == 2
    error = capsys.readouterr().err
    assert "--max-steps" in error
    assert "invalid" in error


def test_solver_bench_max_steps_rejects_jax_before_loading_dataset(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "edgar",
            "solver-bench",
            "--dataset",
            str(tmp_path / "missing.npy"),
            "--output",
            str(tmp_path / "out"),
            "--solver",
            "jax",
            "--max-steps",
            "5",
        ],
    )
    with pytest.raises(SystemExit) as excinfo:
        cli.main()
    assert excinfo.value.code == 2
    error = capsys.readouterr().err
    assert "--max-steps is only allowed with --solver rust" in error
    assert not (tmp_path / "out").exists()

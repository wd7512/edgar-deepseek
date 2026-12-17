"""Time a solver on D3 exploration data with the same float32 reference scoring."""

import json
import time
from collections import Counter

import jax.numpy as jnp
import numpy as np
import symbfitrs

from edgar_study import fitting
from edgar_study.frontier import benchmark, compare, protocol, refit


def select(model, fits, xt, yt):
    """Choose among fitted rows by training SSE under D3's response-band rule."""
    starts, cells, count = fits.shape
    params = fits.reshape(-1, count)
    cost, _ = fitting._least_squares(model, jnp.tile(xt, (starts, 1)), jnp.tile(yt, (starts, 1)))
    costs = np.asarray(cost(jnp.asarray(params))).reshape(starts, cells)
    valid = np.isfinite(costs) & np.isfinite(fits).all(axis=2)
    if not valid.any(axis=0).all():
        raise ValueError(f"{int((~valid.any(axis=0)).sum())} cells have no finite training fit.")
    band = np.tile(fitting.response_band(yt), (starts, 1))
    inside = fitting.within_band(model, params, band).reshape(starts, cells) & valid
    fallback = ~inside.any(axis=0)
    eligible = inside | (fallback & valid)
    winner = np.where(eligible, costs, np.inf).argmin(axis=0)
    return fits[winner, np.arange(cells)], {
        "guard_fallback_cells": int(fallback.sum()),
        "invalid_training_fits": int((~valid).sum()),
    }


def timed_fit(
    spec, cohort, proposal, solver, repeats, *, max_steps=None, ftol=None, plateau=None, patience=1
):
    """Include expression translation, fitting, training selection and held-out scoring in elapsed time."""
    from edgar_study.frontier import rust_expr, rust_solver

    diagnostics = {}

    def train(model, estimator, xt, yt, max_iter, *, starts, seed):
        expr = rust_expr.compile_model(spec.name, proposal)
        if tuple(expr.params) != tuple(spec.names):
            raise ValueError("Solver parameter order differs from the reference.")
        own = np.asarray([estimator(x, y) for x, y in zip(xt, yt, strict=True)], dtype=np.float32)
        initial = protocol.jittered_starts(own, xt, yt, starts, seed, protocol.JITTER)
        fitted, info = rust_solver.solve(
            expr,
            xt,
            yt,
            initial,
            max_iter=max_iter,
            max_steps=max_steps,
            ftol=fitting.LM_BOUNDED_TOLERANCE if ftol is None else ftol,
            plateau=plateau,
            patience=patience,
        )
        params, guard = select(model, fitted, xt, yt)
        diagnostics.update(info | guard)
        return params

    if solver not in ("rust", "jax") or repeats < 1:
        raise ValueError("Expected rust or jax and at least one repeat.")
    if solver == "jax" and max_steps is not None:
        raise ValueError("Accepted-step limits require Rust.")
    seconds = []
    result = {}
    drift = 0.0
    for i in range(repeats):
        start = time.perf_counter()
        row = benchmark.fit(
            spec,
            cohort,
            starts=refit.STARTS,
            max_iter=refit.MAX_ITER,
            seed=refit.SEED,
            train_fn=train if solver == "rust" else protocol.fit_training,
        )
        seconds.append(time.perf_counter() - start)
        if "error" in row:
            raise ValueError(row["error"])
        if i == 0:
            result = row | {"diagnostics": dict(diagnostics)}
        else:
            delta = np.asarray(row["cell_mse"]) - np.asarray(result["cell_mse"])
            drift = max(drift, float(np.max(np.abs(delta))))
    return result | {"seconds": seconds, "repeat_max_abs_cell_mse": drift if repeats > 1 else None}


def rust_settings(*, max_steps=None, ftol=None, plateau=None, patience=1):
    """Settings shared by deterministic exploration fits and the benchmark."""
    settings = dict(
        fitter="symbfitrs",
        version=symbfitrs.__version__,
        budget_ms=None,
        starts=refit.STARTS,
        max_iter=refit.MAX_ITER,
        max_nfev=refit.MAX_ITER + 1,
        ftol=fitting.LM_BOUNDED_TOLERANCE if ftol is None else ftol,
        max_step=0.25,
        relative_step=True,
        guard_points=fitting.GUARD_POINTS,
        guarded=True,
        scorer="jax-float32",
    )
    if max_steps is not None:
        settings.update(max_steps=max_steps, max_iter=max_steps, max_nfev=None)
    if plateau is not None:
        settings.update(plateau=plateau, replay_from=10, replay_window=3, patience=patience)
    return settings


def run(args):
    """Benchmark only the frozen shortlist and controls, checkpointing each model."""
    if args.output.exists() or not 1 <= args.cells <= refit.EXPECTED_CELLS:
        raise ValueError("Choose a new output directory and 1 to 791 exploration cells.")
    candidates = refit.shortlist(refit.SNAPSHOT_DEFAULT)
    up, cohort, sha, ids = refit._load_exploration(args.dataset, args.upstream)
    if len(ids) != refit.EXPECTED_CELLS:
        raise ValueError("Unexpected exploration cell count.")
    specs = compare._specs(up, candidates)
    if args.models:
        specs = [spec for spec in specs if spec.name in args.models]
        if len(specs) != len(args.models):
            raise ValueError("Unknown or repeated model ID.")
    cohort = tuple(x[: args.cells] for x in cohort)
    protocol.split_trials(cohort[0])[0].block_until_ready()
    settings = refit._protocol(
        sha, ids[: args.cells], refit._git_sha(refit._repo_root()), refit.SNAPSHOT_DEFAULT
    )
    settings.update(repeats=args.repeats, scorer="jax-float32", models=[s.name for s in specs])
    options = dict(
        max_steps=args.max_steps, ftol=args.ftol, plateau=args.plateau, patience=args.patience or 1
    )
    if args.solver == "rust":
        settings.pop("tolerance")
        settings.update(rust_settings(**options))

    def fit(spec, cohort, **kwargs):
        return timed_fit(spec, cohort, candidates.get(spec.name), args.solver, args.repeats, **options)

    summary = refit.fit_all(
        specs, cohort, args.output, settings, candidates, fit_fn=fit, expected_cells=args.cells
    )
    errors = {k: v["error"] for k, v in summary["models"].items() if "error" in v}
    if errors:
        raise SystemExit(f"Solver failures: {errors}")
    print(args.output / "summary.json")


def paired_report(reference, rust):
    """Bootstrap paired cells, keeping the same resample across every model."""
    left, right = reference["protocol"], rust["protocol"]
    if left["fitter"] != "lm-bounded" or right["fitter"] != "symbfitrs":
        raise ValueError("Expected JAX and Rust results in that order.")
    cap = right.get("max_steps")
    if cap is None:
        if left["max_iter"] != right["max_iter"]:
            raise ValueError("Unmatched solver protocol: max_iter")
    elif (
        type(cap) is not int
        or cap < 1
        or right["max_iter"] != cap
        or left["max_iter"] != refit.MAX_ITER
        or right["max_nfev"] is not None
        or right["budget_ms"] is not None
    ):
        raise ValueError("Invalid accepted-step budget.")
    for field in (
        "cohort",
        "cells",
        "cell_ids",
        "dataset_sha256",
        "dataset_protocol",
        "discovery_partition_seed",
        "trial_seed",
        "protocol",
        "jitter",
        "seed",
        "starts",
        "max_step",
        "relative_step",
        "guarded",
        "guard_points",
        "models",
        "repeats",
        "scorer",
    ):
        if field not in left or left[field] != right.get(field):
            raise ValueError(f"Unmatched solver protocol: {field}")
    names, n = left["models"], left["cells"]
    if (
        left["cohort"] != "exploration"
        or n < 1
        or len(set(left["cell_ids"])) != n
        or len(left["cell_ids"]) != n
    ):
        raise ValueError("Expected unique paired exploration cells.")
    if reference["shortlist"] != rust["shortlist"]:
        raise ValueError("Shortlists differ.")
    if not names or any(list(run["models"]) != names for run in (reference, rust)):
        raise ValueError("Model run incomplete or out of order.")
    deltas = []
    statuses = Counter()
    steps = 0
    elapsed = np.zeros((2, left["repeats"]))
    for name in names:
        rows = [run["models"][name] for run in (reference, rust)]
        if any("error" in row for row in rows) or rows[0]["parameter_names"] != rows[1]["parameter_names"]:
            raise ValueError(f"{name}: failed fit or parameter mismatch.")
        times = np.array([r["seconds"] for r in rows], dtype=float)
        errors = np.array([r["cell_mse"] for r in rows], dtype=float)
        if times.shape != elapsed.shape or not np.isfinite(times).all() or np.any(times <= 0):
            raise ValueError(f"{name}: invalid timing.")
        if errors.shape != (2, n) or not np.isfinite(errors).all() or np.any(errors < 0):
            raise ValueError(f"{name}: invalid per-cell losses.")
        elapsed += times
        deltas.append(errors[1] - errors[0])
        if cap is not None:
            diag = rows[1]["diagnostics"]
            jobs = n * right["starts"]
            if (
                diag["jobs"] != jobs
                or sum(diag["statuses"].values()) != jobs
                or not 0 <= diag["steps"] <= cap * jobs
                or diag["statuses"].get("max_nfev")
                or diag["statuses"].get("deadline")
            ):
                raise ValueError(f"{name}: inconsistent step diagnostics.")
            statuses.update(diag["statuses"])
            steps += diag["steps"]
    differences = np.vstack([*deltas, np.mean(deltas, axis=0)])
    rng = np.random.default_rng(0)
    draws = np.empty((len(differences), 10000))
    for start in range(0, 10000, 250):
        indices = rng.integers(0, n, (250, n))
        draws[:, start : start + 250] = differences[:, indices].mean(axis=2)
    intervals = np.percentile(draws, [2.5, 97.5], axis=1).T
    records = [
        dict(delta_mse=float(d.mean()), ci95=ci.tolist(), lower_mse_cells=int((d < 0).sum()))
        for d, ci in zip(differences, intervals, strict=True)
    ]
    result = dict(
        cells=n,
        direction="rust minus jax",
        models=dict(zip(names, records[:-1], strict=True)),
        average=records[-1],
        jax_seconds=elapsed[0].tolist(),
        rust_seconds=elapsed[1].tolist(),
        speedup=float(elapsed[0].sum() / elapsed[1].sum()),
    )
    if cap is not None:
        result.update(
            rust_max_steps=cap,
            ftol=right["ftol"],
            mean_steps=steps / statuses.total(),
            statuses=dict(statuses),
        )
        if "plateau" in right:
            diagnostics = [r["diagnostics"] for r in rust["models"].values()]
            result.update(
                plateau=right["plateau"],
                patience=right.get("patience", 1),
                replay_only=True,
                mean_selected_steps=sum(d["selected_steps"] for d in diagnostics) / statuses.total(),
                early_selections=sum(d["early_selections"] for d in diagnostics),
            )
    for label, run in (("jax", reference), ("rust", rust)):
        models = run["models"].values()
        training = np.asarray([row["training_mse"] for row in models], dtype=float)
        if training.shape != (len(names),) or not np.isfinite(training).all() or np.any(training < 0):
            raise ValueError(f"{label}: invalid training losses.")
        result[f"{label}_training_mse"] = float(training.mean())
        result[f"{label}_held_mse"] = float(np.mean([row["cell_mse"] for row in models]))
    return result


def report(args):
    """Print paired solver metrics without opening the recording."""
    result = paired_report(json.loads(args.jax.read_text()), json.loads(args.rust.read_text()))
    print(json.dumps(result, allow_nan=False))

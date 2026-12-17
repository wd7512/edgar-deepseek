"""Time a solver on D3 exploration data with the same float32 reference scoring."""

import time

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


def timed_fit(spec, cohort, proposal, solver, repeats):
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
            expr, xt, yt, initial, max_iter=max_iter, ftol=fitting.LM_BOUNDED_TOLERANCE
        )
        params, guard = select(model, fitted, xt, yt)
        diagnostics.update(info | guard)
        return params

    if solver not in ("rust", "jax") or repeats < 1:
        raise ValueError("Expected rust or jax and at least one repeat.")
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


def rust_settings():
    """Settings shared by deterministic exploration fits and the benchmark."""
    return dict(
        fitter="symbfitrs",
        version=symbfitrs.__version__,
        budget_ms=None,
        starts=refit.STARTS,
        max_iter=refit.MAX_ITER,
        max_nfev=refit.MAX_ITER + 1,
        ftol=fitting.LM_BOUNDED_TOLERANCE,
        max_step=0.25,
        relative_step=True,
        guard_points=fitting.GUARD_POINTS,
        guarded=True,
        scorer="jax-float32",
    )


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
    if args.solver == "rust":
        settings.pop("tolerance")
        settings.update(rust_settings())

    def fit(spec, cohort, **kwargs):
        return timed_fit(spec, cohort, candidates.get(spec.name), args.solver, args.repeats)

    summary = refit.fit_all(
        specs, cohort, args.output, settings, candidates, fit_fn=fit, expected_cells=args.cells
    )
    errors = {k: v["error"] for k, v in summary["models"].items() if "error" in v}
    if errors:
        raise SystemExit(f"Solver failures: {errors}")
    print(args.output / "summary.json")

"""Fit native multi-starts with symbfitrs, one job per start and cell."""

import numpy as np
import symbfitrs

_MAX_JOBS_PER_CALL = 512
_MAX_BYTES_PER_CALL = 8 * 1024 * 1024


def _replay(result, threshold, width, patience):
    losses = np.asarray(result.history_loss)
    trace = np.asarray(result.trace)
    size = result.steps + 1
    if losses.shape != (size,) or trace.shape != (size, width) or not np.isfinite(losses).all():
        raise ValueError("Incomplete accepted-step history.")
    streak = 0
    for k in range(10, result.steps):
        slow = losses[k - 3] - losses[k] <= threshold * losses[k - 3]
        streak = streak + 1 if slow else 0
        if streak >= patience:
            return trace[k], result.steps - k
    return result.params, 0


def solve(
    expr, xt, yt, starts, *, max_iter=200, max_steps=None, threads=None, ftol=None, plateau=None, patience=1
):
    """Fit `expr` from every start in `starts` (starts, cells, parameters) on `(xt, yt)`.

    `expr` is a compiled symbfitrs model or a string expression in `theta`. Returns
    `(params, diagnostics)`, where `params` is a float32 array of the same shape as `starts`
    holding each job's fitted parameters in the order symbfitrs reports them, and
    `diagnostics` is a JSON-safe summary of the aggregate statuses, reasons, evaluation
    counts and failures. Every start of every cell is its own job, fitted with no deadline,
    at most `max_iter` accepted steps and `max_iter + 1` evaluations, a relative step limit
    of 0.25 and no parameter boxes. A positive `max_steps` overrides `max_iter`: each job
    then stops after that many accepted steps with no evaluation cap, so rejected trials
    do not consume the budget, and diagnostics report `max_nfev` as None. Jobs run in
    blocks so the float64 copies symbfitrs makes of each cell's data stay bounded, and the
    per-job data passed in are views, never copies. A job that fails, or whose parameters
    or loss are non-finite, becomes a row of NaNs for the caller to score; nothing is
    ranked, guarded or scored here. Optional plateau replay selects an earlier accepted
    iterate using training history, without reducing measured solver work.
    """
    if expr is None:
        raise ValueError("solve requires an expression.")
    max_iter = _count(max_iter, "max_iter", 0)
    if max_steps is not None:
        max_steps = _count(max_steps, "max_steps", 1)
    if plateau is not None and (max_steps is None or max_steps < 10 or not 0 < plateau < float("inf")):
        raise ValueError("Plateau replay needs a positive finite threshold and at least ten steps.")
    patience = _count(patience, "patience", 1)
    if patience > 1 and (plateau is None or max_steps is None or patience + 9 > max_steps):
        raise ValueError("Patience requires enough plateau checks within the step budget.")
    if threads is not None:
        threads = _count(threads, "threads", 1)
    xt = np.asarray(xt)
    yt = np.asarray(yt)
    starts = np.asarray(starts)
    if xt.ndim != 2 or yt.ndim != 2:
        raise ValueError(f"xt and yt must be 2-D, got shapes {xt.shape} and {yt.shape}.")
    if xt.shape != yt.shape:
        raise ValueError(f"xt and yt must have the same shape, got {xt.shape} and {yt.shape}.")
    if starts.ndim != 3:
        raise ValueError(f"starts must be 3-D (starts, cells, parameters), got shape {starts.shape}.")
    n_starts, n_cells, n_parameters = starts.shape
    if n_cells != xt.shape[0]:
        raise ValueError(f"starts has {n_cells} cells but xt has {xt.shape[0]}.")
    model_parameters = getattr(expr, "params", None)
    if model_parameters is not None and len(model_parameters) != n_parameters:
        raise ValueError(f"Expression has {len(model_parameters)} parameters, starts have {n_parameters}.")
    params = np.full(starts.shape, np.nan, dtype=np.float32)
    pool = symbfitrs.Pool(threads=threads)
    pool_threads = getattr(pool, "threads", None)
    statuses, reasons, messages = {}, {}, {}
    failures = nonfinite = nfev_total = steps_total = 0
    discarded = early = 0
    jobs_total = n_starts * n_cells
    per_call = _jobs_per_call(xt.shape[1], jobs_total)
    for begin in range(0, jobs_total, per_call):
        end = min(begin + per_call, jobs_total)
        results = pool.fit_many(
            _jobs(expr, xt, yt, starts, begin, end, n_cells),
            variables=_variables(expr),
            budget_ms=None,
            max_iterations=max_iter if max_steps is None else None,
            max_nfev=max_iter + 1 if max_steps is None else None,
            max_steps=max_steps,
            ftol=ftol,
            step_limit=0.25,
            progress=False,
            trace=plateau is not None,
            record_history=plateau is not None,
        )
        if len(results) != end - begin:
            raise RuntimeError(f"fit_many returned {len(results)} results for {end - begin} jobs.")
        for offset, result in enumerate(results):
            start, cell = divmod(begin + offset, n_cells)
            status = str(getattr(result, "status", "") or "error")
            reason = str(getattr(result, "reason", "") or "")
            message = str(getattr(result, "message", "") or "")
            statuses[status] = statuses.get(status, 0) + 1
            reasons[reason] = reasons.get(reason, 0) + 1
            nfev_total += _tally(getattr(result, "nfev", 0))
            steps_total += _tally(getattr(result, "steps", 0))
            row, row_nonfinite = _row(result, status, n_parameters)
            nonfinite += row_nonfinite
            if row is None:
                failures += 1
                if message:
                    messages[message] = messages.get(message, 0) + 1
            else:
                if plateau is not None:
                    row, skipped = _replay(result, plateau, n_parameters, patience)
                    discarded += skipped
                    early += int(skipped > 0)
                params[start, cell] = row
    diagnostics = {
        "cells": int(n_cells),
        "starts": int(n_starts),
        "parameters": int(n_parameters),
        "jobs": int(jobs_total),
        "max_iter": max_steps if max_steps is not None else max_iter,
        "max_steps": int(max_steps) if max_steps is not None else None,
        "max_nfev": int(max_iter + 1) if max_steps is None else None,
        "ftol": ftol,
        "threads": int(pool_threads) if pool_threads is not None else threads,
        "statuses": {key: statuses[key] for key in sorted(statuses)},
        "reasons": {key: reasons[key] for key in sorted(reasons)},
        "messages": {key: messages[key] for key in sorted(messages)},
        "nfev": int(nfev_total),
        "steps": int(steps_total),
        "failures": int(failures),
        "nonfinite": int(nonfinite),
    }
    if plateau is not None:
        diagnostics.update(
            plateau=plateau, patience=patience, selected_steps=steps_total - discarded, early_selections=early
        )
    return params, diagnostics


def _count(value, name, minimum):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer, got {value!r}.")
    value = int(value)
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}, got {value}.")
    return value


def _tally(value):
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return 0


def _variables(expr):
    variables = getattr(expr, "variables", None)
    if variables:
        return tuple(str(name) for name in variables)
    return ("theta",)


def _jobs_per_call(trials, total):
    if total <= 0:
        return 1
    if trials <= 0:
        return min(total, _MAX_JOBS_PER_CALL)
    by_bytes = _MAX_BYTES_PER_CALL // (16 * trials)
    return max(1, min(_MAX_JOBS_PER_CALL, by_bytes))


def _jobs(expr, xt, yt, starts, begin, end, n_cells):
    for index in range(begin, end):
        start, cell = divmod(index, n_cells)
        yield (expr, xt[cell], yt[cell], starts[start, cell])


def _row(result, status, n_parameters):
    try:
        loss = float(result.loss)
    except (AttributeError, TypeError, ValueError):
        loss = np.nan
    try:
        fitted = np.asarray(result.params, dtype=np.float64)
    except (TypeError, ValueError):
        return None, False
    if fitted.shape != (n_parameters,):
        return None, False
    nonfinite = not (np.isfinite(fitted).all() and np.isfinite(loss))
    if status in ("failure", "error") or nonfinite:
        return None, bool(nonfinite)
    row = fitted.astype(np.float32)
    if not np.isfinite(row).all():
        return None, True
    return row, False

"""Paired held-out MSE contrasts between frontier models and both controls.

Each contrast is candidate minus control, paired by cell. Its interval is the
percentile 95% interval of a cell bootstrap that resamples cells with
replacement and recomputes the mean paired difference. One ``default_rng(seed)``
stream of index draws, generated in chunks, is reused for every contrast.

Both controls (``double_gaussian`` and ``paper_equation``) are required and
valid. An invalid candidate becomes an ``{error}`` entry; a missing, failed or
invalid control, or controls with incompatible cell counts, raises instead of
yielding a partial comparison.
"""

import operator

import numpy as np

CONTROLS = ("double_gaussian", "paper_equation")
_CHUNK = 1000


def _parse(name, value):
    if not isinstance(value, dict):
        raise ValueError(f"model {name!r} is not a mapping")
    missing = [key for key in ("parameters", "mse", "training_mse", "cell_mse") if key not in value]
    if missing:
        raise ValueError(f"model {name!r} is missing {', '.join(missing)}")
    try:
        cells = np.asarray(value["cell_mse"], dtype=float)
        mse = float(value["mse"])
        training_mse = float(value["training_mse"])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"model {name!r} has invalid numeric inputs: {exc}") from exc
    try:
        parameters = operator.index(value["parameters"])
    except TypeError:
        try:
            as_float = float(value["parameters"])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"model {name!r} has invalid parameters: {exc}") from exc
        if not np.isfinite(as_float) or not as_float.is_integer():
            raise ValueError(f"model {name!r} has invalid parameters: {value['parameters']!r}") from None
        parameters = int(as_float)
    if cells.ndim != 1 or cells.size == 0:
        raise ValueError(f"model {name!r} must have a nonempty one-dimensional cell_mse list")
    if not (np.isfinite(cells).all() and np.isfinite(mse) and np.isfinite(training_mse)):
        raise ValueError(f"model {name!r} has nonfinite mse, training_mse or cell_mse values")
    if "cell_training_mse" in value:
        try:
            training_cells = np.asarray(value["cell_training_mse"], dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"model {name!r} has invalid cell_training_mse values: {exc}") from exc
        if (
            training_cells.ndim != 1
            or len(training_cells) != len(cells)
            or not np.isfinite(training_cells).all()
        ):
            raise ValueError(f"model {name!r} has incompatible or nonfinite cell_training_mse values")
    return {"parameters": parameters, "mse": mse, "training_mse": training_mse, "cells": cells}


def paired_intervals(diffs, *, draws=10000, seed=0):
    """Resample aligned per-cell differences with shared draws across all contrasts."""
    if not diffs:
        return {}
    n = len(next(iter(diffs.values())))
    if not n or any(diff.shape != (n,) or not np.isfinite(diff).all() for diff in diffs.values()):
        raise ValueError("Expected finite differences for the same cells.")
    bootstraps = {key: np.empty(draws) for key in diffs}
    rng = np.random.default_rng(seed)
    for start in range(0, draws, _CHUNK):
        stop = min(start + _CHUNK, draws)
        indices = rng.integers(0, n, size=(stop - start, n))
        for key, diff in diffs.items():
            bootstraps[key][start:stop] = diff[indices].mean(axis=1)
    return {
        key: dict(delta_mse=float(diff.mean()), ci95=np.percentile(bootstraps[key], [2.5, 97.5]).tolist())
        for key, diff in diffs.items()
    }


def summarize(models: dict, *, draws=10000, seed=0) -> dict:
    """Summarize each model against both controls by paired cell bootstrap.

    Returns a dict keyed by model name. Valid models map to ``mse``,
    ``training_mse``, ``parameters``, ``n`` and ``versus`` contrasts against
    each control other than themselves; invalid candidates map to ``error``.
    Missing, failed or invalid controls, mutually incompatible control cell
    counts, and nonpositive ``draws`` raise ``ValueError``.
    """
    if not isinstance(models, dict):
        raise TypeError("models must be a dict keyed by model name")
    if isinstance(draws, bool) or not isinstance(draws, (int, np.integer)) or draws < 1:
        raise ValueError("draws must be a positive integer")
    missing_controls = [name for name in CONTROLS if name not in models]
    if missing_controls:
        raise ValueError(f"Both controls are required; missing {', '.join(missing_controls)}")

    parsed, errors = {}, {}
    for name, value in models.items():
        if isinstance(value, dict) and "error" in value:
            errors[name] = str(value["error"])
            continue
        try:
            parsed[name] = _parse(name, value)
        except ValueError as exc:
            errors[name] = str(exc)

    for control in CONTROLS:
        if control in errors:
            raise ValueError(f"Control {control!r} is required but unavailable: {errors[control]}")

    n = len(parsed[CONTROLS[0]]["cells"])
    if any(len(parsed[name]["cells"]) != n for name in CONTROLS):
        counts = ", ".join(f"{name} has {len(parsed[name]['cells'])} cells" for name in CONTROLS)
        raise ValueError(f"Controls have incompatible cell counts: {counts}")

    for name in [name for name in parsed if len(parsed[name]["cells"]) != n]:
        errors[name] = (
            f"model {name!r} has {len(parsed[name]['cells'])} cells but the controls have {n}; "
            "a paired comparison requires the same cells"
        )
        del parsed[name]

    contrasts = [
        (name, control) for name in models if name in parsed for control in CONTROLS if control != name
    ]
    diffs = {key: parsed[key[0]]["cells"] - parsed[key[1]]["cells"] for key in contrasts}
    intervals = paired_intervals(diffs, draws=draws, seed=seed)

    result = {}
    for name in models:
        if name in errors:
            result[name] = {"error": errors[name]}
            continue
        row = parsed[name]
        versus = {}
        for control in CONTROLS:
            if control == name:
                continue
            versus[control] = intervals[name, control]
        result[name] = {
            "mse": row["mse"],
            "training_mse": row["training_mse"],
            "parameters": row["parameters"],
            "n": len(row["cells"]),
            "versus": versus,
        }
    return result

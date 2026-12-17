"""Population-geometry spectra for a refit summary on all recorded trials.

Evaluates every fitted model at the recorded angles and on a 256-bin grid,
then compares the rcvPCA / PCA spectra of the data and the models through
``population``. Nothing is clipped or filtered; a model whose predictions
are nonfinite is reported as an error for that model alone.
"""

import jax
import jax.numpy as jnp
import numpy as np

from edgar_study import geometry
from edgar_study.frontier import compare, population


def _evaluate(model, params, angles):
    grid = jnp.asarray(angles, dtype=jnp.float32)

    @jax.vmap
    def one(row):
        return jnp.broadcast_to(model(grid, *row), grid.shape)

    return np.asarray(one(jnp.asarray(params, dtype=jnp.float32)))


def run(summary: dict, upstream, cohort, digest, cell_ids, *, seed=0):
    """Return data and per-model population-geometry metrics for a refit summary.

    ``cohort`` is the ``(angles, responses)`` pair unpacked from
    ``all_trials.load(primary, dataset)``: every cell's angle row is the same
    recorded angles and the responses are D3-scaled. ``upstream``, ``digest``
    and ``cell_ids`` are the remaining values from that load. The digest,
    exploration protocol, ordered cell ids, shared angle rows, spec names and
    fitted parameter shapes and order are validated before anything is
    evaluated. Models already recorded as failed, and models whose
    predictions are nonfinite, map to ``{"error": message}``.
    """
    if not isinstance(summary, dict):
        raise ValueError("summary must be the mapping returned by refit.fit_all")
    models, protocol, shortlist = summary.get("models"), summary.get("protocol"), summary.get("shortlist")
    if not isinstance(models, dict) or not isinstance(protocol, dict) or not isinstance(shortlist, dict):
        raise ValueError("summary must contain models, protocol and shortlist")

    try:
        ordered_ids = [int(cell) for cell in cell_ids]
    except (TypeError, ValueError) as exc:
        raise ValueError("cell_ids must be ordered integer cell ids") from exc
    if not ordered_ids or len(set(ordered_ids)) != len(ordered_ids):
        raise ValueError("cell_ids must be ordered integer cell ids")
    if protocol.get("dataset_sha256") != digest:
        raise ValueError("dataset digest mismatch between summary protocol and loaded cohort")
    expected_protocol = {
        "protocol": "native",
        "dataset_protocol": "strict-holdout-v1",
        "cohort": "exploration",
    }
    different = [key for key, expected in expected_protocol.items() if protocol.get(key) != expected]
    if different:
        raise ValueError(f"summary is not the exploration protocol: {', '.join(different)} differ")
    try:
        protocol_ids = [int(cell) for cell in protocol.get("cell_ids", [])]
    except (TypeError, ValueError):
        protocol_ids = []
    if protocol.get("cells") != len(ordered_ids) or protocol_ids != ordered_ids:
        raise ValueError("protocol cells/cell_ids do not match the ordered cell_ids")

    try:
        x_raw, y_raw = cohort
        x, y = np.asarray(x_raw), np.asarray(y_raw)
    except (TypeError, ValueError) as exc:
        raise ValueError("cohort must be an (angles, responses) pair") from exc
    if x.ndim != 2 or y.shape != x.shape or x.shape[0] != len(ordered_ids) or x.shape[1] < 2:
        raise ValueError("cohort arrays must have shape (len(cell_ids), trials) with at least two trials")
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError("cohort contains nonfinite values")
    if not np.array_equal(x, np.broadcast_to(x[0], x.shape)):
        raise ValueError("cohort angle rows are not shared across cells: every row must equal the first")
    angles = x[0]

    specs = list(compare._specs(upstream, shortlist))
    specs_by_name = {}
    for spec in specs:
        if spec.name in specs_by_name:
            raise ValueError(f"duplicate model name in specs: {spec.name!r}")
        specs_by_name[spec.name] = spec
    if set(models) != set(specs_by_name):
        missing = sorted(set(specs_by_name) - set(models))
        extra = sorted(set(models) - set(specs_by_name))
        raise ValueError(f"summary model names do not match specs: missing {missing}, extra {extra}")

    params_by_name = {}
    for spec in specs:
        row = models[spec.name]
        if not isinstance(row, dict):
            raise ValueError(f"model {spec.name!r} summary must be a mapping")
        if "error" in row:
            params_by_name[spec.name] = None
            continue
        if row.get("kind") != spec.kind:
            raise ValueError(f"model {spec.name!r} kind does not match its spec")
        try:
            names = tuple(row.get("parameter_names") or ())
        except TypeError:
            names = ()
        if names != tuple(spec.names):
            raise ValueError(f"model {spec.name!r} parameter_names do not match its spec")
        if row.get("parameters") != len(spec.names):
            raise ValueError(f"model {spec.name!r} parameters do not match its spec")
        try:
            params = np.asarray(row.get("fitted_params"), dtype=np.float32)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"model {spec.name!r} fitted_params are not a numeric array") from exc
        if params.shape != (len(ordered_ids), len(spec.names)):
            raise ValueError(
                f"model {spec.name!r} fitted_params have shape {params.shape}, "
                f"expected {(len(ordered_ids), len(spec.names))}"
            )
        params_by_name[spec.name] = params

    try:
        seed_value = int(seed)
    except (TypeError, ValueError, OverflowError):
        seed_value = seed

    data_spectrum, noise = population.empirical(y, angles, seed=seed_value)
    centres = geometry.bin_centres(256)
    result_models = {}
    for spec in specs:
        row = models[spec.name]
        if "error" in row:
            result_models[spec.name] = {"error": str(row["error"])}
            continue
        try:
            params = params_by_name[spec.name]
            predictions = _evaluate(spec.model, params, angles)
            if not np.isfinite(predictions).all():
                raise ValueError(f"model {spec.name!r} has nonfinite predictions at the recorded angles")
            curves = _evaluate(spec.model, params, centres)
            if not np.isfinite(curves).all():
                raise ValueError(f"model {spec.name!r} has nonfinite predictions on the bin-centre grid")
            matched_spectrum = population.matched(predictions, angles, noise, seed=seed_value)
            noiseless_spectrum = population.noiseless(curves)
            result_models[spec.name] = {
                "matched": population.metrics(matched_spectrum),
                "noiseless": population.metrics(noiseless_spectrum),
            }
        except Exception as exc:
            result_models[spec.name] = {"error": str(exc) or repr(exc)}

    return {
        "seed": seed_value,
        "protocol": protocol,
        "data": population.metrics(data_spectrum),
        "models": result_models,
    }

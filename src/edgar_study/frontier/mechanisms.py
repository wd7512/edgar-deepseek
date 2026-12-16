"""Population geometry and harmonic profiles for the paper-model ablations.

The fitted paper model in a refit summary is expanded into the ablation
variants from ``paper_ablation``, evaluated directly with ``ai_model`` at the
recorded angles and on a 256-bin grid, and summarised with the same
``population`` spectra as ``geometry_run``, plus a harmonic profile of the
256-centre curves. ``compare_runs`` compares matched spectra across seeds.
"""

from collections.abc import Mapping

import numpy as np

from edgar_study import geometry
from edgar_study.frontier import geometry_run, population, spectra
from edgar_study.paper_models import ai_model, parameter_names

PAPER = "paper_equation"
RANKS = tuple(range(11, 50))


def run(summary: dict, upstream, cohort, digest, cell_ids, *, seed=0):
    """Return data metrics and per-variant metrics for the paper-model ablations.

    ``cohort``, ``digest`` and ``cell_ids`` are the values from
    ``all_trials.load`` (``upstream`` is accepted for the same calling
    convention as ``geometry_run.run``; direct evaluation needs only the
    paper model's fitted parameters). The summary protocol, digest, ordered
    cell ids and shared finite angles are validated as in ``geometry_run``,
    and the summary is never modified. ``paper_ablation.variants`` expands the
    fitted parameters into clipped variants, each evaluated with ``ai_model``;
    a variant whose predictions are nonfinite maps to ``{"error": message}``.
    """
    if not isinstance(summary, dict):
        raise ValueError("summary must be the mapping returned by refit.fit_all")
    models, protocol = summary.get("models"), summary.get("protocol")
    if not isinstance(models, dict) or not isinstance(protocol, dict):
        raise ValueError("summary must contain models and protocol")

    if isinstance(cell_ids, (str, bytes)):
        raise ValueError("cell_ids must be ordered integer cell ids")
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

    row = models.get(PAPER)
    if not isinstance(row, dict):
        raise ValueError(f"summary must contain the paper_equation model ({PAPER!r})")
    if "error" in row:
        raise ValueError(f"paper_equation model failed in summary: {row['error']}")
    if row.get("kind") != "control":
        raise ValueError(f"model {PAPER!r} kind does not match its spec")
    try:
        names = tuple(row.get("parameter_names") or ())
    except TypeError:
        names = ()
    expected_names = tuple(parameter_names(ai_model))
    if names != expected_names:
        raise ValueError(f"model {PAPER!r} parameter_names do not match its spec")
    if row.get("parameters") != len(expected_names):
        raise ValueError(f"model {PAPER!r} parameters do not match its spec")
    try:
        params = np.asarray(row.get("fitted_params"), dtype=np.float32)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"model {PAPER!r} fitted_params are not a numeric array") from exc
    if params.shape != (len(ordered_ids), len(expected_names)):
        raise ValueError(
            f"model {PAPER!r} fitted_params have shape {params.shape}, "
            f"expected {(len(ordered_ids), len(expected_names))}"
        )

    try:
        seed_value = int(seed)
    except (TypeError, ValueError, OverflowError):
        seed_value = seed

    from edgar_study.frontier import harmonics, paper_ablation

    variants = paper_ablation.variants(np.array(params, copy=True), names)
    if not isinstance(variants, Mapping) or not variants:
        raise ValueError("paper_ablation.variants must return a nonempty mapping of variant params")
    for name in variants:
        if not isinstance(name, str) or not name or name == "data":
            raise ValueError(
                f"paper_ablation variant name {name!r} must be a nonempty string other than 'data'"
            )

    data_spectrum, noise = population.empirical(y, angles, seed=seed_value)
    centres = geometry.bin_centres(256)
    result_models = {}
    for name, variant_params_raw in variants.items():
        try:
            variant_params = np.asarray(variant_params_raw, dtype=np.float32)
            if variant_params.shape != params.shape:
                raise ValueError(
                    f"variant {name!r} params have shape {variant_params.shape}, expected {params.shape}"
                )
            predictions = geometry_run._evaluate(ai_model, variant_params, angles)
            if not np.isfinite(predictions).all():
                raise ValueError(f"variant {name!r} has nonfinite predictions at the recorded angles")
            curves = geometry_run._evaluate(ai_model, variant_params, centres)
            if not np.isfinite(curves).all():
                raise ValueError(f"variant {name!r} has nonfinite predictions on the bin-centre grid")
            matched_spectrum = population.matched(predictions, angles, noise, seed=seed_value)
            noiseless_spectrum = population.noiseless(curves)
            result_models[name] = {
                "matched": population.metrics(matched_spectrum),
                "noiseless": population.metrics(noiseless_spectrum),
                "harmonics": harmonics.harmonic_profile(curves),
            }
        except Exception as exc:
            result_models[name] = {"error": str(exc) or repr(exc)}

    return {
        "seed": seed_value,
        "data": population.metrics(data_spectrum),
        "models": result_models,
    }


def _window(metrics, label):
    if not isinstance(metrics, Mapping):
        raise ValueError(f"{label} metrics must be a mapping")
    if "eigenvalues" not in metrics:
        raise ValueError(f"{label} metrics must contain eigenvalues")
    values = metrics["eigenvalues"]
    if isinstance(values, (str, bytes, Mapping)):
        raise ValueError(f"{label} eigenvalues must contain at least 49 ranks")
    try:
        values = list(values)
    except TypeError as exc:
        raise ValueError(f"{label} eigenvalues must contain at least 49 ranks") from exc
    if len(values) < 49:
        raise ValueError(f"{label} eigenvalues must contain at least 49 ranks, got {len(values)}")
    window = []
    for value in values[10:49]:
        if value is None:
            window.append(float("nan"))
            continue
        if isinstance(value, bool):
            raise ValueError(f"{label} eigenvalues must be numeric")
        try:
            window.append(float(value))
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"{label} eigenvalues must be numeric") from exc
    return window


def compare_runs(runs):
    """Compare every variant's matched spectrum with the recorded spectrum, per seed.

    ``runs`` is a list of ``run`` results. For each run, in input order, the
    data eigenvalues and each non-error variant's matched eigenvalues are
    sliced to ranks 11-49 (``None`` becomes nonfinite) and compared with
    ``spectra.compare_spectra`` at full-window ``minimum_coverage=1.0``.
    Returns one comparison result per run.
    """
    if isinstance(runs, (str, bytes)) or not isinstance(runs, (list, tuple)) or not runs:
        raise ValueError("runs must be a nonempty list of mechanism runs")
    results = []
    for position, entry_run in enumerate(runs):
        label = f"runs[{position}]"
        if not isinstance(entry_run, Mapping):
            raise ValueError(f"{label} must be a mapping")
        if "data" not in entry_run:
            raise ValueError(f"{label} must contain data metrics")
        if "models" not in entry_run:
            raise ValueError(f"{label} must contain models")
        models = entry_run["models"]
        if not isinstance(models, Mapping) or not models:
            raise ValueError(f"{label} models must be a nonempty mapping")
        model_spectra = {}
        for name, model_entry in models.items():
            if not isinstance(name, str) or not name:
                raise ValueError(f"{label} variant names must be nonempty strings")
            if name == "data":
                raise ValueError("variant name 'data' is reserved for the data spectrum")
            if not isinstance(model_entry, Mapping):
                raise ValueError(f"{label} variant {name!r} must be a mapping")
            if "error" in model_entry:
                continue
            if "matched" not in model_entry:
                raise ValueError(f"{label} variant {name!r} must contain matched metrics")
            model_spectra[name] = _window(model_entry["matched"], f"{label} variant {name!r} matched")
        if not model_spectra:
            raise ValueError(f"{label} has no matched variant metrics to compare")
        results.append(
            spectra.compare_spectra(
                _window(entry_run["data"], f"{label} data"),
                model_spectra,
                minimum_coverage=1.0,
                ranks=list(RANKS),
            )
        )
    return results

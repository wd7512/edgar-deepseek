"""Compact shape audits for models fitted by ``refit.fit_all``.

Each fitted model is evaluated on a dense circular grid, summarized per cell with
``shape_diagnostics``, and reduced to JSON-safe scalar aggregates. Models are
processed one at a time in bounded chunks, and diagnostics are reported without
thresholding them into pass/fail decisions.
"""

import jax
import jax.numpy as jnp
import numpy as np

from edgar_study import fitting
from edgar_study.frontier import compare
from edgar_study.frontier.domains import power_audit
from edgar_study.frontier.protocol import split_trials
from edgar_study.frontier.shape import shape_diagnostics
from edgar_study.frontier.widths import peak_widths

GRID_POINTS = 7200
CHUNK_CELLS = 32
ALL_RESPONSE_TARGET = "all-trials-d3-scale"


def _finite(values):
    values = np.asarray(values, dtype=float)
    return values[np.isfinite(values)]


def _max_or_none(values):
    finite = _finite(values)
    return float(np.max(finite)) if finite.size else None


def _median_or_none(values):
    finite = _finite(values)
    return float(np.median(finite)) if finite.size else None


def _evaluator(model, grid, endpoint_grid):
    @jax.vmap
    def one(params_row):
        curve = jnp.broadcast_to(model(grid, *params_row), grid.shape)
        endpoint = jnp.broadcast_to(model(endpoint_grid, *params_row), endpoint_grid.shape)[0]
        return curve, endpoint

    return one


def audit(summary, upstream, cohort, digest, cell_ids):
    """Audit a ``refit.fit_all`` summary on its exploration cohort.

    ``upstream``, ``cohort``, ``digest`` and ``cell_ids`` are the values returned
    by ``refit._load_exploration``, so the call is
    ``audit(summary, *refit._load_exploration(...))``. The dataset digest,
    exploration protocol, ordered cell ids, model names and parameter names and
    counts are checked against the summary and ``compare._specs`` before any
    model is evaluated.

    Successful models map to their cell count, nonfinite and flat counts, band
    violation count against the training-only ``fitting.response_band``, and
    scalar maxima and medians from ``shape_diagnostics`` on 7200 grid points plus
    the endpoint at ``2*pi``, together with the median peak width and absolute
    asymmetry, tied-peak count and undefined-width count from
    ``widths.peak_widths``. Candidate models whose shortlist entry carries an
    equation string also map to the ``domains.power_audit`` result for that
    equation. Aggregates with no finite cell values are ``None``.
    Models recorded as failed in the summary map to ``{"error": message}``.

    The D3 protocol carries no response-target fields. The all-response pilot
    uses the same native ``strict-holdout-v1`` exploration protocol and adds
    ``response_target='all-trials-d3-scale'`` and ``n_trials``; when present,
    both fields must appear together, the target must be that value, and
    ``n_trials`` must equal the loaded cohort's trial count.
    """
    if not isinstance(summary, dict):
        raise ValueError("summary must be the mapping returned by refit.fit_all")
    models, protocol, shortlist = summary.get("models"), summary.get("protocol"), summary.get("shortlist")
    if not isinstance(models, dict) or not isinstance(protocol, dict) or shortlist is None:
        raise ValueError("summary must contain models, protocol and shortlist")

    try:
        ordered_ids = [int(cell) for cell in cell_ids]
    except (TypeError, ValueError) as exc:
        raise ValueError("cell_ids must be ordered integer cell ids") from exc
    if not ordered_ids:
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
    has_response_target = "response_target" in protocol
    has_n_trials = "n_trials" in protocol
    if has_response_target or has_n_trials:
        if not (has_response_target and has_n_trials):
            raise ValueError(
                "summary protocol response_target and n_trials must appear together "
                "for the all-response protocol"
            )
        if protocol.get("response_target") != ALL_RESPONSE_TARGET:
            raise ValueError(
                f"summary protocol response_target must be {ALL_RESPONSE_TARGET!r} "
                "for the all-response protocol"
            )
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
    if has_response_target and protocol.get("n_trials") != x.shape[1]:
        raise ValueError(
            f"protocol n_trials {protocol.get('n_trials')!r} does not match cohort "
            f"trial count {x.shape[1]} for response_target {ALL_RESPONSE_TARGET!r}"
        )
    train, _held = split_trials(x)
    band = np.asarray(fitting.response_band(y[:, train]))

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

    grid = jnp.linspace(0.0, 2 * jnp.pi, GRID_POINTS, endpoint=False)
    endpoint_grid = jnp.asarray([2 * jnp.pi], dtype=grid.dtype)
    result = {}
    for spec in specs:
        row = models[spec.name]
        if not isinstance(row, dict):
            raise ValueError(f"model {spec.name!r} summary must be a mapping")
        if "error" in row:
            result[spec.name] = {"error": str(row["error"])}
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

        entry = shortlist.get(spec.name) if isinstance(shortlist, dict) else None
        equation = entry.get("equation") if isinstance(entry, dict) else None
        audited_power = None
        if spec.kind == "candidate" and isinstance(equation, str) and equation.strip():
            try:
                audited_power = power_audit(equation, tuple(spec.names), params)
            except ValueError as exc:
                raise ValueError(f"model {spec.name!r} power_audit failed: {exc}") from exc

        evaluate = _evaluator(spec.model, grid, endpoint_grid)
        keys = (
            "endpoint_mismatch",
            "nonfinite",
            "flat",
            "largest_jump",
            "harmonic_1",
            "harmonic_2",
            "peak_minus_opposite",
        )
        parts = {key: [] for key in keys}
        parts["width_degrees"] = []
        parts["asymmetry"] = []
        band_violations = 0
        tied_peak_count = 0
        for begin in range(0, len(params), CHUNK_CELLS):
            stop = begin + CHUNK_CELLS
            curves, endpoints = evaluate(jnp.asarray(params[begin:stop], dtype=jnp.float32))
            curves, endpoints = np.asarray(curves), np.asarray(endpoints)
            block = shape_diagnostics(
                np.asarray(curves),
                np.asarray(endpoints),
                band=(band[begin:stop, 0], band[begin:stop, 1]),
            )
            widths = peak_widths(curves)
            band_violations += int(np.count_nonzero((block["band_below"] > 0) | (block["band_above"] > 0)))
            tied_peak_count += int(np.count_nonzero(widths["tied_peak"]))
            for key in keys:
                parts[key].append(block[key])
            parts["width_degrees"].append(widths["width_degrees"])
            parts["asymmetry"].append(widths["asymmetry"])

        values = {key: np.concatenate(chunks) for key, chunks in parts.items()}
        audited = {
            "n": len(ordered_ids),
            "nonfinite": int(np.count_nonzero(values["nonfinite"])),
            "flat": int(np.count_nonzero(values["flat"])),
            "band_violation_count": band_violations,
            "max_endpoint_mismatch": _max_or_none(values["endpoint_mismatch"]),
            "max_largest_jump": _max_or_none(values["largest_jump"]),
            "median_harmonic_1": _median_or_none(values["harmonic_1"]),
            "median_harmonic_2": _median_or_none(values["harmonic_2"]),
            "median_peak_minus_opposite": _median_or_none(values["peak_minus_opposite"]),
            "median_width_degrees": _median_or_none(values["width_degrees"]),
            "median_abs_asymmetry": _median_or_none(np.abs(values["asymmetry"])),
            "tied_peak_count": tied_peak_count,
            "undefined_width_count": int(np.count_nonzero(~np.isfinite(values["width_degrees"]))),
        }
        if audited_power is not None:
            audited["power_audit"] = audited_power
        result[spec.name] = audited
    return result

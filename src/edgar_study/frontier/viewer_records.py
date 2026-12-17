"""Read-only projection of a wave (and optional charts grid) into display records.

Three lanes are kept distinct and never inferred from one another: the recorded
exploration fit in the wave, the separate grid refit in ``charts.json``, and the
confirmation outcome joined through the exact frozen shortlist equation.
Selection and locked-test results are never projected as confirmation.
"""

import math

from edgar_study.frontier.complexity import fitted_rows, pareto_front

REFERENCE_NAMES = {"double Gaussian", "EDGAR paper model"}


def _number(value):
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def _text(value):
    return value if isinstance(value, str) and value else None


def _config(wave):
    config = wave.get("config") if isinstance(wave, dict) else None
    return config if isinstance(config, dict) else {}


def _snapshot_id(payload):
    if not isinstance(payload, dict):
        return None
    for key in ("snapshot_id", "snapshot", "wave_snapshot"):
        value = _text(payload.get(key))
        if value is not None:
            return value
    return None


def provenance_record(wave, charts=None, *, snapshot="", step=None):
    """Run-level provenance fields, ``None`` wherever the wave does not supply them."""
    wave = wave if isinstance(wave, dict) else {}
    config = _config(wave)
    episodes = wave.get("episodes")
    if not isinstance(episodes, list):
        episodes = []
    planned = wave.get("planned_batches")
    planned = planned if isinstance(planned, int) and not isinstance(planned, bool) else None
    batch = len(episodes) if step is None else min(len(episodes), max(0, int(step)))
    wave_snapshot = _snapshot_id(wave)
    charts_snapshot = _snapshot_id(charts)
    if wave_snapshot is not None and charts_snapshot is not None:
        charts_stale = wave_snapshot != charts_snapshot
    else:
        charts_stale = None
    return {
        "run_label": _text(wave.get("run_label")),
        "status": _text(wave.get("status")),
        "batch": batch,
        "planned_batches": planned,
        "fitter": _text(config.get("fitter")),
        "starts": config.get("starts"),
        "split": _text(config.get("split")),
        "manual": bool(config.get("manual")),
        "snapshot": _text(snapshot) or wave_snapshot,
        "wave_snapshot": wave_snapshot,
        "charts_present": bool(charts),
        "charts_snapshot": charts_snapshot,
        "charts_stale": charts_stale,
    }


def _confirmation(wave, node, equation):
    rows = wave.get("confirmation") if isinstance(wave.get("confirmation"), list) else []
    row = next(
        (item for item in rows if isinstance(item, dict) and node is not None and item.get("node") == node),
        None,
    )
    shortlist = wave.get("shortlist") if isinstance(wave.get("shortlist"), dict) else {}
    entry = shortlist.get(node) if node is not None else None
    verified = isinstance(entry, dict) and entry.get("equation") == equation
    if row is None:
        return {
            "confirmation_status": "no-confirmation-record",
            "confirmation_outcome": None,
            "confirmation_mse": None,
            "confirmation_claim": None,
            "shortlist_verified": verified,
        }
    if not verified:
        return {
            "confirmation_status": "unverified-shortlist",
            "confirmation_outcome": None,
            "confirmation_mse": None,
            "confirmation_claim": None,
            "shortlist_verified": False,
        }
    metrics = row.get("metrics") if isinstance(row.get("metrics"), dict) else {}
    claims = wave.get("claims") if isinstance(wave.get("claims"), dict) else {}
    return {
        "confirmation_status": "recorded",
        "confirmation_outcome": _text(row.get("outcome")),
        "confirmation_mse": _number(metrics.get("mse")),
        "confirmation_claim": _text(claims.get(node)),
        "shortlist_verified": True,
    }


def _matched_contrast(row, reference):
    value = row.get("vs_double_gaussian")
    if not isinstance(value, dict) or value.get("method") != "paired-cell-percentile-v1":
        return None
    ci = value.get("ci95")
    if not isinstance(ci, list) or len(ci) != 2:
        return None
    cells = value.get("cells")
    if type(cells) is not int or cells < 2 or value.get("draws") != 10000 or value.get("seed") != 0:
        return None
    numbers = [row.get("mse"), reference, value.get("delta_mse"), *ci]
    if any(_number(v) is None or not math.isfinite(v) for v in numbers):
        return None
    mse, base, delta, low, high = numbers
    if low > high or min(mse, base) < 0 or abs(mse - base - delta) > 2e-6 + 1e-5 * (mse + base):
        return None
    return dict(delta_mse=delta, ci95=ci, cells=cells, method=value["method"], draws=10000, seed=0)


def _saved_rows(charts):
    saved = {}
    if isinstance(charts, dict):
        for row in charts.get("rows") or []:
            if isinstance(row, dict) and row.get("equation") and row.get("name") not in REFERENCE_NAMES:
                saved[row["equation"]] = row | {
                    "vs_double_gaussian": _matched_contrast(row, charts.get("double_gaussian_mse"))
                }
    return saved


def _record(rank, row, wave, saved, manual):
    equation = row["equation"]
    node = row.get("node")
    curve = saved.get(equation, {})
    grid_refit = _number(curve.get("mse"))
    if manual:
        refit_mse, refit_source = None, "same-as-recorded"
    elif grid_refit is not None:
        refit_mse, refit_source = grid_refit, "charts.json"
    else:
        refit_mse, refit_source = None, "missing"
    recorded = _number(row.get("mse"))
    return {
        "rank": f"P{rank}",
        "equation": equation,
        "node": node,
        "probe": row.get("probe"),
        "complexity": row.get("complexity"),
        "parameters": row.get("parameters"),
        "recorded_mse": recorded,
        "refit_delta": refit_mse - recorded if refit_mse is not None and recorded is not None else None,
        "vs_double_gaussian": curve.get("vs_double_gaussian") if refit_mse is not None else None,
        "recorded_source": "refit-source" if manual else "recorded",
        "refit_mse": refit_mse,
        "grid_refit_mse": grid_refit,
        "refit_source": refit_source,
        "has_curves": bool(curve.get("curves")),
        **_confirmation(wave, node, equation),
    }


def front_records(wave, charts=None, step=None):
    """Front members in legacy Pareto order, each with its recorded/refit/confirmation lanes."""
    wave = wave if isinstance(wave, dict) else {}
    manual = bool(_config(wave).get("manual"))
    saved = _saved_rows(charts)
    return [
        _record(rank, row, wave, saved, manual)
        for rank, row in enumerate(pareto_front(fitted_rows(wave, step)), 1)
    ]


def project_front(wave, charts, front_rows):
    """Records for fitted rows already in legacy Pareto order, without recomputing the front."""
    wave = wave if isinstance(wave, dict) else {}
    manual = bool(_config(wave).get("manual"))
    saved = _saved_rows(charts)
    return [_record(rank, row, wave, saved, manual) for rank, row in enumerate(front_rows, 1)]

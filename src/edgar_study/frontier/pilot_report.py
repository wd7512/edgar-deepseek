"""Markdown report for the canonical refit pilot and its DEC-G8 repeat check.

The primary summary is compared with both controls by paired cell bootstrap. The repeat
summary must use the identical protocol, including cell order, and carries only the two
controls and ``manual-46``, each with finite per-cell held-out MSE for every protocol cell.
A difference above ``1e-5`` in mean held-out MSE, or incomplete paired coverage, blocks
expansion under DEC-G8.
"""

import hashlib
import json
import math
import numbers
import operator

from edgar_study.frontier import contrasts

CONTROLS = contrasts.CONTROLS
REPEAT_MODEL = "manual-46"
REPEAT_MODELS = (*CONTROLS, REPEAT_MODEL)
REPEAT_TOLERANCE = 1e-5
_MISSING = object()


def _finite(value):
    return isinstance(value, numbers.Real) and not isinstance(value, bool) and math.isfinite(value)


def _parts(summary, label):
    if not isinstance(summary, dict):
        raise ValueError(f"{label} summary must be a mapping")
    for key in ("models", "protocol", "shortlist"):
        if key not in summary:
            raise ValueError(f"{label} summary is missing {key}")
        if not isinstance(summary[key], dict):
            raise ValueError(f"{label} summary {key} must be a mapping")
    return summary["models"], summary["protocol"], summary["shortlist"]


def _names(actual, expected, label):
    missing = sorted(set(expected) - set(actual))
    unexpected = sorted(set(actual) - set(expected))
    if missing or unexpected:
        details = []
        if missing:
            details.append(f"missing {', '.join(missing)}")
        if unexpected:
            details.append(f"unexpected {', '.join(unexpected)}")
        raise ValueError(f"{label} models must be exactly the expected names ({'; '.join(details)})")


def _cell_ids(protocol, label):
    if "cell_ids" not in protocol:
        raise ValueError(f"{label} protocol must include cell_ids")
    cell_ids = protocol["cell_ids"]
    if not isinstance(cell_ids, (list, tuple)) or not cell_ids:
        raise ValueError(f"{label} protocol cell_ids must be a nonempty list")
    try:
        duplicate = len(set(cell_ids)) != len(cell_ids)
    except TypeError:
        raise ValueError(f"{label} protocol cell_ids must contain hashable IDs") from None
    if duplicate:
        raise ValueError(f"{label} protocol cell_ids contain duplicates")
    cells = protocol.get("cells", len(cell_ids))
    if not _finite(cells) or int(cells) != cells or int(cells) != len(cell_ids):
        raise ValueError(f"{label} protocol cells={cells!r} conflicts with {len(cell_ids)} cell_ids")
    return list(cell_ids)


def _validate(primary, repeat):
    primary_models, primary_protocol, primary_shortlist = _parts(primary, "Primary")
    repeat_models, repeat_protocol, repeat_shortlist = _parts(repeat, "Repeat")
    _cell_ids(primary_protocol, "Primary")
    _cell_ids(repeat_protocol, "Repeat")

    differing = []
    for key in sorted(set(primary_protocol) | set(repeat_protocol)):
        primary_value = primary_protocol.get(key, _MISSING)
        repeat_value = repeat_protocol.get(key, _MISSING)
        if key == "cell_ids":
            if isinstance(primary_value, (list, tuple)):
                primary_value = list(primary_value)
            if isinstance(repeat_value, (list, tuple)):
                repeat_value = list(repeat_value)
        if primary_value is _MISSING or repeat_value is _MISSING or primary_value != repeat_value:
            differing.append(key)
    if differing:
        raise ValueError(f"Primary and repeat protocols differ in {', '.join(differing)}")

    control_overlap = sorted(set(primary_shortlist) & set(CONTROLS))
    if control_overlap:
        raise ValueError(f"Primary shortlist must not contain controls: {', '.join(control_overlap)}")
    _names(primary_models, set(CONTROLS) | set(primary_shortlist), "Primary")
    _names(repeat_models, set(REPEAT_MODELS), "Repeat")
    _names(repeat_shortlist, {REPEAT_MODEL}, "Repeat shortlist")
    if REPEAT_MODEL not in primary_shortlist:
        raise ValueError(f"Primary shortlist must contain {REPEAT_MODEL}")
    if repeat_shortlist[REPEAT_MODEL] != primary_shortlist[REPEAT_MODEL]:
        raise ValueError(f"Repeat shortlist {REPEAT_MODEL} entry differs from the primary entry")
    return primary_models, primary_protocol, primary_shortlist, repeat_models


def _escape(text):
    return str(text).replace("\r", " ").replace("\n", " ").replace("|", r"\|")


def _parameters(value):
    if isinstance(value, bool):
        return "–"
    try:
        return str(operator.index(value))
    except TypeError:
        return "–"


def _complexity(entry):
    if not isinstance(entry, dict):
        return "–"
    value = entry.get("complexity")
    return f"{float(value):.3f}" if _finite(value) else "–"


def _delta(versus, control):
    if control not in versus:
        return "–"
    contrast = versus[control]
    low, high = contrast["ci95"]
    return f"{float(contrast['delta_mse']):+.6f} [{float(low):+.6f}, {float(high):+.6f}]"


def _repeat_value(name, model, cell_count):
    if not isinstance(model, dict):
        return None, f"incomplete coverage: repeat {name} is not a mapping"
    if "error" in model:
        return None, f"incomplete coverage: repeat {name} failed ({_escape(model['error'])})"
    if not _finite(model.get("mse")):
        return None, f"incomplete coverage: repeat {name} has no finite held-out MSE"
    if "cell_mse" not in model:
        return None, f"incomplete coverage: repeat {name} has no cell_mse"
    try:
        cells = list(model["cell_mse"])
    except TypeError:
        return None, f"incomplete coverage: repeat {name} cell_mse is not a sequence"
    if len(cells) != cell_count:
        return None, f"incomplete coverage: repeat {name} has {len(cells)} of {cell_count} cells"
    if any(not _finite(cell) for cell in cells):
        return None, f"incomplete coverage: repeat {name} has nonfinite cell_mse values"
    return float(model["mse"]), None


def _cell_digest(cell_ids):
    payload = json.dumps(list(cell_ids), separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def render(primary: dict, repeat: dict) -> str:
    """Render the pilot results and DEC-G8 repeatability verdict as Markdown."""
    primary_models, protocol, shortlist, repeat_models = _validate(primary, repeat)
    summarized = contrasts.summarize(primary_models, draws=10000, seed=0)
    cell_ids = list(protocol["cell_ids"])
    cell_count = len(cell_ids)

    reasons = []
    error_names = [name for name, row in summarized.items() if "error" in row]
    if error_names:
        reasons.append(f"incomplete coverage: no paired result for {', '.join(error_names)}")
    for name, row in summarized.items():
        if "error" not in row and row.get("n") != cell_count:
            reasons.append(f"incomplete coverage: {name} has {row.get('n')} of {cell_count} cells")

    repeat_rows = []
    for name in REPEAT_MODELS:
        primary_row = summarized[name]
        primary_mse = float(primary_row["mse"]) if "error" not in primary_row else None
        repeat_model = repeat_models[name]
        repeat_mse, reason = _repeat_value(name, repeat_model, cell_count)
        if reason is not None:
            reasons.append(reason)
        difference = (
            abs(repeat_mse - primary_mse) if primary_mse is not None and repeat_mse is not None else None
        )
        if difference is not None and difference > REPEAT_TOLERANCE:
            reasons.append(f"{name} repeat difference {difference:.6f} exceeds 1e-5")
        status = (
            "PASS"
            if reason is None and difference is not None and difference <= REPEAT_TOLERANCE
            else "BLOCK"
        )
        if isinstance(repeat_model, dict) and "error" in repeat_model:
            repeat_cell = f"Error: {_escape(repeat_model['error'])}"
        elif repeat_mse is not None:
            repeat_cell = f"{repeat_mse:.6f}"
        else:
            repeat_cell = "–"
        primary_cell = "–" if primary_mse is None else f"{primary_mse:.6f}"
        difference_cell = "–" if difference is None else f"{difference:.6f}"
        repeat_rows.append(f"| {name} | {primary_cell} | {repeat_cell} | {difference_cell} | {status} |")

    lines = [
        "# Canonical refit pilot",
        "",
        f"- Dataset SHA-256: `{_escape(protocol.get('dataset_sha256') or '–')}`",
        f"- Git SHA: `{_escape(protocol.get('git_sha') or '–')}`",
        f"- Snapshot: `{_escape(protocol.get('snapshot') or '–')}`",
        f"- Cells: {cell_count}; cell order digest (SHA-256): `{_cell_digest(cell_ids)}`",
        "- Contrasts: paired by cell against both controls; 10,000 bootstrap draws, "
        "seed 0; 95% percentile intervals. Negative ΔMSE favours the model.",
        "- These results are exploration-only and descriptive, not confirmation. "
        "The bootstrap intervals are selection-biased because the shortlist was selected "
        "on these cells; see [D3-A frozen shortlist pilot]"
        "(PROTOCOL.md#d3-a-frozen-shortlist-pilot).",
        "",
        "## Results",
        "",
        "| model | params | complexity | training MSE | held-out MSE "
        "| Δ vs double_gaussian (95% CI) | Δ vs paper_equation (95% CI) |",
        "| --- | ---: | ---: | ---: | ---: | --- | --- |",
    ]
    for name, row in summarized.items():
        raw = primary_models[name] if isinstance(primary_models[name], dict) else {}
        params = _parameters(row.get("parameters", raw.get("parameters")))
        complexity = _complexity(shortlist[name]) if name in shortlist else "–"
        if "error" in row:
            lines.append(f"| {name} | {params} | {complexity} | – | Error: {_escape(row['error'])} | – | – |")
        else:
            lines.append(
                f"| {name} | {params} | {complexity} | {float(row['training_mse']):.6f} "
                f"| {float(row['mse']):.6f} | {_delta(row['versus'], 'double_gaussian')} "
                f"| {_delta(row['versus'], 'paper_equation')} |"
            )

    lines.extend(
        [
            "",
            "## Repeatability (DEC-G8)",
            "",
            "Each repeat model is checked against the primary result for the same model. "
            "A difference above 1e-5, or missing, nonfinite, or incomplete repeat cells, "
            "blocks expansion.",
            "",
            "| model | primary held MSE | repeat held MSE | abs difference | status |",
            "| --- | ---: | ---: | ---: | --- |",
            *repeat_rows,
            "",
        ]
    )
    if reasons:
        lines.append(
            f"**DEC-G8 verdict: BLOCK** — {'; '.join(reasons)}. Expansion is blocked pending investigation."
        )
    else:
        lines.append(
            "**DEC-G8 verdict: PASS** — all repeat differences are within 1e-5 "
            "and paired coverage is complete."
        )
    return "\n".join(lines) + "\n"

"""Markdown fragment for one target's unpenalized fits, curve shape audit and population geometry."""

import math
import numbers
import operator

from edgar_study.frontier import contrasts, spectra

CONTROLS = contrasts.CONTROLS
SEEDS = (0, 1, 2)
RANKS = tuple(range(11, 50))
_MISSING = object()


def _escape(text):
    return str(text).replace("\r", " ").replace("\n", " ").replace("|", r"\|")


def _finite(value):
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        return None
    try:
        number = float(value)
    except (OverflowError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _format(value, digits=6):
    number = _finite(value)
    return "–" if number is None else f"{number:.{digits}f}"


def _format_signed(value):
    number = _finite(value)
    return "–" if number is None else f"{number:+.6f}"


def _format_general(value):
    number = _finite(value)
    return "–" if number is None else f"{number:.6g}"


def _integer(value):
    if isinstance(value, bool):
        return None
    try:
        return int(operator.index(value))
    except TypeError:
        return None


def _parameters(value):
    result = _integer(value)
    if result is not None:
        return str(result)
    number = _finite(value)
    return str(int(number)) if number is not None and number.is_integer() else "–"


def _count(value):
    result = _integer(value)
    if result is not None:
        return str(result)
    number = _finite(value)
    return str(int(number)) if number is not None and number.is_integer() else "–"


def _normalized_protocol(protocol):
    return {
        key: list(value) if key == "cell_ids" and isinstance(value, (list, tuple)) else value
        for key, value in protocol.items()
    }


def _cell_ids(protocol, label):
    if "cell_ids" not in protocol:
        raise ValueError(f"{label} protocol must include cell_ids")
    cell_ids = protocol["cell_ids"]
    if isinstance(cell_ids, (str, bytes)) or not isinstance(cell_ids, (list, tuple)) or not cell_ids:
        raise ValueError(f"{label} protocol cell_ids must be a nonempty list")
    try:
        duplicates = len(set(cell_ids)) != len(cell_ids)
    except TypeError:
        raise ValueError(f"{label} protocol cell_ids must contain hashable IDs") from None
    if duplicates:
        raise ValueError(f"{label} protocol cell_ids contain duplicates")
    cells = protocol.get("cells", len(cell_ids))
    cell_count = _integer(cells)
    if cell_count is None:
        number = _finite(cells)
        cell_count = int(number) if number is not None and number.is_integer() else None
    if cell_count != len(cell_ids):
        raise ValueError(f"{label} protocol cells={cells!r} conflicts with {len(cell_ids)} cell_ids")
    return list(cell_ids)


def _validate_summary(summary):
    if not isinstance(summary, dict):
        raise ValueError("summary must be the mapping returned by refit.fit_all")
    models, protocol = summary.get("models"), summary.get("protocol")
    if not isinstance(models, dict) or not isinstance(protocol, dict):
        raise ValueError("summary must contain models and protocol mappings")
    if not models:
        raise ValueError("summary models must be nonempty")
    if any(not isinstance(name, str) or not name for name in models):
        raise ValueError("summary model names must be nonempty strings")
    missing_controls = [name for name in CONTROLS if name not in models]
    if missing_controls:
        raise ValueError(
            f"both controls are required in summary models; missing {', '.join(missing_controls)}"
        )
    return models, protocol, _cell_ids(protocol, "summary")


def _names_mismatch(actual, expected):
    missing = sorted(set(expected) - set(actual))
    extra = sorted(set(actual) - set(expected))
    details = []
    if missing:
        details.append(f"missing {', '.join(missing)}")
    if extra:
        details.append(f"unexpected {', '.join(extra)}")
    return "; ".join(details)


def _validate_audit(audit, names):
    if not isinstance(audit, dict):
        raise ValueError("audit must be a mapping keyed by model name")
    if set(audit) != set(names):
        details = _names_mismatch(audit, names)
        raise ValueError(f"audit model names must match summary models ({details})")
    for name, entry in audit.items():
        if not isinstance(entry, dict):
            raise ValueError(f"audit entry for model {name!r} must be a mapping")
    return audit


def _positive_count(value, label):
    if value is None:
        return None
    result = _integer(value)
    if result is None:
        number = _finite(value)
        result = int(number) if number is not None and number.is_integer() else None
    if result is None or result < 0:
        raise ValueError(f"{label} positive_count must be a nonnegative integer or None")
    return result


def _validate_metrics(metrics, label):
    if not isinstance(metrics, dict):
        raise ValueError(f"{label} metrics must be a mapping")
    missing = [key for key in ("alpha", "M", "positive_count", "eigenvalues") if key not in metrics]
    if missing:
        raise ValueError(f"{label} metrics missing {', '.join(missing)}")
    for key in ("alpha", "M"):
        value = metrics[key]
        if value is None:
            continue
        if isinstance(value, (bool, str, bytes)):
            raise ValueError(f"{label} {key} must be a number or None")
        try:
            float(value)
        except (TypeError, ValueError, OverflowError):
            raise ValueError(f"{label} {key} must be a number or None") from None
    _positive_count(metrics["positive_count"], label)
    eigenvalues = metrics["eigenvalues"]
    if isinstance(eigenvalues, (str, bytes, dict)):
        raise ValueError(f"{label} eigenvalues must be a sequence of at least 49 numbers")
    try:
        values = list(eigenvalues)
    except TypeError:
        raise ValueError(f"{label} eigenvalues must be a sequence of at least 49 numbers") from None
    if len(values) < 49:
        raise ValueError(f"{label} eigenvalues must contain at least 49 ranks, got {len(values)}")
    for index, value in enumerate(values[:49]):
        if value is None:
            continue
        if isinstance(value, (bool, str, bytes)):
            raise ValueError(f"{label} eigenvalues[{index}] must be a number or None")
        try:
            float(value)
        except (TypeError, ValueError, OverflowError):
            raise ValueError(f"{label} eigenvalues[{index}] must be a number or None") from None
    return metrics


def _slice(metrics):
    values = list(metrics["eigenvalues"])[10:49]
    return [math.nan if value is None else float(value) for value in values]


def _validate_runs(runs, protocol, names):
    if isinstance(runs, (str, bytes)) or not isinstance(runs, (list, tuple)):
        raise ValueError("runs must be a list of three geometry runs with seeds 0, 1, 2")
    if len(runs) != 3:
        raise ValueError(f"runs must contain exactly three runs (seeds 0, 1, 2), got {len(runs)}")
    expected_protocol = _normalized_protocol(protocol)
    ordered = []
    seen = set()
    for position, run in enumerate(runs):
        label = f"runs[{position}]"
        if not isinstance(run, dict):
            raise ValueError(f"{label} must be a mapping")
        missing = [key for key in ("seed", "protocol", "data", "models") if key not in run]
        if missing:
            raise ValueError(
                f"{label} must contain seed, protocol, data and models; missing {', '.join(missing)}"
            )
        seed = _integer(run["seed"])
        if seed is None or seed not in SEEDS:
            raise ValueError(f"{label} seed must be one of 0, 1, 2, got {run['seed']!r}")
        if seed in seen:
            raise ValueError(f"runs must contain each seed 0, 1, 2 once; seed {seed} is duplicated")
        seen.add(seed)
        label = f"run seed {seed}"
        if not isinstance(run["protocol"], dict):
            raise ValueError(f"{label} protocol must be a mapping equal to the summary protocol")
        actual_protocol = _normalized_protocol(run["protocol"])
        if actual_protocol != expected_protocol:
            differing = [
                key
                for key in sorted(set(actual_protocol) | set(expected_protocol), key=str)
                if actual_protocol.get(key, _MISSING) != expected_protocol.get(key, _MISSING)
            ]
            raise ValueError(
                f"{label} protocol differs from summary protocol in {', '.join(differing)} "
                "(protocol and cell_ids must be identical, including cell_ids order)"
            )
        _cell_ids(run["protocol"], label)
        models = run["models"]
        if not isinstance(models, dict):
            raise ValueError(f"{label} models must be a mapping keyed by model name")
        if set(models) != set(names):
            details = _names_mismatch(models, names)
            raise ValueError(f"{label} model names must match summary models ({details})")
        _validate_metrics(run["data"], f"{label} data")
        for name, entry in models.items():
            entry_label = f"{label} model {name!r}"
            if not isinstance(entry, dict):
                raise ValueError(f"{entry_label} must be a mapping")
            if "error" in entry:
                if "matched" in entry or "noiseless" in entry:
                    raise ValueError(
                        f"{entry_label} must contain matched and noiseless metrics or error, not both"
                    )
                continue
            missing_arms = [arm for arm in ("matched", "noiseless") if arm not in entry]
            if missing_arms:
                raise ValueError(
                    f"{entry_label} must contain matched and noiseless metrics or error; "
                    f"missing {', '.join(missing_arms)}"
                )
            for arm in ("matched", "noiseless"):
                _validate_metrics(entry[arm], f"{entry_label} {arm}")
        ordered.append(run)
    if seen != set(SEEDS):
        raise ValueError("runs must contain seeds 0, 1, 2")
    return sorted(ordered, key=lambda run: _integer(run["seed"]))


def _power_audit(entry):
    if "power_audit" in entry:
        return entry["power_audit"]
    keys = (
        "checked_terms",
        "negative_exponent_cells",
        "zero_exponent_cells",
        "fractional_cusp_cells",
        "unsupported_powers",
    )
    if any(key in entry for key in keys):
        return {key: entry.get(key) for key in keys}
    return None


def _flags(entry):
    if "error" in entry:
        return f"Error: {_escape(entry['error'])}"
    power = _power_audit(entry)
    if power is None:
        power_text = "powers n/a"
    elif isinstance(power, dict) and "error" in power:
        power_text = f"powers error: {_escape(power['error'])}"
    elif isinstance(power, dict):
        power_text = (
            f"powers checked {_count(power.get('checked_terms'))} · "
            f"neg {_count(power.get('negative_exponent_cells'))} · "
            f"zero {_count(power.get('zero_exponent_cells'))} · "
            f"frac {_count(power.get('fractional_cusp_cells'))} · "
            f"unsup {_count(power.get('unsupported_powers'))}"
        )
    else:
        power_text = "powers n/a"
    return " · ".join(
        [
            f"nonfinite {_count(entry.get('nonfinite'))}",
            f"flat {_count(entry.get('flat'))}",
            f"band {_count(entry.get('band_violation_count'))}",
            f"max jump {_format_general(entry.get('max_largest_jump'))}",
            f"max endpoint Δ {_format_general(entry.get('max_endpoint_mismatch'))}",
            power_text,
        ]
    )


def _delta(versus, control):
    if control not in versus:
        return "–"
    contrast = versus[control]
    delta = _format_signed(contrast.get("delta_mse"))
    ci = contrast.get("ci95") or []
    if len(ci) != 2:
        return "–"
    low, high = _format_signed(ci[0]), _format_signed(ci[1])
    if "–" in (delta, low, high):
        return "–"
    return f"{delta} [{low}, {high}]"


def _compare(data_metrics, model_spectra):
    if not model_spectra:
        return None
    return spectra.compare_spectra(
        _slice(data_metrics),
        model_spectra,
        minimum_coverage=1,
        ranks=list(RANKS),
    )


def _omitted_ranks(result):
    return [int(item["rank"]) for item in result["missing_ranks"]]


def _coverage_line(prefix, result):
    if result is None:
        omitted = ", ".join(str(rank) for rank in RANKS)
        return f"- {prefix}: no eligible models; omitted ranks: {omitted} — partial diagnostic only; not a full-window claim"
    omitted = _omitted_ranks(result)
    omitted_text = ", ".join(str(rank) for rank in omitted) if omitted else "none"
    line = (
        f"- {prefix}: retained {result['retained_count']}/{result['n_ranks']}; omitted ranks: {omitted_text}"
    )
    if omitted:
        line += " — partial diagnostic only; not a full-window claim"
    return line


def _rms(result, name):
    if result is None:
        return "–"
    return _format(result["rms_log_difference"].get(name))


def _alpha_cells(metrics):
    return [
        _format(metrics.get("alpha"), 3),
        _format(metrics.get("M"), 3),
        _count(metrics.get("positive_count")),
    ]


def render(summary, audit, runs):
    """Render one target's fits, shape audit and population geometry as a Markdown fragment."""
    models, protocol, cell_ids = _validate_summary(summary)
    audit = _validate_audit(audit, models)
    ordered_runs = _validate_runs(runs, protocol, models)
    summarized = contrasts.summarize(models, draws=10000, seed=0)
    names = list(models)

    lines = [
        "## Fits and curve shape",
        "",
        f"- Cells: {len(cell_ids)} (count only; cell-level data are not shown). "
        "Models are listed in summary order; no ranking is applied.",
        "- Held-out and training MSEs are unpenalized means. Δ is model − control, paired by cell; "
        "95% CIs are percentile intervals from 10,000 cell-bootstrap draws (seed 0). "
        "Negative Δ favours the model.",
        "- `–` denotes None/unavailable; model errors are shown where they occur.",
        "",
        "| model | params | training MSE | held-out MSE "
        f"| Δ vs {CONTROLS[0]} (95% CI) | Δ vs {CONTROLS[1]} (95% CI) |",
        "| --- | ---: | ---: | ---: | --- | --- |",
    ]
    for name in names:
        row = summarized[name]
        raw = models[name] if isinstance(models[name], dict) else {}
        params = _parameters(row.get("parameters", raw.get("parameters")))
        if "error" in row:
            lines.append(f"| {_escape(name)} | {params} | – | Error: {_escape(row['error'])} | – | – |")
        else:
            versus = row.get("versus") or {}
            lines.append(
                f"| {_escape(name)} | {params} | {_format(row.get('training_mse'))} "
                f"| {_format(row.get('mse'))} | {_delta(versus, CONTROLS[0])} "
                f"| {_delta(versus, CONTROLS[1])} |"
            )

    lines.extend(
        [
            "",
            "| model | median width (°) | median abs. asymmetry | tied peaks | undefined widths "
            "| median peak−opposite | median H1 | median H2 | flags |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
    )
    for name in names:
        entry = audit[name]
        if "error" in entry:
            lines.append(f"| {_escape(name)} | – | – | – | – | – | – | – | {_flags(entry)} |")
        else:
            lines.append(
                f"| {_escape(name)} | {_format(entry.get('median_width_degrees'), 3)} "
                f"| {_format(entry.get('median_abs_asymmetry'))} "
                f"| {_count(entry.get('tied_peak_count'))} "
                f"| {_count(entry.get('undefined_width_count'))} "
                f"| {_format(entry.get('median_peak_minus_opposite'))} "
                f"| {_format(entry.get('median_harmonic_1'))} "
                f"| {_format(entry.get('median_harmonic_2'))} "
                f"| {_flags(entry)} |"
            )
    lines.extend(
        [
            "",
            "Power counts are affected cells for checked `abs(cos/sin(theta-phase))**exponent` subterms only: "
            "negative/zero exponents mark that subterm undefined at a trigonometric zero, fractional exponents "
            "mark a cusp there, and unsupported exponents are neither a parameter nor a signed literal. They are "
            "not whole-equation safety verdicts; `powers n/a` means no power audit was supplied.",
        ]
    )

    seed0 = ordered_runs[0]
    lines.extend(
        [
            "",
            "## Population geometry (ranks 11–49)",
            "",
            "- Spectra use eigenvalues[10:49] (ranks 11–49), trace-normalised on the common retained ranks; "
            "RMS is the root-mean-square natural-log difference.",
            "- Comparisons with omitted ranks do not meet the full-window minimum coverage of 1, "
            "so they are not full-window claims.",
            "",
            "| model / spectrum | matched α | matched M | matched positive ranks "
            "| noiseless α | noiseless M | noiseless positive ranks |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
            f"| data (recorded) | {' | '.join(_alpha_cells(seed0['data']))} | – | – | – |",
        ]
    )
    for name in names:
        entry = seed0["models"][name]
        if "error" in entry:
            lines.append(f"| {_escape(name)} | Error: {_escape(entry['error'])} | – | – | – | – | – |")
        else:
            cells = _alpha_cells(entry["matched"]) + _alpha_cells(entry["noiseless"])
            lines.append(f"| {_escape(name)} | {' | '.join(cells)} |")

    matched_results = []
    for run in ordered_runs:
        eligible = {
            name: _slice(run["models"][name]["matched"])
            for name in names
            if "error" not in run["models"][name]
        }
        matched_results.append(_compare(run["data"], eligible))
    matched_header = " | ".join(f"matched RMS vs recorded — seed {run['seed']}" for run in ordered_runs)
    lines.extend(["", f"| model | {matched_header} |", "| --- | ---: | ---: | ---: |"])
    for name in names:
        cells = []
        for run, result in zip(ordered_runs, matched_results, strict=True):
            entry = run["models"][name]
            if "error" in entry:
                cells.append(f"Error: {_escape(entry['error'])}")
            else:
                cells.append(_rms(result, name))
        lines.append(f"| {_escape(name)} | {' | '.join(cells)} |")
    lines.append("")
    for run, result in zip(ordered_runs, matched_results, strict=True):
        lines.append(_coverage_line(f"seed {run['seed']}", result))

    noiseless_results = {}
    noiseless_unavailable = {}
    for control in CONTROLS:
        control_entry = seed0["models"][control]
        if "error" in control_entry:
            noiseless_results[control] = None
            noiseless_unavailable[control] = control_entry["error"]
            continue
        eligible = {
            name: _slice(seed0["models"][name]["noiseless"])
            for name in names
            if name != control and "error" not in seed0["models"][name]
        }
        noiseless_results[control] = _compare(control_entry["noiseless"], eligible)

    lines.extend(
        [
            "",
            f"| model | noiseless RMS vs {CONTROLS[0]} | noiseless RMS vs {CONTROLS[1]} |",
            "| --- | ---: | ---: |",
        ]
    )
    for name in names:
        entry = seed0["models"][name]
        cells = []
        for control in CONTROLS:
            if "error" in entry:
                cells.append(f"Error: {_escape(entry['error'])}")
            elif name == control:
                cells.append("–")
            else:
                cells.append(_rms(noiseless_results[control], name))
        lines.append(f"| {_escape(name)} | {' | '.join(cells)} |")
    lines.append("")
    for control in CONTROLS:
        if control in noiseless_unavailable:
            lines.append(
                f"- noiseless vs {control} (seed 0): unavailable "
                f"(control error: {_escape(noiseless_unavailable[control])}); "
                "omitted ranks not computed — partial diagnostic only; not a full-window claim"
            )
        else:
            lines.append(_coverage_line(f"noiseless vs {control} (seed 0)", noiseless_results[control]))

    return "\n".join(lines) + "\n"

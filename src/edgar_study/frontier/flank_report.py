"""Markdown fragment for one target's flank-model paired contrasts and matched spectra."""

import math

import numpy as np

from edgar_study.frontier import spectra
from edgar_study.frontier.geometry_report import (
    RANKS,
    SEEDS,
    _cell_ids,
    _escape,
    _format_signed,
    _integer,
    _names_mismatch,
    _normalized_protocol,
)
from edgar_study.frontier.geometry_report import (
    _finite as _finite_number,
)

MODELS = (
    "double_gaussian",
    "paper_equation",
    "manual-46",
    "split-9",
    "chord-6",
    "skew-7",
    "chord-p7",
    "skew-p8",
    "chord-po8",
    "skew-po9",
)
NEW_MODELS = MODELS[4:]
PAIRS = (
    ("skew-7", "chord-6"),
    ("skew-p8", "chord-p7"),
    ("skew-po9", "chord-po8"),
    ("skew-p8", "skew-7"),
    ("skew-po9", "skew-p8"),
    *((name, "manual-46") for name in NEW_MODELS),
)
DRAWS = 10000
_CHUNK = 1000
_MISSING = object()


def _cell_array(name, value, count):
    label = f"panel model {name!r}"
    if isinstance(value, (str, bytes, dict)):
        raise ValueError(f"{label} cell_mse must be a sequence of {count} finite values")
    try:
        values = list(value)
    except TypeError:
        raise ValueError(f"{label} cell_mse must be a sequence of {count} finite values") from None
    if len(values) != count:
        raise ValueError(f"{label} has incomplete cell coverage: {len(values)} of {count} cells in cell_mse")
    numbers_out = []
    for item in values:
        number = _finite_number(item)
        if number is None:
            raise ValueError(f"{label} has incomplete cell coverage: nonfinite cell_mse values")
        numbers_out.append(number)
    return np.asarray(numbers_out, dtype=float)


def _validate_panel(panel):
    if not isinstance(panel, dict):
        raise ValueError("panel must be the mapping returned by refit.fit_all")
    models, protocol = panel.get("models"), panel.get("protocol")
    if not isinstance(models, dict) or not isinstance(protocol, dict):
        raise ValueError("panel must contain models and protocol mappings")
    if any(not isinstance(name, str) or not name for name in models):
        raise ValueError("panel model names must be nonempty strings")
    if set(models) != set(MODELS):
        details = _names_mismatch(models, MODELS)
        raise ValueError(f"panel models must be exactly the expected names ({details})")
    cell_ids = _cell_ids(protocol, "panel")
    cells = {}
    for name in MODELS:
        entry = models[name]
        label = f"panel model {name!r}"
        if not isinstance(entry, dict):
            raise ValueError(f"{label} has incomplete cell coverage: model entry is not a mapping")
        if "error" in entry:
            raise ValueError(f"{label} has incomplete cell coverage: error {_escape(entry['error'])}")
        if "cell_mse" not in entry:
            raise ValueError(f"{label} has incomplete cell coverage: missing cell_mse")
        cells[name] = _cell_array(name, entry["cell_mse"], len(cell_ids))
    return models, protocol, cell_ids, cells


def _slice(metrics, label):
    if not isinstance(metrics, dict):
        raise ValueError(f"{label} metrics must be a mapping")
    if "eigenvalues" not in metrics:
        raise ValueError(f"{label} metrics must contain eigenvalues")
    eigenvalues = metrics["eigenvalues"]
    if isinstance(eigenvalues, (str, bytes, dict)):
        raise ValueError(f"{label} eigenvalues must be a sequence of at least 49 numbers")
    try:
        values = list(eigenvalues)
    except TypeError:
        raise ValueError(f"{label} eigenvalues must be a sequence of at least 49 numbers") from None
    if len(values) < 49:
        raise ValueError(f"{label} eigenvalues must contain at least 49 ranks, got {len(values)}")
    sliced = []
    for index, value in enumerate(values[:49]):
        if value is None:
            sliced.append(math.nan)
            continue
        if isinstance(value, (bool, str, bytes)):
            raise ValueError(f"{label} eigenvalues[{index}] must be a number or None")
        try:
            sliced.append(float(value))
        except (TypeError, ValueError, OverflowError):
            raise ValueError(f"{label} eigenvalues[{index}] must be a number or None") from None
    return sliced[10:49]


def _validate_runs(runs, protocol, panel_order):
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
            raise ValueError(f"{label} protocol must be a mapping equal to the panel protocol")
        actual_protocol = _normalized_protocol(run["protocol"])
        if actual_protocol != expected_protocol:
            differing = [
                key
                for key in sorted(set(actual_protocol) | set(expected_protocol), key=str)
                if actual_protocol.get(key, _MISSING) != expected_protocol.get(key, _MISSING)
            ]
            raise ValueError(
                f"{label} protocol differs from panel protocol in {', '.join(differing)} "
                "(protocol and cell_ids must be identical, including cell_ids order)"
            )
        _cell_ids(run["protocol"], label)
        models = run["models"]
        if not isinstance(models, dict):
            raise ValueError(f"{label} models must be a mapping keyed by model name")
        if list(models) != list(panel_order):
            details = _names_mismatch(models, panel_order)
            suffix = f" ({details})" if details else " (order differs)"
            raise ValueError(f"{label} model names must match panel model names in order{suffix}")
        data_slice = _slice(run["data"], f"{label} data")
        slices = {}
        unavailable = {}
        for name in panel_order:
            entry = models[name]
            entry_label = f"{label} model {name!r}"
            if not isinstance(entry, dict):
                raise ValueError(f"{entry_label} must be a mapping")
            if "error" in entry:
                if "matched" in entry:
                    raise ValueError(f"{entry_label} must contain matched metrics or error, not both")
                unavailable[name] = str(entry["error"])
                continue
            if "matched" not in entry:
                raise ValueError(f"{entry_label} must contain matched metrics or error; missing matched")
            slices[name] = _slice(entry["matched"], f"{entry_label} matched")
        ordered.append({"seed": seed, "data": data_slice, "slices": slices, "unavailable": unavailable})
    if seen != set(SEEDS):
        raise ValueError("runs must contain seeds 0, 1, 2")
    return sorted(ordered, key=lambda run: run["seed"])


def _bootstrap(cells):
    diffs = [cells[first] - cells[second] for first, second in PAIRS]
    count = len(diffs[0])
    bootstraps = np.empty((len(diffs), DRAWS))
    rng = np.random.default_rng(0)
    for start in range(0, DRAWS, _CHUNK):
        stop = min(start + _CHUNK, DRAWS)
        indices = rng.integers(0, count, size=(stop - start, count))
        for index, diff in enumerate(diffs):
            bootstraps[index, start:stop] = diff[indices].mean(axis=1)
    low, high = np.percentile(bootstraps, [2.5, 97.5], axis=1)
    return diffs, low, high


def _coverage_line(run, result):
    if result is None:
        retained = 0
        omitted = list(RANKS)
    else:
        retained = int(result["retained_count"])
        omitted = [int(item["rank"]) for item in result["missing_ranks"]]
    omitted_text = ", ".join(str(rank) for rank in omitted) if omitted else "none"
    parts = [f"retained {retained}/{len(RANKS)}", f"omitted ranks: {omitted_text}"]
    if run["unavailable"]:
        unavailable = ", ".join(
            f"{name} (error: {_escape(run['unavailable'][name])})" for name in run["unavailable"]
        )
        parts.append(f"unavailable models: {unavailable}")
    if omitted or run["unavailable"] or result is None:
        parts.append("partial warning: not a full-window comparison over ranks 11–49 and all panel models")
    return f"- seed {run['seed']} matched spectra: " + "; ".join(parts)


def render(panel, runs):
    """Render one target's flank contrasts as a Markdown fragment."""
    models, protocol, cell_ids, cells = _validate_panel(panel)
    panel_order = list(models)
    ordered_runs = _validate_runs(runs, protocol, panel_order)
    diffs, lows, highs = _bootstrap(cells)

    spectra_results = []
    for run in ordered_runs:
        eligible = {name: run["slices"][name] for name in panel_order if name in run["slices"]}
        if eligible:
            result = spectra.compare_spectra(run["data"], eligible, minimum_coverage=1, ranks=list(RANKS))
        else:
            result = None
        spectra_results.append(result)

    def rms_diff(first, second, seed_index):
        result = spectra_results[seed_index]
        if result is None:
            return None
        first_rms = result["rms_log_difference"].get(first)
        second_rms = result["rms_log_difference"].get(second)
        first_value = _finite_number(first_rms) if first_rms is not None else None
        second_value = _finite_number(second_rms) if second_rms is not None else None
        if first_value is None or second_value is None:
            return None
        return first_value - second_value

    lines = [
        "## Flank contrasts",
        "",
        f"- Cells: {len(cell_ids)}; complete finite held-out cell_mse for all {len(MODELS)} panel models.",
        "- ΔMSE is first − second paired by cell; the 95% CI is a percentile bootstrap over cells "
        "(10,000 draws, seed 0, in chunks of 1,000). Negative favours the first model. "
        "Cell wins are cells with first < second, with ties shown when any occur.",
        "- Δ matched RMS is first − second RMS log spectral distance per seed (negative favours the "
        "first model), ranks 11–49 via `spectra.compare_spectra` on a common mask over the recording "
        "and all panel models with a matched recording in that seed. "
        "Spectral wins are available seeds with Δ RMS < 0.",
        "",
        "| pair (first − second) | Δ held MSE (95% CI) | cell wins | Δ matched RMS (seed 0) "
        "| Δ matched RMS (seed 1) | Δ matched RMS (seed 2) | spectral wins |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for index, ((first, second), diff) in enumerate(zip(PAIRS, diffs, strict=True)):
        wins = int(np.count_nonzero(diff < 0))
        ties = int(np.count_nonzero(diff == 0))
        wins_text = f"{wins}/{len(diff)}" + (f" (ties {ties})" if ties else "")
        rms_values = [rms_diff(first, second, seed_index) for seed_index in range(3)]
        available = [value for value in rms_values if value is not None]
        spectral_wins = f"{sum(1 for value in available if value < 0)}/{len(available)}" if available else "–"
        rms_cells = [_format_signed(value) if value is not None else "–" for value in rms_values]
        delta_text = (
            f"{_format_signed(float(diff.mean()))} "
            f"[{_format_signed(float(lows[index]))}, {_format_signed(float(highs[index]))}]"
        )
        lines.append(
            f"| {first} vs {second} | {delta_text} | {wins_text} | {' | '.join(rms_cells)} | {spectral_wins} |"
        )

    lines.append("")
    for run, result in zip(ordered_runs, spectra_results, strict=True):
        lines.append(_coverage_line(run, result))

    return "\n".join(lines) + "\n"

"""Persist manual exploration fits and project the journal into a replayable run."""

import fcntl
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

from edgar_study.frontier.complexity import complexity
from edgar_study.frontier.grammar import compile_equation
from edgar_study.upstream import MSE_SCALE, PENALTY, import_upstream

_SPLIT = "strict-holdout-v1"
_COHORT = "exploration"
_FITTER = "lm-bounded"
_STARTS = 10
_REQUESTED_MAX_ITER = 200


def _wave(rows):
    fitters = {row.get("protocol", {}).get("fitter", _FITTER) for row in rows}
    if len(fitters) > 1:
        raise ValueError("Use a separate workspace for each solver.")
    graph, episodes = {}, []
    for batch, row in enumerate(rows, 1):
        if row["trial"] != batch:
            raise ValueError(f"Expected sequential trial {batch}.")
        eq = compile_equation(row)
        count = len(eq.initial)
        control = row.get("control", False)
        node = "controls" if control else f"manual-{count}p"
        label = "Controls" if control else f"{count} parameter{'s' if count != 1 else ''}"
        graph.setdefault(
            node,
            dict(node=node, label=label, text=f"Manual trials · {label}", routes=[], introduced_at=batch),
        )
        mse = row["refit_mse"]
        cost = complexity(eq.text, count)
        metrics = dict(
            mse=mse,
            training_mse=row["training_mse"],
            parameters=count,
            complexity=cost,
            score=MSE_SCALE * mse + PENALTY * cost,
            paper_score=MSE_SCALE * mse + PENALTY * count,
        )
        if "example_parameters" in row:
            metrics["example_parameters"] = row["example_parameters"]
        candidate = dict(
            status="fitted", proposal=dict(equation=eq.text, initial=eq.initial), metrics=metrics
        )
        if "protocol" in row:
            candidate["protocol"] = row["protocol"]
        episodes.append(dict(node=node, lane="root", control=control, candidates=[candidate]))
    return dict(
        run_label="Manually tested equations",
        status="saved",
        config=dict(manual=True, starts=_STARTS, fitter=next(iter(fitters), _FITTER), split=_SPLIT),
        graph=list(graph.values()),
        episodes=episodes,
        replay_note="One batch per manual trial. Controls are excluded from the Pareto chart.",
    )


def _matches(row, episode):
    if not isinstance(episode, dict):
        return False
    candidates = episode.get("candidates") or []
    candidate = candidates[0] if candidates else {}
    proposal = candidate.get("proposal") or {}
    metrics = candidate.get("metrics") or {}
    return (
        proposal.get("equation") == row.get("equation")
        and list(proposal.get("initial", {}).items()) == list(row["initial"].items())
        and candidate.get("protocol") == row.get("protocol")
        and metrics.get("mse") == row.get("refit_mse")
        and metrics.get("training_mse") == row.get("training_mse")
        and metrics.get("example_parameters") == row.get("example_parameters")
        and episode.get("control", False) == row.get("control", False)
    )


def _guard_wave(path, rows):
    if not path.exists():
        return
    wave = json.loads(path.read_text())
    if not wave.get("config", {}).get("manual"):
        raise ValueError("Choose a separate output directory for the manual run.")
    episodes = wave.get("episodes", [])
    if len(rows) < len(episodes) or any(
        not _matches(row, episode) for row, episode in zip(rows, episodes, strict=False)
    ):
        raise ValueError(
            "Journal history diverges from the existing manual wave; "
            "use the matching journal or a separate output directory."
        )


def _persist(journal, output, trial=None):
    """Append an optional trial and publish the wave snapshot, returning (rows, saved trial)."""
    journal, output = Path(journal), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    path = output / "wave.json"
    with journal.open("a+" if trial is not None else "r") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        stream.seek(0)
        text = stream.read()
        rows = [json.loads(line) for line in text.splitlines() if line.strip()]
        _guard_wave(path, rows)
        saved = None
        if trial is not None:
            count = len(trial["initial"])
            saved = dict(
                trial,
                trial=len(rows) + 1,
                parameters=count,
                complexity=complexity(trial["equation"], count),
            )
            rows.append(saved)
        snapshot = json.dumps(_wave(rows), allow_nan=False)
        if saved is not None:
            separator = "\n" if text and not text.endswith("\n") else ""
            stream.write(separator + json.dumps(saved, allow_nan=False) + "\n")
            stream.flush()
        pending = path.with_suffix(".tmp")
        pending.write_text(snapshot)
        pending.replace(path)
    return rows, saved


def save(journal, output, trial=None):
    """Append an optional fit, then atomically publish a viewer snapshot from the journal."""
    rows, _ = _persist(journal, output, trial)
    return len(rows)


def history(journal):
    """Return the journal's trial dicts in order; a missing journal has no trials."""
    try:
        with Path(journal).open("r") as stream:
            fcntl.flock(stream, fcntl.LOCK_SH)
            return [json.loads(line) for line in stream if line.strip()]
    except FileNotFoundError:
        return []


def _load_cohort(dataset, upstream):
    from edgar_study.datasets import discovery_partition, load_dataset, prepare

    up = import_upstream(Path(upstream).resolve())
    response, angles, sha = load_dataset(dataset, up["utils"].extract_stimulus_related_response)
    x, y, groups, _ = prepare(response, angles, _SPLIT)
    explore, _ = discovery_partition(groups)
    return (x[explore], y[explore]), sha


def _fit_equation(eq, cohort):
    from edgar_study.frontier.protocol import fit_equation

    return fit_equation(eq, cohort, _REQUESTED_MAX_ITER, starts=_STARTS)


def _protocol(sha, cells):
    from edgar_study.datasets import DISCOVERY_PARTITION_SEED, TRIAL_SEED
    from edgar_study.fitting import LM_ITERATIONS

    return dict(
        cohort=_COHORT,
        cells=int(cells),
        dataset_sha256=sha,
        split=_SPLIT,
        fitter=_FITTER,
        starts=_STARTS,
        max_iter=min(_REQUESTED_MAX_ITER, LM_ITERATIONS),
        seed=0,
        trial_seed=TRIAL_SEED,
        discovery_partition_seed=DISCOVERY_PARTITION_SEED,
        metric="mse",
    )


def submit(proposal, *, journal, output, dataset, upstream, solver="jax"):
    """Fit one proposal's equation and initial values, persist it, and return the saved trial."""
    source = (
        dict(equation=proposal.get("equation"), initial=proposal.get("initial"))
        if isinstance(proposal, dict)
        else proposal
    )
    eq = compile_equation(source)
    if solver not in ("jax", "rust"):
        raise ValueError("Unknown solver.")
    fitter = "symbfitrs" if solver == "rust" else _FITTER
    if any(row.get("protocol", {}).get("fitter", _FITTER) != fitter for row in history(journal)):
        raise ValueError("Use a separate workspace for each solver.")
    cohort, sha = _load_cohort(dataset, upstream)
    settings = _protocol(sha, len(cohort[0]))
    trial = dict(equation=eq.text, initial=eq.initial, protocol=settings)
    if solver == "rust":
        from edgar_study.frontier import compare, protocol, solver_bench

        model, estimator = protocol.canonical(eq)
        spec = compare.Spec("manual", "candidate", model, estimator, eq.canonical_names)
        result = solver_bench.timed_fit(spec, cohort, source, "rust", 1)
        settings.update(solver_bench.rust_settings())
        example = result["fitted_params"][0]
        trial.update(
            refit_mse=result["mse"],
            training_mse=result["training_mse"],
            example_parameters=[example[eq.canonical_names.index(name)] for name in eq.initial],
            diagnostics=result["diagnostics"],
        )
    else:
        fit = _fit_equation(eq, cohort)
        trial.update(
            refit_mse=float(fit.mse),
            training_mse=float(fit.training_mse),
            example_parameters=[float(value) for value in np.asarray(fit.params, dtype=float)[0]],
        )
    _, saved = _persist(journal, output, trial)
    return saved


def run(args):
    """Fit one supplied equation or rebuild a saved run without touching the dataset."""
    if (args.equation is None) != (args.initial is None):
        raise SystemExit("Supply both --equation and --initial, or neither to rebuild.")
    saved = None
    if args.equation is not None:
        with redirect_stdout(sys.stderr):
            saved = submit(
                dict(equation=args.equation, initial=args.initial),
                journal=args.journal,
                output=args.output,
                dataset=args.dataset,
                upstream=args.upstream,
            )
        total = saved["trial"]
    else:
        total = save(args.journal, args.output)
    path = args.output / "wave.json"
    if getattr(args, "json", False):
        payload = saved if saved is not None else dict(trials=total, wave=str(path))
        print(json.dumps(payload, allow_nan=False))
        return
    result = f" · held-out MSE {saved['refit_mse']:.6f}" if saved else ""
    print(f"{path} · {total} trials{result}")

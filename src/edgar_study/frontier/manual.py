"""Persist manual exploration fits and project the journal into a replayable run."""

import fcntl
import json

from edgar_study.frontier.complexity import complexity
from edgar_study.frontier.grammar import compile_equation
from edgar_study.upstream import MSE_SCALE, PENALTY, import_upstream


def _wave(rows):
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
        episodes.append(dict(node=node, lane="root", control=control, candidates=[candidate]))
    return dict(
        run_label="Manually tested equations",
        status="saved",
        config=dict(manual=True, starts=10, fitter="lm-bounded", split="strict-holdout-v1"),
        graph=list(graph.values()),
        episodes=episodes,
        replay_note="One batch per manual trial. Controls are excluded from the Pareto chart.",
    )


def save(journal, output, trial=None):
    """Append an optional fit, then atomically publish a viewer snapshot from the journal."""
    output.mkdir(parents=True, exist_ok=True)
    path = output / "wave.json"
    with journal.open("a+" if trial is not None else "r") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        if path.exists() and not json.loads(path.read_text()).get("config", {}).get("manual"):
            raise ValueError("Choose a separate output directory for the manual run.")
        stream.seek(0)
        history = stream.read()
        rows = [json.loads(line) for line in history.splitlines() if line.strip()]
        if trial is not None:
            count = len(trial["initial"])
            rows.append(
                dict(
                    trial,
                    trial=len(rows) + 1,
                    parameters=count,
                    complexity=complexity(trial["equation"], count),
                )
            )
        snapshot = json.dumps(_wave(rows), allow_nan=False)
        if trial is not None:
            separator = "\n" if history and not history.endswith("\n") else ""
            stream.write(separator + json.dumps(rows[-1], allow_nan=False) + "\n")
            stream.flush()
        pending = path.with_suffix(".tmp")
        pending.write_text(snapshot)
        pending.replace(path)
    return len(rows)


def run(args):
    """Fit one supplied equation or rebuild a saved run without touching the dataset."""
    if (args.equation is None) != (args.initial is None):
        raise SystemExit("Supply both --equation and --initial, or neither to rebuild.")
    trial = None
    if args.equation is not None:
        from edgar_study.datasets import discovery_partition, load_dataset, prepare
        from edgar_study.frontier.protocol import fit_equation

        eq = compile_equation(dict(equation=args.equation, initial=args.initial))
        up = import_upstream(args.upstream.resolve())
        response, angles, _ = load_dataset(args.dataset, up["utils"].extract_stimulus_related_response)
        x, y, groups, _ = prepare(response, angles, "strict-holdout-v1")
        explore, _ = discovery_partition(groups)
        fit = fit_equation(eq, (x[explore], y[explore]), 200, starts=10)
        trial = dict(
            equation=eq.text,
            initial=eq.initial,
            refit_mse=fit.mse,
            training_mse=fit.training_mse,
            example_parameters=fit.params[0].tolist(),
        )
    total = save(args.journal, args.output, trial)
    result = f" · held-out MSE {trial['refit_mse']:.6f}" if trial else ""
    print(f"{args.output / 'wave.json'} · {total} trials{result}")

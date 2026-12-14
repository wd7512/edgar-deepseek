"""Grid of the Pareto-front equations and the two baselines, one column per neuron.

uv run python scripts/pareto_grid.py --run results/runs/session-a --run results/runs/wide-b --output experiments/symbfitrs-muse-session
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np
from matplotlib.figure import Figure

from edgar_study import paper_models
from edgar_study.datasets import discovery_partition, load_dataset, prepare
from edgar_study.frontier.fits import double_gaussian_parent
from edgar_study.frontier.grammar import compile_equation
from edgar_study.frontier.protocol import fit_equation, fit_model
from edgar_study.upstream import import_upstream

sys.path.insert(0, str(Path(__file__).parent))
from complexity_chart import complexity, pareto_front  # noqa: E402


def collect(runs):
    rows, seen = [], set()
    for run in runs:
        wave = json.loads((run / "wave.json").read_text())
        for event in wave.get("episodes", []):
            for record in event.get("candidates", []):
                if record.get("status") != "fitted":
                    continue
                proposal = record.get("proposal") or {}
                metrics = record.get("metrics") or {}
                text, initial = proposal.get("equation"), proposal.get("initial") or {}
                if not text or text in seen or metrics.get("mse") is None:
                    continue
                seen.add(text)
                rows.append(
                    {
                        "equation": text,
                        "initial": initial,
                        "parameters": len(initial),
                        "mse": float(metrics["mse"]),
                        "complexity": complexity(text, len(initial)),
                        "node": event.get("node"),
                    }
                )
    return rows


def per_cell_mse(model, x, y, params):
    return np.array(
        [np.mean((np.asarray(model(x[i], *params[i])) - np.asarray(y[i])) ** 2) for i in range(len(x))]
    )


def plot(rows, cohort, picks, path):
    x, y = cohort
    degrees = np.rad2deg(np.asarray(x))
    grid = np.linspace(0, 2 * np.pi, 361)
    figure = Figure(figsize=(3.0 * len(picks), 1.55 * len(rows)), layout="constrained")
    axes = figure.subplots(len(rows), len(picks), squeeze=False)
    for row_index, row in enumerate(rows):
        for column, cell in enumerate(picks):
            axis = axes[row_index][column]
            axis.scatter(degrees[cell], np.asarray(y)[cell], s=5, color="#637b9b", alpha=0.35, linewidths=0)
            curve = np.asarray(row["model"](grid, *row["params"][cell]))
            axis.plot(np.rad2deg(grid), curve, color=row["color"], lw=1.4)
            axis.set_xticks([0, 180, 360])
            axis.tick_params(labelsize=5)
            if row_index == 0:
                axis.set_title(f"Neuron {cell:02d}", fontsize=8)
            if column == 0:
                axis.set_ylabel(f"{row['name']}\nMSE {row['mse']:.4f}", fontsize=6)
    figure.savefig(path, dpi=130)
    print(f"Wrote {path}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, default=Path("data/gratings_drifting_GT1_2019_04_12_1.npy"))
    parser.add_argument("--upstream", type=Path, default=Path("."))
    parser.add_argument("--cells", type=int, default=5)
    parser.add_argument("--starts", type=int, default=10)
    args = parser.parse_args(argv)
    up = import_upstream(args.upstream.resolve())
    response, angles, _ = load_dataset(args.dataset, up["utils"].extract_stimulus_related_response)
    x, y, groups, _ = prepare(response, angles, "strict-holdout-v1")
    explore, _ = discovery_partition(groups)
    cohort = (x[explore], y[explore])

    front = pareto_front(collect(args.run))
    rows = []
    for item in front:
        equation = compile_equation({"equation": item["equation"], "initial": item["initial"]})
        result = fit_equation(equation, cohort, 200, starts=args.starts, fitter="symbfitrs")
        rows.append(
            {
                "name": f"{item['complexity']:.2f} · {item['parameters']}p {item['equation'][:38]}",
                "model": equation.model,
                "params": result.params,
                "mse": result.mse,
                "color": "#c2413b",
            }
        )
    double = double_gaussian_parent(up, starts=args.starts, fitter="symbfitrs")
    _, double_mse, _, double_params = double.solve(cohort, 200)
    rows.append(
        {
            "name": "double Gaussian baseline",
            "model": double.model,
            "params": double_params,
            "mse": double_mse,
            "color": "#2f6f9f",
        }
    )
    paper = fit_model(paper_models.ai_model, paper_models.ai_estimator, cohort, 200)
    rows.append(
        {
            "name": "peaky double Gaussian (EDGAR paper)",
            "model": paper_models.ai_model,
            "params": paper.params,
            "mse": paper.mse,
            "color": "#3f8f5f",
        }
    )
    errors = per_cell_mse(rows[0]["model"], cohort[0], cohort[1], rows[0]["params"])
    picks = np.argsort(errors)[np.linspace(0.1, 0.9, args.cells).astype(int)]
    for row in rows:
        print(f"{row['mse']:.5f}  {row['name']}")
    args.output.mkdir(parents=True, exist_ok=True)
    plot(rows, cohort, [int(cell) for cell in picks], args.output / "pareto_grid.png")


if __name__ == "__main__":
    main()

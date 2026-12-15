"""Grid of the Pareto-front equations and the two baselines, one column per neuron.

Picks five neurons that span behaviour and difficulty: orientation selectivity, tuning width,
second-lobe strength, noise and the double Gaussian's per-cell error are rank-normalised and
sampled by farthest-point so the columns are as different from one another as the data allows.
Writes the data the viewer's Charts tab reads (charts.json beside wave.json) and a
matplotlib copy of the grid.

    uv run python scripts/pareto_grid.py --run results/runs/wide-b --output experiments/symbfitrs-muse-session
"""

import matplotlib

matplotlib.use("Agg")

from edgar_study.frontier.pareto_grid import main

if __name__ == "__main__":
    main()

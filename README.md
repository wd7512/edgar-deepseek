# EDGAR × OpenCode Go

[EDGAR](https://github.com/reillytilbury/EDGAR)'s equation-discovery loop, unchanged, with OpenCode Go models instead of Gemini. Results: [docs/PHASE_0.md](docs/PHASE_0.md). Differences from the paper: [METHOD_DIFFS.md](METHOD_DIFFS.md).

## Setup

```bash
uv sync --locked
```

```bash
mkdir -p data && curl -fL https://ndownloader.figshare.com/files/15479246 -o data/gratings_drifting_GT1_2019_04_12_1.npy
```

Set `OPENCODE_API_KEY_FILE` to a file holding your OpenCode Go key.

## Run

```bash
export JAX_PLATFORMS=cpu DATA=data/gratings_drifting_GT1_2019_04_12_1.npy
```

```bash
uv run edgar run --model hy4-flash-free --dataset $DATA
```

```bash
uv run edgar rescore --run results/runs/<run-id> --dataset $DATA
```

`run` searches the discovery cells; `rescore` picks a winner on the selection cells and scores it on the locked test cells. Add `--iterations 2 --islands 4 --cell-fraction 0.25` for a 30-minute run. Paid models need `--allow-paid`; spend stops at $9.50.

## Frontier search

The [discovery infrastructure plan](docs/discovery/README.md) tracks the refactor, scientific protocol, viewer design and decision log.

Use `--exploration-only` for exploratory runs. The runner saves the shortlist and stops at
`exploration_complete` before evaluating confirmation cells. Resume preserves this choice.
Without it, completed searches normally proceed to confirmation. `--finalize` is incompatible
with exploration-only mode. Muse generation requires explicit zero pricing in the provider catalog.
Use `--max-requests 1` for a one-request smoke run. The limit covers all generation
attempts across the run, including transport retries, follow-ups and resumes. It is
independent of the number of proposed equations (`--k`) and conversation turns (`--patience`).

Keep the run directory together when resuming. New exploration-only runs link
`manifest.json` to an append-only `provenance.jsonl` for proposal and fit evidence.
`wave.json` records committed progress. For capped runs, `requests.jsonl` separately
counts generation attempts, including requests without a response.

`frontier` defaults to Go (HY4 Flash Free, bounded LM). `--provider muse` selects
Muse Ember 1.1 and symbfitrs (10 starts, 5 ms per neuron per start). Set `MUSE_API_KEY_FILE`,
`MUSE_API_KEY` or `MUSE_DOTENV` for Muse. Both providers accept `--fitter adam`,
`--fitter symbfitrs` or `--fitter lm-bounded`.

```bash
uv run edgar frontier --dataset "$DATA" --output results/runs/fresh --provider muse --exploration-only --max-requests 1 --waves 1 --batches 1 --k 1 --seed 0
uv run edgar frontier --dataset "$DATA" --output results/runs/linear-100 --provider muse --exploration-only --spawn linear --batches 10 --waves 10 --complexity-score
uv run edgar frontier --dataset "$DATA" --output results/runs/inherited --provider muse --exploration-only --complexity-score --seed-ideas results/runs/fresh
uv run edgar frontier --dataset "$DATA" --output results/runs/inherited --resume
```

The default is six batches of four proposals. `--spawn linear` starts a from-scratch
generated search from `b + a*cos(theta) + c*sin(theta)` only; the double Gaussian remains
the hidden comparator. `--seed-ideas` snapshots the previous
Pareto equations (or an exported JSON list) and refits them as independent roots
before batch one. Resume restores that snapshot and the original settings. Use the
seed option with older experimental symbfitrs runs: their fitting bounds differed.
`--complexity-score` keeps the best reference by 10 × held-out MSE + 0.01 × complexity.
`--rank-bias` also changes the mode mix; omit it for the original sampling policy.
Serve several runs from one landing page (each run links to its frontier page; **View all** is the combined Pareto chart):

```bash
uv run edgar frontier-view --runs results/runs/linear-100 results/runs/<run> --port 8767
```

A `charts.json` beside a wave adds the neuron grid and EDGAR reference to its charts page;
generate one with `scripts/pareto_grid.py --run <run> --output <dir>`, and pass a pooled
`--charts` file to `--runs` for the same grid on **View all**.

### Equation playground

Run `uv run edgar frontier-playground` and open the printed loopback URL.
Preview initial values without the dataset, or choose **Fit & save** to
evaluate on exploration cells and append a trial. Agents can do the same
from the repository root without running a server:

```bash
uv run edgar frontier-playground preview --equation 'b+a*cos(theta-m)' --initial '{"b":0.4,"a":1,"m":3}'
uv run edgar frontier-playground fit --equation 'b+a*cos(theta-m)' --initial '{"b":0.4,"a":1,"m":3}'
uv run edgar frontier-playground history
uv run edgar frontier-playground preview --trial 1
uv run edgar frontier-playground curve --probe 1-1
uv run edgar frontier-playground charts --step 1
```

Each non-server command returns JSON. `fit --trial 1` repeats the fit as a
new trial. All commands share `results/runs/playground/` by default. Use
the same `--output DIR` for both clients to work in a different directory.
`trials.jsonl` is the history; `wave.json` is the replay snapshot. To rebuild
the snapshot from a journal, use `uv run edgar frontier-manual --journal DIR/trials.jsonl --output DIR`.
The [command map](docs/discovery/VIEWER.md#equation-playground) describes
the score sources. The historical manual run below stays separate.

To try the faster experimental Rust optimizer, use a fresh workspace:

```bash
uv run edgar frontier-playground --solver rust --output results/runs/playground-rust
uv run edgar frontier-playground fit --solver rust --output results/runs/playground-rust --equation 'b+a*cos(theta)' --initial '{"b":0.4,"a":1}'
```

Both clients retain JAX scoring and refuse to mix solvers in one journal.
JAX remains the default because Rust had slightly higher average held-out
MSE in the [paired benchmark](docs/discovery/SOLVERS.md).

### Manually tested equations

Rebuild the run from the tracked journal (no dataset needed), then include it on the overview and in **View all**:

```bash
uv run edgar frontier-manual
uv run edgar frontier-view --runs results/runs/edgar-gaussian-1000 results/runs/linear-1000 results/runs/linear-100 results/runs/manual --charts results/runs/all-runs/charts.json
```

To fit and save one more trial with the grid's ten-start exploration protocol:

```bash
uv run edgar frontier-manual --equation 'b+a*cos(theta-m)' --initial '{"b":0.4,"a":1,"m":3}'
```

Each successful fit appends to `experiments/manual-trials.jsonl` and refreshes
`results/runs/manual/wave.json`. Commit the journal to share additions. Replay keeps all
attempts grouped by parameter count; charts exclude controls and use the best MSE for
repeated equation text. Refresh the overview and charts to see new trials. Neuron
grids are separate snapshots: rerun `scripts/pareto_grid.py` with `--run results/runs/manual`
alone or alongside the other runs to refresh them.

## Develop

```bash
uv run gate
```

```bash
uv run check
```

See [AGENTS.md](AGENTS.md).

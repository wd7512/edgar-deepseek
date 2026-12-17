# Discovery audit protocol (living)

Status: living plan, not results. **[Current]** = behaviour in code/tracked artifacts today. **[Proposed]** = audit rule to freeze before
the next confirmatory look. Decisions/amendments: [DECISIONS.md](DECISIONS.md); overview: [README.md](README.md). No score moves between protocols.

**Scope checkpoint (2026-12-16, DEC-G12).** D3-A and D4 exercised the
evaluation pipeline. The [G10 interventions and probes](SHAPE.md) and
[G11 paired refits](CHORD.md) are completed exploration studies, not new
search objectives. Their [exposure summary](EXPOSURE.md#post-audit-development-access)
records reuse of the same cohort. D5 uses synthetic fixtures first. Preserve
target, split, fitting policy, score source and spectral rank coverage when
displaying comparisons. In particular, do not rank positive-only and
all-response MSE together or merge distances computed on different masks.
No D6 search arms or D7 validation protocol have been approved.

## 1. Freeze the legacy front; refit canonically, separately

- **[Current]** Legacy raw front = recorded metrics in `results/runs/{linear-100,linear-1000,edgar-gaussian-1000,manual}/wave.json` (gitignored) and
  `experiments/pareto-equations.{md,jsonl}` (`recorded_mse`), plus `experiments/manual-trials.jsonl`, `experiments/seeds/{recovered-front,manual-front,edgar-peaky}.json`.
  Values came from each run's own fitter/starts/warm starts/`--complexity-score`/spawn (`manifest.json`, `wave.json:config`).
- **[Frozen 2026-12-15, DEC-G1]** Copied the six tracked sources, four waves and three frontier manifests to `results/discovery/legacy-167d0e0/` locally before refitting. All 13 copies verified against the [SHA-256 inventory](legacy-167d0e0.sha256). From the snapshot directory, run `shasum -a 256 -c ../../../docs/discovery/legacy-167d0e0.sha256`. The revision identifies the audit checkout, not the code that generated each historical run.
  Never overwrite `wave.json`/`charts.json` in place. The raw front stays a historical
  record of what the search saw; cancelled/`exploring` runs are labelled as such, not completed.
- **[Current]** Canonical refit tools exist but differ: `edgar compare` (`src/edgar_study/frontier/compare.py`, `native`|`common-start`, fitters `lm-bounded|adam` only)
  writes `summary.json` with a full protocol block; `scripts/pareto_grid.py` and `frontier-manual` refit on exploration, 10 starts, `max_iter=200`. Legacy symbfitrs
  bounds differ — `frontier/runner.py` refuses to resume them and directs users to refit via `--seed-ideas`.
- **[Proposed]** One canonical protocol (fitter, starts, seed, `max_iter`/`fit_budget_ms`, cohort) is named in DECISIONS.md *before* refitting, applied to every
  candidate **and** both controls, written to a new directory. Cross-run claims use canonical refits only; `recorded_mse` is shown alongside, never pooled with them.

### D3-A frozen shortlist pilot

Frozen before the first canonical score, 2026-12-15 (DEC-G8). Use the
[snapshot](legacy-167d0e0.sha256) and select the historical front by ascending
recomputed `complexity` then published `refit_mse`, retaining strict MSE improvements.
Exclude both flagged manual controls. Of 145 eligible journal rows, retain these
one-based source lines in order (`M` manual, `P` Pareto):

`M8 M12 M61 M14 M60 M70 M56 M19 M55 M23 M75 M24 M76 M32 M79 P65 M36 M39 M47 M46`.

Compare with upstream `neuron_model_2_jax` and `paper_models.ai_model`. Use
`strict-holdout-v1`, 791 exploration cells in the order returned by `discovery_partition`, partition seed 881,
trial split seed 0, fit seed 0. Native training estimators for controls, declared
initials in canonical order for proposals, nine jittered starts (scale 0.5)
in addition to the native start. No pruning or parent warm start. Bounded LM
uses relative step 0.25, tolerance `1e-4`, at most 200 iterations, and the
7,200-angle training-response guard with lowest-training-error fallback if all
starts violate the band. This is not a hard parameter box.

Report mean per-cell held-out trial MSE, training MSE, and paired differences
(candidate minus each reference). Use common cell bootstrap draws, NumPy
`default_rng(0)`, 10,000 resamples of 791 cells with replacement, percentile
2.5 and 97.5 endpoints. Intervals are descriptive, conditional on this
recording and shortlist, with no adjustment for selection or multiplicity.
Repeat the two references and M46 for the DEC-G8 reproducibility check.
Historical scores remain separate; this is not the full candidate front.

The [solver comparison](SOLVERS.md) uses `symbfitrs` 0.4.0 without a
deadline. It keeps the D3-A estimators, starts, split, scoring and guard.
Rust has a 200 accepted-step and 201 evaluation ceiling and `ftol=1e-4`.
These stopping rules differ from JAX. Playground `--solver rust` uses
this benchmark budget; default manual JAX fits retain the 100-step cap.
For the [accepted-step sweep](SOLVERS.md#accepted-step-sweep), explicit
`solver-bench --solver rust --max-steps K` replaces both ceilings with
one cap on accepted updates per start. Convergence can still stop earlier.
The [adaptive comparison](SOLVERS.md#adaptive-stopping) varies native
`--ftol` or replays `--plateau` from step 10. Replay uses training loss
only and reports executed and selected steps separately.
The bounded patience follow-up fixes the cap at 30 and the three-step
threshold at 0.003, requiring two or three consecutive qualifying checks
from step 10, resetting after a larger gain. Compare the same 22 models
and 791 cells, retaining the known Manual 14 failure case.

For D5 grid contrasts, pair each candidate with the double Gaussian
refitted on the same exploration cells, held-out trial split and start
budget. Resample whole cells with replacement using 10,000 shared draws
(`default_rng(0)`) and the 2.5th and 97.5th percentiles of mean paired
MSE differences. Use all cells, not the illustrative neuron subset.
These are descriptive post-selection intervals, not independent tests.

#### Reproducing D3-A

The run at `5c7b04b` used the pinned recording and verified the two journal
hashes against the tracked manifest. With the snapshot available, run from
the repository root, using fresh output directories:

```sh
uv run python -m edgar_study.frontier.refit \
  --dataset data/gratings_drifting_GT1_2019_04_12_1.npy \
  --output results/discovery/d3-a-5c7b04b
```

Repeat the two controls and M46 in a separate process at the same revision:

```sh
uv run python - <<'PY'
from pathlib import Path
from edgar_study.frontier import refit as r

snapshot = r.SNAPSHOT_DEFAULT
selected = {"manual-46": r.shortlist(snapshot)["manual-46"]}
dataset = Path("data/gratings_drifting_GT1_2019_04_12_1.npy")
up, cohort, digest, ids = r._load_exploration(dataset, Path.cwd())
protocol = r._protocol(digest, ids, r._git_sha(Path.cwd()), snapshot)
r.fit_all(r.compare._specs(up, selected), cohort,
          Path("results/discovery/d3-a-repeat-5c7b04b"), protocol, selected)
PY
```

Each `summary.json` includes ordered recording cell IDs, fitted parameters
with column names and per-cell errors. Keep these files local. The two jobs
ran concurrently, so their timings are unsuitable for comparing solver speed.

After both jobs finish, use the reporting code from `5b81202` or later:

```sh
uv run python - <<'PY'
import json
from pathlib import Path
from edgar_study.frontier import curve_audit, pilot_report, refit

root = Path("results/discovery")
primary = json.loads((root / "d3-a-5c7b04b/summary.json").read_text())
repeat = json.loads((root / "d3-a-repeat-5c7b04b/summary.json").read_text())
print(pilot_report.render(primary, repeat))
dataset = Path("data/gratings_drifting_GT1_2019_04_12_1.npy")
print(json.dumps(curve_audit.audit(primary, *refit._load_exploration(dataset, Path.cwd())), allow_nan=False))
PY
```

## 2. Data, cohorts and exposure

**Disposition (DEC-G5):** The [inventory](EXPOSURE.md) found earlier evaluations in every historical cohort. Any prospective confirmation below requires newly eligible data. Only the 791 exploration cells are open for development.

- **[Current]** One pinned recording only: `data/gratings_drifting_GT1_2019_04_12_1.npy`, SHA-256 pinned in `src/edgar_study/datasets.py:DATASET_SHA256` (any other file
  rejected by `load_dataset`). `prepare(..., "strict-holdout-v1")`: activity/concentration thresholds 0.4/0.55, responses scaled to norm 100, cell split seed 42 into
  discovery ½ · selection ¼ · locked-test remainder; `discovery_partition` (seed 881) splits discovery ¾ exploration / ¼ confirmation (791/264 cells in current manifests).
- **[Current exposure]** Exploration cells are fitted for every candidate and 10/batch are shown as images (`frontier/images.py:prepare_images`, image seed per wave;
  panels plot *held-out* trials vs the parent fit). Completed searches normally evaluate confirmation after exploration (`runner.py:execute`). `--exploration-only` stops after the shortlist; partition IDs are still recorded. `edgar compare` accepts
  only `exploration|confirmation|discovery`, refusing selection/locked cells; those are used only under `--finalize` (pick on selection, score locked once, resume blocked).
- **[Proposed]** Keep a per-cohort exposure ledger: image views, fits, `compare` calls, manual/grid refits, with dates/args. One predeclared confirmation evaluation of a
  frozen shortlist only after eligibility review; further peeking reclassifies those cells as exploration. Inspect `results/frontier/main-100/analysis/` all-cell summaries and trace downstream use before declaring any holdout independent. Unknown exposure is not a clean bill of health (DEC-G2).

## 3. Training-only fitting

**Playground (DEC-G13):** use the existing manual exploration protocol:
positive-response trials, `strict-holdout-v1`, ten starts, bounded LM
with the effective 100-iteration ceiling in `protocol.fit_model`. New
journal rows record the effective budget. This differs from the D3-A
200-iteration benchmark. Preview uses initial values only; the example
curve after fitting represents one cell. Repeated edits after viewing
held-out error are development accesses, not independent confirmation.

- **[Current]** `frontier/protocol.py:fit_training/fit_model`, `frontier/symbfit.py:fit`: estimator and every start (own start + seeded per-cell jitter + optional parent warm
  start replacing the last jitter) see training trials only; the winning start is chosen by training error (LM-bounded cap `0.25·(1+|p|)`, ≤100 iterations; symbfitrs 5 ms/start
  default, winner by float32 training loss). Held-out trials only score. Trial split: seed 0 halves (`datasets.py:TRIAL_SEED`).
- **[Proposed]** Freeze starts/seed/jitter/`relative_step`/guard/budget in the protocol block (`compare` records `SAME_PROTOCOL` fields and refuses `--against` mixes).
  Audit fitter misses offline with `edgar fitbench` nesting violations (`frontier/bench.py`, `docs/FITTING_BENCHMARK.md`): a nested child's training error above its parent's
  flags optimizer failure, not evidence about equations.

## 4. Estimands, controls and uncertainty

- **[Current]** Unit quantity: per-cell held-out MSE. Score = `10·MSE + 0.01·k` (`upstream.py:MSE_SCALE/PENALTY`); with `--complexity-score` the search instead uses
  `10·MSE + 0.01·complexity` (both stored by `frontier-manual`). Controls: double Gaussian (upstream seed 2 via `frontier/fits.py:double_gaussian_parent`, 5 params) and paper
  equation `paper_models.ai_model` (11 params, clipped). `compare.paired`: mean per-cell ΔMSE/Δscore vs each control, SE = SD(Δ)/√n. Regional estimand: 12×30° held-out-bin
  MSE (`fits.py:measure`); runner confirmation rule = lower whole-curve MSE than baseline *and* every parent, no bin regressing >5% of the comparator's MSE.
- **[Proposed]** Primary estimand: paired mean ΔMSE (candidate − control) on confirmation under the canonical protocol, per control. Secondary: Δscore under *both* penalty
  versions (labelled, never mixed), worst-bin regression, fit-failure rate. Uncertainty: cell-bootstrap CI for ΔMSE (code gives SE only), with `n` cells/failures stated and
  seed-to-seed spread (§6) reported separately, never pooled as cells. Cell intervals are conditional on this recording. Predeclare one primary contrast or adjust the family of confirmatory tests (e.g. Holm); freezing alone does not correct multiplicity. Harness drift ≈0.002 MSE
  (`experiments/seeds/recovered-front.md`) is a caution to re-estimate by repeat exploration refits in Stage A, not a constant.

## 5. Constants, clips and complexity

- **[Current]** Grammar (`frontier/grammar.py`): ≤12 declared parameters, numbers ∈ [−100,100], `theta`/`pi` reserved; numeric constants in equation text are *fixed*, not
  fitted. `frontier/complexity.py:complexity` counts operators + numeric constants + `pi` beyond the `k−1` free joins (X.YYY); the paper score ignores them. Implementation
  constants are structure too: soft-cutoff gain 20 (grammar) vs `tanh(10·…)` (symbfitrs), clips in `curves.py` (σ∈[0.05,3], p∈[0.5,8]) and `paper_models.py` (widths ≥0.01,
  exponents ∈[0.1,10]), symbfitrs per-parameter bounds.
- **[Proposed]** Each audited equation gets a constants inventory: every literal, clip/bound, fixed population constant (cf. `experiments/seeds/manual-front.md`: these count
  toward complexity, not parameter count), marked *chosen on exploration* where applicable. Freeing/perturbing constants is a new labelled trial, not a refit detail.

## 6. Staged trials: stochastic seeds vs steering

- **[Current]** Stochasticity: scheduler/image seeds (`--seed`, `image_seed=seed+wave`), LLM sampling (frontier temp 0.5, effort `none`/`low`). Steering (model never sees
  scores): `--temperature`/`--rank-bias` guides, `--complexity-score`, `--spawn linear|double-gaussian`, `--seed-ideas`, `--graph` lanes (`frontier/ideas.py`, `prompts.py`).
  Cleanest current steering design: `edgar prompt-ab` (`frontier/ab.py`) — fixed contexts/parents/images, first reply only.
- **[Proposed] Stage A (offline, no API):** freeze legacy front (§1), canonical refit on exploration, estimate refit drift. Defer confirmation until after policy selection and eligibility review.
  **Stage B (stochastic):** frozen config/prompt/fitter across a seed list fixed in DECISIONS.md; per-seed yield/front reported; seeds are replicates, not a menu.
  **Stage C (steering):** one lever at a time, paired by context or seed (prompt-ab style where possible); estimand = paired yield/gain difference. Hold mode mix fixed when varying rank bias; the stock flag also changes modes. Match root counts and baseline visibility, count failed attempts against budget, and analyse inherited roots separately. Report improvement over batch zero at fixed parameter budgets and hypervolume gain using a frozen reference point.

## 7. Geometry (population) claims

- **[Current]** `src/edgar_study/geometry.py`: 256 bins × 6 repeats, CV-chosen smoothing, rcvPCA over 60 assignments (estimates may be ≤0, dropped by `_usable`), power-law/
  Gaussian fits over dimensions **11–49** only, log or linear space. `scripts/paper_analysis/run.py` applies this to data/paper-model curves; no frontier candidate has a measured
  fitted-population spectrum in tracked artifacts, and fitted shape parameters can collapse (e.g. exponent →2) — single-cell MSE buys no geometry claim.
- **[Proposed]** Any geometry claim needs fitted-parameter populations (candidate + both controls) through the same pipeline, reporting α, M, fit space, retained-positive count,
  and sensitivity to range/space/bin seed. Finite-window caveat, verbatim in reports: an 11–49 fit is a windowed description, not an asymptotic exponent, and dropping non-positive
  eigenvalues truncates it.
- **[Proposed]** Check periodicity, nonfinite or out-of-domain responses and unintended spikes between observations on a dense circular grid. Compare bandwidth, peak separation, asymmetry, opposite-direction response and vector selectivity against identically processed data. Record the response scale, baseline treatment and unreliable-cell exclusions. Inspect outliers rather than enforcing two equal-width lobes.
- **[Proposed]** For DEC-P2, start with RMS log-eigenvalue differences on common positive ranks after trace normalisation. Freeze the rank mask rule and minimum coverage on synthetic controls first. Use matched sampling and noise for data and simulations; publish missing ranks and uncertainty, not just a single distance.

### D4 diagnostic checks

`frontier.shape.shape_diagnostics` measures absolute endpoint mismatch, the
largest adjacent change including wraparound, and excursions beyond each
cell's training-response band. At the first grid maximum, compare the
response with the one half a turn away. For harmonic orders 1 and 2 use
the Fourier magnitude after subtracting each curve's minimum, divided by
its shifted sum. Flat curves have undefined harmonic ratios. These are
descriptive checks, not biological exclusion thresholds (see DEC-G3 and R1).

`frontier.spectra.compare_spectra` uses one finite positive rank mask across
data and all models, renormalises each spectrum to unit sum on that mask,
and reports RMS natural-log differences, coverage and reasons for omissions.
The caller must specify a coverage minimum. No empirical threshold is set.

**Synthetic check for DEC-P2:** On ranks 11–49, take `s = rank**-4.26`.
Centre log rank to obtain `z`, then regress `z²` on an intercept and `z`
to get residual `q`. Both `2*s` and `s*exp(0.5*q)` have fitted log-log slope
−4.26. Their distances from `s` at full coverage are 0 and 0.134727,
respectively. Thus a slope can miss curvature even with no missing ranks.
This checks the metric, not whether any fitted population matches the data.

### D4 three comparisons

Frozen before the all-response refit and empirical spectral comparisons
(DEC-G9). Use the same 791 exploration IDs in the same order, both controls
and all 20 candidates, with the original normalization for each cell:
multiply every response by 100 divided by the L2 norm of the first 1,712
positive responses. This retains the D3 scale, not an independent test split.

1. **Matched recording.** Use D3 parameters, predicting at all 4,282 recorded
   angles. D3 trained on a cell-specific positive-response subset; the
   recording includes zeros. Bin observations and predictions identically in
   256 directions × six repeats with `geometry.bin_repeats`. Add the same
   rotated, mean-subtracted recording residuals (`independent_noise`) to each
   model's binned predictions. Rotation preserves noise magnitudes but need not
   remove every correlation. Use `geometry.rcvpca` on observations and simulations.
2. **All-response sensitivity.** Fit on the shared 4,282-trial grid, including
   zeros, with the same D3 solver settings and trial permutation seed 0
   (2,141 train and 2,141 held out). Repeat the matched recording analysis.
   Report paired MSE differences within target only.
3. **Noiseless populations.** Evaluate each set of fitted parameters at 256
   uniform bin centres and compare centred PCA spectra with both controls.
   These distances are not estimates of agreement with recorded data.

For each recording analysis use binning seed 0, then 1 and 2 as sensitivity
checks, not independent replications. Report positive ranks and log-space
α and Gaussian decay M on each spectrum's positive ranks 11–49. For distances
use the common positive mask across all models within each analysis, trace
normalise there, and require full 39-rank coverage for a full-window claim.
Partial distances are diagnostics only; report omitted ranks. Do not interpret
near-zero numerical PCA tails as evidence for a decay law.

For peak shape, use the connected half-height width above each curve's
minimum on the 7,200-angle grid. Interpolate the first crossing on each side
of the first maximum. Report median width in degrees, median absolute
`(right-left)/(right+left)`, ties and undefined widths. Screen fitted
absolute sine/cosine powers for negative, zero and subunit positive exponents
at trigonometric zeros. This narrow check is not a general domain proof.

#### Reproduce the three comparisons

Start from the complete D3-A summary and the verified historical snapshot.
The all-response fit refuses to overwrite a directory. To reuse a completed
refit, omit the `all_trials.run` line and point `full` at its directory.
Both targets use the same recorded angles for geometry, but each curve audit
uses the training band from its own target.

```sh
VECLIB_MAXIMUM_THREADS=1 uv run python - <<'PY'
import json
from pathlib import Path
from edgar_study.frontier import all_trials, curve_audit, geometry_run, refit
from edgar_study.frontier.geometry_report import render
from edgar_study.frontier.power_extrema import audit_power_extrema

base = Path("results/discovery")
dataset = Path("data/gratings_drifting_GT1_2019_04_12_1.npy")
primary = json.loads((base / "d3-a-5c7b04b/summary.json").read_text())
positive, full = base / "d4-positive-repeat", base / "d4-all-repeat"
all_trials.run(primary, dataset, full)
secondary = json.loads((full / "summary.json").read_text())
recording = all_trials.load(primary, dataset)
for directory, summary, training in [
    (positive, primary, refit._load_exploration(dataset, Path.cwd())),
    (full, secondary, recording),
]:
    directory.mkdir(exist_ok=True)
    audit = curve_audit.audit(summary, *training)
    extrema = audit_power_extrema(summary, training[1])
    (directory / "extrema.json").write_text(json.dumps(extrema, allow_nan=False))
    (directory / "audit.json").write_text(json.dumps(audit, allow_nan=False))
    runs = []
    for seed in range(3):
        result = geometry_run.run(summary, *recording, seed=seed)
        (directory / f"geometry-{seed}.json").write_text(json.dumps(result, allow_nan=False))
        runs.append(result)
    (directory / "report.md").write_text(render(summary, audit, runs))
PY
```

## 8. Independent recordings

- **[Current]** None: all splits are cells/trials within the one pinned recording, so "confirmation" means held-out cells, not an independent animal/session/recording.
  `load_dataset`'s hard SHA pin blocks a second recording today.
- **[Proposed]** Replication requires a second recording: record its hash/preparation in DECISIONS.md, parameterise the pin (separate code change), then run the frozen
  canonical protocol untouched by the first recording's results.

## 9. Short free-only Muse API smoke (proposed; not run under this audit)

- **[Current]** `--provider muse` → `muse-ember-1.1` (`frontier/runner.py`); endpoint/key/log handling in `go_client.py` (`MUSE_API_KEY_FILE|MUSE_API_KEY|MUSE_DOTENV`,
  `muse_calls.jsonl`); defaults symbfitrs/10 starts/5 ms, effort `low`, temp 0.5, 8192 tokens. The frontier runner now requires explicit zero input and output prices and rejects unknown or nonzero pricing in the `cost` block. A provider response without this schema blocks generation.
- **[Smoke, blocked by pricing]** Require verified zero pricing, explicit exploration-only termination and a request cap before trying the API. Omitting `--finalize` does **not** skip confirmation. Use a fresh directory, `--provider muse --exploration-only --max-requests 1 --waves 1 --batches 1 --k 1 --seed 0`, symbfitrs 10 starts at 5 ms/start. No fallback.
  Pass only if the manifest and checkpoint identify exploration only, a valid proposal fits, logs account for the request and total cost is verified zero. Otherwise record the failure and stop.
- **2026-12-15 preflight:** `GET https://api.meta.ai/v1/models` listed `muse-ember-1.1` without `cost`. `is_zero_priced` returned false. Stopped under DEC-G4 before loading data or constructing a prompt: zero generation attempts, zero fits, no cohort exposure. The OpenCode free subagent listing is a different route.

## 10. Reporting and amendment

- **[Current]** Artifacts: `manifest.json` (dataset SHA, seeds, cohort cell IDs, config), `wave.json` (prompts, draws, metrics), compare `summary.json` (protocol + per-cell MSE), API/spend logs. Capped runs reserve attempts in `requests.jsonl`. New exploration-only runs link to [versioned provenance](ARCHITECTURE.md#new-exploration-runs-sidecar-contract-dec-g7) in `provenance.jsonl`. The header checks the current Git revision on resume; keep the original checkout available. The revision does not identify uncommitted edits.
- **[Proposed]** Each audit claim ships: protocol fingerprint, exposure-ledger excerpt, legacy-vs-canonical table (side by side, unpooled), per-cell differences with CIs, failure
  counts, constants inventory, geometry sensitivity if claimed. Amendments go in DECISIONS.md (date + rationale); a change after seeing confirmation results starts a new stage and
  demotes prior confirmation cells to exploration. Report measured results including null/failed stages.

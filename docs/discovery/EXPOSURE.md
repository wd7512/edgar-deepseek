# D1 exposure inventory

**Date:** 2026-12-15 · **Branch/baseline:** `refactor/discovery-infrastructure` at `fbb505f` ·
**Governs:** [DEC-G2 in DECISIONS.md](DECISIONS.md#dec-g2--separate-exploration-from-confirmation-no-new-locked-use-pending-exposure-audit--accepted-2026-12-15)
and [PROTOCOL.md §2](PROTOCOL.md#2-data-cohorts-and-exposure) / §9. This file is the exposure audit
DEC-G2 requires before any new selection/locked use. It does not authorise any use.

**2026-12-17 (DEC-G13):** playground integration checks used synthetic
cells. Preview evaluates initial values only. A real **Fit & save** or CLI
`fit` uses exploration cells; treat every such result as development evidence.

**2026-12-17 solver comparison:** [Rust and JAX](SOLVERS.md) reused the
first 64 and then all 791 exploration cells, including their held-out
trial errors. This is another development access on the positive target.
The [seven step budgets](SOLVERS.md#accepted-step-sweep) reused all 791
exploration cells; comparisons across budgets are exploratory.
The [adaptive investigation](SOLVERS.md#adaptive-stopping) reused these
cells for six settings and inspected cell 18820 after comparing results.
Two patience replays and a scoring/guard audit reused the same 791
exploration cells, including the known failure case. No independent data.
The clipping counterfactual and four Rust prototype runs reused these cells.
Winning starts were inspected after observing the largest residual differences.

**Method guardrails for this inventory:** local manifests, wave/analysis summaries, code and tracked
evidence only. No scoring was executed, no dataset was loaded, and no raw held-out responses were
opened. Files that contain response values (`data/*.npy`, `results/manual_cohort.npz`, response-point
columns in tracked JSON/CSV) were identified by name/code path only; their values were not read.
Cell-level work below uses identifiers, positions, counts and aggregate keys only.

## 1. Cohorts (one pinned recording)

Source: `src/edgar_study/datasets.py:prepare(..., "strict-holdout-v1")`,
`discovery_partition` (seed 881), trial split seed 0 (`TRIAL_SEED`).

| Cohort | Cells | Derivation |
| --- | ---: | --- |
| Eligible | 2,110 | Activity >0.4 and concentration >0.55 over all trials; keep the first floor(0.4 × total trial count) positive responses per cell; scale the retained vector to norm 100 |
| Discovery | 1,055 | First half of eligible cells under JAX permutation seed 42 |
| Exploration | 791 | First ¾ of discovery under seed 881 |
| Confirmation | 264 | Remaining ¼ of discovery |
| Selection | 527 | Next ¼ of eligible cells under seed 42 |
| Locked test | 528 | Remainder of eligible cells |
| Other cells | Outside the eligible set | The broader `scripts/paper_analysis/run.py` "all cells" fits (`norms > 0`) are not a test cohort |

Trial level: retained trials are halved by seed 0 into fit trials and held-out (score) trials.
All frontier/manual/compare/bench/rescore fitting fits on fit trials only and scores held-out trials
(`frontier/protocol.py`, `frontier/fits.py:measure`). Two structural caveats apply everywhere:

- Eligibility, trial cropping and norm-100 scaling are computed from each cell's full retained-trial
  vector (both trial halves) before any split. Held-out *trials* are therefore never fitted, but they
  are not untouched by preprocessing.
- Every "score on cohort X" refits per-cell parameters on X's fit trials. Exposure below means
  scores, aggregate parameters, images or points derived from X reached a person, a model, a pool or
  a selection rule, or were available in a published artifact. Availability does not establish who saw them or whether they influenced a later equation.

## 2. Evidence base and provenance status

Tracked (in Git): seed/manual/pareto journals under `experiments/`, upstream run summaries under
`docs/artifacts/{smoke,fast,phase0_1_full,edgar_runs}/`, session reports under
`experiments/symbfitrs-muse-{session,wide}/`, and [`../LEAKAGE.md`](../LEAKAGE.md).

Local only (gitignored `data/`, `results/`; present on this machine, absent from a clean checkout):
the pinned recording, frontier manifests/waves/charts under `results/runs/`, upstream run directories,
and all of `results/frontier/main-100/analysis/`. No tracked file lists selection or locked cell IDs;
the only local eligible-ID list found is the `row,cell_id` metadata columns of
`results/frontier/main-100/analysis/per-neuron-metrics.csv`. Section 6 shows how cohorts were
re-derived from IDs alone and verified exactly against the frontier manifests.

Key local artifacts (SHA-256, first 16 hex chars). The later [§1 snapshot](legacy-167d0e0.sha256)
includes the frontier waves, manifests and tracked sources, not the broader historical analyses below.

| Artifact | SHA-256 (prefix) |
| --- | --- |
| `results/runs/linear-100/{manifest,wave}.json` | `434c68c51c71deeb`, `45787fb97b88c037` |
| `results/runs/linear-1000/{manifest,wave}.json` | `4bb80053a56301c9`, `059bf3265bf8582d` |
| `results/runs/edgar-gaussian-1000/{manifest,wave}.json` | `d21f03cf0e649ad5`, `3125721a08746dc7` |
| `results/runs/manual/wave.json` | `04610583c1345985` |
| `results/frontier/main-100/analysis/fair-comparison.json` | `11610d3964abe089` |
| `results/frontier/main-100/analysis/frontier-vs-paper-summary.json` | `292b21da0b25aece` |
| `results/frontier/main-100/analysis/validation-confirmation.json` | `8d67674cc11db570` |
| `results/frontier/main-100/analysis/converged-common-warm-start.json` | `f1beb14e2e200e11` |
| `results/frontier/main-100/analysis/per-neuron-metrics.csv` | `e8b89a8f1390113c` |
| `results/frontier/main-100/analysis/validation-per-neuron.csv` | `36d4627a0487dce5` |
| `docs/artifacts/smoke/rescore.json` | `2f003466cdd1f454` |
| `docs/artifacts/fast/rescore.json` | `d7485cd443eb5a8f` |
| `docs/artifacts/edgar_runs/runs/*/data.json` (219bfc / b0f216 / fa1fb9) | `47850d5088b0e0b3` / `46961117ab08f569` / `309603bf0cf4c415` |
| `experiments/{manual-trials.jsonl,pareto-equations.jsonl}` | `e1385d73bcf0fb0f`, `fd901a496bdcd0fc` |

## 3. Actual known accesses, by cohort

### 3.1 Exploration (791) — extensive, by design

- **Frontier runner** (`frontier/runner.py:execute`, `measure_node(..., explore)`): every fitted
  candidate is fit and scored on exploration held-out trials; the double-Gaussian baseline and each
  seed idea are scored the same way. Local waves: `linear-100` 358 fitted candidates (100/100
  batches, complete, `finalize=false`), `linear-1000` 2,668 fitted (797/1,000 batches, still
  `exploring`), `edgar-gaussian-1000` 2,380 fitted (741/1,000, `exploring`). All three manifests
  store identical exploration/confirmation ID lists (791/264) and `complexity_score=true`;
  scheduler temperature/rank-bias are unset, but with complexity scoring the *system* adopts each
  node's best-scoring equation as its reference (`adopt`), so exploration scores steer lineage
  without being shown to the model.
- **Images to the proposer** (`frontier/images.py:prepare_images`): 10 exploration cells per batch,
  held-out trials plotted against the parent fit, reused within a wave (`image_seed = seed + wave`).
  Recorded `cells` in each wave are positions 0–790 into the exploration array. Actual coverage:
  `linear-100` 1,000 image slots / 91 distinct cells / 10 image seeds; `linear-1000` 7,970 slots /
  517 distinct / 80 seeds; `edgar-gaussian-1000` 7,400 slots in 740 batches (1 batch failed image
  preparation) / 495 distinct / 75 seeds. Seed pools also carry exploration-derived content:
  `linear-1000` seeds P1–P19 (residual-derived texts and initials), `recovered-front.json` initials
  are medians from exploration verification fits (`experiments/seeds/recovered-front.md`), and manual
  equations embed constants tuned during exploration (`experiments/seeds/manual-front.md`). The
  `edgar-peaky` seed is paper-derived, not data-derived (see §4).
- **Manual journal** (`frontier/manual.py:run`, tracked `experiments/manual-trials.jsonl`): 79
  sequential trials, each fit on exploration only (10 starts, `lm-bounded`, 200 iterations);
  each successive trial was designed after seeing prior exploration results. Stated in
  `manual-front.md`: "no independent confirmation cohort was scored."
- **Refits and grids on exploration only:** `scripts/pareto_grid.py` (front equations + double
  Gaussian + paper model, 10 starts) writes `charts.json` per run and a pooled
  `results/runs/all-runs/charts.json`. Its 5 plotted neurons were verified by the §6 derivation to be
  exploration cells in all four charts files; `charts.json` stores their observed responses (all
  retained trials) for the viewer. `experiments/pareto-equations.jsonl` (68 rows) and session
  `families.jsonl` files likewise record exploration refit/recorded MSEs.
- **Prompt-AB and fitbench (code paths):** `frontier/ab.py` and `frontier/bench.py` both restrict
  themselves to exploration (bench: first N exploration cells, cached to a local `cohort.npz`;
  `docs/FITTING_BENCHMARK.md` reports a 64-cell run). No `results/fitbench/` or compare
  `summary.json` outputs exist locally, so no additional local access is proven beyond those docs.
- **Upstream EDGAR runs see a different "training" pool:** upstream's own 50/50 split treats all
  1,055 discovery cells (exploration + confirmation) as its training half for search scoring and
  image plots (`src/edgar_upstream/hypothesis_engine.py` main, seed 42). Smoke, phase0, 219bfc,
  b0f216 and fa1fb9 all ran on the full recording under that split, so their searches were scored on
  confirmation cells as part of discovery. The fast run used a 25% discovery subset written to a
  reduced recording (`engine.py:discovery_subset`); its manifest records no cell list, and a
  reconstruction under current code puts ~51 of its 264 subset cells in confirmation (upstream then
  trains on 132 of the subset).

### 3.2 Confirmation (264) — accessed multiple times; not untouched

- **`linear-100` completion pass:** after exploration, the runner measures *every* reference node
  (66 nodes, not a small frozen shortlist) plus the double-Gaussian baseline on confirmation, applies
  its beat-baseline-and-parents rule, and writes per-node confirmation metrics (held-out MSE, training
  MSE, 12-bin angle MSE, first-cell example parameters) and claims (`supported_fit`: idea-16, idea-44,
  idea-51) into `wave.json`. `linear-1000` and `edgar-gaussian-1000` were cancelled while
  `exploring` and have empty confirmation lists — no confirmation access from those waves.
- **Earlier session run:** tracked `experiments/symbfitrs-muse-session/REPORT.md` records the same
  runner logic on a predecessor run (180 episodes, 51 nodes tested on confirmation, 5 confirmed).
  Its wave/manifest are not present locally (see §5).
- **`main-100` analyses (local, no generator script or manifest in repo):** `validation-confirmation.json`
  and `validation-per-neuron.csv` score double Gaussian, paper model and an unattributed 10-parameter
  "Frontier" on exactly the 264 confirmation cells (per-cell MSEs included); `fair-comparison.json`
  and `converged-common-warm-start.json` each report a further confirmation aggregate for the same
  nominal 10p model under different protocols (the three confirmation scores disagree). The identity
  of the 7p/10p "Frontier" equations and two of the protocols are not recorded anywhere locally.
- **Upstream discovery pool:** as above, confirmation cells were inside the search-scoring pool for
  all full-recording upstream runs.

No other local artifact scores confirmation: `compare` can be *asked* for confirmation
(`frontier/compare.py:cohort_rows` allows it) but no `summary.json` from it exists locally.

### 3.3 Selection (527) — used to pick winners

- **`rescore` winner selection** (`src/edgar_study/rescore.py`): for each run it scores the top-10
  learned programs by discovery loss plus both Gaussian seeds (12 candidates) on selection cells and
  picks the winner by lowest selection penalised score; per-candidate selection score/MSE and median
  fitted parameters are stored. Proven artifacts: tracked `docs/artifacts/smoke/rescore.json` and
  `docs/artifacts/fast/rescore.json`, local `results/runs/20261123-170837-219bfc/rescore.json`, and
  tracked `docs/artifacts/edgar_runs/runs/*/data.json` candidate lists for b0f216 and fa1fb9 (their
  local run directories are absent, but the selection fields prove `rescore` ran).
- **Upstream final evaluation (full-recording completed runs):** after the search, upstream computes
  `test_loss` for every island program on its test half — exactly selection+locked pooled (1,055
  cells) — fits parameters on those cells, deduplicates the combined database by that held-out loss
  (`genetic_helpers.remove_duplicates(..., loss_type='test_loss')`), and plots top-model fits on test
  cells. This is the leak fixed for later pool reads (`upstream.py:searched_programs` drops
  `test_loss/mean_loss/params/initial_params` and reads island databases; see `../LEAKAGE.md`).
  Per run: smoke and 219bfc completed this step (219bfc's combined database is present locally;
  `../LEAKAGE.md` records that re-running its `rescore` on the island pool changed 5 of 10
  candidates but not the winner). Phase0 stopped after generation 4 with the final step explicitly
  not run; fa1fb9's upstream final step never ran (spend cap; databases rebuilt, `../LEAKAGE.md`);
  the aborted local run `20261123-165959-29c523` never reached a final step. Fast's upstream final
  test half lies inside its 264-cell discovery subset, not in strict selection. Whether b0f216
  completed the upstream final step cannot be confirmed locally (run directory absent).
- **`main-100` all-cell analyses** include selection cells inside the 2,110-cell aggregates and
  per-cell file (see §3.4).
- **Paper analysis** (`scripts/paper_analysis/run.py`) fits every eligible cell for five models
  (double Gaussian, paper ladder, run winner) and reports `split_errors` broken down by
  discovery/selection/locked/all — selection aggregates for those models are in tracked
  `paper_analysis.json` files.

The frontier runner's `--finalize` selection step exists in code (`runner.py` lines 524–540) but no
local wave used it: all three frontier manifests have `finalize=false` and no wave contains
`selection` or `locked` keys.

### 3.4 Locked test (528) — scored repeatedly; one-shot already spent

- **`rescore` locked scoring:** winner + both Gaussian seeds scored on locked cells, once per
  `rescore` invocation. Proven for smoke, fast, 219bfc (local + tracked page), b0f216 and fa1fb9
  (tracked `data.json` locked blocks). 219bfc was re-scored after the pool fix (`../LEAKAGE.md`), so
  its locked winner score was computed at least twice (same winner/value reported). The two Gaussian
  seeds' locked aggregates repeat identically across the three tracking pages.
- **Page/analysis refits on locked:** `scripts/paper_analysis/page_data.py` re-scores winner and
  double Gaussian on locked cells, computes per-cell gains and the fitted-exponent distribution over
  all 528 locked cells, and selects 4 locked example cells by gain; `run.py` additionally fits all
  eligible cells (including locked) for its spectra/R² tables. Tracked outputs store, for specific
  locked cells, raw trial points/means and fitted curves: page-data examples (4 per run),
  `example_cell` (1 locked cell, eligible position 1877 in all three runs, chosen by locked R²
  percentile, fit + held-out trials stored), `improved_cells` (4 locked cells by gain), and delta
  examples (mostly locked; two exploration in fa1fb9). Positions were classified with the §6
  derivation; response values were not read for this inventory.
- **Upstream final test-half fits** on pooled selection+locked for completed full runs (above),
  including tracked `docs/artifacts/smoke/upstream_top_model_fits.png` and local 219bfc
  `combined/top_model_fit_*.png` plots of test-half cells (post-search reporting images).
- **`main-100` all-cell analyses:** `per-neuron-metrics.csv` (2,110 rows: 791 exploration + 264
  confirmation + 1,055 neither, i.e. selection+locked pooled; §6 derivation splits the 1,055 into
  527/528) and the `all` aggregates in `frontier-vs-paper-summary.json` (7p Frontier),
  `fair-comparison.json` and `converged-common-warm-start.json` (10p) each score locked cells.
  `two-curves-cell-1877.*` stores observed bin means/SEs for eligible position 1877 — a locked cell
  by the same derivation (header/filename only inspected here).
- **All-responsive-cells fits:** `run.py` also fits double Gaussian, paper model and winner to all
  ~20,616 responsive cells (beyond eligible) for its "all cells" spectra. Post-hoc analysis only;
  no candidate selection used it.

`edgar compare` refuses locked/selection by construction (`cohort_rows` raises; covered by
`tests/unit/frontier/test_compare.py`). No local frontier wave, manual trial, grid or bench access
to locked cells was found.

### 3.5 Access-path summary (actual vs capability)

| Path | Exploration | Confirmation | Selection | Locked | Status |
| --- | :---: | :---: | :---: | :---: | --- |
| Frontier runner search/images | ✓ | — | — | — | Actual, 3 waves |
| Frontier runner confirmation pass | — | ✓ | — | — | Actual, `linear-100` only (+ predecessor session) |
| Frontier runner `--finalize` | — | — | ✓ | ✓ | Code only; never used locally |
| Manual trials / pareto grid / viewer charts | ✓ | — | — | — | Actual |
| `edgar compare` | ✓ | capability | refused | refused | No local output found |
| `edgar fitbench` / prompt-AB | ✓ | — | — | — | Code + tracked doc; outputs absent locally |
| Upstream search (full runs) | ✓ (as discovery) | ✓ (as discovery) | until final step | until final step | Actual |
| Upstream final evaluation | — | — | ✓ pooled | ✓ pooled | Actual for smoke/219bfc; absent phase0/fa1fb9/165959; fast = discovery subset only |
| `rescore` | discovery loss only | — | ✓ pick | ✓ winner+seeds | Actual, ≥5 runs |
| Paper-analysis scripts | ✓ | ✓ (in eligible/discovery fits) | ✓ | ✓ + raw examples | Actual, 3 tracked runs |
| `main-100` analyses | ✓ | ✓ | ✓ pooled | ✓ pooled | Actual; generator/equations unrecorded |

## 4. Possible influence (bounded vs unbounded)

- **Direct selection influence (bounded, documented):** every upstream-tracked winner was *picked*
  using selection cells, so winner identity already reflects selection information. For 219bfc the
  combined-database leak is bounded by the recorded rerun: pool changed 5/10 candidates, winner and
  locked score unchanged (`../LEAKAGE.md`). For smoke/fast, whether their tracked `rescore.json`
  came from the pre-fix combined pool or the island pool is not recorded — influence unbounded
  beyond the stored candidate lists.
- **Confirmation influence (bounded for `linear-100`, unbounded via `main-100`):** `linear-100`
  confirmation outcomes and `supported_fit` labels are in `wave.json` and a tracked predecessor
  report; any shortlist or seed choice made after reading them is confirmation-informed. The
  `main-100` aggregates influenced claim/protocol choices at repo level (their verdict flips with
  protocol), but because the 7p/10p equations are unattributed, no equation-level tuning can be
  traced to them — and none can be cleared either.
- **Human-visible locked material:** tracked pages store raw points for ~15 distinct locked cells
  across the three EDGAR runs (positions classified in §3.4) plus locked aggregates in notes that
  compare winners across runs. Anyone who read those pages before designing candidates was exposed
  to locked-derived examples and outcomes; viewers are not logged.
- **Seed-pool carry-over:** recovered-front initials (exploration medians), manual fixed constants
  (exploration-tuned, counted in complexity), `linear-1000` P-seeds (exploration-residual texts) and
  `edgar-peaky` (paper-shaped equation, explicitly "as in EDGAR's 11-parameter winning tuning
  model") all inject prior information into any future search that seeds from them. By documented
  provenance this is exploration/paper-derived, not confirmation/selection/locked-derived — except
  that `edgar-peaky` makes "discovery" of the paper form circular for that run.
- **Model-side channels:** frontier prompts contain no scores, but references are score-adopted under
  complexity scoring, and proposers see held-out-trial images of exploration cells by design.
  Upstream image feedback plots discovery cells' retained trials. API logs locally
  (`muse_calls.jsonl`, `spend.jsonl`, upstream `api_calls.jsonl`) record prompt hashes/image counts,
  not scores passed to models. Model memory of the EDGAR paper is a separate channel, probed only
  for hy4-flash-free in `../LEAKAGE.md` (no recall found); DeepSeek was not probed and Muse probing
  is not recorded — treat paper-form matches from unprobed models as unattributed.
- **Preprocessing:** eligibility/normalisation use all cells and both trial halves (§1). This can
  carry at most inclusion/scale information about locked/selection cells; no per-cohort score
  feedback flows from it.

## 5. Scope and unknowns

This inventory covers the local checkout at `fbb505f`, tracked artifacts, and the gitignored
`results/` tree present on this machine. It does **not** cover off-repo notebooks/chats, deleted
worktrees (the Dec-2026 cleanup removed old `linear-100`/`wide-a` runs; `recovered-front.md`), or
machines other than this one. Material unknowns:

- `main-100` generator, protocols for `fair-comparison`/`validation-*`, and the exact 7p/10p
  "Frontier" equations; no manifest or wave accompanies `results/frontier/main-100/`.
- b0f216/fa1fb9 local run directories (only tracked page/analysis JSONs survive): exact
  `rescore` invocation count, upstream-final completion for b0f216, and pool version for smoke/fast.
- Predecessor sessions `session-a`/`wide-a`/`wide-b` and `run-20`/`run-cold-10` (fitbench fixtures):
  tracked reports only; waves/manifests deleted, so cell lists and confirmation counts rest on
  report text + runner semantics of the time.
- Fast run's exact 264-cell subset (no `search_cell_ids` in its manifest; counts in §3.1 are a
  reconstruction under current `discovery_subset` code, and its `repo_sha` is not in this repo).
- `results/manual_cohort.npz` (local, contains `x`/`y` arrays by member name): origin and cohort
  unlabelled; **not opened** for this inventory. Treat as raw-bearing and unprovenanced.
- Who viewed tracked locked example pages/PNGs, and any use of `compare --cohort confirmation`
  whose outputs were not kept.
- Knowledge-frontier example PNGs under `docs/knowledge-frontier-{inputs,residuals}/`: by runner
  design these render exploration samples, but the exact cells/session are not identified in-file.

Unknown exposure is not a clean bill of health (DEC-G2): every item above defaults to "exposed"
for eligibility purposes until a custodian derivation proves otherwise.

## 6. Reproducible inventory procedure (metadata only)

All steps use `uv run python`; none loads the recording or runs a fitter. Re-derive cohorts from
identifiers alone, then join every artifact's cell lists/positions against them:

1. **Separate tracked from local:** `git ls-files`, `git check-ignore -v <path>`, `git status`.
2. **Summarise manifests/waves by keys and counts** (never response values): cohort list lengths,
   `finalize`, episode/candidate-status counts, confirmation outcomes, presence of
   `selection`/`locked` keys, image-cell positions. Frontier manifests give exploration/confirmation
   ID lists directly.
3. **Re-derive all four cohorts from IDs:** take the 2,110 eligible IDs in ascending order (locally:
   `row,cell_id` columns of `per-neuron-metrics.csv`; on a clean checkout this needs a custodian
   export of `prepare` indices — a tracked gap, §7). Apply the seed-42 JAX permutation and ¼ cuts of
   `datasets.py:56-62`, then the seed-881 discovery partition (`datasets.py:77-81`) on discovery
   *positions*. Verify: derived exploration/confirmation sets must equal the frontier manifests
   exactly (they do at `fbb505f`, including list order across all three manifests). Then label any
   ID/position list in any artifact (per-neuron `cell_id`s, validation IDs = confirmation set,
   charts `neurons` = exploration positions, tracked example `row`/`cell` fields, `two-curves`
   position 1877 = locked).
4. **Read rescore/page artifacts by keys/counts only:** `selection_rule`, `cell_counts`, which
   candidates carry `selection`/`locked_test`, example row fields — not `points`/`means`/`curves`.
5. **Audit code paths:** search `src/`, `scripts/` and frozen upstream for `prepare(`,
   `discovery_partition`, `cohort_rows`, `finalize`, `test_loss`, `groups[`; classify each as
   actual (artifact proves it ran) vs capability (code allows it).
6. **Record hashes** of every artifact relied on (SHA-256 file hashes, §2) and freeze copies before
   any refit (PROTOCOL §1).

Prohibited during inventory: `load_dataset`/`prepare` on the real recording, opening `.npy`/`.npz`
response files or response-value columns, running `edgar compare/fitbench/rescore` or any frontier
run, and any API call.

## 7. Recommendations by cohort (DEC-G2 disposition)

| Cohort | Disposition | Usable for |
| --- | --- | --- |
| Exploration (791) | **Search/tuning only.** Every candidate was fit/scored here; all 791 cells score-exposed even where never imaged. | Hypothesis generation, canonical refits, constants/initials provenance. Never confirmatory. |
| Confirmation (264) | **Previously evaluated.** Full-node pass in `linear-100` (+ predecessor), ≥3 `main-100` scorings incl. per-cell file, inside upstream discovery pool. | Descriptive secondary comparisons only, labelled exposed with multiplicity noted. No fresh-confirmation claims for the current pool. |
| Selection (527) | **Previously used for model choice.** Picked tracked upstream winners; inside upstream final test-half and `main-100` all-cell files. | Historical record only. |
| Locked test (528) | **Previously scored** (≥5 `rescore` locked scorings, upstream finals for completed full runs, all-cell analyses, paper-analysis fits, published examples). | Keep closed. Future independent validation needs a new recording (PROTOCOL §8). |
| Ineligible cells | Out of scope by design. | Geometry context only (`run.py` all-cells fits). |

Consequences and required follow-ups before any confirmatory step (D1 closure inputs, not executed here):

1. **Keep DEC-G2 locked/selection closure in force.** This audit finds locked-derived information in
   tracked pages, pools and aggregates; per DEC-G2's reversal trigger, claims stay exploratory and
   locked use stays closed. A confirmatory claim on this recording would need a candidate-level
   provenance proof that no locked/selection/confirmation aggregate shaped the candidate — none of
   the current pool can supply it (manual/frontier candidates: `main-100` unattributed; upstream
   winners: selection-picked and locked-scored).
2. **Freeze a custodian cohort manifest** (eligible/selection/locked ID lists from `prepare` indices,
   hashes in §2) outside the tracked tree, so future inventories do not depend on a gitignored CSV.
3. **Start the per-cohort exposure ledger** (PROTOCOL §2) from this file: date, command, cohort,
   n cells, candidate IDs, protocol, output path, operator — backfilled for §3 events, mandatory for
   any future `compare`/manual/grid/refit. At the audit baseline the runner normally progressed to
   confirmation. Commit `0331a5a` added an explicit `--exploration-only` stop and resume tests.
   Use this flag for probes (PROTOCOL §9).
4. **Label raw-bearing artifacts in place** (no deletion — they are evidence): tracked
   `edgar_runs` pages/`paper_analysis.json` (locked points), `charts.json` (exploration observed),
   `two-curves-cell-1877` (locked observed bins), `results/manual_cohort.npz` (unknown provenance).
5. **Independent replication path:** parameterise the dataset pin and predeclare cohort derivation
   for a second recording before seeing its results (PROTOCOL §8); until then, all results on this
   recording are exploratory, with confirmation/selection/locked aggregates reported only as
   exposed descriptives alongside raw exploration MSE (DEC-G3).

## Post-audit development access

Retrospective summary, separate from the metadata-only D1 inventory above.
The branch studies used the same 791 exploration cells. Dates identify the
study records, not exact invocation times. Paths are local under
`results/discovery/`; linked reports identify the models and procedures.

| Date | Study and access | Output directories |
| --- | --- | --- |
| 2026-12-15 | [D3-A](D3-A.md): 22 positive-response fits per cell and three model repeat checks | `d3-a-5c7b04b` |
| 2026-12-15 | [D4](D4.md): all-response refits, curve audits and recorded population comparisons on both targets | `d4-positive-a316b70`, `d4-all-a316b70` |
| 2026-12-16 | [G10](SHAPE.md): eight fixed-parameter interventions and three new fits per target | `mechanisms-a1af1e2`, `shape-{positive,all}-01f6edf` |
| 2026-12-16 | [G11](CHORD.md): six new fits per target, plus influence checks on 790-cell subsets | `chord-{positive,all}-c3ff6ab` |

These are repeated development uses, not independent samples. This backfill
does not capture every command or operator; per-invocation logging and the
custodian manifest remain follow-ups. The D5 baseline used synthetic inputs.

*Related:* [DECISIONS.md](DECISIONS.md) (DEC-G2, DEC-G3) · [PROTOCOL.md](PROTOCOL.md) ·
[README.md](README.md) (D1 row) · [`../LEAKAGE.md`](../LEAKAGE.md) · [`../KNOWLEDGE_FRONTIER.md`](../KNOWLEDGE_FRONTIER.md)

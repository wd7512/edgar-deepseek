# Discovery decisions register

**Living register — created 2026-12-15; reviewed 2026-12-16.** Index: [Discovery README](README.md). Append dated entries; never rewrite history — supersede it.

**How to read.** Status: `Accepted` = binding until superseded; `Proposed` = not yet binding; `Superseded`/`Rejected` = closed. Evidence labels: **[paper]** = what a cited paper claims; **[local]** = this repo's code/docs/artifacts; **[choice]** = our inference or decision. A paper never endorses our G/P choices merely by being cited. IDs are stable and never reused.

## Accepted guardrails

### DEC-G1 — Freeze legacy compatibility — Accepted 2026-12-15
- **Decision:** The six upstream modules in `src/edgar_upstream/` stay frozen at upstream commit `0943922` (no edits, no `__init__.py`); existing split, scoring, and artifact semantics stay compatible. New work is additive, or explicitly supersedes this entry.
- **Alternatives rejected:** editing upstream in place; silently changing splits/scores/complexity so old artifacts change meaning.
- **Rationale:** **[local]** `../../AGENTS.md` requires the freeze and `import_upstream` refuses to run if the modules differ; comparability of reruns depends on it.
- **Disconfirming test / reversal trigger:** a legacy-compatibility/import-refusal check fails in a way no additive change can fix → open a superseding DEC with a migration and identical-output fixtures; never edit silently.

### DEC-G2 — Separate exploration from confirmation; no new locked use pending exposure audit — Accepted 2026-12-15
- **Decision:** Exploration panels/scores generate hypotheses only. Freeze hypothesis, prediction, comparison, and pass/fail rules before checking on confirmation neurons never shown in exploration. Selection/locked cells stay outside both loops; locked cells are used once for a final predeclared comparison. **No new locked (or selection) use until an exposure audit lists every cell, prompt, pool, and prior score that could have reached the search.**
- **Alternatives rejected:** promoting exploration winners directly; reusing locked cells for tuning or model choice; treating repeated confirmation passes as independent evidence.
- **Rationale:** **[paper]** Cawley & Talbot show optimising a finite-sample selection criterion overfits it and biases subsequent performance estimates. **[local]** `../LEAKAGE.md` documents a locked-cell leak via `test_loss` deduplication (fixed); `../KNOWLEDGE_FRONTIER.md` §§3–4 states the freeze-then-confirm rule.
- **Disconfirming test / reversal trigger:** audit finds locked-derived information in panels, prompts, or candidate pools, or confirmation overlap with exploration panels → claims downgraded to exploratory and locked use stays closed. Synthetic-fixture check: a planted contrast must promote only after fresh confirmation.

### DEC-G3 — Raw MSE retained as reference metric — Accepted 2026-12-15
- **Decision:** Always report unpenalised raw MSE — with its exact definition, cohort/split, trials, and fitter protocol — alongside any penalised score, complexity, or spectral/selectivity readout. Composites never replace it, and MSEs from different cohorts/protocols are never compared as if common; sub-tolerance differences are ties, not wins.
- **Alternatives rejected:** penalised/composite score only; pooling MSEs across cohorts, fitters, or windows.
- **Rationale:** **[paper]** Mazurek et al. show readouts are incomparable unless defined identically: OI/DI vs OSI/DSI denominators differ, post-hoc choice of the preferred stimulus inflates weak cells, and they recommend circular-variance/vector measures instead. **[choice]** the same discipline applies to our MSE labels. **[local]** `../FITTING_BENCHMARK.md` shows fitter protocol alone moves error materially.
- **Disconfirming test / reversal trigger:** audit finds a reported "MSE" mixing training/held-out trials, cohorts, or fitters → comparison withdrawn and refit under one common protocol (`edgar compare`).

### DEC-G4 — Only free Muse Ember probes, with verified free API access — Accepted 2026-12-15
- **Decision:** Model probes use only Muse Ember via a route verified free ($0) at call time; record model id, route, seed, and cost in the run log. No paid models, no `--allow-paid`, no silent fallback to a paid endpoint.
- **Alternatives rejected:** best-available model regardless of cost; paid confirmation probe; assuming a familiar route is still free.
- **Rationale:** **[local]** `../../AGENTS.md` bans paid calls; `../KNOWLEDGE_FRONTIER.md` notes free access removes token cost, not compute, rate-limit, or repeated-viewing overfit risk. **[choice]** this is a budget/reproducibility constraint, not a claim that this model is scientifically best.
- **Disconfirming test / stop trigger:** any nonzero charge, paid/plausibly-paid endpoint, or model-id mismatch in the ledger → halt probes; re-verify free access before resuming.

### DEC-G5 — Historical cohort disposition — Accepted 2026-12-15

- **Decision:** Continue development on the 791 exploration cells. Treat previous confirmation scores as descriptive. Keep selection and locked cells closed. Independent validation requires fresh data and a frozen analysis plan.
- **Alternative:** Reshuffle the same recording. This changes labels without undoing historical access.
- **Evidence:** **[local]** [Exposure inventory §§3–7](EXPOSURE.md) documents repeated evaluations, including full-recording analyses. It cannot establish whether each result influenced each candidate. **[paper]** R2 motivates separating selection from evaluation. **[choice]** This conservative disposition applies to new claims, not a retrospective rejection of every historical result.
- **Revisit when:** An independently sourced recording has a verified identity, documented exposure history and predeclared processing, sampling and evaluation rules. Record its eligibility separately. This applies DEC-G2.

### DEC-G6 — Count generation attempts before dispatch — Accepted 2026-12-15

- **Decision:** A capped frontier run reserves one slot before each generation POST, including retries, checks and repairs. An interrupted request consumes its slot. The run keeps the same cap on resume. A catalog lookup is metadata only. DEC-G4 still applies independently.
- **Alternatives:** Counting successful responses loses timeouts; counting proposals misses retries; resetting the counter at each process start makes a one-request probe repeatable by accident.
- **Evidence:** **[local]** `go_client.py` can retry a single call and `frontier/agent.py` can request follow-ups. **[choice]** Losing an unused reservation in a crash is preferable to exceeding a declared budget.
- **Stop trigger:** More generation POSTs than reservations, silent budget resets or advancement to confirmation after denial invalidate the probe. Reproduce with offline transport and resume fixtures before re-enabling it.

### DEC-G7 — Keep new-run provenance beside the checkpoint — Accepted 2026-12-15

- **Decision:** Use a versioned append-only sidecar for new exploration runs. A fresh run gets its own identity even with identical inputs. The checkpoint owns committed search progress. On resume, verify the sidecar against that progress before extending it.
- **Alternative:** Embedding all provenance in each `wave.json` snapshot would simplify atomic replacement but enlarge checkpoint rewrites and couple legacy readers to the evidence schema.
- **Evidence:** **[choice]** User selected sidecar storage. **[local]** The [frozen inputs](legacy-167d0e0.sha256) include two interrupted version-4 waves. Their source locations identify observations, not independent executions.
- **Reversal trigger:** A resumed fixture duplicates or drops an attempt, changes its identity, accepts a conflicting history or exposes raw prompts. Block provenance-based comparisons until replay reconciles exactly.

### DEC-G8 — Staged canonical refit pilot — Accepted 2026-12-15

- **Decision:** Before fitting, freeze [D3-A](PROTOCOL.md#d3-a-frozen-shortlist-pilot) on 791 exploration cells. Compare 20 historical shortlist entries with both references using native starts, bounded LM, 10 starts and an actual ceiling of 200 iterations. The user approved the staged comparison before full-pool reconstruction.
- **Alternatives:** A common start mapped by parameter name can assign the wrong meaning to a symbol in an unrelated equation. Parent warm starts give inherited models additional information. The historical `symbfitrs` wrapper uses time budgets and parameter boxes and lacks an equivalent symbolic implementation of the clipped paper control. Defer these sensitivity analyses rather than changing the primary fitter between models.
- **Evidence:** **[local]** `frontier/compare.py:evaluate` and `frontier/protocol.py:fit_model` clamp bounded LM to 100 iterations; D3-A uses `fit_training` directly. [Fitter benchmark](../SYMBFITRS_MUSE.md#fitting-benchmark) documents optimizer sensitivity. **[paper]** R4 supplies the reference model; R2 explains why selection on the same cells precludes independent validation. **[choice]** The iteration budget is an engineering choice, not a literature-derived optimum.
- **Revisit fitter choice:** We filed [11 `symbfitrs` issues](../SYMBFITRS_MUSE.md#requested-symbfitrs-improvements) on 2026-12-15. Reassess a released version once we can reproduce the reference equations and compare deterministic budgets, bounds and output checks.
- **2026-12-17 review:** [0.4.0 supports all P0 requests](../SYMBFITRS_MUSE.md#040-release-check). The asymmetric paper control differs at an exact antipode. Retain JAX pending evaluator checks and matched work accounting.
- **Benchmark outcome:** [Full exploration comparison](SOLVERS.md) with JAX evaluating both sets of fitted parameters: mean Rust minus JAX held-out MSE +0.001130, including +0.005559 for Manual 46. Rust is available for explicitly selected playground runs. Keep the JAX default; no acceptance margin for poorer scores was agreed.
- **Step sweep:** [Seven accepted-step caps](SOLVERS.md#accepted-step-sweep) from 5 to 200 reduced the gap to +0.000506 at 30 steps. None matched JAX on mean held-out MSE. Keep JAX as the reference.
- **Adaptive stopping:** [Native tolerance and plateau replay](SOLVERS.md#adaptive-stopping) reduced the mean gap to +0.000283 and +0.000186 respectively. The replay is retrospective; no claim of saved iterations or equivalence.
- **End of bounded optimization cycle:** [Patience and native evaluation](SOLVERS.md#bounded-follow-up-patience-and-native-evaluation) did not justify switching. Higher patience worsened average MSE; the Rust per-row guard was slower. Resume D5.
- **Priority correction:** Rust as default optimizer remains the goal. Reopen D3 at the level of [LM update policy](SOLVERS.md#matching-the-optimizer-policy). Keep the quality criterion and shared reference scorer.
- **Stop criteria:** A failed control, cohort or source mismatch, nonfinite result, or incomplete paired coverage blocks expansion. Repeat both controls and manual trial 46 under the identical protocol; a difference above `1e-5` in mean MSE for any of the three blocks expansion pending investigation. This numerical check is not a scientific effect-size threshold. Report any candidate failures rather than dropping them.

### DEC-G9 — Three exploration geometry comparisons — Accepted 2026-12-15

- **Decision:** The user requested all three [D4 analyses](PROTOCOL.md#d4-three-comparisons). Retain the D3 fits, refit the same models on all responses, and examine noiseless fitted populations for both. Do not select a new endpoint or promote an equation using this analysis.
- **Alternatives:** Positive-only fits alone confound response selection with model shape. All-response fits alone lose the link to D3. Noiseless PCA isolates model structure but cannot estimate how well models recover the recorded population under sampling noise.
- **Evidence:** **[local]** Of 3,387,062 responses on these cells, 1,808,214 are zero. D3 used none of those. **[paper]** R4 motivates the spectral window and R1 cautions against comparing selectivity measures with different definitions. **[choice]** Retain each cell's D3 scale in both fits to isolate the change of target. This scale depends on recorded responses including some held-out trials; the comparisons are descriptive.
- **Limits:** Missing common positive ranks preclude a full-window ranking. Rank or distance changes across repeat assignments or response targets count against robustness. An undefined angular subterm triggers individual review even if sampled predictions are finite. Report all fits and failures, with no post-hoc exclusions.

### DEC-G10 — Isolate paper-model shape features — 2026-12-16

- **Question:** Does the paper equation's partial-mask advantage depend on free exponents, unequal flanks or departure from antipodal peaks? **[paper]** R4, Fig. 3e and Supplementary Text 2.8–2.9 motivate the interventions. **[local]** [D4](D4.md) found lower error for Manual 46 but smaller spectral distance for the paper model.
- **Design:** On each target, hold the fitted parameters fixed after clipping. Cross exponent replacement (both 2), within-peak width averaging and zero offset in all eight combinations. Compare matched RMS using a common positive mask per seed as in G9. A feature's removal should increase distance consistently across seeds and targets if it helps the intact fit. Inspect combinations for interactions. Refitting instead would permit compensation; these interventions do not measure the best achievable error of a reduced family.
- **Diagnostics:** Check each peak's two limits at its own antipode; unequal widths can create a jump distinct from a peak cusp. Measure angular variance in Fourier modes ≥6 on 256 bin centres and concentration in the largest contributors. The cutoff is descriptive: five sine/cosine pairs span at most ten dimensions, not necessarily the first ten PCs. Fourier power is not a PCA rank or a fit objective.
- **Frozen probes:** [Three periodic alternatives](shape-probes.json) use Manual 39's first two harmonics and free baseline. Compare a continuous absolute-sine cusp with a smooth rounding (0.1 in sine units, fixed), then allow different cusp coefficients at opposite directions. Signs are free; a cusp need not be a maximum. No wrapped-angle branch or negative power is required. **[choice]** Fit all three on both targets with the G9 budget, compare against the original controls and Manual 46 on exactly the same cells and splits. Reuse their saved fits. Recompute the common mask for this six-model panel. Report paired MSE, shape and all three seeds; no selective dropping or full-window inference from partial coverage.
- **Falsification:** A cusp that does not reduce spectral distance relative to rounding, or loses predictive accuracy relative to Manual 46, fails to establish the proposed joint improvement. Neither a small distance nor a large Fourier tail establishes biological realism. These probes were designed after D4 on exposed cells.

### DEC-G11 — Refit paired periodic flanks — 2026-12-16

- **Question:** Does a shared flank parameter help when symmetric competitors can refit? **[local]** [G10](SHAPE.md) found that equalising fitted paper flanks degraded agreement without refitting, but this also removed wrap discontinuities. **[paper]** R4 motivates the two-peak, free-exponent and offset comparisons. The chord construction and constants are our own design choices.
- **Design:** Freeze the [six equations and three paired contrasts](CHORD.md) before fitting. Independent widths in every model; add one shared skew at each of three levels of flexibility. Refit both response targets with the G9 split and solver budget. Initial centres, amplitudes, baseline and widths come from the paper estimator on training trials only. This differs from the constant starts of the G10 grammar probes. Compare procedures, not global optima.
- **Alternatives:** Directly tying the paper flank widths conflates asymmetry with the wrap seam. Independent skew per peak costs another parameter and weakens the parsimony test. Keep exponents bounded and smooth the origin to avoid undefined gradients; this does not test an exact cusp.
- **Falsification:** For each pair require lower mean held-out MSE on both targets and smaller matched distance at every seed on both targets before describing a consistent benefit. Report all contrasts, positive-rank coverage and shape diagnostics. Without 39 common ranks results remain partial. Check whether the direction survives intersecting all six masks. No selection, exclusion or confirmatory claim.

### DEC-G12 — Return to infrastructure delivery — Accepted 2026-12-16

- **Scope:** Infrastructure is the branch deliverable. Retain G8–G11 and their outputs as exploratory case studies. Pause candidate expansion and the proposed hybrid. No change to scientific endpoints or cohort permissions.
- **Evidence:** **[local]** The [paired refits](CHORD.md) showed that a comparison can change with a single cell, and [G10](SHAPE.md) showed sensitivity to rank coverage. The legacy viewer still renders recorded scores and separate curve refits without the full planned provenance display.
- **Choice:** Prioritise [D5](VIEWER.md) over another refit round. Begin offline with source labels and missing-data cases. A live provider probe and a full-pool reconstruction are unnecessary for that work.
- **Acceptance:** A viewer change fails if it changes the legacy front, treats missing evidence as observed, or implies independent validation from historical confirmation. Revisit equation work only as a separately scoped study.

### DEC-G13 — One command surface for people and agents — Accepted 2026-12-16

- **Requirement:** Browser actions that inspect data or change a run must have an equivalent CLI operation. Keep local presentation preferences in the browser.
- **Choice:** Route the [playground actions](VIEWER.md#equation-playground) through shared Python functions. The CLI returns JSON; a thin HTTP adapter handles loopback transport. Both use the same workspace. Keep the existing read-only viewer and historical journal defaults.
- **Alternative:** A second browser-only fitter or storage layer could drift from manual runs. Shelling out from the UI would add quoting and process-management problems.
- **Acceptance:** Reuse a browser trial from the CLI on synthetic cells. Check matching results, distinct sequential IDs, a common replay snapshot and no writes on preview or invalid input. Compare chart JSON with the data embedded in the corresponding HTML.

## Proposed choices (not yet accepted)

### DEC-P1 — Pareto front vs weighted score; constant accounting — Proposed 2026-12-15
- **Proposal:** Keep the Pareto front (complexity vs raw MSE) as the primary shortlist/display; use any weighted/penalised score only as a sensitivity analysis with predeclared weights. Count numeric constants — including population-fixed constants tuned during exploration — in structural complexity, separately from free per-cell parameters, and list them explicitly.
- **Alternatives:** a single weighted score (MSE + λ·complexity) as sole ranking; counting free parameters only (constants free); counting each constant as a full parameter.
- **Rationale:** **[paper]** Deb et al.'s NSGA-II maintains a spread of non-dominated solutions without a preset trade-off weight on their test problems — support for feasibility, not proof for our search. **[local]** `../../src/edgar_study/frontier/complexity.py` defines complexity X.YYY (operators/constants counted, `params−1` joins free, π counts). **[choice]** a sole λ hides an arbitrary exchange rate; hidden constants would understate cost.
- **Disconfirming test / acceptance trigger:** on a frozen candidate pool, sweep plausible λ and ablate/free each fixed constant (refit per-cell). If the weighted winner is stable across λ, confirms better, and no constant is carrying hidden fit, accept weighted ranking; if a "free" constant gains more than a predeclared tolerance when freed, it must be counted/disclosed.

### DEC-P2 — Finite-window spectral comparison vs slope only — Proposed 2026-12-15
- **Proposal:** Compare fitted-population eigenspectra to data/baselines as curves over one common finite window (locally rcvPCA/PCA log-eigenvalues, `n = 11..49` in `../../src/edgar_study/geometry.py`); report the power-law slope α (and Gaussian M where relevant) as a secondary summary, never alone. The asymptotic prediction α = 2(p_min+1) is a theory check, not a measurement substitute.
- **Alternatives:** slope α only; inferring α from fitted p alone; changing the window per model.
- **Rationale:** **[paper]** Tilbury et al. report eigenvalues ∝ n^−α with α = 2(p_min+1) for cuspy peaks (data 4.26, AI model 4.34) vs exponential decay (M) for analytic Gaussians. **[local]** our 11–49 window is a finite measurement (`geometry.py`), so crossover/level information exists that a single slope discards. **[choice]** name the window exactly — cf. DEC-G3/Mazurek on readout definitions.
- **Disconfirming test / acceptance trigger:** compute fitted-population spectra for shortlist + double-Gaussian + EDGAR paper model under one protocol. If curve-distance and slope orderings agree across window sensitivities, slope summaries suffice (revise proposal); if they disagree, or analytic/cuspy synthetic curves match in slope but diverge as curves, slope-only is rejected.

### DEC-P3 — Stochastic search/scheduling policies — Proposed 2026-12-15
- **Proposal:** Use seeded stochastic policies for parent/branch/probe choice: record seed, candidate sets, effective probabilities, and draws; every eligible branch keeps nonzero probability; score-blind by default (temperature-guided only if the scheduler alone sees scores — the model never does).
- **Alternatives:** deterministic greedy-by-score next step; unrecorded randomness (sampling temperature with no seed/probability log); permanently uniform choices.
- **Rationale:** **[local]** `../KNOWLEDGE_FRONTIER.md` requires reconstructable scheduling, keeps shallow branches alive, and a negative result must not disqualify a branch. **[paper]** Cawley & Talbot imply greedy chasing of noisy finite-sample scores overfits the criterion. **[choice]** stochastic-but-logged exploration buys coverage with auditability.
- **Disconfirming test / acceptance trigger:** replay test (same seed/config reproduces draws exactly; changing fit rankings alone cannot change score-blind scheduling, prompts, or panels) plus a matched-budget run comparison. If replay/logging fails, or stochastic coverage/confirmation hit-rate does not beat deterministic greedy on a predeclared exploration metric, reject or redesign.

## References — papers (primary, auditable)

- **[R1] Mazurek, Kager & Van Hooser (2014).** Robust quantification of orientation selectivity and direction selectivity. *Frontiers in Neural Circuits* 8:92. DOI [10.3389/fncir.2014.00092](https://doi.org/10.3389/fncir.2014.00092); [PMC4123790](https://pmc.ncbi.nlm.nih.gov/articles/PMC4123790/).
- **[R2] Cawley & Talbot (2010).** On over-fitting in model selection and subsequent selection bias in performance evaluation. *JMLR* 11:2079–2107. [Publisher page/PDF](https://www.jmlr.org/papers/v11/cawley10a.html) (no DOI listed there).
- **[R3] Deb, Pratap, Agarwal & Meyarivan (2002).** A fast and elitist multiobjective genetic algorithm: NSGA-II. *IEEE Transactions on Evolutionary Computation* 6(2):182–197. DOI [10.1109/4235.996017](https://doi.org/10.1109/4235.996017).
- **[R4] Tilbury et al. (2025).** AI-discovered tuning laws explain neuronal population code geometry. *bioRxiv* v3. DOI [10.1101/2025.11.12.688086](https://doi.org/10.1101/2025.11.12.688086); local copy [../../papers/tilbury-et-al-2025-edgar-v3.pdf](../../papers/tilbury-et-al-2025-edgar-v3.pdf) (see [../../papers/README.md](../../papers/README.md)).

**Local evidence (not literature):** [../../AGENTS.md](../../AGENTS.md) · [../LEAKAGE.md](../LEAKAGE.md) · [../KNOWLEDGE_FRONTIER.md](../KNOWLEDGE_FRONTIER.md) · [../FITTING_BENCHMARK.md](../FITTING_BENCHMARK.md) · complexity in [../../src/edgar_study/frontier/complexity.py](../../src/edgar_study/frontier/complexity.py) · spectral window in [../../src/edgar_study/geometry.py](../../src/edgar_study/geometry.py).

## Template for a new decision

Copy this block, assign the next unused ID (never reuse), and date it:

- **DEC-__ — Title — Status:** Proposed | Accepted | Superseded | Rejected · **Date:** YYYY-MM-DD
- **Decision/proposal:** one checkable sentence (cohort, window, weights, and locked-use status if relevant).
- **Alternatives considered:** what was rejected/deferred, and why.
- **Rationale:** **[choice]** our inference, stated separately from evidence.
- **Evidence:** **[paper]** claims with DOI/link per citation above; **[local]** repo files/artifacts/commands with dates.
- **Disconfirming test / reversal trigger:** predeclared metric, tolerance, cohort/protocol, and the result that would reverse or supersede this entry.
- **Supersedes / superseded by:** DEC ids + dates, or —.

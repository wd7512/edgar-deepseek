# Discovery infrastructure

**Working branch:** `refactor/discovery-infrastructure` · **Baseline:** `71c9780` · **Updated:** 2026-12-17

**Primary goal: make discovery runs reproducible, comparable and inspectable.**
Preserve historical results, account for generation attempts, separate fitting
from evaluation and show where every displayed score came from. A better
equation is a possible scientific outcome, not a release requirement.

**Current priority: Rust as default optimizer.** The [solver policy prototype](SOLVERS.md#matching-the-optimizer-policy)
narrows the gap. Migration still requires equal or better predictive quality
and a supported release. JAX supplies reference evaluation during this work.

**D5 viewer and playground (DEC-G13).** The [shared CLI and
editor](VIEWER.md#equation-playground) now cover fitting, export and replay.
The recorded front has separate score sources and matched grid uncertainty. Next: mixed-run
provenance, accessibility, comparable scientific fronts and large-run checks.

The [D3 benchmark](D3-A.md), [D4 diagnostics](D4.md), [shape probes](SHAPE.md)
and [paired refits](CHORD.md) are retained as worked examples and regression
references. Further equation design, including the suggested hybrid, and
full-pool refits are paused. The current studies do not benchmark search policies.

| Living record | Update it when… |
| --- | --- |
| [Architecture and migration](ARCHITECTURE.md) | A boundary, persisted contract or compatibility promise changes |
| [Scientific protocol](PROTOCOL.md) | A study is designed, before looking at its outcomes |
| [Historical exposure inventory](EXPOSURE.md) | Evidence about access to a cohort changes |
| [Decision log](DECISIONS.md) | A choice is proposed, adopted, rejected or superseded |
| [Viewer design](VIEWER.md) | An analysis task, screen or acceptance check changes |

This is the current work plan for the frontier. The [earlier roadmap](../ROADMAP.md), [leakage audit](../LEAKAGE.md) and [knowledge frontier](../KNOWLEDGE_FRONTIER.md) document prior work. An old run command is not an approved study protocol.

## Delivery board

Move a row to done only with a commit or artifact and an acceptance result. Include the relevant decision ID in the change. Work down the dependencies; the viewer can start with synthetic records once the evaluation contract is agreed.

| ID | State | Deliverable | Evidence needed to close |
| --- | --- | --- | --- |
| D0 | Done | Baseline and living plans | `20b1f92`; local links and heading anchors in the six living documents checked at `c57630c`. [Register](DECISIONS.md) separates accepted decisions from proposals. |
| Q1 | Done | Restore the baseline quality checks | `fbb505f` moved grid generation into the tested package and retained the CLI. Eight grid tests passed and `uv run check` changed from exit 1 to 0. |
| D1 | Done | Exposure inventory, zero-cost Muse check and exploration-only stop | [Inventory](EXPOSURE.md) and `0331a5a`: offline tests reject unknown/paid prices and exercise resume. All 456 tests and five gates passed. Live API access remains unverified. |
| D1a | Implemented; live probe blocked | Enforce the one-request smoke budget across retries and repairs | `3d70566` ([DEC-G6](DECISIONS.md)): 155 focused tests passed. [§9 preflight](PROTOCOL.md#9-short-free-only-muse-api-smoke-proposed-not-run-under-this-audit): catalog omitted pricing; no generation. |
| D2 | Done | Versioned run, candidate and evaluation identities | `22138cc` [snapshot](legacy-167d0e0.sha256): 13 files verified. Replayed 79 manual and 68 Pareto rows as 294 labelled measurements. `f59ca70` retained 6,294 source locations. [New-run sidecar](ARCHITECTURE.md#new-exploration-runs-sidecar-contract-dec-g7) restored a missing suffix byte-for-byte; 635 tests passed. |
| D3 | Pilot complete | Reproducible benchmark refits | [D3-A results](D3-A.md): 22 models × 791 cells scored; all three repeats matched exactly. DEC-G8 passed. Full-pool expansion awaits a decision. |
| D3 fitter follow-up | Benchmark complete; Rust opt-in | Assess `symbfitrs` for canonical refits | [Adaptive stopping](SOLVERS.md#adaptive-stopping): native `ftol=0.0002` ran 3.56× faster with 0.010% higher mean held-out MSE. Retain JAX scoring and default fitting. |
| D4 | Three comparisons complete | Complexity, shape and population diagnostics | [Results](D4.md): Manual 46 had lowest MSE on both targets. The paper model was closest on partial spectral masks. Full-window coverage, empirical shape comparisons and independent validation remain open. |
| D4 shape follow-up | Eight interventions and three probes complete | Test periodic cusps and paper peak features | [Mechanisms and probes](SHAPE.md): equalising flanks worsened spectral agreement; the exponent effect depended on rank selection. Split-9 improved partial-mask geometry relative to Manual 46 at higher predictive error. |
| D4 periodic refits | Three pairs complete | Test shared asymmetry after refitting | [Paired refits](CHORD.md): skew-po9 was closest on partial masks. Its all-response MSE advantage over paper reversed when one cell was omitted. |
| D5 | Score lanes and paired intervals implemented | Comparable-front viewer | Browser and CLI synthetic fits matched. Headless Chrome selected P1 and displayed the paired interval in both themes. See [viewer phases and checks](VIEWER.md). |
| D6 | Blocked | Matched search pilot | Verify free API access, audit sampling probabilities, finish D5 and freeze arms, budgets and seeds. Report replicates including failures. |
| D7 | Blocked on new data | Independent validation | [Disposition recorded](EXPOSURE.md); secure a fresh recording and approve its protocol before scoring. |

## Baseline to reproduce

The [manual journal](../../experiments/manual-trials.jsonl) and [published Pareto rows](../../experiments/pareto-equations.jsonl) are tracked. Their [comparison notes](../../experiments/seeds/manual-front.md) report 20 pooled points using refit MSE. The latter file contains selected rows, not the entire search history. Recovering a different frontier under a new metric needs the discarded candidates too.

Local checkpoints inspected at baseline (not shipped in Git):

| Run | Scheduler seed | Roots | Completed batches | Confirmation |
| --- | ---: | --- | ---: | --- |
| `linear-100` | 0 | Single linear root, Gaussian hidden | 100/100 | Run |
| `linear-1000` | 1 | 19 inherited roots, Gaussian eligible | 797/1000 | Absent |
| `edgar-gaussian-1000` | 2 | Peaky seed, Gaussian eligible | 741/1000 | Absent |

Read `config.seed_ideas`, `config.spawn`, `episodes[].parents` and `confirmation` in each `wave.json`, not the directory name. All three enabled complexity scoring without rank or temperature guidance. These runs cannot isolate the effect of seeding. Manual trials used a different fitter. Preserve both recorded and refitted scores.

## Working agreement

- The architect owns interfaces, scientific review, integration, checks and publication. Assign bounded implementation slices to Muse Ember 1.1 Free agents with an output contract and disjoint files. Integrate one change per commit on this branch.
- For behaviour changes, record a failing output-based test first. Use offline fixtures, `uv run pytest`, `uv run gate` and `uv run check`. Follow [repository rules](../../AGENTS.md), including the frozen upstream boundary.
- Update the board and decision history alongside implementation. Keep raw runs local; publish a compact manifest and reproducible summary. Record failed probes and deviations as well as successes.
- Stop for a decision before changing the primary endpoint, spending a holdout, accepting a breaking format change or expanding a pilot into a campaign. Only verified free models are eligible.

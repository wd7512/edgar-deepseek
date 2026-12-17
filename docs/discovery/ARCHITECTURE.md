# Refactoring the discovery pipeline

[Delivery board](README.md) · [Scientific protocol](PROTOCOL.md) · [Decision log](DECISIONS.md)

## Implementation checkpoint — 2026-12-17

- **Runner:** exploration-only termination, price checks and durable request
  accounting are implemented. The live smoke remains blocked by missing pricing.
- **Evidence:** historical replay and new exploration sidecars are implemented.
  The proposed record schema below is broader than the current guarantees.
  In particular, a source location does not identify an independent fit.
- **Evaluation:** `frontier/refit.py` produces fit summaries; `all_trials.py`
  supplies the alternate response target. `curve_audit.py`, `geometry_run.py`
  and the report modules consume saved fits. The D3/D4 panels are separate
  artifacts, not automatically linked evaluations in every legacy wave.
- **Solvers:** `rust_expr` translates the controls and canonical proposals;
  `rust_solver` runs one deterministic job per cell and start. `solver_bench`
  feeds these fits into the same float32 scoring path as the JAX reference.
  The [paired report](SOLVERS.md) checks ordered cells and model identities.
  Explicit step budgets report actual accepted updates and stop counts;
  the comparison rejects competing time or evaluation limits in this mode.
  Optional plateau replay selects from each start's accepted iterates before
  float32 ranking. Its diagnostics separate selected steps from executed work.
- **Presentation:** `viewer_records` projects recorded, refit and historical
  confirmation results without changing the recorded ranking. See [D5](VIEWER.md).
  `pareto_grid` generates paired refit contrasts via `contrasts.paired_intervals`;
  the viewer checks interval metadata and consistency against both grid
  scores before projecting the result for CLI and browser clients.
- **Search:** the policy/orchestration split and validation of weighted
  sampling probabilities remain open. Request accounting does not establish
  that two search strategies received comparable opportunities.

## First slice: make a smoke run safe to interpret

At `71c9780`, [runner.py](../../src/edgar_study/frontier/runner.py) checks the Go model's price but treats a listed Muse model as eligible. It also progresses from the last exploration batch to confirmation even with `finalize=False`. The latter controls later selection/testing. A short run is therefore not automatically an exploration-only probe.

1. Characterise legacy behaviour on synthetic data. Test a missing model, missing or ambiguous price, positive input or output cost and verified zero cost. Reject unverified access before generation. The subagent's free model listing says nothing about a separate Muse API account.
2. Add an explicit exploration-only state to the persisted run policy. Make resume respect it. Test completed, interrupted and resumed runs with synthetic cohorts containing distinct sentinel values. Verify persisted cohort identities, results and terminal status; no confirmation metrics or downstream scores may appear.
3. Once both checks pass, delegate one bounded Muse Ember API probe on exploration data. Record the exact request budget including repairs/retries, dataset and prompt fingerprints, response status, fit outcomes and stopping reason. A smoke run tests the plumbing; it cannot rank search policies.

## Capped generation (D1a, DEC-G6)

The frontier run lock serialises writers. `--max-requests N` belongs to the run, not to
one conversation. Under the cap, `requests.jsonl` records reservations before transport;
the provider call log records outcomes afterward. A missing outcome can mean interruption.
Do not reconstruct the remaining budget from successful replies or `spend.jsonl`.
The latter tracks list-equivalent cost, not proof of a free route. Keep the reservation
ledger with the manifest and checkpoint on resume.

Using the last slot can still yield a successful fit. A **denied** generation ends the
run with `request_budget_exhausted` and a nonzero exit before any later cohort. Existing
uncapped runs retain their prior policy. New smoke runs require both the cap and
`--exploration-only`.

## Boundaries to extract incrementally

| Responsibility | Starting point in `src/edgar_study/` | Target contract |
| --- | --- | --- |
| Equation interpretation | `frontier/grammar.py`, `seed.py`, `paper_models.py` | Versioned evaluator identity, parameter roles, domain and constraints; display text cannot substitute for executed code |
| Search policy | `frontier/ideas.py`, `prompts.py`, `audit.py` | Eligible pool and prior history in; chosen route, actual probabilities and parent IDs out |
| Orchestration | `frontier/runner.py`, `agent.py`, `go_client.py` | Explicit state transitions, budget and checkpoints; isolate provider I/O from policy |
| Fitting | `frontier/protocol.py`, `fits.py`, `warm.py`, `compare.py` | Training inputs and declared fit budget produce parameters and diagnostics; scoring is separate |
| Evaluation | `frontier/complexity.py`, `geometry.py`, `scripts/pareto_grid.py` | Versioned measurements on identified predictions; no implicit selection of the best repeat |
| Presentation | `frontier/viewer.py`, `manual.py` | Read-only projections of immutable records; UI filters cannot relabel a score or change a run |

Keep the existing CLI and old wave reader as entry points. Introduce each boundary behind its caller, compare old and new output on the same fixtures, then retire duplicated logic. Avoid a simultaneous rewrite of the optimiser, search and viewer. No new dependency is required for this plan.

## Historical evidence and identities (D2)

Schema 1 uses SHA-256 over `edgar-deepseek.identity` followed by a NUL byte and
the UTF-8 JSON envelope `{kind, payload, schema_version}`. Object keys are sorted;
arrays retain order. Use compact separators, literal Unicode and finite numbers
([implementation](../../src/edgar_study/frontier/identity.py),
[reference vector](../../tests/unit/frontier/test_identity.py)). This schema versions
the evidence projection separately from the existing wave format.

An equation identity requires the exact expression, an explicit evaluator version
and ordered parameter names. A new start does not change that identity. A source
record can be located even when the evaluator is unknown. Keep the candidate ID
absent in that case. For example, the five matching texts between `linear-100`
and batch zero of `linear-1000` have identical published refit values. These rows
document two source locations each; they do not establish ten independent refits.

`frontier.journals.replay(path, source)` reads `manual` or `pareto` JSONL. The
file digest pins the snapshot. The source record ID covers the journal kind,
one-based line, locator, equation, ordered parameter names, initial values, complexity
and observations. Appending rows changes the file digest but preserves earlier IDs.
Each measurement has a separate evidence ID and label (`training`, `recorded` or
`refit`). Missing scientific provenance is explicit in `provenance`; reject unknown
schema versions before comparing records. Reproduce the tracked replay with
`uv run pytest tests/unit/frontier/test_journals.py`.

`frontier.wave_evidence.replay_wave(path)` reads version-4 checkpoints. An
observation ID identifies a JSON location **within a specific file digest**.
Resuming a run changes that digest; do not count both snapshots as separate
replicates. Batch zero denotes seed roots, and later batches retain candidate
positions, including failures. Read the saved wave status separately from the
candidate's status. An interrupted run can have no active probe between batches.
The unversioned manual wave is outside this reader; use the manual journal.

Offline replay of the [frozen snapshots](legacy-167d0e0.sha256), 2026-12-15:

| Run | State | Seed roots | Fitted proposals | Fit failures | Invalid | Duplicates | Total locations |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `linear-100` | Complete | 1 | 358 | 29 | 9 | 0 | 397 |
| `linear-1000` | Exploring | 19 | 2,668 | 279 | 157 | 36 | 3,159 |
| `edgar-gaussian-1000` | Exploring | 1 | 2,380 | 102 | 216 | 39 | 2,738 |

Each run yielded as many distinct observation IDs as locations. These counts exclude
the baseline. The published Pareto rows overlap this history; do not add the two pools.

## New exploration runs: sidecar contract (DEC-G7)

`manifest.json` links a run to `provenance.jsonl` by `provenance_run_id`. Create a
new ID for each execution, even with the same policy and seeds. The first line
binds the run to its source revision and input metadata. Following records identify
committed attempts and their evaluations. This is distinct from `requests.jsonl`:
a failed transport can spend a request without producing an equation.

The checkpoint determines which attempts are committed. Recover a missing suffix
only when the sidecar is an exact prefix of the expected records. Stop on a
conflict, partial line or missing linked file. Keep legacy runs without a link
as legacy; do not manufacture an execution identity during resume. Reconciliation
runs at resume and on exit. During a running search the ledger may lag the checkpoint;
an abrupt process kill can leave a suffix to recover. A partial JSON line requires
review rather than automatic truncation.

Synthetic scale check (2026-12-15): 1,000 batches × four identical fitted
`a*cos(theta)` proposals generated 8,000 attempt/evaluation rows. Reopening and
reconciling the same checkpoint appended zero rows. With a minimal fixture header
the file occupied 4,750,810 bytes; projection plus initial write took 0.42 s,
and reopen plus replay took 0.79 s on this checkout. These single-run timings
describe ledger overhead only.

## Playground command boundary (D5, DEC-G13)

`edgar frontier-playground` and the opt-in loopback editor translate user
actions into `frontier.playground.Workspace.execute`. They call Python
directly: the server never executes a user-supplied command. The launching
process owns the workspace, dataset and upstream paths. The browser sends
an expression and initial values or a trial number. The regular
`frontier-view` server does not accept writes.

`manual.submit` is also used by `frontier-manual`. The exploration fit
finishes before acquiring the journal lock. Under that lock the writer
checks the existing snapshot against the journal, assigns the next trial
number, appends the row and publishes `wave.json` by replacement. A snapshot
can lag an append interrupted before publication. Inspect history and
rebuild from the journal before retrying; another fit creates another row.
This is a manual trial journal, not a provider request log. It stores
successful trials and one example parameter vector, not every solver start.
Retain legacy rows without inferred protocol fields.

## Minimum persisted evidence (proposed)

| Record | Required information |
| --- | --- |
| Run | Schema version, code revision, dataset and partition hashes, provider/model, prompt version, root snapshot, policy, random streams, budgets, status and stop reason |
| Candidate | Exact expression and evaluator version, initial values, local/global parameter definitions, literal provenance, proposal and parent IDs |
| Attempt | Candidate and run IDs, eligible choices and probabilities, solver/version, starts, warm information, tolerances, seed, elapsed time, failure or result |
| Evaluation | Attempt ID, cohort, trial split, stage, metric definition/version, estimate, uncertainty method, sample counts, exclusions and artifact hashes |

Separate expression identity from proposal identity. A repeated expression with a new start is another attempt. Keep original text alongside any normalised form. Do not merge expressions solely because their printed forms match. For historical inputs preserve missing fields as unknown, never infer them from today's defaults.

## Compatibility and checks

- Preserve the historical best-per-text plot as a labelled legacy view. For a scientific comparison require compatible data, split, stage, fit policy and metric. A missing field makes equivalence unverified.
- Compare uninterrupted and resumed fixture runs by outcome and lineage. Validate route probabilities on a small enumerated pool: the current uniform `1 / comb(pool, count)` cannot represent a weighted combination draw.
- Replay a manual control, a repeated proposal, a failed fit, an inherited seed and a partially completed wave. Reject unsupported schema versions explicitly. Keep secrets and raw provider payloads out of exported records.
- Measure load time, peak memory, output size and front membership on a fixed snapshot before changing the viewer. Record numerical tolerances and intentional differences in the [decision log](DECISIONS.md).

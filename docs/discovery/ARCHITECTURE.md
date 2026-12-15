# Refactoring the discovery pipeline

[Delivery board](README.md) · [Scientific protocol](PROTOCOL.md) · [Decision log](DECISIONS.md)

## First slice: make a smoke run safe to interpret

At `71c9780`, [runner.py](../../src/edgar_study/frontier/runner.py) checks the Go model's price but treats a listed Muse model as eligible. It also progresses from the last exploration batch to confirmation even with `finalize=False`. The latter controls later selection/testing. A short run is therefore not automatically an exploration-only probe.

1. Characterise legacy behaviour on synthetic data. Test a missing model, missing or ambiguous price, positive input or output cost and verified zero cost. Reject unverified access before generation. The subagent's free model listing says nothing about a separate Muse API account.
2. Add an explicit exploration-only state to the persisted run policy. Make resume respect it. Test completed, interrupted and resumed runs with synthetic cohorts containing distinct sentinel values. Verify persisted cohort identities, results and terminal status; no confirmation metrics or downstream scores may appear.
3. Once both checks pass, delegate one bounded Muse Ember API probe on exploration data. Record the exact request budget including repairs/retries, dataset and prompt fingerprints, response status, fit outcomes and stopping reason. A smoke run tests the plumbing; it cannot rank search policies.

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

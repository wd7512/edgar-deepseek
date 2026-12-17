# Viewer: living UI refactor plan

> Status: D5 score lanes and paired grid uncertainty implemented. Keep the stdlib server and offline assets. Split record projection, rendering and interaction behind the existing CLI. Index: [README.md](README.md) · Code: [viewer.py](../../src/edgar_study/frontier/viewer.py), [complexity.py](../../src/edgar_study/frontier/complexity.py), [cli.py](../../src/edgar_study/cli.py). Update this file whenever ranking, layout, or a data field changes.

## Before changing the viewer

At `c57630c`, `viewer.py` and `test_viewer.py` were unchanged from
`71c9780`. All 33 existing viewer tests passed. With `_chart_wave()` and
`_chart_grid()` from `test_viewer.py`, the recorded front in order was
`b + a*cos(theta)` (2.8), then `b + a*exp(-0.5*(wrap(theta-m)/s)**2)` (2.5).
The default charts page was 24,487 UTF-8 bytes. Decoding the JSON pair
and calling `render_charts(*pair).encode()` took 0.163 ms per call
(median of five batches of 100 after warmup); a separate warm call peaked
at 125,068 bytes in `tracemalloc`. These are small-fixture observations,
not browser load times, large-run benchmarks or performance thresholds.

**Next slice:** add failing fixtures for conflicting recorded/refit scores,
missing confirmation and a manual refit-source row. Extract read-only
projection and add labels before changing layout. Preserve both front
members and their order. The existing tests do not establish the new
acceptance criteria or keyboard behaviour.

## Equation playground

Start `uv run edgar frontier-playground serve` in the repository root.
For each action below use `uv run edgar frontier-playground` followed
by the indicated arguments. Use the same `--output DIR` throughout.

The experimental `--solver rust` option applies to both `serve` and
`fit`. Use a separate `--output` for Rust trials. The server fixes the
solver at launch and includes it in displayed commands. See the
[comparison](SOLVERS.md) for the difference in budgets and scores.
The [step sweep](SOLVERS.md#accepted-step-sweep) uses `solver-bench`;
playground Rust trials still use the original dual limits.
`--ftol` and `--plateau` are also benchmark-only [experiments](SOLVERS.md#adaptive-stopping).

| Browser action | CLI arguments | Result |
| --- | --- | --- |
| Preview | `preview --equation 'a*cos(theta)' --initial '{"a":1}'` | Initial curve over 0–2π, parameter count and complexity; no dataset or journal write |
| Fit & save | `fit --equation 'a*cos(theta)' --initial '{"a":1}'` | One exploration trial, training and held-out MSE, protocol and example parameters |
| Read or export saved trials | `history` | JSON array in trial order; redirect stdout to export |
| Export one trial | `history --trial 1` | Saved JSON object, including any recorded protocol |
| Reuse a trial | `preview --trial 1` or `fit --trial 1` | Original initial values; fitting appends a new trial |
| Inspect a saved curve | `curve --probe 1-1` | Viewer curve for batch 1, candidate 1, with parameter-source label |
| Inspect charts or replay | `charts` or `charts --step 1` | Chart data at the current or specified batch, including available grid rows |

`GET /api/playground/trials` reads history. `POST /api/playground/preview`
and `POST /api/playground/trials` take JSON with `equation` and `initial`,
or `trial`. The editor sends `X-Playground: 1` and `Content-Type: application/json`.
Fits are synchronous; the server declines a second concurrent fit. Reload
history after a disconnected request before attempting another fit.

Expand **CLI equivalents** for commands using the current editor contents
and server paths. In `charts`, `records` follows the recorded front in
rank order. The browser score table shows grid refit minus recorded MSE.
Manual scores already come from refits. The table leaves that difference
blank for manual waves. Confirmation requires an exact shortlist match.
Missing evidence does not change rank.

On 2026-12-17 the synthetic browser submission and CLI repeat produced
identical scores and parameters with sequential IDs. Chart payloads matched
the HTML at two replay steps. A headless Chrome smoke check loaded an empty
workspace and rendered command equivalents and history status.

## 1. Ground truth today

- CLI: `edgar frontier-view --run <dir|wave.json> | --runs <…> [--charts charts.json] [--port 8765]` (`--run`/`--runs` mutually exclusive); `serve()` is a loopback-only `ThreadingHTTPServer`.
- Frontier `render()`: ≤12 ideas (`GRAPH_LIMIT`) = draggable SVG graph (`_graph`, click-vs-drag, `localStorage` layout) + inspector; >12 = browser (`_browser`): search, family filter, 24-card pages, pan/zoom overview map. Replay via `?step=`, play/½–4× speed; live pages poll a fragment (`since=<inode-mtime>`, 204 if unchanged) and preserve selection/expanded/scroll/search focus.
- Charts `render_charts()`/`_pareto_figure()`: Pareto scatter from `fitted_rows()` (best recorded MSE per equation text, complexity `X.YYY`), clamped axis with triangle markers above cap, double-Gaussian (diamond) and EDGAR paper model (star) references from `charts.json`; clicking a point or row selects it and sets Curve A in the A−B difference canvas.
- Neuron grid: `_matched_grid()` joins `charts.json` curves to the front **by equation text, never rank/refit**; bold MSE is the live/recorded score, `refit_mse` is shown only as “Curve refit …”. `scripts/pareto_grid.py` refits each front equation and writes curves+observed trials; `scripts/complexity_chart.py` is the offline PNG analogue.
- Tests: `tests/unit/frontier/test_viewer.py` asserts on rendered strings/`_pareto_figure`/`curve()` with `_chart_wave()`/`_chart_grid()` fixtures — no dataset, network, or browser needed. New checks follow that pattern.

## 2. Mock layout (target; stacks/reorders below 900px as today)

```text
┌ ←All runs  Frontier Charts  View-all            [theme] ┐
│ provenance: run · status · batch n/N · cohort/fitter · snapshot │
│ Frontier: [drag/click graph | map/cards+search+family] [inspector] │
│ Charts:   [Pareto scatter] [selected: Pk recorded/refit/confirmed] │
│           [A−B difference] [neuron rows] [text table alternative]   │
└ footer: source file · charts.json? · equation probe id · params ┘
```

## 3. Data contract — three lanes, never merged

| Lane | Source (existing) | Meaning | May drive |
|---|---|---|---|
| Recorded | `wave.episodes[].candidates[].metrics{mse,score,parameters,training_mse}` (+ seeds, `baseline_exploration`) | As-run fit; fitter/warm starts can differ per run | Today's Pareto, node cards, landing “Best MSE” — labelled “recorded” |
| Refit | `charts.json rows[].mse` → `_matched_grid().refit_mse` | Separate refit (exploration cohort) that produced the curves | Curve display + Δ only; must **not** silently re-rank the front |
| Confirmation | `wave.confirmation[]{outcome,metrics}`, `wave.claims{}` | Recorded outcome, not evidence of cohort freshness. Join the node to the exact frozen shortlist equation before displaying. | Badge/outcome panel only; absent = “No confirmation record” |

- Show all three side-by-side per selected equation (`recorded 2.5000 · refit 2.7700 · confirmed —`), each `—` when its source is missing; no lane is inferred from another. Selection/locked results (`wave.selection`/`wave.locked`) are never rendered as “confirmed”.
- A separate scientific view recomputes dominance over all compatible evaluations in a named candidate pool. Show coverage (evaluated/eligible), exclusions and the active metric in the heading, summary and URL. Refitting only the old front yields a shortlist comparison, not a reconstructed full front.
- Journal source IDs locate evidence only. For example, manual trials 24 and 54 have identical equation text but different refit measurements. Show both in historical detail. Neither text equality nor a distinct source ID establishes that two observations came from independent fits.
- Combined **View all** keeps `_combined_wave()` semantics (run-prefixed nodes, dedupe by equation text) and names the contributing runs; a point found in several runs shows every run slug, not just the winner.

## 4. Uncertainty and provenance

New grids carry `rows[].vs_double_gaussian` for matched candidate refits.
The selected point and **Front scores and sources** table show grid MSE
minus the double Gaussian **grid** MSE, with a descriptive 95% interval.
Negative favors the candidate. This comparison is independent of the
recorded scatter baseline. CLI `charts` exposes the same structured
`records[].vs_double_gaussian` and `refit_delta`. Missing, inconsistent,
manual-source and unmatched-budget comparisons display `—`. Old grids
need regeneration to provide intervals. The selection and table were
checked on a synthetic grid in light and dark headless Chrome.

- No CI exists in legacy `wave.json`. Label `Δrefit−recorded` as a protocol diagnostic. Show reference differences only for matched evaluations. Historical drift is not a tie threshold. For new estimates show interval method and resampling unit; missing inputs render `—`.
- Provenance strip/footer (from fields already loaded): run slug/`run_label`, `status`, step/planned batches, `wave.config{fitter,starts,split}` when present, snapshot id, `charts.json` present/absent, per-equation probe id (`batch-index`, seed refits = batch 0), parameter set (`_parameter_set`), and curve-parameter provenance from `curve()` (`example` vs `mean` vs `initial · illustrative`).
- Stale-grid honesty: a curve whose equation is off the current front shows “No saved curves · regenerate charts.json” (today's behaviour); a refit older than the wave is flagged by comparing snapshot ids when both are supplied, never by silently dropping the row.

## 5. Interaction and accessibility (preserve, then complete)

- Preserve: click toggles inspector (drag threshold 4px), `Enter`/`Space` activates SVG nodes/vertices/Pareto dots, `Escape` closes and refocuses the node, `aria-live` range/formula/caption, visible `:focus-visible`, MathML `aria-label` = equation source, light/dark (`?theme` + `localStorage`), baseline checkboxes hide references and disable diff options, Clear resets selection.
- Complete: skip-link to main content; every colour-coded state also has text/shape (Pareto rank `P1…`, root ring, triangle-above-cap — already partly there); a visually-hidden/full text table of the scatter and diff values (canvas/SVG are not the only path); keyboard route search→card→inspector→Pareto button without a pointer; respect `prefers-reduced-motion` for animated emphasis (play remains user-initiated and pausable); verify both themes meet contrast for muted text, grid lines, and reference colours.
- Live refresh must not steal focus or collapse open equations; replay step clamps to `[0,total]`; zoom (1–8×)/pan keeps the viewport centre (existing `data-zoom` behaviour).

## 6. Phased implementation (no behaviour change until its phase says so)

1. Labels + provenance strip only (recorded/refit/confirmed-triple in inspector and charts; footer). Ranking untouched.
2. Uncertainty strip: `Δ` values and available intervals in the selected-point panel and table; `—` fallbacks fixture-tested.
3. Confirmation panel from `wave.confirmation`/`claims` (outcome + metrics); no claims shown for manual/combined waves lacking the field.
4. Accessibility completion: skip-link, scatter/diff text table, reduced-motion, theme contrast fixes.
5. Scientific view (§3 guards): MSE vs complexity, spectrum discrepancy vs complexity and MSE vs spectrum discrepancy. Label metric versions and show missing geometry counts.

## 7. Acceptance checks (`uv run pytest tests/unit/frontier/test_viewer.py`)

- Fixture wave with all three lanes renders three distinct, labelled values; deleting `confirmation` yields “No confirmation record”, deleting `charts` yields “Neuron grid not built yet”, deleting curves yields “No saved curves” — and the legacy Pareto order is unchanged in all three cases.
- Existing invariants still pass: grid scores follow the live equation not refit/order, front points join by equation identity, shared `observed` payload appears once, clamped-axis triangles, ranks `P1/P2` shared across ideas, replay shows batch-best only in replay, landing links/View-all and ←All runs on every page.
- Combined wave with the same equation in two runs shows both slugs and one deduped point per lane; manual wave (where refit was promoted into `metrics.mse`) is labelled recorded=refit-source, not double-counted as an independent refit.
- Accessibility strings/behaviour: skip-link, table alternative, `aria-live` regions, `tabindex`/`role` on interactive SVG, focus/Escape handlers present in both themes; keyboard-only walkthrough (search → card → inspector → Pareto rank → Charts point) reaches the same selected equation.
- Manual smoke (no dataset): `uv run edgar frontier-view --run <fixture-run>` and `--runs … --charts …` on loopback; check frontier, charts, View all, replay scrub, live wait page (`{}` → “Waiting for the first batch”), and light/dark toggle.

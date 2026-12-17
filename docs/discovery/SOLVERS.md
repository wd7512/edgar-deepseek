# Deterministic Rust solver comparison

**Rust is faster, but held-out quality fell slightly.** Keep JAX as the
reference and default. Use `frontier-playground --solver rust --output
results/runs/playground-rust` for exploratory fits in a separate workspace.
The optimizer runs in Rust. Trial splitting, canonical model evaluation,
the response guard and scoring still use JAX.

## Matching the optimizer policy

Rust as default optimizer is the goal. The following **isolated test builds**
use EDGAR `b73b802`, the same 22 models, 791 exploration cells, 174,020
starts and JAX selection, guard and scoring. They are not published 0.4.0.
Dual limits mean 200 accepted steps and 201 evaluations, counting the initial
evaluation; JAX allows 200 attempts. The 30-step runs omit the evaluation cap.

| Optimizer | Held-out MSE | Δ vs JAX | Models better | Seconds |
| --- | ---: | ---: | ---: | ---: |
| JAX | 2.932816 | — | — | 113.21 |
| Released Rust, dual limits | 2.933946 | +0.001130 | 5 | 42.69 |
| Direction cap only, dual limits | 2.934239 | +0.001423 | 8 | 53.93 |
| Combined policy, dual limits | 2.932859 | +0.000043 | 14 | 34.80 |
| Combined, 30 steps, ftol 0.0001 | 2.933070 | +0.000254 | 10 | 29.95 |
| Combined, 30 steps, ftol 0.0002 | 2.932932 | +0.000116 | 9 | 30.35 |

Changing only JAX's cap to `jnp.clip(step, -limit, limit)` increased mean
held-out MSE by 0.000445. Conversely, preserving the step direction in
Rust alone hurt too. On Manual 46 the two caps changed 7,790/7,910 first
moves by more than 1e-5 in at least one coordinate under the JAX solve.
Only the direction-preserving move reduced training SSE on 1,346 starts;
only coordinate clipping did so on 15. First-step success is insufficient.

The combined build also replaces running maximum Jacobian column norms
with current norms and the JAX diagonal floor, starts damping at 0.001,
doubles it on capped acceptance, divides by three on full acceptance and
quadruples on rejection. It tests actual relative improvement even on
capped steps. Rust retains its factorization, float64 arithmetic, gradient
and step tests, and can stall immediately at the damping ceiling.
These changes were tested together; individual contributions remain open.

The dual-limit paired 95% interval was [−0.000073, +0.000170]. Median
absolute per-fit held-out drift was 0.00000024; the 99th percentile was
0.00707. Both controls and Manual 46 still lost on average. On Manual 46
cell 328 all starts passed the guard. JAX chose zero-based start 5 (training
MSE 5.4168); Rust reached the same rounded loss there but chose start 3
(5.2887 vs JAX's 5.4460), increasing held-out MSE by 0.44985. The winning
index differed on 43/791 cells for Manual 46 and 41/791 for the paper
control. Both sets of winners reproduced their saved parameters exactly.
Next trace the first divergent accepted or rejected trial, comparing
precision, Jacobians and linear solves separately. Never use held-out error
to pick starts. Single-pass times are indicative; other local work overlapped.

### Reproduction

In a disposable copy of the `symbfitrs` 0.4.0 sdist, apply
[the experimental diff](symbfitrs-policy.diff) with `git apply --unidiff-zero`
from the unpacked root (only the hunk at original line 161 for direction
alone). Combined `src/solvers/core.rs` SHA-256:
`b378d7165280f156dc5ed3b0f6127dbdb82a6c536c90d04e9838cb5014c5db09`.
This research patch overrides solver options globally; isolate it from
production. From EDGAR, set `SRC`, `WHEELS`, `UNPACKED` and `OUT` to
the source and fresh absolute directories, then:

```sh
uv build --wheel "$SRC" --out-dir "$WHEELS"
uv run python -m zipfile -e "$WHEELS"/*.whl "$UNPACKED"
PYTHONPATH="$UNPACKED" uv run edgar solver-bench --solver rust --output "$OUT"
uv run edgar solver-report --jax results/discovery/jax-d3-1de56ff/summary.json --rust "$OUT/summary.json"
```

For the shorter runs append `--max-steps 30 --ftol 0.0001` or `0.0002`
to the benchmark. Local `results/discovery/prototype-{directional,policy,policy-30-0.0001,policy-30-0.0002}-b73b802`
directories include `prototype.json` with wheel hash; retain it beside
the summary because the package version alone cannot distinguish builds.

## Bounded follow-up: patience and native evaluation

With the replay threshold fixed at 0.003 and the ceiling at 30, require
consecutive qualifying three-step windows, resetting after a larger gain.
`--patience 2` and `--patience 3` at `c08df87` used the same starts,
cells and ranking as the original one-check run. Artifacts:
`results/discovery/rust-patience-{2,3}-c08df87`.

| Checks | Mean selected step | Earlier selections | Held-out MSE | Δ vs JAX [paired 95% interval] | Models beating JAX |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 12.93 | 67,443 | 2.933003 | +0.000186 [−0.000463, +0.000908] | 13 |
| 2 | 13.46 | 56,523 | 2.933127 | +0.000311 [−0.000295, +0.001001] | 10 |
| 3 | 13.84 | 47,717 | 2.933190 | +0.000374 [−0.000218, +0.001050] | 9 |

Both extra settings retained phase 5.697 and held-out MSE 4.688461 for
Manual 14 on cell 18820. More patience did not resolve the poor local fit.
All three executed 15.75 steps per start on average.

We separately checked the 17,402 saved winners in each of two summaries.
Using the pinned recording, `split_trials` and each row's float32 parameters
in verified signature order, compare `Model.rescore` on held-out trials
against `benchmark._cell_mse` and `validate_output_bounds` against
`fitting.within_band` on the same JAX 7,200-angle grid and training bands.
The JAX scores reproduced the stored arrays exactly. Each Rust API ran
once per cell and model; JAX ran batched per model. Times are single local
passes, Rust-fit summary first, so compilation and caching differ.

| Saved fits | Max absolute MSE drift, Rust f32 / f64 | Guard mismatches | Scoring seconds JAX / Rust | Guard seconds JAX / Rust |
| --- | ---: | ---: | ---: | ---: |
| `rust-ftol-2e-4-b2d575a` | 0.00000212 / 0.000228 | 0 | 1.30 / 1.15 | 0.93 / 6.05 |
| `jax-d3-1de56ff` | 0.00000261 / 0.007070 | 0 | 0.15 / 1.15 | 0.91 / 6.10 |

Rust `rescore` returns both losses; its float32 expression still uses
float64 accumulation. The float64 path exceeded 1e-5 on 16 rows. Agreement
on already selected winners does not test rejection or ranking of losing
starts. A batched guard and all-start parity check would be needed before
replacing the scorer. Close this cycle with JAX as default; no nonzero
quality-loss margin was approved.

## Adaptive stopping

At `b2d575a`, six runs reused the full 22-model, 791-cell benchmark and
the same JAX reference (2.932816 held-out MSE, 113.21 s). Each Rust run
had a 30 accepted-step ceiling, no evaluation limit and no deadline.
Each produced 17,402 winners without guard fallback and one failed start.
The original 30-step run already allowed convergence at `ftol=1e-4`.

**Native** changes `ftol` during fitting and can stop before step 10.
**Replay** retains `ftol=1e-4` and records the accepted iterates. For each
successful start, select the first step k ≥ 10 at which the loss reduction
since k−3 is at most the threshold times training loss at k−3. Otherwise
use the final iterate, including when the solver stopped before 10. Rank
the resulting starts using the original training guard and SSE. Neither
rule sees held-out trials. The table reports executed / selected steps
per start. Replay times include **all** work, not hypothetical savings.

| Rule | Threshold | Steps | Train MSE | Held-out MSE | Δ vs JAX [95% interval] | Lower MSE models | Seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Native | 0.0002 | 14.86 / 14.86 | 2.892148 | 2.933100 | +0.000283 [−0.000096, +0.000680] | 8 | 31.78 |
| Native | 0.0005 | 13.37 / 13.37 | 2.893326 | 2.933242 | +0.000426 [−0.000183, +0.001128] | 10 | 27.10 |
| Native | 0.001 | 12.07 / 12.07 | 2.894953 | 2.933423 | +0.000607 [−0.000310, +0.001612] | 11 | 26.60 |
| Replay | 0.0003 | 15.75 / 15.61 | 2.891956 | 2.933309 | +0.000493 [+0.000123, +0.000882] | 6 | 35.97 |
| Replay | 0.001 | 15.75 / 14.54 | 2.892651 | 2.933146 | +0.000329 [−0.000155, +0.000889] | 11 | 34.71 |
| Replay | 0.003 | 15.75 / 12.93 | 2.894196 | 2.933003 | +0.000186 [−0.000463, +0.000908] | 13 | 32.51 |

The closest native result ran 3.56× faster than JAX. Replay at 0.003
selected earlier iterates for 67,443 of 174,020 starts and improved both
controls and Manual 46. All three replays had exactly the original
30-step run's accepted-step totals for every model. The paired intervals
are descriptive, using the bootstrap below; comparing these rules on the
same exposed cells cannot establish equivalence.

**Failure case:** for replay at 0.003, dropping cell 18820 reduces the
average gap from +0.000186 to +0.000018. Keep it in the primary result.
Manual 14 on this cell selected phase 5.697 instead of 8.812 radians
under native 30-step fitting, nearly half a cycle away. Training MSE rose
from 1.663 to 4.468 and held-out MSE from 1.781 to 4.688. A small recent
improvement can coexist with a poor fit. A future test could require
persistent slow progress before stopping, without exceptions for specific
cells or equations. No tested rule beat the JAX mean.

To reproduce, add `--max-steps 30` and exactly one of `--ftol VALUE`
or `--plateau VALUE` to the Rust command in [Replay](#replay). Run each
in a fresh directory. Local runs: `rust-ftol-{2e-4,5e-4,1e-3}-b2d575a`
and `rust-plateau-{3e-4,1e-3,3e-3}-b2d575a` under `results/discovery/`.

## Accepted-step sweep

At `dd54ae0` we ran seven separate Rust processes sequentially on the
same 22 models and 791 cells. Each used `max_steps` per start, no deadline
and **no evaluation cap**. Rejected trials did not spend steps. Early
convergence remained enabled (`ftol=1e-4`). This differs from the original
dual-limit comparison below, even at 200 steps. All runs used the same
JAX scoring, starts and guard. Timings compare against the saved first-pass
JAX run (`jax-d3-1de56ff`), not simultaneous or repeated measurements.

| Cap | Mean steps | Converged / 174,020 | Train MSE | Held-out MSE | Models beating JAX | Seconds | Speedup |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| JAX | — | — | 2.891138 | 2.932816 | — | 113.21 | 1× |
| 5 | 4.83 | 24,987 | 2.938829 | 2.964804 | 3 | 18.72 | 6.05× |
| 10 | 8.57 | 71,443 | 2.902708 | 2.936431 | 8 | 23.04 | 4.91× |
| 20 | 13.04 | 117,744 | 2.894241 | 2.933460 | 9 | 32.43 | 3.49× |
| 30 | 15.75 | 135,778 | 2.891923 | 2.933322 | 6 | 33.07 | 3.42× |
| 50 | 18.84 | 157,650 | 2.890115 | 2.933632 | 6 | 38.79 | 2.92× |
| 100 | 20.87 | 170,653 | 2.888911 | 2.933822 | 5 | 42.72 | 2.65× |
| 200 | 21.94 | 173,005 | 2.888291 | 2.933960 | 5 | 44.06 | 2.57× |

**No cap matched the JAX mean.** At 30 steps the mean paired difference
was +0.000506 (+0.017%; descriptive 95% interval +0.000136 to +0.000895).
At 20 it was +0.000644 (−0.000049 to +0.001381). Training error kept
falling beyond 30 steps while held-out error rose. Each cap produced
17,402 winners without guard fallback, one failed start and one or two
stalls. No start stopped on time or evaluation count.

Manual 46 had its lowest Rust MSE at 20 steps: 2.822395 vs 2.822595 JAX,
3.16 vs 14.22 seconds. Its paired interval (−0.002857 to +0.002559)
includes zero. At this cap the paper control improved by 0.000737 and
the double Gaussian worsened by 0.000503. The same exposed cells were
used to compare all seven budgets. Neither the point estimate for Manual
46 nor an interval crossing zero establishes superiority or equivalence.

Replay after producing the JAX summary in [Replay](#replay). Use a new
directory for each cap; the original names were `rust-steps-{cap}-dd54ae0`.

```sh
for cap in 5 10 20 30 50 100 200; do
  out="results/discovery/rust-steps-$cap"
  uv run edgar solver-bench --solver rust --max-steps "$cap" --output "$out" || exit 1
  uv run edgar solver-report --jax results/discovery/jax-run/summary.json --rust "$out/summary.json" || exit 1
done
```

## Original dual-limit comparison

On the [D3-A](D3-A.md) positive-response target, the equally weighted mean
held-out MSE across 22 models increased from **2.932816 to 2.933946**
(+0.039%). Rust improved five models and worsened 17. Manual 46 ranked
first with either optimizer, but its MSE increased from 2.822595 to
2.828154 (+0.20%). Rust reduced training MSE on 19 models, including
Manual 46. Lower training error did not yield better predictions here.
For Manual 46, Rust lowered training error in 647 cells. In 331 of those
cells held-out error increased. Together the 647 cells accounted for
+0.005041 of the +0.005559 overall difference. This suggests testing
earlier stopping before spending more iterations on optimization.

Each row pairs the same 791 cells, Rust minus JAX. Negative favours Rust.
The last row averages the 22 differences within each cell before resampling.
Intervals are percentile estimates over 10,000 shared cell bootstrap draws
(`default_rng(0)`), descriptive and unadjusted for multiple comparisons.
Dropping any one cell left the average difference positive (+0.000929 to
+0.001225). The shortlist and cells were already exposed; these are
development results, not independent validation.

| Model | Δ held-out MSE | 95% interval |
| --- | ---: | ---: |
| double_gaussian | +0.000515 | [-0.001903, +0.003367] |
| paper_equation | -0.000392 | [-0.003858, +0.003158] |
| manual-8 | +0.000007 | [-0.000006, +0.000020] |
| manual-12 | -0.000652 | [-0.001597, -0.000113] |
| manual-61 | +0.000017 | [-0.000012, +0.000050] |
| manual-14 | -0.000138 | [-0.000350, +0.000037] |
| manual-60 | +0.000060 | [-0.000019, +0.000152] |
| manual-70 | -0.000090 | [-0.000238, +0.000028] |
| manual-56 | +0.000390 | [-0.004198, +0.006192] |
| manual-19 | +0.002503 | [+0.000039, +0.007307] |
| manual-55 | +0.000065 | [-0.000004, +0.000138] |
| manual-23 | +0.000604 | [-0.000812, +0.002644] |
| manual-75 | +0.002546 | [-0.000492, +0.006307] |
| manual-24 | +0.001800 | [-0.000460, +0.004255] |
| manual-76 | -0.000969 | [-0.002990, +0.000969] |
| manual-32 | +0.000448 | [-0.001618, +0.002486] |
| manual-79 | +0.001005 | [-0.001131, +0.003172] |
| pareto-65 | +0.000866 | [-0.001217, +0.003039] |
| manual-36 | +0.003566 | [+0.001004, +0.006460] |
| manual-39 | +0.002879 | [+0.000186, +0.005914] |
| manual-47 | +0.004268 | [+0.001117, +0.007743] |
| manual-46 | +0.005559 | [+0.002648, +0.009052] |
| Mean | +0.001130 | [+0.000372, +0.001956] |

## Protocol and timing

Both paths use native training-only estimates plus nine identical seeded
jitters. They rank fitted rows by float32 training SSE, prefer fits inside
the training response band on 7,200 angles, and score the winner on held-out
trials. Rust runs one job per start without a deadline or extra boxes.
The control expressions include their clips. The [antipode ambiguity](../SYMBFITRS_MUSE.md#040-release-check)
can affect Rust optimization; the common JAX scorer fixes the evaluation
convention for both. Matching the numeric step cap (0.25 relative) and
loss tolerance (1e-4) does not make the solvers identical. JAX limits
iterations to 200; Rust limits accepted steps to 200 and evaluations to
201, and also checks predicted improvement for `ftol`.

Of 174,020 Rust starts, one paper fit failed factorisation. Another 11
rows failed the float32 training checks. All 17,402 model–cell pairs had
an eligible winner; none needed the out-of-band fallback. Rust reported
4,608,740 evaluations. The earlier 64-cell probe with library tolerances
is excluded from the paired comparison; it motivated aligning `ftol`.

Across all 22 models and 791 cells, the first pass took **113.21 s JAX
vs 42.69 s Rust (2.65×)**. Rust was faster for every model. The JAX
rerun reproduced the saved D3-A parameters and per-cell held-out errors
exactly for all 22 models.

On the first 64 cells, the two controls and Manual 46 took **11.18 s JAX
vs 2.72 s Rust** on the first pass (4.1×), and **5.36 vs 0.80 s** on the
second (6.7×). Both solvers repeated their per-cell MSEs exactly. Timings
sum per-model wall times including fitting, guard and scoring, excluding
recording preparation, shared spec setup and checkpoint writes. These are
local measurements, not isolated solver kernel timings.

## Replay

With the pinned recording and [verified snapshot](PROTOCOL.md#reproducing-d3-a),
use fresh output directories. Run sequentially for timing.

```sh
uv run edgar solver-bench --solver rust --output results/discovery/rust-run
uv run edgar solver-bench --solver jax --output results/discovery/jax-run
uv run edgar solver-report --jax results/discovery/jax-run/summary.json --rust results/discovery/rust-run/summary.json
```

For the timing subset add `--cells 64 --repeats 2 --models double_gaussian
paper_equation manual-46` to each benchmark. The JSON report reads summaries
without loading the recording. Local artifacts under `results/discovery/`:
`rust-timing-fc0f973`, `jax-timing-fc0f973`, `rust-d3-fc0f973`, `jax-d3-1de56ff` and the
original `d3-a-5c7b04b` reference.

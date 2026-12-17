# Deterministic Rust solver comparison

**Rust is faster, but held-out quality fell slightly.** Keep JAX as the
reference and default. Use `frontier-playground --solver rust --output
results/runs/playground-rust` for exploratory fits in a separate workspace.
The optimizer runs in Rust. Trial splitting, canonical model evaluation,
the response guard and scoring still use JAX.

## Quality on the frozen shortlist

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

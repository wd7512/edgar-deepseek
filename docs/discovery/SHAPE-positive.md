# Periodic probes: positive responses

[Study design and interpretation](SHAPE.md)

## Fits and curve shape

- Cells: 791 (count only; cell-level data are not shown). Models are listed in summary order; no ranking is applied.
- Held-out and training MSEs are unpenalized means. Δ is model − control, paired by cell; 95% CIs are percentile intervals from 10,000 cell-bootstrap draws (seed 0). Negative Δ favours the model.
- `–` denotes None/unavailable; model errors are shown where they occur.

| model | params | training MSE | held-out MSE | Δ vs double_gaussian (95% CI) | Δ vs paper_equation (95% CI) |
| --- | ---: | ---: | ---: | --- | --- |
| double_gaussian | 5 | 2.806155 | 2.854305 | – | +0.013132 [+0.006562, +0.019842] |
| paper_equation | 11 | 2.721920 | 2.841174 | -0.013132 [-0.019842, -0.006562] | – |
| manual-46 | 10 | 2.742666 | 2.822595 | -0.031710 [-0.038681, -0.025255] | -0.018579 [-0.023685, -0.013722] |
| cusp-8 | 8 | 2.754821 | 2.831670 | -0.022636 [-0.029135, -0.016653] | -0.009504 [-0.014156, -0.004958] |
| round-8 | 8 | 2.759573 | 2.830234 | -0.024072 [-0.029042, -0.019332] | -0.010940 [-0.015633, -0.006279] |
| split-9 | 9 | 2.746746 | 2.836841 | -0.017465 [-0.023579, -0.011511] | -0.004333 [-0.008857, +0.000263] |

| model | median width (°) | median abs. asymmetry | tied peaks | undefined widths | median peak−opposite | median H1 | median H2 | flags |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| double_gaussian | 34.157 | 0.000692 | 10 | 0 | 2.983513 | 0.661000 | 0.879694 | nonfinite 0 · flat 0 · band 0 · max jump 0.743201 · max endpoint Δ 4.52995e-06 · powers n/a |
| paper_equation | 28.782 | 0.220165 | 122 | 0 | 3.580340 | 0.602779 | 0.815596 | nonfinite 0 · flat 0 · band 0 · max jump 1.61349 · max endpoint Δ 0.0593739 · powers n/a |
| manual-46 | 31.841 | 0.140253 | 20 | 0 | 3.166247 | 0.587162 | 0.805908 | nonfinite 0 · flat 0 · band 0 · max jump 0.122709 · max endpoint Δ 2.63453e-05 · powers checked 0 · neg 0 · zero 0 · frac 0 · unsup 0 |
| cusp-8 | 29.945 | 0.166630 | 23 | 0 | 3.257481 | 0.600912 | 0.833557 | nonfinite 0 · flat 0 · band 0 · max jump 0.357793 · max endpoint Δ 9.29832e-06 · powers checked 0 · neg 0 · zero 0 · frac 0 · unsup 0 |
| round-8 | 31.436 | 0.129144 | 22 | 0 | 3.190556 | 0.603706 | 0.846900 | nonfinite 0 · flat 0 · band 0 · max jump 0.182706 · max endpoint Δ 4.57764e-05 · powers checked 0 · neg 0 · zero 0 · frac 0 · unsup 0 |
| split-9 | 30.258 | 0.136781 | 16 | 0 | 3.279841 | 0.598069 | 0.818602 | nonfinite 0 · flat 0 · band 0 · max jump 0.347942 · max endpoint Δ 1.21593e-05 · powers checked 0 · neg 0 · zero 0 · frac 0 · unsup 0 |

Power counts are affected cells for checked `abs(cos/sin(theta-phase))**exponent` subterms only: negative/zero exponents mark that subterm undefined at a trigonometric zero, fractional exponents mark a cusp there, and unsupported exponents are neither a parameter nor a signed literal. They are not whole-equation safety verdicts; `powers n/a` means no power audit was supplied.

## Population geometry (ranks 11–49)

- Spectra use eigenvalues[10:49] (ranks 11–49), trace-normalised on the common retained ranks; RMS is the root-mean-square natural-log difference.
- Comparisons with omitted ranks do not meet the full-window minimum coverage of 1, so they are not full-window claims.

| model / spectrum | matched α | matched M | matched positive ranks | noiseless α | noiseless M | noiseless positive ranks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| data (recorded) | 2.613 | 18.404 | 39 | – | – | – |
| double_gaussian | 4.136 | 14.080 | 36 | 5.308 | 12.326 | 39 |
| paper_equation | 3.088 | 16.619 | 39 | 3.087 | 16.752 | 39 |
| manual-46 | 3.606 | 14.793 | 37 | 4.255 | 13.833 | 39 |
| cusp-8 | 3.489 | 15.392 | 37 | 3.784 | 15.060 | 39 |
| round-8 | 3.771 | 14.770 | 37 | 4.304 | 13.923 | 39 |
| split-9 | 3.378 | 15.662 | 37 | 3.674 | 15.258 | 39 |

| model | matched RMS vs recorded — seed 0 | matched RMS vs recorded — seed 1 | matched RMS vs recorded — seed 2 |
| --- | ---: | ---: | ---: |
| double_gaussian | 1.153042 | 0.968341 | 1.451794 |
| paper_equation | 0.236951 | 0.251101 | 0.291049 |
| manual-46 | 0.606243 | 0.594879 | 0.706997 |
| cusp-8 | 0.538924 | 0.575620 | 0.686608 |
| round-8 | 0.698001 | 0.706165 | 0.872264 |
| split-9 | 0.453729 | 0.484904 | 0.584462 |

- seed 0: retained 36/39; omitted ranks: 36, 47, 48 — partial diagnostic only; not a full-window claim
- seed 1: retained 34/39; omitted ranks: 35, 36, 47, 48, 49 — partial diagnostic only; not a full-window claim
- seed 2: retained 37/39; omitted ranks: 47, 48 — partial diagnostic only; not a full-window claim

| model | noiseless RMS vs double_gaussian | noiseless RMS vs paper_equation |
| --- | ---: | ---: |
| double_gaussian | – | 1.504632 |
| paper_equation | 1.504632 | – |
| manual-46 | 0.800136 | 0.749387 |
| cusp-8 | 1.054199 | 0.477529 |
| round-8 | 0.718804 | 0.801299 |
| split-9 | 1.131475 | 0.390641 |

- noiseless vs double_gaussian (seed 0): retained 39/39; omitted ranks: none
- noiseless vs paper_equation (seed 0): retained 39/39; omitted ranks: none

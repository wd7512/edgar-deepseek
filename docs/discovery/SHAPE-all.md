# Periodic probes: all responses

[Study design and interpretation](SHAPE.md)

## Fits and curve shape

- Cells: 791 (count only; cell-level data are not shown). Models are listed in summary order; no ranking is applied.
- Held-out and training MSEs are unpenalized means. Δ is model − control, paired by cell; 95% CIs are percentile intervals from 10,000 cell-bootstrap draws (seed 0). Negative Δ favours the model.
- `–` denotes None/unavailable; model errors are shown where they occur.

| model | params | training MSE | held-out MSE | Δ vs double_gaussian (95% CI) | Δ vs paper_equation (95% CI) |
| --- | ---: | ---: | ---: | --- | --- |
| double_gaussian | 5 | 1.453788 | 1.558395 | – | +0.010588 [+0.002991, +0.015976] |
| paper_equation | 11 | 1.413454 | 1.547808 | -0.010588 [-0.015976, -0.002991] | – |
| manual-46 | 10 | 1.420709 | 1.538424 | -0.019972 [-0.022869, -0.017231] | -0.009384 [-0.016440, -0.005083] |
| cusp-8 | 8 | 1.424796 | 1.544353 | -0.014042 [-0.016759, -0.011514] | -0.003454 [-0.010505, +0.000770] |
| round-8 | 8 | 1.428435 | 1.542084 | -0.016311 [-0.019019, -0.013770] | -0.005724 [-0.012859, -0.001322] |
| split-9 | 9 | 1.420937 | 1.542551 | -0.015844 [-0.018795, -0.013038] | -0.005257 [-0.012170, -0.001090] |

| model | median width (°) | median abs. asymmetry | tied peaks | undefined widths | median peak−opposite | median H1 | median H2 | flags |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| double_gaussian | 32.994 | 0.000727 | 12 | 0 | 3.018665 | 0.697334 | 0.887275 | nonfinite 0 · flat 0 · band 0 · max jump 0.0858121 · max endpoint Δ 5.48363e-06 · powers n/a |
| paper_equation | 29.562 | 0.203740 | 133 | 0 | 3.410849 | 0.634557 | 0.836168 | nonfinite 0 · flat 0 · band 0 · max jump 7.52 · max endpoint Δ 0.017622 · powers n/a |
| manual-46 | 31.487 | 0.135575 | 21 | 0 | 3.201630 | 0.632847 | 0.825141 | nonfinite 0 · flat 0 · band 0 · max jump 0.0737877 · max endpoint Δ 1.88351e-05 · powers checked 0 · neg 0 · zero 0 · frac 0 · unsup 0 |
| cusp-8 | 29.978 | 0.166783 | 22 | 0 | 3.359072 | 0.652618 | 0.852932 | nonfinite 0 · flat 0 · band 0 · max jump 0.586184 · max endpoint Δ 1.21593e-05 · powers checked 0 · neg 0 · zero 0 · frac 0 · unsup 0 |
| round-8 | 30.896 | 0.123786 | 13 | 0 | 3.208899 | 0.646598 | 0.858730 | nonfinite 0 · flat 0 · band 0 · max jump 0.197507 · max endpoint Δ 2.40803e-05 · powers checked 0 · neg 0 · zero 0 · frac 0 · unsup 0 |
| split-9 | 29.405 | 0.156206 | 18 | 0 | 3.297033 | 0.637727 | 0.839238 | nonfinite 0 · flat 0 · band 0 · max jump 0.520531 · max endpoint Δ 5.84126e-06 · powers checked 0 · neg 0 · zero 0 · frac 0 · unsup 0 |

Power counts are affected cells for checked `abs(cos/sin(theta-phase))**exponent` subterms only: negative/zero exponents mark that subterm undefined at a trigonometric zero, fractional exponents mark a cusp there, and unsupported exponents are neither a parameter nor a signed literal. They are not whole-equation safety verdicts; `powers n/a` means no power audit was supplied.

## Population geometry (ranks 11–49)

- Spectra use eigenvalues[10:49] (ranks 11–49), trace-normalised on the common retained ranks; RMS is the root-mean-square natural-log difference.
- Comparisons with omitted ranks do not meet the full-window minimum coverage of 1, so they are not full-window claims.

| model / spectrum | matched α | matched M | matched positive ranks | noiseless α | noiseless M | noiseless positive ranks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| data (recorded) | 2.613 | 18.404 | 39 | – | – | – |
| double_gaussian | 3.929 | 14.404 | 34 | 6.335 | 11.277 | 39 |
| paper_equation | 3.319 | 15.835 | 38 | 3.433 | 15.796 | 39 |
| manual-46 | 4.275 | 13.253 | 37 | 4.727 | 13.150 | 39 |
| cusp-8 | 3.578 | 15.213 | 37 | 3.966 | 14.725 | 39 |
| round-8 | 4.193 | 13.812 | 36 | 4.925 | 12.988 | 39 |
| split-9 | 3.517 | 15.314 | 37 | 3.874 | 14.879 | 39 |

| model | matched RMS vs recorded — seed 0 | matched RMS vs recorded — seed 1 | matched RMS vs recorded — seed 2 |
| --- | ---: | ---: | ---: |
| double_gaussian | 0.924972 | 1.170011 | 1.395010 |
| paper_equation | 0.295608 | 0.378761 | 0.413255 |
| manual-46 | 0.595115 | 0.722542 | 0.924637 |
| cusp-8 | 0.493319 | 0.626102 | 0.712603 |
| round-8 | 0.737660 | 0.913836 | 1.122000 |
| split-9 | 0.446761 | 0.568908 | 0.650209 |

- seed 0: retained 34/39; omitted ranks: 35, 36, 47, 48, 49 — partial diagnostic only; not a full-window claim
- seed 1: retained 34/39; omitted ranks: 35, 36, 47, 48, 49 — partial diagnostic only; not a full-window claim
- seed 2: retained 35/39; omitted ranks: 35, 36, 47, 48 — partial diagnostic only; not a full-window claim

| model | noiseless RMS vs double_gaussian | noiseless RMS vs paper_equation |
| --- | ---: | ---: |
| double_gaussian | – | 1.985960 |
| paper_equation | 1.985960 | – |
| manual-46 | 1.166206 | 0.846166 |
| cusp-8 | 1.621310 | 0.393416 |
| round-8 | 0.993978 | 1.005523 |
| split-9 | 1.688979 | 0.319518 |

- noiseless vs double_gaussian (seed 0): retained 39/39; omitted ranks: none
- noiseless vs paper_equation (seed 0): retained 39/39; omitted ranks: none

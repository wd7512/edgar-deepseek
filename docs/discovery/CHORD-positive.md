# Paired flank refits: positive responses

[Design and interpretation](CHORD.md)

## Flank contrasts

- Cells: 791; complete finite held-out cell_mse for all 10 panel models.
- ΔMSE is first − second paired by cell; the 95% CI is a percentile bootstrap over cells (10,000 draws, seed 0, in chunks of 1,000). Negative favours the first model. Cell wins are cells with first < second, with ties shown when any occur.
- Δ matched RMS is first − second RMS log spectral distance per seed (negative favours the first model), ranks 11–49 via `spectra.compare_spectra` on a common mask over the recording and all panel models with a matched recording in that seed. Spectral wins are available seeds with Δ RMS < 0.

| pair (first − second) | Δ held MSE (95% CI) | cell wins | Δ matched RMS (seed 0) | Δ matched RMS (seed 1) | Δ matched RMS (seed 2) | spectral wins |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| skew-7 vs chord-6 | -0.004839 [-0.010925, +0.001652] | 451/791 | -0.294453 | -0.276270 | -0.379233 | 3/3 |
| skew-p8 vs chord-p7 | -0.006830 [-0.011409, -0.002162] | 442/791 | -0.094728 | -0.096157 | -0.130927 | 3/3 |
| skew-po9 vs chord-po8 | -0.000792 [-0.007697, +0.007357] | 423/791 | -0.039948 | -0.033543 | -0.070398 | 3/3 |
| skew-p8 vs skew-7 | -0.001497 [-0.009036, +0.005447] | 413/791 | -0.131603 | -0.154496 | -0.168343 | 3/3 |
| skew-po9 vs skew-p8 | -0.000451 [-0.007059, +0.007677] | 439/791 | -0.037279 | -0.049978 | -0.056934 | 3/3 |
| chord-6 vs manual-46 | +0.031745 [+0.025212, +0.038762] | 255/791 | +0.071604 | +0.121633 | +0.174552 | 0/3 |
| skew-7 vs manual-46 | +0.026905 [+0.019933, +0.034580] | 280/791 | -0.222849 | -0.154637 | -0.204681 | 3/3 |
| chord-p7 vs manual-46 | +0.032238 [+0.026054, +0.038607] | 275/791 | -0.259725 | -0.212976 | -0.242097 | 3/3 |
| skew-p8 vs manual-46 | +0.025408 [+0.019951, +0.031179] | 293/791 | -0.354452 | -0.309133 | -0.373023 | 3/3 |
| chord-po8 vs manual-46 | +0.025749 [+0.019965, +0.031754] | 301/791 | -0.351782 | -0.325569 | -0.359559 | 3/3 |
| skew-po9 vs manual-46 | +0.024957 [+0.017655, +0.033680] | 324/791 | -0.391731 | -0.359112 | -0.429957 | 3/3 |

- seed 0 matched spectra: retained 36/39; omitted ranks: 36, 47, 48; partial warning: not a full-window comparison over ranks 11–49 and all panel models
- seed 1 matched spectra: retained 34/39; omitted ranks: 35, 36, 47, 48, 49; partial warning: not a full-window comparison over ranks 11–49 and all panel models
- seed 2 matched spectra: retained 37/39; omitted ranks: 47, 48; partial warning: not a full-window comparison over ranks 11–49 and all panel models


## Fits and curve shape

- Cells: 791 (count only; cell-level data are not shown). Models are listed in summary order; no ranking is applied.
- Held-out and training MSEs are unpenalized means. Δ is model − control, paired by cell; 95% CIs are percentile intervals from 10,000 cell-bootstrap draws (seed 0). Negative Δ favours the model.
- `–` denotes None/unavailable; model errors are shown where they occur.

| model | params | training MSE | held-out MSE | Δ vs double_gaussian (95% CI) | Δ vs paper_equation (95% CI) |
| --- | ---: | ---: | ---: | --- | --- |
| double_gaussian | 5 | 2.806155 | 2.854305 | – | +0.013132 [+0.006562, +0.019842] |
| paper_equation | 11 | 2.721920 | 2.841174 | -0.013132 [-0.019842, -0.006562] | – |
| manual-46 | 10 | 2.742666 | 2.822595 | -0.031710 [-0.038681, -0.025255] | -0.018579 [-0.023685, -0.013722] |
| split-9 | 9 | 2.746746 | 2.836841 | -0.017465 [-0.023579, -0.011511] | -0.004333 [-0.008857, +0.000263] |
| chord-6 | 6 | 2.796906 | 2.854339 | +0.000034 [-0.003200, +0.003472] | +0.013166 [+0.006625, +0.019903] |
| skew-7 | 7 | 2.769139 | 2.849500 | -0.004805 [-0.011142, +0.002078] | +0.008326 [+0.001209, +0.015818] |
| chord-p7 | 7 | 2.765024 | 2.854833 | +0.000528 [-0.005733, +0.006763] | +0.013659 [+0.008202, +0.019264] |
| skew-p8 | 8 | 2.742025 | 2.848003 | -0.006302 [-0.013363, +0.000486] | +0.006829 [+0.002466, +0.011438] |
| chord-po8 | 8 | 2.742128 | 2.848345 | -0.005961 [-0.013399, +0.001473] | +0.007170 [+0.001921, +0.012546] |
| skew-po9 | 9 | 2.724320 | 2.847552 | -0.006753 [-0.016025, +0.003407] | +0.006378 [-0.000217, +0.014553] |

| model | median width (°) | median abs. asymmetry | tied peaks | undefined widths | median peak−opposite | median H1 | median H2 | flags |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| double_gaussian | 34.157 | 0.000692 | 10 | 0 | 2.983513 | 0.661000 | 0.879694 | nonfinite 0 · flat 0 · band 0 · max jump 0.743201 · max endpoint Δ 4.52995e-06 · powers n/a |
| paper_equation | 28.782 | 0.220165 | 122 | 0 | 3.580340 | 0.602779 | 0.815596 | nonfinite 0 · flat 0 · band 0 · max jump 1.61349 · max endpoint Δ 0.0593739 · powers n/a |
| manual-46 | 31.841 | 0.140253 | 20 | 0 | 3.166247 | 0.587162 | 0.805908 | nonfinite 0 · flat 0 · band 0 · max jump 0.122709 · max endpoint Δ 2.63453e-05 · powers checked 0 · neg 0 · zero 0 · frac 0 · unsup 0 |
| split-9 | 30.258 | 0.136781 | 16 | 0 | 3.279841 | 0.598069 | 0.818602 | nonfinite 0 · flat 0 · band 0 · max jump 0.347942 · max endpoint Δ 1.21593e-05 · powers checked 0 · neg 0 · zero 0 · frac 0 · unsup 0 |
| chord-6 | 33.544 | 0.000686 | 6 | 0 | 2.946632 | 0.622017 | 0.847896 | nonfinite 0 · flat 0 · band 0 · max jump 0.751415 · max endpoint Δ 8.10623e-06 · powers checked 0 · neg 0 · zero 0 · frac 0 · unsup 0 |
| skew-7 | 32.294 | 0.180817 | 5 | 0 | 3.118141 | 0.606938 | 0.843502 | nonfinite 0 · flat 0 · band 0 · max jump 1.36398 · max endpoint Δ 2.71797e-05 · powers checked 0 · neg 0 · zero 0 · frac 0 · unsup 0 |
| chord-p7 | 31.331 | 0.001460 | 246 | 0 | 3.165175 | 0.631080 | 0.831659 | nonfinite 0 · flat 0 · band 0 · max jump 1.55405 · max endpoint Δ 1.90735e-05 · powers checked 0 · neg 0 · zero 0 · frac 0 · unsup 0 |
| skew-p8 | 30.121 | 0.154233 | 161 | 0 | 3.365963 | 0.603294 | 0.805815 | nonfinite 0 · flat 0 · band 0 · max jump 1.61167 · max endpoint Δ 1.81198e-05 · powers checked 0 · neg 0 · zero 0 · frac 0 · unsup 0 |
| chord-po8 | 30.011 | 0.002471 | 201 | 0 | 3.481416 | 0.610285 | 0.823584 | nonfinite 0 · flat 0 · band 0 · max jump 1.38021 · max endpoint Δ 5.05447e-05 · powers checked 0 · neg 0 · zero 0 · frac 0 · unsup 0 |
| skew-po9 | 28.809 | 0.152483 | 140 | 0 | 3.633558 | 0.579969 | 0.801449 | nonfinite 0 · flat 0 · band 0 · max jump 1.59562 · max endpoint Δ 2.52724e-05 · powers checked 0 · neg 0 · zero 0 · frac 0 · unsup 0 |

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
| split-9 | 3.378 | 15.662 | 37 | 3.674 | 15.258 | 39 |
| chord-6 | 3.663 | 15.233 | 37 | 4.044 | 14.579 | 39 |
| skew-7 | 3.632 | 15.099 | 39 | 3.247 | 16.338 | 39 |
| chord-p7 | 3.450 | 15.632 | 39 | 3.355 | 16.091 | 39 |
| skew-p8 | 3.117 | 16.576 | 39 | 3.110 | 16.670 | 39 |
| chord-po8 | 3.213 | 16.285 | 39 | 3.021 | 17.049 | 39 |
| skew-po9 | 3.043 | 16.759 | 39 | 2.944 | 17.177 | 39 |

| model | matched RMS vs recorded — seed 0 | matched RMS vs recorded — seed 1 | matched RMS vs recorded — seed 2 |
| --- | ---: | ---: | ---: |
| double_gaussian | 1.153042 | 0.968341 | 1.451794 |
| paper_equation | 0.236951 | 0.251101 | 0.291049 |
| manual-46 | 0.606243 | 0.594879 | 0.706997 |
| split-9 | 0.453729 | 0.484904 | 0.584462 |
| chord-6 | 0.677847 | 0.716513 | 0.881549 |
| skew-7 | 0.383394 | 0.440242 | 0.502316 |
| chord-p7 | 0.346518 | 0.381903 | 0.464900 |
| skew-p8 | 0.251791 | 0.285746 | 0.333973 |
| chord-po8 | 0.254461 | 0.269310 | 0.347438 |
| skew-po9 | 0.214512 | 0.235768 | 0.277040 |

- seed 0: retained 36/39; omitted ranks: 36, 47, 48 — partial diagnostic only; not a full-window claim
- seed 1: retained 34/39; omitted ranks: 35, 36, 47, 48, 49 — partial diagnostic only; not a full-window claim
- seed 2: retained 37/39; omitted ranks: 47, 48 — partial diagnostic only; not a full-window claim

| model | noiseless RMS vs double_gaussian | noiseless RMS vs paper_equation |
| --- | ---: | ---: |
| double_gaussian | – | 1.504632 |
| paper_equation | 1.504632 | – |
| manual-46 | 0.800136 | 0.749387 |
| split-9 | 1.131475 | 0.390641 |
| chord-6 | 0.891033 | 0.670283 |
| skew-7 | 1.388257 | 0.138283 |
| chord-p7 | 1.323886 | 0.205826 |
| skew-p8 | 1.485319 | 0.058718 |
| chord-po8 | 1.531545 | 0.068028 |
| skew-po9 | 1.586582 | 0.101714 |

- noiseless vs double_gaussian (seed 0): retained 39/39; omitted ranks: none
- noiseless vs paper_equation (seed 0): retained 39/39; omitted ranks: none

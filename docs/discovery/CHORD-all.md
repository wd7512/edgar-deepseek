# Paired flank refits: all responses

[Design and interpretation](CHORD.md)

## Flank contrasts

- Cells: 791; complete finite held-out cell_mse for all 10 panel models.
- ΔMSE is first − second paired by cell; the 95% CI is a percentile bootstrap over cells (10,000 draws, seed 0, in chunks of 1,000). Negative favours the first model. Cell wins are cells with first < second, with ties shown when any occur.
- Δ matched RMS is first − second RMS log spectral distance per seed (negative favours the first model), ranks 11–49 via `spectra.compare_spectra` on a common mask over the recording and all panel models with a matched recording in that seed. Spectral wins are available seeds with Δ RMS < 0.

| pair (first − second) | Δ held MSE (95% CI) | cell wins | Δ matched RMS (seed 0) | Δ matched RMS (seed 1) | Δ matched RMS (seed 2) | spectral wins |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| skew-7 vs chord-6 | -0.005722 [-0.007529, -0.003872] | 499/791 | -0.304267 | -0.392098 | -0.398276 | 3/3 |
| skew-p8 vs chord-p7 | -0.008100 [-0.012178, -0.004954] | 506/791 | -0.109998 | -0.138414 | -0.146959 | 3/3 |
| skew-po9 vs chord-po8 | -0.004905 [-0.009154, -0.001726] | 455/791 | -0.079830 | -0.099584 | -0.122348 | 3/3 |
| skew-p8 vs skew-7 | -0.002886 [-0.006100, -0.000201] | 433/791 | -0.199699 | -0.235362 | -0.239614 | 3/3 |
| skew-po9 vs skew-p8 | -0.004476 [-0.006429, -0.002663] | 493/791 | -0.030494 | -0.039978 | -0.051981 | 3/3 |
| chord-6 vs manual-46 | +0.020829 [+0.017213, +0.025293] | 201/791 | +0.230265 | +0.323323 | +0.174079 | 0/3 |
| skew-7 vs manual-46 | +0.015107 [+0.011973, +0.019418] | 231/791 | -0.074002 | -0.068776 | -0.224198 | 3/3 |
| chord-p7 vs manual-46 | +0.020321 [+0.016346, +0.025678] | 217/791 | -0.163702 | -0.165724 | -0.316852 | 3/3 |
| skew-p8 vs manual-46 | +0.012221 [+0.009808, +0.014830] | 267/791 | -0.273701 | -0.304137 | -0.463811 | 3/3 |
| chord-po8 vs manual-46 | +0.012650 [+0.009075, +0.017887] | 296/791 | -0.224366 | -0.244531 | -0.393444 | 3/3 |
| skew-po9 vs manual-46 | +0.007745 [+0.005676, +0.010011] | 333/791 | -0.304195 | -0.344115 | -0.515792 | 3/3 |

- seed 0 matched spectra: retained 34/39; omitted ranks: 35, 36, 47, 48, 49; partial warning: not a full-window comparison over ranks 11–49 and all panel models
- seed 1 matched spectra: retained 34/39; omitted ranks: 35, 36, 47, 48, 49; partial warning: not a full-window comparison over ranks 11–49 and all panel models
- seed 2 matched spectra: retained 35/39; omitted ranks: 35, 36, 47, 48; partial warning: not a full-window comparison over ranks 11–49 and all panel models


## Fits and curve shape

- Cells: 791 (count only; cell-level data are not shown). Models are listed in summary order; no ranking is applied.
- Held-out and training MSEs are unpenalized means. Δ is model − control, paired by cell; 95% CIs are percentile intervals from 10,000 cell-bootstrap draws (seed 0). Negative Δ favours the model.
- `–` denotes None/unavailable; model errors are shown where they occur.

| model | params | training MSE | held-out MSE | Δ vs double_gaussian (95% CI) | Δ vs paper_equation (95% CI) |
| --- | ---: | ---: | ---: | --- | --- |
| double_gaussian | 5 | 1.453788 | 1.558395 | – | +0.010588 [+0.002991, +0.015976] |
| paper_equation | 11 | 1.413454 | 1.547808 | -0.010588 [-0.015976, -0.002991] | – |
| manual-46 | 10 | 1.420709 | 1.538424 | -0.019972 [-0.022869, -0.017231] | -0.009384 [-0.016440, -0.005083] |
| split-9 | 9 | 1.420937 | 1.542551 | -0.015844 [-0.018795, -0.013038] | -0.005257 [-0.012170, -0.001090] |
| chord-6 | 6 | 1.449562 | 1.559252 | +0.000857 [-0.001466, +0.004770] | +0.011445 [+0.007150, +0.015247] |
| skew-7 | 7 | 1.435479 | 1.553531 | -0.004864 [-0.008082, -0.000499] | +0.005723 [+0.001848, +0.008913] |
| chord-p7 | 7 | 1.435924 | 1.558745 | +0.000350 [-0.003114, +0.005578] | +0.010937 [+0.007549, +0.014135] |
| skew-p8 | 8 | 1.423921 | 1.550645 | -0.007751 [-0.010701, -0.004705] | +0.002837 [-0.003018, +0.006696] |
| chord-po8 | 8 | 1.424201 | 1.551074 | -0.007321 [-0.011534, -0.001706] | +0.003266 [+0.000307, +0.005928] |
| skew-po9 | 9 | 1.415271 | 1.546169 | -0.012226 [-0.015538, -0.008912] | -0.001639 [-0.007522, +0.001952] |

| model | median width (°) | median abs. asymmetry | tied peaks | undefined widths | median peak−opposite | median H1 | median H2 | flags |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| double_gaussian | 32.994 | 0.000727 | 12 | 0 | 3.018665 | 0.697334 | 0.887275 | nonfinite 0 · flat 0 · band 0 · max jump 0.0858121 · max endpoint Δ 5.48363e-06 · powers n/a |
| paper_equation | 29.562 | 0.203740 | 133 | 0 | 3.410849 | 0.634557 | 0.836168 | nonfinite 0 · flat 0 · band 0 · max jump 7.52 · max endpoint Δ 0.017622 · powers n/a |
| manual-46 | 31.487 | 0.135575 | 21 | 0 | 3.201630 | 0.632847 | 0.825141 | nonfinite 0 · flat 0 · band 0 · max jump 0.0737877 · max endpoint Δ 1.88351e-05 · powers checked 0 · neg 0 · zero 0 · frac 0 · unsup 0 |
| split-9 | 29.405 | 0.156206 | 18 | 0 | 3.297033 | 0.637727 | 0.839238 | nonfinite 0 · flat 0 · band 0 · max jump 0.520531 · max endpoint Δ 5.84126e-06 · powers checked 0 · neg 0 · zero 0 · frac 0 · unsup 0 |
| chord-6 | 32.538 | 0.000723 | 5 | 0 | 3.064667 | 0.666318 | 0.862007 | nonfinite 0 · flat 0 · band 0 · max jump 1.14523 · max endpoint Δ 1.19209e-05 · powers checked 0 · neg 0 · zero 0 · frac 0 · unsup 0 |
| skew-7 | 31.692 | 0.168623 | 6 | 0 | 3.165823 | 0.649767 | 0.856307 | nonfinite 0 · flat 0 · band 0 · max jump 1.19815 · max endpoint Δ 9.77516e-06 · powers checked 0 · neg 0 · zero 0 · frac 0 · unsup 0 |
| chord-p7 | 31.953 | 0.001248 | 251 | 0 | 3.159148 | 0.659612 | 0.857596 | nonfinite 0 · flat 0 · band 0 · max jump 1.91081 · max endpoint Δ 1.51396e-05 · powers checked 0 · neg 0 · zero 0 · frac 0 · unsup 0 |
| skew-p8 | 30.415 | 0.140938 | 152 | 0 | 3.264550 | 0.642992 | 0.834355 | nonfinite 0 · flat 0 · band 0 · max jump 1.17722 · max endpoint Δ 1.21593e-05 · powers checked 0 · neg 0 · zero 0 · frac 0 · unsup 0 |
| chord-po8 | 31.330 | 0.001639 | 191 | 0 | 3.300716 | 0.644903 | 0.844846 | nonfinite 0 · flat 0 · band 0 · max jump 1.90953 · max endpoint Δ 7.15256e-06 · powers checked 0 · neg 0 · zero 0 · frac 0 · unsup 0 |
| skew-po9 | 29.672 | 0.141853 | 151 | 0 | 3.484109 | 0.632070 | 0.830346 | nonfinite 0 · flat 0 · band 0 · max jump 1.15821 · max endpoint Δ 1.3113e-05 · powers checked 0 · neg 0 · zero 0 · frac 0 · unsup 0 |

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
| split-9 | 3.517 | 15.314 | 37 | 3.874 | 14.879 | 39 |
| chord-6 | 4.026 | 14.309 | 35 | 4.840 | 13.207 | 39 |
| skew-7 | 3.593 | 15.233 | 37 | 4.090 | 14.406 | 39 |
| chord-p7 | 3.386 | 15.815 | 37 | 3.630 | 15.437 | 39 |
| skew-p8 | 3.623 | 15.095 | 39 | 3.499 | 15.713 | 39 |
| chord-po8 | 3.301 | 15.995 | 37 | 3.567 | 15.545 | 39 |
| skew-po9 | 3.547 | 15.283 | 39 | 3.426 | 15.893 | 39 |

| model | matched RMS vs recorded — seed 0 | matched RMS vs recorded — seed 1 | matched RMS vs recorded — seed 2 |
| --- | ---: | ---: | ---: |
| double_gaussian | 0.924972 | 1.170011 | 1.395010 |
| paper_equation | 0.295608 | 0.378761 | 0.413255 |
| manual-46 | 0.595115 | 0.722542 | 0.924637 |
| split-9 | 0.446761 | 0.568908 | 0.650209 |
| chord-6 | 0.825380 | 1.045865 | 1.098716 |
| skew-7 | 0.521113 | 0.653767 | 0.700439 |
| chord-p7 | 0.431413 | 0.556818 | 0.607785 |
| skew-p8 | 0.321414 | 0.418405 | 0.460826 |
| chord-po8 | 0.370749 | 0.478011 | 0.531193 |
| skew-po9 | 0.290920 | 0.378427 | 0.408845 |

- seed 0: retained 34/39; omitted ranks: 35, 36, 47, 48, 49 — partial diagnostic only; not a full-window claim
- seed 1: retained 34/39; omitted ranks: 35, 36, 47, 48, 49 — partial diagnostic only; not a full-window claim
- seed 2: retained 35/39; omitted ranks: 35, 36, 47, 48 — partial diagnostic only; not a full-window claim

| model | noiseless RMS vs double_gaussian | noiseless RMS vs paper_equation |
| --- | ---: | ---: |
| double_gaussian | – | 1.985960 |
| paper_equation | 1.985960 | – |
| manual-46 | 1.166206 | 0.846166 |
| split-9 | 1.688979 | 0.319518 |
| chord-6 | 1.032972 | 0.991124 |
| skew-7 | 1.550357 | 0.452150 |
| chord-p7 | 1.831899 | 0.196261 |
| skew-p8 | 1.932649 | 0.096219 |
| chord-po8 | 1.879517 | 0.132647 |
| skew-po9 | 1.979433 | 0.075872 |

- noiseless vs double_gaussian (seed 0): retained 39/39; omitted ranks: none
- noiseless vs paper_equation (seed 0): retained 39/39; omitted ranks: none

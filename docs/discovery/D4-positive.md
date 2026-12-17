# Positive-response fits on the shared recording grid

[D4 interpretation and limitations](D4.md) · [Reproduction](PROTOCOL.md#reproduce-the-three-comparisons)

## Fits and curve shape

- Cells: 791 (count only; cell-level data are not shown). Models are listed in summary order; no ranking is applied.
- Held-out and training MSEs are unpenalized means. Δ is model − control, paired by cell; 95% CIs are percentile intervals from 10,000 cell-bootstrap draws (seed 0). Negative Δ favours the model.
- `–` denotes None/unavailable; model errors are shown where they occur.

| model | params | training MSE | held-out MSE | Δ vs double_gaussian (95% CI) | Δ vs paper_equation (95% CI) |
| --- | ---: | ---: | ---: | --- | --- |
| double_gaussian | 5 | 2.806155 | 2.854305 | – | +0.013132 [+0.006562, +0.019842] |
| paper_equation | 11 | 2.721920 | 2.841174 | -0.013132 [-0.019842, -0.006562] | – |
| manual-8 | 1 | 3.758364 | 3.744720 | +0.890415 [+0.854337, +0.926826] | +0.903546 [+0.867558, +0.940658] |
| manual-12 | 1 | 3.093169 | 3.093828 | +0.239523 [+0.220928, +0.259271] | +0.252654 [+0.233220, +0.273321] |
| manual-61 | 1 | 3.080082 | 3.087355 | +0.233049 [+0.212673, +0.255305] | +0.246181 [+0.225629, +0.269002] |
| manual-14 | 1 | 3.051387 | 3.061954 | +0.207649 [+0.193178, +0.222972] | +0.220780 [+0.205688, +0.236389] |
| manual-60 | 2 | 2.951300 | 2.961846 | +0.107540 [+0.097130, +0.118197] | +0.120672 [+0.108927, +0.132549] |
| manual-70 | 2 | 2.934347 | 2.951932 | +0.097627 [+0.087982, +0.107345] | +0.110759 [+0.099770, +0.121931] |
| manual-56 | 3 | 2.866103 | 2.902778 | +0.048472 [+0.041625, +0.055441] | +0.061604 [+0.052368, +0.070703] |
| manual-19 | 3 | 2.866252 | 2.897893 | +0.043588 [+0.037704, +0.049600] | +0.056719 [+0.048058, +0.065410] |
| manual-55 | 3 | 2.862729 | 2.896038 | +0.041733 [+0.035503, +0.047784] | +0.054864 [+0.046493, +0.063197] |
| manual-23 | 4 | 2.820495 | 2.864136 | +0.009830 [+0.007113, +0.012365] | +0.022962 [+0.015751, +0.030187] |
| manual-75 | 4 | 2.819985 | 2.856362 | +0.002057 [-0.003350, +0.006546] | +0.015188 [+0.008711, +0.021444] |
| manual-24 | 5 | 2.801094 | 2.852249 | -0.002057 [-0.005602, +0.000835] | +0.011075 [+0.004506, +0.017513] |
| manual-76 | 5 | 2.808679 | 2.847919 | -0.006387 [-0.012147, -0.001527] | +0.006745 [+0.000493, +0.012675] |
| manual-32 | 6 | 2.798567 | 2.838055 | -0.016251 [-0.021939, -0.011307] | -0.003119 [-0.009348, +0.002897] |
| manual-79 | 6 | 2.771326 | 2.835465 | -0.018841 [-0.024894, -0.013476] | -0.005709 [-0.010691, -0.000892] |
| pareto-65 | 7 | 2.779451 | 2.832890 | -0.021415 [-0.026920, -0.016601] | -0.008284 [-0.013442, -0.003213] |
| manual-36 | 7 | 2.766693 | 2.828842 | -0.025463 [-0.031161, -0.020236] | -0.012332 [-0.017168, -0.007645] |
| manual-39 | 8 | 2.757756 | 2.825531 | -0.028774 [-0.033910, -0.023803] | -0.015643 [-0.020430, -0.010973] |
| manual-47 | 9 | 2.746515 | 2.824090 | -0.030215 [-0.036272, -0.024410] | -0.017084 [-0.021774, -0.012455] |
| manual-46 | 10 | 2.742666 | 2.822595 | -0.031710 [-0.038681, -0.025255] | -0.018579 [-0.023685, -0.013722] |

| model | median width (°) | median abs. asymmetry | tied peaks | undefined widths | median peak−opposite | median H1 | median H2 | flags |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| double_gaussian | 34.157 | 0.000692 | 10 | 0 | 2.983513 | 0.661000 | 0.879694 | nonfinite 0 · flat 0 · band 0 · max jump 0.743201 · max endpoint Δ 4.52995e-06 · powers n/a |
| paper_equation | 28.782 | 0.220165 | 122 | 0 | 3.580340 | 0.602779 | 0.815596 | nonfinite 0 · flat 0 · band 0 · max jump 1.61349 · max endpoint Δ 0.0593739 · powers n/a |
| manual-8 | 90.000 | 0.000285 | 789 | 0 | 0.000000 | 0.000000 | 0.500000 | nonfinite 0 · flat 0 · band 0 · max jump 0.00174713 · max endpoint Δ 8.34465e-07 · powers checked 0 · neg 0 · zero 0 · frac 0 · unsup 0 |
| manual-12 | 41.519 | 0.000601 | 23 | 0 | 2.000000 | 0.458333 | 0.833333 | nonfinite 0 · flat 0 · band 0 · max jump 0.00523591 · max endpoint Δ 3.57628e-06 · powers checked 0 · neg 0 · zero 0 · frac 0 · unsup 0 |
| manual-61 | 38.002 | 0.000640 | 34 | 0 | 2.800000 | 0.565217 | 0.857143 | nonfinite 0 · flat 0 · band 0 · max jump 0.00703955 · max endpoint Δ 2.86102e-06 · powers checked 0 · neg 0 · zero 0 · frac 0 · unsup 0 |
| manual-14 | 32.789 | 0.000696 | 2 | 0 | 2.599999 | 0.529635 | 0.753485 | nonfinite 0 · flat 0 · band 0 · max jump 0.00734115 · max endpoint Δ 5.48363e-06 · powers checked 0 · neg 0 · zero 0 · frac 0 · unsup 0 |
| manual-60 | 38.040 | 0.000668 | 29 | 0 | 2.564308 | 0.517640 | 0.857143 | nonfinite 0 · flat 0 · band 0 · max jump 0.00956535 · max endpoint Δ 4.76837e-06 · powers checked 0 · neg 0 · zero 0 · frac 0 · unsup 0 |
| manual-70 | 32.535 | 0.000686 | 22 | 0 | 2.798791 | 0.539574 | 0.803282 | nonfinite 0 · flat 0 · band 0 · max jump 0.0109534 · max endpoint Δ 3.8147e-06 · powers checked 0 · neg 0 · zero 0 · frac 0 · unsup 0 |
| manual-56 | 33.840 | 0.000690 | 23 | 0 | 2.842751 | 0.529540 | 0.863490 | nonfinite 0 · flat 0 · band 0 · max jump 9.8829 · max endpoint Δ 6.67572e-06 · powers checked 1 · neg 0 · zero 0 · frac 0 · unsup 0 |
| manual-19 | 34.575 | 0.000678 | 12 | 0 | 2.841148 | 0.526332 | 0.833236 | nonfinite 0 · flat 0 · band 0 · max jump 0.313819 · max endpoint Δ 6.67572e-06 · powers checked 0 · neg 0 · zero 0 · frac 0 · unsup 0 |
| manual-55 | 34.273 | 0.000674 | 24 | 0 | 2.847011 | 0.559593 | 0.868923 | nonfinite 0 · flat 0 · band 0 · max jump 0.0843654 · max endpoint Δ 6.19888e-06 · powers checked 1 · neg 0 · zero 0 · frac 0 · unsup 0 |
| manual-23 | 34.977 | 0.000675 | 22 | 0 | 2.944531 | 0.611493 | 0.868042 | nonfinite 0 · flat 0 · band 0 · max jump 3.37206 · max endpoint Δ 8.58307e-06 · powers checked 1 · neg 1 · zero 0 · frac 0 · unsup 0 |
| manual-75 | 34.159 | 0.000737 | 48 | 0 | 2.886192 | 0.628622 | 0.864129 | nonfinite 0 · flat 0 · band 0 · max jump 0.0282354 · max endpoint Δ 6.4373e-06 · powers checked 0 · neg 0 · zero 0 · frac 0 · unsup 0 |
| manual-24 | 34.110 | 0.000747 | 25 | 0 | 2.989788 | 0.624546 | 0.867659 | nonfinite 0 · flat 0 · band 0 · max jump 38.346 · max endpoint Δ 2.14577e-05 · powers checked 1 · neg 0 · zero 0 · frac 29 · unsup 0 |
| manual-76 | 33.949 | 0.006190 | 37 | 0 | 2.964329 | 0.618160 | 0.858587 | nonfinite 0 · flat 0 · band 0 · max jump 0.0282416 · max endpoint Δ 9.05991e-06 · powers checked 0 · neg 0 · zero 0 · frac 0 · unsup 0 |
| manual-32 | 33.826 | 0.006128 | 34 | 0 | 3.000278 | 0.614303 | 0.858631 | nonfinite 0 · flat 0 · band 0 · max jump 0.027318 · max endpoint Δ 6.4373e-06 · powers checked 0 · neg 0 · zero 0 · frac 0 · unsup 0 |
| manual-79 | 32.467 | 0.068873 | 24 | 0 | 3.155725 | 0.604007 | 0.810833 | nonfinite 0 · flat 0 · band 0 · max jump 0.0693464 · max endpoint Δ 9.05991e-06 · powers checked 0 · neg 0 · zero 0 · frac 0 · unsup 0 |
| pareto-65 | 33.061 | 0.020960 | 31 | 0 | 3.094316 | 0.624390 | 0.825993 | nonfinite 0 · flat 0 · band 0 · max jump 0.0677609 · max endpoint Δ 7.15256e-06 · powers checked 0 · neg 0 · zero 0 · frac 0 · unsup 0 |
| manual-36 | 32.249 | 0.060637 | 31 | 0 | 3.146500 | 0.625383 | 0.850994 | nonfinite 0 · flat 0 · band 0 · max jump 0.0631499 · max endpoint Δ 1.45435e-05 · powers checked 0 · neg 0 · zero 0 · frac 0 · unsup 0 |
| manual-39 | 31.870 | 0.098115 | 17 | 0 | 3.144312 | 0.595862 | 0.833375 | nonfinite 0 · flat 0 · band 0 · max jump 0.329078 · max endpoint Δ 3.09944e-05 · powers checked 0 · neg 0 · zero 0 · frac 0 · unsup 0 |
| manual-47 | 32.131 | 0.124960 | 25 | 0 | 3.202810 | 0.600715 | 0.807499 | nonfinite 0 · flat 0 · band 0 · max jump 0.0828381 · max endpoint Δ 9.05991e-06 · powers checked 0 · neg 0 · zero 0 · frac 0 · unsup 0 |
| manual-46 | 31.841 | 0.140253 | 20 | 0 | 3.166247 | 0.587162 | 0.805908 | nonfinite 0 · flat 0 · band 0 · max jump 0.122709 · max endpoint Δ 2.63453e-05 · powers checked 0 · neg 0 · zero 0 · frac 0 · unsup 0 |

Power counts are affected cells for checked `abs(cos/sin(theta-phase))**exponent` subterms only: negative/zero exponents mark that subterm undefined at a trigonometric zero, fractional exponents mark a cusp there, and unsupported exponents are neither a parameter nor a signed literal. They are not whole-equation safety verdicts; `powers n/a` means no power audit was supplied.

## Population geometry (ranks 11–49)

- Spectra use eigenvalues[10:49] (ranks 11–49), trace-normalised on the common retained ranks; RMS is the root-mean-square natural-log difference.
- Comparisons with omitted ranks do not meet the full-window minimum coverage of 1, so they are not full-window claims.

| model / spectrum | matched α | matched M | matched positive ranks | noiseless α | noiseless M | noiseless positive ranks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| data (recorded) | 2.613 | 18.404 | 39 | – | – | – |
| double_gaussian | 4.136 | 14.080 | 36 | 5.308 | 12.326 | 39 |
| paper_equation | 3.088 | 16.619 | 39 | 3.087 | 16.752 | 39 |
| manual-8 | -0.162 | – | 29 | 1.110 | 28.573 | 39 |
| manual-12 | 2.339 | 20.306 | 30 | 24.987 | 6.206 | 39 |
| manual-61 | 3.215 | 17.038 | 30 | 26.845 | 5.779 | 39 |
| manual-14 | 3.996 | 14.599 | 34 | 7.813 | 10.161 | 39 |
| manual-60 | 3.235 | 16.995 | 30 | 26.534 | 5.817 | 39 |
| manual-70 | 4.052 | 14.780 | 33 | 9.802 | 9.036 | 39 |
| manual-56 | 3.916 | 14.852 | 35 | 6.206 | 11.401 | 39 |
| manual-19 | 3.849 | 14.843 | 34 | 6.698 | 10.921 | 39 |
| manual-55 | 4.126 | 14.052 | 35 | 6.583 | 10.982 | 39 |
| manual-23 | 4.215 | 13.852 | 35 | 6.078 | 11.471 | 39 |
| manual-75 | 4.529 | 13.575 | 33 | 9.866 | 8.919 | 39 |
| manual-24 | 4.015 | 14.395 | 36 | 4.885 | 13.155 | 39 |
| manual-76 | 4.569 | 13.514 | 33 | 9.913 | 8.894 | 39 |
| manual-32 | 4.559 | 13.529 | 33 | 9.775 | 8.967 | 39 |
| manual-79 | 3.995 | 13.916 | 35 | 5.240 | 12.391 | 39 |
| pareto-65 | 4.048 | 14.057 | 34 | 6.082 | 11.520 | 39 |
| manual-36 | 4.134 | 13.758 | 35 | 5.476 | 12.130 | 39 |
| manual-39 | 4.435 | 13.487 | 37 | 4.943 | 12.816 | 39 |
| manual-47 | 3.633 | 14.770 | 37 | 4.354 | 13.687 | 39 |
| manual-46 | 3.606 | 14.793 | 37 | 4.255 | 13.833 | 39 |

| model | matched RMS vs recorded — seed 0 | matched RMS vs recorded — seed 1 | matched RMS vs recorded — seed 2 |
| --- | ---: | ---: | ---: |
| double_gaussian | 0.758339 | 0.861856 | 0.889368 |
| paper_equation | 0.238330 | 0.258582 | 0.287535 |
| manual-8 | 1.260508 | 1.057488 | 1.047443 |
| manual-12 | 0.796571 | 0.805909 | 0.845206 |
| manual-61 | 0.995110 | 1.122180 | 1.399903 |
| manual-14 | 1.032364 | 1.161965 | 1.266252 |
| manual-60 | 1.040539 | 1.128892 | 1.286109 |
| manual-70 | 1.271167 | 1.385477 | 1.500729 |
| manual-56 | 0.854436 | 0.921282 | 1.004042 |
| manual-19 | 0.898255 | 0.968591 | 1.060593 |
| manual-55 | 0.848654 | 0.952481 | 0.981272 |
| manual-23 | 0.797046 | 0.908714 | 0.961917 |
| manual-75 | 1.522851 | 1.483859 | 1.751419 |
| manual-24 | 0.744968 | 0.852303 | 0.870854 |
| manual-76 | 1.541216 | 1.506768 | 1.769774 |
| manual-32 | 1.523636 | 1.508370 | 1.726927 |
| manual-79 | 0.831734 | 0.885739 | 0.894737 |
| pareto-65 | 0.942062 | 1.028516 | 1.058553 |
| manual-36 | 0.874219 | 0.929011 | 0.970911 |
| manual-39 | 0.770960 | 0.837891 | 0.856204 |
| manual-47 | 0.543685 | 0.580053 | 0.563966 |
| manual-46 | 0.532471 | 0.590890 | 0.575078 |

- seed 0: retained 28/39; omitted ranks: 11, 12, 23, 24, 26, 35, 36, 37, 47, 48, 49 — partial diagnostic only; not a full-window claim
- seed 1: retained 27/39; omitted ranks: 11, 12, 23, 24, 32, 35, 36, 38, 40, 47, 48, 49 — partial diagnostic only; not a full-window claim
- seed 2: retained 26/39; omitted ranks: 11, 12, 22, 23, 24, 35, 36, 38, 45, 46, 47, 48, 49 — partial diagnostic only; not a full-window claim

| model | noiseless RMS vs double_gaussian | noiseless RMS vs paper_equation |
| --- | ---: | ---: |
| double_gaussian | – | 1.504632 |
| paper_equation | 1.504632 | – |
| manual-8 | 2.632449 | 1.160406 |
| manual-12 | 19.601126 | 20.870714 |
| manual-61 | 18.223553 | 19.541003 |
| manual-14 | 1.758942 | 3.213253 |
| manual-60 | 18.006902 | 19.323354 |
| manual-70 | 3.217560 | 4.679330 |
| manual-56 | 0.699667 | 2.166164 |
| manual-19 | 1.003257 | 2.482652 |
| manual-55 | 0.857485 | 2.343629 |
| manual-23 | 0.541727 | 2.025831 |
| manual-75 | 3.138609 | 4.620684 |
| manual-24 | 0.422831 | 1.255827 |
| manual-76 | 3.169562 | 4.653277 |
| manual-32 | 3.076829 | 4.557639 |
| manual-79 | 0.236567 | 1.397629 |
| pareto-65 | 0.548042 | 1.995632 |
| manual-36 | 0.237364 | 1.561768 |
| manual-39 | 0.346920 | 1.203444 |
| manual-47 | 0.732351 | 0.808969 |
| manual-46 | 0.800136 | 0.749387 |

- noiseless vs double_gaussian (seed 0): retained 39/39; omitted ranks: none
- noiseless vs paper_equation (seed 0): retained 39/39; omitted ranks: none

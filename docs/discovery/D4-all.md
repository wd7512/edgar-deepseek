# All-response fits on the shared recording grid

[D4 interpretation and limitations](D4.md) · [Reproduction](PROTOCOL.md#reproduce-the-three-comparisons)

## Fits and curve shape

- Cells: 791 (count only; cell-level data are not shown). Models are listed in summary order; no ranking is applied.
- Held-out and training MSEs are unpenalized means. Δ is model − control, paired by cell; 95% CIs are percentile intervals from 10,000 cell-bootstrap draws (seed 0). Negative Δ favours the model.
- `–` denotes None/unavailable; model errors are shown where they occur.

| model | params | training MSE | held-out MSE | Δ vs double_gaussian (95% CI) | Δ vs paper_equation (95% CI) |
| --- | ---: | ---: | ---: | --- | --- |
| double_gaussian | 5 | 1.453788 | 1.558395 | – | +0.010588 [+0.002991, +0.015976] |
| paper_equation | 11 | 1.413454 | 1.547808 | -0.010588 [-0.015976, -0.002991] | – |
| manual-8 | 1 | 2.526278 | 2.611423 | +1.053028 [+1.029087, +1.077344] | +1.063616 [+1.038967, +1.088505] |
| manual-12 | 1 | 1.735280 | 1.821681 | +0.263286 [+0.252854, +0.274433] | +0.273874 [+0.261682, +0.286160] |
| manual-61 | 1 | 1.733435 | 1.817616 | +0.259221 [+0.247937, +0.271426] | +0.269809 [+0.256931, +0.282885] |
| manual-14 | 1 | 1.751668 | 1.837745 | +0.279350 [+0.269792, +0.289771] | +0.289938 [+0.278351, +0.301467] |
| manual-60 | 2 | 1.656791 | 1.742880 | +0.184485 [+0.176299, +0.192883] | +0.195072 [+0.184171, +0.205194] |
| manual-70 | 2 | 1.633342 | 1.721718 | +0.163322 [+0.156262, +0.170476] | +0.173910 [+0.164003, +0.183026] |
| manual-56 | 3 | 1.538461 | 1.651530 | +0.093134 [+0.086238, +0.100969] | +0.103722 [+0.093761, +0.113139] |
| manual-19 | 3 | 1.523816 | 1.637432 | +0.079036 [+0.071408, +0.088035] | +0.089624 [+0.079097, +0.100168] |
| manual-55 | 3 | 1.559479 | 1.658522 | +0.100127 [+0.094345, +0.106087] | +0.110714 [+0.101547, +0.118708] |
| manual-23 | 4 | 1.487582 | 1.592726 | +0.034330 [+0.032885, +0.035780] | +0.044918 [+0.037139, +0.050372] |
| manual-75 | 4 | 1.491607 | 1.594035 | +0.035639 [+0.033035, +0.038026] | +0.046227 [+0.038415, +0.051586] |
| manual-24 | 5 | 1.453153 | 1.558777 | +0.000381 [-0.000393, +0.001169] | +0.010969 [+0.003392, +0.016308] |
| manual-76 | 5 | 1.485438 | 1.588764 | +0.030369 [+0.027551, +0.032993] | +0.040957 [+0.033299, +0.046176] |
| manual-32 | 6 | 1.446859 | 1.549990 | -0.008405 [-0.010826, -0.006223] | +0.002183 [-0.005170, +0.007171] |
| manual-79 | 6 | 1.453656 | 1.567664 | +0.009269 [+0.006434, +0.012054] | +0.019856 [+0.012548, +0.024518] |
| pareto-65 | 7 | 1.438339 | 1.545877 | -0.012519 [-0.014737, -0.010514] | -0.001931 [-0.009173, +0.002776] |
| manual-36 | 7 | 1.432819 | 1.544385 | -0.014010 [-0.016551, -0.011675] | -0.003423 [-0.010571, +0.001196] |
| manual-39 | 8 | 1.428045 | 1.540243 | -0.018152 [-0.020837, -0.015678] | -0.007565 [-0.014596, -0.003248] |
| manual-47 | 9 | 1.422077 | 1.539116 | -0.019279 [-0.022304, -0.016415] | -0.008691 [-0.015688, -0.004484] |
| manual-46 | 10 | 1.420709 | 1.538424 | -0.019972 [-0.022869, -0.017231] | -0.009384 [-0.016440, -0.005083] |

| model | median width (°) | median abs. asymmetry | tied peaks | undefined widths | median peak−opposite | median H1 | median H2 | flags |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| double_gaussian | 32.994 | 0.000727 | 12 | 0 | 3.018665 | 0.697334 | 0.887275 | nonfinite 0 · flat 0 · band 0 · max jump 0.0858121 · max endpoint Δ 5.48363e-06 · powers n/a |
| paper_equation | 29.562 | 0.203740 | 133 | 0 | 3.410849 | 0.634557 | 0.836168 | nonfinite 0 · flat 0 · band 0 · max jump 7.52 · max endpoint Δ 0.017622 · powers n/a |
| manual-8 | 90.000 | 0.000287 | 790 | 0 | 0.000000 | 0.000000 | 0.500000 | nonfinite 0 · flat 0 · band 0 · max jump 0.00174713 · max endpoint Δ 8.34465e-07 · powers checked 0 · neg 0 · zero 0 · frac 0 · unsup 0 |
| manual-12 | 41.519 | 0.000590 | 26 | 0 | 2.000000 | 0.458333 | 0.833333 | nonfinite 0 · flat 0 · band 0 · max jump 0.00523591 · max endpoint Δ 4.52995e-06 · powers checked 0 · neg 0 · zero 0 · frac 0 · unsup 0 |
| manual-61 | 38.002 | 0.000634 | 28 | 0 | 2.800000 | 0.565217 | 0.857143 | nonfinite 0 · flat 0 · band 0 · max jump 0.00703931 · max endpoint Δ 4.05312e-06 · powers checked 0 · neg 0 · zero 0 · frac 0 · unsup 0 |
| manual-14 | 32.789 | 0.000723 | 3 | 0 | 2.599999 | 0.529635 | 0.753485 | nonfinite 0 · flat 0 · band 0 · max jump 0.00734091 · max endpoint Δ 3.09944e-06 · powers checked 0 · neg 0 · zero 0 · frac 0 · unsup 0 |
| manual-60 | 38.028 | 0.000585 | 20 | 0 | 2.879457 | 0.578476 | 0.857143 | nonfinite 0 · flat 0 · band 0 · max jump 0.00974298 · max endpoint Δ 3.8147e-06 · powers checked 0 · neg 0 · zero 0 · frac 0 · unsup 0 |
| manual-70 | 32.535 | 0.000748 | 22 | 0 | 3.061103 | 0.588285 | 0.802154 | nonfinite 0 · flat 0 · band 0 · max jump 0.0110974 · max endpoint Δ 2.38419e-06 · powers checked 0 · neg 0 · zero 0 · frac 0 · unsup 0 |
| manual-56 | 27.361 | 0.000902 | 20 | 0 | 3.504523 | 0.600628 | 0.902326 | nonfinite 0 · flat 0 · band 0 · max jump 11.5801 · max endpoint Δ 7.62939e-06 · powers checked 1 · neg 0 · zero 0 · frac 0 · unsup 0 |
| manual-19 | 27.878 | 0.000889 | 8 | 0 | 3.462186 | 0.602664 | 0.888909 | nonfinite 0 · flat 0 · band 0 · max jump 27.3783 · max endpoint Δ 3.8147e-06 · powers checked 0 · neg 0 · zero 0 · frac 0 · unsup 0 |
| manual-55 | 28.990 | 0.000833 | 21 | 0 | 3.283415 | 0.604913 | 0.905982 | nonfinite 0 · flat 0 · band 0 · max jump 0.0787449 · max endpoint Δ 7.62939e-06 · powers checked 1 · neg 0 · zero 0 · frac 0 · unsup 0 |
| manual-23 | 30.632 | 0.000819 | 21 | 0 | 3.183393 | 0.588882 | 0.867372 | nonfinite 0 · flat 0 · band 0 · max jump 0.0985379 · max endpoint Δ 7.51019e-06 · powers checked 1 · neg 0 · zero 0 · frac 0 · unsup 0 |
| manual-75 | 29.209 | 0.000871 | 40 | 0 | 3.027774 | 0.813693 | 0.901860 | nonfinite 0 · flat 0 · band 0 · max jump 0.0260463 · max endpoint Δ 4.76837e-06 · powers checked 0 · neg 0 · zero 0 · frac 0 · unsup 0 |
| manual-24 | 33.018 | 0.000736 | 17 | 0 | 3.039824 | 0.671005 | 0.875006 | nonfinite 0 · flat 0 · band 0 · max jump 1.27808 · max endpoint Δ 7.62939e-06 · powers checked 1 · neg 0 · zero 0 · frac 19 · unsup 0 |
| manual-76 | 29.177 | 0.005270 | 48 | 0 | 3.063325 | 0.786069 | 0.899250 | nonfinite 0 · flat 0 · band 0 · max jump 0.0272589 · max endpoint Δ 8.10623e-06 · powers checked 0 · neg 0 · zero 0 · frac 0 · unsup 0 |
| manual-32 | 32.485 | 0.006053 | 31 | 0 | 3.057032 | 0.653277 | 0.868630 | nonfinite 0 · flat 0 · band 0 · max jump 0.0323558 · max endpoint Δ 7.15256e-06 · powers checked 0 · neg 0 · zero 0 · frac 0 · unsup 0 |
| manual-79 | 29.754 | 0.090398 | 30 | 0 | 3.208175 | 0.784493 | 0.896664 | nonfinite 0 · flat 0 · band 0 · max jump 0.0772972 · max endpoint Δ 5.72205e-06 · powers checked 0 · neg 0 · zero 0 · frac 0 · unsup 0 |
| pareto-65 | 31.965 | 0.019685 | 32 | 0 | 3.106947 | 0.675471 | 0.844269 | nonfinite 0 · flat 0 · band 0 · max jump 0.0622306 · max endpoint Δ 6.67572e-06 · powers checked 0 · neg 0 · zero 0 · frac 0 · unsup 0 |
| manual-36 | 31.661 | 0.061620 | 27 | 0 | 3.168791 | 0.677556 | 0.864368 | nonfinite 0 · flat 0 · band 0 · max jump 0.0631485 · max endpoint Δ 6.4373e-06 · powers checked 0 · neg 0 · zero 0 · frac 0 · unsup 0 |
| manual-39 | 31.321 | 0.095433 | 25 | 0 | 3.144978 | 0.634710 | 0.851421 | nonfinite 0 · flat 0 · band 0 · max jump 0.0672126 · max endpoint Δ 8.10623e-06 · powers checked 0 · neg 0 · zero 0 · frac 0 · unsup 0 |
| manual-47 | 31.329 | 0.130107 | 17 | 0 | 3.188476 | 0.647086 | 0.828670 | nonfinite 0 · flat 0 · band 0 · max jump 0.0828264 · max endpoint Δ 7.62939e-06 · powers checked 0 · neg 0 · zero 0 · frac 0 · unsup 0 |
| manual-46 | 31.487 | 0.135575 | 21 | 0 | 3.201630 | 0.632847 | 0.825141 | nonfinite 0 · flat 0 · band 0 · max jump 0.0737877 · max endpoint Δ 1.88351e-05 · powers checked 0 · neg 0 · zero 0 · frac 0 · unsup 0 |

Power counts are affected cells for checked `abs(cos/sin(theta-phase))**exponent` subterms only: negative/zero exponents mark that subterm undefined at a trigonometric zero, fractional exponents mark a cusp there, and unsupported exponents are neither a parameter nor a signed literal. They are not whole-equation safety verdicts; `powers n/a` means no power audit was supplied.

## Population geometry (ranks 11–49)

- Spectra use eigenvalues[10:49] (ranks 11–49), trace-normalised on the common retained ranks; RMS is the root-mean-square natural-log difference.
- Comparisons with omitted ranks do not meet the full-window minimum coverage of 1, so they are not full-window claims.

| model / spectrum | matched α | matched M | matched positive ranks | noiseless α | noiseless M | noiseless positive ranks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| data (recorded) | 2.613 | 18.404 | 39 | – | – | – |
| double_gaussian | 3.929 | 14.404 | 34 | 6.335 | 11.277 | 39 |
| paper_equation | 3.319 | 15.835 | 38 | 3.433 | 15.796 | 39 |
| manual-8 | -0.202 | – | 29 | 1.080 | 29.209 | 39 |
| manual-12 | 2.337 | 20.303 | 30 | 25.141 | 6.187 | 39 |
| manual-61 | 3.244 | 16.944 | 30 | 26.915 | 5.773 | 39 |
| manual-14 | 3.674 | 15.269 | 33 | 7.803 | 10.166 | 39 |
| manual-60 | 3.268 | 16.920 | 30 | 26.512 | 5.819 | 39 |
| manual-70 | 4.105 | 14.628 | 33 | 9.811 | 9.032 | 39 |
| manual-56 | 4.029 | 14.344 | 36 | 4.295 | 14.102 | 39 |
| manual-19 | 4.201 | 14.008 | 36 | 4.621 | 13.558 | 39 |
| manual-55 | 4.513 | 13.262 | 36 | 6.301 | 11.285 | 39 |
| manual-23 | 4.164 | 14.060 | 35 | 5.881 | 11.730 | 39 |
| manual-75 | 4.634 | 13.332 | 33 | 9.438 | 9.123 | 39 |
| manual-24 | 3.940 | 14.415 | 34 | 5.527 | 12.371 | 39 |
| manual-76 | 4.626 | 13.328 | 33 | 9.324 | 9.179 | 39 |
| manual-32 | 4.566 | 13.526 | 33 | 10.107 | 8.807 | 39 |
| manual-79 | 4.056 | 13.835 | 35 | 5.218 | 12.459 | 39 |
| pareto-65 | 4.275 | 13.666 | 34 | 7.000 | 10.677 | 39 |
| manual-36 | 4.112 | 13.781 | 34 | 5.834 | 11.774 | 39 |
| manual-39 | 3.986 | 14.031 | 34 | 5.563 | 12.108 | 39 |
| manual-47 | 3.713 | 14.510 | 36 | 4.690 | 13.227 | 39 |
| manual-46 | 4.275 | 13.253 | 37 | 4.727 | 13.150 | 39 |

| model | matched RMS vs recorded — seed 0 | matched RMS vs recorded — seed 1 | matched RMS vs recorded — seed 2 |
| --- | ---: | ---: | ---: |
| double_gaussian | 0.813100 | 0.928689 | 0.963991 |
| paper_equation | 0.291984 | 0.356498 | 0.410047 |
| manual-8 | 1.281152 | 1.062236 | 1.078684 |
| manual-12 | 0.774093 | 0.796628 | 0.814166 |
| manual-61 | 0.945007 | 1.120520 | 1.286687 |
| manual-14 | 0.860256 | 1.163576 | 1.169847 |
| manual-60 | 1.009926 | 1.195416 | 1.311674 |
| manual-70 | 1.059069 | 1.442075 | 1.479540 |
| manual-56 | 0.778144 | 0.869482 | 0.898477 |
| manual-19 | 0.808156 | 0.913247 | 0.929729 |
| manual-55 | 1.000740 | 1.114489 | 1.120393 |
| manual-23 | 0.849831 | 0.944779 | 0.977848 |
| manual-75 | 1.287046 | 1.607471 | 1.590689 |
| manual-24 | 0.815125 | 0.926782 | 0.977703 |
| manual-76 | 1.280591 | 1.593782 | 1.583623 |
| manual-32 | 1.220849 | 1.561626 | 1.587147 |
| manual-79 | 0.784532 | 0.872932 | 0.868452 |
| pareto-65 | 0.992941 | 1.149272 | 1.168158 |
| manual-36 | 0.870261 | 0.984469 | 0.998893 |
| manual-39 | 0.812577 | 0.919888 | 0.952650 |
| manual-47 | 0.579072 | 0.687399 | 0.683604 |
| manual-46 | 0.588940 | 0.675004 | 0.684464 |

- seed 0: retained 27/39; omitted ranks: 11, 12, 23, 24, 26, 35, 36, 37, 40, 47, 48, 49 — partial diagnostic only; not a full-window claim
- seed 1: retained 27/39; omitted ranks: 11, 12, 23, 24, 32, 35, 36, 38, 40, 47, 48, 49 — partial diagnostic only; not a full-window claim
- seed 2: retained 25/39; omitted ranks: 11, 12, 22, 23, 24, 35, 36, 37, 38, 45, 46, 47, 48, 49 — partial diagnostic only; not a full-window claim

| model | noiseless RMS vs double_gaussian | noiseless RMS vs paper_equation |
| --- | ---: | ---: |
| double_gaussian | – | 1.985960 |
| paper_equation | 1.985960 | – |
| manual-8 | 3.360180 | 1.396262 |
| manual-12 | 19.063288 | 20.792372 |
| manual-61 | 17.601539 | 19.397045 |
| manual-14 | 1.032860 | 2.980345 |
| manual-60 | 17.292272 | 19.087017 |
| manual-70 | 2.516411 | 4.473634 |
| manual-56 | 1.409591 | 0.613731 |
| manual-19 | 1.178997 | 0.846352 |
| manual-55 | 0.221987 | 1.899028 |
| manual-23 | 0.339679 | 1.665742 |
| manual-75 | 2.106949 | 4.079392 |
| manual-24 | 0.616776 | 1.510759 |
| manual-76 | 2.019490 | 3.993292 |
| manual-32 | 2.592089 | 4.567822 |
| manual-79 | 0.834777 | 1.172892 |
| pareto-65 | 0.454201 | 2.410166 |
| manual-36 | 0.433033 | 1.595833 |
| manual-39 | 0.598659 | 1.415214 |
| manual-47 | 1.172675 | 0.825990 |
| manual-46 | 1.166206 | 0.846166 |

- noiseless vs double_gaussian (seed 0): retained 39/39; omitted ranks: none
- noiseless vs paper_equation (seed 0): retained 39/39; omitted ranks: none

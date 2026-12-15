# Canonical refit pilot

**Seven of 20 shortlisted equations had lower mean held-out MSE than both
controls.** Manual 46 had the lowest error. Manual 79 was the smallest model
whose paired intervals against both controls fell entirely below zero. Its
six parameters are one more than the double Gaussian and five fewer than
the paper model. No candidate with five or fewer parameters beat both.

Manual 79 improved on the paper model in only 376 of 791 cells despite its
lower mean error. Manual 46 improved on it in 471. These are cell counts,
not repeated independent experiments. The complexity column measures the
candidate expression grammar; neither control has been assigned a comparable
structural score. See [D4](D4.md) for the all-response refit and population geometry.

## Run identity

- Dataset SHA-256: `dbfbb9cd7764bd15feddf8c0d79a8e17a51d956a978c01f87e54b472b42e1b57`
- Git SHA: `5c7b04bc6c8f775e5b3e3129cdcaff7809c70fd7`
- Snapshot: `results/discovery/legacy-167d0e0`
- Cells: 791; cell order digest (SHA-256): `090423edb585dbf937bfd3e23b361dac8759438dc0a1e4d24da5f29d2e92ffc5`
- Contrasts: paired by cell against both controls; 10,000 bootstrap draws, seed 0; 95% percentile intervals. Negative ΔMSE favours the model.
- These results are exploration-only and descriptive, not confirmation. The bootstrap intervals are selection-biased because the shortlist was selected on these cells; see [D3-A frozen shortlist pilot](PROTOCOL.md#d3-a-frozen-shortlist-pilot).

## Results

| model | params | complexity | training MSE | held-out MSE | Δ vs double_gaussian (95% CI) | Δ vs paper_equation (95% CI) |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| double_gaussian | 5 | – | 2.806155 | 2.854305 | – | +0.013132 [+0.006562, +0.019842] |
| paper_equation | 11 | – | 2.721920 | 2.841174 | -0.013132 [-0.019842, -0.006562] | – |
| manual-8 | 1 | 1.857 | 3.758364 | 3.744720 | +0.890415 [+0.854337, +0.926826] | +0.903546 [+0.867558, +0.940658] |
| manual-12 | 1 | 1.917 | 3.093169 | 3.093828 | +0.239523 [+0.220928, +0.259271] | +0.252654 [+0.233220, +0.273321] |
| manual-61 | 1 | 1.929 | 3.080082 | 3.087355 | +0.233049 [+0.212673, +0.255305] | +0.246181 [+0.225629, +0.269002] |
| manual-14 | 1 | 1.944 | 3.051387 | 3.061954 | +0.207649 [+0.193178, +0.222972] | +0.220780 [+0.205688, +0.236389] |
| manual-60 | 2 | 2.846 | 2.951300 | 2.961846 | +0.107540 [+0.097130, +0.118197] | +0.120672 [+0.108927, +0.132549] |
| manual-70 | 2 | 2.895 | 2.934347 | 2.951932 | +0.097627 [+0.087982, +0.107345] | +0.110759 [+0.099770, +0.121931] |
| manual-56 | 3 | 3.769 | 2.866103 | 2.902778 | +0.048472 [+0.041625, +0.055441] | +0.061604 [+0.052368, +0.070703] |
| manual-19 | 3 | 3.812 | 2.866252 | 2.897893 | +0.043588 [+0.037704, +0.049600] | +0.056719 [+0.048058, +0.065410] |
| manual-55 | 3 | 3.833 | 2.862729 | 2.896038 | +0.041733 [+0.035503, +0.047784] | +0.054864 [+0.046493, +0.063197] |
| manual-23 | 4 | 4.667 | 2.820495 | 2.864136 | +0.009830 [+0.007113, +0.012365] | +0.022962 [+0.015751, +0.030187] |
| manual-75 | 4 | 4.714 | 2.819985 | 2.856362 | +0.002057 [-0.003350, +0.006546] | +0.015188 [+0.008711, +0.021444] |
| manual-24 | 5 | 5.545 | 2.801094 | 2.852249 | -0.002057 [-0.005602, +0.000835] | +0.011075 [+0.004506, +0.017513] |
| manual-76 | 5 | 5.643 | 2.808679 | 2.847919 | -0.006387 [-0.012147, -0.001527] | +0.006745 [+0.000493, +0.012675] |
| manual-32 | 6 | 6.538 | 2.798567 | 2.838055 | -0.016251 [-0.021939, -0.011307] | -0.003119 [-0.009348, +0.002897] |
| manual-79 | 6 | 6.727 | 2.771326 | 2.835465 | -0.018841 [-0.024894, -0.013476] | -0.005709 [-0.010691, -0.000892] |
| pareto-65 | 7 | 7.650 | 2.779451 | 2.832890 | -0.021415 [-0.026920, -0.016601] | -0.008284 [-0.013442, -0.003213] |
| manual-36 | 7 | 7.667 | 2.766693 | 2.828842 | -0.025463 [-0.031161, -0.020236] | -0.012332 [-0.017168, -0.007645] |
| manual-39 | 8 | 8.619 | 2.757756 | 2.825531 | -0.028774 [-0.033910, -0.023803] | -0.015643 [-0.020430, -0.010973] |
| manual-47 | 9 | 9.690 | 2.746515 | 2.824090 | -0.030215 [-0.036272, -0.024410] | -0.017084 [-0.021774, -0.012455] |
| manual-46 | 10 | 10.630 | 2.742666 | 2.822595 | -0.031710 [-0.038681, -0.025255] | -0.018579 [-0.023685, -0.013722] |

## Repeatability (DEC-G8)

Each repeat model is checked against the primary result for the same model. A difference above 1e-5, or missing, nonfinite, or incomplete repeat cells, blocks expansion.

| model | primary held MSE | repeat held MSE | abs difference | status |
| --- | ---: | ---: | ---: | --- |
| double_gaussian | 2.854305 | 2.854305 | 0.000000 | PASS |
| paper_equation | 2.841174 | 2.841174 | 0.000000 | PASS |
| manual-46 | 2.822595 | 2.822595 | 0.000000 | PASS |

**DEC-G8 verdict: PASS** — all repeat differences are within 1e-5 and paired coverage is complete.

## Fitted curve audit

[Diagnostic definitions and reproduction](PROTOCOL.md#d4-diagnostic-checks). Each model had 791 finite, non-flat curves and zero training-band excursions on the 7,200-point grid plus endpoint. Jump is the maximum absolute change over one 0.05° step, including wraparound. Endpoint is the maximum absolute difference between 0 and 2π. H1, H2 and peak minus opposite are medians across cells.

| Model | Endpoint | Jump | H1 | H2 | Peak minus opposite |
| --- | ---: | ---: | ---: | ---: | ---: |
| double_gaussian | 4.52995e-06 | 0.743201 | 0.661 | 0.879694 | 2.98351 |
| paper_equation | 0.0593739 | 1.61349 | 0.602779 | 0.815596 | 3.58034 |
| manual-8 | 8.34465e-07 | 0.00174713 | 6.36813e-08 | 0.5 | 0 |
| manual-12 | 3.57628e-06 | 0.00523591 | 0.458333 | 0.833333 | 2 |
| manual-61 | 2.86102e-06 | 0.00703955 | 0.565217 | 0.857143 | 2.8 |
| manual-14 | 5.48363e-06 | 0.00734115 | 0.529635 | 0.753485 | 2.6 |
| manual-60 | 4.76837e-06 | 0.00956535 | 0.51764 | 0.857143 | 2.56431 |
| manual-70 | 3.8147e-06 | 0.0109534 | 0.539574 | 0.803282 | 2.79879 |
| manual-56 | 6.67572e-06 | 9.8829 | 0.52954 | 0.86349 | 2.84275 |
| manual-19 | 6.67572e-06 | 0.313819 | 0.526332 | 0.833236 | 2.84115 |
| manual-55 | 6.19888e-06 | 0.0843654 | 0.559593 | 0.868923 | 2.84701 |
| manual-23 | 8.58307e-06 | 3.37206 | 0.611493 | 0.868042 | 2.94453 |
| manual-75 | 6.4373e-06 | 0.0282354 | 0.628622 | 0.864129 | 2.88619 |
| manual-24 | 2.14577e-05 | 38.346 | 0.624546 | 0.867659 | 2.98979 |
| manual-76 | 9.05991e-06 | 0.0282416 | 0.61816 | 0.858587 | 2.96433 |
| manual-32 | 6.4373e-06 | 0.027318 | 0.614303 | 0.858631 | 3.00028 |
| manual-79 | 9.05991e-06 | 0.0693464 | 0.604007 | 0.810833 | 3.15572 |
| pareto-65 | 7.15256e-06 | 0.0677609 | 0.62439 | 0.825993 | 3.09432 |
| manual-36 | 1.45435e-05 | 0.0631499 | 0.625383 | 0.850994 | 3.1465 |
| manual-39 | 3.09944e-05 | 0.329078 | 0.595862 | 0.833375 | 3.14431 |
| manual-47 | 9.05991e-06 | 0.0828381 | 0.600715 | 0.807499 | 3.20281 |
| manual-46 | 2.63453e-05 | 0.122709 | 0.587162 | 0.805908 | 3.16625 |

### What the grid missed

One Manual 23 fit has `k = −0.31858` and `c = 0.66053` in
`0.35 + (c + a*cos(theta-m))*abs(cos(theta-m))**k`. The curve diverges
as the cosine approaches zero. Sampling missed both singularities. Manual
24 had the largest sampled jump (38.35), but all its exponents were positive.
The two findings require different checks: mathematical domain analysis and
local resolution around sharp changes. No cell was removed or rescored.

The paper control's maximum endpoint mismatch fell from 0.05937 to 0.01021
when its saved parameters were reevaluated at 0 and 2π in float64 rather
than float32. This sensitivity cautions against interpreting the discrepancy
as evidence of a nonperiodic biological response.

### Fit accounting

All 17,402 model–cell pairs returned scores. Of 174,020 starts, six reached
the iteration limit: one each for Manual 24, 36 and 46, and three for Manual
39. Stopping early does not establish a global optimum. The three repeated
model records matched exactly, including ordered fitted parameters and
per-cell errors. [Reproduction commands](PROTOCOL.md#reproducing-d3-a).

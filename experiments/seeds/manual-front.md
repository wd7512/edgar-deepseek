# Manual frontier, 15 December 2026

`manual-front.json` contains the lowest exploration MSE found at each fitted parameter
count from 1 through 10. Use `--seed-ideas experiments/seeds/manual-front.json`.
The 10-parameter model also beat every 11- and 12-parameter trial.

| Parameters | Trial | Complexity | Refit MSE |
| ---: | ---: | ---: | ---: |
| 1 | 14 | 1.9444 | 3.061955 |
| 2 | 70 | 2.8947 | 2.951931 |
| 3 | 55 | 3.8333 | 2.896038 |
| 4 | 75 | 4.7143 | 2.856288 |
| 5 | 76 | 5.6429 | 2.847878 |
| 6 | 79 | 6.7273 | 2.835477 |
| 7 | 36 | 7.6667 | 2.828825 |
| 8 | 39 | 8.6190 | 2.825096 |
| 9 | 47 | 9.6897 | 2.824290 |
| 10 | 46 | 10.6296 | 2.822141 |
| 11 | 45 | 11.6857 | 2.823734 |
| 12 | 5 | 12.6129 | 2.823869 |

## What worked

Aligning training responses by the second harmonic revealed unequal opposite peaks.
Trial 14 fits only their common angle. Trial 70 frees the directional contrast.
Trial 55 links height to width, leaving three fitted quantities: angle, contrast
and concentration. These curves use fixed population constants chosen during
exploration. They count toward structural complexity, not the per-cell parameter count.

At four parameters a shared angle in the first two harmonics worked well. At five,
independent phases were more useful than a free baseline. At seven, a reciprocal
term sharpened the orientation peak. At eight it gained an independent phase.
Adding a fourth harmonic with its own phase gave the best result:

`b+c*exp(a*cos(theta-p)+k*cos(2*theta-q)+h/(1.25-cos(2*theta-r))+d*cos(4*theta-s))`

The denominator is at least 0.25. Letting the denominator approach zero in
trial 38 lowered training error but raised exploration MSE to 2.864307.

## Comparison and reproducibility

The 68 published rows in `experiments/pareto-equations.jsonl` reduce to 15
nondominated points when pooled by refit MSE and complexity recomputed from the
equations. Adding just the ten seeds leaves 12 points: ten new and two old
(6.6842 and 7.6500). Including every manual candidate instead leaves 20 points,
including the old 7.6500 point. The compact set deliberately picks one per
parameter count; it is not the full mathematical frontier.

`experiments/manual-trials.jsonl` records the sequential fits, including the
published control (1), the constant-response control (7, excluded from the
candidate count), and unsuccessful ideas. Refit each row with `compile_equation`
and `fit_equation(equation, cohort, 200, starts=10)` as in `scripts/pareto_grid.py`,
using the 791 exploration cells from `strict-holdout-v1` and `discovery_partition`.
The current grid defaults to `lm-bounded` despite the older summary's symbfitrs
description. Trial 1 reproduced 2.823934 to six decimals.

The improvement of 0.001793 over that control is small relative to the roughly
0.002 drift noted in `recovered-front.md`. These are adaptive exploration results;
no independent confirmation cohort was scored.

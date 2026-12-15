# Recovered pre-sweep frontier

The 14 Dec 2026 cleanup deleted the worktrees holding the old `linear-100` run and the `wide-a`
session. `experiments/seeds/recovered-front.json` restores the verified Pareto front from those runs
as twelve independent roots. Every equation was re-fitted on the current exploration cohort
(`strict-holdout-v1`, symbfitrs, 10 starts, 5 ms per neuron per start) before being included; the
table below is that verification, not the original reported number. Harness drift is about
0.002 MSE, so differences below that are ties.

| Seed | Params | Complexity | Verified MSE | Provenance |
| --- | ---: | ---: | ---: | --- |
| recovered-front-1 | 6 | 6.60 | 2.851653 | current `linear-100` front |
| recovered-front-2 | 6 | 6.67 | 2.848339 | current `linear-100` front |
| recovered-front-3 | 6 | 6.68 | 2.839397 | current `linear-100` front |
| recovered-front-4 | 7 | 7.65 | 2.838084 | recovered `wide-a` (unreachable git blob) |
| recovered-front-5 | 7 | 7.70 | 2.836759 | current `linear-100` front |
| recovered-front-6 | 7 | 7.75 | 2.836065 | current `linear-100` front |
| recovered-front-7 | 9 | 9.59 | 2.835231 | recovered `wide-a` (unreachable git blob) |
| recovered-front-8 | 9 | 9.69 | 2.832840 | `experiments/symbfitrs-muse-session` |
| recovered-front-9 | 9 | 9.74 | 2.832140 | recovered `wide-a` (unreachable git blob) |
| recovered-front-10 | 11 | 11.77 | 2.827797 | current `linear-100` front |
| recovered-front-11 | 11 | 11.80 | 2.827552 | current `linear-100` front |
| recovered-front-12 | 12 | 12.75 | **2.824621** | old deleted `linear-100` best (`idea-26`, curious-tiger worktree) |

`recovered-front-12` is the equation that motivated the recovery:
`b + A1*exp(k1*(cos(theta-mu1)-1)*(1+s1*tanh(sin(theta-mu1))) + h1*sin(2*(theta-mu1)) + t1*sin(3*(theta-mu1))) + A2*exp(k2*(cos(theta-mu2)-1) + h2*sin(2*(theta-mu2)) + t2*sin(3*(theta-mu2)))`
recovered from an OpenCode session transcript after the old `results/runs/linear-100/wave.json` was
deleted. It verifies at 2.824621, below the current `linear-100` best of 2.825504 under the same
fit; its original reported value was 2.825453.

The mid-complexity gain is the larger one: at 9-10 parameters the pre-sweep front reached
2.8321-2.8328 where the current `linear-100` front has 2.8359.

Seed with
`--seed-ideas experiments/seeds/recovered-front.json`. `--spawn linear` cannot be combined with
seeds. Initial values in the file are per-parameter medians from the verification fit, so each root
starts near a good solution.

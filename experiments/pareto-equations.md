# Pareto equations from the frontier runs

Extracted on 15 Dec 2026 after the three frontier runs were stopped (linear-100 complete;
linear-1000 at 797/1000 and edgar-gaussian-1000 at 741/1000 were cancelled). The file keeps every
Pareto-front equation from those runs — text, initial values, node, probe, parameter count,
complexity, the recorded exploration MSE, and `refit_mse` from the canonical 10-start symbfitrs
refit on the exploration cohort (the refreshed `charts.json` values). The run data itself
(`wave.json`, `charts.json`, neuron curves, images, API logs) stays in the local gitignored
`results/` directory and is not committed.

| Run | Status | Episodes | Pareto points | Best recorded MSE | Best refit MSE |
| --- | --- | ---: | ---: | ---: | ---: |
| linear-100 | complete | 100/100 | 19 | 2.825911 | 2.830762 |
| linear-1000 | cancelled | 797/1000 | 36 | 2.824400 | 2.823934 |
| edgar-gaussian-1000 | cancelled | 741/1000 | 13 | 2.830699 | 2.827830 |

Reference refits computed by the same grid: double Gaussian 2.854306 (complexity 5.80) and
EDGAR paper model 2.838102 (complexity 11.74).

## Top equations by refit MSE

| Refit MSE | Recorded MSE | Run | Params | Complexity | Equation |
| ---: | ---: | --- | ---: | ---: | --- |
| 2.823934 | 2.825662 | linear-1000 | 11 | 11.73 | `b + A1*exp(k1*cos(mu-theta) + c1*cos(2*(mu-theta)) - s1*sin(mu-theta)*abs(sin(mu-theta))) + …` |
| 2.826031 | 2.827441 | linear-1000 | 10 | 10.76 | `b + A1*exp(k1*cos(mu-theta) + c*cos(2*(mu-theta)) - s1*sin(mu-theta)*abs(sin(mu-theta))) + …` |
| 2.827830 | 2.831849 | edgar-gaussian-1000 | 8 | 8.62 | `b + a1*exp(k1*cos(2*(theta-m)) + k2*cos(4*(theta-m)+phi4) + k0*cos(theta-m+phi1))` |
| 2.830762 | 2.836138 | linear-100 | 9 | 9.74 | `b+exp(c0+a*cos(theta)+d*sin(theta)+e*cos(2*theta)+f*sin(2*theta)+g*(a*cos(theta)+d*sin(theta))**3)` |
| 2.832488 | 2.835087 | edgar-gaussian-1000 | 7 | 7.65 | `b + a1*exp(k1*cos(2*(theta-m)) + k2*cos(4*(theta-m)) + k0*cos(theta-m-p))` |
| 2.832503 | 2.832905 | linear-1000 | 8 | 8.70 | `b + A1*exp((k1 + s1*tanh(sin(theta-mu)))*cos(theta-mu)) + …` |
| 2.832986 | 2.835082 | linear-1000 | 7 | 7.73 | `b+a*exp(k1*cos(theta-m-d)+k2*cos(2*(theta-m)-4*d)+k3*cos(3*(theta-m)-9*d))` |
| 2.834643 | 2.832214 | linear-1000 | 8 | 8.72 | `b + A1*exp(k1*cos(theta-mu) + s1*sin(theta-mu)**3) + …` (truncated here; full text in the JSONL) |

Recorded MSEs come from the run's own scoring (warm starts for nested candidates); the refit MSE
uses the declared initial values with the canonical 10-start protocol, so the two can differ by a
few 1e-3. Use `refit_mse` when comparing equations across runs; use `recorded_mse` for the number
the search actually saw.

## Where the curves come from

The earlier recovered pre-sweep front is tracked separately in `experiments/seeds/recovered-front.json`
(12 verified independent roots, with `experiments/seeds/recovered-front.md`); its best equation
verifies at 2.824621, slightly behind the 11-parameter linear-1000 refit above. The 5-parameter
equation reported from the deleted old linear-100 (`b + A1*exp(p*cos(theta-mu)) + A2*exp(-p*cos(theta-mu))`)
verifies at 2.851130 against the double Gaussian's 2.854306.

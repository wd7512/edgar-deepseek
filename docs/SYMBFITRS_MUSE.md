# symbfitrs and Muse in the knowledge frontier

The knowledge-frontier search now fits its equations with
[symbfitrs](https://github.com/wd7512/symbfitrs) 0.4.0 and can propose with Meta's
`muse-ember-1.1` through the Muse API. The EDGAR discovery loop keeps its JAX fitter because
upstream programs are arbitrary Python callables, not expressions; the frontier is where every
candidate is a symbolic expression, which is exactly what symbfitrs compiles.

## Fitting

`edgar_study/frontier/symbfit.py` translates a grammar equation to symbfitrs's language:

- `wrap(x)` becomes `2*atan(tan(x/2))`, the signed circular displacement.
- `a < b` (and `<=`) becomes `0.5 + 0.5*tanh(10*(b - a))`, the same soft cutoff the grammar
  evaluates; `>` and `>=` swap the operands.

Every start of the shared multistart protocol is fitted, and the winner is chosen by the
model's own float32 training error, not by symbfitrs's float64 loss: a float64 fit can find
parameter combinations with huge cancelling terms that collapse in the float32 scoring path.
Fits are also boxed within `10 * (|start| + 1)` plus the largest response magnitude of each
starting value, which keeps them in the region a starting value describes instead of drifting
to absurd widths and amplitudes.

Select it with `--fitter symbfitrs` (and `--fit-budget-ms` for the per-start budget). It is the
default fitter for `--provider muse`; the Go provider defaults to `lm-bounded`.

## Requested symbfitrs improvements

On 15 December 2026 we filed 11 issues with the `symbfitrs` developers.
[Version 0.4.0](https://pypi.org/project/symbfitrs/0.4.0/) shipped on
17 December. Nine requests are closed, including all five P0s. See the
[release check](#040-release-check) for the two open items and control probes.

| Priority | Issue | Requested change |
|---|---|---|
| P0 | [#269](https://github.com/wd7512/symbfitrs/issues/269) | Reproducible iteration and evaluation budgets without a deadline |
| P0 | [#270](https://github.com/wd7512/symbfitrs/issues/270) | Configurable convergence tolerances and precise stop reasons |
| P0 | [#271](https://github.com/wd7512/symbfitrs/issues/271) | Relative step limits alongside absolute parameter bounds |
| P0 | [#272](https://github.com/wd7512/symbfitrs/issues/272) | Per-job bounds so one neuron's response range does not set another's limits |
| P0 | [#273](https://github.com/wd7512/symbfitrs/issues/273) | Check predictions against output bounds between sampled angles |
| P1 | [#274](https://github.com/wd7512/symbfitrs/issues/274) | Check feasibility and report diagnostics for each start, building on [#183](https://github.com/wd7512/symbfitrs/issues/183) |
| P1 | [#275](https://github.com/wd7512/symbfitrs/issues/275) | Modulo with arbitrary positive periods |
| P1 | [#276](https://github.com/wd7512/symbfitrs/issues/276) | Log and bounded parameter transformations with results in physical units |
| P1 | [#277](https://github.com/wd7512/symbfitrs/issues/277) | Rank float64 fits by float32 training predictions |
| P2 | [#278](https://github.com/wd7512/symbfitrs/issues/278) | Allocate work adaptively across starts |
| P2 | [#279](https://github.com/wd7512/symbfitrs/issues/279) | Document circular and piecewise operations in the Python API |

### 0.4.0 release check

Checked the [tagged changelog](https://github.com/wd7512/symbfitrs/blob/v0.4.0/CHANGELOG.md),
issue states and published Python package on 2026-12-17. The project still
pinned 0.3.4 at the time. `uv run --with symbfitrs==0.4.0 pytest tests/unit/frontier/test_symbfit.py`
passed all three wrapper tests. Additional synthetic probes used the same
temporary override, without the recording.

- **#269–272:** `budget_ms=None`, `max_iterations` (accepted steps),
  `max_nfev` (evaluations), `ftol`, `xtol`, `gtol`, `reason`, `step_limit`
  and job-specific bounds are available. A two-step limit stopped after
  three evaluations; a two-evaluation limit stopped after one step.
  With `step_limit=0.25`, two Gaussian jobs with amplitude ceilings 1 and 3
  returned amplitudes 1 and 2 and identical work counts across one and two
  workers (11 and 7 evaluations respectively). This does not establish that
  200 accepted steps match 200 JAX iterations.
- **#273, #275–277, #279:** `validate_output_bounds` flagged an upper-limit
  violation of 0.5 at the peak. This is a separate sampled-grid check.
  `mod(-10,360)` gave 350 in a parameterised expression. Log and bounded
  logit transforms recovered the physical parameters `[2,1.2]` of
  `2*exp(-1.2*x*x)`. `rescore` returned both precisions per start; callers
  still choose the ranking. `compile` documents the piecewise primitives.
- **Open #274, #278:** 2-D starts now return losses and parameters (#183),
  but stop reasons describe the winner and evaluation counts aggregate
  starts. Full per-start feasibility, work and winner diagnostics and
  adaptive allocation are outstanding. Use one job per start for an audit.

**Control probes.** Compared float64 predictions and parameter Jacobians
against float32 JAX `jacfwd`. Over 361 evenly spaced angles including both
endpoints of [0, 2π], the three `frontier.seed.BASE_PROBES` gave maximum
absolute differences of 3.35e-6 (predictions) and 2.31e-5 (Jacobian), rounded
up, against `neuron_model_2_jax`.

For `paper_models.ai_model`, used `[4.1,0.2,2,0.6,0.5,1.1,0.8,0.45,2.3,1.6,0.21]`
in signature order, translating the clips, second-centre modulo, signed
`atan2(sin,cos)` distance and `where` widths directly. Adding ±0.001 rad
around both centres and both antipodes to the 361 points gave maximum
absolute differences of 6.83e-7 and 7.24e-6. At the four exact locations,
these rose to **0.00692 and 0.0618**. The largest prediction gap was at the
second antipode, where the signed distance switches sides and widths differ.

The project subsequently pinned 0.4.0 in `c015939`. The [paired solver
benchmark](discovery/SOLVERS.md) uses JAX to score both optimizers so that
the boundary convention is shared at selection and evaluation. The historical
time-budgeted frontier adapter above remains a separate protocol.

## Muse

`edgar_study/go_client.py`'s `ChatClient` speaks the OpenAI-compatible Muse API at
`https://api.meta.ai/v1` when constructed with `provider="muse"`, as the frontier runner does.
The key is read from `MUSE_API_KEY_FILE`, `MUSE_API_KEY`, or a dotenv file named by
`MUSE_DOTENV`. It is never written into a run.

```bash
export MUSE_DOTENV=$HOME/Repos/OpenFrontIO-Env/.env.local
uv run edgar frontier --output results/runs/example \
  --dataset data/gratings_drifting_GT1_2019_04_12_1.npy \
  --provider muse --model muse-ember-1.1 \
  --fitter symbfitrs --starts 10 --batches 6 --waves 30
```

`muse-ember-1.1` reasons by default; the frontier runner sends it `effort="low"`, the lowest
effort the API accepts.

## The long session

`scripts/frontier_session.sh` keeps a run alive until a UTC deadline, resumes it after a crash,
and every five minutes interprets new fitted equations with Muse
(`scripts/interpret_wave.py`), exports the equation families and the accuracy/complexity front
(`scripts/export_families.py`), and commits the experiment directory to the current branch.
Raw runs and API logs stay in the gitignored `results/`; `experiments/symbfitrs-muse-session/`
and `experiments/symbfitrs-muse-wide/` hold the committed families, interpretations and status
from the 14 Dec 2026 session runs.

## Fitting benchmark

`uv run edgar fitbench --fitters protocol,warm,symbfitrs,symbfitrs-warm --cells 64` on the
pinned recording (64 exploration cells, 16 nested equations), 14 Dec 2026:

| Fitter | Seconds | Violations | Mean regret | At best |
| --- | ---: | ---: | ---: | ---: |
| protocol (JAX, cold) | 23.9 | 181 of 1280 | 2.28% | 68% |
| warm (JAX, warm) | 14.7 | 2 of 1280 | 0.36% | 78% |
| symbfitrs (cold) | 3.2 | 349 of 1280 | 6.33% | 59% |
| symbfitrs-warm | 1.7 | 5 of 1280 | 0.82% | 72% |

Warm-started symbfitrs is 14x faster than the cold JAX protocol and 8.6x faster than warm JAX,
with a tenth of the cold protocol's parent-containment violations. Warm starts matter more for
symbfitrs than for JAX; the frontier fits with warm starts from parents after the first idea,
which is the regime the session runs in.

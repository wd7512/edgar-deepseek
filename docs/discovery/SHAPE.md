# Paper-model mechanisms and periodic probes

[Design and falsification criteria](DECISIONS.md#dec-g10--isolate-paper-model-shape-features--2026-12-16)
were frozen at `01f6edf`. All comparisons use the same 791 exploration cells
as [D4](D4.md). We cannot infer independent generalisation from this panel.

## Fixed-parameter interventions

**Unequal flanks consistently helped the intact paper fit match the recording.**
Equalising them increased spectral distance in all six comparisons. Moving
the second peak to the antipode had a much smaller effect. Free exponents
alone do not explain the advantage: setting both to 2 actually reduced
distance on the prespecified masks. That finding depends on which ranks
are included, and all seven edits increased mean held-out error on both
targets. These are interventions on fitted curves, not refits of simpler
models.

| Edit | Positive RMS seeds 0 / 1 / 2 | All RMS seeds 0 / 1 / 2 | Positive MSE | All MSE |
| --- | --- | --- | ---: | ---: |
| None | 0.407 / 0.366 / 0.440 | 0.408 / 0.477 / 0.464 | 2.841174 | 1.547808 |
| Equal flanks | 0.764 / 0.533 / 0.682 | 0.604 / 0.653 / 0.616 | 2.987690 | 1.626295 |
| Exponents 2 | 0.301 / 0.298 / 0.272 | 0.281 / 0.262 / 0.268 | 3.099332 | 1.639835 |
| Antipodal | 0.377 / 0.360 / 0.429 | 0.395 / 0.490 / 0.463 | 2.961700 | 1.617563 |
| Equal flanks + exponents 2 | 0.277 / 0.278 / 0.260 | 0.286 / 0.284 / 0.283 | 3.222833 | 1.707702 |
| Equal flanks + antipodal | 0.597 / 0.478 / 0.679 | 0.555 / 0.645 / 0.594 | 3.063496 | 1.672500 |
| Exponents 2 + antipodal | 0.286 / 0.281 / 0.258 | 0.273 / 0.260 / 0.263 | 3.206917 | 1.706588 |
| All three | 0.280 / 0.284 / 0.267 | 0.279 / 0.277 / 0.281 | 3.294297 | 1.753725 |

For the eight-way comparison, positive-response seeds 0 and 2 retained
39/39 ranks; seed 1 omitted rank 47. All-response seeds omitted ranks 47
and 48. Each column uses its own mask. Only complete columns compare the
entire window. Unequal flanks had a much smaller effect once the exponents
were set to 2, evidence of an interaction. The fully edited model still
has separate widths for each peak and inherits the paper fit's width
distribution. It is not the fitted double Gaussian control.

**Post-hoc sensitivity to rank selection.** Intersecting positive ranks across
both panels, both targets and all seeds removed ranks 35, 36, 47, 48 and 49.
Renormalising each spectrum on those 34 ranks gave:

| Edit | Positive RMS seeds 0 / 1 / 2 | All RMS seeds 0 / 1 / 2 |
| --- | --- | --- |
| None | 0.205 / 0.251 / 0.254 | 0.296 / 0.379 / 0.399 |
| Equal flanks | 0.263 / 0.339 / 0.348 | 0.401 / 0.475 / 0.519 |
| Exponents 2 | 0.300 / 0.289 / 0.276 | 0.267 / 0.244 / 0.269 |
| Antipodal | 0.205 / 0.264 / 0.268 | 0.303 / 0.401 / 0.409 |
| Split-9 | 0.386 / 0.485 / 0.512 | 0.447 / 0.569 / 0.617 |
| Manual 46 | 0.490 / 0.595 / 0.649 | 0.595 / 0.723 / 0.842 |

The exponent result reversed on positive responses. The flank result and
Split-9's advantage over Manual 46 persisted. A useful next test is to
refit models with independent peak widths and a shared flank asymmetry,
separating width flexibility from the exponent and centre-offset effects.
The test would fail to support this explanation if tying the flank widths
does not worsen spectral agreement after refitting.

The original spectra reproduced D4 exactly in all six runs; all stored
eigenvalues through rank 49 were finite despite matrix multiplication
warnings. To reproduce the extra MSE columns, evaluate each array from
`paper_ablation.variants` through `protocol.predict(ai_model, ...)` on
the held indices given by `protocol.split_trials` for its own training
cohort, averaging squared residuals within cells and then over cells.

## Periodic probes: a trade-off, not a joint improvement

**Split-9 moved closer to the recorded spectrum than Manual 46 in all six
comparisons, but lost predictive accuracy on both targets.** The paper model
was still closer in each comparison. All three probes had lower mean held-out
MSE than both controls on both targets. Only Round-8 had paired 95% intervals
below zero against both controls on both targets. Full tables:
[positive](SHAPE-positive.md) · [all](SHAPE-all.md) · [equations](shape-probes.json).

| Probe | Positive MSE | All MSE | Positive Δ vs Manual 46 [95% CI] | All Δ vs Manual 46 [95% CI] |
| --- | ---: | ---: | --- | --- |
| Cusp-8 | 2.831670 | 1.544353 | +0.009075 [0.005185, 0.013037] | +0.005930 [0.004359, 0.007464] |
| Round-8 | 2.830234 | 1.542084 | +0.007639 [0.003898, 0.011825] | +0.003660 [0.002263, 0.005122] |
| Split-9 | 2.836841 | 1.542551 | +0.014246 [0.009677, 0.019115] | +0.004127 [0.002579, 0.005616] |

Intervals resample paired cell errors with the D4 seed and 10,000 draws.
At eight parameters Cusp-8 was closer to the recording than Round-8 in
all six groupings. Their MSE difference (cusp minus rounded) was +0.001436
[−0.002393, +0.004993] on positive and +0.002269 [+0.000991, +0.003480]
on all responses. The abrupt change in slope helps one objective here but
does not explain the paper model's whole advantage.

| Matched RMS log distance | Positive seeds 0 / 1 / 2 | All seeds 0 / 1 / 2 |
| --- | --- | --- |
| Common ranks out of 39 | 36 / 34 / 37 | 34 / 34 / 35 |
| Paper | 0.237 / 0.251 / 0.291 | 0.296 / 0.379 / 0.413 |
| Manual 46 | 0.606 / 0.595 / 0.707 | 0.595 / 0.723 / 0.925 |
| Cusp-8 | 0.539 / 0.576 / 0.687 | 0.493 / 0.626 / 0.713 |
| Round-8 | 0.698 / 0.706 / 0.872 | 0.738 / 0.914 / 1.122 |
| Split-9 | 0.454 / 0.485 / 0.584 | 0.447 / 0.569 / 0.650 |

Partial ranks only. The six-model mask differs from D4's 22-model mask;
compare within columns. All saved eigenvalues through rank 49 were finite
despite matrix multiplication warnings. The recorded spectra and all three
reference model spectra reproduced D4 exactly. The 4,746 new fits had no
nonfinite, flat or out-of-band curves on the audit grid.

### Are the cusps peaks?

Not necessarily. At `θ = r` or `r + π`, let `s = cos(θ−r)` and let `g`
be the derivative of the smooth exponent `a cos(θ−p) + k cos(2θ−q)`.
The one-sided slopes give a strict peak when
`sign(c)(h + s d) > |g|` and a trough when this quantity is below `−|g|`
(`d = 0` for Cusp-8). In a post-hoc check, 471 positive-target Cusp-8
cells and 515 Split-9 cells had at least one such peak. On all responses
the counts were 422 and 511. Of 1,582 Split-9 sites on the latter target,
757 were peaks, 155 troughs and 670 neither by this criterion. The
coefficient alone is not a measure of biological peak sharpness.

## What the fitted peaks contribute

The paper equation adds two peaks, each with its own amplitude, left and
right widths and exponent. For wrapped signed distance `u` the contribution
is `A exp(−0.5 (|u|/w_side)^p)`. A positive-amplitude peak has an unbounded
one-sided derivative at its centre for `0 < p < 1`. The fitted numbers of
such peaks were 194 first and 261 second peaks on positive responses, and
157 first and 251 second peaks on all responses. These counts can overlap
within a cell. The median absolute displacement of the second centre from
the antipode was 9.24° and 9.53°, respectively.

**A different discontinuity can occur opposite the peak.** At the wrap from
π to −π the two flank widths can give different limiting responses. The
larger of the two individual peak jumps per cell had a median of 0.0000097
and maximum of 0.543 on positive responses; on all responses the median was
0.0000011 and maximum 0.263. These are component limits, not generally the
jump of the sum if both seams coincide. Checking only 0 versus 2π misses
seams at other angles. Equalising widths removes these jumps **and** changes
peak shape, so its effect cannot be attributed to either mechanism alone.

### Fourier energy is not spectral agreement

Fraction of centred angular variance in Fourier harmonics 6 and above on
256 bin centres. The last two columns give the fraction of that energy
contributed by the eight largest contributors for each model.

| Fit | Positive | All | Top eight, positive | Top eight, all |
| --- | ---: | ---: | ---: | ---: |
| Paper | 14.25% | 13.52% | 4.87% | 6.93% |
| Manual 46 | 13.04% | 12.27% | 5.14% | 5.85% |
| Manual 47 | 13.01% | 12.20% | 5.24% | 5.71% |
| Manual 39 | 11.93% | 11.43% | 5.62% | 6.03% |

At 2,048 bin centres the paper fractions were 14.24% and 13.47%.
Replacing the fitted exponents by 2 at fixed widths **increased** the
256-bin fractions to 22.00% and 19.66%. This intervention changes effective
peak widths too: the one-sided half-height distance is
`w (2 log 2)^(1/p)` where reached before the antipode. A post-hoc attempt
to preserve those distances by multiplying widths by
`(2 log 2)^(1/p − 1/2)` gave 22.29% and 19.68%. The paper width floor
prevented exact matching for 116 and 78 of the 3,164 flanks. This is not
equivalent to refitting a Gaussian model.

The increase in absolute high-harmonic variance was concentrated in cells
with at least one positive-amplitude peak with `p < 1`. Summing their
individual changes and dividing by the net change across all 791 cells
gives 89% on positive responses (385 cells) and 88% on all responses
(351 cells). This post-hoc decomposition uses the fixed-width intervention.

## Reproduce the probe panel

Use the complete D3-A and D4 all-response outputs. Run from the repository
root in a fresh output location. The reference fits retain their original
provenance; the combined panel records their source commit separately.

```python
import json
from pathlib import Path
from edgar_study.frontier import all_trials, compare, curve_audit, geometry_report, geometry_run, refit

base = Path("results/discovery")
dataset = Path("data/gratings_drifting_GT1_2019_04_12_1.npy")
primary = json.loads((base / "d3-a-5c7b04b/summary.json").read_text())
secondary = json.loads((base / "d4-all-a316b70/summary.json").read_text())
recording = all_trials.load(primary, dataset)
probes = json.loads(Path("docs/discovery/shape-probes.json").read_text())
sha = refit._git_sha(Path.cwd())
for label, source, training in [
    ("positive", primary, refit._load_exploration(dataset, Path.cwd())),
    ("all", secondary, recording),
]:
    out = base / f"shape-{label}-{sha[:7]}"
    up, cohort, digest, ids = training
    old = source["protocol"]
    assert old["dataset_sha256"] == digest and old["cell_ids"] == ids
    protocol = dict(old, git_sha=sha, reference_git_sha=old["git_sha"])
    specs = [s for s in compare._specs(up, probes) if s.name in probes]
    fresh = refit.fit_all(specs, cohort, out, protocol, probes)
    refs = {n: source["models"][n] for n in ("double_gaussian", "paper_equation", "manual-46")}
    panel = dict(
        fresh,
        models={**refs, **fresh["models"]},
        shortlist={"manual-46": source["shortlist"]["manual-46"], **probes},
    )
    (out / "panel.json").write_text(json.dumps(panel, allow_nan=False))
    audit = curve_audit.audit(panel, *training)
    (out / "audit.json").write_text(json.dumps(audit, allow_nan=False))
    runs = []
    for seed in range(3):
        run = geometry_run.run(panel, *recording, seed=seed)
        (out / f"geometry-{seed}.json").write_text(json.dumps(run, allow_nan=False))
        runs.append(run)
    (out / "report.md").write_text(geometry_report.render(panel, audit, runs))
```

## Reproduce the fixed-parameter interventions

Run this block independently. Use `VECLIB_MAXIMUM_THREADS=1` for both
blocks. `paper_ablation.seam_jumps` takes the original fitted parameter
matrix and its ordered names; reduce over the two components by row maximum.

```python
import json
from pathlib import Path
from edgar_study.frontier import all_trials, mechanisms, refit

base = Path("results/discovery")
dataset = Path("data/gratings_drifting_GT1_2019_04_12_1.npy")
primary = json.loads((base / "d3-a-5c7b04b/summary.json").read_text())
secondary = json.loads((base / "d4-all-a316b70/summary.json").read_text())
recording = all_trials.load(primary, dataset)
out = base / ("mechanisms-" + refit._git_sha(Path.cwd())[:7])
out.mkdir()
for label, source in [("positive", primary), ("all", secondary)]:
    runs = []
    for seed in range(3):
        result = mechanisms.run(source, *recording, seed=seed)
        (out / f"{label}-{seed}.json").write_text(json.dumps(result, allow_nan=False))
        assert len(result["models"]) == 8
        assert all("error" not in model for model in result["models"].values())
        runs.append(result)
    comparisons = mechanisms.compare_runs(runs)
    (out / f"{label}.json").write_text(json.dumps(comparisons, allow_nan=False))
```

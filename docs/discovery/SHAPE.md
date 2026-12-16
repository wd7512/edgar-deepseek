# Paper-model mechanisms and periodic probes

[Design and falsification criteria](DECISIONS.md#dec-g10--isolate-paper-model-shape-features--2026-12-16)
were frozen at `01f6edf`. All comparisons use the same 791 exploration cells
as [D4](D4.md). We cannot infer independent generalisation from this panel.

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

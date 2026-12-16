# Periodic two-peak refits

## Results

**Shared asymmetry helped after refitting.** In all three pairs it lowered
mean held-out error on both targets and reduced matched spectral distance
in all 18 pair-by-target-by-seed comparisons. All directions survived
using the same 34 ranks throughout. This meets the directional criterion
in G11. Only skew-p8 versus chord-p7 had paired 95% intervals below zero
on both targets. The three seeds vary repeat assignment on one recording.

Full paired intervals, shape and spectral tables: [positive responses](CHORD-positive.md)
and [all responses](CHORD-all.md). The 9,492 new fits used `c3ff6ab`.

| Model | Parameters | Positive MSE | All MSE | Negative curves, positive / all |
| --- | ---: | ---: | ---: | ---: |
| Double Gaussian | 5 | 2.854305 | 1.558395 | 0 / 0 |
| Paper | 11 | 2.841174 | 1.547808 | 0 / 0 |
| Manual 46 | 10 | 2.822595 | 1.538424 | 6 / 59 |
| Split-9 | 9 | 2.836841 | 1.542551 | 15 / 64 |
| chord-6 | 6 | 2.854339 | 1.559252 | 12 / 50 |
| skew-7 | 7 | 2.849500 | 1.553531 | 29 / 72 |
| chord-p7 | 7 | 2.854833 | 1.558745 | 6 / 26 |
| skew-p8 | 8 | 2.848003 | 1.550645 | 14 / 80 |
| chord-po8 | 8 | 2.848345 | 1.551074 | 10 / 43 |
| skew-po9 | 9 | 2.847552 | 1.546169 | 16 / 70 |

**Skew-po9 was closest to the recording on every matched mask**, with
two fewer parameters than the paper equation. The margins on all responses
were small. Positive seeds retained 36, 34 and 37 of 39 ranks; all-response
seeds retained 34, 34 and 35. Below are RMS log distances on their common
intersection (11–34 and 37–46), not the full window.

| Model | Positive seeds 0 / 1 / 2 | All seeds 0 / 1 / 2 |
| --- | --- | --- |
| Paper | 0.20496 / 0.25110 / 0.25373 | 0.29561 / 0.37876 / 0.39889 |
| skew-po9 | 0.18319 / 0.23577 / 0.23538 | 0.29092 / 0.37843 / 0.39833 |
| Manual 46 | 0.48991 / 0.59488 / 0.64876 | 0.59512 / 0.72254 / 0.84222 |

**Prediction remains unresolved against the paper model.** Skew-po9 minus
paper was +0.006378 [−0.000217, +0.014553] on positive responses and
−0.001639 [−0.007522, +0.001952] on all responses. It beat paper in 404
and 405 of 791 cells, respectively. Manual 46 retained lower MSE on both.

For a post-hoc influence check, omit the cell with the largest absolute
paired MSE difference on each target. On positive responses omitting 13490
reduced the difference to +0.004150. On all responses omitting 9746
reversed it to +0.000784 (that cell alone scored 1.6084 versus paper's
3.5237). Recomputing `population.empirical` and `population.matched` on
the corresponding 790 rows without refitting, then comparing on the same
34 ranks, still favoured skew-po9 in all six cases. All primary tables
retain every cell.

The 7,200-point grid found no flat, nonfinite or guard-band failures.
The guard allows negative responses: skew-po9 reached −0.443 on the
all-response grid. This limits its interpretation as a firing rate.
Its expanded grammar score was 9.894 against Split-9's 9.591, so equal
parameter counts hide extra structure. Despite matrix multiplication
warnings, all saved eigenvalues through rank 49 were finite and the
recording and four reference spectra reproduced G10 exactly.

## Frozen design

[DEC-G11](DECISIONS.md#dec-g11--refit-paired-periodic-flanks--2026-12-16)
follows the [fixed-parameter interventions](SHAPE.md). Each response is
`b + a1 F(θ−m,w1) + a2 F(θ−m−π−u,w2)` with

```text
D(t,w) = (4 sin²(t/2) + 10⁻⁸) / (w² + 10⁻⁴)
F(t,w) = exp(−0.5 [D(t,w) exp(−2 tanh(s) tanh(5 sin t))]^(1 + 0.75 tanh(z)))
```

The chord length replaces wrapped distance. The skew multiplier is smooth,
periodic and identical at ±π. The width floor is 0.01 in chord units.
The positive numerator floor keeps the power derivative finite at the
centre. The approximate distance exponent away from that floor ranges
from 0.5 to 3.5. Width signs are redundant, and neither nonnegative rates
nor exactly two local maxima are guaranteed. This family tests prediction
and geometry, not a mechanistic firing-rate law.

| Symmetric | Shared skew | Free parameters beyond m, b, a1, a2, w1, w2 |
| --- | --- | --- |
| chord-6 | skew-7 | none / s |
| chord-p7 | skew-p8 | z / z, s |
| chord-po8 | skew-po9 | z, u / z, u, s |

Omitted parameters are zero. The primary comparisons run across each row.
Secondary comparisons add a shared shape exponent and then a centre offset.
Use both controls, Manual 46 and Split-9 as references. Compare within each
target and seed on common positive ranks 11–49 across all ten models.
Use the same exploration-only [G9 protocol](PROTOCOL.md#d4-three-comparisons):
791 cells, ten starts, 200 iterations, seeds 0–2 for repeat assignment.
Start `s`, `z` and `u` at zero. Fit and audit each target separately, then
evaluate both on the same all-response recording.

## Reproduction

Start with the D3-A summary and both [G10 panels](SHAPE.md#reproduce-the-probe-panel).
Use a fresh output directory, `VECLIB_MAXIMUM_THREADS=1` and `uv run python`
from the repository root.

```python
import json
from pathlib import Path
from edgar_study.frontier import all_trials, chord, curve_audit, geometry_run, refit

base = Path("results/discovery")
dataset = Path("data/gratings_drifting_GT1_2019_04_12_1.npy")
primary = json.loads((base / "d3-a-5c7b04b/summary.json").read_text())
recording = all_trials.load(primary, dataset)
sha = refit._git_sha(Path.cwd())
refs = ("double_gaussian", "paper_equation", "manual-46", "split-9")
for label, training in [("positive", refit._load_exploration(dataset, Path.cwd())), ("all", recording)]:
    source = json.loads((base / f"shape-{label}-01f6edf/panel.json").read_text())
    old = source["protocol"]
    assert old["dataset_sha256"] == training[2] and old["cell_ids"] == training[3]
    assert ("response_target" in old) == (label == "all")
    protocol = dict(old, git_sha=sha, split9_git_sha=old["git_sha"], chord_start="paper-training")
    out = base / f"chord-{label}-{sha[:7]}"
    fresh = refit.fit_all(chord.specs(), training[1], out, protocol, chord.proposals())
    panel = dict(
        fresh,
        models={**{n: source["models"][n] for n in refs}, **fresh["models"]},
        shortlist={**{n: source["shortlist"][n] for n in refs[2:]}, **fresh["shortlist"]},
    )
    (out / "panel.json").write_text(json.dumps(panel, allow_nan=False))
    audit = curve_audit.audit(panel, *training)
    (out / "audit.json").write_text(json.dumps(audit, allow_nan=False))
    for seed in range(3):
        run = geometry_run.run(panel, *recording, seed=seed)
        (out / f"geometry-{seed}.json").write_text(json.dumps(run, allow_nan=False))
```

For the paired tables and the fixed-mask check, continue with the same
`base` and `sha`. The additional grid readout counts curves with any
negative predicted value (no clipping, exclusion or penalty). The grammar
complexity score counts the written expression including repeated constants;
it is not available for the two controls.

```python
import numpy as np
from edgar_study.frontier import compare, complexity, flank_report, geometry_report, spectra

windows = []
for label in ("positive", "all"):
    out = base / f"chord-{label}-{sha[:7]}"
    panel = json.loads((out / "panel.json").read_text())
    audit = json.loads((out / "audit.json").read_text())
    runs = [json.loads((out / f"geometry-{i}.json").read_text()) for i in range(3)]
    report = flank_report.render(panel, runs) + "\n\n" + geometry_report.render(panel, audit, runs)
    (out / "report.md").write_text(report)
    grid = np.arange(7200) * (2 * np.pi / 7200)
    for spec in compare._specs(recording[0], panel["shortlist"]):
        row = panel["models"][spec.name]
        values = geometry_run._evaluate(spec.model, row["fitted_params"], grid)
        proposal = panel["shortlist"].get(spec.name)
        score = complexity.complexity(proposal["equation"], len(spec.names)) if proposal else None
        print(label, spec.name, score, (values.min(axis=1) < 0).sum(), values.min())
    for run in runs:
        models = {n: m["matched"] for n, m in run["models"].items()}
        arrays = {
            n: np.asarray(m["eigenvalues"][10:49], float) for n, m in dict(models, data=run["data"]).items()
        }
        windows.append(arrays)
mask = np.all([np.isfinite(x) & (x > 0) for w in windows for x in w.values()], axis=0)
print(np.arange(11, 50)[mask])
for window in windows:
    models = {n: x[mask] for n, x in window.items() if n != "data"}
    result = spectra.compare_spectra(window["data"][mask], models, minimum_coverage=1)
    print(result["rms_log_difference"])
```

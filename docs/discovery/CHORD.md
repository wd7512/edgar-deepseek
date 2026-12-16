# Periodic two-peak refits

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

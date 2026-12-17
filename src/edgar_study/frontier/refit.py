"""Refit the legacy Pareto shortlist on the exploration cells under one pinned protocol.

The shortlist is rebuilt from the tracked journals in a verified snapshot: non-control rows are
ranked by their legacy refit MSE at their recomputed complexity, and the Pareto front is kept.
Both controls and every shortlisted candidate are then fitted sequentially, checkpointing
``summary.json`` atomically after each fit so an interrupted pilot keeps every finished model.
Only the exploration cohort of the pinned ``strict-holdout-v1`` split is touched.
"""

import argparse
import contextlib
import hashlib
import json
import logging
import os
import tempfile
import time
from pathlib import Path

import numpy as np

from edgar_study import fitting
from edgar_study.datasets import (
    DISCOVERY_PARTITION_SEED,
    TRIAL_SEED,
    load_dataset,
    prepare,
)
from edgar_study.engine import git_sha as _git_sha
from edgar_study.frontier import benchmark, compare
from edgar_study.frontier.complexity import complexity, pareto_front
from edgar_study.frontier.journals import replay
from edgar_study.frontier.protocol import GUARD, JITTER, RELATIVE_STEP
from edgar_study.upstream import import_upstream

log = logging.getLogger(__name__)

EXPECTED_CELLS = 791
STARTS = 10
MAX_ITER = 200
SEED = 0
DATASET_PROTOCOL = "strict-holdout-v1"
COHORT = "exploration"
SNAPSHOT_DEFAULT = Path("results/discovery/legacy-167d0e0")
HASHES_RELATIVE = Path("docs/discovery/legacy-167d0e0.sha256")
JOURNALS = (("manual", "manual-trials.jsonl"), ("pareto", "pareto-equations.jsonl"))


def _repo_root():
    return Path(__file__).resolve().parents[3]


def _expected_hashes(path):
    expected = {}
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) < 2:
            raise ValueError(f"Malformed hash entry in {path}: {line!r}")
        expected[parts[1].lstrip("*")] = parts[0].lower()
    return expected


def _verify_hashes(snapshot, hashes_path=None):
    snapshot = Path(snapshot)
    resolved = hashes_path or _repo_root() / HASHES_RELATIVE
    expected = _expected_hashes(resolved)
    for _source, filename in JOURNALS:
        relative = f"experiments/{filename}"
        if relative not in expected:
            raise ValueError(f"{resolved} has no hash for {relative}.")
        actual = hashlib.sha256((snapshot / relative).read_bytes()).hexdigest()
        if actual != expected[relative]:
            raise ValueError(f"{relative} sha256 mismatch: expected {expected[relative]}, got {actual}.")
    return resolved


def shortlist(snapshot, hashes_path=None):
    """The legacy Pareto front, keyed ``manual-<line>`` / ``pareto-<line>``, from a verified snapshot."""
    snapshot = Path(snapshot)
    _verify_hashes(snapshot, hashes_path)
    rows = []
    for source, filename in JOURNALS:
        rows.extend(replay(snapshot / "experiments" / filename, source))
    internal = []
    for row in rows:
        if row.get("control"):
            continue
        observations = {item["label"]: item["value"] for item in row["observations"]}
        entry = {
            "source_record_id": row["source_record_id"],
            "equation": row["equation"],
            "initial": dict(row["initial"]),
            "complexity": float(complexity(row["equation"], row["parameters"])),
            "legacy_refit_mse": float(observations["refit"]),
        }
        if "recorded" in observations:
            entry["recorded_mse"] = float(observations["recorded"])
        internal.append(
            {
                **entry,
                "mse": entry["legacy_refit_mse"],
                "_key": f"{row['source']}-{row['source_line']}",
            }
        )
    chosen = {}
    for item in pareto_front(internal):
        chosen[item["_key"]] = {key: value for key, value in item.items() if key not in ("mse", "_key")}
    return chosen


def _write_summary(output, payload):
    output = Path(output)
    target = output / "summary.json"
    descriptor, temporary = tempfile.mkstemp(dir=output, prefix=".summary-", suffix=".tmp")
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, target)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(temporary)
        raise


def _protocol(dataset_sha256, cell_ids, git_sha, snapshot):
    return {
        "protocol": "native",
        "fitter": "lm-bounded",
        "guarded": GUARD,
        "guard_points": fitting.GUARD_POINTS,
        "relative_step": RELATIVE_STEP,
        "max_step": fitting.LM_BOUNDED_MAX_STEP,
        "tolerance": fitting.LM_BOUNDED_TOLERANCE,
        "starts": STARTS,
        "max_iter": MAX_ITER,
        "seed": SEED,
        "jitter": JITTER,
        "trial_seed": TRIAL_SEED,
        "discovery_partition_seed": DISCOVERY_PARTITION_SEED,
        "dataset_protocol": DATASET_PROTOCOL,
        "cohort": COHORT,
        "dataset_sha256": dataset_sha256,
        "git_sha": git_sha,
        "cells": len(cell_ids),
        "cell_ids": [int(cell) for cell in cell_ids],
        "snapshot": str(snapshot),
    }


def fit_all(specs, cohort, output, protocol, candidates, *, fit_fn=None, expected_cells=EXPECTED_CELLS):
    """Fit every spec sequentially, checkpointing ``summary.json`` after each fit."""
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    cells = len(cohort[0])
    if cells != expected_cells:
        raise ValueError(f"Expected {expected_cells} exploration cells, got {cells}.")
    if fit_fn is None:
        fit_fn = benchmark.fit
    specs = list(specs)
    models = {}
    summary = {"models": models, "protocol": protocol, "shortlist": candidates}
    output.mkdir(parents=True)
    _write_summary(output, summary)
    started_all = time.perf_counter()
    for index, spec in enumerate(specs, 1):
        log.info("[%d/%d] fitting %s", index, len(specs), spec.name)
        started = time.perf_counter()
        try:
            row = dict(fit_fn(spec, cohort, starts=STARTS, max_iter=MAX_ITER, seed=SEED))
        except Exception as exc:
            row = {"kind": spec.kind}
            if getattr(spec, "names", None) is not None:
                row["parameters"] = len(spec.names)
            row["error"] = str(exc)
        row.setdefault("kind", spec.kind)
        seconds = time.perf_counter() - started
        models[spec.name] = row
        _write_summary(output, summary)
        if "error" in row:
            log.info("[%d/%d] %s failed in %.3f s: %s", index, len(specs), spec.name, seconds, row["error"])
        else:
            log.info("[%d/%d] %s done in %.3f s", index, len(specs), spec.name, seconds)
    log.info(
        "Refitted %d models in %.3f s; wrote %s",
        len(models),
        time.perf_counter() - started_all,
        output / "summary.json",
    )
    return summary


def _load_exploration(dataset, upstream_root):
    upstream = import_upstream(Path(upstream_root).resolve())
    response, angles, sha256 = load_dataset(dataset, upstream["utils"].extract_stimulus_related_response)
    x, y, groups, indices = prepare(response, angles, DATASET_PROTOCOL)
    rows = compare.cohort_rows(groups, COHORT)
    cohort = (np.asarray(x)[rows], np.asarray(y)[rows])
    cell_ids = [int(cell) for cell in np.asarray(indices["eligible_cell_ids"])[rows].tolist()]
    return upstream, cohort, sha256, cell_ids


def run(args):
    """Refit both controls and the legacy shortlist on the exploration cells into a new directory."""
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    snapshot = Path(args.snapshot)
    candidates = shortlist(snapshot)
    upstream_root = Path(getattr(args, "upstream", Path(".")))
    upstream, cohort, dataset_sha256, cell_ids = _load_exploration(Path(args.dataset), upstream_root)
    if len(cell_ids) != EXPECTED_CELLS:
        raise ValueError(f"Expected {EXPECTED_CELLS} exploration cells, got {len(cell_ids)}.")
    specs = compare._specs(upstream, candidates)
    protocol = _protocol(dataset_sha256, cell_ids, _git_sha(_repo_root()), snapshot)
    return fit_all(specs, cohort, output, protocol, candidates)


def build_parser():
    """The command-line parser for ``python -m edgar_study.frontier.refit``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, default=SNAPSHOT_DEFAULT)
    parser.add_argument("--upstream", type=Path, default=Path("."))
    return parser


def main(argv=None):
    """Run the refit pilot from the command line."""
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    run(args)


if __name__ == "__main__":
    main()

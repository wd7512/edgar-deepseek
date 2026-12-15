"""Refit the frozen shortlist on every recorded trial of the exploration cells.

The cells, dataset digest and shortlist are pinned to a primary D3-A summary
through ``load``. Only the response target changes: every recorded trial,
including zeros, is kept, while each cell keeps the D3 scale set by
``100 * response / ||response||`` over its first floor(0.4 * N) positive
responses.
"""

from pathlib import Path

import jax.numpy as jnp
import numpy as np

from edgar_study.datasets import load_dataset, prepare
from edgar_study.frontier import compare, refit
from edgar_study.upstream import import_upstream

RESPONSE_TARGET = "all-trials-d3-scale"


def build_cohort(response, angles, cell_ids, scale_trial_ids):
    """Return float32 ``(angles, responses)`` for `cell_ids` on every recorded trial.

    The shared angles are broadcast to ``(cells, trials)``. Responses include
    zeros; each row is scaled by the L2 norm of its responses at
    `scale_trial_ids`, matching ``datasets.prepare``.
    """
    response = np.asarray(response)
    angles = np.asarray(angles)
    cell_ids = np.asarray(cell_ids)
    scale_trial_ids = np.asarray(scale_trial_ids)
    if response.ndim != 2:
        raise ValueError(f"response must be two-dimensional, got shape {response.shape}.")
    if angles.shape != (response.shape[1],):
        raise ValueError(
            f"angles must have one value per trial, got shape {angles.shape} "
            f"for response shape {response.shape}."
        )
    if cell_ids.ndim != 1:
        raise ValueError(f"cell_ids must be one-dimensional, got shape {cell_ids.shape}.")
    if (
        scale_trial_ids.ndim != 2
        or scale_trial_ids.shape[0] != cell_ids.shape[0]
        or scale_trial_ids.shape[1] < 1
    ):
        raise ValueError(
            f"scale_trial_ids must have one row per selected cell and at least one "
            f"column, got shape {scale_trial_ids.shape} for {cell_ids.shape[0]} cells."
        )
    if not (np.isfinite(response).all() and np.isfinite(angles).all()):
        raise ValueError("response and angles must contain only finite values.")

    scale = response[cell_ids[:, None], scale_trial_ids]
    norms = jnp.linalg.norm(jnp.asarray(scale, dtype=jnp.float32), axis=1, keepdims=True)
    norms = np.asarray(norms)
    if not np.isfinite(norms).all() or (norms <= 0).any():
        raise ValueError("D3 scale responses must have a positive finite L2 norm for every cell.")

    y = jnp.asarray(100 * jnp.asarray(response[cell_ids], dtype=jnp.float32) / norms, dtype=jnp.float32)
    x = jnp.asarray(
        jnp.broadcast_to(jnp.asarray(angles, dtype=jnp.float32), (cell_ids.shape[0], response.shape[1])),
        dtype=jnp.float32,
    )
    return x, y


def _primary_protocol(primary):
    if not isinstance(primary, dict):
        raise ValueError("primary must be a summary mapping.")
    protocol = primary.get("protocol")
    if not isinstance(protocol, dict):
        raise ValueError("primary must be a summary mapping with a protocol mapping.")
    return protocol


def _primary_shortlist(primary):
    if not isinstance(primary, dict):
        raise ValueError("primary must be a summary mapping.")
    shortlist = primary.get("shortlist")
    if not isinstance(shortlist, dict):
        raise ValueError("primary must be a summary mapping with a shortlist mapping.")
    return shortlist


def load(primary: dict, dataset: Path):
    """Load the all-trials exploration cohort pinned to a primary D3-A summary.

    Returns ``(upstream, (x, y), digest, cell_ids)`` in the same order as
    ``refit._load_exploration``. The dataset digest, ordered exploration cell
    ids, cohort and dataset protocol, and frozen shortlist are verified
    against `primary` before any cohort is built.
    """
    protocol = _primary_protocol(primary)
    shortlist = _primary_shortlist(primary)
    upstream = import_upstream(refit._repo_root())
    response, angles, digest = load_dataset(
        Path(dataset), upstream["utils"].extract_stimulus_related_response
    )
    _prepared_x, _prepared_y, groups, indices = prepare(response, angles, refit.DATASET_PROTOCOL)
    rows = compare.cohort_rows(groups, refit.COHORT)
    eligible_cell_ids = np.asarray(indices["eligible_cell_ids"])
    cell_ids = [int(cell) for cell in eligible_cell_ids[rows].tolist()]

    if digest != protocol.get("dataset_sha256"):
        raise ValueError(
            f"dataset digest mismatch: primary protocol has "
            f"{protocol.get('dataset_sha256')!r}, loaded dataset has {digest!r}."
        )
    if protocol.get("cohort") != refit.COHORT:
        raise ValueError(f"primary protocol cohort must be {refit.COHORT!r}, got {protocol.get('cohort')!r}.")
    if protocol.get("dataset_protocol") != refit.DATASET_PROTOCOL:
        raise ValueError(
            f"primary protocol dataset_protocol must be {refit.DATASET_PROTOCOL!r}, "
            f"got {protocol.get('dataset_protocol')!r}."
        )
    try:
        primary_cell_ids = [int(cell) for cell in protocol.get("cell_ids", [])]
    except (TypeError, ValueError):
        primary_cell_ids = None
    if primary_cell_ids != cell_ids:
        raise ValueError("primary protocol cell_ids do not match the loaded exploration cell_ids.")
    if shortlist != refit.shortlist(refit.SNAPSHOT_DEFAULT):
        raise ValueError("primary shortlist does not match the frozen shortlist.")
    if len(cell_ids) != refit.EXPECTED_CELLS:
        raise ValueError(f"Expected {refit.EXPECTED_CELLS} exploration cells, got {len(cell_ids)}.")

    cohort = build_cohort(response, angles, cell_ids, np.asarray(indices["recording_trial_ids"])[rows])
    return upstream, cohort, digest, cell_ids


def run(primary: dict, dataset: Path, output: Path):
    """Fit both controls and the frozen shortlist on all recorded trials into a new directory."""
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    primary_protocol = _primary_protocol(primary)
    candidates = _primary_shortlist(primary)
    upstream, cohort, digest, cell_ids = load(primary, dataset)
    specs = compare._specs(upstream, candidates)
    protocol = refit._protocol(digest, cell_ids, refit._git_sha(refit._repo_root()), refit.SNAPSHOT_DEFAULT)
    protocol["response_target"] = RESPONSE_TARGET
    protocol["n_trials"] = int(np.asarray(cohort[0]).shape[1])
    protocol["parent_git_sha"] = primary_protocol.get("git_sha")
    return refit.fit_all(specs, cohort, output, protocol, candidates)

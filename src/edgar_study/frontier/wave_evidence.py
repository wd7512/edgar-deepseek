"""Read-only replay of exploration evidence from a version 4 frontier wave."""

import hashlib
import json
import math
from pathlib import Path

from edgar_study.frontier.identity import SCHEMA_VERSION, fingerprint

_WAVE_VERSION = 4
_KIND = "wave_source_observation"
_COMPLETE_WAVE_STATUSES = frozenset({"complete", "exploration_complete"})


def _finite_number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return isinstance(value, int) or math.isfinite(value)


def _text(value):
    return value if isinstance(value, str) else None


def _initials(source):
    initial = source.get("initial")
    if not isinstance(initial, dict):
        return None
    pairs = []
    for name, value in initial.items():
        if not isinstance(name, str) or not _finite_number(value):
            return None
        pairs.append([name, value])
    return pairs


def _parents(value):
    if not isinstance(value, list):
        return []
    return [parent for parent in value if isinstance(parent, str)]


def _exploration_mse(status, metrics):
    if status != "fitted" or not isinstance(metrics, dict):
        return None
    mse = metrics.get("mse")
    return mse if _finite_number(mse) else None


def _observation(
    *,
    source_sha256,
    location,
    wave_status,
    complete,
    status,
    node,
    batch,
    index,
    equation,
    initials,
    parents,
    exploration_mse,
):
    common = {
        "schema_version": SCHEMA_VERSION,
        "observation_id": fingerprint(
            _KIND,
            {"location": location, "source_sha256": source_sha256},
        ),
        "source_sha256": source_sha256,
        "location": location,
        "run_id": None,
        "candidate_id": None,
        "attempt_id": None,
        "wave_status": wave_status,
        "complete": complete,
    }
    return {
        **common,
        "status": status,
        "node": node,
        "batch": batch,
        "index": index,
        "equation": equation,
        "initials": initials,
        "parents": list(parents),
        "exploration_mse": exploration_mse,
    }


def replay_wave(path: Path) -> list[dict]:
    """Project seed roots and episode candidates from a local version 4 wave file.

    Every recorded attempt is kept in source order, including repeated, invalid and
    failed-fit candidates. The wave's own `status` is preserved separately as
    `wave_status`; a checkpoint is complete only when that status is `complete` or
    `exploration_complete` and there is no `active_probe`. No attempt is invented for
    an in-flight batch. Only the allowlisted fields in each observation are copied;
    prompts, raw replies, other cohorts and arbitrary payloads are ignored. Scientific
    run, candidate and attempt identities are unknown in this format and are reported
    as None rather than derived.
    """
    raw = Path(path).read_bytes()
    wave = json.loads(raw)
    version = wave.get("version") if isinstance(wave, dict) else None
    if isinstance(version, bool) or not isinstance(version, int) or version != _WAVE_VERSION:
        raise ValueError(f"unsupported wave version: {version!r}")

    source_sha256 = hashlib.sha256(raw).hexdigest()
    wave_status = _text(wave.get("status"))
    complete = wave_status in _COMPLETE_WAVE_STATUSES and wave.get("active_probe") is None
    rows = []

    config_raw = wave.get("config")
    config = config_raw if isinstance(config_raw, dict) else {}
    seed_ideas_raw = config.get("seed_ideas")
    seed_ideas = seed_ideas_raw if isinstance(seed_ideas_raw, list) else []
    seed_metrics_raw = wave.get("seed_metrics")
    seed_metrics = seed_metrics_raw if isinstance(seed_metrics_raw, dict) else {}
    for offset, seed in enumerate(seed_ideas):
        source = seed if isinstance(seed, dict) else {}
        node = _text(source.get("node"))
        metrics = seed_metrics.get(node) if node is not None else None
        status = "fitted" if isinstance(metrics, dict) else None
        rows.append(
            _observation(
                source_sha256=source_sha256,
                location=["config", "seed_ideas", offset],
                wave_status=wave_status,
                complete=complete,
                status=status,
                node=node,
                batch=0,
                index=offset + 1,
                equation=_text(source.get("equation")),
                initials=_initials(source),
                parents=_parents(source.get("parents")),
                exploration_mse=_exploration_mse(status, metrics),
            )
        )

    episodes_raw = wave.get("episodes")
    episodes = episodes_raw if isinstance(episodes_raw, list) else []
    for batch_offset, event in enumerate(episodes):
        source_event = event if isinstance(event, dict) else {}
        node = _text(source_event.get("node"))
        parents = _parents(source_event.get("parents"))
        candidates_raw = source_event.get("candidates")
        candidates = candidates_raw if isinstance(candidates_raw, list) else []
        for candidate_offset, candidate in enumerate(candidates):
            source_candidate = candidate if isinstance(candidate, dict) else {}
            proposal = source_candidate.get("proposal")
            source_proposal = proposal if isinstance(proposal, dict) else {}
            status = _text(source_candidate.get("status"))
            equation = _text(source_proposal.get("equation"))
            if equation is None:
                equation = _text(source_candidate.get("equation"))
            initials_source = source_proposal if "initial" in source_proposal else source_candidate
            rows.append(
                _observation(
                    source_sha256=source_sha256,
                    location=["episodes", batch_offset, "candidates", candidate_offset],
                    wave_status=wave_status,
                    complete=complete,
                    status=status,
                    node=node,
                    batch=batch_offset + 1,
                    index=candidate_offset + 1,
                    equation=equation,
                    initials=_initials(initials_source),
                    parents=parents,
                    exploration_mse=_exploration_mse(status, source_candidate.get("metrics")),
                )
            )
    return rows

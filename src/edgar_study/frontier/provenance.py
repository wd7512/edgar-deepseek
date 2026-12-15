"""Versioned provenance projection for new version 4 exploration-only waves."""

import hashlib
import math

from edgar_study.datasets import TRIAL_SEED
from edgar_study.frontier.identity import SCHEMA_VERSION, candidate_id, fingerprint

__all__ = ["EVALUATOR_VERSION", "records", "run_metadata"]

EVALUATOR_VERSION = "frontier-grammar-v1"

_WAVE_VERSION = 4
_METRIC = {
    "name": "mse",
    "version": 1,
    "stage": "exploration",
    "held_out_field": "mse",
    "training_field": "training_mse",
    "trial_seed": TRIAL_SEED,
}
_COMPILED_STATUSES = frozenset({"fitted", "duplicate", "fit_failed"})
_MISSING = object()


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _finite_number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return isinstance(value, int) or math.isfinite(value)


def _text(value):
    return value if isinstance(value, str) else None


def _nonempty_text(value):
    return value if isinstance(value, str) and value.strip() else None


def _clean(value, kind):
    if kind == "str":
        return value if isinstance(value, str) and value != "" else _MISSING
    if kind == "bool":
        return value if isinstance(value, bool) else _MISSING
    if kind == "int":
        return value if _is_int(value) else _MISSING
    if kind == "int_or_none":
        return value if value is None or _is_int(value) else _MISSING
    if kind == "number":
        return value if _finite_number(value) else _MISSING
    if kind == "number_or_none":
        return value if value is None or _finite_number(value) else _MISSING
    return _MISSING


def _group(manifest, spec):
    group = {}
    for key, kind in spec:
        if key not in manifest:
            continue
        cleaned = _clean(manifest[key], kind)
        if cleaned is not _MISSING:
            group[key] = cleaned
    return group


def _fingerprint(kind, payload):
    if not payload:
        return None
    try:
        return fingerprint(kind, payload)
    except ValueError:
        return None


def _evaluator(source):
    if not isinstance(source, dict):
        return None
    return _nonempty_text(source.get("evaluator"))


def _root_value(value):
    if isinstance(value, dict):
        return {
            key: [[name, _root_value(item)] for name, item in item_value.items()]
            if key == "initial" and isinstance(item_value, dict)
            else _root_value(item_value)
            for key, item_value in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_root_value(item) for item in value]
    return value


def run_metadata(manifest: dict, revision: str | None) -> dict:
    """Return allowlisted run settings and component fingerprints for a manifest.

    Only scalar settings are copied. Dataset and partition cells, root snapshots
    and other arrays contribute only to ``identity.fingerprint`` identifiers, so
    raw prompts, secrets and cell arrays never appear in the result. Root
    ``initial`` mappings are fingerprinted as ordered pairs, so parameter order
    changes ``root_snapshot_id`` even though object keys are otherwise sorted.
    Components absent from the manifest stay ``None`` rather than being given
    invented ids. The evaluator is only the explicit ``evaluator`` string, never
    inferred from ``fit_protocol`` or the fitter. The metric definition is the
    exploration MSE projection emitted by :func:`records`.
    """
    if not isinstance(manifest, dict):
        raise ValueError("manifest must be a dict")
    if revision is None:
        revision_value = None
    elif isinstance(revision, str):
        revision_value = revision if revision.strip() else None
    else:
        raise ValueError("revision must be a string or None")

    fit = _group(
        manifest,
        (
            ("fit_protocol", "str"),
            ("fitter", "str"),
            ("starts", "int"),
            ("max_iter", "int"),
            ("fit_budget_ms", "number"),
            ("complexity_score", "bool"),
        ),
    )
    budget = _group(
        manifest,
        (
            ("batches", "int"),
            ("waves", "int"),
            ("k", "int"),
            ("patience", "int"),
            ("max_requests", "int_or_none"),
        ),
    )
    policy = _group(
        manifest,
        (
            ("exploration_only", "bool"),
            ("spawn", "str"),
            ("idea_source", "str"),
            ("new_probability", "number"),
            ("temperature", "number_or_none"),
            ("rank_bias", "number_or_none"),
            ("finalize", "bool"),
        ),
    )

    evaluator = _evaluator(manifest)
    evaluator_id = _fingerprint("evaluator", {"evaluator": evaluator}) if evaluator is not None else None

    dataset_sha256 = _nonempty_text(manifest.get("dataset_sha256"))
    dataset_payload = {"dataset_sha256": dataset_sha256} if dataset_sha256 is not None else {}

    discovery_partition_seed = manifest.get("discovery_partition_seed")
    if not _is_int(discovery_partition_seed):
        discovery_partition_seed = None
    partition_payload = {}
    if discovery_partition_seed is not None:
        partition_payload["discovery_partition_seed"] = discovery_partition_seed
    for key in ("exploration_cells", "confirmation_cells"):
        value = manifest.get(key)
        if isinstance(value, (list, tuple)):
            partition_payload[key] = list(value)

    model = _nonempty_text(manifest.get("model"))
    provider = _nonempty_text(manifest.get("provider"))
    model_payload = {}
    if model is not None:
        model_payload["model"] = model
    if provider is not None:
        model_payload["provider"] = provider

    root_payload = {}
    for key in ("graph", "seed_ideas"):
        value = manifest.get(key)
        if isinstance(value, (list, tuple, dict)):
            root_payload[key] = _root_value(value)

    seed = manifest.get("seed")
    if not _is_int(seed):
        seed = None

    return {
        "schema_version": SCHEMA_VERSION,
        "kind": "run_metadata",
        "revision": revision_value,
        "evaluator": evaluator,
        "evaluator_id": evaluator_id,
        "metric": dict(_METRIC),
        "metric_id": fingerprint("metric", dict(_METRIC)),
        "trial_seed": TRIAL_SEED,
        "dataset_sha256": dataset_sha256,
        "dataset_id": _fingerprint("dataset", dataset_payload),
        "discovery_partition_seed": discovery_partition_seed,
        "partition_id": _fingerprint("dataset_partition", partition_payload),
        "fit": fit,
        "fit_settings_id": _fingerprint("fit_settings", fit),
        "model": model,
        "provider": provider,
        "model_id": _fingerprint("model", model_payload),
        "seed": seed,
        "budget": budget,
        "budget_id": _fingerprint("budget", budget),
        "policy": policy,
        "policy_id": _fingerprint("policy", policy),
        "root_snapshot_id": _fingerprint("root_snapshot", root_payload),
    }


def _initial_pairs(source):
    if not isinstance(source, dict):
        return None
    initial = source.get("initial")
    if not isinstance(initial, dict) or not initial:
        return None
    pairs = []
    for name, value in initial.items():
        if not isinstance(name, str) or not name or not _finite_number(value):
            return None
        pairs.append([name, value])
    return pairs


def _parents(value):
    if not isinstance(value, (list, tuple)):
        return []
    return [parent for parent in value if isinstance(parent, str)]


def _prompt_sha256(value):
    if not isinstance(value, str):
        return None
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _candidate_id(expression, evaluator, pairs, valid):
    if not valid or not expression or pairs is None or evaluator is None:
        return None
    try:
        return candidate_id(expression, evaluator, [name for name, _value in pairs])
    except ValueError:
        return None


def _measurements(metrics):
    if not isinstance(metrics, dict):
        return None
    held_out = metrics.get("mse")
    if not _finite_number(held_out):
        return None
    measurements = [{"label": "held_out_mse", "metric": "mse", "value": held_out}]
    training = metrics.get("training_mse")
    if _finite_number(training):
        measurements.append({"label": "training_mse", "metric": "training_mse", "value": training})
    return measurements


def _attempt(
    *,
    run_id,
    location,
    source,
    status,
    node,
    batch,
    index,
    initial,
    parents,
    prompt_sha256,
    image_seed,
    candidate_id_value,
    evaluator,
    equation,
):
    record_id = fingerprint("attempt", {"run_id": run_id, "location": location})
    return {
        "schema_version": SCHEMA_VERSION,
        "kind": "attempt",
        "run_id": run_id,
        "record_id": record_id,
        "attempt_id": record_id,
        "candidate_id": candidate_id_value,
        "equation": equation,
        "status": status,
        "node": node,
        "batch": batch,
        "index": index,
        "location": list(location),
        "initial": initial,
        "parameters": [name for name, _value in initial] if initial is not None else None,
        "parents": list(parents),
        "prompt_sha256": prompt_sha256,
        "image_seed": image_seed,
        "source": source,
        "evaluator": evaluator,
    }


def _evaluation(*, run_id, attempt, measurements):
    return {
        "schema_version": SCHEMA_VERSION,
        "kind": "evaluation",
        "run_id": run_id,
        "record_id": fingerprint("evaluation", {"run_id": run_id, "attempt_id": attempt["record_id"]}),
        "attempt_id": attempt["record_id"],
        "candidate_id": attempt["candidate_id"],
        "status": attempt["status"],
        "node": attempt["node"],
        "batch": attempt["batch"],
        "index": attempt["index"],
        "stage": "exploration",
        "measurements": measurements,
    }


def records(wave: dict, run_id: str) -> list[dict]:
    """Project a new version 4 exploration-only wave to append-stable records.

    Seed roots come first, then every committed ``episodes[].candidates[]`` entry
    in source order, including invalid, duplicate and failed-fit proposals. Each
    candidate gets one attempt row; a fitted candidate with a recorded held-out
    MSE is followed by a linked exploration evaluation row carrying held-out and
    training MSE as distinctly labelled measurements. Attempt ids depend only
    on the run id and source position, so appending episodes cannot change
    earlier rows. Raw prompts, replies, errors, proposal payloads and all
    non-exploration cohorts (including ``active_probe``) are excluded; prompts
    contribute only a SHA-256 hash. The exact equation text is included only
    for compiled valid attempts and seed roots, never for invalid replies. A
    candidate id is computed only for compiled candidates with ordered valid
    parameters and an explicit ``evaluator`` string from the wave; ``fit_protocol``
    is a fit setting and is never used as evaluator identity.
    """
    version = wave.get("version") if isinstance(wave, dict) else None
    if isinstance(version, bool) or not isinstance(version, int) or version != _WAVE_VERSION:
        raise ValueError(f"unsupported wave version: {version!r}")
    if not isinstance(run_id, str) or not run_id.strip():
        raise ValueError("run_id must be a non-empty string")

    config_raw = wave.get("config")
    config = config_raw if isinstance(config_raw, dict) else {}

    evaluator = _evaluator(wave) or _evaluator(config)
    rows = []

    def emit(attempt, metrics):
        rows.append(attempt)
        measurements = _measurements(metrics) if attempt["status"] == "fitted" else None
        if measurements is not None:
            rows.append(_evaluation(run_id=run_id, attempt=attempt, measurements=measurements))

    seed_ideas_raw = config.get("seed_ideas")
    seed_ideas = seed_ideas_raw if isinstance(seed_ideas_raw, list) else []
    seed_metrics_raw = wave.get("seed_metrics")
    seed_metrics = seed_metrics_raw if isinstance(seed_metrics_raw, dict) else {}
    for offset, seed in enumerate(seed_ideas):
        source = seed if isinstance(seed, dict) else {}
        node = _text(source.get("node"))
        metrics = seed_metrics.get(node) if node is not None else None
        status = "fitted" if isinstance(metrics, dict) else None
        initial = _initial_pairs(source)
        equation = _text(source.get("equation"))
        valid = bool(equation) and initial is not None
        attempt = _attempt(
            run_id=run_id,
            location=["config", "seed_ideas", offset],
            source="seed_root",
            status=status,
            node=node,
            batch=0,
            index=offset + 1,
            initial=initial,
            parents=_parents(source.get("parents")),
            prompt_sha256=None,
            image_seed=None,
            candidate_id_value=_candidate_id(equation, evaluator, initial, valid=valid),
            evaluator=evaluator,
            equation=equation if valid else None,
        )
        emit(attempt, metrics)

    episodes_raw = wave.get("episodes")
    episodes = episodes_raw if isinstance(episodes_raw, list) else []
    for batch_offset, event_raw in enumerate(episodes):
        event = event_raw if isinstance(event_raw, dict) else {}
        node = _text(event.get("node"))
        parents = _parents(event.get("parents"))
        prompt_sha256 = _prompt_sha256(event.get("prompt"))
        image_seed = event.get("image_seed")
        if not _is_int(image_seed):
            image_seed = None
        candidates_raw = event.get("candidates")
        candidates = candidates_raw if isinstance(candidates_raw, list) else []
        for candidate_offset, candidate_raw in enumerate(candidates):
            candidate = candidate_raw if isinstance(candidate_raw, dict) else {}
            proposal_raw = candidate.get("proposal")
            proposal = proposal_raw if isinstance(proposal_raw, dict) else {}
            equation = _text(proposal.get("equation"))
            if equation is None:
                equation = _text(candidate.get("equation"))
            initials_source = proposal if "initial" in proposal else candidate
            initial = _initial_pairs(initials_source)
            status = _text(candidate.get("status"))
            valid = status in _COMPILED_STATUSES and bool(equation) and initial is not None
            attempt = _attempt(
                run_id=run_id,
                location=["episodes", batch_offset, "candidates", candidate_offset],
                source="candidate",
                status=status,
                node=node,
                batch=batch_offset + 1,
                index=candidate_offset + 1,
                initial=initial,
                parents=parents,
                prompt_sha256=prompt_sha256,
                image_seed=image_seed,
                candidate_id_value=_candidate_id(equation, evaluator, initial, valid=valid),
                evaluator=evaluator,
                equation=equation if valid else None,
            )
            emit(attempt, candidate.get("metrics"))
    return rows

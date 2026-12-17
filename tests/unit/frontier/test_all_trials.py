from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest

from edgar_study.datasets import discovery_partition
from edgar_study.frontier import all_trials, compare, refit
from edgar_study.frontier.compare import Spec


def _frozen():
    return {
        "manual-2": {
            "source_record_id": "record-2",
            "equation": "b+a*cos(theta)",
            "initial": {"b": 0.3, "a": 1.0},
            "complexity": 2.5,
            "legacy_refit_mse": 3.0,
        }
    }


def test_build_cohort_broadcasts_angles_scales_by_d3_norm_and_keeps_zeros():
    response = np.array(
        [
            [0.0, 3.0, 4.0, 99.0, 5.0],
            [10.0, 20.0, 30.0, 40.0, 50.0],
            [3.0, 4.0, 0.0, 6.0, 8.0],
        ]
    )
    angles = np.array([0.0, 1.0, 2.0, 3.0, 10.0])

    x, y = all_trials.build_cohort(response, angles, [2, 0], [[0, 1], [1, 2]])

    x = np.asarray(x)
    y = np.asarray(y)
    assert x.dtype == np.float32
    assert y.dtype == np.float32
    assert x.shape == (2, 5)
    assert y.shape == (2, 5)
    np.testing.assert_array_equal(x, np.tile(angles.astype(np.float32), (2, 1)))
    np.testing.assert_allclose(
        y,
        [[60.0, 80.0, 0.0, 120.0, 160.0], [0.0, 60.0, 80.0, 1980.0, 100.0]],
        rtol=1e-6,
    )
    assert y[0, 2] == 0.0
    assert y[1, 0] == 0.0


def test_build_cohort_rejects_mismatched_angles():
    with pytest.raises(ValueError, match="angles"):
        all_trials.build_cohort(np.ones((2, 4)), np.ones(3), [0, 1], [[0], [1]])


def test_build_cohort_rejects_mismatched_scale_rows():
    with pytest.raises(ValueError, match="scale_trial_ids"):
        all_trials.build_cohort(np.ones((2, 4)), np.ones(4), [0, 1], [[0]])


def test_build_cohort_rejects_a_zero_d3_norm():
    response = np.array([[0.0, 0.0, 5.0], [1.0, 2.0, 3.0]])

    with pytest.raises(ValueError, match="norm"):
        all_trials.build_cohort(response, np.ones(3), [0, 1], [[0, 1], [0, 1]])


def test_build_cohort_returns_jax_float32_arrays():
    x, y = all_trials.build_cohort(np.ones((1, 3)), np.array([0.0, 1.0, 2.0]), [0], [[0, 1, 2]])

    assert isinstance(x, jnp.ndarray)
    assert isinstance(y, jnp.ndarray)
    assert x.dtype == jnp.float32
    assert y.dtype == jnp.float32


def _primary(cell_ids, **overrides):
    protocol = {
        "cell_ids": [int(cell) for cell in cell_ids],
        "dataset_sha256": "digest-abc",
        "cohort": "exploration",
        "dataset_protocol": "strict-holdout-v1",
        "git_sha": "parent-sha",
    }
    for key, value in overrides.items():
        if key == "shortlist":
            continue
        protocol[key] = value
    return {"protocol": protocol, "shortlist": overrides.get("shortlist", _frozen()), "models": {}}


def _install_load_fakes(monkeypatch):
    response = (np.arange(10 * 7).reshape(10, 7) + 1).astype(np.float64)
    response[:, 6] = 0.0
    angles = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0])
    eligible = np.array([9, 2, 5, 0, 8, 1, 7, 3])
    recording_trial_ids = np.tile(np.array([[0, 1, 3]]), (len(eligible), 1))
    groups = {
        "discovery": np.arange(len(eligible)),
        "selection": np.array([], dtype=int),
        "locked_test": np.array([], dtype=int),
    }
    exploration, _confirmation = discovery_partition(groups)
    expected_cell_ids = [int(cell) for cell in eligible[exploration].tolist()]

    captured = {}

    def fake_extract(recording, n_pcs=0):
        raise AssertionError("synthetic extractor must not be called")

    upstream = {"utils": SimpleNamespace(extract_stimulus_related_response=fake_extract)}

    def fake_import_upstream(root):
        captured["upstream_root"] = root
        return upstream

    def fake_load_dataset(dataset, extract_response):
        captured["dataset"] = dataset
        captured["extract_response"] = extract_response
        return response, angles, "digest-abc"

    def fake_prepare(response_arg, angles_arg, protocol):
        captured["prepare_protocol"] = protocol
        captured["prepare_response"] = response_arg
        captured["prepare_angles"] = angles_arg
        indices = {
            "eligible_cell_ids": eligible,
            "recording_trial_ids": recording_trial_ids,
        }
        return np.zeros((len(eligible), 3)), np.zeros((len(eligible), 3)), groups, indices

    def fake_shortlist(snapshot):
        captured["snapshot"] = snapshot
        return _frozen()

    monkeypatch.setattr(all_trials, "import_upstream", fake_import_upstream)
    monkeypatch.setattr(all_trials, "load_dataset", fake_load_dataset)
    monkeypatch.setattr(all_trials, "prepare", fake_prepare)
    monkeypatch.setattr(refit, "shortlist", fake_shortlist)
    monkeypatch.setattr(refit, "EXPECTED_CELLS", len(expected_cell_ids))

    return SimpleNamespace(
        response=response,
        angles=angles,
        eligible=eligible,
        recording_trial_ids=recording_trial_ids,
        groups=groups,
        exploration=exploration,
        expected_cell_ids=expected_cell_ids,
        upstream=upstream,
        captured=captured,
        fake_extract=fake_extract,
    )


def test_load_returns_all_trials_cohort_for_the_primary_exploration_cells(tmp_path, monkeypatch):
    fake = _install_load_fakes(monkeypatch)
    dataset = tmp_path / "dataset.npy"
    primary = _primary(fake.expected_cell_ids)

    upstream, cohort, digest, cell_ids = all_trials.load(primary, dataset)

    assert upstream is fake.upstream
    assert digest == "digest-abc"
    assert cell_ids == fake.expected_cell_ids
    assert fake.captured["upstream_root"] == refit._repo_root()
    assert fake.captured["dataset"] == dataset
    assert fake.captured["extract_response"] is fake.fake_extract
    assert fake.captured["prepare_protocol"] == "strict-holdout-v1"
    assert fake.captured["snapshot"] == refit.SNAPSHOT_DEFAULT

    x, y = cohort
    expected_x, expected_y = all_trials.build_cohort(
        fake.response,
        fake.angles,
        fake.expected_cell_ids,
        fake.recording_trial_ids[fake.exploration],
    )
    assert np.asarray(x).shape == (len(fake.expected_cell_ids), 7)
    assert np.asarray(y).shape == (len(fake.expected_cell_ids), 7)
    assert np.asarray(x).dtype == np.float32
    assert np.asarray(y).dtype == np.float32
    np.testing.assert_array_equal(np.asarray(x), np.asarray(expected_x))
    np.testing.assert_array_equal(np.asarray(y), np.asarray(expected_y))
    assert np.asarray(y)[:, 6].tolist() == [0.0] * len(fake.expected_cell_ids)


def test_load_rejects_a_digest_mismatch(tmp_path, monkeypatch):
    fake = _install_load_fakes(monkeypatch)
    primary = _primary(fake.expected_cell_ids, dataset_sha256="other-digest")

    with pytest.raises(ValueError, match="digest"):
        all_trials.load(primary, tmp_path / "dataset.npy")


def test_load_rejects_reordered_cell_ids(tmp_path, monkeypatch):
    fake = _install_load_fakes(monkeypatch)
    primary = _primary(list(reversed(fake.expected_cell_ids)))

    with pytest.raises(ValueError, match="cell_ids"):
        all_trials.load(primary, tmp_path / "dataset.npy")


def test_load_rejects_a_non_exploration_primary_cohort(tmp_path, monkeypatch):
    fake = _install_load_fakes(monkeypatch)
    primary = _primary(fake.expected_cell_ids, cohort="confirmation")

    with pytest.raises(ValueError, match="cohort"):
        all_trials.load(primary, tmp_path / "dataset.npy")


def test_load_rejects_a_non_strict_holdout_primary(tmp_path, monkeypatch):
    fake = _install_load_fakes(monkeypatch)
    primary = _primary(fake.expected_cell_ids, dataset_protocol="other-protocol")

    with pytest.raises(ValueError, match="dataset_protocol"):
        all_trials.load(primary, tmp_path / "dataset.npy")


def test_load_rejects_a_shortlist_that_is_not_the_frozen_one(tmp_path, monkeypatch):
    fake = _install_load_fakes(monkeypatch)
    primary = _primary(fake.expected_cell_ids, shortlist={})

    with pytest.raises(ValueError, match="shortlist"):
        all_trials.load(primary, tmp_path / "dataset.npy")


def test_load_rejects_a_cohort_that_is_not_791_cells(tmp_path, monkeypatch):
    fake = _install_load_fakes(monkeypatch)
    monkeypatch.setattr(refit, "EXPECTED_CELLS", 791)
    primary = _primary(fake.expected_cell_ids)

    with pytest.raises(ValueError, match="791"):
        all_trials.load(primary, tmp_path / "dataset.npy")


def test_run_fits_controls_and_shortlist_under_a_new_all_trials_protocol(tmp_path, monkeypatch):
    output = tmp_path / "out"
    dataset = tmp_path / "dataset.npy"
    cohort = (
        jnp.zeros((3, 5), dtype=jnp.float32),
        jnp.zeros((3, 5), dtype=jnp.float32),
    )
    cell_ids = [10, 20, 30]
    upstream = {"sentinel": True}
    captured = {}
    primary = _primary(cell_ids)
    specs = [
        Spec("double_gaussian", "control", lambda *args: 0.0, lambda *args: (), ("p",)),
        Spec("paper_equation", "control", lambda *args: 0.0, lambda *args: (), ("p",)),
        Spec("manual-2", "candidate", lambda *args: 0.0, lambda *args: (), ("p",)),
    ]

    def fake_load(primary_arg, dataset_arg):
        captured["load_primary"] = primary_arg
        captured["load_dataset"] = dataset_arg
        return upstream, cohort, "digest-abc", cell_ids

    def fake_specs(up, proposals):
        captured["specs_upstream"] = up
        captured["specs_proposals"] = proposals
        return specs

    def fake_git_sha(root):
        captured["git_root"] = root
        return "actual-sha"

    def fake_fit_all(specs_arg, cohort_arg, output_arg, protocol, candidates):
        captured["fit_specs"] = specs_arg
        captured["fit_cohort"] = cohort_arg
        captured["fit_output"] = output_arg
        captured["fit_protocol"] = protocol
        captured["fit_candidates"] = candidates
        return {"models": {}, "protocol": protocol, "shortlist": candidates}

    monkeypatch.setattr(all_trials, "load", fake_load)
    monkeypatch.setattr(compare, "_specs", fake_specs)
    monkeypatch.setattr(refit, "_git_sha", fake_git_sha)
    monkeypatch.setattr(refit, "fit_all", fake_fit_all)

    summary = all_trials.run(primary, dataset, output)

    assert summary["shortlist"] == primary["shortlist"]
    assert captured["load_primary"] is primary
    assert captured["load_dataset"] == dataset
    assert captured["git_root"] == refit._repo_root()
    assert captured["specs_upstream"] is upstream
    assert captured["specs_proposals"] == primary["shortlist"]
    assert captured["fit_specs"] == specs
    assert captured["fit_cohort"] is cohort
    assert captured["fit_output"] == output
    assert captured["fit_candidates"] == primary["shortlist"]

    protocol = captured["fit_protocol"]
    assert protocol["git_sha"] == "actual-sha"
    assert protocol["parent_git_sha"] == "parent-sha"
    assert protocol["response_target"] == "all-trials-d3-scale"
    assert protocol["n_trials"] == 5
    assert protocol["dataset_sha256"] == "digest-abc"
    assert protocol["cell_ids"] == cell_ids
    assert protocol["cells"] == 3
    assert protocol["dataset_protocol"] == "strict-holdout-v1"
    assert protocol["cohort"] == "exploration"
    assert protocol["protocol"] == "native"
    assert protocol["fitter"] == "lm-bounded"
    assert protocol["starts"] == 10
    assert protocol["max_iter"] == 200
    assert protocol["seed"] == 0
    assert protocol["snapshot"] == str(refit.SNAPSHOT_DEFAULT)


def test_run_rejects_an_existing_output_before_loading(tmp_path, monkeypatch):
    output = tmp_path / "out"
    output.mkdir()
    called = []

    def fake_load(primary_arg, dataset_arg):
        called.append((primary_arg, dataset_arg))
        raise AssertionError("load must not be called")

    monkeypatch.setattr(all_trials, "load", fake_load)

    with pytest.raises(FileExistsError, match="already exists"):
        all_trials.run(_primary([1]), tmp_path / "dataset.npy", output)

    assert called == []
    assert list(output.iterdir()) == []

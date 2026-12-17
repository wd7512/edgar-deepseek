"""Chord-family grammar proposals: nesting, shape effects, periodicity and native starts."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from edgar_study.frontier import chord
from edgar_study.frontier.compare import Spec
from edgar_study.frontier.grammar import compile_equation
from edgar_study.frontier.protocol import canonical
from edgar_study.paper_models import ai_estimator

NAMES = ["chord-6", "skew-7", "chord-p7", "skew-p8", "chord-po8", "skew-po9"]
BASE = {"m": 3.0, "b": 0.3, "a1": 3.0, "a2": 1.0, "w1": 0.39, "w2": 0.39}
THETA = np.linspace(0.0, 2.0 * np.pi, 241)


@pytest.fixture(scope="module")
def specs():
    return {spec.name: spec for spec in chord.specs()}


def _values(**overrides):
    return {**BASE, "s": 0.0, "z": 0.0, "u": 0.0, **overrides}


def _params(spec, **overrides):
    values = _values(**overrides)
    return [values[name] for name in spec.names]


def _predict(spec, theta, **overrides):
    return np.asarray(spec.model(jnp.asarray(theta, dtype=float), *_params(spec, **overrides)))


def test_proposals_have_the_six_names_initials_and_optional_terms():
    proposals = chord.proposals()
    assert list(proposals) == NAMES
    expected = {
        "chord-6": BASE,
        "skew-7": {**BASE, "s": 0.0},
        "chord-p7": {**BASE, "z": 0.0},
        "skew-p8": {**BASE, "s": 0.0, "z": 0.0},
        "chord-po8": {**BASE, "z": 0.0, "u": 0.0},
        "skew-po9": {**BASE, "s": 0.0, "z": 0.0, "u": 0.0},
    }
    for name, proposal in proposals.items():
        assert list(proposal["initial"].items()) == list(expected[name].items())
        equation = compile_equation(proposal)
        assert set(equation.canonical_names) == set(expected[name])
        assert ("tanh(s)" in proposal["equation"]) == ("s" in expected[name])
        assert ("tanh(z)" in proposal["equation"]) == ("z" in expected[name])
        assert ("theta-m-pi-u" in proposal["equation"]) == ("u" in expected[name])


def test_specs_are_candidates_in_canonical_order_with_matching_models(specs):
    assert list(specs) == NAMES
    assert [len(spec.names) for spec in specs.values()] == [6, 7, 7, 8, 8, 9]
    for spec in specs.values():
        assert isinstance(spec, Spec) and spec.kind == "candidate"
        equation = compile_equation(chord.proposals()[spec.name])
        model, _ = canonical(equation)
        assert spec.names == equation.canonical_names
        params = _params(spec, s=0.2, z=-0.1, u=0.05)
        np.testing.assert_allclose(
            np.asarray(spec.model(jnp.asarray(THETA), *params)),
            np.asarray(model(jnp.asarray(THETA), *params)),
            atol=1e-6,
        )


def test_extensions_reduce_to_chord_6_at_zero(specs):
    base = _predict(specs["chord-6"], THETA, m=1.2)
    for name in NAMES[1:]:
        np.testing.assert_allclose(_predict(specs[name], THETA, m=1.2), base, atol=1e-5, rtol=1e-5)


def test_each_width_broadens_its_own_peak(specs):
    common = {"m": 0.0, "b": 0.0, "a1": 2.0, "a2": 1.5}
    for spec in specs.values():
        first = [_predict(spec, [0.6], **common, w1=w, w2=0.39)[0] for w in (0.2, 0.39, 0.8)]
        second = [_predict(spec, [np.pi + 0.6], **common, w1=0.39, w2=w)[0] for w in (0.2, 0.39, 0.8)]
        assert first[0] < first[1] < first[2]
        assert second[0] < second[1] < second[2]


def test_skew_is_symmetric_at_zero_and_flips_with_s(specs):
    common = {"m": 0.0, "b": 0.0, "a1": 2.0, "a2": 0.0}
    for name in ("skew-7", "skew-p8", "skew-po9"):
        spec = specs[name]
        symmetric = _predict(spec, [-0.5, 0.5], **common, s=0.0)
        assert symmetric[0] == pytest.approx(symmetric[1], abs=1e-5)
        skewed = _predict(spec, [-0.5, 0.5], **common, s=0.8)
        flipped = _predict(spec, [-0.5, 0.5], **common, s=-0.8)
        assert skewed[1] > skewed[0] and flipped[1] < flipped[0]


def test_offset_moves_only_the_second_peak(specs):
    common = {"m": 0.0, "b": 0.0, "a2": 0.0}
    for name in ("chord-po8", "skew-po9"):
        spec = specs[name]
        near_first = _predict(spec, THETA, **common, a1=2.0, u=0.0)
        np.testing.assert_allclose(_predict(spec, THETA, **common, a1=2.0, u=0.5), near_first, atol=1e-5)
        window = np.linspace(np.pi - 1.0, np.pi + 1.0, 2001)
        peaks = []
        for u in (0.0, 0.4):
            curve = _predict(spec, window, m=0.0, b=0.0, a1=0.0, a2=1.5, u=u)
            peaks.append(window[int(np.argmax(curve))])
        assert peaks[1] - peaks[0] == pytest.approx(0.4, abs=0.01)


def test_gradients_are_finite_and_predictions_are_periodic_and_continuous(specs):
    theta = jnp.linspace(0.0, 2.0 * jnp.pi, 129)
    for spec in specs.values():
        params = jnp.asarray(_params(spec, s=0.35, z=-0.3, u=0.25), dtype=float)
        grad_params = jax.grad(lambda p, model=spec.model: jnp.sum(model(theta, *p)))(params)
        grad_theta = jax.grad(lambda t, model=spec.model, p=params: jnp.sum(model(t, *p)))(theta)
        assert np.isfinite(np.asarray(grad_params)).all()
        assert np.isfinite(np.asarray(grad_theta)).all()
        np.testing.assert_allclose(
            _predict(spec, THETA, s=0.35, z=-0.3, u=0.25),
            _predict(spec, THETA + 2.0 * np.pi, s=0.35, z=-0.3, u=0.25),
            atol=1e-5,
            rtol=1e-5,
        )
        curve = _predict(spec, np.linspace(0.0, 2.0 * np.pi, 721), s=0.35, z=-0.3, u=0.25)
        assert np.max(np.abs(np.diff(curve))) < 0.2
        assert curve[-1] == pytest.approx(curve[0], abs=1e-4)


def test_native_starts_follow_ai_estimator_in_canonical_order(specs):
    theta = np.linspace(0.0, 2.0 * np.pi, 300, endpoint=False)
    wrapped = np.arctan2(np.sin(theta - 1.0), np.cos(theta - 1.0))
    response = 0.4 + 2.0 * np.exp(-0.5 * (wrapped / 0.4) ** 2)
    native = ai_estimator(theta, response)
    expected = {
        "m": native[0],
        "b": native[1],
        "a1": native[2],
        "a2": native[3],
        "w1": native[4],
        "w2": native[6],
        "s": 0.0,
        "z": 0.0,
        "u": 0.0,
    }
    for spec in specs.values():
        start = np.asarray(spec.estimator(theta, response), dtype=float)
        assert start == pytest.approx([expected[name] for name in spec.names])


def test_native_start_mapping_uses_distinct_ai_indices(monkeypatch, specs):
    sentinel = np.array([100.0 + i for i in range(11)])
    monkeypatch.setattr(chord, "ai_estimator", lambda _theta, _response: sentinel)
    expected = {
        "m": 100.0,
        "b": 101.0,
        "a1": 102.0,
        "a2": 103.0,
        "w1": 104.0,
        "w2": 106.0,
        "s": 0.0,
        "z": 0.0,
        "u": 0.0,
    }
    for spec in specs.values():
        start = dict(zip(spec.names, spec.estimator(np.array([0.0]), np.array([0.0])), strict=True))
        assert start == {name: expected[name] for name in spec.names}

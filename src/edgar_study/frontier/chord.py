"""Chord-family double-peak proposals built from one periodic peak form."""

from edgar_study.frontier.compare import Spec
from edgar_study.frontier.grammar import compile_equation
from edgar_study.frontier.protocol import canonical
from edgar_study.paper_models import ai_estimator

_BASE = {"m": 3.0, "b": 0.3, "a1": 3.0, "a2": 1.0, "w1": 0.39, "w2": 0.39}


def _peak(t, w, *, skew, power):
    core = f"(4*sin({t}/2)**2+0.00000001)/({w}**2+0.0001)"
    if skew:
        core = f"{core}*exp(-2*tanh(s)*tanh(5*sin({t})))"
    if power:
        core = f"({core})**(1+0.75*tanh(z))"
    return f"exp(-0.5*({core}))"


def _proposal(*, skew, power, offset):
    initial = dict(_BASE)
    if skew:
        initial["s"] = 0.0
    if power:
        initial["z"] = 0.0
    if offset:
        initial["u"] = 0.0
    t1 = "(theta-m)"
    t2 = "(theta-m-pi-u)" if offset else "(theta-m-pi)"
    equation = f"b+a1*{_peak(t1, 'w1', skew=skew, power=power)}+a2*{_peak(t2, 'w2', skew=skew, power=power)}"
    return {"equation": equation, "initial": initial}


def proposals():
    """Return the six chord-family grammar proposals in ladder order."""
    return {
        "chord-6": _proposal(skew=False, power=False, offset=False),
        "skew-7": _proposal(skew=True, power=False, offset=False),
        "chord-p7": _proposal(skew=False, power=True, offset=False),
        "skew-p8": _proposal(skew=True, power=True, offset=False),
        "chord-po8": _proposal(skew=False, power=True, offset=True),
        "skew-po9": _proposal(skew=True, power=True, offset=True),
    }


def _estimator(names):
    def estimator(theta, response):
        native = ai_estimator(theta, response)
        values = {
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
        return tuple(float(values[name]) for name in names)

    return estimator


def specs():
    """Return fitting specs in canonical order with native paper-model starts."""
    result = []
    for name, proposal in proposals().items():
        equation = compile_equation(proposal)
        model, _ = canonical(equation)
        result.append(
            Spec(name, "candidate", model, _estimator(equation.canonical_names), equation.canonical_names)
        )
    return result

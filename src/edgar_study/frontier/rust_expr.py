"""Compile the frontier models to symbfitrs expressions.

The JAX models remain the reference scorers. This module only compiles an equivalent Rust
expression; predictions and Jacobians are checked against those JAX originals, and scoring should
continue to use them as the reference.

``double_gaussian`` is the frozen upstream ``neuron_model_2_jax`` and ``paper_equation`` is
``paper_models.ai_model``, translated piece by piece: every clip, the signed
``atan2(sin(...), cos(...))`` distance, the second-centre ``mod`` and, for the paper equation, the
``where`` left/right widths. Parameters follow the ``compare.Spec`` order: ``BASE_NAMES`` for the
double Gaussian and the ``ai_model`` signature order for the paper equation. A clip with no upper
bound is written with a ``1e308`` ceiling, which is inert for the finite float32 parameters the
JAX reference scorer accepts.

Any other name takes a grammar-validated proposal (``equation`` plus ``initial``) and compiles it
in canonical parameter order. ``wrap(x)`` becomes ``atan2(sin(x), cos(x))``, exactly as in the
grammar's JAX model, and a soft comparison becomes ``0.5 + 0.5*tanh(10*(right-left))`` (with the
operands swapped for ``>`` and ``>=``), which is ``sigmoid(20*(right-left))``.

Exact antipodes are unavoidably ambiguous across precisions. At ``theta - centre == pi`` modulo
``2*pi`` the signed distance jumps between ``+pi`` and ``-pi``; float32 JAX and float64 Rust may
land on opposite sides, so the paper equation's width switch and a linear ``wrap`` can differ in
prediction and Jacobian at exactly those angles while agreeing arbitrarily close to them.
Comparisons against the reference should exclude exact antipodes or tolerate them separately.
"""

import ast

import symbfitrs

from edgar_study.frontier.grammar import compile_equation
from edgar_study.frontier.seed import BASE_NAMES, BASELINE_ID
from edgar_study.paper_models import ai_model, parameter_names

PAPER_EQUATION = "paper_equation"


class _Translate(ast.NodeTransformer):
    def visit_Call(self, node):
        self.generic_visit(node)
        if isinstance(node.func, ast.Name) and node.func.id == "wrap":
            argument = ast.unparse(node.args[0])
            return ast.parse(f"atan2(sin({argument}),cos({argument}))", mode="eval").body
        return node

    def visit_Compare(self, node):
        self.generic_visit(node)
        left, right = ast.unparse(node.left), ast.unparse(node.comparators[0])
        if isinstance(node.ops[0], (ast.Gt, ast.GtE)):
            left, right = right, left
        return ast.parse(f"(0.5+0.5*tanh(10*(({right})-({left}))))", mode="eval").body


def _clip(value, lower, upper="1e308"):
    return f"clip({value},{lower},{upper})"


def _signed(centre):
    return f"atan2(sin(theta-({centre})),cos(theta-({centre})))"


def _double_gaussian():
    centre = _clip("m", "0", "2*pi")
    second = f"mod({centre}+pi,2*pi)"
    width = _clip("s", "0.01")
    expression = (
        f"{_clip('b', '0')}"
        f"+{_clip('a1', '0')}*exp(-0.5*(abs({_signed(centre)})/{width})**2)"
        f"+{_clip('a2', '0')}*exp(-0.5*(abs({_signed(second)})/{width})**2)"
    )
    return symbfitrs.compile(expression, variables=["theta"], params=list(BASE_NAMES))


def _peak(centre, amplitude, left, right, exponent):
    distance = _signed(centre)
    width = f"where({distance}>=0,{right},{left})"
    return f"{amplitude}*exp(-0.5*(abs({distance})/{width})**{exponent})"


def _paper_equation():
    centre = _clip("theta_pref", "0", "2*pi")
    second = f"mod({centre}+pi+{_clip('angle_offset_2', '-pi', 'pi')},2*pi)"
    expression = (
        f"{_clip('baseline', '0')}"
        f"+{_peak(centre, _clip('amplitude_1', '0'), _clip('tuning_width_1_left', '0.01'), _clip('tuning_width_1_right', '0.01'), _clip('exponent_1', '0.1', '10'))}"
        f"+{_peak(second, _clip('amplitude_2', '0'), _clip('tuning_width_2_left', '0.01'), _clip('tuning_width_2_right', '0.01'), _clip('exponent_2', '0.1', '10'))}"
    )
    return symbfitrs.compile(expression, variables=["theta"], params=list(parameter_names(ai_model)))


def compile_model(name: str, proposal: dict | None = None) -> symbfitrs.Model:
    """Compile ``double_gaussian`` or ``paper_equation`` exactly, or a validated proposal in canonical order."""
    if name == BASELINE_ID:
        return _double_gaussian()
    if name == PAPER_EQUATION:
        return _paper_equation()
    if proposal is None:
        raise ValueError(f"Model {name!r} requires a proposal with an equation and initial parameters.")
    equation = compile_equation(proposal)
    tree = _Translate().visit(ast.parse(equation.text, mode="eval"))
    return symbfitrs.compile(ast.unparse(tree), variables=["theta"], params=list(equation.canonical_names))

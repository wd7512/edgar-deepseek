"""Fit frontier equations with symbfitrs instead of the JAX Levenberg-Marquardt loop.

The grammar's equations are expressions over one stimulus variable, which is exactly what
symbfitrs compiles. Two grammar constructs have no symbfitrs spelling, so they are rewritten
first, exactly:

* ``a < b`` (and ``<=``) is ``sigmoid(20 * (b - a))``, written ``0.5 + 0.5*tanh(10*(b - a))``;
  ``>`` and ``>=`` swap the operands.
* ``wrap(x)`` is ``arctan2(sin x, cos x)``, written ``2*asin(abs(sin(x/2)))``: the same circular
  distance, smooth at the peak where the fit needs it most.

Everything else in the grammar is already in symbfitrs's language.
"""

import ast

import numpy as np
import symbfitrs

FUNCTIONS = frozenset(
    {
        "sin",
        "cos",
        "exp",
        "tanh",
        "abs",
        "sqrt",
        "log",
        "sinh",
        "cosh",
        "asin",
        "acos",
        "atan",
        "sign",
        "erf",
        "erfc",
        "max",
        "min",
        "pow",
    }
)

BINARY = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/", ast.Pow: "**"}
START_SPAN = 10.0


def start_bounds(names, initial, scale=0.0, span=START_SPAN):
    """A box a fit may not leave: each parameter stays near its starting value and the data's scale.

    symbfitrs is free to run to absurd parameter values that cancel in float64 but collapse in the
    float32 scoring path; the box keeps a fit within the region a starting value describes. `scale`
    is the largest response magnitude, so amplitudes can still reach the data even from a small start.
    """
    return {
        name: (
            float(initial[name]) - (span * (abs(float(initial[name])) + 1) + scale),
            float(initial[name]) + (span * (abs(float(initial[name])) + 1) + scale),
        )
        for name in names
    }


class UnsupportedExpression(ValueError):
    """The equation uses a construct symbfitrs cannot evaluate."""


def _expr(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return repr(node.value)
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        sign = "-" if isinstance(node.op, ast.USub) else "+"
        return f"({sign}{_expr(node.operand)})"
    if isinstance(node, ast.BinOp) and type(node.op) in BINARY:
        return f"({_expr(node.left)} {BINARY[type(node.op)]} {_expr(node.right)})"
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and len(node.args) == 1:
        argument = _expr(node.args[0])
        if node.func.id == "wrap":
            return f"(2*asin(abs(sin({argument}/2))))"
        if node.func.id in FUNCTIONS:
            return f"{node.func.id}({argument})"
        raise UnsupportedExpression(f"Function {node.func.id!r} is not supported by symbfitrs.")
    if isinstance(node, ast.Compare) and len(node.ops) == 1:
        left, right, op = _expr(node.left), _expr(node.comparators[0]), node.ops[0]
        if isinstance(op, (ast.Lt, ast.LtE)):
            gap = f"({right} - {left})"
        elif isinstance(op, (ast.Gt, ast.GtE)):
            gap = f"({left} - {right})"
        else:
            raise UnsupportedExpression(f"Comparison {type(op).__name__} is not supported.")
        return f"(0.5 + 0.5*tanh(10*{gap}))"
    raise UnsupportedExpression(f"{type(node).__name__} is not supported by symbfitrs.")


def translate(text):
    """Return the symbfitrs expression equivalent to the grammar equation `text`."""
    tree = ast.parse(text, mode="eval")
    return _expr(tree.body)


def fit_candidates(text, names, xt, yt, candidates, budget_ms=5.0, bounds=None, threads=None):
    """Fit every cell from every start and return the fitted parameters in `candidates`' layout.

    `names` is the parameter order of `candidates`. A fit that fails or ends nonfinite keeps its
    starting parameters, so the caller can compare every result against the start it came from.
    """
    compiled = symbfitrs.compile(translate(text), variables=["theta"], params=list(names))
    candidates = np.asarray(candidates, dtype=float)
    n_starts, n_cells, _ = candidates.shape
    jobs = [
        (compiled, xt[cell], yt[cell], candidates[start, cell])
        for start in range(n_starts)
        for cell in range(n_cells)
    ]
    pool = symbfitrs.Pool(threads)
    results = pool.fit_many(jobs, variables=["theta"], budget_ms=budget_ms, progress=False, bounds=bounds)
    fitted = candidates.copy()
    for job, result in enumerate(results):
        start, cell = divmod(job, n_cells)
        if result.status == "error" or not np.isfinite(result.loss):
            continue
        params = np.asarray(result.params, dtype=float)
        if np.isfinite(params).all():
            fitted[start, cell] = params
    return fitted

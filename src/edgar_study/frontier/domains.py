"""AST audits for powers of absolute trigonometric subterms."""

import ast
import math

import numpy as np


def _names(raw):
    if isinstance(raw, (str, bytes)):
        raise ValueError("parameter_names must be a sequence of names")
    try:
        names = tuple(raw)
    except TypeError as exc:
        raise ValueError("parameter_names must be a sequence of names") from exc
    if not names or any(not isinstance(name, str) or not name.isidentifier() for name in names):
        raise ValueError("parameter_names must be a nonempty sequence of identifiers")
    if len(set(names)) != len(names):
        raise ValueError("parameter_names must not contain duplicates")
    return names


def _params(raw, width):
    if raw is None:
        raise ValueError("fitted_params must be a finite numeric array")
    try:
        values = np.asarray(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError("fitted_params must be a finite numeric array") from exc
    if values.dtype.kind not in "fiu":
        raise ValueError("fitted_params must be a finite numeric array")
    if values.ndim != 2 or values.shape[1] != width:
        raise ValueError(f"fitted_params must have shape (rows, {width})")
    try:
        numeric = np.asarray(values, dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("fitted_params must be a finite numeric array") from exc
    if not np.isfinite(numeric).all():
        raise ValueError("fitted_params must be finite")
    return numeric


def _call(node, names):
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in names
        and len(node.args) == 1
        and not node.keywords
    ):
        return node.func.id
    return None


def _phase(node):
    if not isinstance(node, ast.BinOp) or not isinstance(node.op, ast.Sub):
        return None
    left, right = node.left, node.right
    if isinstance(left, ast.Name) and isinstance(right, ast.Name):
        if left.id == "theta" and right.id != "theta":
            return right.id
        if right.id == "theta" and left.id != "theta":
            return left.id
    return None


def _checked_base(node):
    if _call(node, {"abs"}) is None:
        return False
    inner = node.args[0]
    return _call(inner, {"cos", "sin"}) is not None and _phase(inner.args[0]) is not None


def _literal(node):
    sign = 1.0
    operand = node
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        sign = -1.0 if isinstance(node.op, ast.USub) else 1.0
        operand = node.operand
    if not isinstance(operand, ast.Constant) or type(operand.value) not in (int, float):
        return None
    try:
        value = sign * float(operand.value)
    except OverflowError:
        return None
    return value if math.isfinite(value) else None


def power_audit(equation, parameter_names, fitted_params):
    """Count checked ``abs(cos/sin(theta-phase))**exponent`` subterms by exponent category.

    Only the exponent value category is reported. Negative and zero counts mark
    rows where the checked subterm itself is undefined at a zero of the
    trigonometric factor; they do not assert that the full equation is singular
    there. Fractional counts mark rows where the checked subterm has a cusp at
    such a zero. No whole-equation safety verdict is returned.

    ``checked_terms`` counts matching power occurrences. Every other count is
    a number of distinct affected rows: the cell categories use the fitted
    exponent value in each row, and ``unsupported_powers`` counts rows affected
    by an exponent that is neither a declared parameter name nor a signed
    numeric literal. Positive integer literal powers add no category count.
    """
    if not isinstance(equation, str) or not equation.strip():
        raise ValueError("equation must be a nonempty string")
    names = _names(parameter_names)
    values = _params(fitted_params, len(names))
    try:
        tree = ast.parse(equation, mode="eval")
    except (SyntaxError, ValueError, RecursionError) as exc:
        raise ValueError("equation is not a valid expression") from exc

    index = {name: column for column, name in enumerate(names)}
    rows = range(len(values))
    checked_terms = 0
    negative, fractional, zero, unsupported = set(), set(), set(), set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.BinOp) or not isinstance(node.op, ast.Pow):
            continue
        if not _checked_base(node.left):
            continue
        checked_terms += 1
        exponent = node.right
        literal = _literal(exponent)
        if isinstance(exponent, ast.Name) and exponent.id in index:
            column = values[:, index[exponent.id]]
            negative.update(row for row in rows if column[row] < 0)
            zero.update(row for row in rows if column[row] == 0)
            fractional.update(row for row in rows if 0 < column[row] < 1)
        elif literal is not None:
            if literal < 0:
                negative.update(rows)
            elif literal == 0:
                zero.update(rows)
            elif 0 < literal < 1:
                fractional.update(rows)
        else:
            unsupported.update(rows)
    return {
        "checked_terms": int(checked_terms),
        "negative_exponent_cells": int(len(negative)),
        "fractional_cusp_cells": int(len(fractional)),
        "zero_exponent_cells": int(len(zero)),
        "unsupported_powers": int(len(unsupported)),
    }

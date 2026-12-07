"""Safe construction and evaluation of BaMFA linear and ratio expressions."""
from __future__ import annotations

from collections import OrderedDict
from math import isfinite
from typing import Mapping, Iterable

from .schema import (
    LinearExpression,
    LinearTerm,
    Variable,
    VariableRole,
    QuantityKind,
    RatioExpression,
)


class ExpressionEvaluationError(ValueError):
    """Raised when an expression cannot be evaluated from supplied values."""


def combine_terms(terms: Iterable[LinearTerm], *, drop_zeros: bool = True) -> tuple[LinearTerm, ...]:
    """Sum repeated variable coefficients without losing their net effect.

    Terms are combined only when both variable ID and coefficient unit match.
    Summation is important for self-loops: the same flow contributes +1 and
    -1 to a process balance and must cancel to zero, not be overwritten.
    """
    combined: OrderedDict[tuple[str, str | None], float] = OrderedDict()
    for term in terms:
        if not isinstance(term.coefficient, (int, float)) or isinstance(term.coefficient, bool):
            raise ValueError(f"Coefficient for {term.variable_id!r} must be numeric.")
        coefficient = float(term.coefficient)
        if not isfinite(coefficient):
            raise ValueError(f"Coefficient for {term.variable_id!r} must be finite.")
        key = (term.variable_id, term.coefficient_unit)
        combined[key] = combined.get(key, 0.0) + coefficient
    return tuple(
        LinearTerm(variable_id, coefficient, coefficient_unit)
        for (variable_id, coefficient_unit), coefficient in combined.items()
        if not (drop_zeros and coefficient == 0.0)
    )


def linear_expression(
    expression_id: str,
    terms: Iterable[LinearTerm],
    *,
    unit: str,
    constant: float = 0.0,
    label: str | None = None,
    source_references: tuple[str, ...] = (),
    combine: bool = True,
) -> LinearExpression:
    """Create a linear expression with duplicate coefficients combined."""
    final_terms = combine_terms(terms) if combine else tuple(terms)
    return LinearExpression(
        id=expression_id,
        terms=final_terms,
        unit=unit,
        constant=float(constant),
        label=label,
        source_references=source_references,
    )


def build_mass_balance_expression(
    process_id: str,
    variables: Iterable[Variable],
    *,
    expression_id: str,
    unit: str,
    include_stock_change: bool = True,
) -> LinearExpression:
    """Build Δstock + outflow − inflow = target for one process.

    A self-loop is encountered as both inflow and outflow. ``combine_terms``
    therefore cancels it exactly. Only mass variables participate in a mass
    balance; energy variables require a separate energy balance.
    """
    terms: list[LinearTerm] = []
    for variable in variables:
        if variable.quantity_kind != QuantityKind.MASS:
            continue
        if variable.role == VariableRole.STOCK_CHANGE:
            if include_stock_change and variable.process_id == process_id:
                terms.append(LinearTerm(variable.id, 1.0))
        elif variable.role == VariableRole.FLOW:
            if variable.source_process_id == process_id:
                terms.append(LinearTerm(variable.id, 1.0))
            if variable.target_process_id == process_id:
                terms.append(LinearTerm(variable.id, -1.0))
    return linear_expression(
        expression_id,
        terms,
        unit=unit,
        label=f"{process_id} mass balance",
    )


def evaluate_linear_expression(
    expression: LinearExpression,
    values: Mapping[str, float],
) -> float:
    """Evaluate a linear expression using values keyed by stable variable ID."""
    total = float(expression.constant)
    for term in expression.terms:
        if term.variable_id not in values:
            raise ExpressionEvaluationError(
                f"Expression {expression.id!r} requires variable {term.variable_id!r}."
            )
        value = values[term.variable_id]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(float(value)):
            raise ExpressionEvaluationError(
                f"Value for variable {term.variable_id!r} must be finite and numeric."
            )
        total += term.coefficient * float(value)
    if not isfinite(total):
        raise ExpressionEvaluationError(f"Expression {expression.id!r} evaluated to a non-finite value.")
    return total


def evaluate_ratio_expression(
    ratio: RatioExpression,
    linear_expressions: Mapping[str, LinearExpression],
    values: Mapping[str, float],
    *,
    denominator_tolerance: float = 0.0,
) -> float:
    """Evaluate a ratio without adding an artificial denominator epsilon."""
    if denominator_tolerance < 0 or not isfinite(denominator_tolerance):
        raise ValueError("denominator_tolerance must be finite and non-negative.")
    try:
        numerator_expression = linear_expressions[ratio.numerator_expression_id]
        denominator_expression = linear_expressions[ratio.denominator_expression_id]
    except KeyError as exc:
        raise ExpressionEvaluationError(
            f"Ratio {ratio.id!r} refers to an unknown linear expression {exc.args[0]!r}."
        ) from exc
    numerator = evaluate_linear_expression(numerator_expression, values)
    denominator = evaluate_linear_expression(denominator_expression, values)
    if abs(denominator) <= denominator_tolerance:
        raise ZeroDivisionError(
            f"Ratio {ratio.id!r} has a denominator ({denominator:g}) within the zero tolerance "
            f"({denominator_tolerance:g}). No epsilon was added."
        )
    result = numerator / denominator
    if not isfinite(result):
        raise ExpressionEvaluationError(f"Ratio {ratio.id!r} evaluated to a non-finite value.")
    return result


def expression_is_identically_zero(expression: LinearExpression) -> bool:
    """Return True only when no variable term or constant can contribute."""
    return expression.constant == 0.0 and all(term.coefficient == 0.0 for term in expression.terms)

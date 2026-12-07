import unittest

from core.expressions import (
    build_mass_balance_expression,
    combine_terms,
    evaluate_linear_expression,
    evaluate_ratio_expression,
    linear_expression,
)
from core.schema import (
    LinearExpression,
    LinearTerm,
    Process,
    RatioExpression,
    Variable,
)


class ExpressionTests(unittest.TestCase):
    def test_repeated_coefficients_are_summed(self):
        terms = combine_terms((LinearTerm("F0", 1), LinearTerm("F0", -1), LinearTerm("F1", 2)))
        self.assertEqual(terms, (LinearTerm("F1", 2.0),))

    def test_terms_with_different_coefficient_units_are_not_combined(self):
        terms = combine_terms((
            LinearTerm("F0", 1.0, "GJ/t"),
            LinearTerm("F0", 2.0, "MJ/t"),
        ))
        self.assertEqual(len(terms), 2)

    def test_self_loop_cancels_in_mass_balance(self):
        variables = (
            Variable.mass_flow(id="F_SELF", source_process_id="P0", target_process_id="P0", unit="t"),
            Variable.mass_flow(id="F_OUT", source_process_id="P0", target_process_id="P1", unit="t"),
            Variable.mass_flow(id="F_IN", source_process_id="P1", target_process_id="P0", unit="t"),
            Variable.stock_change(id="S0", process_id="P0", unit="t"),
        )
        expression = build_mass_balance_expression("P0", variables, expression_id="MB_P0", unit="t")
        self.assertEqual(expression.terms, (LinearTerm("F_OUT", 1.0), LinearTerm("F_IN", -1.0), LinearTerm("S0", 1.0)))

    def test_linear_expression_evaluation(self):
        expression = linear_expression("E", (LinearTerm("A", 2), LinearTerm("B", -1)), unit="kg", constant=3)
        self.assertEqual(evaluate_linear_expression(expression, {"A": 4, "B": 5}), 6.0)

    def test_ratio_expression_uses_actual_quotient(self):
        numerator = LinearExpression("NUM", (LinearTerm("A"),), "kg")
        denominator = LinearExpression("DEN", (LinearTerm("A"), LinearTerm("B")), "kg")
        ratio = RatioExpression("R", "NUM", "DEN")
        value = evaluate_ratio_expression(ratio, {"NUM": numerator, "DEN": denominator}, {"A": 2, "B": 6})
        self.assertEqual(value, 0.25)

    def test_zero_denominator_raises_without_epsilon(self):
        numerator = LinearExpression("NUM", (LinearTerm("A"),), "kg")
        denominator = LinearExpression("DEN", (LinearTerm("B"),), "kg")
        ratio = RatioExpression("R", "NUM", "DEN")
        with self.assertRaises(ZeroDivisionError):
            evaluate_ratio_expression(ratio, {"NUM": numerator, "DEN": denominator}, {"A": 2, "B": 0})


if __name__ == "__main__":
    unittest.main()

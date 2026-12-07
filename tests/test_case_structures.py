"""Structural regression tests for the audited Aluminium and Wood cases.

The fixtures preserve topology and expression membership, not raw observation
or prior quantities. Exact matrix and parameter equivalence is a later D05/D07
compiler gate, not claimed by these tests.
"""
import json
import unittest
from pathlib import Path

from core.profiles import get_profile
from core.schema import VariableRole, VariableStatus, project_from_dict
from core.validation import validate_project

FIXTURES = Path(__file__).parent / "fixtures"


class PublishedCaseStructureTests(unittest.TestCase):
    def load_case(self, case_id):
        payload = json.loads((FIXTURES / f"{case_id}_structure.json").read_text(encoding="utf-8"))
        project = project_from_dict(payload["project"])
        return payload, project

    def test_aluminium_structure(self):
        payload, project = self.load_case("aluminium")
        expected = payload["expected"]
        self.assertEqual(len(project.processes), expected["processes"])
        self.assertEqual(len(project.process_groups), expected["groups"])
        self.assertEqual(len(project.variables), expected["active_variables"] + expected["structural_zero_variables"])
        self.assertEqual(sum(v.role == VariableRole.STOCK_CHANGE and v.status == VariableStatus.LATENT for v in project.variables), expected["active_stock_variables"])
        self.assertEqual(sum(v.role == VariableRole.FLOW and v.status == VariableStatus.LATENT for v in project.variables), expected["active_flow_variables"])
        self.assertEqual(sum(v.status == VariableStatus.STRUCTURAL_ZERO for v in project.variables), expected["structural_zero_variables"])
        self.assertEqual(len(project.ratio_expressions), expected["ratios"])
        self.assertEqual(len(project.constraints), expected["mass_balance_constraints"])
        self.assertEqual(len(project.source_records), expected["source_records"])
        self.assertEqual(sum(not c.expression_id or not next(e for e in project.linear_expressions if e.id == c.expression_id).terms for c in project.constraints), expected["zero_mass_balance_rows"])
        report = validate_project(project, profile=get_profile(project.profile_id))
        self.assertTrue(report.is_valid, report.format())

    def test_wood_structure(self):
        payload, project = self.load_case("wood")
        expected = payload["expected"]
        self.assertEqual(len(project.processes), expected["processes"])
        self.assertEqual(len(project.process_groups), expected["groups"])
        self.assertEqual(len(project.variables), expected["active_variables"] + expected["structural_zero_variables"])
        self.assertEqual(sum(v.role == VariableRole.STOCK_CHANGE and v.status == VariableStatus.LATENT for v in project.variables), expected["active_stock_variables"])
        self.assertEqual(sum(v.role == VariableRole.FLOW and v.status == VariableStatus.LATENT for v in project.variables), expected["active_flow_variables"])
        self.assertEqual(sum(v.status == VariableStatus.STRUCTURAL_ZERO for v in project.variables), expected["structural_zero_variables"])
        self.assertEqual(len(project.ratio_expressions), expected["ratios"])
        self.assertEqual(len(project.constraints), expected["mass_balance_constraints"])
        self.assertEqual(len(project.source_records), expected["source_records"])
        self.assertEqual(sum(not next(e for e in project.linear_expressions if e.id == c.expression_id).terms for c in project.constraints), expected["zero_mass_balance_rows"])
        report = validate_project(project, profile=get_profile(project.profile_id))
        self.assertTrue(report.is_valid, report.format())

    def test_overlapping_groups_are_preserved(self):
        for case_id in ("aluminium", "wood"):
            _, project = self.load_case(case_id)
            memberships = {}
            for group in project.process_groups:
                for process_id in group.member_process_ids:
                    memberships.setdefault(process_id, set()).add(group.id)
            self.assertTrue(any(len(group_ids) > 1 for group_ids in memberships.values()), case_id)

    def test_aggregate_expressions_are_separate_from_process_groups_and_variables(self):
        for case_id in ("aluminium", "wood"):
            payload, project = self.load_case(case_id)
            aggregate_expressions = [e for e in project.linear_expressions if e.id.startswith("AGG_")]
            self.assertEqual(len(aggregate_expressions), payload["expected"]["aggregate_expressions"])
            self.assertFalse(any(v.id.startswith("AGG_") for v in project.variables))
            # Empty expressions are retained when the source aggregate has no active child terms.
            if case_id == "wood":
                self.assertTrue(any(not expression.terms for expression in aggregate_expressions))

    def test_ratio_terms_reference_existing_variables(self):
        for case_id in ("aluminium", "wood"):
            _, project = self.load_case(case_id)
            variable_ids = {v.id for v in project.variables}
            expressions = {e.id: e for e in project.linear_expressions}
            for ratio in project.ratio_expressions:
                self.assertTrue(expressions[ratio.numerator_expression_id].terms)
                self.assertTrue(expressions[ratio.denominator_expression_id].terms)
                for expression_id in (ratio.numerator_expression_id, ratio.denominator_expression_id):
                    self.assertTrue(all(term.variable_id in variable_ids for term in expressions[expression_id].terms))

    def test_mass_balance_terms_reference_existing_variables(self):
        for case_id in ("aluminium", "wood"):
            _, project = self.load_case(case_id)
            variable_ids = {v.id for v in project.variables}
            expressions = {e.id: e for e in project.linear_expressions}
            for constraint in project.constraints:
                self.assertTrue(all(term.variable_id in variable_ids for term in expressions[constraint.expression_id].terms))


if __name__ == "__main__":
    unittest.main()

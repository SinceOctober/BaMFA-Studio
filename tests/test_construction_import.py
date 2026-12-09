from __future__ import annotations

import hashlib
import json
import unittest
from pathlib import Path

import numpy as np

from core.compiler import compile_model
from core.construction_import import CONSTRUCTION_PROFILE_ID, import_construction
from core.profiles import CONSTRUCTION_AGGREGATES_2019, get_profile
from core.schema import ObservationStatus, PriorDisposition, VariableStatus, project_from_dict, project_to_dict
from core.validation import validate_for_inference


FIXTURE = Path(__file__).parent / "fixtures" / "construction_aggregates_2019"
REFERENCE = json.loads((FIXTURE / "reference.json").read_text(encoding="utf-8"))


def array_sha256(values) -> str:
    array = np.asarray(values, dtype="<f8", order="C")
    return hashlib.sha256(array.tobytes(order="C")).hexdigest()


class ConstructionImportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.project = import_construction(FIXTURE, model_unit="kt")
        cls.compiled = compile_model(cls.project)
        cls.noise_by_id = {noise.id: noise for noise in cls.compiled.noises}

    def test_reference_case_structure_counts(self):
        project = self.project
        counts = REFERENCE["counts"]
        self.assertEqual(len(project.processes), counts["processes"])
        self.assertEqual(len(project.process_groups), counts["process_groups"])
        self.assertEqual(len(project.variables), counts["unique_candidate_variables"])
        self.assertEqual(sum(v.status == VariableStatus.LATENT for v in project.variables), counts["active_variables"])
        self.assertEqual(sum(v.status == VariableStatus.STRUCTURAL_ZERO for v in project.variables), counts["structural_zero_variables"])
        self.assertEqual(len(project.observations), counts["stock_rows"] + counts["flow_rows"] + counts["ratio_rows"])
        self.assertEqual(len(project.ratio_expressions), counts["ratio_observations"])
        self.assertEqual(len(project.constraints), counts["mass_balance_constraints"])
        self.assertEqual(len(project.source_records), counts["source_records_including_auxiliary"])
        self.assertEqual(len(project.prior_evidence), counts["stock_prior_rows"] + counts["flow_prior_rows"])
        self.assertEqual(len(project.resolved_parameters.priors), counts["active_variables"])

    def test_exact_legacy_matrix_ratio_prior_and_noise_equivalence(self):
        compiled = self.compiled
        active = REFERENCE["indices"]["active"]
        variable_by_id = {v.id: v for v in self.project.variables}
        self.assertEqual([variable_by_id[v].metadata["legacy_index"] for v in compiled.variable_ids], active)

        linear_matrix = np.asarray([row.numerator.coefficients for row in compiled.linear_rows], dtype=float)
        observation_vector = np.asarray([row.observed for row in compiled.linear_rows], dtype=float)
        ratio_top = np.asarray([row.numerator.coefficients for row in compiled.ratio_rows], dtype=float)
        ratio_bottom = np.asarray([row.denominator.coefficients for row in compiled.ratio_rows], dtype=float)
        ratio_vector = np.asarray([row.observed for row in compiled.ratio_rows], dtype=float)
        prior_location = np.asarray([prior.location for prior in compiled.priors], dtype=float)
        prior_variance = np.asarray([prior.source_variance for prior in compiled.priors], dtype=float)
        observation_sd = np.asarray([self.noise_by_id[row.noise_id].fixed_sd for row in compiled.linear_rows[:19]])
        ratio_sd = np.asarray([self.noise_by_id[row.noise_id].fixed_sd for row in compiled.ratio_rows])

        arrays = {
            "design_matrix_active": linear_matrix,
            "observation_vector": observation_vector,
            "ratio_top_active": ratio_top,
            "ratio_bottom_active": ratio_bottom,
            "ratio_vector": ratio_vector,
            "prior_location_active": prior_location,
            "prior_variance_active": prior_variance,
            "fixed_observation_sd": observation_sd,
            "fixed_ratio_sd": ratio_sd,
        }
        for name, values in arrays.items():
            with self.subTest(array=name):
                self.assertEqual(array_sha256(values), REFERENCE["array_sha256"][name])

        self.assertEqual(linear_matrix.shape, (59, 165))
        self.assertEqual(ratio_top.shape, (81, 165))
        self.assertEqual(ratio_bottom.shape, (81, 165))
        self.assertEqual(len(compiled.linear_rows), 59)
        self.assertEqual(len(compiled.ratio_rows), 81)

    def test_fixed_noise_and_likelihood_rules(self):
        profile = get_profile(self.project.profile_id)
        self.assertEqual(profile, CONSTRUCTION_AGGREGATES_2019)
        self.assertEqual(profile.reference_noise_mode, "fixed")
        self.assertTrue(profile.ratio_likelihood_enabled)
        self.assertEqual(profile.likelihood_rule.stock_observation, "normal")
        self.assertEqual(profile.likelihood_rule.flow_observation, "truncated_normal")
        self.assertEqual(profile.balance_noise.fixed_sd, 300.0)
        self.assertEqual(self.noise_by_id["noise:mass-balance"].fixed_sd, 300.0)
        self.assertEqual(self.noise_by_id["noise:mass-balance"].target_ids, tuple(c.id for c in self.project.constraints))
        self.assertTrue(all(row.distribution == "normal" for row in self.compiled.ratio_rows))
        self.assertTrue(all(row.distribution == "truncated_normal" for row in self.compiled.linear_rows if row.kind == "observation" and row.id.startswith("flow:")))

    def test_hierarchical_noise_is_explicit_and_balance_remains_fixed(self):
        project = import_construction(FIXTURE, model_unit="kt", noise_mode="hierarchical")
        noise = {item.id: item for item in project.resolved_parameters.noise_specifications}
        observation_noise = [item for item in noise.values() if item.target_kind == "observation"]
        self.assertEqual(len(observation_noise), 100)
        self.assertTrue(all(item.distribution.value == "inverse_gamma" for item in observation_noise))
        self.assertTrue(all(item.alpha == 4.0 and item.beta > 0 for item in observation_noise))
        balance = noise["noise:mass-balance"]
        self.assertEqual(balance.distribution.value, "fixed")
        self.assertEqual(balance.fixed_sd, 300.0)

    def test_ratio_switch_disables_likelihood_without_removing_expressions(self):
        project = import_construction(FIXTURE, model_unit="kt", ratios_enabled=False)
        self.assertEqual(len(project.ratio_expressions), 81)
        ratio_observations = [o for o in project.observations if o.id.startswith("ratio:")]
        self.assertEqual(len(ratio_observations), 81)
        self.assertTrue(all(o.status == ObservationStatus.DISABLED for o in ratio_observations))
        compiled = compile_model(project)
        self.assertEqual(len(compiled.ratio_rows), 0)
        self.assertEqual(len(compiled.linear_rows), 59)

    def test_scale_changes_mass_values_priors_and_balance_sd_once(self):
        scaled = import_construction(FIXTURE, model_unit="Mt", scale=1000.0)
        compiled = compile_model(scaled)
        self.assertAlmostEqual(compiled.linear_rows[0].observed, self.compiled.linear_rows[0].observed / 1000.0)
        self.assertAlmostEqual(compiled.priors[0].location, self.compiled.priors[0].location / 1000.0)
        self.assertAlmostEqual(compiled.priors[0].source_variance, self.compiled.priors[0].source_variance / 1_000_000.0)
        noise = {item.id: item for item in compiled.noises}
        self.assertAlmostEqual(noise["noise:mass-balance"].fixed_sd, 0.3)
        self.assertEqual([row.observed for row in compiled.ratio_rows], [row.observed for row in self.compiled.ratio_rows])

    def test_overlapping_process_groups_and_source_label_variants_are_preserved(self):
        self.assertEqual(len(self.project.process_groups), 35)
        names = {group.name for group in self.project.process_groups}
        self.assertIn("Landfill", names)
        self.assertIn("Lanfill", names)
        self.assertIn("Manufacturing_Waste", names)
        self.assertIn("Manfacturing_Waste", names)
        memberships = {}
        for group in self.project.process_groups:
            for member in group.member_process_ids:
                memberships.setdefault(member, 0)
                memberships[member] += 1
        self.assertTrue(any(count > 1 for count in memberships.values()))
        report = validate_for_inference(self.project)
        self.assertTrue(any(issue.code == "group.overlap_supported" for issue in report.issues))

    def test_only_selected_40_process_balances_are_created(self):
        indices = [constraint.metadata["legacy_process_index"] for constraint in self.project.constraints]
        self.assertEqual(indices, list(range(2, 42)))
        self.assertEqual({constraint.kind.value for constraint in self.project.constraints}, {"mass_balance"})

    def test_auxiliary_table_is_provenance_only(self):
        without_aux = import_construction(FIXTURE, model_unit="kt", include_auxiliary=False)
        self.assertEqual(len(self.project.source_records) - len(without_aux.source_records), 13)
        self.assertEqual(len(self.project.variables), len(without_aux.variables))
        self.assertEqual(len(self.project.observations), len(without_aux.observations))
        self.assertFalse(self.project.metadata["auxiliary_table_used_for_inference"])

    def test_source_hashes_match_reference_files(self):
        self.assertEqual(dict(self.project.resolved_parameters.source_hashes), REFERENCE["source_sha256"])

    def test_prior_evidence_records_parent_allocation_and_child_overrides(self):
        dispositions = {item.disposition for item in self.project.prior_evidence}
        self.assertIn(PriorDisposition.USED, dispositions)
        self.assertIn(PriorDisposition.OVERRIDDEN, dispositions)
        self.assertTrue(all(item.target_variable_id or item.target_expression_id for item in self.project.prior_evidence))
        self.assertTrue(any(item.target_expression_id for item in self.project.prior_evidence))

    def test_schema_v2_round_trip(self):
        restored = project_from_dict(project_to_dict(self.project))
        self.assertEqual(restored, self.project)
        validate_for_inference(restored).raise_for_errors()

    def test_profile_and_provenance_record_active_notebook_prior_path(self):
        self.assertEqual(self.project.profile_id, CONSTRUCTION_PROFILE_ID)
        self.assertIn("commented out", self.project.metadata["prior_construction"])
        self.assertEqual(self.project.metadata["scale"], 1.0)
        self.assertEqual(self.project.location, "England")
        self.assertEqual(self.project.period, "2019")


if __name__ == "__main__":
    unittest.main()

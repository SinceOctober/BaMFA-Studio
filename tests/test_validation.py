import unittest

from core.profiles import (
    ALUMINIUM_ELEMENTTRACKER_ARCHIVE,
    ALUMINIUM_WANG_ARCHIVE,
    NATIVE_BAMFA,
    WOOD_ELEMENTTRACKER_ARCHIVE,
)
from core.schema import (
    ConstraintKind,
    LinearExpression,
    LinearTerm,
    ModelKind,
    NoiseDistribution,
    NoiseSpecification,
    Observation,
    ObservationStatus,
    PhysicalConstraint,
    PriorSpecification,
    Process,
    Project,
    QuantityKind,
    RatioExpression,
    ResolvedModelParameters,
    ResultArtifact,
    ResultManifest,
    SamplingConfig,
    Support,
    SupportKind,
    Variable,
    VariableRole,
    VariableStatus,
)
from core.validation import validate_for_inference, validate_project


class ValidationTests(unittest.TestCase):
    def make_complete_project(self):
        processes = (Process("P0", "Source"), Process("P1", "Processor"))
        variables = (
            Variable.mass_flow(id="F0", source_process_id="P0", target_process_id="P1", unit="t"),
            Variable.stock_change(id="S1", process_id="P1", unit="t"),
        )
        expression = LinearExpression("E0", (LinearTerm("F0"),), "t")
        observation = Observation("O0", "E0", 0.0, "t", noise_specification_id="N0")
        prior = PriorSpecification("PR0", "F0", "truncated_normal", 10.0, 5.0, lower_bound=0.0)
        prior_stock = PriorSpecification("PR1", "S1", "normal", 0.0, 2.0)
        noise = NoiseSpecification(
            id="N0", target_ids=("O0",), target_kind="observation",
            distribution=NoiseDistribution.FIXED, fixed_sd=0.1,
        )
        resolved = ResolvedModelParameters(
            profile_id=NATIVE_BAMFA.id,
            profile_version=NATIVE_BAMFA.version,
            priors=(prior, prior_stock),
            noise_specifications=(noise,),
        )
        return Project(
            project_id="valid-project", name="Valid", model_kind=ModelKind.BAMFA,
            unit_system="SI", period="2026", processes=processes,
            variables=variables, linear_expressions=(expression,),
            observations=(observation,), resolved_parameters=resolved,
            profile_id=NATIVE_BAMFA.id, profile_version=NATIVE_BAMFA.version,
        )

    def test_complete_project_passes_inference_gate(self):
        report = validate_for_inference(self.make_complete_project(), profile=NATIVE_BAMFA)
        self.assertTrue(report.is_valid, report.format())

    def test_zero_is_valid_observation_but_missing_requires_none(self):
        project = self.make_complete_project()
        report = validate_project(project, profile=NATIVE_BAMFA)
        self.assertTrue(report.is_valid, report.format())
        bad = Observation("O_BAD", "E0", 0.0, "t", status=ObservationStatus.MISSING)
        bad_project = Project(
            project_id=project.project_id, name=project.name, model_kind=project.model_kind,
            unit_system=project.unit_system, period=project.period, processes=project.processes,
            variables=project.variables, linear_expressions=project.linear_expressions,
            observations=(bad,), resolved_parameters=project.resolved_parameters,
            profile_id=project.profile_id, profile_version=project.profile_version,
        )
        codes = {issue.code for issue in validate_project(bad_project, profile=NATIVE_BAMFA).errors}
        self.assertIn("observation.missing_has_value", codes)

    def test_mass_flow_rejects_untruncated_normal_prior(self):
        project = self.make_complete_project()
        bad_prior = PriorSpecification("PR_BAD", "F0", "normal", 10.0, 2.0)
        resolved = ResolvedModelParameters(
            profile_id=NATIVE_BAMFA.id,
            profile_version=NATIVE_BAMFA.version,
            priors=(bad_prior, project.resolved_parameters.priors[1]),
            noise_specifications=project.resolved_parameters.noise_specifications,
        )
        bad_project = Project(
            **{**project.__dict__, "resolved_parameters": resolved}
        )
        codes = {issue.code for issue in validate_project(bad_project, profile=NATIVE_BAMFA).errors}
        self.assertIn("prior.support_mismatch", codes)

    def test_derived_variable_cycles_are_rejected(self):
        processes = (Process("P0", "Source"),)
        variables = (
            Variable(id="D0", quantity_kind=QuantityKind.MASS, role=VariableRole.STOCK_CHANGE, unit="t", status=VariableStatus.DERIVED, process_id="P0", expression_id="E0"),
            Variable(id="D1", quantity_kind=QuantityKind.MASS, role=VariableRole.STOCK_CHANGE, unit="t", status=VariableStatus.DERIVED, process_id="P0", expression_id="E1"),
        )
        expressions = (
            LinearExpression("E0", (LinearTerm("D1"),), "t"),
            LinearExpression("E1", (LinearTerm("D0"),), "t"),
        )
        project = Project("p", "P", ModelKind.BAMFA, "SI", "2026", processes, variables, linear_expressions=expressions)
        codes = {issue.code for issue in validate_project(project).errors}
        self.assertIn("variable.derived_cycle", codes)

    def test_expression_unit_mismatch_is_rejected(self):
        project = self.make_complete_project()
        bad_observation = Observation("O_BAD", "E0", 1.0, "kg", noise_specification_id="N0")
        bad_project = Project(
            **{**project.__dict__, "observations": (bad_observation,)}
        )
        codes = {issue.code for issue in validate_project(bad_project, profile=NATIVE_BAMFA).errors}
        self.assertIn("observation.unit_mismatch", codes)

    def test_bamefa_can_represent_fixed_specific_enthalpy_coupling(self):
        processes = (Process("P0", "Source"), Process("P1", "Process"))
        mass_flow = Variable.mass_flow(
            id="MASS_FLOW", source_process_id="P0", target_process_id="P1", unit="Mt/yr",
        )
        energy_flow = Variable(
            id="ENERGY_FLOW", quantity_kind=QuantityKind.ENERGY,
            role=VariableRole.FLOW, unit="PJ/yr", support=Support(SupportKind.REAL),
            status=VariableStatus.DERIVED, source_process_id="P0", target_process_id="P1",
            expression_id="ENERGY_FROM_MASS",
        )
        expressions = (
            LinearExpression("ENERGY_FROM_MASS", (LinearTerm("MASS_FLOW", 1.87, "PJ/Mt"),), "PJ/yr"),
            LinearExpression("ENERGY_BALANCE_P1", (LinearTerm("ENERGY_FLOW", 1.0),), "PJ/yr"),
        )
        constraint = PhysicalConstraint(
            "ENERGY_BAL_P1", "ENERGY_BALANCE_P1", 0.0, "PJ/yr",
            ConstraintKind.ENERGY_BALANCE, process_id="P1",
        )
        project = Project(
            "bamefa-test", "BaMEFA coupling test", ModelKind.BAMEFA, "SI", "2026",
            processes, (mass_flow, energy_flow), linear_expressions=expressions,
            constraints=(constraint,), profile_id=NATIVE_BAMFA.id,
            profile_version=NATIVE_BAMFA.version,
        )
        report = validate_project(project, profile=NATIVE_BAMFA)
        self.assertTrue(report.is_valid, report.format())
        self.assertNotIn("unit.expression_conversion", {issue.code for issue in report.warnings})

    def test_structural_zero_is_not_a_missing_observation(self):
        p = Process("P0", "Source")
        v = Variable.mass_flow(
            id="F_ZERO", source_process_id="P0", target_process_id="P0", unit="t",
            status=VariableStatus.STRUCTURAL_ZERO, fixed_value=0.0,
        )
        project = Project("p", "P", ModelKind.BAMFA, "SI", "2026", (p,), (v,))
        codes = {issue.code for issue in validate_project(project).errors}
        self.assertNotIn("variable.structural_zero_value", codes)

    def test_structural_zero_must_be_exactly_zero(self):
        p = Process("P0", "Source")
        v = Variable.mass_flow(
            id="F_ZERO", source_process_id="P0", target_process_id="P0", unit="t",
            status=VariableStatus.STRUCTURAL_ZERO, fixed_value=1.0,
        )
        project = Project("p", "P", ModelKind.BAMFA, "SI", "2026", (p,), (v,))
        codes = {issue.code for issue in validate_project(project).errors}
        self.assertIn("variable.structural_zero_value", codes)

    def test_ratio_with_identically_zero_denominator_is_rejected(self):
        p = Process("P0", "Source")
        v = Variable.mass_flow(id="F0", source_process_id="P0", target_process_id="P0", unit="t")
        expressions = (
            LinearExpression("NUM", (LinearTerm("F0"),), "t"),
            LinearExpression("DEN", (), "t", constant=0.0),
        )
        ratio = RatioExpression("R0", "NUM", "DEN")
        project = Project("p", "P", ModelKind.BAMFA, "SI", "2026", (p,), (v,), linear_expressions=expressions, ratio_expressions=(ratio,))
        codes = {issue.code for issue in validate_project(project).errors}
        self.assertIn("ratio.zero_denominator", codes)

    def test_missing_prior_is_warning_in_draft_and_error_before_inference(self):
        project = Project(
            "p", "P", ModelKind.BAMFA, "SI", "2026",
            (Process("P0", "Source"),),
            (Variable.mass_flow(id="F0", source_process_id="P0", target_process_id="P0", unit="t"),),
            profile_id=NATIVE_BAMFA.id, profile_version=NATIVE_BAMFA.version,
            resolved_parameters=ResolvedModelParameters(NATIVE_BAMFA.id, NATIVE_BAMFA.version, ()),
        )
        draft_codes = {issue.code for issue in validate_project(project, profile=NATIVE_BAMFA).warnings}
        strict_codes = {issue.code for issue in validate_for_inference(project, profile=NATIVE_BAMFA).errors}
        self.assertIn("prior.missing_latent", draft_codes)
        self.assertIn("prior.missing_latent", strict_codes)

    def test_reference_profiles_preserve_case_specific_rules(self):
        aluminium = ALUMINIUM_WANG_ARCHIVE
        wood = WOOD_ELEMENTTRACKER_ARCHIVE
        self.assertEqual(aluminium.prior_rule.explicit_variance_multiplier, 40.0)
        self.assertEqual(aluminium.prior_rule.zero_flow_location, 0.01)
        self.assertTrue(aluminium.prior_rule.observation_seeded)
        self.assertEqual(aluminium.balance_noise.scope, "shared")
        self.assertFalse(aluminium.ratio_likelihood_enabled)
        self.assertEqual(wood.prior_rule.default_stock_location, 0.0)
        self.assertEqual(wood.prior_rule.default_flow_location_source, "mean_eligible_flow_prior")
        self.assertEqual(wood.prior_rule.explicit_variance_multiplier, 42.0)
        self.assertEqual(wood.prior_rule.missing_quantity_variance_multiplier, 42.0)
        self.assertTrue(wood.prior_rule.priorvar_is_variance)
        self.assertEqual(wood.balance_noise.mode, "fixed")
        self.assertEqual(wood.balance_noise.fixed_sd, 0.5)
        self.assertTrue(wood.ratio_likelihood_enabled)

    def test_aluminium_reference_profiles_differ_only_in_ratio_switch(self):
        self.assertEqual(ALUMINIUM_WANG_ARCHIVE.prior_rule, ALUMINIUM_ELEMENTTRACKER_ARCHIVE.prior_rule)
        self.assertEqual(ALUMINIUM_WANG_ARCHIVE.observation_noise, ALUMINIUM_ELEMENTTRACKER_ARCHIVE.observation_noise)
        self.assertFalse(ALUMINIUM_WANG_ARCHIVE.ratio_likelihood_enabled)
        self.assertTrue(ALUMINIUM_ELEMENTTRACKER_ARCHIVE.ratio_likelihood_enabled)

    def test_sampling_and_result_manifest_must_match_model_snapshot(self):
        project = self.make_complete_project()
        fingerprint = "a" * 64
        resolved = ResolvedModelParameters(
            profile_id=NATIVE_BAMFA.id,
            profile_version=NATIVE_BAMFA.version,
            priors=project.resolved_parameters.priors,
            noise_specifications=project.resolved_parameters.noise_specifications,
            model_fingerprint=fingerprint,
        )
        config = SamplingConfig("SAMP0", chains=2, draws_per_chain=100, tune_per_chain=100)
        result = ResultManifest(
            id="RUN0", model_fingerprint=fingerprint, sampling_config_id="SAMP0",
            variable_ids=("F0", "S1"), observation_ids=("O0",),
            artifacts=(ResultArtifact("posterior_archive", "results/posterior.npz", "b" * 64, "application/x-npz"),),
        )
        complete = Project(**{
            **project.__dict__, "resolved_parameters": resolved,
            "sampling_configs": (config,), "result_manifests": (result,),
        })
        report = validate_project(complete, profile=NATIVE_BAMFA)
        self.assertTrue(report.is_valid, report.format())
        stale_result = ResultManifest(
            id="RUN0", model_fingerprint="c" * 64, sampling_config_id="SAMP0",
            variable_ids=("F0", "S1"), observation_ids=("O0",), status="current",
            artifacts=(ResultArtifact("posterior_archive", "results/posterior.npz", "b" * 64),),
        )
        mismatch = Project(**{**complete.__dict__, "result_manifests": (stale_result,)})
        codes = {issue.code for issue in validate_project(mismatch, profile=NATIVE_BAMFA).errors}
        self.assertIn("result.fingerprint_mismatch", codes)

    def test_shared_hierarchical_noise_can_target_multiple_constraints(self):
        noise = NoiseSpecification(
            id="N_SHARED", target_ids=("C0", "C1"), target_kind="constraint",
            distribution=NoiseDistribution.INVERSE_GAMMA, scope="shared", alpha=4.0, beta=0.15,
        )
        self.assertEqual(noise.scope, "shared")
        self.assertEqual(len(noise.target_ids), 2)


if __name__ == "__main__":
    unittest.main()

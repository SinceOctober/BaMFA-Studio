import unittest

from core.schema import (
    ConstraintKind,
    LinearExpression,
    LinearTerm,
    ModelKind,
    Observation,
    ObservationStatus,
    Process,
    ProcessGroup,
    Project,
    QuantityKind,
    NoiseDistribution,
    NoiseSpecification,
    PriorSpecification,
    ResolvedModelParameters,
    ResultArtifact,
    ResultManifest,
    SamplingConfig,
    RatioExpression,
    Support,
    SupportKind,
    Variable,
    VariableRole,
    VariableStatus,
    project_from_dict,
    project_to_dict,
)


class SchemaTests(unittest.TestCase):
    def make_project(self):
        processes = (Process("P0", "Source"), Process("P1", "Processor"))
        variables = (
            Variable.mass_flow(id="F0", source_process_id="P0", target_process_id="P1", unit="t"),
            Variable.stock_change(id="S1", process_id="P1", unit="t"),
        )
        expression = LinearExpression("E0", (LinearTerm("F0"),), "t")
        return Project(
            project_id="test-project",
            name="Test project",
            model_kind=ModelKind.BAMFA,
            unit_system="SI",
            period="2026",
            processes=processes,
            variables=variables,
            process_groups=(ProcessGroup("G0", "All", ("P0", "P1")),),
            linear_expressions=(expression,),
            observations=(Observation("O0", "E0", 0.0, "t", ObservationStatus.OBSERVED),),
        )

    def test_round_trip_preserves_types_and_zero_observation(self):
        original = self.make_project()
        restored = project_from_dict(project_to_dict(original))
        self.assertEqual(restored, original)
        self.assertEqual(restored.observations[0].value, 0.0)
        self.assertEqual(restored.variables[0].support.kind, SupportKind.NONNEGATIVE)

    def test_mass_flow_and_stock_change_have_different_supports(self):
        project = self.make_project()
        flow, stock = project.variables
        self.assertEqual(flow.support.kind, SupportKind.NONNEGATIVE)
        self.assertEqual(flow.role, VariableRole.FLOW)
        self.assertEqual(stock.support.kind, SupportKind.REAL)
        self.assertEqual(stock.role, VariableRole.STOCK_CHANGE)

    def test_energy_quantity_is_separate_from_mass_role(self):
        energy = Variable(
            id="E_FLOW",
            quantity_kind=QuantityKind.ENERGY,
            role=VariableRole.FLOW,
            unit="GJ",
            support=Support(SupportKind.REAL),
            source_process_id="P0",
            target_process_id="P1",
        )
        self.assertEqual(energy.quantity_kind, QuantityKind.ENERGY)
        self.assertEqual(energy.support.kind, SupportKind.REAL)

    def test_resolved_parameters_round_trip_preserves_sd_and_shared_noise(self):
        project = self.make_project()
        resolved = ResolvedModelParameters(
            profile_id="native-bamfa",
            profile_version="1.0.0",
            priors=(PriorSpecification("PR0", "F0", "truncated_normal", 10.0, 2.0, lower_bound=0.0, source_variance=4.0),),
            noise_specifications=(NoiseSpecification(
                id="N_SHARED", target_ids=("C0", "C1"), target_kind="constraint",
                distribution=NoiseDistribution.INVERSE_GAMMA, scope="shared", alpha=4.0, beta=0.3,
            ),),
        )
        project = Project(
            **{**project.__dict__, "resolved_parameters": resolved}
        )
        restored = project_from_dict(project_to_dict(project))
        self.assertEqual(restored.resolved_parameters.priors[0].scale, 2.0)
        self.assertEqual(restored.resolved_parameters.priors[0].source_variance, 4.0)
        self.assertEqual(restored.resolved_parameters.noise_specifications[0].target_ids, ("C0", "C1"))
        self.assertEqual(restored.resolved_parameters.noise_specifications[0].distribution, NoiseDistribution.INVERSE_GAMMA)

    def test_sampling_and_result_manifests_round_trip(self):
        project = self.make_project()
        fingerprint = "a" * 64
        config = SamplingConfig("SAMP0", chains=2, draws_per_chain=500, tune_per_chain=500)
        result = ResultManifest(
            id="RUN0", model_fingerprint=fingerprint, sampling_config_id="SAMP0",
            variable_ids=("F0", "S1"), observation_ids=("O0",),
            artifacts=(ResultArtifact("posterior_archive", "results/posterior.npz", "b" * 64, "application/x-npz"),),
        )
        restored = project_from_dict(project_to_dict(Project(
            **{**project.__dict__, "sampling_configs": (config,), "result_manifests": (result,)}
        )))
        self.assertEqual(restored.sampling_configs[0], config)
        self.assertEqual(restored.result_manifests[0], result)

    def test_project_serialisation_is_json_compatible(self):
        payload = project_to_dict(self.make_project())
        self.assertEqual(payload["model_kind"], "bamfa")
        self.assertEqual(payload["variables"][0]["quantity_kind"], "mass")
        self.assertEqual(payload["variables"][0]["support"]["kind"], "nonnegative")


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

from dataclasses import replace
import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np
import xarray as xr

from core.fingerprint import model_fingerprint, refresh_result_status
from core.project_archive import build_project_archive, extract_result_bundles, load_project_archive
from core.results import attach_result_bundle, save_result_bundle
from core.results._compat import build_inference_data
from core.schema import (
    LinearExpression,
    LinearTerm,
    ModelKind,
    NoiseDistribution,
    NoiseSpecification,
    Observation,
    ObservationStatus,
    PriorSpecification,
    Process,
    Project,
    QuantityKind,
    ResolvedModelParameters,
    SamplingConfig,
    Support,
    SupportKind,
    Variable,
    VariableRole,
)
from core.expressions import linear_expression


def small_project() -> Project:
    processes = (Process("P000", "Source"), Process("P001", "Sink"))
    variable = Variable(
        id="F000_001",
        quantity_kind=QuantityKind.MASS,
        role=VariableRole.FLOW,
        unit="t",
        support=Support(SupportKind.NONNEGATIVE, lower_bound=0.0),
        source_process_id="P000",
        target_process_id="P001",
    )
    expression = linear_expression("expr:obs", [LinearTerm("F000_001", 1.0)], unit="t")
    observation = Observation(
        id="obs:flow",
        expression_id="expr:obs",
        value=10.0,
        unit="t",
        status=ObservationStatus.OBSERVED,
        likelihood_distribution="truncated_normal",
        noise_specification_id="noise:obs",
    )
    prior = PriorSpecification(
        id="prior:F000_001",
        variable_id="F000_001",
        distribution="truncated_normal",
        location=10.0,
        scale=3.0,
        lower_bound=0.0,
        source_variance=9.0,
        profile_id="native-bamfa",
        profile_version="1.0.0",
    )
    noise = NoiseSpecification(
        id="noise:obs",
        target_ids=("obs:flow",),
        target_kind="observation",
        distribution=NoiseDistribution.FIXED,
        scope="fixed",
        fixed_sd=1.0,
    )
    resolved = ResolvedModelParameters(
        profile_id="native-bamfa",
        profile_version="1.0.0",
        priors=(prior,),
        noise_specifications=(noise,),
    )
    return Project(
        project_id="project-test",
        name="Small test project",
        model_kind=ModelKind.BAMFA,
        unit_system="t",
        period="2024",
        processes=processes,
        variables=(variable,),
        linear_expressions=(expression,),
        observations=(observation,),
        resolved_parameters=resolved,
        profile_id="native-bamfa",
        profile_version="1.0.0",
    )


def synthetic_idata():
    rng = np.random.default_rng(42)
    posterior = xr.Dataset(
        {"theta": (("chain", "draw", "variable_id"), rng.normal(10, 1, size=(2, 20, 1)))},
        coords={"variable_id": ["F000_001"]},
    )
    sample_stats = xr.Dataset(
        {
            "diverging": (("chain", "draw"), np.zeros((2, 20), dtype=bool)),
            "energy": (("chain", "draw"), rng.normal(0, 1, size=(2, 20))),
            "tree_depth": (("chain", "draw"), np.ones((2, 20), dtype=int)),
        }
    )
    observed_data = xr.Dataset({"obs": (("observation_id",), np.array([10.0]))}, coords={"observation_id": ["obs:flow"]})
    predictive = xr.Dataset(
        {"obs": (("chain", "draw", "observation_id"), rng.normal(10, 1, size=(2, 20, 1)))},
        coords={"observation_id": ["obs:flow"]},
    )
    return build_inference_data({
        "posterior": posterior,
        "sample_stats": sample_stats,
        "observed_data": observed_data,
        "posterior_predictive": predictive,
    })


class ProjectArchiveTests(unittest.TestCase):
    def test_model_fingerprint_ignores_project_display_name(self):
        project = small_project()
        renamed = replace(project, name="Renamed project")
        self.assertEqual(model_fingerprint(project), model_fingerprint(renamed))

    def test_model_fingerprint_changes_when_prior_changes(self):
        project = small_project()
        changed_prior = replace(project.resolved_parameters.priors[0], location=11.0)
        changed_resolved = replace(project.resolved_parameters, priors=(changed_prior,))
        changed = replace(project, resolved_parameters=changed_resolved)
        self.assertNotEqual(model_fingerprint(project), model_fingerprint(changed))

    def test_model_only_archive_round_trip(self):
        project = small_project()
        payload = build_project_archive(project)
        loaded = load_project_archive(payload)
        self.assertEqual(loaded.project.project_id, project.project_id)
        self.assertEqual(loaded.project.variables, project.variables)
        self.assertEqual(loaded.result_files, {})
        self.assertEqual(loaded.manifest["schema_version"], 2)

    def test_result_bundle_attach_archive_round_trip_and_extract(self):
        project = small_project()
        fingerprint = model_fingerprint(project)
        config = SamplingConfig(
            id="sampling-001", chains=2, draws_per_chain=20, tune_per_chain=10,
            cores=1, seed=42, target_accept=0.95, max_treedepth=10,
        )
        with tempfile.TemporaryDirectory() as temporary:
            run_dir = Path(temporary) / "run-001"
            run_dir.mkdir()
            save_result_bundle(
                synthetic_idata(), run_dir,
                model_fingerprint=fingerprint,
                run_id="run-001",
                sampling_settings={"chains": 2, "draws": 20, "tune": 10, "seed": 42},
                provenance={"input_sha256": "test"},
            )
            project_with_result = attach_result_bundle(project, run_dir, config)
            self.assertEqual(len(project_with_result.result_manifests), 1)
            self.assertEqual(project_with_result.result_manifests[0].status, "current")
            payload = build_project_archive(
                project_with_result,
                result_directories={"run-001": run_dir},
            )
            loaded = load_project_archive(payload)
            self.assertEqual(loaded.project.result_manifests[0].id, "run-001")
            self.assertEqual(loaded.project.result_manifests[0].status, "current")
            self.assertEqual(set(loaded.result_files), {
                "results/run-001/metadata.json", "results/run-001/posterior.npz"
            })
            extracted = extract_result_bundles(loaded, Path(temporary) / "restored")
            self.assertTrue(extracted["results/run-001/posterior.npz"].is_file())
            self.assertTrue(extracted["results/run-001/metadata.json"].is_file())

    def test_result_is_preserved_and_marked_stale_after_model_edit(self):
        project = small_project()
        fingerprint = model_fingerprint(project)
        config = SamplingConfig(id="sampling-001", chains=2, draws_per_chain=20, tune_per_chain=10)
        with tempfile.TemporaryDirectory() as temporary:
            run_dir = Path(temporary) / "run-001"
            run_dir.mkdir()
            save_result_bundle(synthetic_idata(), run_dir, model_fingerprint=fingerprint, run_id="run-001")
            attached = attach_result_bundle(project, run_dir, config)
            changed_prior = replace(attached.resolved_parameters.priors[0], location=12.0)
            changed = replace(attached, resolved_parameters=replace(attached.resolved_parameters, priors=(changed_prior,)))
            stale = refresh_result_status(changed)
            self.assertEqual(len(stale.result_manifests), 1)
            self.assertEqual(stale.result_manifests[0].status, "stale")
            archive = build_project_archive(stale, result_directories={"run-001": run_dir})
            loaded = load_project_archive(archive)
            self.assertEqual(loaded.project.result_manifests[0].status, "stale")
            self.assertIn("results/run-001/posterior.npz", loaded.result_files)

    def test_attach_rejects_result_from_another_model(self):
        project = small_project()
        config = SamplingConfig(id="sampling-001")
        with tempfile.TemporaryDirectory() as temporary:
            save_result_bundle(synthetic_idata(), temporary, model_fingerprint="different-model", run_id="run-001")
            with self.assertRaisesRegex(ValueError, "fingerprint"):
                attach_result_bundle(project, temporary, config)

    def test_archive_rejects_path_traversal_member(self):
        output = io.BytesIO()
        with zipfile.ZipFile(output, "w") as archive:
            archive.writestr("../escape.txt", b"x")
        with self.assertRaisesRegex(ValueError, "Unsafe"):
            load_project_archive(output.getvalue())

    def test_archive_rejects_model_checksum_mismatch(self):
        payload = build_project_archive(small_project())
        original = {}
        with zipfile.ZipFile(io.BytesIO(payload), "r") as archive:
            for name in archive.namelist():
                original[name] = archive.read(name)
        original["model.json"] += b" "
        output = io.BytesIO()
        with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for name, data in original.items():
                archive.writestr(name, data)
        with self.assertRaisesRegex(ValueError, "integrity"):
            load_project_archive(output.getvalue())

    def test_result_directory_mapping_must_be_complete(self):
        project = small_project()
        fingerprint = model_fingerprint(project)
        config = SamplingConfig(id="sampling-001", chains=2, draws_per_chain=20, tune_per_chain=10)
        with tempfile.TemporaryDirectory() as temporary:
            run_dir = Path(temporary) / "run-001"
            run_dir.mkdir()
            save_result_bundle(synthetic_idata(), run_dir, model_fingerprint=fingerprint, run_id="run-001")
            attached = attach_result_bundle(project, run_dir, config)
            with self.assertRaisesRegex(ValueError, "result_directories"):
                build_project_archive(attached)


if __name__ == "__main__":
    unittest.main()

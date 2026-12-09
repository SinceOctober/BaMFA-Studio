from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import xarray as xr

from core.results import (
    diagnostic_summary,
    export_result_tables,
    load_result_bundle,
    posterior_predictive_checks,
    posterior_summary,
    save_result_bundle,
)
from core.results._compat import build_inference_data


def make_idata():
    rng = np.random.default_rng(17)
    posterior = xr.Dataset(
        {
            "flow": (("chain", "draw", "flow_id"), rng.normal(10, 1, size=(2, 100, 2))),
            "stock": (("chain", "draw"), rng.normal(2, 0.2, size=(2, 100))),
        },
        coords={"flow_id": ["A_to_B", "B_to_C"]},
    )
    sample_stats = xr.Dataset(
        {
            "diverging": (("chain", "draw"), np.zeros((2, 100), dtype=bool)),
            "lp": (("chain", "draw"), rng.normal(-10, 1, size=(2, 100))),
            "energy": (("chain", "draw"), rng.normal(0, 1, size=(2, 100))),
            "tree_depth": (("chain", "draw"), np.ones((2, 100), dtype=int)),
        }
    )
    observed_data = xr.Dataset({"obs": (("obs_id",), np.array([9.8, 10.2]))}, coords={"obs_id": [0, 1]})
    posterior_predictive = xr.Dataset(
        {"obs": (("chain", "draw", "obs_id"), rng.normal([9.9, 10.1], 0.3, size=(2, 100, 2)))},
        coords={"obs_id": [0, 1]},
    )
    return build_inference_data(
        {
            "posterior": posterior,
            "sample_stats": sample_stats,
            "observed_data": observed_data,
            "posterior_predictive": posterior_predictive,
        }
    )


class ResultManagementTests(unittest.TestCase):
    def test_round_trip_preserves_samples_dims_coords_and_fingerprint(self):
        with tempfile.TemporaryDirectory() as temporary:
            idata = make_idata()
            metadata = save_result_bundle(
                idata,
                temporary,
                model_fingerprint="model-sha-001",
                sampling_settings={"chains": 2, "draws": 100},
            )
            loaded, loaded_metadata = load_result_bundle(
                temporary, expected_model_fingerprint="model-sha-001"
            )
            np.testing.assert_array_equal(loaded.posterior["flow"].values, idata.posterior["flow"].values)
            self.assertEqual(loaded.posterior["flow"].dims, idata.posterior["flow"].dims)
            self.assertEqual(loaded.posterior.coords["flow_id"].values.tolist(), ["A_to_B", "B_to_C"])
            self.assertEqual(loaded_metadata["model_fingerprint"], "model-sha-001")
            self.assertEqual(metadata["divergence_count"], 0)

    def test_stale_fingerprint_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            save_result_bundle(make_idata(), temporary, model_fingerprint="old-model")
            with self.assertRaisesRegex(ValueError, "fingerprint"):
                load_result_bundle(temporary, expected_model_fingerprint="new-model")

    def test_checksum_mismatch_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            save_result_bundle(make_idata(), temporary, model_fingerprint="model")
            with (Path(temporary) / "posterior.npz").open("ab") as handle:
                handle.write(b"tamper")
            with self.assertRaisesRegex(ValueError, "checksum"):
                load_result_bundle(temporary)

    def test_summary_diagnostics_and_predictive_checks(self):
        with tempfile.TemporaryDirectory() as temporary:
            idata = make_idata()
            summary = posterior_summary(idata)
            diagnostics, metrics = diagnostic_summary(idata)
            predictive = posterior_predictive_checks(idata)
            self.assertIn("mean", summary.columns)
            self.assertIn("r_hat", diagnostics.columns)
            self.assertEqual(metrics["divergence_count"], 0)
            diagnostics, metrics = diagnostic_summary(idata, max_treedepth=1)
            self.assertEqual(metrics["tree_depth_hit_count"], 200)
            self.assertEqual(len(metrics["bfmi_by_chain"]), 2)
            self.assertEqual(len(predictive), 2)
            self.assertEqual(predictive["covered_95"].dtype, bool)

            paths = export_result_tables(idata, temporary)
            self.assertEqual(
                set(paths),
                {"posterior_summary", "diagnostics", "predictive_checks", "mass_balance_residuals", "diagnostic_metrics"},
            )
            for path in paths.values():
                self.assertTrue(path.exists())

    def test_npz_is_loaded_without_pickle(self):
        with tempfile.TemporaryDirectory() as temporary:
            save_result_bundle(make_idata(), temporary, model_fingerprint="model")
            with np.load(Path(temporary) / "posterior.npz", allow_pickle=False) as archive:
                self.assertTrue(archive.files)
                self.assertTrue(all(archive[key].dtype.kind in "biufc" for key in archive.files))


    def test_existing_result_run_is_never_overwritten(self):
        with tempfile.TemporaryDirectory() as temporary:
            idata = make_idata()
            save_result_bundle(idata, temporary, model_fingerprint="model", run_id="run-001")
            with self.assertRaises(FileExistsError):
                save_result_bundle(idata, temporary, model_fingerprint="model", run_id="run-002")

    def test_unsafe_posterior_path_is_rejected(self):
        import json
        with tempfile.TemporaryDirectory() as temporary:
            save_result_bundle(make_idata(), temporary, model_fingerprint="model")
            path = Path(temporary) / "metadata.json"
            metadata = json.loads(path.read_text())
            metadata["posterior_file"] = "../outside.npz"
            path.write_text(json.dumps(metadata))
            with self.assertRaisesRegex(ValueError, "unsafe relative path"):
                load_result_bundle(temporary)

    def test_metadata_shape_mismatch_is_rejected(self):
        import json
        with tempfile.TemporaryDirectory() as temporary:
            save_result_bundle(make_idata(), temporary, model_fingerprint="model")
            path = Path(temporary) / "metadata.json"
            metadata = json.loads(path.read_text())
            metadata["variables"][0]["shape"][0] += 1
            path.write_text(json.dumps(metadata))
            with self.assertRaisesRegex(ValueError, "dimension size|shape mismatch"):
                load_result_bundle(temporary)

    def test_npz_duplicate_entries_are_rejected(self):
        import hashlib
        import json
        import zipfile
        with tempfile.TemporaryDirectory() as temporary:
            save_result_bundle(make_idata(), temporary, model_fingerprint="model")
            posterior = Path(temporary) / "posterior.npz"
            duplicate = Path(temporary) / "duplicate.npz"
            with zipfile.ZipFile(duplicate, "w") as archive:
                archive.writestr("array_00000.npy", b"first")
                archive.writestr("array_00000.npy", b"second")
            duplicate.replace(posterior)
            metadata_path = Path(temporary) / "metadata.json"
            metadata = json.loads(metadata_path.read_text())
            metadata["posterior_sha256"] = hashlib.sha256(posterior.read_bytes()).hexdigest()
            metadata_path.write_text(json.dumps(metadata))
            with self.assertRaisesRegex(ValueError, "duplicate array entries"):
                load_result_bundle(temporary)

    def test_non_numeric_data_variable_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            idata = build_inference_data(
                {
                    "posterior": xr.Dataset({"x": (("chain", "draw"), np.ones((2, 5)))}),
                    "observed_data": xr.Dataset({"label": (("obs",), np.array(["a", "b"]))}),
                }
            )
            with self.assertRaisesRegex(TypeError, "Non-numeric"):
                save_result_bundle(idata, temporary, model_fingerprint="model")


if __name__ == "__main__":
    unittest.main()

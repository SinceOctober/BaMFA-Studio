"""Attach immutable result bundles to Schema v2 Projects."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from ..fingerprint import model_fingerprint, refresh_result_status
from ..schema import ResultArtifact, ResultManifest, SamplingConfig
from .manifest import read_metadata, sha256_file

_KIND_BY_FILENAME = {
    "posterior.npz": "posterior",
    "metadata.json": "metadata",
    "posterior-summary.csv": "summary",
    "diagnostics.csv": "diagnostics",
    "predictive-checks.csv": "predictive_checks",
    "mass-balance-residuals.csv": "mass_balance_residuals",
    "diagnostic-metrics.json": "diagnostic_metrics",
}


def attach_result_bundle(project, bundle_dir: str | Path, sampling_config: SamplingConfig):
    """Return a new Project with a result manifest linked to an immutable run.

    The bundle must already have been created by ``save_result_bundle``. Its
    fingerprint is checked against the current project before attachment.
    Existing run IDs cannot be replaced.
    """
    if project.resolved_parameters is None:
        raise ValueError("Resolve model priors and noise before attaching inference results.")
    if not isinstance(sampling_config, SamplingConfig):
        raise TypeError("sampling_config must be a Schema v2 SamplingConfig.")
    if any(item.id == sampling_config.id for item in project.sampling_configs):
        existing = next(item for item in project.sampling_configs if item.id == sampling_config.id)
        if existing != sampling_config:
            raise ValueError(f"SamplingConfig ID {sampling_config.id!r} already exists with different settings.")
    root = Path(bundle_dir)
    metadata = read_metadata(root / "metadata.json")
    fingerprint = model_fingerprint(project)
    if metadata["model_fingerprint"] != fingerprint:
        raise ValueError("Result bundle fingerprint does not match the current Schema v2 model.")
    settings = metadata.get("sampling_settings", {})
    setting_aliases = {
        "chains": sampling_config.chains,
        "draws": sampling_config.draws_per_chain,
        "draws_per_chain": sampling_config.draws_per_chain,
        "tune": sampling_config.tune_per_chain,
        "tune_per_chain": sampling_config.tune_per_chain,
        "seed": sampling_config.seed,
        "target_accept": sampling_config.target_accept,
        "max_treedepth": sampling_config.max_treedepth,
        "cores": sampling_config.cores,
    }
    for key, expected in setting_aliases.items():
        if key in settings and settings[key] != expected:
            raise ValueError(f"SamplingConfig field {key!r} does not match the saved result metadata.")
    run_id = metadata["run_id"]
    if any(result.id == run_id for result in project.result_manifests):
        raise FileExistsError(f"Result run {run_id!r} already exists in this project.")

    files = sorted(path for path in root.iterdir() if path.is_file() and not path.name.endswith(".tmp"))
    if {path.name for path in files}.issuperset({"posterior.npz", "metadata.json"}) is False:
        raise ValueError("A result bundle requires posterior.npz and metadata.json.")
    artifacts = []
    for path in files:
        if path.is_symlink() or path.name not in _KIND_BY_FILENAME:
            raise ValueError(f"Unsupported or unsafe result file in run directory: {path.name!r}.")
        artifacts.append(
            ResultArtifact(
                kind=_KIND_BY_FILENAME[path.name],
                path=f"results/{run_id}/{path.name}",
                sha256=sha256_file(path),
                media_type="application/octet-stream" if path.suffix == ".npz" else "application/json" if path.suffix == ".json" else "text/csv",
                metadata={"filename": path.name},
            )
        )

    sampling_configs = list(project.sampling_configs)
    if not any(item.id == sampling_config.id for item in sampling_configs):
        sampling_configs.append(sampling_config)
    result = ResultManifest(
        id=run_id,
        model_fingerprint=fingerprint,
        sampling_config_id=sampling_config.id,
        variable_ids=tuple(v.id for v in project.variables if v.status.value == "latent"),
        observation_ids=tuple(o.id for o in project.observations if o.status.value == "observed"),
        artifacts=tuple(artifacts),
        created_at=metadata.get("created_at"),
        status="current",
        metadata={
            "result_format": metadata.get("format"),
            "result_format_version": metadata.get("format_version"),
            "run_id": run_id,
            "provenance": metadata.get("provenance", {}),
        },
    )
    updated = replace(
        project,
        sampling_configs=tuple(sampling_configs),
        result_manifests=tuple((*project.result_manifests, result)),
        resolved_parameters=replace(project.resolved_parameters, model_fingerprint=fingerprint),
    )
    return refresh_result_status(updated)


__all__ = ["attach_result_bundle"]

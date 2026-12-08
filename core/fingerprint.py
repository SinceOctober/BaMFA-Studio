"""Stable scientific model fingerprints and result staleness helpers."""
from __future__ import annotations

import hashlib
import json
from dataclasses import replace

from .schema import Project, project_to_dict


def model_fingerprint(project: Project) -> str:
    """Hash scientific model state, excluding run history and UI identity.

    Project display name/ID, sampling configurations, result manifests and the
    stored fingerprint itself do not alter the mathematical model snapshot.
    Priors, noise, observations, constraints, profiles, units, source records
    and source metadata remain part of the hash.
    """
    payload = project_to_dict(project)
    payload.pop("project_id", None)
    payload.pop("name", None)
    payload.pop("sampling_configs", None)
    payload.pop("result_manifests", None)
    resolved = payload.get("resolved_parameters")
    if isinstance(resolved, dict):
        resolved["model_fingerprint"] = None
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def refresh_result_status(project: Project) -> Project:
    """Return a project with current/stale result states aligned to its model."""
    fingerprint = model_fingerprint(project)
    manifests = tuple(
        replace(result, status="current" if result.model_fingerprint == fingerprint else "stale")
        for result in project.result_manifests
    )
    resolved = project.resolved_parameters
    if resolved is not None:
        resolved = replace(resolved, model_fingerprint=fingerprint)
    return replace(project, resolved_parameters=resolved, result_manifests=manifests)


__all__ = ["model_fingerprint", "refresh_result_status"]

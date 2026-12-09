"""Strict JSON metadata and integrity helpers for posterior result bundles."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
from typing import Any, Mapping

FORMAT_VERSION = 1
MAX_METADATA_BYTES = 10 * 1024 * 1024
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_RUN_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def json_safe(value: Any) -> Any:
    """Convert JSON-compatible metadata, including NumPy scalar/array values."""
    if hasattr(value, "item"):
        try:
            return json_safe(value.item())
        except (ValueError, TypeError):
            pass
    if hasattr(value, "tolist"):
        try:
            return json_safe(value.tolist())
        except (ValueError, TypeError):
            pass
    if isinstance(value, Mapping):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    raise TypeError(f"Metadata value of type {type(value).__name__} is not JSON-compatible.")


def validate_relative_path(value: Any, *, expected_name: str | None = None) -> str:
    if not isinstance(value, str) or not value or "\\" in value:
        raise ValueError("Result metadata contains an invalid relative path.")
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or not path.parts or any(part in {"", "."} for part in path.parts):
        raise ValueError("Result metadata contains an unsafe relative path.")
    if expected_name is not None and (len(path.parts) != 1 or path.name != expected_name):
        raise ValueError(f"Result metadata must reference {expected_name!r} in its run directory.")
    return value


def build_metadata(
    *,
    model_fingerprint: str,
    sampling_settings: Mapping[str, Any] | None,
    groups: list[dict[str, Any]],
    variables: list[dict[str, Any]],
    posterior_file: str,
    posterior_sha256: str,
    divergence_count: int | None,
    run_id: str,
    provenance: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    if not isinstance(model_fingerprint, str) or not model_fingerprint.strip():
        raise ValueError("model_fingerprint must be a non-empty string")
    if not isinstance(run_id, str) or not _RUN_ID.fullmatch(run_id):
        raise ValueError("run_id must contain 1–80 safe filename characters.")
    validate_relative_path(posterior_file, expected_name="posterior.npz")
    if not isinstance(posterior_sha256, str) or not _SHA256.fullmatch(posterior_sha256):
        raise ValueError("posterior_sha256 must be a lowercase SHA-256 digest.")
    if divergence_count is not None and (type(divergence_count) is not int or divergence_count < 0):
        raise ValueError("divergence_count must be a non-negative integer or None.")
    payload = {
        "format": "bamfa-studio-posterior-npz",
        "format_version": FORMAT_VERSION,
        "run_id": run_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "model_fingerprint": model_fingerprint,
        "sampling_settings": json_safe(dict(sampling_settings or {})),
        "provenance": json_safe(dict(provenance or {})),
        "posterior_file": posterior_file,
        "posterior_sha256": posterior_sha256,
        "divergence_count": divergence_count,
        "groups": json_safe(groups),
        "variables": json_safe(variables),
    }
    # Enforce strict JSON here, before any file is committed.
    json.dumps(payload, allow_nan=False)
    return payload


def write_json_atomic(path: str | Path, payload: Mapping[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    encoded = json.dumps(json_safe(payload), indent=2, sort_keys=True, allow_nan=False).encode("utf-8") + b"\n"
    if len(encoded) > MAX_METADATA_BYTES:
        raise ValueError("Result metadata exceeds the permitted size.")
    try:
        with temporary.open("wb") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _validate_metadata(payload: Any) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValueError("Result metadata must be a JSON object.")
    if payload.get("format") != "bamfa-studio-posterior-npz":
        raise ValueError("Unsupported result bundle format")
    if payload.get("format_version") != FORMAT_VERSION:
        raise ValueError(f"Unsupported result format version: {payload.get('format_version')}")
    if not isinstance(payload.get("model_fingerprint"), str) or not payload["model_fingerprint"].strip():
        raise ValueError("Result metadata has no model fingerprint.")
    if not isinstance(payload.get("run_id"), str) or not _RUN_ID.fullmatch(payload["run_id"]):
        raise ValueError("Result metadata has an invalid run ID.")
    validate_relative_path(payload.get("posterior_file"), expected_name="posterior.npz")
    if not isinstance(payload.get("posterior_sha256"), str) or not _SHA256.fullmatch(payload["posterior_sha256"]):
        raise ValueError("Result metadata has an invalid posterior checksum.")
    if not isinstance(payload.get("sampling_settings"), dict) or not isinstance(payload.get("provenance", {}), dict):
        raise ValueError("Result metadata sampling_settings and provenance must be JSON objects.")
    divergence_count = payload.get("divergence_count")
    if divergence_count is not None and (type(divergence_count) is not int or divergence_count < 0):
        raise ValueError("Result metadata divergence_count is invalid.")
    groups = payload.get("groups")
    variables = payload.get("variables")
    if not isinstance(groups, list) or not isinstance(variables, list):
        raise ValueError("Result metadata groups and variables must be lists.")
    if len(groups) > 1000 or len(variables) > 10000:
        raise ValueError("Result metadata declares too many groups or arrays.")
    group_names: set[str] = set()
    for group in groups:
        if not isinstance(group, dict) or not isinstance(group.get("name"), str) or not group["name"]:
            raise ValueError("Result metadata contains an invalid group record.")
        if group["name"] in group_names:
            raise ValueError(f"Duplicate result group name: {group['name']}")
        group_names.add(group["name"])
        if not isinstance(group.get("attrs", {}), dict) or not isinstance(group.get("coords", {}), dict):
            raise ValueError(f"Invalid attributes or coordinates for result group {group['name']!r}.")
    variable_keys: set[str] = set()
    variable_names: set[tuple[str, str]] = set()
    for variable in variables:
        if not isinstance(variable, dict):
            raise ValueError("Result metadata contains an invalid variable record.")
        group = variable.get("group")
        name = variable.get("name")
        key = variable.get("npz_key")
        dims = variable.get("dims")
        shape = variable.get("shape")
        dtype = variable.get("dtype")
        if group not in group_names or not isinstance(name, str) or not name:
            raise ValueError("Result metadata variable has an invalid group or name.")
        if not isinstance(key, str) or not re.fullmatch(r"array_[0-9]{5}", key) or key in variable_keys:
            raise ValueError("Result metadata contains a duplicate or invalid NPZ array key.")
        variable_keys.add(key)
        if (group, name) in variable_names:
            raise ValueError(f"Duplicate result variable {group}.{name}.")
        variable_names.add((group, name))
        if not isinstance(dims, list) or any(not isinstance(dim, str) or not dim for dim in dims) or len(set(dims)) != len(dims):
            raise ValueError(f"Invalid dimensions for result variable {group}.{name}.")
        if not isinstance(shape, list) or len(shape) != len(dims) or any(type(size) is not int or size < 0 for size in shape):
            raise ValueError(f"Invalid shape for result variable {group}.{name}.")
        if not isinstance(dtype, str) or not dtype:
            raise ValueError(f"Invalid dtype for result variable {group}.{name}.")
        if not isinstance(variable.get("attrs", {}), dict):
            raise ValueError(f"Invalid attributes for result variable {group}.{name}.")
    return payload


def read_metadata(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    if path.stat().st_size > MAX_METADATA_BYTES:
        raise ValueError("Result metadata exceeds the permitted size.")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("Result metadata is not valid UTF-8 JSON.") from exc
    return _validate_metadata(payload)


__all__ = [
    "FORMAT_VERSION",
    "MAX_METADATA_BYTES",
    "build_metadata",
    "json_safe",
    "read_metadata",
    "sha256_file",
    "validate_relative_path",
    "write_json_atomic",
]

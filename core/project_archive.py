"""Safe Schema v2 .bamfa archive creation and loading.

This module is separate from the v0.3 ``project_io.py`` reader. It never loads
pickle files or executes archive content. Result runs are immutable bundles
linked by a model fingerprint and individual SHA-256 checksums.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import stat
import tempfile
import zipfile
from typing import Mapping

from .fingerprint import model_fingerprint, refresh_result_status
from .schema import Project, project_from_dict, project_to_dict
from .validation import validate_project

FORMAT_ID = "bamfa-studio-project"
FORMAT_VERSION = 1
SCHEMA_VERSION = 2
from .version import VERSION as APP_VERSION
MAX_ARCHIVE_BYTES = 100 * 1024 * 1024
MAX_UNCOMPRESSED_BYTES = 150 * 1024 * 1024
MAX_MODEL_BYTES = 20 * 1024 * 1024
MAX_MEMBER_BYTES = 100 * 1024 * 1024
MAX_MANIFEST_BYTES = 10 * 1024 * 1024


@dataclass(frozen=True)
class LoadedProjectArchive:
    project: Project
    manifest: dict
    result_files: Mapping[str, bytes]


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _json_bytes(value) -> bytes:
    return json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False).encode("utf-8")


def _safe_archive_path(value: str) -> PurePosixPath:
    if not isinstance(value, str) or not value or "\\" in value:
        raise ValueError("Project archive contains an invalid path.")
    path = PurePosixPath(value)
    if path.is_absolute() or not path.parts or ".." in path.parts or any(part in {"", "."} for part in path.parts):
        raise ValueError(f"Unsafe project archive path: {value!r}.")
    return path


def _artifact_payloads(project: Project, result_directories: Mapping[str, str | Path] | None) -> dict[str, bytes]:
    payloads: dict[str, bytes] = {}
    result_directories = dict(result_directories or {})
    expected_run_ids = {result.id for result in project.result_manifests}
    if set(result_directories) != expected_run_ids:
        if expected_run_ids or result_directories:
            raise ValueError(
                "result_directories must provide exactly one directory for each result run in the Project."
            )
    for result in project.result_manifests:
        root = Path(result_directories[result.id]).resolve()
        if not root.is_dir():
            raise ValueError(f"Result directory for run {result.id!r} does not exist.")
        for artifact in result.artifacts:
            path = _safe_archive_path(artifact.path)
            prefix = PurePosixPath("results") / result.id
            if path.parts[:2] != prefix.parts:
                raise ValueError(f"Result artifact {artifact.path!r} must be stored under results/{result.id}/.")
            relative = PurePosixPath(*path.parts[2:])
            if len(relative.parts) != 1:
                raise ValueError("Result bundles currently require flat run directories.")
            local = root / relative.name
            if local.is_symlink() or not local.is_file():
                raise ValueError(f"Missing or unsafe result artifact: {artifact.path!r}.")
            data = local.read_bytes()
            if _sha256(data) != artifact.sha256:
                raise ValueError(f"Result artifact checksum mismatch: {artifact.path!r}.")
            if artifact.path in payloads:
                raise ValueError(f"Duplicate project archive path: {artifact.path!r}.")
            payloads[artifact.path] = data
    return payloads


def build_project_archive(
    project: Project,
    *,
    result_directories: Mapping[str, str | Path] | None = None,
    app_version: str = APP_VERSION,
) -> bytes:
    """Build a portable Schema v2 .bamfa ZIP archive.

    The project is copied with current/stale result status recalculated. Model
    and result artifacts are checksummed; no files are extracted or executed.
    """
    if not isinstance(project, Project):
        raise TypeError("Expected a Schema v2 Project.")
    project = refresh_result_status(project)
    report = validate_project(project)
    report.raise_for_errors()
    model_payload = _json_bytes(project_to_dict(project))
    if len(model_payload) > MAX_MODEL_BYTES:
        raise ValueError("Schema v2 model JSON exceeds the permitted size.")
    files: dict[str, bytes] = {"model.json": model_payload}
    files.update(_artifact_payloads(project, result_directories))
    if sum(len(value) for value in files.values()) > MAX_UNCOMPRESSED_BYTES:
        raise ValueError("Uncompressed project contents exceed the permitted size.")

    fingerprint = model_fingerprint(project)
    manifest = {
        "format": FORMAT_ID,
        "format_version": FORMAT_VERSION,
        "schema_version": SCHEMA_VERSION,
        "app_version": str(app_version),
        "project_id": project.project_id,
        "created_at": project.metadata.get("created_at", _utc_now()),
        "saved_at": _utc_now(),
        "model_sha256": _sha256(model_payload),
        "model_fingerprint": fingerprint,
        "result_runs": [result.id for result in project.result_manifests],
        "files_sha256": {name: _sha256(data) for name, data in sorted(files.items())},
    }
    files["manifest.json"] = _json_bytes(manifest)

    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for name, payload in files.items():
            archive.writestr(name, payload)
    payload = output.getvalue()
    if len(payload) > MAX_ARCHIVE_BYTES:
        raise ValueError("Compressed project archive exceeds the 100 MB limit.")
    return payload


def _read_archive(payload: bytes) -> dict[str, bytes]:
    if not isinstance(payload, (bytes, bytearray)):
        raise TypeError("Project archive payload must be bytes.")
    if len(payload) > MAX_ARCHIVE_BYTES:
        raise ValueError("Project archive exceeds the 100 MB upload limit.")
    try:
        archive = zipfile.ZipFile(io.BytesIO(payload), "r")
    except zipfile.BadZipFile as exc:
        raise ValueError("This is not a valid BaMFA Studio project archive.") from exc
    with archive:
        infos = archive.infolist()
        names = [info.filename for info in infos]
        if len(names) != len(set(names)):
            raise ValueError("Project archive contains duplicate member names.")
        total = 0
        for info in infos:
            _safe_archive_path(info.filename)
            mode = (info.external_attr >> 16) & 0o170000
            if info.is_dir() or mode == stat.S_IFLNK:
                raise ValueError("Project archive contains a directory or symbolic link entry.")
            if info.file_size > MAX_MEMBER_BYTES:
                raise ValueError(f"Project archive member {info.filename!r} exceeds the size limit.")
            total += info.file_size
            if info.compress_size and info.file_size > 1_000_000 and info.file_size / info.compress_size > 1000:
                raise ValueError("Project archive contains an excessive compression ratio.")
        if total > MAX_UNCOMPRESSED_BYTES:
            raise ValueError("Uncompressed project contents exceed the 150 MB limit.")
        return {name: archive.read(name) for name in names}


def _validate_result_metadata(project: Project, files: Mapping[str, bytes]) -> None:
    configs = {config.id for config in project.sampling_configs}
    for result in project.result_manifests:
        if result.sampling_config_id not in configs:
            raise ValueError(f"Result run {result.id!r} references an unknown SamplingConfig.")
        if result.status == "current" and result.model_fingerprint != model_fingerprint(project):
            raise ValueError(f"Result run {result.id!r} is incorrectly marked current.")
        by_kind = {artifact.kind: artifact for artifact in result.artifacts}
        if "posterior" not in by_kind or "metadata" not in by_kind:
            raise ValueError(f"Result run {result.id!r} must include posterior and metadata artifacts.")
        metadata_path = by_kind["metadata"].path
        posterior_path = by_kind["posterior"].path
        try:
            result_metadata = json.loads(files[metadata_path].decode("utf-8"))
        except (KeyError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Result run {result.id!r} has invalid metadata JSON.") from exc
        if result_metadata.get("format") != "bamfa-studio-posterior-npz" or result_metadata.get("format_version") != 1:
            raise ValueError(f"Result run {result.id!r} has an unsupported result bundle format.")
        if result_metadata.get("run_id") != result.id:
            raise ValueError(f"Result run ID mismatch for {result.id!r}.")
        if result_metadata.get("model_fingerprint") != result.model_fingerprint:
            raise ValueError(f"Result model fingerprint mismatch for run {result.id!r}.")
        if result_metadata.get("posterior_file") != "posterior.npz":
            raise ValueError(f"Result run {result.id!r} has an invalid posterior file reference.")
        if _sha256(files[posterior_path]) != result_metadata.get("posterior_sha256"):
            raise ValueError(f"Result posterior checksum mismatch for run {result.id!r}.")


def load_project_archive(payload: bytes) -> LoadedProjectArchive:
    """Load a Schema v2 archive, validating paths, checksums and model schema."""
    files = _read_archive(payload)
    if not {"manifest.json", "model.json"}.issubset(files):
        raise ValueError("Project archive is missing manifest.json or model.json.")
    if len(files["manifest.json"]) > MAX_MANIFEST_BYTES or len(files["model.json"]) > MAX_MODEL_BYTES:
        raise ValueError("Project manifest or model definition exceeds the permitted size.")
    try:
        manifest = json.loads(files["manifest.json"].decode("utf-8"))
        model_data = json.loads(files["model.json"].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("Project manifest or model JSON is invalid.") from exc
    if not isinstance(manifest, dict) or manifest.get("format") != FORMAT_ID:
        raise ValueError("ZIP file is not a BaMFA Studio project.")
    if manifest.get("format_version") != FORMAT_VERSION or manifest.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Unsupported BaMFA Studio project format or Schema version.")
    if _sha256(files["model.json"]) != manifest.get("model_sha256"):
        raise ValueError("Schema v2 model JSON failed its integrity check.")

    try:
        project = project_from_dict(model_data)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("model.json is not a valid Schema v2 Project.") from exc
    report = validate_project(project)
    report.raise_for_errors()
    fingerprint = model_fingerprint(project)
    if fingerprint != manifest.get("model_fingerprint"):
        raise ValueError("Project model fingerprint does not match the manifest.")
    if manifest.get("project_id") != project.project_id:
        raise ValueError("Project ID does not match the archive manifest.")

    checksum_map = manifest.get("files_sha256")
    expected_checksum_names = set(files) - {"manifest.json"}
    if not isinstance(checksum_map, dict) or set(checksum_map) != expected_checksum_names:
        raise ValueError("Project archive integrity map is incomplete or contains unexpected paths.")
    for name, expected_hash in checksum_map.items():
        if not isinstance(expected_hash, str) or _sha256(files[name]) != expected_hash:
            raise ValueError(f"Project archive member failed its checksum: {name}.")

    result_runs = [result.id for result in project.result_manifests]
    if manifest.get("result_runs") != result_runs:
        raise ValueError("Result run index does not match the Schema v2 model.")
    expected_result_paths = {
        artifact.path for result in project.result_manifests for artifact in result.artifacts
    }
    actual_result_paths = set(files) - {"manifest.json", "model.json"}
    if expected_result_paths != actual_result_paths:
        raise ValueError("Project archive result files do not match the Schema v2 result manifests.")
    for result in project.result_manifests:
        for artifact in result.artifacts:
            if _sha256(files[artifact.path]) != artifact.sha256:
                raise ValueError(f"Result artifact checksum mismatch: {artifact.path}.")
    _validate_result_metadata(project, files)

    result_files = {name: data for name, data in files.items() if name.startswith("results/")}
    return LoadedProjectArchive(project=project, manifest=manifest, result_files=result_files)


def extract_result_bundles(loaded: LoadedProjectArchive, destination_dir: str | Path) -> dict[str, Path]:
    """Safely materialise verified result files beneath a caller-selected root."""
    root = Path(destination_dir)
    root.mkdir(parents=True, exist_ok=True)
    root_resolved = root.resolve()
    output: dict[str, Path] = {}
    for relative_name, payload in loaded.result_files.items():
        relative = _safe_archive_path(relative_name)
        target = root.joinpath(*relative.parts)
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.is_symlink() or not target.parent.resolve().is_relative_to(root_resolved):
            raise ValueError(f"Unsafe result extraction destination: {relative_name}.")
        temporary = target.with_name(target.name + ".tmp")
        try:
            with temporary.open("wb") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, target)
        finally:
            temporary.unlink(missing_ok=True)
        output[relative_name] = target
    return output


__all__ = [
    "APP_VERSION",
    "FORMAT_ID",
    "LoadedProjectArchive",
    "build_project_archive",
    "extract_result_bundles",
    "load_project_archive",
]

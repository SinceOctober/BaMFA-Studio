"""Safe NPZ persistence for ArviZ InferenceData result bundles."""
from __future__ import annotations

import os
from pathlib import Path
import platform
import re
import sys
import uuid
import zipfile
from importlib.metadata import PackageNotFoundError, version
from typing import Any, Mapping

import numpy as np
import xarray as xr

from .manifest import (
    build_metadata,
    json_safe,
    read_metadata,
    sha256_file,
    write_json_atomic,
)
from ._compat import build_inference_data, group_dataset, group_names

_METADATA_NAME = "metadata.json"
_POSTERIOR_NAME = "posterior.npz"
MAX_POSTERIOR_BYTES = 256 * 1024 * 1024
MAX_POSTERIOR_UNCOMPRESSED_BYTES = 1024 * 1024 * 1024
MAX_ARRAY_BYTES = 512 * 1024 * 1024
MAX_ARRAYS = 10000


def _is_numeric_array(array: np.ndarray) -> bool:
    return array.dtype.kind in "biufc"


def _software_versions() -> dict[str, str]:
    packages = ("numpy", "scipy", "pymc", "pytensor", "arviz", "xarray", "pandas")
    versions: dict[str, str] = {"python": platform.python_version(), "implementation": platform.python_implementation()}
    for package in packages:
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            continue
    return versions


def _extract_divergence_count(idata: Any) -> int | None:
    if "sample_stats" not in group_names(idata):
        return None
    stats = group_dataset(idata, "sample_stats")
    if "diverging" not in stats:
        return None
    values = np.asarray(stats["diverging"].values)
    return int(np.count_nonzero(values))


def _dimension_sizes(dataset: xr.Dataset) -> dict[str, int]:
    return {str(name): int(size) for name, size in dataset.sizes.items()}


def _validate_dataset_for_storage(group_name: str, dataset: xr.Dataset) -> None:
    if not isinstance(dataset, xr.Dataset):
        raise TypeError(f"Result group {group_name!r} is not an xarray Dataset.")
    dims = _dimension_sizes(dataset)
    for coordinate_name, coordinate in dataset.coords.items():
        if any(dim not in dims for dim in coordinate.dims):
            raise ValueError(f"Coordinate {group_name}.{coordinate_name} references an unknown dimension.")
        expected = tuple(dims[dim] for dim in coordinate.dims)
        if tuple(coordinate.shape) != expected:
            raise ValueError(f"Coordinate {group_name}.{coordinate_name} has inconsistent dimensions.")
        json_safe(np.asarray(coordinate.values))
    for variable_name, data_array in dataset.data_vars.items():
        values = np.asarray(data_array.values)
        if not _is_numeric_array(values):
            raise TypeError(
                f"Non-numeric variable cannot be stored without pickle: {group_name}.{variable_name} ({values.dtype})"
            )
        if values.nbytes > MAX_ARRAY_BYTES:
            raise ValueError(f"Result array {group_name}.{variable_name} exceeds the per-array size limit.")
        if any(dim not in dims for dim in data_array.dims):
            raise ValueError(f"Result variable {group_name}.{variable_name} references an unknown dimension.")
        if tuple(values.shape) != tuple(dims[dim] for dim in data_array.dims):
            raise ValueError(f"Result variable {group_name}.{variable_name} has inconsistent dimensions.")
        json_safe(dict(data_array.attrs))
    json_safe(dict(dataset.attrs))


def _validate_npz_container(path: Path, expected_keys: set[str]) -> None:
    if path.stat().st_size > MAX_POSTERIOR_BYTES:
        raise ValueError("Posterior archive exceeds the permitted compressed size.")
    try:
        with zipfile.ZipFile(path, "r") as archive:
            infos = archive.infolist()
            names = [item.filename for item in infos]
            if len(names) != len(set(names)):
                raise ValueError("Posterior archive contains duplicate array entries.")
            total = 0
            keys: set[str] = set()
            for info in infos:
                if info.is_dir() or info.filename.startswith("/") or ".." in Path(info.filename).parts or "\\" in info.filename:
                    raise ValueError("Posterior archive contains an unsafe entry name.")
                if not re.fullmatch(r"array_[0-9]{5}\.npy", info.filename):
                    raise ValueError("Posterior archive contains an unexpected entry.")
                keys.add(info.filename[:-4])
                if info.file_size > MAX_ARRAY_BYTES + 1024 * 1024:
                    raise ValueError("A posterior array exceeds the permitted uncompressed size.")
                total += info.file_size
            if total > MAX_POSTERIOR_UNCOMPRESSED_BYTES:
                raise ValueError("Posterior archive exceeds the permitted uncompressed size.")
            if keys != expected_keys:
                raise ValueError("Posterior archive arrays do not match the result metadata.")
    except zipfile.BadZipFile as exc:
        raise ValueError("Posterior archive is not a valid NPZ/ZIP container.") from exc


def save_result_bundle(
    idata: Any,
    output_dir: str | Path,
    *,
    model_fingerprint: str,
    sampling_settings: Mapping[str, Any] | None = None,
    run_id: str | None = None,
    provenance: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Save numeric InferenceData arrays and strict metadata without pickle.

    A result directory represents one immutable run. Existing posterior or
    metadata files are never overwritten. The caller should use a unique
    ``results/<run_id>`` directory for each inference run.
    """
    try:
        names = group_names(idata)
    except TypeError as exc:
        raise TypeError("idata must be an ArviZ InferenceData or compatible DataTree") from exc
    if not isinstance(model_fingerprint, str) or not model_fingerprint.strip():
        raise ValueError("model_fingerprint must be supplied")
    if run_id is None:
        run_id = uuid.uuid4().hex

    provenance_payload = dict(provenance or {})
    provenance_payload.setdefault("software_versions", _software_versions())
    provenance_payload.setdefault("python_executable", Path(sys.executable).name)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    posterior_path = output_dir / _POSTERIOR_NAME
    metadata_path = output_dir / _METADATA_NAME
    if posterior_path.exists() or metadata_path.exists():
        raise FileExistsError("This result run already contains a posterior or metadata file; create a new run directory.")

    arrays: dict[str, np.ndarray] = {}
    group_records: list[dict[str, Any]] = []
    variable_records: list[dict[str, Any]] = []
    array_index = 0
    total_bytes = 0

    for group_name in names:
        if not isinstance(group_name, str) or not re.fullmatch(r"[A-Za-z0-9_.-]{1,80}", group_name):
            raise ValueError(f"Unsafe result group name: {group_name!r}.")
        dataset = group_dataset(idata, group_name)
        _validate_dataset_for_storage(group_name, dataset)
        group_records.append({
            "name": group_name,
            "attrs": json_safe(dict(dataset.attrs)),
            "coords": {
                coord_name: {
                    "dims": list(coord.dims),
                    "values": json_safe(np.asarray(coord.values).tolist()),
                }
                for coord_name, coord in dataset.coords.items()
            },
        })
        for variable_name, data_array in dataset.data_vars.items():
            if array_index >= MAX_ARRAYS:
                raise ValueError("Result bundle contains too many arrays.")
            values = np.asarray(data_array.values)
            total_bytes += values.nbytes
            if total_bytes > MAX_POSTERIOR_UNCOMPRESSED_BYTES:
                raise ValueError("Result bundle exceeds the permitted total uncompressed size.")
            key = f"array_{array_index:05d}"
            array_index += 1
            arrays[key] = values
            variable_records.append({
                "group": group_name,
                "name": str(variable_name),
                "npz_key": key,
                "dims": list(data_array.dims),
                "shape": list(values.shape),
                "dtype": str(values.dtype),
                "attrs": json_safe(dict(data_array.attrs)),
            })

    temporary_path = output_dir / (f".{_POSTERIOR_NAME}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary_path.open("wb") as handle:
            np.savez_compressed(handle, **arrays)
            handle.flush()
            os.fsync(handle.fileno())
        if temporary_path.stat().st_size > MAX_POSTERIOR_BYTES:
            raise ValueError("Posterior archive exceeds the permitted compressed size.")
        os.replace(temporary_path, posterior_path)
        metadata = build_metadata(
            model_fingerprint=model_fingerprint,
            sampling_settings=sampling_settings,
            groups=group_records,
            variables=variable_records,
            posterior_file=_POSTERIOR_NAME,
            posterior_sha256=sha256_file(posterior_path),
            divergence_count=_extract_divergence_count(idata),
            run_id=run_id,
            provenance=provenance_payload,
        )
        write_json_atomic(metadata_path, metadata)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        # A posterior without metadata is an incomplete run and must not be
        # mistaken for a valid result bundle.
        if not metadata_path.exists():
            posterior_path.unlink(missing_ok=True)
        raise
    return metadata


def load_result_bundle(
    output_dir: str | Path,
    *,
    expected_model_fingerprint: str | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Load a result bundle after path, size, shape, dtype and hash validation."""
    output_dir = Path(output_dir)
    metadata = read_metadata(output_dir / _METADATA_NAME)
    if expected_model_fingerprint is not None and metadata.get("model_fingerprint") != expected_model_fingerprint:
        raise ValueError("Saved posterior does not match the current model fingerprint")

    posterior_name = metadata["posterior_file"]  # already restricted to the basename posterior.npz
    posterior_path = output_dir / posterior_name
    if not posterior_path.is_file():
        raise ValueError("Posterior archive is missing from the result run.")
    if sha256_file(posterior_path) != metadata.get("posterior_sha256"):
        raise ValueError("Posterior archive checksum mismatch")

    expected_keys = {item["npz_key"] for item in metadata["variables"]}
    _validate_npz_container(posterior_path, expected_keys)

    datasets: dict[str, xr.Dataset] = {}
    with np.load(posterior_path, allow_pickle=False) as archive:
        for group_record in metadata["groups"]:
            group_name = group_record["name"]
            data_vars: dict[str, Any] = {}
            coords: dict[str, Any] = {}
            dimensions: dict[str, int] = {}
            for variable_record in metadata["variables"]:
                if variable_record["group"] != group_name:
                    continue
                for dim, size in zip(variable_record["dims"], variable_record["shape"], strict=True):
                    if dim in dimensions and dimensions[dim] != size:
                        raise ValueError(f"Inconsistent dimension size for {group_name}.{dim}.")
                    dimensions[dim] = size
            for coord_name, record in group_record.get("coords", {}).items():
                dims = record.get("dims")
                values = np.asarray(record.get("values"))
                if not isinstance(dims, list) or any(dim not in dimensions for dim in dims):
                    raise ValueError(f"Coordinate {group_name}.{coord_name} references an unknown dimension.")
                expected_shape = tuple(dimensions[dim] for dim in dims)
                if values.ndim == 0 and expected_shape and all(size == 1 for size in expected_shape):
                    # Older v0.4 development bundles flattened singleton coordinates.
                    values = values.reshape(expected_shape)
                if tuple(values.shape) != expected_shape:
                    raise ValueError(f"Coordinate shape mismatch for {group_name}.{coord_name}.")
                coords[coord_name] = (dims, values)
            for variable_record in metadata["variables"]:
                if variable_record["group"] != group_name:
                    continue
                key = variable_record["npz_key"]
                values = np.asarray(archive[key])
                if not _is_numeric_array(values):
                    raise TypeError(f"Posterior array {key} is not numeric.")
                if list(values.shape) != variable_record["shape"]:
                    raise ValueError(f"Array shape mismatch for {group_name}.{variable_record['name']}")
                if str(values.dtype) != variable_record["dtype"]:
                    raise ValueError(f"Array dtype mismatch for {group_name}.{variable_record['name']}")
                if values.nbytes > MAX_ARRAY_BYTES:
                    raise ValueError(f"Posterior array {key} exceeds the per-array size limit.")
                data_vars[variable_record["name"]] = (
                    variable_record["dims"], values, variable_record.get("attrs", {})
                )
            datasets[group_name] = xr.Dataset(
                data_vars=data_vars,
                coords=coords,
                attrs=group_record.get("attrs", {}),
            )

    return build_inference_data(datasets), metadata


__all__ = ["load_result_bundle", "save_result_bundle"]

"""Safe, versioned save/load support for BaMFA Studio project files.

A .bamfa file is a ZIP archive containing JSON model data and, optionally,
NumPy posterior arrays. It never loads Python pickle files or executable code.
"""
from __future__ import annotations

import gzip
import hashlib
import io
import json
import re
import stat
import zipfile
from datetime import datetime, timezone
from pathlib import PurePosixPath

import numpy as np
import pandas as pd

from model import design, fingerprint, summary, predictive_summary, validate_settings

FORMAT_ID = "bamfa-studio-project"
SCHEMA_VERSION = 1
APP_VERSION = "0.3.0"
MAX_ARCHIVE_BYTES = 100 * 1024 * 1024
MAX_UNCOMPRESSED_BYTES = 150 * 1024 * 1024
MAX_MODEL_BYTES = 2 * 1024 * 1024
MAX_RESULTS_BYTES = 90 * 1024 * 1024


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def safe_filename(name: str, suffix: str = ".bamfa") -> str:
    stem = re.sub(r"[^A-Za-z0-9._-]+", "-", str(name).strip()).strip(".-_")
    stem = stem[:70] or "bamfa-project"
    return stem + suffix


def _json_bytes(value) -> bytes:
    return json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False).encode("utf-8")


def _csv_bytes(frame: pd.DataFrame) -> bytes:
    return frame.to_csv(index=True, index_label="Variable").encode("utf-8")


def _normalise_result(result: dict, model: dict) -> tuple[dict, dict]:
    """Validate and return numeric arrays plus JSON-safe run metadata."""
    m = design(model)
    expected_fp = fingerprint(model)
    if result.get("fingerprint") not in (None, expected_fp):
        raise ValueError("Posterior results do not belong to the current model inputs.")
    res = result.get("res", result)
    required = {"samples", "chain_samples", "rep", "diagnostics", "divergences"}
    if not required.issubset(res):
        raise ValueError("The saved result is missing one or more required arrays.")

    arrays = {key: np.asarray(res[key]) for key in required}
    for key, arr in arrays.items():
        if arr.dtype.kind not in "biuf":
            raise ValueError(f"The {key} array must contain numeric values.")
    samples = arrays["samples"].astype(np.float64, copy=False)
    chains = arrays["chain_samples"].astype(np.float64, copy=False)
    rep = arrays["rep"].astype(np.float64, copy=False)
    diagnostics = arrays["diagnostics"].astype(np.float64, copy=False)
    divergences = arrays["divergences"].astype(np.int64, copy=False).reshape(-1)

    settings = result.get("settings")
    if settings is None:
        settings = (chains.shape[0], chains.shape[1], chains.shape[1])
    if not isinstance(settings, (tuple, list)) or len(settings) != 3 or any(type(x) is not int for x in settings):
        raise ValueError("Sampling settings must contain integer chains, draws, and tuning iterations.")
    n_chains, n_draws, n_tune = settings
    validate_settings(n_draws, n_tune, n_chains)
    n_vars, n_obs = len(m["keys"]), len(m["Y"])
    if chains.ndim != 3 or chains.shape != (n_chains, n_draws, n_vars):
        raise ValueError("The posterior chain array does not match the model or sampling settings.")
    if samples.shape != (n_chains * n_draws, n_vars):
        raise ValueError("The posterior sample array has an invalid shape.")
    if rep.shape != (n_chains * n_draws, n_obs):
        raise ValueError("The posterior predictive array has an invalid shape.")
    if diagnostics.shape != (n_vars, 3):
        raise ValueError("The diagnostics array has an invalid shape.")
    if not np.isfinite(samples).all() or not np.isfinite(chains).all() or not np.isfinite(rep).all():
        raise ValueError("Posterior samples, chains, and predictive values must be finite.")
    if not np.allclose(samples, chains.reshape(-1, n_vars), rtol=1e-10, atol=1e-12):
        raise ValueError("The flattened posterior samples do not match the saved chains.")
    if (samples[:, m["ns"]:] < 0).any():
        raise ValueError("The posterior contains a negative material flow.")
    if divergences.size != 1 or divergences[0] < 0:
        raise ValueError("The divergence count is invalid.")

    numeric = {
        "samples": samples,
        "chain_samples": chains,
        "rep": rep,
        "diagnostics": diagnostics,
        "divergences": divergences,
    }
    metadata = {
        "model_fingerprint": expected_fp,
        "saved_at": utc_now(),
        "settings": {"chains": n_chains, "draws_per_chain": n_draws, "tune_per_chain": n_tune},
        "diagnostic_columns": ["r_hat", "ess_bulk", "ess_tail"],
        "variable_names": m["keys"],
        "observation_names": m["labels"],
    }
    return numeric, metadata


def build_project_archive(model: dict, project_name: str, result: dict | None = None) -> bytes:
    """Build a portable .bamfa ZIP package; stale results are never included."""
    m = design(model)  # validates the model without requiring observations
    model_payload = _json_bytes(model)
    if len(model_payload) > MAX_MODEL_BYTES:
        raise ValueError("The model definition is too large to save.")

    files: dict[str, bytes] = {
        "model.json": model_payload,
        "model/design-matrix.csv": _csv_bytes(
            pd.DataFrame(m["X"], columns=m["keys"], index=m["labels"])
        ),
        "model/observations.csv": _csv_bytes(
            pd.DataFrame({"Target": m["Y"], "Noise SD": m["tau"], "Row type": m["kinds"]}, index=m["labels"])
        ),
    }
    results_included = False
    result_meta = None
    posterior_payload = None

    if result is not None and result.get("fingerprint") == fingerprint(model):
        arrays, result_meta = _normalise_result(result, model)
        buff = io.BytesIO()
        np.savez_compressed(buff, **arrays)
        posterior_payload = buff.getvalue()
        if len(posterior_payload) > MAX_RESULTS_BYTES:
            raise ValueError("The posterior data exceed the project file size limit. Download posterior draws separately or reduce sampling size.")
        files["results/posterior.npz"] = posterior_payload
        files["results/metadata.json"] = _json_bytes(result_meta)

        sm = summary(arrays["samples"])
        summary_frame = pd.DataFrame(
            sm,
            columns=["Mean", "SD", "95% HDI lower", "95% HDI upper"],
            index=m["keys"],
        )
        files["results/posterior-summary.csv"] = _csv_bytes(summary_frame)
        pp = predictive_summary(arrays["rep"], m["Y"])
        pp_frame = pd.DataFrame(
            pp,
            columns=["Target", "95% predictive HDI lower", "95% predictive HDI upper", "Bayesian p-value"],
            index=m["labels"],
        )
        files["results/predictive-checks.csv"] = _csv_bytes(pp_frame)
        diag_frame = pd.DataFrame(
            arrays["diagnostics"],
            columns=result_meta["diagnostic_columns"],
            index=m["keys"],
        )
        files["results/diagnostics.csv"] = _csv_bytes(diag_frame)
        balance_idx = np.flatnonzero(np.asarray(m["kinds"]) == "balance")
        if len(balance_idx):
            residual_samples = arrays["samples"] @ m["X"][balance_idx].T
            residual_frame = pd.DataFrame(
                summary(residual_samples),
                columns=["Mean", "SD", "95% HDI lower", "95% HDI upper"],
                index=[m["labels"][i] for i in balance_idx],
            )
        else:
            residual_frame = pd.DataFrame(columns=["Mean", "SD", "95% HDI lower", "95% HDI upper"])
        files["results/mass-balance-residuals.csv"] = _csv_bytes(residual_frame)
        results_included = True

    manifest = {
        "format": FORMAT_ID,
        "schema_version": SCHEMA_VERSION,
        "app_version": APP_VERSION,
        "project_name": str(project_name).strip()[:120] or "Untitled BaMFA project",
        "created_at": utc_now(),
        "saved_at": utc_now(),
        "model_sha256": sha256(model_payload),
        "model_fingerprint": fingerprint(model),
        "results_included": results_included,
        "posterior_sha256": sha256(posterior_payload) if posterior_payload is not None else None,
        "files_sha256": {name: sha256(data) for name, data in files.items()},
    }
    files["manifest.json"] = _json_bytes(manifest)

    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for name, payload in files.items():
            archive.writestr(name, payload)
    payload = output.getvalue()
    if len(payload) > MAX_ARCHIVE_BYTES:
        raise ValueError("The project archive exceeds the 100 MB download limit.")
    return payload


def _read_safe_archive(payload: bytes) -> dict[str, bytes]:
    if len(payload) > MAX_ARCHIVE_BYTES:
        raise ValueError("The project file exceeds the 100 MB upload limit.")
    try:
        archive = zipfile.ZipFile(io.BytesIO(payload), "r")
    except zipfile.BadZipFile as exc:
        raise ValueError("This is not a valid BaMFA Studio project archive.") from exc

    with archive:
        infos = archive.infolist()
        names = [info.filename for info in infos]
        if len(names) != len(set(names)):
            raise ValueError("The project archive contains duplicate file names.")
        total = 0
        for info in infos:
            path = PurePosixPath(info.filename)
            mode = (info.external_attr >> 16) & 0o170000
            if path.is_absolute() or ".." in path.parts or "\\" in info.filename or info.is_dir() or mode == stat.S_IFLNK:
                raise ValueError("The project archive contains an unsafe path.")
            if info.file_size > MAX_RESULTS_BYTES:
                raise ValueError("A project archive member exceeds the permitted size.")
            total += info.file_size
        if total > MAX_UNCOMPRESSED_BYTES:
            raise ValueError("The uncompressed project contents exceed the permitted size.")
        return {name: archive.read(name) for name in names}


def load_project_archive(payload: bytes) -> tuple[dict, dict]:
    files = _read_safe_archive(payload)
    if not {"manifest.json", "model.json"}.issubset(files):
        raise ValueError("The archive is missing its manifest or model definition.")
    try:
        manifest = json.loads(files["manifest.json"].decode("utf-8"))
        model = json.loads(files["model.json"].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("The project manifest or model JSON is invalid.") from exc

    if len(files["model.json"]) > MAX_MODEL_BYTES:
        raise ValueError("The model definition exceeds the 2 MB limit.")
    if manifest.get("format") != FORMAT_ID:
        raise ValueError("This ZIP file is not a BaMFA Studio project.")
    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"Unsupported project schema version: {manifest.get('schema_version')}.")
    if sha256(files["model.json"]) != manifest.get("model_sha256"):
        raise ValueError("The model file failed its integrity check.")
    m = design(model)
    if fingerprint(model) != manifest.get("model_fingerprint"):
        raise ValueError("The model fingerprint does not match the project manifest.")

    result = None
    results_included = manifest.get("results_included") is True
    expected = {"manifest.json", "model.json", "model/design-matrix.csv", "model/observations.csv"}
    if results_included:
        required = {"results/posterior.npz", "results/metadata.json", "results/posterior-summary.csv", "results/predictive-checks.csv", "results/diagnostics.csv", "results/mass-balance-residuals.csv"}
        if not required.issubset(files):
            raise ValueError("The project is marked as containing results but one or more result files are missing.")
        expected |= required
        if sha256(files["results/posterior.npz"]) != manifest.get("posterior_sha256"):
            raise ValueError("The posterior file failed its integrity check.")
        try:
            meta = json.loads(files["results/metadata.json"].decode("utf-8"))
            with np.load(io.BytesIO(files["results/posterior.npz"]), allow_pickle=False) as saved:
                arrays = {key: saved[key] for key in saved.files}
            required_arrays = {"samples", "chain_samples", "rep", "diagnostics", "divergences"}
            if set(arrays) != required_arrays:
                raise ValueError("The posterior archive contains unexpected or missing arrays.")
        except Exception as exc:
            raise ValueError("The saved posterior data could not be read safely.") from exc
        settings = meta.get("settings", {})
        n_chains, n_draws, n_tune = (settings.get(k) for k in ("chains", "draws_per_chain", "tune_per_chain"))
        if any(type(x) is not int for x in (n_chains, n_draws, n_tune)):
            raise ValueError("The saved sampling settings are invalid.")
        if meta.get("model_fingerprint") != fingerprint(model):
            raise ValueError("The saved posterior results do not correspond to the model in this project.")
        result_source = {"res": arrays, "settings": (n_chains, n_draws, n_tune), "fingerprint": fingerprint(model)}
        _normalise_result(result_source, model)  # shape and numeric validation
        result = {"fingerprint": fingerprint(model), "data": model, "res": arrays,
                  "settings": (int(n_chains), int(n_draws), int(n_tune)), "saved_at": meta.get("saved_at")}
    if set(files) != expected:
        unknown = sorted(set(files) - expected)
        missing = sorted(expected - set(files))
        raise ValueError(f"Unexpected or missing project archive members. Unexpected: {unknown}; missing: {missing}.")
    checksum_map = manifest.get("files_sha256")
    expected_checksum_names = set(files) - {"manifest.json"}
    if not isinstance(checksum_map, dict) or set(checksum_map) != expected_checksum_names:
        raise ValueError("The project manifest has an incomplete integrity map.")
    for name, expected_hash in checksum_map.items():
        if not isinstance(expected_hash, str) or sha256(files[name]) != expected_hash:
            raise ValueError(f"Project file failed its integrity check: {name}.")

    project_name = manifest.get("project_name", "Untitled BaMFA project")
    if not isinstance(project_name, str) or not project_name.strip() or len(project_name) > 120:
        raise ValueError("The project name in the manifest is invalid.")
    metadata = {
        "project_name": project_name,
        "app_version": manifest.get("app_version", "unknown"),
        "created_at": manifest.get("created_at"),
        "saved_at": manifest.get("saved_at"),
        "results_included": results_included,
        "result": result,
    }
    return model, metadata


def load_project_file(payload: bytes, filename: str) -> tuple[dict, dict]:
    """Load a .bamfa archive or legacy v0.2 JSON model file."""
    suffix = str(filename).lower().rsplit(".", 1)[-1] if "." in str(filename) else ""
    if len(payload) > MAX_ARCHIVE_BYTES:
        raise ValueError("The uploaded file exceeds the 100 MB upload limit.")
    if suffix == "bamfa":
        return load_project_archive(payload)
    if suffix == "json":
        try:
            model = json.loads(payload.decode("utf-8"))
            design(model)
        except (UnicodeDecodeError, json.JSONDecodeError, KeyError, TypeError) as exc:
            raise ValueError("The legacy JSON model file is invalid.") from exc
        return model, {"project_name": str(filename).rsplit(".", 1)[0], "results_included": False, "result": None, "app_version": "0.2.0"}
    raise ValueError("Use a .bamfa project file or a v0.2 .json model file.")


def _draws_frame(values: np.ndarray, names: list[str], settings: dict) -> pd.DataFrame:
    frame = pd.DataFrame(values, columns=names)
    frame.insert(0, "draw", np.tile(np.arange(1, settings["draws_per_chain"] + 1), settings["chains"]))
    frame.insert(0, "chain", np.repeat(np.arange(1, settings["chains"] + 1), settings["draws_per_chain"]))
    return frame


def posterior_draws_csv_gz(model: dict, result: dict) -> bytes:
    arrays, meta = _normalise_result(result, model)
    m = design(model)
    frame = _draws_frame(arrays["samples"], m["keys"], meta["settings"])
    return gzip.compress(frame.to_csv(index=False).encode("utf-8"), compresslevel=6, mtime=0)


def predictive_draws_csv_gz(model: dict, result: dict) -> bytes:
    arrays, meta = _normalise_result(result, model)
    m = design(model)
    frame = _draws_frame(arrays["rep"], m["labels"], meta["settings"])
    return gzip.compress(frame.to_csv(index=False).encode("utf-8"), compresslevel=6, mtime=0)

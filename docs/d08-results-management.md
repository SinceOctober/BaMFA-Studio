# D08 — Result storage and Schema v2 project archives

## Scope in this increment

This implementation covers D08A, D08B, D08D and their deterministic tests.
The repository `.gitignore` also explicitly unignores `core/results/` so the
source package is committed, while runtime `results/` directories remain
ignored:

- numeric ArviZ result storage in NPZ without pickle;
- metadata, dimensions, coordinates, dtypes, checksums and run IDs;
- posterior summary, predictive checks and sampler diagnostics;
- Schema v2 `.bamfa` archive creation and loading;
- model fingerprints and current/stale result status;
- attaching an immutable result bundle to a Schema v2 `Project`;
- safe extraction of verified result files.

The root `project_io.py` remains the v0.3 Schema v1 reader/writer. D08C migration from v0.3 to v2 is a separate remaining increment and is not silently mixed into this module. The Streamlit GUI is not changed in D08; integration is D09.

## 1. Result bundle format

One inference run has its own directory:

```text
results/
    <run_id>/
        posterior.npz
        metadata.json
        posterior-summary.csv       # optional export
        diagnostics.csv             # optional export
        predictive-checks.csv       # optional export
        mass-balance-residuals.csv  # optional export
        diagnostic-metrics.json     # optional export
```

`posterior.npz` stores numeric arrays only and is always loaded with
`allow_pickle=False`. Metadata records:

- immutable `run_id`;
- model fingerprint;
- sampling settings;
- software versions;
- provenance supplied by the inference caller;
- group and variable names;
- dimensions, shapes, dtypes and coordinates;
- divergence count, when available;
- SHA-256 of the NPZ file.

The loader checks relative paths, metadata structure, array keys, duplicate ZIP
entries, dimensions, shapes, dtypes, file sizes and checksums. It rejects an
existing run directory rather than overwriting its posterior or metadata.

## 2. Save and load a result bundle

```python
from core.results import save_result_bundle, load_result_bundle

metadata = save_result_bundle(
    idata,
    "results/run-20261208-001",
    model_fingerprint="<current-model-fingerprint>",
    run_id="run-20261208-001",
    sampling_settings={
        "chains": 4,
        "draws_per_chain": 1000,
        "tune_per_chain": 1000,
        "seed": 20261208,
    },
    provenance={"input_sha256": {"source.csv": "..."}},
)

idata_loaded, metadata = load_result_bundle(
    "results/run-20261208-001",
    expected_model_fingerprint="<current-model-fingerprint>",
)
```

Each inference run must use a new directory. Existing runs are immutable.

## 3. Model fingerprints and stale results

`core.fingerprint.model_fingerprint(project)` hashes the scientific model
snapshot, including processes, variables, expressions, observations,
constraints, priors, noise specifications, profile, units and source
provenance. It excludes the display name, project ID, sampling configurations,
result history and the stored fingerprint field.

`refresh_result_status(project)` recalculates each result's status:

- `current` when its fingerprint matches the current model;
- `stale` when the model has changed.

Stale runs remain in the project and are not deleted.

## 4. Attach a result run to a Schema v2 Project

```python
from core.results import attach_result_bundle
from core.schema import SamplingConfig

sampling = SamplingConfig(
    id="sampling-001",
    backend="pymc",
    sampler="nuts",
    chains=4,
    draws_per_chain=1000,
    tune_per_chain=1000,
    seed=20261208,
    target_accept=0.95,
    max_treedepth=12,
    cores=2,
)

project = attach_result_bundle(project, "results/run-20261208-001", sampling)
```

Attachment verifies the result fingerprint against the current project and
checks any sampling settings that are present in result metadata against the
supplied `SamplingConfig`. It creates a `ResultManifest` with checksummed
artifact paths under `results/<run_id>/`.

## 5. Schema v2 `.bamfa` archive

The v2 archive is separate from the legacy v0.3 archive:

```text
manifest.json
model.json                     # Schema v2 Project JSON
results/
    <run_id>/
        posterior.npz
        metadata.json
        ... optional result tables
```

Build and load:

```python
from core.project_archive import build_project_archive, load_project_archive

payload = build_project_archive(
    project,
    result_directories={"run-20261208-001": "results/run-20261208-001"},
)

loaded = load_project_archive(payload)
project = loaded.project
result_files = loaded.result_files
```

For a model-only project, omit `result_directories`. If the Project has result
manifests, provide exactly one result directory for each run.

The archive loader rejects duplicate members, absolute paths, path traversal,
symbolic links, excessive compression ratios, oversized members, checksum
mismatches, invalid Schema v2 objects, fingerprint mismatches and result files
that do not match their manifests. It never loads pickle or executes archive
content.

Verified result files can be materialised beneath a chosen project directory:

```python
from core.project_archive import extract_result_bundles

paths = extract_result_bundles(loaded, "restored-project")
```

## 6. Diagnostics and exports

`diagnostic_summary()` reports available R-hat, bulk/tail ESS, MCSE, divergence
count, tree-depth hits (when `max_treedepth` is supplied and `tree_depth` is
available) and BFMI calculated per chain from sampler energy. Unavailable
metrics are `None`, not zero.

`export_result_tables()` writes posterior summary, diagnostics, posterior
predictive checks, mass-balance residual table and diagnostic metrics. It does
not invent predictive samples or residuals when the corresponding group is
absent.

## 7. D08 acceptance status

Completed in this increment:

- D08A safe result bundle storage and synthetic round-trip tests;
- D08B Schema v2 archive build/load and checksum/path validation;
- D08D model fingerprint and stale-result preservation;
- D08E synthetic persistence, archive and security tests.

Still required before D08 is closed:

- D08C explicit v0.3 Schema v1 project migration;
- end-to-end verification of legacy v0.3 posterior result migration or an
  explicit legacy-result preservation path;
- D09 GUI integration of open/save/result history.

No real-case MCMC run is needed to test result storage or archive persistence.

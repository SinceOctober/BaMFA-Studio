# BaMFA Studio project file format

The `.bamfa` format is a ZIP archive with a versioned JSON manifest. It is designed to preserve editable model inputs and, optionally, the posterior results generated for those exact inputs.

## Archive layout

```text
manifest.json
model.json
model/
    design-matrix.csv
    observations.csv
results/                         # present only when current results are saved
    posterior.npz
    metadata.json
    posterior-summary.csv
    predictive-checks.csv
    diagnostics.csv
    mass-balance-residuals.csv
```

## Model data

`model.json` stores the process list, directed flows, stock variables, prior parameters, observations, observation noise, mass balance settings, mass unit, accounting period, and next process identifier. It is the editable source of truth. The design matrix and observation CSV files are human-readable derived records.

## Posterior data

When the posterior belongs to the current model fingerprint, `results/posterior.npz` stores numeric arrays for posterior samples, chain-organised samples, posterior predictive samples, diagnostics, and divergence count. `allow_pickle=False` is used when loading this file. No Python objects or executable code are stored in the project archive.

The result metadata records the model fingerprint and sampling settings. Loading rejects results whose fingerprint does not match the saved model. If the user changes model inputs after loading, the interface marks the previous results as stale and excludes them from the next project save.

## Integrity and limits

The manifest records SHA-256 checksums for every file in the archive except the manifest itself, including the model definition and posterior archive. The loader checks the schema version, checksums, expected archive members, path safety, array types, array dimensions, and numerical validity. The current upload limit is 100 MB. The current schema version is 1.

## Compatibility

BaMFA Studio v0.3 reads `.bamfa` schema version 1 and imports model-only `.json` files produced by v0.2. A project file is a snapshot: downloading a later version creates a new file and does not modify an earlier download.

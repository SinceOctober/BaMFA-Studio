# D08C — Legacy Studio project migration

Base: the `ae7287d` development state reconstructed from the previously supplied
`7c259b9` archive and D06/D07/D08 patches. D08C does not change the v0.3 app or
reader, case profiles, compiler, or sampling backend.

## Supported inputs

- v0.3 `.bamfa` (Schema 1), with or without historical posterior results.
- v0.2 `.json` model files accepted by the existing legacy reader.
- Native Schema 2 `.bamfa`, opened without migration.

`core.migration.open_project_file(payload, filename)` returns `OpenedProject`
with the validated native archive, native archive bytes, source schema version
(0 for legacy JSON), and a migrated flag. The original input remains unchanged.
The standalone CLI refuses to overwrite an existing destination:

```bash
python -m core.migration examples/First-BaMFA-model.bamfa /tmp/first-model-v2.bamfa
```

Migration is deterministic and never calls MCMC. Process identities are
preserved as P-prefixed legacy IDs. Stock IDs retain `S_<id>`; flow IDs use
`U_<from>_<to>` (the original comma-separated labels are recorded in metadata).
Legacy variable and observation ordering, prior locations/SDs, mass-balance
signs, observation values and fixed SDs are checked against the original
`model.design()` arrays. Observed zero remains an observed quantity, not a
structural zero. A valid legacy draft without observations/balances is editable
and savable but is not inference-ready.

Historical samples are migrated only when the old model and compiled arrays
align exactly. The chain/draw arrays, predictive draws, original diagnostic
matrix and aggregate divergence count are preserved. Original file hashes,
labels, and saved timestamps are recorded. The converted result is a migrated
historical run, not a new v2 inference or a new convergence claim. Per-draw
sample statistics were not stored in v0.3: BFMI, tree-depth and divergence
locations cannot be recovered. The aggregate divergence count is in
`legacy_diagnostics.reported_divergences` and result provenance; it must not
be displayed as zero just because sample_stats is absent. The original seed,
target acceptance, core count, tree depth and backend version are not present
in the old result metadata; Schema v2 SamplingConfig required values use
legacy defaults as placeholders and `unrecorded_fields` identifies them.
Only chain/draw/tune are placed in the migrated bundle sampling settings.

The v2 loader remains responsible for native archive checks. On legacy imports,
the new dispatch first applies the outer archive limits and checks nested NPZ
entry names, header shape/dtype, and uncompressed sizes before using the old
safe loader. The old source is not changed. This is bounded compatibility for
Studio v0.2/0.3 files, not general arbitrary legacy case-file conversion.

## D09 integration contract

Use `open_project_file` for project opening. For migrated files, explicitly
inform the user and offer the new `.bamfa` for download. The native Project is
the sole editable model. Display historical-run provenance and unrecorded
settings, preserve existing artifacts, and use fingerprints for current/stale
status. Test topology-changing edits (not just parameter edits) against
historical run IDs before release. Do not silently discard a historical run.

## Tests

```bash
python -m unittest tests.test_migration -v
python -m unittest discover -s tests -v
python checks.py
```

Seven migration tests cover the shipped v0.3 example, native reopening, exact
matrix order and parameters, observed zero, old JSON draft, historical arrays
and stale status, malformed/misaligned archives and duplicate nested NPZ arrays.
No sampler is invoked. The v0.3 sample result is synthetic for testing.

## Repository hygiene

Keep `!core/results/` but remove the broad `!core/results/**` exception so that
`__pycache__/` and `*.pyc` are ignored again. Remove previously tracked cache
files from the Git index only (`git rm -r --cached -- core/results/__pycache__`).
Do not rewrite Git history or remove private result directories.

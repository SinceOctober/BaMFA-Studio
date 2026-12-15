# D12A — Batch parameter editor

Open **Data & priors → Batch editor · tables and CSV**. Select one table:

- **Prior locations and SDs:** existing resolved Normal/Truncated Normal priors. Location is the distribution location (before truncation); SD is not variance. Stable variable IDs and endpoint IDs are read-only. Unresolved priors use the existing individual editor; no new variables or distributions are created.
- **Observation values and status:** existing direct, aggregate and ratio observations. A measured zero differs from missing. To mark missing, clear the value cell. Historical run references are protected exactly as in the individual editor. No expression or likelihood structure changes.
- **Fixed observation SDs:** one row per fixed observation noise specification, including shared targets. Changing a shared SD changes it for every listed observation. Hierarchical noise and mass balance SDs remain in the individual editor.

Edit the table and select **Validate and apply table**. The complete table is checked before applying any change. For CSV, export the selected table, edit only writable cells, upload the file, inspect the changed-cell preview, and select **Apply validated CSV**. Use UTF-8 CSV, not Excel workbooks; preserve headers, all stable IDs, read-only columns and model fingerprint. Rows may be reordered. Duplicate, missing, unknown or malformed rows are rejected. The import limit is 2 MB. Export a fresh template after any scientific change; a stale CSV is rejected. The fingerprint is a snapshot consistency check, not an authentication signature.

A transaction applies one table at a time. No changes to topology, aggregation, prior distribution, likelihood or noise sharing rules. The existing Schema v2 archive format is unchanged. Imported source records and prior evidence are preserved. Changed resolved priors are marked as manual overrides, using the same semantics as the individual editor. An inference-ready model must remain compilable; an incomplete draft can still be edited. A no-op does not change the fingerprint or invalidate results.

After applying changes, existing run files remain available and their statuses are refreshed. Save the project to preserve edits and history. Do not rerun inference merely to inspect a previous run. Neither editing nor CSV import launches a sampler.

## Verification

Core tests: `python -m unittest discover -s tests -p test_batch_editor.py -v`.
Pinned UI gate: `python -m unittest discover -s tests -p test_batch_ui.py -v`.
Complete local gate: `bash run-local.sh test`. Use the existing Python 3.11 virtual environment. No full-case MCMC required. The UI gate verifies table selection, no-op submission and navigation; the numerical transaction and archive tests independently verify real parameter changes. Manually test an actual grid edit and CSV preview/apply in the browser before merging.

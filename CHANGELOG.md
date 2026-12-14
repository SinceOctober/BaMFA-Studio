# Changelog

## v0.4.1 - Pending release

- Added an original synthetic aluminium cycle with 10 processes and 20 flows.
- Added posterior mean and empirical 95% HDI overview, with CSV and HTML exports.
- Added independent network font, direction, canvas and flow label settings, and DOT, SVG and PNG exports.
- Added Graphviz system dependency for hosted deployment.
- Fixed network auto-shrink with a scrollable natural-size SVG preview and independent zoom.
- Added sampler iteration progress, elapsed time, estimated sampling time remaining and archive verification status.
- Added immediate result inspection and a highlighted complete ZIP download containing the reopenable project, saved run artifacts, selected-run charts and instructions.
- Improved Sankey spacing, labels and the original example recycle layout; preserved all flow values.
- No changes to scientific models, inference limits or the archive schema.

## v0.4.0 - 2026-12-09

- Introduced the native Schema v2 workspace with dynamic material-system editing, aggregate and ratio observations, fixed and hierarchical noise, deterministic validation, and reference case imports.
- Added safe versioned project archives, multiple historical runs, stale-result status and v0.2/v0.3 migration.
- Added explicit, bounded interactive inference, posterior summaries, diagnostics, predictive checks, mass balance residuals and posterior flow diagrams.
- Added adjustable text size, readable generated process and flow identifiers, disconnected-node guidance and local macOS launch/test scripts.
- Fixed singleton result coordinates and retained the legacy interface.
- Removed automatic MCMC from routine tests and CI. Full published-case posterior reproduction is outside this release scope.

## v0.3.0 - 2026-12-06

- Added a versioned `.bamfa` project archive.
- Added save and reopen support for model structure, priors, observations, mass balance settings, and metadata.
- Added optional persistence of posterior samples, chain samples, posterior predictive samples, diagnostics, and CSV summaries, including mass balance residuals.
- Added a model-only example project and separate posterior predictive draw export.
- Added integrity checks, archive size limits, path validation, and safe NumPy loading without pickle.
- Added backward-compatible import of v0.2 JSON model files.
- Added posterior draw export as compressed CSV, plus design matrix, observation, and diagnostic exports.
- Updated project ownership and copyright metadata.

## v0.2.0 - 2026-12-06

- Added an editable directed process network.
- Added dynamic model inputs and mass balance settings.
- Added prior and posterior Sankey diagrams.
- Added PyMC sampling, posterior summaries, predictive checks, and diagnostics.

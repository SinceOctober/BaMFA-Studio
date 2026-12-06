# Changelog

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

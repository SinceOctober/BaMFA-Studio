# BaMFA Studio

A graphical interface for Bayesian material flow analysis (BaMFA). BaMFA Studio is an independent research software project created and maintained by **Zongtai Shen**. It is being developed as a graphical companion to the published BaMFA implementations and may be integrated with BaMFAHub after validation.

## Development status

**v0.3.0 | Development prototype**

Build a directed material system, specify prior distributions and observations, select mass balance conditions, run Bayesian inference with PyMC, and inspect posterior estimates, predictive checks, diagnostics, and Sankey diagrams.

## Run locally

Use Python 3.11 in a dedicated environment.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python checks.py
streamlit run app.py
```

On Windows, activate the environment with `.venv\\Scripts\\activate`. In GitHub Codespaces, run:

```bash
streamlit run app.py --server.address 0.0.0.0 --server.port 8501
```

Then open the forwarded port 8501.

For a short sampling test, run `python checks.py --smoke`. It uses one chain with 10 tuning iterations and 10 draws for each of three small systems. This checks execution, not convergence. Run `python checks.py --ui` for the interface startup and editor checks.

## Save and reopen a project

Use **Download project (.bamfa)** in the System editor to save a complete project file. The `.bamfa` file is a ZIP-based package containing:

- `manifest.json`: file format version, application version, timestamps, model fingerprint, and integrity checksums.
- `model.json`: process network, directed flows, prior parameters, observations, mass balance settings, mass unit, and accounting period.
- `model/design-matrix.csv` and `model/observations.csv`: human-readable model structure and input tables.
- `results/posterior.npz`: posterior samples by chain, posterior predictive samples, and sampling diagnostics, when current results are available.
- `results/metadata.json` and CSV summaries: sampling settings, posterior summary, predictive checks, diagnostics, and posterior mass balance residuals.

A project can be saved before sampling. If posterior results exist and still correspond to the current model inputs, they are included. If the model or inputs have changed since the last run, stale results are not included. Run the model again before saving if updated results are required.

A model-only example is included at `examples/First-BaMFA-model.bamfa`. Use **Open a project** to reopen a `.bamfa` file. The model remains editable. If the package contains current posterior results, they are restored for inspection. You can also open a v0.2 `.json` model file; it will be imported without posterior results.

The format is documented in [`docs/project-file-format.md`](docs/project-file-format.md). It uses JSON, CSV, and NumPy arrays. It does not load Python pickle files or execute code from a project archive. Keep a separate copy of important project files. A new download is a new snapshot; it does not overwrite a previously downloaded file.

## Export results

The interface supports separate downloads of:

- Model definition (`.json`).
- Prior and posterior interactive Sankey diagrams (`.html`).
- Posterior summary (`.csv`).
- Posterior draws (`.csv.gz`), with chain and draw identifiers.
- Posterior predictive draws (`.csv.gz`), with chain and draw identifiers.
- Posterior predictive checks (`.csv`) and mass balance residual summaries (`.csv`).
- Sampling diagnostics (`.csv`).
- Design matrix and observation/balance targets (`.csv`).

## Model scope

The prototype uses a single level of processes, independent normal stock priors, truncated normal flow priors, and fixed observation and mass balance noise parameters. Select the processes that require mass balance conditions and the processes with a change in stock. Flow observations must be non-negative; unknown observations and their standard deviations are left blank. All quantities must use the same mass unit and accounting period.

The prior Sankey uses the means of the truncated flow priors. The posterior Sankey uses posterior mean flows and displays 95% HDIs on hover. Stock changes and mass balance residuals are reported separately. A Sankey diagram does not impose mass conservation.

The prototype accepts up to 20 processes, 60 directed flows, and 80 latent variables. Sampling uses one worker with a five-minute time limit per run. The interface supports up to four chains and 2,000 draws and tuning iterations per chain. These are prototype limits, not theoretical limits of BaMFA.

Parent processes, aggregate observations, ratio likelihoods, uncertain observation noise, and full equivalence with all published BaMFA implementations are not yet supported. Do not treat this prototype as a replacement for the published implementations for research applications without independent validation.

## Development roadmap

- Import and validate published BaMFA input files.
- Support parent processes, aggregate observations, and ratio data.
- Evaluate the interface with the published case studies.
- Expand model validation and performance testing before increasing the supported system size.

## Method and documentation

Wang, J., et al. (2024). Bayesian material flow analysis for systems with multiple levels of disaggregation and high dimensional data. *Journal of Industrial Ecology, 28*(6), 1409-1421. https://doi.org/10.1111/jiec.13550

[BaMFA user guide](https://bamfahub.github.io/user-guide/) · [First BaMFA model](https://bamfahub.github.io/start/first-model/) · [GitHub Discussions](https://github.com/orgs/BaMFAHub/discussions)

## Copyright and licence

Copyright (c) 2026 Zongtai Shen. Licensed under the MIT License. See `LICENSE` for the full terms.

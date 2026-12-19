# BaMFA Studio

A graphical interface for Bayesian material flow analysis (BaMFA). BaMFA Studio is an independent research software project. It is being developed as a graphical companion to published BaMFA implementations and may be integrated with BaMFAHub after validation.

[![Tests](https://github.com/SinceOctober/BaMFA-Studio/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/SinceOctober/BaMFA-Studio/actions/workflows/tests.yml)
[![Release](https://img.shields.io/github/v/release/SinceOctober/BaMFA-Studio)](https://github.com/SinceOctober/BaMFA-Studio/releases/latest)
[![Licence](https://img.shields.io/github/license/SinceOctober/BaMFA-Studio)](LICENSE)

**Created and maintained by Zongtai Shen.**

## Get started — v0.5.0

[**Open BaMFA Studio online**](https://bamfa-studio.streamlit.app) · [Download the latest release](https://github.com/SinceOctober/BaMFA-Studio/releases/latest)

Use the online app for quick analyses, or run the same interface on your own computer for larger models and longer sampling runs. Both modes use the same BaMFA model and `.bamfa` project format. No Python programming is required to construct or analyse a model in the interface.

| | Online | Local research |
|---|---|---|
| Access | Browser; no installation | One-time installation; browser interface |
| Intended use | Small models and demonstrations | Larger models and longer runs on your computer |
| Latent quantities / enabled likelihood rows | 80 / 300 | 512 / 1,500 |
| Chains / parallel workers | Up to 4 / 1 | Up to 4 / up to 4, subject to CPU and chain count |
| Tuning / retained draws per chain | Up to 1,000 each | Up to 10,000 each |
| Worker timeout | 5 minutes | 5–120 minutes |
| Project format | `.bamfa` | `.bamfa` |

Local resource ceilings are subject to memory and archive limits; they are not guaranteed model capacities. The hosted app may sleep or reject a run when busy. Use the local mode for confidential or unpublished research data, subject to institutional data policies.

## 1. Use BaMFA Studio online

1. Open [bamfa-studio.streamlit.app](https://bamfa-studio.streamlit.app).
2. Select **Load aluminium example**, or open your own `.bamfa` in **Project**. The synthetic example has 10 processes and 20 flows. No external data are needed.
3. Review **Material system** and **Data & priors**; use **Validation → Validate for inference**.
4. In **Inference**, choose sampling settings and select **Run inference**. For a first example run, try 2 chains, 250 tuning iterations and 250 retained draws per chain, with target acceptance 0.95.
5. Inspect the posterior intervals, Sankey diagram and diagnostics. Select **Download ALL results (.zip)** before closing the browser. The ZIP includes `project.bamfa`, saved runs, available plots, numerical results and reopening instructions.

The example settings are for exploration, not a convergence recommendation. See the [aluminium example guide](docs/aluminium-demo.md) for the case definition.

## 2. Use BaMFA Studio locally

The local app has the same browser interface. Your computer performs the calculations; no cloud account, VS Code or Git installation is required if you download the release ZIP.

### One-time setup (macOS / Linux)

Download and extract **Source code (zip)** from the [latest release](https://github.com/SinceOctober/BaMFA-Studio/releases/latest) (v0.5.0 or later for research mode). Install [Python 3.11](https://www.python.org/downloads/) if needed. Open Terminal in the extracted folder. For example, on macOS you can type `cd `, drag the extracted folder into Terminal, and press Return.

Run these commands once:

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip check
```

For SVG and PNG network export, install [Graphviz](https://graphviz.org/download/) if it is not already available (`brew install graphviz` on macOS with Homebrew). DOT export is available without the Graphviz system executable.

### Start the app (each session)

From the same folder, run:

```bash
bash run-local.sh research
```

Open the local URL printed in Terminal (normally [http://localhost:8501](http://localhost:8501)). On the **Inference** page, confirm **Execution mode: Local research**. Set the number of workers, chains, tuning iterations, retained draws and timeout there. Keep Terminal open during the session. Save the project, then press `Ctrl+C` in Terminal to stop the app.

For the smaller online-style limits on your own computer, use `bash run-local.sh` instead. Stop the running app before switching local modes. There is no need to reinstall packages or activate a Conda environment each time.

<details>
<summary>Windows setup and launch</summary>

In PowerShell, open the extracted release folder and run the following once (requires Python 3.11):

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

For the bounded local mode:

```powershell
$env:BAMFA_EXECUTION_MODE = 'online'
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1
```

The equivalent experimental research launch is:

```powershell
$env:BAMFA_EXECUTION_MODE = 'local-research'
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1
```

The research launcher and process-group timeout handling were designed for POSIX systems; Windows parallel sampling and timeout behaviour have not been independently validated. Start with one worker. Install Graphviz separately for SVG/PNG network export.

</details>

## 3. Move a project between online and local modes

1. In the source app, select **Project → Prepare project download → Download .bamfa**. After inference you can also select **Download ALL results (.zip)** and extract `project.bamfa` from that ZIP.
2. Open the destination app, go to **Project**, select the `.bamfa` file and click **Open selected project**.
3. Continue editing or inspect existing results in **Results history**. Run inference again only if you need a new posterior.

The project carries its model specification and saved results, not the execution mode. The destination app applies its own resource limits to new runs. A project too large to sample online can still be opened for inspection, subject to upload and archive limits. Transfers are manual, not cloud synchronisation. Save a fresh copy before closing either app.

## 4. Research workflow

- **Material system:** edit native network topology, stock changes and balance constraints; adjust network layout, font and zoom, and export diagrams. Imported reference models protect their source topology and provenance.
- **Data & priors:** edit individual parameters or use **Batch editor · tables and CSV** for prior locations/SDs, observations and fixed observation SDs. Validate changes before applying them. See [batch editing](docs/d12a-batch-editor.md).
- **Inference and Results history:** run NUTS explicitly, inspect convergence diagnostics and mass balance residuals, and export posterior intervals, Sankey diagrams and numeric results. Previous runs are retained when model inputs change.
- **Prior comparison:** create up to five prior SD scenarios with a common sampling configuration. Select and run each scenario explicitly, inspect comparisons, then select **Prepare complete comparison ZIP** and **Download complete comparison (.zip)**. Each scenario has its own `.bamfa`. To restore the comparison interface, reopen `baseline.bamfa`, recreate the settings from `comparison.json` and import the completed scenario files. See [prior comparison](docs/d13b-prior-comparison.md).

Use **Project → Import a reference case** for supported Aluminium, Wood and Construction source datasets. See the [Studio user guide](docs/user-guide-v0.4.md), [local research mode](docs/d13a-local-research.md) and [online deployment notes](docs/online-preview.md) for detailed instructions. The original v0.3 interface remains available through `bash run-local.sh legacy` on macOS/Linux.

## Project and data formats

`.bamfa` is a versioned ZIP archive containing JSON model definitions and checksummed numeric NPZ/CSV result artifacts, not executable pickle files. Schema v2 supports multiple immutable runs and marks results stale when the scientific model changes. Keep a separate copy of important projects. The repository example `examples/First-BaMFA-model.bamfa` is a legacy model-only archive that exercises migration. `examples/Starter-v0.4.bamfa` is a native model-only example. Both can be opened from the Project page.

See [Schema v2](docs/schema-v2.md), [legacy migration](docs/d08c-legacy-migration.md), [result management](docs/d08-results-management.md) and [native inference](docs/d09b-inference-results.md).

## Scope and limitations

- Mass-only BaMFA, common unit/period, Normal stock and truncated Normal mass-flow priors, aggregate and ratio likelihoods, fixed or supported Inverse Gamma observation-noise rules. No automatic unit conversion. BaMEFA is a future separate scientific compiler.
- Reference profiles preserve their own defaults and data mappings. The Aluminium Wang default does not enable ratio likelihood; the ElementTracker alternative does. Construction follows the active notebook prior allocation, not its unused helper.
- The execution ceilings above apply to each new run. Local mode also imposes a 64 MiB estimated retained-array budget and existing archive size limits. The three full reference cases exceed the hosted latent-variable limit; import, deterministic validation, editing and archive inspection remain available. One active inference job per application process is permitted. Do not enable local research mode on public hosting.
- Full-case posterior reproduction is not a release requirement and has not been established. Numerical reference and graph checks are not evidence of posterior convergence. A run with few draws or one chain is exploratory; missing diagnostics are not zero. No sampling occurs automatically on import, editing, validation, archive opening or default tests.
- The native UI does not yet include every legacy export, general coefficient editing, direct external inference-result import, or background job scheduling. Use the legacy entrypoint for its original features.

## Tests and technical notes

On macOS, `run-local.sh` uses a process-local PyTensor compatibility configuration unless `BAMFA_PYTENSOR_NATIVE=1` is explicitly set. Disabling native C++ compilation works around SDK/linker incompatibility without changing the mathematical model, but may reduce performance. See [local and release checks](docs/d10-release.md).

```bash
bash run-local.sh test
```

The launcher uses the repository virtual environment directly. Equivalent standard tests with that environment activated: `BAMFA_REQUIRE_PYMC=1 python -m unittest discover -s tests -v` and `python checks.py --ui`. Default checks do not execute MCMC. A deliberately opt-in synthetic sampler API check is documented in [D06](docs/d06-scientific-equivalence.md); it is not a convergence test.

## Licence and attribution

See [LICENSE](LICENSE) for the software licence. Published case-study code and data have their own source attribution and terms; see [third-party notices](THIRD_PARTY_NOTICES.md), [fixture provenance](tests/fixtures/README.md) and the case importer documents. This independent interface is not a claim of endorsement by the original model authors.

## Method and documentation

Wang, J., et al. (2024). Bayesian material flow analysis for systems with multiple levels of disaggregation and high dimensional data. *Journal of Industrial Ecology, 28*(6), 1409–1421. https://doi.org/10.1111/jiec.13550

[BaMFA user guide](https://bamfahub.github.io/user-guide/) · [First BaMFA model](https://bamfahub.github.io/start/first-model/) · [GitHub Discussions](https://github.com/orgs/BaMFAHub/discussions)

Copyright (c) 2026 Zongtai Shen. Licensed under the MIT License.

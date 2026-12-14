# BaMFA Studio

A graphical interface for Bayesian material flow analysis (BaMFA). BaMFA Studio is an independent research software project created and maintained by **Zongtai Shen**. It is being developed as a graphical companion to published BaMFA implementations and may be integrated with BaMFAHub after validation.

## v0.4.1

The native Schema v2 workspace separates material-system structure, prior and likelihood specification, deterministic validation, optional Bayesian inference and historical results. The v0.3 interface is preserved in `legacy_app.py`.

## Install and run

Use Python 3.11 in a dedicated environment. Install Graphviz if using the system graph rendering tools.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt -r requirements-import.txt
python -m pip check
bash run-local.sh
```

On Windows activate `.venv\Scripts\activate` and run `python -m streamlit run app.py --server.address 127.0.0.1`. The native app is also the default entrypoint for hosted Streamlit. For the legacy interface use `python -m streamlit run legacy_app.py`.

On macOS `run-local.sh` uses a process-local PyTensor compatibility configuration unless `BAMFA_PYTENSOR_NATIVE=1` is explicitly set. It disables native C++ compilation to work around SDK/linker incompatibility; it does not change the mathematical model. This may reduce inference performance. See [local and release checks](docs/d10-release.md).

## Online preview

The app can be deployed from `main` with entrypoint `app.py` and Python 3.11 on Streamlit Community Cloud. See [deployment and acceptance](docs/online-preview.md). Hosted and local interactive inference currently use the same bounded settings; larger local research runs are planned separately.

## Quick start

Load the original synthetic aluminium cycle from the sidebar, or open `examples/Aluminium-cycle-demo.bamfa`. It contains 10 processes and 20 flows and fits the bounded interactive inference workflow. See [the example guide](docs/aluminium-demo.md). No empirical case data or posterior results are bundled with this example.

## Workflow

1. **Project:** create a model, open a `.bamfa` archive, migrate a v0.2 JSON/v0.3 archive, or import an original Aluminium, Wood or Construction reference dataset. Download the project before replacing it or closing the browser.
2. **Material system:** define directed flows, stock changes, process groups and mass balance constraints. Native projects support topology edits; reference imports protect source topology and provenance.
3. **Data & priors:** edit resolved priors, observations, aggregate/ratio expressions and noise. Scale means standard deviation. Distinguish structural zeros from measured zeros and missing observations.
4. **Validation:** validate and compile without sampling.
5. **Inference:** explicitly start a bounded PyMC NUTS run. Use small systems; the browser waits for completion or timeout. Results are not automatically converged or saved to disk.
6. **Results history:** inspect posterior quantities, diagnostics, predictive checks, mass balance residuals and posterior mean Sankey diagrams. Download result data or the entire project. Historical results stay linked to their original model fingerprint.

The sidebar **Display settings** provides four text sizes; browser zoom can enlarge fixed-size table components. Preferences are session-local and do not alter the model fingerprint.

Read the [user guide](docs/user-guide-v0.4.md) for details.

## Project and data formats

`.bamfa` is a versioned ZIP archive containing JSON model definitions and checksummed numeric NPZ/CSV result artifacts, not executable pickle files. Schema v2 supports multiple immutable runs and marks results stale when the scientific model changes. Keep a separate copy of important projects. The repository example `examples/First-BaMFA-model.bamfa` is a legacy model-only archive that exercises migration. `examples/Starter-v0.4.bamfa` is a native model-only example. Both can be opened from the Project page.

See [Schema v2](docs/schema-v2.md), [legacy migration](docs/d08c-legacy-migration.md), [result management](docs/d08-results-management.md) and [native inference](docs/d09b-inference-results.md).

## Scope and limitations

- Mass-only BaMFA, common unit/period, Normal stock and truncated Normal mass-flow priors, aggregate and ratio likelihoods, fixed or supported Inverse Gamma observation-noise rules. No automatic unit conversion. BaMEFA is a future separate scientific compiler.
- Reference profiles preserve their own defaults and data mappings. The Aluminium Wang default does not enable ratio likelihood; the ElementTracker alternative does. Construction follows the active notebook prior allocation, not its unused helper.
- Interactive inference is deliberately limited to 80 latent quantities, 300 enabled likelihood rows, one worker, 1–4 chains, 10–1,000 tuning and retained iterations per chain, and a five-minute worker limit (including compilation and export). The three full reference cases exceed the interactive latent-variable limit; import, deterministic validation, editing of supported parameters, and archive inspection remain available. This is a product limit, not a theoretical limit of BaMFA.
- Full-case posterior reproduction is not a release requirement and has not been established. Numerical reference and graph checks are not evidence of posterior convergence. A run with few draws or one chain is exploratory; missing diagnostics are not zero. No sampling occurs automatically on import, editing, validation, archive opening or default tests.
- The native UI does not yet include every legacy export, general coefficient editing, direct external inference-result import, or background job scheduling. Use the legacy entrypoint for its original features.

## Tests

```bash
bash run-local.sh test
```

Equivalent standard tests: `BAMFA_REQUIRE_PYMC=1 python -m unittest discover -s tests -v` and `python checks.py --ui`. Default checks do not execute MCMC. A deliberately opt-in synthetic sampler API check is documented in [D06](docs/d06-scientific-equivalence.md); it is not a convergence test.

## Licence and attribution

See [LICENSE](LICENSE) for the software licence. Published case-study code and data have their own source attribution and terms; see [third-party notices](THIRD_PARTY_NOTICES.md), [fixture provenance](tests/fixtures/README.md) and the case importer documents. This independent interface is not a claim of endorsement by the original model authors.

## Method and documentation

Wang, J., et al. (2024). Bayesian material flow analysis for systems with multiple levels of disaggregation and high dimensional data. *Journal of Industrial Ecology, 28*(6), 1409–1421. https://doi.org/10.1111/jiec.13550

[BaMFA user guide](https://bamfahub.github.io/user-guide/) · [First BaMFA model](https://bamfahub.github.io/start/first-model/) · [GitHub Discussions](https://github.com/orgs/BaMFAHub/discussions)

Copyright (c) 2026 Zongtai Shen. Licensed under the MIT License.

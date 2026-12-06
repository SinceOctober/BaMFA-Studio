# BaMFA Studio

A graphical interface for Bayesian material flow analysis (BaMFA), created and maintained by **Zongtai Shen**. This is the initial personal release of an independent research software project, with a possible future fork into [BaMFAHub](https://bamfahub.github.io/) after validation.

## Development status

**v0.2.0 | Initial public prototype**

Create a directed material system, edit prior parameters and observations, set mass balance conditions, and explore the results through network diagrams, Sankey diagrams, posterior distributions, and posterior predictive checks. The built-in tutorial reproduces the First BaMFA model on BaMFAHub.

## Run locally

Use Python 3.11 in a dedicated environment.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python checks.py
streamlit run app.py
```

On Windows, activate the environment with `.venv\Scripts\activate`. In GitHub Codespaces, use `streamlit run app.py --server.address 0.0.0.0 --server.port 8501` and open the forwarded port.

For a short sampling test, run `python checks.py --smoke`. It uses one chain with 10 tuning iterations and 10 draws for each of three small systems. This checks execution, not convergence. Run `python checks.py --ui` for the interface startup and editor checks.

## Model scope

The prototype uses a single level of processes, independent normal stock priors, truncated normal flow priors, and fixed observation and mass balance noise parameters. Select the processes that require mass balance conditions and the processes with a change in stock. Flow observations must be non-negative; unknown observations and their standard deviations are left blank. All quantities must use the same mass unit and accounting period.

The prior Sankey uses the means of the truncated flow priors. The posterior Sankey uses posterior mean flows and displays 95% HDIs on hover. Stock changes and mass balance residuals are reported separately. A Sankey diagram does not impose mass conservation.

The prototype accepts up to 20 processes, 60 directed flows, and 80 latent variables. Sampling uses one worker with a five-minute time limit, including model initialisation and predictive sampling. The interface supports up to four chains and 2,000 draws and tuning iterations per chain. These are prototype limits, not theoretical limits of BaMFA.

## Next steps

- Import and validate published BaMFA input files.
- Support parent processes, aggregate observations, and ratio data.
- Evaluate the interface with the published case studies.

## Method and documentation

Wang, J., et al. (2024). Bayesian material flow analysis for systems with multiple levels of disaggregation and high dimensional data. *Journal of Industrial Ecology, 28*(6), 1409–1421. https://doi.org/10.1111/jiec.13550

[BaMFA user guide](https://bamfahub.github.io/user-guide/) · [First BaMFA model](https://bamfahub.github.io/start/first-model/) · [GitHub Discussions](https://github.com/orgs/BaMFAHub/discussions)


## Copyright and licence

Copyright (c) 2026 Zongtai Shen. Licensed under the MIT License. See `LICENSE` for the full terms.

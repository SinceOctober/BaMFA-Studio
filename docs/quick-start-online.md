# Online quick start

1. Open [BaMFA Studio](https://bamfa-studio.streamlit.app/).
2. Select **Load aluminium example**. This replaces the active project; save it first if needed.
3. Inspect **Material system** and **Data & priors**. Validate the model on the **Validation** page.
4. Open **Inference** and use 2 chains, 250 tuning iterations, 250 retained draws per chain and target acceptance 0.95 for an exploratory example run.
5. Inspect posterior intervals, Sankey diagrams and diagnostics. Download **ALL results (.zip)** before leaving the app.

The example is synthetic. These settings demonstrate execution, not convergence. The hosted mode has a five-minute worker limit and does not retry automatically.

For larger analyses, follow the [local setup](../README.md#2-use-bamfa-studio-locally).

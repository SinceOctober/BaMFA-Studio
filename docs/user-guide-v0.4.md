# BaMFA Studio v0.5.0 — User guide

## Getting started

Run `bash run-local.sh` on macOS/Linux, or `python -m streamlit run app.py --server.address 127.0.0.1` with your Python 3.11 virtual environment active. The app opens a native two-process example with an observed flow and a prior. Use Project to create, open or download a model. The legacy interface remains available through `bash run-local.sh legacy`.

### Display and navigation

Open **Display settings** in the sidebar to select Compact (14 px), Standard (16 px), Large (18 px) or Extra large (20 px). The preference changes the base text size, network graph labels and posterior plot labels within the current browser session. It does not alter the scientific model or saved runs. Some Streamlit table components use their own rendering; browser zoom is an additional option. Resize the browser or select fewer network nodes for dense graphs.

### Model structure

Use Material system to add processes, directed flows and stock changes. Native models allow topology editing, including overlapping groups. Source imports protect their original topology. A flow is a directed non-negative quantity. Stock changes can be signed. Fixed values are known quantities; structural zeros are exactly zero; latent quantities require priors. A measured zero is an observation, not a structural-zero declaration.

Enable mass balance for appropriate internal processes and specify a positive residual standard deviation. The constraints are probabilistic likelihood terms, not exact algebraic elimination. Native balance expressions update with topology edits. Remove dependent observations and constraints before deleting variables; existing historical run dependencies can block unsafe removals.

### Data and uncertainty

Enter prior location and standard deviation (not variance) for each latent quantity. Edit observed values and status separately. Native models support direct observations, sums of variables, and ratios of two sums. Ratios use the actual quotient; a denominator that is identically zero is invalid. Noise may be fixed or use the supported Inverse Gamma SD specification for imported profiles. Changing a shared noise specification affects all listed targets. The app does not infer units or silently recompute imported prior allocation rules.

### Import and validation

Project → Import a reference case accepts the original Aluminium TXT tables, the Wood workbook and Construction TXT tables. Required filenames are shown in the form. Specify the verified computational unit: Wood uses the audited computational scale. Select fixed or hierarchical noise and whether ratio likelihood is enabled. Default ratio settings: Aluminium Wang off, Wood and Construction on. Consult the case-specific importer docs for data sources and limitations. Use Validation → Validate for inference to compile the model without sampling. Export numerator matrices, ratio denominators and targets if needed; a numerator matrix alone does not represent a ratio model.

### Inference

Save the project first. Choose Inference, confirm the model size and enter chain count, tuning iterations, retained draws, target acceptance and optional advanced settings. Press Run inference only if desired. The online and normal local worker is limited to 80 latent variables and 300 enabled likelihood rows, one worker and five minutes. Use `bash run-local.sh research` for bounded local research inference; see [D13A](d13a-local-research.md). The page waits for completion; there is no background job queue or automatic retry. A failure or timeout preserves the previous model and results. Short exploratory runs do not establish convergence. Larger published cases may be admitted in local research mode subject to resource limits; full posterior reproduction is not established.

### Results and saving

Select Results history and a run. View posterior quantities, 95% HDIs, histograms and traces. Review R-hat, ESS, MCSE, divergences, tree depth and BFMI where available. Review simulated predictive checks separately from mass balance residuals; neither alone validates the model. Sankey width is posterior mean flow. Download the numeric bundle and its metadata, CSV summaries, selected or small complete posterior draw tables, and the Sankey HTML. Download a complete `.bamfa` from Project to retain the model and all historical runs together.

A stale result refers to the earlier model fingerprint. It remains inspectable but does not describe edited model inputs. New runs get unique IDs. Legacy v0.2 JSON and v0.3 archives can be opened and saved as native Schema v2 projects; the original files remain unchanged. Unknown historical diagnostics are not invented. The browser workspace is not an automatic persistent store: download projects before closing/reloading or replacing them.

## Limits and troubleshooting

Use Python 3.11 and pinned dependencies. On Apple Silicon, use the local script's process-local C++-disabled PyTensor mode if the system linker is incompatible. Do not edit scientific distributions or upgrade pinned packages to silence environment errors. The compatibility mode may be slower during actual sampling. See [release checks](d10-release.md). Mass-only BaMFA is supported; BaMEFA coupling and arbitrary expression editing are outside the current scope.

### Display identifiers and disconnected processes

The native workspace shows short aliases (P2, F1, etc.) for generated internal IDs. The Technical identifiers expander provides the original IDs used in archives and result exports. Aliases are presentation-only and may change after a deletion; source identifiers in imported cases are preserved. Adding a process does not invent a flow. Select its source and destination under Add flow or stock change to connect it.

## Inspect and save a completed inference

During an explicitly requested run, the progress bar counts tuning and retained
iterations for every chain. Preparing the sampler may take time before the first
iteration. The estimated sampling time remaining is an extrapolation, not a
completion guarantee. The worker time limit is a separate countdown. The bar
reaches 100% only after the output project archive has been verified.

After inference, the same page displays the latest result and a prominent
**Download ALL results (.zip)** button. The ZIP contains `project.bamfa`, every
saved run's numeric artifacts, selected-run standalone Sankey and interval charts
when available, selected-run draws as compressed CSV when within the export
limit, the current model network as DOT and SVG when Graphviz is available, and
`README.md`. Individual downloads remain available. To resume, extract the ZIP,
open `project.bamfa` using Project → Open selected project, and inspect Results
history. Do not upload the outer ZIP. No new sampling is needed. Save before
leaving a browser session; server session storage is not permanent.

Network text size controls the actual Graphviz font. The SVG is displayed at its
natural size in a scrollable viewport; the independent zoom setting changes the
entire diagram's displayed size. SVG/PNG/DOT export remains available. Graphviz
unavailability or a graph above the rendering safety limits triggers the
fit-to-width fallback. The original aluminium example has a dedicated Sankey
layout with short labels and full labels on hover. Other networks use automatic
layout. Cyclic links can still cross. Sankey widths are posterior mean mass
flows, not a depiction of stock accumulation or balance residuals.

## Batch editing and prior comparison

Use [Batch editor](d12a-batch-editor.md) for validated changes to existing prior and observation parameters and CSV round trips. Use [Prior comparison](d13b-prior-comparison.md) for one to five frozen prior SD scenarios; run each explicitly and save the comparison ZIP. Each scenario can be reopened as an ordinary `.bamfa` project.

# Illustrative aluminium cycle

This original teaching example is synthetic. It is not a reconstruction of any country, company or published dataset. No published diagram, numerical table, supplementary file or code was copied to create it. Background reading (not data sources): Wang et al. (2024), DOI 10.1111/jiec.13550; Bertram et al. (2009), DOI 10.1111/j.1530-9290.2009.00158.x. The system counts aluminium content rather than gross product mass.

Load **Quick start → Load aluminium example**. It replaces the session model; download your current project first. Alternatively open `examples/Aluminium-cycle-demo.bamfa`. A new demo session contains no posterior. The existing model editor and inference backend are unchanged. Suggested introductory settings: 2 chains, 250 tune, 250 draws, 1 worker, target acceptance 0.95. Click Run inference explicitly. These are exploratory settings; convergence and execution time are not guaranteed.

## Model specification

10 nodes include four boundary accounting processes (primary supply, imports, exports and disposal/losses). Six internal processes carry soft zero-target mass balance constraints with fixed SD 2 kt Al/year. Twenty flows have non-negative truncated Normal priors; pre-truncation location and scale are deliberately coarse, distinct from synthetic truth. One signed stock change in in-use products has a Normal(0,15²) prior. Six noisy flow observations use truncated Normal likelihoods with explicitly supplied fixed SDs. The other 14 flows and stock change have no direct observations. No ratios, shared noise hyperparameters or energy quantities are needed for this simple example. The reference point (used only for demonstration and tests) balances all six internal processes; the observations and priors are not set equal to reference truth.

| ID | From → to | Reference | Prior location | Prior SD | Observation | Obs SD |
|---|---|---:|---:|---:|---:|---:|
| F00 | P0 → P2 | 60 | 55 | 27.5 | 62 | 4 |
| F01 | P1 → P2 | 10 | 15 | 7.5 | 9 | 2 |
| F02 | P2 → P3 | 100 | 90 | 45 | — | — |
| F03 | P2 → P7 | 8 | 10 | 5 | — | — |
| F04 | P2 → P9 | 2 | 4 | 3 | — | — |
| F05 | P3 → P4 | 75 | 70 | 35 | 77 | 5 |
| F06 | P3 → P7 | 15 | 12 | 6 | — | — |
| F07 | P3 → P8 | 8 | 10 | 5 | — | — |
| F08 | P3 → P9 | 2 | 4 | 3 | — | — |
| F09 | P4 → P5 | 60 | 50 | 25 | 58 | 5 |
| F10 | P4 → P9 | 5 | 8 | 4 | — | — |
| F11 | P5 → P6 | 50 | 45 | 22.5 | — | — |
| F12 | P5 → P8 | 5 | 8 | 4 | — | — |
| F13 | P5 → P9 | 5 | 6 | 3 | — | — |
| F14 | P6 → P7 | 35 | 30 | 15 | 36 | 4 |
| F15 | P6 → P8 | 10 | 12 | 6 | — | — |
| F16 | P6 → P9 | 5 | 7 | 3.5 | — | — |
| F17 | P7 → P2 | 40 | 35 | 17.5 | 38 | 4 |
| F18 | P7 → P8 | 15 | 12 | 6 | — | — |
| F19 | P7 → P9 | 3 | 5 | 3 | — | — |
| S04 | P4 stock change | 10 | 0 | 15 | — | — |

All quantities in kt Al/year. Boundary input totals 70; exports 38 and disposal 22; net stock accumulation 10. The synthetic reference satisfies global closure.

## Result inspection

Results history contains posterior summary, selected distributions and traces, diagnostics, predictive checks, residuals and posterior mean Sankey. The added interval overview pools retained draws and uses the empirical shortest interval convention; mean and interval endpoints are separate marks, so an outlying mean is not clipped. Historical runs use their own saved topology or IDs, not edited current topology. The plot is not a convergence test. Download the complete project to keep results.

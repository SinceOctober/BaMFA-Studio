# D06 — Scientific equivalence of the BaMFA inference backend

Base: D05B, commit `1183a83` (user-confirmed tests). The source interface and
v0.3 app, model, persistence, dependencies and CI workflow are unchanged.

## Reference and scope

Aluminium: Wang et al. (2024), the supplied original BayesianMFAcode snapshot.
Wood: the supplied ElementTracker Wood snapshot, with `input-global(6).xlsx`;
not a verified Yayla et al. publication commit. The D01/D02 audit arrays
come from the original preprocessing and prior routines. `reference_graph`
independently implements the reference model formulas in PyMC 5, using only
those arrays. It does not use Studio's compiler coefficients or resolved SDs.
The graph is a reference port, **not a live PyMC3 execution**. The mapping of
original columns and rows to Studio IDs is first checked by `reference_check`.
The port preserves distinct stock and flow vectors, the lower-truncated Normal
flow likelihood and prior, the nonlinear ratio, the shared Aluminium balance
SD in hierarchical mode, and the fixed Wood balance SD. This scope does not
include Construction, BaMEFA, or the archived Wood prior profile.

## Local private inputs

The separate `BaMFA-D06-private-reference.zip` contains user-supplied original
inputs and the two audit array/likelihood files. It contains no original private
Python source. Do not commit or publish it, or any generated run outputs.
Upload the code patch in the repository; upload the private archive, then
move/extract it outside the repository (see commands below). Keep the private
files in a location that you control; Codespaces is a cloud environment.

```bash
cd /workspaces/BaMFA-Studio
source .venv/bin/activate
unzip -o BaMFA-Studio-v0.4-D06-patch.zip -d .
rm BaMFA-Studio-v0.4-D06-patch.zip
BAMFA_REQUIRE_PYMC=1 python -m unittest discover -s tests -v
python -m py_compile core/*.py tests/*.py
```

Expected 56 tests (51 previous + 5 new). The actual graph test runs four
configurations as subtests. CI already enforces real PyMC imports.

```bash
mkdir -p "$HOME/bamfa-d06"
unzip BaMFA-D06-private-reference.zip -d "$HOME/bamfa-d06"
rm BaMFA-D06-private-reference.zip
REF="$HOME/bamfa-d06/reference"
python -m core.equivalence \
  --aluminium-dir "$REF/aluminium-data" \
  --wood-workbook "$REF/wood-input.xlsx" \
  --audit-dir "$REF/audit" \
  --stage graph --output "$HOME/bamfa-d06/graph-v1"
```

D06A checks 8 configurations, 5 interior probes per configuration. At each
point: three independent physical log density comparisons (Studio graph,
reference graph, numerical formula); transformed totals with and without
Jacobians. Absolute and relative tolerances are those in `compare_factors`
(1e-7, 1e-9), and totals use 1e-6, 1e-9. The domain factor contributes zero at
interior points. These probes are not posterior draws or a global proof of
graph equality. Existing synthetic tests cover zero denominators and finite
bounds. On failure, do not run the posterior stage; retain the manifest.

## D06B — posterior comparison

Run after D06A succeeds. Use a separate new output directory for each case.
The two graphs have matched scientific assumptions and numerical settings,
with independent seeds (reference seed, Studio seed+1). Explicit NUTS is used
in both models; the initialization is not the original notebook's jitter
workflow. This is a controlled backend comparison, not exact reproduction of
published draws. Default reference scenarios: Aluminium fixed SD, ratios off;
Wood fixed SD, ratios on. Other configurations can be run independently.

```bash
python -m core.equivalence --case aluminium --stage posterior \
  --mode fixed --ratios default --aluminium-dir "$REF/aluminium-data" \
  --audit-dir "$REF/audit" --output "$HOME/bamfa-d06/aluminium-v1" \
  --chains 4 --draws 2000 --tune 2000 --cores 2 --target-accept .95 --max-treedepth 12
python -m core.equivalence --case wood --stage posterior \
  --mode fixed --ratios default --wood-workbook "$REF/wood-input.xlsx" \
  --audit-dir "$REF/audit" --output "$HOME/bamfa-d06/wood-v1" \
  --chains 4 --draws 2000 --tune 2000 --cores 2 --target-accept .95 --max-treedepth 12
```

The runner automatically rechecks the selected graph before sampling. The
output directory must not already exist and must be outside a Git working
tree. It writes `reference.nc` immediately after the first sampling run and
`studio.nc` after the second; there is no automatic resume. `manifest.json`
records versions, input/code hashes, settings, stages and failure messages.
`posterior_comparison.csv` contains aligned latent and enabled random SD
summaries: means, SDs, empirical 95% HDIs, R-hat, bulk/tail ESS, MCSE of mean
and SD, pooled-SD standardised mean difference, SD ratio and HDI overlap.
`conditional_locations.csv` checks Studio deterministic row locations against
the original matrices, using the same Studio posterior draws. These are not
posterior predictive samples. `predictive_comparison.csv` provides independent
posterior predictive replicates from the reference likelihood families and
SDs, with predictive intervals, tail probabilities, and RMSE of conditional
residuals; these are descriptive diagnostics, not evidence of exact model
identity. Sampler diagnostics include divergences, tree-depth hits and BFMI.

### Interpretation

The mean screen compares the independent-run difference with an approximate
simultaneous normal MCSE interval (Bonferroni across sampled quantities).
A provisional margin of 0.1 pooled posterior SD is an explicitly selected
numerical comparison criterion, not a physical threshold or a universal
BaMFA requirement. `within_mean_margin` needs the whole interval inside the
margin; `outside_mean_margin` needs the interval outside; otherwise the
result is inconclusive. R-hat > 1.01, ESS bulk/tail < 400, non-finite metrics,
constant quantities, divergences, saturation and low BFMI require review.
The CSV per-quantity screen uses R-hat and ESS; global sampler diagnostics
are separately reported. Review distribution shape, HDIs, SD, PPC and model
fit before claiming equivalence. Increase draws or investigate geometry as
appropriate; never automatically accept nonconverged or imprecise runs.
There is no automatic `posterior_passed` state. The margin and sampling
configuration are recorded and can be changed in a prespecified sensitivity
analysis.

## Validation status at delivery

All 50 runnable tests passed in Python 3.13.5; two test classes were skipped
(6 actual PyMC test methods total), because the installed PyMC 5.27.1 cannot
import `concat` from ArviZ 1.1.0. 56 methods are expected in pinned Python 3.11.
D05B's 11,247 independent numerical checks were rerun successfully. The five
D06 probes per configuration gave 18,745 numerical factor comparisons across
40 points, all passing; maximum absolute difference 1.862645149230957e-9.
Neither the new independent PyMC graph nor the real-case MCMC was executed in
this environment. Actual D06A and D06B acceptance remains pending.

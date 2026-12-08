# D05B — PyMC backend and log-density verification

Status: **implementation candidate; PyMC execution gate pending**. Apply after D05A, or use the cumulative D05A+B patch on the D04 branch. Do not merge or release until the pinned Python 3.11/PyMC 5.6.1 tests pass. The existing v0.3 app, model, archive format and dependency pins are unchanged.

## Public interface

```python
from core.legacy_import import import_aluminium
from core.pymc_backend import build_pymc_model, sample_model
from core.schema import SamplingConfig

project = import_aluminium('/path/to/data', model_unit='legacy_model_unit')
built = build_pymc_model(project)
# Explicitly opt into a sampling run; this example is an execution smoke test.
trace = sample_model(built, SamplingConfig('smoke', chains=1,
    tune_per_chain=10, draws_per_chain=10, cores=1))
```

The unit label above is for numerical auditing only. It is not a verified physical unit. No automatic unit conversion is implemented. The sampler uses explicit NUTS with the configured tuning, seed, chains, cores, target acceptance and optional maximum tree depth; it does not reproduce the legacy notebook's jitter initialisation. No convergence claim is made from a smoke test.

## Statistical design

- Compile the resolved Project, not a hard-coded case. Vectorise priors by distribution and upper-bound type; preserve the ordered latent vector as `theta` with a `variable_id` coordinate.
- Normal and Truncated Normal priors; the latter preserves the lower and optional upper truncation bounds. Lognormal is explicitly rejected pending an agreed log-space parameter convention. Priors that conflict with declared support are rejected.
- Affine predictions include constant offsets from fixed quantities. Ratio predictions use the actual quotient. At an exactly zero denominator the graph adds a negative-infinite potential; the placeholder denominator of 1 is used only at rejected points, never to change valid predictions. No epsilon is added.
- Normal and lower-truncated (zero) Normal likelihoods, including the truncation normalisation term. Negative observations under a truncated likelihood are rejected. An enabled constraint is a likelihood; a disabled observation or constraint is not.
- Fixed SDs remain constants. Each used Inverse Gamma SD ID is represented by exactly one independent component of `random_sd`; repeated references share that component. This is a prior on SD, not variance. Unused noise parameters do not enter the posterior.
- `predicted_rows` and `row_sd` carry the enabled `row_id` coordinate. These are conditional location parameters and SDs, not posterior predictive draws. In particular, the location of a truncated Normal is not its expectation.
- An untransformed audit graph permits factor-level physical-coordinate density checks. The default sampling graph keeps standard PyMC transforms, and the test suite checks the density with and without Jacobians. An audit graph cannot be passed to `sample_model`.
- No BaMEFA inference, derived-variable inference, multiple-material balance generation, result persistence, posterior predictive generation, or GUI integration is introduced here. The mass-only compiler remains explicitly separate from future BaMEFA compilation.

## Local acceptance

In the existing Python 3.11 venv (retain the repository's PyArrow 18.1.0 pin):

```bash
python -m pip install -r requirements-import.txt
python -m pip check
python -c 'import openpyxl, pymc; print(pymc.__version__)'
BAMFA_REQUIRE_PYMC=1 python -m unittest discover -s tests -v
python -m py_compile app.py model.py visualisation.py project_io.py checks.py core/*.py tests/*.py
python checks.py --smoke --ui
```

Expected full suite: 51 tests, no skips. CI now installs both requirements files before discovery, checks imports, sets `BAMFA_REQUIRE_PYMC=1`, then runs the existing v0.3 smoke and UI checks. The CI timeout is 25 minutes to accommodate compilation. No dependency version upgrades are proposed. Do not use the snapshot's requirements file to overwrite the live repository.

## Private reference replay

Extract the D01/D02 audit and original Aluminium archive outside the public repository. Supply the original Wood workbook locally; do not commit those files.

```bash
python -m core.logp_check \
  --aluminium-dir /path/to/BayesianMFAcode-main/aluminiummodel/data \
  --wood-workbook '/path/to/input-global(6).xlsx' \
  --audit-dir /path/to/BaMFA-v0.4-D01-D02-audit \
  --aluminium-unit legacy_model_unit --wood-unit legacy_model_unit
```

The default run compares each physical-coordinate PyMC factor and the transformed sampling graph's total density without Jacobian against independent SciPy densities calculated from the stored reference arrays and likelihood CSV. With `--numeric-only`, it checks the backend-neutral plan instead of executing PyMC. Three interior physical points per case/noise/ratio configuration are used; this is a pointwise check, not a proof of equivalence everywhere. It is not a comparison against a running original PyMC3 graph. The original data and reference arrays are not included in this patch.

### Executed in development environment (Python 3.13.5)

| Case | Noise | Ratio | Factors across three points | Max absolute difference (plan vs reference) |
|---|---|---|---:|---:|
| Aluminium | Fixed | Off | 843 | 4.37e-11 |
| Aluminium | Fixed | On | 1122 | 4.37e-11 |
| Aluminium | Hierarchical | Off | 1014 | 1.16e-10 |
| Aluminium | Hierarchical | On | 1569 | 1.16e-10 |
| Wood | Fixed | Off | 1233 | 1.46e-11 |
| Wood | Fixed | On | 1581 | 1.46e-11 |
| Wood | Hierarchical | Off | 1596 | 1.46e-11 |
| Wood | Hierarchical | On | 2289 | 1.46e-11 |

All 11,247 factor comparisons passed (`atol=1e-7`, `rtol=1e-9`). The factor count includes the zero-valued ratio domain term where applicable, and counts each shared SD once per point. 46 tests passed locally, including all 42 D05A tests and four new backend-contract tests. The entire actual PyMC test class (five tests) was skipped because installed PyMC 5.27.1 cannot import `concat` from installed ArviZ 1.1.0; an isolated older ArviZ installation was unavailable. The target Python 3.11 environment is not available here. **No new PyMC model was executed, and no NUTS run or posterior equivalence is claimed.** The five actual backend tests and the default reference replay are mandatory gates in the intended environment. The Wood profile still refers to the supplied ElementTracker snapshot, not a certified publication commit.

Version-specific API references checked: [PyMC 5.6.1 Model](https://www.pymc.io/projects/docs/en/v5.6.1/_modules/pymc/model.html) and [continuous distributions](https://www.pymc.io/projects/docs/en/v5.6.1/_modules/pymc/distributions/continuous.html).

## UI implications and remaining work

Use human-readable names and source references in the future interface; keep variable/row IDs for exports and diagnostics. Present a compact validation summary before sampling, with expandable source-specific errors and separate input, run and result states. Show Fixed SD versus Estimated SD explicitly, keep optional advanced settings collapsed, and never label conditional locations as posterior predictions. No GUI changes occur in D05B.

After the runtime gates: compare independent original and new implementations at matched parameter points, perform matched MCMC comparisons with diagnostics and Monte Carlo error, verify Construction and the published Wood profile, then implement posterior predictive checks, result exports, v0.3 project migration and the new GUI. BaMEFA requires its own scientific compiler.


## Lightweight CI policy (v0.4 revision)

The default CI suite validates model construction, physical-coordinate factor
log densities, transformed densities and Jacobians. It does not execute NUTS.

The synthetic sampler execution smoke is opt-in:

```bash
BAMFA_REQUIRE_PYMC=1 \
BAMFA_RUN_SAMPLER_SMOKE=1 \
python -m unittest discover -s tests -p 'test_pymc_backend.py' -v
```

A sampler smoke checks that the backend can execute a tiny synthetic run. It
does not establish convergence and is not part of D06 scientific equivalence.
The application retains `sample_model()` for an explicit user-requested
inference run.

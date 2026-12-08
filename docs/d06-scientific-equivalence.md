# D06 — Lightweight deterministic scientific validation

**Base source:** `7c259b9e90264b6e3e91f2c31317e3ab02d9ebb4`  
**Scope:** deterministic graph and log-density validation only.  
**MCMC status:** full-case posterior comparison is retired from the v0.4 acceptance path.

## 1. Scientific reference scope

- Aluminium: supplied Wang et al. (2024) reference implementation snapshot.
- Wood: supplied ElementTracker Wood snapshot and `input-global(6).xlsx`; the snapshot is not tied to a verified publication commit.
- Construction is handled separately in D07.
- BaMEFA is outside the v0.4 mass-only compiler.

The reference graph is an independent PyMC 5 port of the supplied formulas and audit arrays. It is not a live PyMC3 execution.

## 2. Ratio defaults — do not reinterpret them as an error

`--ratios default` is deliberately case-specific in `core/equivalence.py`:

- Aluminium: ratios off, matching the supplied Wang Aluminium profile.
- Wood: ratios on, matching the supplied Wood profile.

The separate `aluminium-elementtracker-archive` profile enables ratios. Do not silently change the Wang profile default.

D06A tested ratio on and off for both cases. A log line showing zero enabled ratio observations for the Aluminium Wang default is expected; it is not evidence that the ratio compiler is broken.

## 3. D06A — graph equivalence

**User-reported result: passed.**

The retained graph manifest reports:

```text
stage = graph
status = graph_passed
configurations = 8
```

The eight configurations cover two cases × two noise modes × two ratio settings. The graph checks compare Studio, independent reference and numerical log-density factors at deterministic interior points, including transformed totals and Jacobian handling.

These checks do not run NUTS and do not establish posterior convergence.

Keep the original manifest and its input/code hashes. Do not rerun D06A unless the importer, compiler, profile, likelihood or reference arrays change.

## 4. D06B-Lite — numerical reference replay without PyMC or MCMC

Use the existing `core.logp_check --numeric-only` path. It uses the backend-neutral compiler and independent NumPy/SciPy reference calculations. It does not import PyMC and does not call `sample_model()`.

```bash
python -m core.logp_check \
  --aluminium-dir /workspaces/BaMFA-D06-private/reference/aluminium-data \
  --wood-workbook /workspaces/BaMFA-D06-private/reference/wood-input.xlsx \
  --audit-dir /workspaces/BaMFA-D06-private/reference/audit \
  --aluminium-unit legacy_model_unit \
  --wood-unit legacy_model_unit \
  --numeric-only
```

It evaluates both cases, fixed and hierarchical noise, and ratio off/on at three deterministic interior points per configuration. The D05B validation record reports 11,247 factor comparisons across eight configurations, all passing. Re-run only when the relevant source code changes.

`legacy_model_unit` is an audit label, not a verified physical unit.

## 5. Interrupted full posterior run

A previous Aluminium run started NUTS with four chains, 2,000 tuning iterations and 2,000 retained draws per chain. The Codespace stopped before completion. No completed posterior comparison was confirmed, and the Wood posterior run was not confirmed to have started.

**Do not restart this run.** Its partial log/output is not accepted as a posterior result. Full-case MCMC is not a v0.4 release gate.

The `--stage posterior` option remains in the research utility for possible future use, but must not be used by the standard CI workflow or ordinary development.

## 6. Default CI must not run MCMC

The exact v0.4 source previously ran MCMC from two default test paths:

1. `tests/test_pymc_backend.py::test_transformed_model_and_short_nuts_smoke` ran one synthetic chain with 10 tuning iterations and 10 draws.
2. `.github/workflows/tests.yml` ran `python checks.py --smoke --ui`, which launched three additional synthetic sampler runs.

The revised default CI must not execute either path.

- The NUTS smoke method is now opt-in through `BAMFA_RUN_SAMPLER_SMOKE=1`.
- The GitHub Actions command is changed to `python checks.py --ui`.
- Deterministic PyMC graph, physical log-density and Jacobian tests remain in the normal suite.
- The D06B-Lite numerical replay does not use PyMC or MCMC.

Optional synthetic sampler smoke, only when explicitly requested:

```bash
BAMFA_REQUIRE_PYMC=1 \
BAMFA_RUN_SAMPLER_SMOKE=1 \
python -m unittest discover -s tests -p 'test_pymc_backend.py' -v
```

This tests the sampler API only. It is not a convergence test or a scientific equivalence claim.

## 7. D06 acceptance

D06 is accepted when:

- the existing D06A eight-configuration graph manifest remains passed;
- D06B-Lite numerical reference replay passes when relevant code changes;
- ratio on/off, zero-denominator, fixed/hierarchical noise and Jacobian tests pass;
- default CI does not run MCMC;
- documentation makes clear that deterministic graph/log-density checks are not posterior convergence evidence.

No real-case posterior reproduction is required for v0.4.

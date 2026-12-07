# BaMFA Studio Schema v2 — D04 implementation

**Status:** D04 implementation prototype. The data structures and validation rules are implemented and tested. Schema v2 is not yet the `.bamfa` file format, the production model compiler, or a released public API.

## 1. Design objective

Schema v2 separates the physical system, model quantities, mathematical expressions, evidence, statistical assumptions, and numerical results. This prevents a source spreadsheet row, an aggregate observation, and a latent model variable from being treated as the same object.

The core package uses only the Python standard library. It does not import Streamlit, NumPy, pandas, PyMC or ArviZ. It can therefore validate a project before the inference environment is installed.

## 2. Existing v0.3 behaviour that must remain unchanged

The v0.3 application is a compact, single-level mass-flow prototype. Its current `model.py` and `app.py` have these constraints:

- Process IDs are non-negative integers; the GUI limits a system to 20 processes.
- A flow is identified by its ordered `(source, target)` pair. Only one flow per ordered pair is accepted.
- Self-loops are rejected by the v0.3 validator.
- A process can have one stock-change variable, selected by a Boolean `stock` field.
- Prior and observation parameters are stored directly on each stock or flow dictionary.
- Mass balance is selected per process and uses `stock change + outflow - inflow = 0`.
- The current sampler uses Normal stock priors, lower-truncated Normal flow priors, Normal stock and balance likelihoods, and lower-truncated Normal flow likelihoods.
- `.bamfa` schema version 1 stores the v0.3 `model.json` structure and result arrays.

D04 does not edit `app.py`, `model.py`, `project_io.py`, the v0.3 `.bamfa` format, or the running interface. Schema v2 is an independent model-description layer. It is deliberately more general than v0.3 so later work can represent parent/child structures, overlapping groups, multiple flow variables, ratios, fixed quantities, derived quantities, and BaMEFA extensions without forcing those concepts into the current prototype.

## 3. Core entities

| Entity | Responsibility |
|---|---|
| `Project` | Project metadata, model kind, accounting period, units, all model entities and provenance |
| `Process` | One atomic physical process; stable ID independent of source numbering |
| `ProcessGroup` | A named set of atomic processes; groups may overlap |
| `Variable` | A mass or energy flow or stock change, with endpoints, support and status |
| `SourceRecord` | Exact source file, sheet/row, source hash and imported record reference |
| `LinearExpression` | Constant plus signed coefficients on variables |
| `RatioExpression` | Quotient of two linear expressions; no automatic denominator epsilon |
| `PriorEvidence` | Original prior information before profile-specific resolution |
| `PriorSpecification` | Resolved distribution and numerical parameters for one latent variable |
| `Observation` | Observed, missing or disabled evidence linked to an expression |
| `PhysicalConstraint` | A mass, energy or other physical relation linked to an expression |
| `NoiseSpecification` | Fixed or hierarchical observation/constraint SD and its sharing scope |
| `ModelProfile` | Versioned topology, prior, likelihood and noise rules |
| `ResolvedModelParameters` | Frozen numerical priors and noise specifications used by a compiler |
| `SamplingConfig` | Backend, sampler, seed, chains, tuning and draw settings; separate from model semantics |
| `ResultArtifact` | One posterior, predictive, diagnostic or summary file with a path and SHA-256 |
| `ResultManifest` | Model fingerprint, ordered posterior variable IDs, sampling settings reference and artifact list |

## 4. Important semantics

### 4.1 Identity and topology

Stable IDs are not array positions or original process numbers. A flow has its own ID and directed endpoints. Multiple flows between the same process pair are therefore representable. Self-loops are representable; their inflow and outflow incidence coefficients cancel when summed.

A `ProcessGroup` stores a set of atomic process IDs. Membership in different groups may overlap. A parent number in a source file is provenance only; it is not a globally unique group identifier. A group does not create an independent stock or flow merely by existing.

### 4.2 Variables and states

`quantity_kind` (`mass` or `energy`) is independent of `role` (`flow` or `stock_change`). Support is explicit. Mass flows default to non-negative support; stock changes default to real support. Energy flows are not automatically constrained to be non-negative because enthalpy relative to a reference state may be negative.

`status` is one of:

- `latent`: sampled by inference;
- `fixed`: known numerical value;
- `derived`: computed from an expression;
- `structural_zero`: physically excluded and fixed at exactly zero.

An absent variable is not created. A missing observation is not a zero observation. An observed numeric zero remains an observed datum. A structural zero is a topology/variable status, not an observation.

### 4.3 Expressions

A `LinearExpression` is a signed linear combination of variables. Repeated terms are permitted at the data boundary, but the compiler must sum their coefficients. This is necessary for a self-loop to cancel rather than overwrite a coefficient. Each `LinearTerm` can also retain a `coefficient_unit`. This represents fixed dimensional coefficients such as specific enthalpy in a future BaMEFA relation, for example `E = F × h`, without pretending that mass and energy units are interchangeable.

A `RatioExpression` references two linear expressions. It is evaluated as the actual quotient. An identically zero denominator is invalid. A denominator that may approach zero must be diagnosed; the compiler must not silently add an epsilon or impose a simplex constraint.

### 4.4 Prior and noise parameter units

`PriorSpecification.scale` is always the standard deviation. `source_variance` preserves a variance value from a source file when that distinction matters. A `priorvar` input in the audited Wood implementation is a variance and must be converted to SD only when constructing the resolved PyMC distribution.

`NoiseSpecification` states whether noise is fixed or Inverse-Gamma distributed. In the audited reference implementations, Inverse Gamma is applied to the **standard deviation**. The `random_quantity` field makes this explicit. The scope may be per observation, shared, or per group; this is needed to represent the shared Aluminium mass-balance SD and the fixed Wood balance SD.

### 4.5 ModelProfile versus resolved parameters

A profile describes rules and defaults. It is not itself the final model. `ResolvedModelParameters` stores the final location, SD, distribution, bounds, noise parameters, profile version, compiler version and source hashes. A future compiler must use the resolved snapshot for reproducibility rather than silently re-running a changed profile.

Aggregate prior evidence is retained as evidence. The software must not automatically divide a parent-level prior equally among child variables unless an explicitly documented profile rule specifies that allocation.

`SamplingConfig` stores backend, sampler, seed, chains, tuning and draws independently of scientific model rules. `ResultManifest` stores the exact posterior variable order, model fingerprint, sampling configuration reference, and a list of hashed result artifacts. This can represent the v0.3 posterior archive, posterior summary, predictive checks, diagnostics and mass-balance residuals without hard-coding one archive layout.

### 4.6 Units

Every variable, expression, observation and constraint has an explicit unit label. A linear term may specify the unit of its coefficient, which is needed for relations such as specific enthalpy. D04 validates labels and reports obvious mismatches; it does not yet implement a dimensional-analysis engine or automatic conversions. Model units, source units and display units must remain distinct. A conversion must be applied exactly once, and SDs scale linearly while variances scale quadratically.

## 5. Audited reference profiles

The following profiles are implemented as versioned configuration objects, not as claims of full case reproduction:

- `aluminium-wang-archive`: prior location rounding, observation-seeded priors, explicit prior precedence, zero-flow location and variance of 0.01, 40-times explicit prior variance rule, 0.1 relative observation SD with 0.1 minimum, ratio SD floor 0.01, and shared hierarchical balance SD based on 0.05. Ratio likelihood defaults off, matching the original run notebook.
- `aluminium-elementtracker-archive`: same prior and likelihood rules, but ratio likelihood defaults on in the supplied ElementTracker run notebook.
- `wood-elementtracker-archive`: zero default stock location, default flow location from eligible child-flow prior quantities with fallback 1.0, 100-times default variance, 42-times explicit variance (also for missing quantities in explicit prior rows), zero-flow adjustment 0.001, `priorvar` as a variance override, and no observation-seeded prior. Observation and ratio SDs use hierarchical Inverse Gamma options; balance SD remains fixed at 0.5.
- `wood-archived-prior`: an archived prior-only comparison. Only its prior rule is reconstructed; inherited likelihood and noise settings are placeholders. Its publication commit is not verified and it must not be labelled a certified published profile.
- `native-bamfa`: no case-specific prior or noise assumptions are silently imposed.

The Construction profile is intentionally not registered as certified. Its full run notebook, ratio source and prior allocation still require verification.

## 6. Aluminium and Wood structural regression fixtures

`tests/fixtures/aluminium_structure.json` and `tests/fixtures/wood_structure.json` were generated from the D01-D02 audit outputs. They retain process IDs/names, group membership, active and structural-zero variable topology, aggregate expression membership, ratio expression terms, and mass-balance terms. They also retain source hashes and expected dimensions.

The fixtures intentionally do not redistribute the raw observation and prior quantities. These tests establish that Schema v2 can represent the audited structures; they do not claim that the new compiler reproduces the reference design matrices, prior vectors, likelihood log densities, or posterior distributions. Those are later D05-D07 gates.

## 7. Validation API

```python
from core.profiles import get_profile
from core.schema import project_from_dict
from core.validation import validate_project, validate_for_inference

project = project_from_dict(payload)
report = validate_project(project, profile=get_profile(project.profile_id))

if not report.is_valid:
    print(report.format())

# Strict gate before a future compiler/sampler:
strict_report = validate_for_inference(project)
```

Draft validation distinguishes errors from warnings. Missing priors and unresolved noise can remain warnings in an editable draft. `validate_for_inference` promotes unresolved requirements to errors. The report uses stable issue codes, paths, messages and recommendations so the future GUI can present concise, actionable feedback instead of a Python traceback.

## 8. Tests

Run the dependency-free D04 test suite from the repository root:

```bash
python -m unittest discover -s tests -v
```

The suite covers schema round-tripping, zero versus missing observations, support and unit semantics, derived-variable cycle detection, ratio evaluation, zero-denominator rejection, self-loop cancellation, shared hierarchical noise, sampling/result manifest consistency, reference-profile rules, and Aluminium/Wood structure invariants. The current suite contains 32 tests.

## 9. Deliberate non-goals for D04

- No changes to v0.3 `app.py`, `model.py`, `project_io.py` or current `.bamfa` files.
- No v0.3-to-v2 migration yet.
- No production preprocessing or PyMC compiler yet.
- No claim of exact likelihood or posterior equivalence yet.
- No Construction reference profile certification yet.
- No energy inference or BaMEFA GUI yet; only the data model reserves quantity kind and support semantics for a separate future BaMEFA compiler.

## 10. Next release gates

1. Review the D04 API and the complete validation report with Aluminium and Wood fixtures.
2. Add importer adapters that translate the original TXT/Excel records into these objects without losing source rows or legacy IDs.
3. Implement the independent matrix compiler and compare all reference arrays and resolved priors.
4. Compare likelihood log densities at matched parameter points, including truncated-normal normalisation and shared noise scope.
5. Run matched posterior comparisons with Monte Carlo diagnostics.
6. Only then integrate the new core with the GUI and versioned project-file migration.

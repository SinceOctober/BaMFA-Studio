# D05A — Reference import and numerical compilation

**Status:** Development branch milestone, based on D04 commit `43c59ed`. This is a mass-only reference importer and a backend-neutral affine/ratio compiler. It does not replace v0.3's app, sampler, project archive, requirements or existing CI workflow.

## 1. Use the two layers independently

- `core/legacy_import.py`: reads the five original Aluminium TXT tables or five Global Wood input worksheets. Generates a Schema v2 `Project` with source records, groups, active and structural-zero variables, observations, expressions, prior evidence, resolved priors and resolved noise specifications.
- `core/compiler.py`: validates the resolved `Project`, then compiles ordered latent variables, affine rows and actual quotient rows. Fixed variables contribute to the constant offset. Structural zeros do not enter the latent vector. Disabled ratios may be included for reference comparison, but are never included in `enabled_rows`.
- `core/reference_check.py`: compares the compiled plan with the existing D01/D02 local audit arrays and likelihood parameter CSVs. No original research data are redistributed in this patch.

The dependency-free compiler can be used without Streamlit, PyMC or NumPy. Wood's Excel adapter optionally uses `openpyxl==3.1.5`. The verification command uses NumPy already required by v0.3. No package versions in the original `requirements.txt` are changed.

```python
from core.legacy_import import import_aluminium, import_wood
from core.compiler import compile_model

project = import_aluminium('path/to/aluminiummodel/data', model_unit='legacy_model_unit')
plan = compile_model(project)
```

The `legacy_model_unit` label is for **numerical audit only**. Users must establish the correct physical computational unit and display conversion before research use. No units are automatically converted. The Wood importer accepts the Global 2021 workbook, not arbitrary regions/years. It reads cached values, never runs VBA or recalculates formulas, and refuses input formulas without a cache. It cannot verify that cached values are up to date.

## 2. Reference-specific decisions

| Rule | Aluminium | Global Wood (ElementTracker snapshot) |
|---|---|---|
| Input format | Five comma-separated TXT tables | Five Excel input worksheets |
| Default ratio likelihood | Off | On |
| Default noise mode in supplied run notebook | Fixed SD | Fixed SD |
| Alternative mode | Inverse Gamma observation SD and one shared balance SD | Inverse Gamma observation SD, fixed balance SD |
| Default balance SD | 0.05 | 0.5 |
| Legacy structural zero | Expand zero records to all indicated child indices | Same |
| Ratio topology | Candidate expansion, even if ratio likelihood is disabled | Same |
| Prior rules | Rounded location, observation-seeded then explicit priors | Eligible flow prior mean, zero default stock location, child prior rows only |

`reference_noise_mode` records the notebook default separately from the alternative hierarchical rules. The reference topology metadata now states `legacy_expand_candidates`. These correct D04's descriptive profile assumptions before public release; native topology is unchanged. The reference importer marks observations with zero quantity disabled and stores the corresponding structural-zero variables. A parent stock total of zero is **not** generally sufficient to conclude every signed stock change is zero; this rule is for legacy compatibility only.

The reference import supports the audited formats, including Wood `priorvar` as variance. Unsupported individual `prior_sd` and `ratio_sd` fields are rejected instead of ignored. Prior evidence on absent variables or aggregate quantities is retained without creating an independent latent variable. The importer does not automatically allocate aggregate priors. Conflicting legacy group numbers are retained as row provenance; group identity uses label and member set, not the original number. Stable IDs are deterministic for a given imported snapshot, not guaranteed unchanged across reordered or edited source files.

The compiler does not silently add an epsilon to ratio denominators, does not enable disabled ratios, and does not silently convert energy or dimensional coefficients. It rejects BaMEFA and derived-variable compilation at this milestone. General model editing, multiple-material balance semantics, a sparse production backend and PyMC graph construction remain separate tasks. Current row arrays are dense tuples over only the active latent columns.

## 3. Testing

```bash
python -m pip install -r requirements-import.txt
python -m unittest discover -s tests -v
python -m py_compile core/*.py tests/*.py
```

42 tests passed in the development environment (Python 3.13.5). With no third-party libraries, the 41 non-Excel tests passed and the one Excel test was skipped. The existing CI still runs its dependency-free test step and the v0.3 smoke/UI workflow. Install the optional dependency and rerun the suite locally to exercise the Excel test; CI integration of this optional test is deferred.

Optional local reference replay, after extracting the original Aluminium ZIP and the previously delivered D01/D02 audit ZIP **outside the public repository**:

```bash
python -m core.reference_check \
  --aluminium-dir /path/to/BayesianMFAcode-main/aluminiummodel/data \
  --wood-workbook '/path/to/input-global(6).xlsx' \
  --audit-dir /path/to/BaMFA-v0.4-D01-D02-audit \
  --aluminium-unit legacy_model_unit --wood-unit legacy_model_unit
```

The CLI checks the active indices, design matrix, observations, ratio matrices and values, prior location/variance, and stock/flow/balance row indices. It then compares fixed and hierarchical noise parameters and likelihood families with ratios enabled for both references. It does not calculate or compare log probability or posterior samples.

### Actual validation results against D01/D02 audit files

| Output | Aluminium | Wood |
|---|---:|---:|
| Latent variables | 179 | 223 |
| Structural zero indices | 86 | 178 |
| Source row references matched | 416/416 | 773/773 |
| Design matrix | 102 × 179 | 188 × 223 |
| Ratio matrices | 92 × 179 | 115 × 223 |
| Enabled rows in default reference | 102 | 303 |
| Fixed noise and likelihood family comparison (ratio enabled) | 194/194 | 303/303 |
| Hierarchical comparison (ratio enabled) | 194/194 | 303/303 |

Seven numerical arrays plus active indices and three row-index vectors were checked by the CLI (11 arrays per case). All except prior variance are exactly equal. Variance matches within `rtol=atol=1e-14`; the stored SD is the square root of the preserved variance. Source row and structural-zero sets were additionally compared in development. JSON round trips passed for both cases in both noise modes.

### Remaining gates

- Repeat in the repository's Python 3.11 environment; no new PyMC sampling or UI tests were run here.
- Construct an independent PyMC model from `CompiledModel`; check likelihood log probability including the truncated Normal normalisation term and shared SDs, then compare MCMC results.
- Verify Wood publication commit and Construction notebook/ratio/prior allocation before certifying published reference profiles.
- Add native project builders, import previews with accessible actionable errors, and Schema v1 migration before replacing the UI. Preserve future BaMEFA-specific compilation separately.

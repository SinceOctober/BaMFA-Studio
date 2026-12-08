# Construction Aggregates importer — England 2019

## Scope

The `core.construction_import.import_construction()` function imports the
England 2019 Construction Aggregates case into Schema v2. It reads the five
input tables used by the original `runaggregatemodel.ipynb` and can retain the
13-row `Aggregate_Other_Flow_Simple_V8.txt` file as auxiliary provenance.
The main inference notebook does not read that auxiliary table; it does not
create model variables, observations, ratio expressions or constraints.

The importer does not run PyMC or MCMC.

## Usage

```python
from core.construction_import import import_construction
from core.compiler import compile_model

project = import_construction(
    "path/to/aggregates_BaMFA_England_2019-main",
    model_unit="kt",
    scale=1.0,
    noise_mode="fixed",
    ratios_enabled=True,
)
compiled = compile_model(project)
```

`model_unit` is required. The importer labels quantities but does not perform
unit conversion. The published notebook uses `scale=1.0`; choose a different
scale only when the supplied computational unit is intentionally changed.

## Source-to-Schema mapping

- 49 atomic child processes are represented as `P000`–`P048`.
- 35 named process groups are retained. The 33 parent stock groups are joined
  by two additional flow-source labels in the prior tables (`Lanfill` and
  `Manfacturing_Waste`). Source labels are preserved exactly. Group membership
  may overlap and is not forced into a tree.
- 358 candidate child stock/flow slots are represented: 165 latent variables
  and 193 explicit structural zeros. The other 2,092 potential positions in
  the 49 × 50 legacy indexing space are not materialised as fake variables.
- 399 stock/flow source rows become observations with distinct `observed`,
  `missing` and `disabled` states. The 81 ratio rows become separate
  `RatioExpression` objects and ratio observations.
- The active model contains 19 non-zero linear observations: 4 direct child
  observations and 15 aggregate flow observations. It also contains 40
  selected mass-balance constraints for child process numbers 2–41.
- The source tables contribute 658 `SourceRecord` objects when the auxiliary
  file is present.

## Prior construction: active notebook path

The main notebook imports `definepriors` from `prior.py`, but the call to that
function is commented out. The importer therefore reproduces the active inline
prior construction in the notebook, not the unused helper implementation.

At `scale=1.0`, the active notebook:

1. Initialises all 2,450 potential slots with location 1,000 and variance
   10,000,000.
2. Allocates parent stock priors equally to child stocks, with a location floor
   of 100 and variance equal to 10 times the squared allocated location.
3. Allocates child-to-parent and parent-to-child flow priors equally over the
   corresponding child arcs, with the same location floor of 100 and variance
   multiplier 10.
4. Allocates parent-to-parent flow priors over the Cartesian product of source
   and destination members, with a zero location floor and variance multiplier
   10.
5. Applies child stock priors last, replacing earlier allocations; variance is
   4 times the squared child prior location.
6. Applies child flow priors last. A zero child flow prior receives location
   0.1 and variance 0.01; a non-zero child flow prior receives variance equal
   to 4 times the squared location.

The Schema stores prior scale as a standard deviation and preserves the
notebook variance in `source_variance`. The variance-to-SD conversion is made
once, using the square root.

Parent prior evidence is retained as an aggregate expression and records the
child allocations that survived or were overridden by later prior rows.

## Likelihood and noise

The active notebook default is `sigmadeterministic=1` and `useratiodata=1`:

| Row | Likelihood | Fixed SD |
|---|---|---|
| Stock observations | Normal | `max(abs(y)/10, 0.3)` |
| Flow observations | Truncated Normal, lower bound 0 | `max(abs(y)/10, 0.3)` |
| Ratio observations | Normal around the actual quotient | `max(0.3 × ratio, 0.01)` |
| Mass balance | Normal, target 0 | `300/scale` |

The optional `noise_mode="hierarchical"` reproduces the notebook's alternative
branch: observation SDs for stocks, flows and ratios receive independent
InverseGamma distributions with alpha 4 and beta equal to three times the
nominal fixed SD. The mass-balance SD remains fixed at `300/scale`.

Ratio expressions are retained when `ratios_enabled=False`, but their
observations are disabled and do not enter the compiled likelihood.

## Deterministic reference validation

`tests/fixtures/construction_aggregates_2019/reference.json` contains array
hashes generated from the original `preprocessingagg.py` functions and the
active inline prior block in `runaggregatemodel.ipynb`. The regression tests
compare the compiled Schema v2 representation against the reference hashes
for:

- the 59 × 165 compact linear design matrix and 59-element observation vector;
- the 81 × 165 ratio numerator and denominator matrices and 81 ratios;
- all 165 resolved prior locations and variances;
- fixed observation and ratio noise vectors.

This is deterministic structural and pointwise numerical validation. It does
not run a sampler and does not establish posterior convergence.

## Known boundaries

- This profile is restricted to England, 2019. Other years or regions require a
  separate explicit adapter.
- The importer uses the original notebook's `scale` parameter; it does not
  infer or convert physical units.
- The `prior.py` helper is not used as the active reference prior path.
- The auxiliary flow table is provenance only.
- No full-case MCMC reproduction is required for D07 acceptance.

# D09A — Schema v2 workspace preview

Historical implementation record. D09B/D10 supersede preview launch and sampling restrictions; see [native inference](d09b-inference-results.md) and [release checks](d10-release.md).

Base: `25572c1` (user-confirmed D08C integration). This patch is additive: the
current `app.py`, v0.3 project reader, compiler, case profiles and inference
backend are unchanged. `app_v2.py` is a separate preview entrypoint. Do not
replace the stable app or release this preview as v0.4.0 yet.

## Launch

With the repository's Python 3.11 environment activated:

```bash
python -m streamlit run app_v2.py --server.address 127.0.0.1
```

Open the local address printed in the terminal. Stop the preview with Ctrl+C.
No page starts MCMC. The preview is intended for local development; it does not
provide automatic backups, autosave or a public deployment.

## Workspace

- Material system: starts with P0 → P1; add native atomic processes, flows
  (including parallel flows), signed stock changes, fixed/structural-zero
  quantities and overlapping process groups. Directed graph updates on edits.
  Native mass balances are rebuilt after topology edits. Dependencies block
  unsafe removals; source case topology is protected. Display-only process names
  can be edited, but the conservative fingerprint may mark prior runs stale.
- Data & priors: edit Normal/Truncated Normal locations and SDs; manual changes
  preserve raw source records and clear an obsolete source-variance assertion.
  Add native direct/aggregate sum or quotient observations. Edit measured
  values/status and existing fixed or inverse-gamma noise parameters. No epsilon
  is added to a denominator. Changes to resolved observations do not trigger an
  undocumented reallocation of imported priors/noise.
- Project: create/open native v2 or migrate v0.2 JSON / v0.3 `.bamfa`; import
  the exact Aluminium TXT, Wood XLSX/XLSM and Construction TXT formats. Explicit
  computational units are required (not automatic unit conversion). Save by
  preparing and downloading a `.bamfa` archive. Download before replacing or
  closing a project. Existing historical result bytes are preserved.
- Validation: draft validation and deterministic compiler plan, independent of
  Bayesian inference. Missing priors may be saved in a draft, but block inference.
- Results history: list existing run IDs/current/stale status. D09B will add
  explicit inference, result tables, diagnostics and plots.

## Deliberate scope restrictions

Native topology changes are supported; imported case topology and source
provenance are protected. Editing a value or prior can mark a run stale. The
current archive validator requires historical variable/observation IDs to remain
available, so destructive edits that break them are rejected rather than
silently discarding runs. No general expression-coefficient editor, arbitrary
prior-distribution editor, imported topology editing, full group deletion or
unrestricted structural status conversion is provided by this preview. New
native aggregate expressions use unit-coefficient sums of selected variables.
The mass-only compiler is used; BaMEFA remains out of scope. D09B and D10 remain
open. The new UI must be exercised in the pinned Streamlit 1.40.2 environment.

## Acceptance

```bash
python -m py_compile app_v2.py core/editor.py tests/test_editor.py tests/test_editor_ui.py
python -m unittest tests.test_editor tests.test_editor_ui -v
BAMFA_REQUIRE_PYMC=1 python -m unittest discover -s tests -v
python checks.py --ui
```

Expected in the pinned environment: 107 tests discovered, one intentional NUTS
skip, and both new Streamlit AppTests executed. Actual results take precedence.
The development container (Python 3.13.5) executed all ten editor tests and the
three real input adapters successfully. Full suite printed `Ran 101 tests`,
`OK (skipped=4)` (two PyMC class setup skips from the ArviZ API mismatch, two UI
methods skipped because Streamlit is unavailable). `python checks.py` passed.
No MCMC ran. Streamlit install was unavailable in the container; actual UI
execution has not yet been verified. The AppTest coverage is therefore supplied
for local/CI validation, not presented as an already executed browser test.

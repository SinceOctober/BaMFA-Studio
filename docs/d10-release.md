# D10 — Release candidate and acceptance checklist

The stable version target is `0.4.0` (`core/version.py`); the accepted deterministic RC1 baseline is commit `78a507d1297694241a99ed017ece3dc904a7f2bf`. The default `app.py` executes the native workspace; `app_v2.py` remains usable; `legacy_app.py` preserves v0.3. The RC1 commit was pushed and passed Tests #19. Final stable-version tests, actual worker/browser acceptance and source permissions must be recorded before publication. Do not tag a stable release until the relevant gates pass.

## Local acceptance (Python 3.11)

From the repo root on `develop/v0.4`:

```bash
bash run-local.sh test
bash run-local.sh
```

The script uses `.venv/bin/python`. On Darwin it sets `PYTENSOR_FLAGS=cxx=,base_compiledir=$HOME/.cache/bamfa-pytensor` by default, replacing inherited `PYTENSOR_FLAGS` for this process only. Set `BAMFA_PYTENSOR_NATIVE=1` to retain your own PyTensor configuration. This bypasses the observed SDK/TAPI architecture linking error; it does not repair the system compiler. Linux CI continues using normal PyTensor configuration. No dependency upgrades or system edits are performed. `bash run-local.sh test` disables the opt-in sampler smoke test explicitly.

Check the native default entrypoint, all four text sizes, keyboard navigation, starter project editing and validation, native example opening, legacy example migration, saving and reopening a project, reference-case import (where source files are available), historical result inspection and downloads. Automated UI tests inject synthetic results and deliberately exercise an error path; they do not sample.

For the new inference subprocess execution gate, perform **one explicitly requested small run** if validating actual sampling: use the one-flow starter, 2 chains, 50 tuning iterations, 50 retained draws, target acceptance 0.95. Inspect the resulting archive, reopen it and verify run IDs/chain-draw dimensions. This is an execution smoke check only, not convergence evidence. Do not use Aluminium/Wood/Construction or run any automatic MCMC suite. If this manual run is not performed, record that actual execution of the new UI worker remains unverified; do not claim complete inference acceptance.

## CI / packaging gate

- Clean Python 3.11 install via GitHub Actions using both requirements files; `pip check` passes.
- All deterministic unit/integration tests and both legacy/native UI checks pass. Only the explicitly opt-in NUTS smoke may be skipped in the pinned environment. No MCMC in CI.
- Verify reference import and numerical-regression records from D06/D07; no need to repeat large posterior tasks.
- Verify `git diff --check`, clean working tree, no tracked `__pycache__`, `.pyc`, private data, logs or posterior archives. Only intended public example `.bamfa` files should be tracked. Check fixture redistribution terms and attribution before making the release public. Retain existing licence and author credit.
- Check README, changelog, user guide, version, and default hosted entrypoint. A release tag does not automatically deploy a Streamlit site. Point the hosting service at `app.py` and the intended branch only after acceptance; the public app may still be configured to use main. GitHub Pages is independent.

## Publish after acceptance

1. Commit candidate on `develop/v0.4`; push and confirm the Actions run for that exact commit. An optional prerelease tag is `v0.4.0-rc.1`.
2. After local/manual and CI acceptance, set `core/version.py` to `0.4.0`; change README heading and changelog candidate heading to the stable version and actual release date. Regenerate the native example with the final version (see command below). Commit; run tests again and confirm green CI.
3. Review and merge `develop/v0.4` into `main` using a pull request (do not force-push, delete old tags, or overwrite main's independent edits). Confirm CI on the merge commit. Tag `v0.4.0` on that commit and create the GitHub Release using the changelog and limitations. Keep v0.3 available.
4. Verify the published app is the native entrypoint and the legacy path is still accessible. A release can be tested without keeping a Codespace running.

Re-save the existing model-only native example with the current version (no sampler; preserves project identity and scientific fingerprint):

```bash
.venv/bin/python -c "from pathlib import Path; from core.project_archive import load_project_archive; from core.editor import save_edited_project; p=Path('examples/Starter-v0.4.bamfa'); a=load_project_archive(p.read_bytes()); p.write_bytes(save_edited_project(a.project))"
```

## Known exclusions

Full-case posterior reproduction is retired from the v0.4 release gate. No cloud job queue, real-time tuning percentage, in-app cancel/resume, automatic backups, or general BaMEFA compiler. The interactive worker has a bounded timeout; it is not a long-running research compute service. The macOS linker itself has not been repaired, and C++-disabled inference may be slower. The displayed results never imply convergence automatically.

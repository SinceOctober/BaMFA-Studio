# Online preview and local research

BaMFA Studio can be deployed on Streamlit Community Cloud. The app uses the same scientific model and project format locally and online. Version 0.5.0 retains the existing interactive limits for online and normal local mode: 80 latent quantities, 300 enabled rows, one worker, 1–4 chains, 10–1,000 tuning and retained draws per chain, and a five-minute worker timeout. These are per-run limits, not a guarantee of service-wide capacity. One active job per application process is enforced. The explicit local research launcher has separate ceilings; see [D13A](d13a-local-research.md). Never set BAMFA_EXECUTION_MODE=local-research on public hosting.

## Deployment

1. Verify rights to distribute existing reference fixtures; never include unpublished data or the private BaMEFA manuscript.
2. Run the pinned Python 3.11 test suite and verify CI for the release commit. Use the synthetic aluminium example for one explicit real worker run; inspect diagnostics, save and reopen the project.
3. At https://share.streamlit.io/ connect GitHub, choose the repository `SinceOctober/BaMFA-Studio`, branch `main` and file `app.py`. Select Python 3.11 under Advanced settings. `requirements.txt` contains all app Python dependencies, and `packages.txt` installs Graphviz for image exports.
4. Choose a subdomain if available. Test privately or with a limited audience first. Verify app version, all pages, actual example inference, image/CSV/project downloads, and reopen of results. Inspect hosted logs and test with a second browser session; do not assume simultaneous sampling is safe on free hosting. Do not upload sensitive data to the public demonstration.
5. Share the actual assigned URL after successful validation. A GitHub release alone does not establish deployment. Community Cloud is free, resource constrained and may sleep. Review https://docs.streamlit.io/deploy/streamlit-community-cloud/status and https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app for current limits and administration. It is not a production research compute service.

## Diagrams and files

Material system → Network display & export: select process subset, direction, independent network font, compact/expanded canvas, and flow IDs. Layout is automatic, not manual node placement. Browser scaling may reduce apparent font size. Download DOT directly, or select SVG/PNG and click Prepare network image, then Download. SVG allows zooming without pixelation. PNG is rendered at 144 DPI. Image exports use a bounded explicit Graphviz subprocess; install Graphviz locally (`brew install graphviz` on macOS if missing). Missing Graphviz does not prevent model editing or DOT export. Export is limited to smaller subgraphs and a 15-second timeout. Settings only affect presentation.

Results history: the interval and Sankey charts provide HTML downloads and a Plotly toolbar PNG export. Interval CSV, diagnostics and posterior exports remain available. The Sankey widths represent posterior means, not uncertainty or exact balance. Project → Prepare project download → Download .bamfa preserves all model inputs and saved runs. Use the same Project page to reopen it locally or online. Save before refreshing, replacing a model or closing the session.

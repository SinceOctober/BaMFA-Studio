# Local research inference

The normal launcher (`bash run-local.sh`) and hosted app retain the existing online caps. Use `bash run-local.sh research` on a trusted local machine to enable the expanded policy. Both launchers bind to 127.0.0.1. Do not deploy with `BAMFA_EXECUTION_MODE=local-research` or expose the research process to untrusted users. Environment settings are controlled by the operator, not project files or browser widgets.

| Limit | Online | Local research |
|---|---:|---:|
| Latent quantities | 80 | 512 |
| Enabled rows | 300 | 1,500 |
| Chains | 4 | 4 |
| Workers | 1 | min(chains, CPU count, 4) |
| Tune/draws per chain | 1,000 each | 10,000 each |
| Isolated worker timeout | 300 s | 300–7,200 s (default 1,800) |

The local estimated retained array budget is 64 MiB: `8 * chains * draws * (2*latent + 4*rows + 64)`. It is a conservative planning guard, not a memory reservation or measured peak RSS. Existing archive limits (100 MiB compressed and 150 MiB expanded) remain unchanged; historical runs, diagnostics and rendering require additional memory. Save older projects separately when needed. Larger imported cases may pass size validation but are not guaranteed to sample or converge. Start with two chains, one worker and small exploratory settings; use parallel workers only after a real smoke test. Progress aggregates completed iterations by chain; ETA is an estimate. The subprocess group is killed on timeout on POSIX. One non-blocking lock per application process rejects overlapping jobs across sessions (not a distributed lock across servers). No automatic retry, queue, background sampling or unbounded mode.

Release acceptance: pinned Python 3.11 regression, one explicit small two-chain/two-worker local run (verify progress and reopen), normal bounded mode rejects expanded settings, deterministic reference case checks. No full published-case MCMC required.

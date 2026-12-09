"""CSV exports derived from a posterior result bundle."""

from __future__ import annotations

from pathlib import Path
from collections.abc import Iterable

import pandas as pd

from .diagnostics import diagnostic_summary
from .predictive import posterior_predictive_checks
from .summary import posterior_summary


def export_result_tables(
    idata: az.InferenceData,
    output_dir: str | Path,
    *,
    hdi_prob: float = 0.95,
    mass_balance_variables: Iterable[str] = (),
    max_treedepth: int | None = None,
) -> dict[str, Path]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    summary_path = output_dir / "posterior-summary.csv"
    posterior_summary(idata, hdi_prob=hdi_prob).to_csv(summary_path, index=False)
    paths["posterior_summary"] = summary_path

    diagnostics, metrics = diagnostic_summary(idata, max_treedepth=max_treedepth)
    diagnostics_path = output_dir / "diagnostics.csv"
    diagnostics.to_csv(diagnostics_path, index=False)
    paths["diagnostics"] = diagnostics_path

    predictive = posterior_predictive_checks(idata)
    predictive_path = output_dir / "predictive-checks.csv"
    predictive.to_csv(predictive_path, index=False)
    paths["predictive_checks"] = predictive_path

    requested = set(mass_balance_variables)
    if requested:
        unknown = requested.difference(set(predictive.get("variable", [])))
        if unknown:
            raise ValueError(f"Mass-balance variables not found in predictive checks: {sorted(unknown)}")
        balance = predictive[predictive["variable"].isin(requested)].copy()
    else:
        balance = pd.DataFrame(columns=predictive.columns)
    balance_path = output_dir / "mass-balance-residuals.csv"
    balance.to_csv(balance_path, index=False)
    paths["mass_balance_residuals"] = balance_path

    metrics_path = output_dir / "diagnostic-metrics.json"
    import json
    metrics_path.write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    paths["diagnostic_metrics"] = metrics_path
    return paths

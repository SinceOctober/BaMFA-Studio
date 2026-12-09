"""Posterior diagnostics extracted from ArviZ and sample statistics."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ._compat import arviz_summary, group_dataset, group_names


def _bfmi_by_chain(energy: np.ndarray) -> list[float | None]:
    values = np.asarray(energy, dtype=float)
    if values.ndim < 2:
        return []
    values = values.reshape(values.shape[0], -1)
    output: list[float | None] = []
    for chain in values:
        if chain.size < 2:
            output.append(None)
            continue
        variance = float(np.var(chain, ddof=1))
        if not np.isfinite(variance) or variance <= 0:
            output.append(None)
            continue
        value = float(np.mean(np.diff(chain) ** 2) / variance)
        output.append(value if np.isfinite(value) else None)
    return output


def diagnostic_summary(idata, *, max_treedepth: int | None = None) -> tuple[pd.DataFrame, dict[str, object]]:
    if "posterior" not in group_names(idata):
        raise ValueError("InferenceData has no posterior group")
    summary = arviz_summary(idata, interval_probability=0.95)
    keep = [column for column in ("mcse_mean", "mcse_sd", "ess_bulk", "ess_tail", "r_hat") if column in summary]
    table = summary[keep].copy()
    table.index.name = "variable"
    table = table.reset_index()

    divergence_count: int | None = None
    tree_depth_hit_count: int | None = None
    bfmi: list[float | None] = []
    if "sample_stats" in group_names(idata):
        sample_stats = group_dataset(idata, "sample_stats")
        if "diverging" in sample_stats:
            divergence_count = int(np.count_nonzero(np.asarray(sample_stats["diverging"].values)))
        if max_treedepth is not None and type(max_treedepth) is int and max_treedepth > 0 and "tree_depth" in sample_stats:
            tree_depth_hit_count = int(np.count_nonzero(np.asarray(sample_stats["tree_depth"].values) >= max_treedepth))
        if "energy" in sample_stats:
            bfmi = _bfmi_by_chain(np.asarray(sample_stats["energy"].values))

    def finite_extreme(name, method):
        if name not in summary or not summary[name].notna().any(): return None
        result = float(getattr(summary[name], method)())
        return result if np.isfinite(result) else None

    metrics: dict[str, object] = {
        "divergence_count": divergence_count,
        "tree_depth_hit_count": tree_depth_hit_count,
        "max_treedepth": max_treedepth,
        "bfmi_by_chain": bfmi,
        "min_bfmi": min((value for value in bfmi if value is not None), default=None),
        "max_r_hat": finite_extreme("r_hat", "max"),
        "min_ess_bulk": finite_extreme("ess_bulk", "min"),
        "min_ess_tail": finite_extreme("ess_tail", "min"),
    }
    return table, metrics

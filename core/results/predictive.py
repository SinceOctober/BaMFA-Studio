"""Observation-level posterior predictive interval checks."""

from __future__ import annotations

import arviz as az
import numpy as np
import pandas as pd

from ._compat import group_dataset, group_names

_COLUMNS = [
    "variable", "observation_index", "observed", "predictive_mean",
    "predictive_median", "predictive_2.5%", "predictive_97.5%", "covered_95",
]


def posterior_predictive_checks(idata: az.InferenceData) -> pd.DataFrame:
    groups = set(group_names(idata))
    if "observed_data" not in groups or "posterior_predictive" not in groups:
        return pd.DataFrame(columns=_COLUMNS)

    observed_dataset = group_dataset(idata, "observed_data")
    predictive_dataset = group_dataset(idata, "posterior_predictive")
    rows: list[dict[str, object]] = []

    for variable_name in observed_dataset.data_vars:
        if variable_name not in predictive_dataset:
            continue
        observed = np.asarray(observed_dataset[variable_name].values, dtype=float).reshape(-1)
        predictive_array = predictive_dataset[variable_name]
        sample_dims = [dim for dim in ("chain", "draw") if dim in predictive_array.dims]
        if not sample_dims:
            raise ValueError(f"Posterior predictive variable {variable_name} has no chain/draw dimensions")
        remaining_dims = [dim for dim in predictive_array.dims if dim not in sample_dims]
        ordered = predictive_array.transpose(*sample_dims, *remaining_dims)
        samples = np.asarray(ordered.values, dtype=float).reshape(-1, observed.size)
        if samples.shape[1] != observed.size:
            raise ValueError(
                f"Observed/predictive shape mismatch for {variable_name}: "
                f"{observed.size} observations vs {samples.shape[1]} predictive values"
            )
        lower, median, upper = np.quantile(samples, [0.025, 0.5, 0.975], axis=0)
        means = samples.mean(axis=0)
        for index, value in enumerate(observed):
            rows.append({
                "variable": variable_name,
                "observation_index": index,
                "observed": float(value),
                "predictive_mean": float(means[index]),
                "predictive_median": float(median[index]),
                "predictive_2.5%": float(lower[index]),
                "predictive_97.5%": float(upper[index]),
                "covered_95": bool(lower[index] <= value <= upper[index]),
            })
    return pd.DataFrame(rows, columns=_COLUMNS)

"""Posterior summary tables."""

from __future__ import annotations

import arviz as az
import pandas as pd

from ._compat import arviz_summary, group_names


def posterior_summary(idata: az.InferenceData, *, hdi_prob: float = 0.95) -> pd.DataFrame:
    if "posterior" not in group_names(idata):
        raise ValueError("InferenceData has no posterior group")
    if not 0.0 < hdi_prob < 1.0:
        raise ValueError("hdi_prob must be between 0 and 1")
    result = arviz_summary(idata, interval_probability=hdi_prob)
    result.index.name = "variable"
    return result.reset_index()

"""Compatibility helpers for ArviZ InferenceData and newer xarray DataTree APIs."""

from __future__ import annotations

from typing import Any

import xarray as xr


def group_names(idata: Any) -> list[str]:
    groups = getattr(idata, "groups", None)
    if callable(groups):
        return list(groups())
    children = getattr(idata, "children", None)
    if children is not None:
        return list(children.keys())
    if groups is not None:
        return [str(name).strip("/") for name in groups if str(name).strip("/")]
    raise TypeError("Expected an ArviZ InferenceData or xarray DataTree object")


def group_dataset(idata: Any, name: str) -> xr.Dataset:
    try:
        group = getattr(idata, name)
    except AttributeError:
        group = idata[name]
    if isinstance(group, xr.Dataset):
        return group
    if hasattr(group, "to_dataset"):
        return group.to_dataset()
    raise TypeError(f"Group {name!r} is not an xarray Dataset")


def build_inference_data(datasets: dict[str, xr.Dataset]):
    """Build the version-appropriate ArviZ container."""
    import arviz as az

    try:
        return az.InferenceData(**datasets)
    except TypeError:
        return xr.DataTree.from_dict({f"/{name}": dataset for name, dataset in datasets.items()})


def arviz_summary(idata: Any, *, interval_probability: float = 0.95):
    """Call the ArviZ summary API across legacy and newer releases."""
    import arviz as az

    try:
        return az.summary(idata, hdi_prob=interval_probability, round_to=None)
    except TypeError as exc:
        if "hdi_prob" not in str(exc):
            raise
        return az.summary(idata, ci_prob=interval_probability, round_to=None)

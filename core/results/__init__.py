"""Portable result storage and reporting for BaMFA Studio.

D08A deliberately operates on ArviZ InferenceData and does not modify the
PyMC model compiler or Streamlit interface. Integration is a separate step.
"""

from .store import load_result_bundle, save_result_bundle
from .summary import posterior_summary
from .diagnostics import diagnostic_summary
from .predictive import posterior_predictive_checks
from .export import export_result_tables
from .integration import attach_result_bundle

__all__ = [
    "save_result_bundle",
    "load_result_bundle",
    "posterior_summary",
    "diagnostic_summary",
    "posterior_predictive_checks",
    "export_result_tables",
    "attach_result_bundle",
]

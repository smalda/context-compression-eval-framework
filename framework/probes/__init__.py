"""Diagnostic probes that run on top of the core abstractions."""

from .contamination import contamination_probe, ContaminationReport

__all__ = ["contamination_probe", "ContaminationReport"]

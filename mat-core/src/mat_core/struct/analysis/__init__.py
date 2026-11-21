"""Percolation, spatial capacity, and framework integrity checks."""

from mat_core.struct.analysis.framework_check import (
    LayeredFrameworkReference,
    check_structure,
    compact_structure_check,
)
from mat_core.struct.analysis.percolation import analyze_percolation
from mat_core.struct.analysis.spatial_capacity import estimate_spatial_capacity

__all__ = [
    "LayeredFrameworkReference",
    "analyze_percolation",
    "check_structure",
    "compact_structure_check",
    "estimate_spatial_capacity",
]

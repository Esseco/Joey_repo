"""Phase diagram hull energy, Ehull calculation, phase IoU metrics, and plotting."""

from mat_core.struct.phasediagram.ehull import (
    compute_ehull_by_composition,
    compute_ehull_by_tm,
    correct_mp2020_energy,
)
from mat_core.struct.phasediagram.metrics import (
    calculate_hull_error,
    calculate_phase_iou_error,
)
from mat_core.struct.phasediagram.plotting import plot_phase_diagram

__all__ = [
    "calculate_hull_error",
    "calculate_phase_iou_error",
    "compute_ehull_by_composition",
    "compute_ehull_by_tm",
    "correct_mp2020_energy",
    "plot_phase_diagram",
]

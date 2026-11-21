"""Legacy Na-Fe-Mn directory magnetic-moment and convergence heuristics."""

from __future__ import annotations

from pathlib import Path

from monty.io import zopen
from monty.os.path import zpath
from pymatgen.core import Structure

from mat_core.vasp.inputs.generation import get_INCAR_NUPDOWN as _estimate_nupdown
from mat_core.vasp.results.magnetism import read_magnetic_moments_outcar


def get_dir_nupdown(init_dir: str | Path) -> float:
    """Estimate rounded NUPDOWN from ``POSCAR`` in ``init_dir``."""
    structure = Structure.from_file(zpath(Path(init_dir) / "POSCAR"))
    return round(_estimate_nupdown(structure), 1)


def check_magnetic_moments(init_dir: str | Path) -> tuple[int, float]:
    """Return ``(is_ground_state, suggested_total_magmom)`` for Na-Fe-Mn OUTCAR."""
    result = read_magnetic_moments_outcar(init_dir)
    if result == 0:
        raise ValueError("Missing or incomplete OUTCAR magnetization")
    elements, magnetic_moments, total_magnetic_moment = result
    comput_nupdown = get_dir_nupdown(init_dir)
    moments = magnetic_moments[-1]
    flag = 1
    if abs(total_magnetic_moment - comput_nupdown) < 10:
        for element, mag in zip(elements, moments):
            abmag = abs(mag)
            if element == "Fe" and not (3.5 <= abmag <= 4.5):
                total_magnetic_moment += 4.3 - mag
                flag = 0
            elif element == "Mn" and not (3 <= abmag <= 4):
                total_magnetic_moment += 3.9 - mag
                flag = 0
    else:
        for element, mag in zip(elements, moments):
            if element == "Fe" and not (3.5 <= mag <= 4.5):
                total_magnetic_moment = comput_nupdown
                flag = 0
                break
            if element == "Mn" and not (3 <= mag <= 4):
                total_magnetic_moment = comput_nupdown
                flag = 0
                break
    return flag, round(total_magnetic_moment, 1)


def detect_converge(init_dir: str | Path) -> tuple[int, int, int]:
    """Legacy log heuristic: ``(finished, ionic_accuracy_seen, charge_density_warning)``."""
    with zopen(zpath(Path(init_dir) / "out"), "rt", encoding="utf-8") as handle:
        content = handle.read()
    runs = content.count("running on")
    finished = runs > 0 and content.count("Terminated at") == runs
    return (
        int(finished),
        int(" reached required accuracy" in content),
        int(content.count("the old and the new charge density differ") > 10),
    )

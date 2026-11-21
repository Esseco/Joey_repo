"""Convex-hull energy (Ehull) and MP2020 energy correction utilities."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from pymatgen.core import Structure
from pymatgen.entries.compatibility import MaterialsProject2020Compatibility
from pymatgen.entries.computed_entries import ComputedStructureEntry

DEFAULT_HUBBARDS: dict[str, float] = {
    "Na": 0.0,
    "Mn": 3.9,
    "Fe": 5.3,
    "Co": 3.32,
    "Ni": 6.2,
    "O": 0.0,
}

_MP2020_COMPAT = MaterialsProject2020Compatibility(check_potcar=False)


def correct_mp2020_energy(
    structure: Structure,
    vasp_energy: float,
    hubbards: dict[str, float] | None = None,
    run_type: str = "GGA+U",
) -> float:
    """Apply MP2020 compatibility correction and return energy per atom (eV/atom)."""
    params = {"hubbards": hubbards or DEFAULT_HUBBARDS, "run_type": run_type}
    cse = ComputedStructureEntry(structure, energy=vasp_energy, parameters=params)
    _MP2020_COMPAT.process_entries(cse)
    return float(cse.energy) / structure.num_sites


def _lower_convex_hull_2d(points: list[tuple[float, float]]) -> np.ndarray:
    """Compute the lower convex hull of sorted 2D (x, y) points."""
    hull: list[tuple[float, float]] = []
    for pt in sorted(points):
        while len(hull) >= 2:
            o, a = hull[-2], hull[-1]
            if (a[0] - o[0]) * (pt[1] - o[1]) - (a[1] - o[1]) * (pt[0] - o[0]) <= 0:
                hull.pop()
            else:
                break
        hull.append(pt)
    return np.asarray(hull, dtype=float)


def compute_ehull_by_tm(
    data_dict: dict[str, list[Any]],
    ref_energy: bool = False,
) -> dict[str, list[Any]]:
    """Compute 2D convex hull Ehull (eV/atom) grouped by ``TM_group`` along ``Na_con``."""
    df = pd.DataFrame(
        {
            "TM_group": data_dict["TM_group"],
            "Na_con": data_dict["Na_con"],
            "unit_num": data_dict["unit_num"],
            "energies": data_dict["energies"],
        }
    )

    all_ehull = np.zeros(len(df), dtype=float)
    all_ref = np.zeros(len(df), dtype=float) if ref_energy else None

    for _, group in df.groupby("TM_group"):
        idx = group.index
        x = group["Na_con"].to_numpy(dtype=float)
        unit_num = group["unit_num"].to_numpy(dtype=float)
        e_fu = group["energies"].to_numpy(dtype=float) * unit_num

        x_min, x_max = x.min(), x.max()
        if np.isclose(x_min, x_max):
            e_base = e_fu.min()
            e_form = e_fu - e_base
            e_ref_line = np.full_like(e_form, e_base)
        else:
            e_min = e_fu[np.isclose(x, x_min)].min()
            e_max = e_fu[np.isclose(x, x_max)].min()
            e_ref_line = e_min + (e_max - e_min) * (x - x_min) / (x_max - x_min)
            e_form = e_fu - e_ref_line

        unique_x = np.unique(x)
        pts = [(float(xi), float(e_form[np.isclose(x, xi)].min())) for xi in unique_x]
        hull_pts = _lower_convex_hull_2d(pts)
        e_hull_interp = (
            np.interp(x, hull_pts[:, 0], hull_pts[:, 1])
            if len(hull_pts) > 1
            else np.full_like(x, hull_pts[0, 1])
        )

        all_ehull[idx] = np.maximum(e_form - e_hull_interp, 0.0) / unit_num
        if all_ref is not None:
            all_ref[idx] = (e_ref_line + e_hull_interp) / unit_num

    res = dict(data_dict)
    res["ehull"] = all_ehull.tolist()
    if all_ref is not None:
        res["ref_energies"] = all_ref.tolist()
    return res


def compute_ehull_by_composition(
    data_dict: dict[str, list[Any]],
    ref_energy: bool = False,
) -> dict[str, list[Any]]:
    """Compute Ehull (eV/atom) relative to the minimum energy within each ``Com_group``."""
    df = pd.DataFrame(
        {
            "Com_group": data_dict["Com_group"],
            "energies": data_dict["energies"],
        }
    )

    all_ehull = np.zeros(len(df), dtype=float)
    all_ref = np.zeros(len(df), dtype=float) if ref_energy else None

    for _, group in df.groupby("Com_group"):
        idx = group.index
        e_min = float(group["energies"].min())
        all_ehull[idx] = group["energies"].to_numpy(dtype=float) - e_min
        if all_ref is not None:
            all_ref[idx] = e_min

    res = dict(data_dict)
    res["ehull"] = all_ehull.tolist()
    if all_ref is not None:
        res["ref_energies"] = all_ref.tolist()
    return res

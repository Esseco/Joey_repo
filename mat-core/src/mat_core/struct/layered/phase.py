"""Layered oxide O / P / OP phase classification."""

from __future__ import annotations

import numpy as np
from pymatgen.core import Structure


def classify_layered_phase(
    structure: Structure,
    mobile_ion: str = "Na",
    oxygen_symbol: str = "O",
    layer_tol: float = 0.08,
) -> dict[str, object]:
    """Classify a layered oxide structure into ``O``, ``P``, ``OP``, or ``X``.

    Uses local oxygen-triangle phase correlation around each ``mobile_ion`` site:
    prismatic (``P``, correlation > 0.25), octahedral (``O``, correlation < -0.25),
    or ambiguous (``X``).
    """
    indices = [i for i, s in enumerate(structure) if s.specie.symbol == mobile_ion]
    if not indices:
        return {"phase": "X", "phase_with_layers": "X", "layers": 0, "site_types": []}

    a, b = np.asarray(structure.lattice.matrix[:2], dtype=float)
    normal = np.cross(a, b)
    normal /= np.linalg.norm(normal)
    axis = a / np.linalg.norm(a)
    other = np.cross(normal, axis)

    site_types: list[str] = []
    for index in indices:
        site = structure[index]
        neighbors = sorted(
            (n for n in structure.get_neighbors(site, 4.0) if n.specie.symbol == oxygen_symbol),
            key=lambda n: n.nn_distance,
        )[:6]
        top, bottom = [], []
        for neighbor in neighbors:
            vec = np.asarray(neighbor.coords - site.coords, dtype=float)
            (top if float(vec @ normal) > 0 else bottom).append(vec)
        if len(top) != 3 or len(bottom) != 3:
            site_types.append("X")
            continue

        def _order(vectors: list[np.ndarray]) -> complex:
            return complex(np.mean([np.exp(3j * np.arctan2(v @ other, v @ axis)) for v in vectors]))

        t, bot = _order(top), _order(bottom)
        mag = abs(t) * abs(bot)
        corr = float((t * np.conj(bot)).real / mag) if mag > 0.1 else 0.0
        site_types.append("P" if corr > 0.25 else "O" if corr < -0.25 else "X")

    z_vals = sorted(float(structure[i].frac_coords[2]) % 1.0 for i in indices)
    gaps = [z_vals[i + 1] - z_vals[i] for i in range(len(z_vals) - 1)] + [
        z_vals[0] + 1.0 - z_vals[-1]
    ]
    layers = sum(gap > layer_tol for gap in gaps)

    unique_types = set(site_types)
    if unique_types == {"O"}:
        base = "O"
    elif unique_types == {"P"}:
        base = "P"
    elif unique_types == {"O", "P"}:
        base = "OP"
    else:
        base = "X"

    phase_with_layers = f"{base}{layers}" if base != "X" and layers > 0 else base
    return {
        "phase": base,
        "phase_with_layers": phase_with_layers,
        "layers": layers,
        "site_types": site_types,
    }

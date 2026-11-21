"""Smoke tests for surface-kit."""

from __future__ import annotations

from pymatgen.core import Lattice, Structure

import mat_core.struct.surface


def test_surface_exports_and_symmetry() -> None:
    s = Structure(
        Lattice.orthorhombic(3.0, 3.0, 12.0),
        ["Na", "Mn", "O", "O"],
        [[0.0, 0.0, 0.1], [0.5, 0.5, 0.5], [0.5, 0.5, 0.35], [0.0, 0.0, 0.65]],
    )
    res = mat_core.struct.surface.get_symmetry_atom(s, [0])
    assert "init_list" in res and "sym_list" in res
    assert callable(mat_core.struct.surface.SurfaceFixer)
    assert callable(mat_core.struct.surface.LOSlabProcessor)

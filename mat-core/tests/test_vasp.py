"""Smoke and unit tests for vasp-kit."""

from __future__ import annotations

from pymatgen.core import Lattice, Structure

import mat_core.vasp
import mat_core.vasp.inputs
import mat_core.vasp.results
import mat_core.vasp.static_workflow
import mat_core.vasp.structures
import mat_core.vasp.workflows


def test_nupdown_and_dedup_reuse() -> None:
    s = Structure(
        Lattice.cubic(4.2),
        ["Na", "Fe", "Mn", "O", "O"],
        [[0.0, 0.0, 0.0], [0.5, 0.5, 0.5], [0.5, 0.0, 0.0], [0.5, 0.5, 0.0], [0.0, 0.5, 0.5]],
    )
    nup = mat_core.vasp.get_INCAR_NUPDOWN(s)
    assert nup > 0
    assert len(mat_core.vasp.deduplicate([s, s.copy()])) == 1


def test_check_layer_equal() -> None:
    s = Structure(
        Lattice.orthorhombic(3.0, 3.0, 12.0),
        ["Na", "Na", "Na", "O"],
        [[0.0, 0.0, 0.1], [0.0, 0.0, 0.4], [0.0, 0.0, 0.7], [0.5, 0.5, 0.25]],
    )
    assert mat_core.vasp.check_layer_equal(s, element="Na", target_layers=3, EL_Equal=True)

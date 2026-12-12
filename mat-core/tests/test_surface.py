"""Smoke tests for surface-kit."""

from __future__ import annotations

import pytest
from pymatgen.analysis.ewald import EwaldSummation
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


def test_rank_surface_changes() -> None:
    slab = Structure(
        Lattice.orthorhombic(6, 6, 20),
        ["O", "O", "Co", "Xe", "O", "Mn", "O", "O"],
        [[0, 0, .75], [.5, .5, .75], [.25, .25, .65], [.5, 0, .5],
         [.25, 0, .45], [.25, .25, .35], [0, 0, .25], [.5, .5, .25]],
        site_properties={"original_index": list(range(8))},
    )
    charges = {"O": -2, "Co": 3, "Mn": 4, "Xe": 0, "F": -1}
    rank = mat_core.struct.surface.rank_surface_changes
    snapshot = slab.copy()
    equal = rank(slab, "O", .5, oxidation_states=charges, nstr=10)
    free = rank(slab, "O", 2, equal_sides=False, oxidation_states=charges, nstr=10)
    assert len(equal) == 4
    assert len(free) == 6
    assert {row["changed_indices"] for row in free} - {row["changed_indices"] for row in equal} == {
        (0, 1), (6, 7),
    }
    for row in free:
        result = row["structure"]
        assert result.site_properties["original_index"] == [
            i for i in range(len(slab)) if i not in row["changed_indices"]
        ]
        assert result.composition["Xe"] == 1
        result.add_oxidation_state_by_element(charges)
        assert row["ewald_energy"] == pytest.approx(EwaldSummation(result).total_energy)
    assert [row["ewald_energy"] for row in free] == sorted(row["ewald_energy"] for row in free)

    replaced = rank(
        slab, "O", (0, 2), equal_sides=False, replacement="F",
        oxidation_states=charges,
    )[0]
    assert replaced["changed_indices"] == (6, 7)
    assert replaced["structure"].composition["F"] == 2
    partial_replacements = rank(
        slab, "O", 2, replacement="F", oxidation_states=charges, nstr=10,
    )
    assert {row["changed_indices"] for row in partial_replacements} == {
        (0, 6), (0, 7), (1, 6), (1, 7),
    }
    assert all(row["structure"].composition["F"] == 2 for row in partial_replacements)
    assert slab == snapshot
    with pytest.raises(ValueError, match="even"):
        rank(slab, "O", 1, oxidation_states=charges)

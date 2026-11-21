"""Smoke and unit tests for mat-core.struct."""

from __future__ import annotations

import pytest
from pymatgen.core import Lattice, Structure

import mat_core
import mat_core.struct
import mat_core.struct.analysis
import mat_core.struct.chemistry
import mat_core.struct.core
import mat_core.struct.layered
import mat_core.struct.phasediagram


def test_deduplicate_and_capacity() -> None:
    s1 = Structure(Lattice.cubic(4.0), ["Na", "O"], [[0, 0, 0], [0.5, 0.5, 0.5]])
    assert len(mat_core.struct.deduplicate([s1, s1.copy()])) == 1
    cap = mat_core.struct.theoretical_specific_capacity("LiFePO4", "Li")
    assert cap == pytest.approx(169.9, abs=0.5)


def test_chemistry_redox_and_screening() -> None:
    res = mat_core.struct.estimate_redox_capacity("NaMnO2")
    assert res["capacity_mAh_g"] > 0
    comps = mat_core.struct.generate_compositions("NaXO2", ["Mn", "Fe"], n_elements=2, granularity=0.5)
    assert len(comps) > 0


def test_ehull_and_layered_phase() -> None:
    s = Structure(
        Lattice.cubic(4.2),
        ["Na", "Mn", "O", "O"],
        [[0.0, 0.0, 0.0], [0.5, 0.5, 0.5], [0.5, 0.5, 0.0], [0.0, 0.5, 0.5]],
    )

    ehull = mat_core.struct.phasediagram.compute_ehull_by_tm(
        {
            "TM_group": [0, 0, 0, 0],
            "Na_con": [0.0, 0.5, 0.5, 1.0],
            "unit_num": [1.0, 1.0, 1.0, 1.0],
            "energies": [0.0, -0.5, -0.2, 0.0],
        },
        ref_energy=True,
    )
    assert ehull["ehull"] == pytest.approx([0.0, 0.0, 0.3, 0.0])

    phase = mat_core.struct.layered.classify_layered_phase(s)
    assert phase["phase"] in {"O", "P", "OP", "X"}

    fw = mat_core.struct.analysis.check_structure(s)
    assert fw["status"] == "passed"

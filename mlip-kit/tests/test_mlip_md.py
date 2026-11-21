"""Smoke and unit tests for mlip-md."""

from __future__ import annotations

import numpy as np
from ase import Atoms
from ase.calculators.emt import EMT
from ase.optimize import BFGS

import mlip_kit.md
import mlip_kit.md.benchmark
import mlip_kit.md.dynamics
import mlip_kit.md.relax
import mlip_kit.md.screening
import mlip_kit.md.transport


def test_public_imports_and_screening_preset() -> None:
    preset = mlip_kit.md.screening.screening_preset(temperature_K=600)
    assert preset.temperature_K == 600
    assert callable(mlip_kit.md.create_mlip_calculator)
    assert callable(mlip_kit.md.MDRunner)
    assert callable(mlip_kit.md.relax.MLIPRelaxer)
    assert callable(mlip_kit.md.dynamics.run_md)
    assert callable(mlip_kit.md.transport.DXR_MSD)

    from pymatgen.core import Lattice, Structure
    from mlip_kit.al.physics_features import extract_features

    s = Structure(
        Lattice.cubic(4.2),
        ["Na", "Mn", "O", "O"],
        [[0.0, 0.0, 0.0], [0.5, 0.5, 0.5], [0.5, 0.5, 0.0], [0.0, 0.5, 0.5]],
    )
    res = extract_features(s, sets=["geometry"])
    assert "geom.a" in res.values


def test_ase_emt_md_smoke(tmp_path) -> None:
    atoms = Atoms(
        "Cu4",
        positions=[[0, 0, 0], [1.8, 1.8, 0], [1.8, 0, 1.8], [0, 1.8, 1.8]],
        cell=[3.6, 3.6, 3.6],
        pbc=True,
    )
    atoms.positions[0] += np.array([0.05, 0.0, 0.0])
    atoms.calc = EMT()
    opt = BFGS(atoms, logfile=None)
    opt.run(fmax=0.05, steps=10)
    assert len(atoms) == 4

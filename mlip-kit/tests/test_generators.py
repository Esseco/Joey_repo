"""Tests for PerturbGenerator, RelaxGenerator, MCGenerator, and MultiGenerator."""

from __future__ import annotations

from ase import Atoms
from ase.build import bulk
from ase.calculators.emt import EMT
from ase.constraints import FixAtoms
import numpy as np
import pytest

from mlip_kit.al.generators import (
    AtomSwapMove,
    MCGenerator,
    MultiGenerator,
    PerturbGenerator,
    RelaxGenerator,
    VacancySwapMove,
)


def test_perturb_generator_produces_valid_frames() -> None:
    cu = bulk("Cu", "fcc", a=3.6, cubic=True)
    gen = PerturbGenerator(frames_per_parent=4, cell_strain=0.02, atom_displacement=0.05, min_distance=1.5)
    out = gen.generate([cu])
    assert len(out) == 4
    assert all(a.info["source_strategy"] == "perturb" for a in out)


def test_mc_atom_swap_and_fmax() -> None:
    cu = bulk("Cu", "fcc", a=3.6, cubic=True)
    cu[0].symbol = "Au"
    gen = MCGenerator(
        EMT(),
        swap_pairs=[("Cu", "Au")],
        fmax=0.1,
        n_steps=3,
        relax_steps=15,
        keep_rejected=True,
        seed=1,
    )
    out = gen.generate([cu])
    assert len(out) == 3
    assert len(gen.last_trace) == 3
    for frame in out:
        assert "swapped_atoms" in frame.info
        assert frame.info["fmax_target"] == 0.1
        assert "fmax_achieved" in frame.info


def test_mc_vacancy_swap_with_reference_template() -> None:
    template = bulk("Cu", "fcc", a=3.6, cubic=True)
    defective = template.copy()
    del defective[0]  # create 1 vacancy

    gen = MCGenerator(
        EMT(),
        reference_template=template,
        swap_species=["Cu"],
        fmax=0.1,
        n_steps=2,
        relax_steps=10,
        keep_rejected=True,
        seed=2,
    )
    out = gen.generate([defective])
    assert len(out) == 2
    assert gen.last_trace[0]["swap_mode"] == "atom_vacancy"
    assert gen.last_trace[0]["swapped_species"] == ("Cu", "Vac")


def test_multi_generator_combines_strategies() -> None:
    cu = bulk("Cu", "fcc", a=3.6, cubic=True)
    multi = MultiGenerator(
        [
            PerturbGenerator(frames_per_parent=2, atom_displacement=0.05, min_distance=1.5),
            RelaxGenerator(EMT(), fmax=0.1, steps=5),
        ]
    )
    out = multi.generate([cu])
    assert len(out) == 3
    strategies = {a.info["source_strategy"] for a in out}
    assert strategies == {"perturb", "relax"}


def test_mc_atom_swap_respects_fix_atoms_and_allowed_indices() -> None:
    slab = bulk("Cu", "fcc", a=3.6, cubic=True).repeat((2, 1, 1))
    # 8 atoms: indices 0,1 fixed; 2,3 free Au/Cu; 4..7 excluded by allowed_indices
    slab[0].symbol = "Au"
    slab[2].symbol = "Au"
    slab[4].symbol = "Au"
    slab.set_constraint(FixAtoms(indices=[0, 1]))
    fixed_pos_before = slab.positions[[0, 1]].copy()

    move = AtomSwapMove(
        swap_pairs=[("Cu", "Au")],
        allowed_indices=[0, 1, 2, 3],
        respect_constraints=True,
        name="tm_swap",
    )
    gen = MCGenerator(
        EMT(),
        moves=[move],
        fmax=0.2,
        n_steps=4,
        relax_steps=5,
        keep_rejected=True,
        seed=7,
    )
    out = gen.generate([slab])
    assert len(out) == 4
    for entry, frame in zip(gen.last_trace, out):
        assert entry["move_name"] == "tm_swap"
        assert entry["swapped_atoms"] == (2, 3)
        assert np.allclose(frame.positions[[0, 1]], fixed_pos_before)


def test_mc_mixed_atom_and_vacancy_moves_conserve_composition() -> None:
    # Build a 2x2x1 fcc template with two sublattices: Cu/Au (like TM) and Ni (like Na)
    template = bulk("Cu", "fcc", a=3.6, cubic=True).repeat((2, 2, 1))
    # 16 sites: 0..7 Cu/Au sublattice, 8..15 Ni sublattice (with 2 vacancies)
    for i in (0, 2, 4):
        template[i].symbol = "Au"
    for i in range(8, 16):
        template[i].symbol = "Ni"

    defective = template.copy()
    del defective[15]
    del defective[14]
    # Fix two bulk-like atoms (0=Au, 1=Cu) and one Ni (8)
    defective.set_constraint(FixAtoms(indices=[0, 1, 8]))
    init_formula = defective.get_chemical_formula()
    fixed_pos_before = defective.positions[[0, 1, 8]].copy()

    tm_move = AtomSwapMove(
        swap_pairs=[("Cu", "Au")],
        weight=0.5,
        name="tm_swap",
    )
    vac_move = VacancySwapMove(
        reference_template=template,
        swap_species=["Ni"],
        template_species=["Ni"],
        weight=0.5,
        name="na_vac_swap",
    )

    gen = MCGenerator(
        EMT(),
        moves=[tm_move, vac_move],
        fmax=0.2,
        temperature=1000.0,
        n_steps=10,
        relax_steps=5,
        keep_rejected=True,
        seed=42,
    )
    out = gen.generate([defective])
    assert len(out) == 10

    summary = gen.move_summary()
    assert set(summary.keys()) == {"tm_swap", "na_vac_swap"}
    assert summary["tm_swap"]["attempted"] + summary["na_vac_swap"]["attempted"] == 10

    for entry, frame in zip(gen.last_trace, out):
        assert frame.get_chemical_formula() == init_formula
        assert np.allclose(frame.positions[[0, 1, 8]], fixed_pos_before)
        if entry["move_name"] == "tm_swap":
            ia, ib = entry["swapped_atoms"]
            assert ia not in {0, 1, 8} and ib not in {0, 1, 8}
        else:
            atom_idx, vac_label = entry["swapped_atoms"]
            assert atom_idx not in {0, 1, 8}
            vac_idx = int(vac_label.split("_")[1])
            assert template[vac_idx].symbol == "Ni"


def test_mc_rejects_ambiguous_moves_and_legacy_args() -> None:
    with pytest.raises(ValueError, match="not both"):
        MCGenerator(
            EMT(),
            moves=[AtomSwapMove(swap_pairs=[("Cu", "Au")])],
            swap_pairs=[("Cu", "Au")],
        )

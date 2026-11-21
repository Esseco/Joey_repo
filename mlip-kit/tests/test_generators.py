"""Tests for PerturbGenerator, RelaxGenerator, MCGenerator, and MultiGenerator."""

from __future__ import annotations

from ase import Atoms
from ase.build import bulk
from ase.calculators.emt import EMT

from mlip_kit.al.generators import MCGenerator, MultiGenerator, PerturbGenerator, RelaxGenerator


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

"""Base generator protocol, multi-strategy composer, and shared relaxation helper."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from ase import Atoms
from ase.filters import FrechetCellFilter
from ase.io import read
from ase.optimize import BFGS, FIRE, LBFGS

_OPTIMIZERS = {"BFGS": BFGS, "LBFGS": LBFGS, "FIRE": FIRE}


def ensure_atoms_list(structures: Sequence[Atoms | str | Path]) -> list[Atoms]:
    """Convert a sequence of ``Atoms`` or file paths into independent ``Atoms`` copies."""
    out: list[Atoms] = []
    for item in structures:
        atoms = item.copy() if isinstance(item, Atoms) else read(str(item), index=0)
        out.append(atoms)
    return out


def run_ase_relax(
    atoms: Atoms,
    calculator: Any,
    *,
    fmax: float = 0.05,
    steps: int = 200,
    relax_cell: bool = False,
    optimizer: str = "BFGS",
    sample_every: int | None = None,
) -> tuple[Atoms, float, float, list[Atoms]]:
    """Relax one ``Atoms`` structure and return ``(final_atoms, energy, fmax_achieved, frames)``."""
    if optimizer not in _OPTIMIZERS:
        raise ValueError(f"optimizer must be one of {sorted(_OPTIMIZERS)}, got {optimizer!r}")
    work = atoms.copy()
    work.calc = calculator
    target = FrechetCellFilter(work) if relax_cell else work

    opt_cls = _OPTIMIZERS[optimizer]
    opt = opt_cls(target, logfile=None)

    sampled_frames: list[Atoms] = []
    if sample_every is not None and sample_every > 0:
        step_counter = {"n": 0}

        def _capture() -> None:
            if step_counter["n"] % sample_every == 0:
                frame = work.copy()
                frame.info["relax_step"] = step_counter["n"]
                sampled_frames.append(frame)
            step_counter["n"] += 1

        opt.attach(_capture, interval=1)

    opt.run(fmax=fmax, steps=steps)
    energy = float(work.get_potential_energy())
    forces = np.asarray(work.get_forces(), dtype=float)
    fmax_achieved = float(np.max(np.linalg.norm(forces, axis=1))) if len(work) else 0.0
    work.calc = None
    return work, energy, fmax_achieved, sampled_frames


class BaseGenerator(ABC):
    """Abstract base class for candidate structure generators."""

    name: str = "generator"

    @abstractmethod
    def generate(self, structures: Sequence[Atoms | str | Path]) -> list[Atoms]:
        """Generate candidate ``Atoms`` from input seed structures."""


class MultiGenerator(BaseGenerator):
    """Run one or more generators sequentially and aggregate all generated structures."""

    name = "multi"

    def __init__(self, generators: Sequence[BaseGenerator]) -> None:
        if not generators:
            raise ValueError("generators must not be empty")
        self.generators = list(generators)

    def generate(self, structures: Sequence[Atoms | str | Path]) -> list[Atoms]:
        seeds = ensure_atoms_list(structures)
        all_out: list[Atoms] = []
        for gen in self.generators:
            produced = gen.generate(seeds)
            for idx, atoms in enumerate(produced):
                item = atoms.copy()
                item.info.setdefault("source_strategy", gen.name)
                item.info.setdefault("strategy_item_index", idx)
                all_out.append(item)
        return all_out

"""MLIP relaxation generator (final state or sampled trajectory frames)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ase import Atoms

from .base import BaseGenerator, ensure_atoms_list, run_ase_relax


class RelaxGenerator(BaseGenerator):
    """Relax input structures with an MLIP calculator and return final or sampled frames."""

    name = "relax"

    def __init__(
        self,
        calculator: Any,
        *,
        fmax: float = 0.05,
        steps: int = 200,
        relax_cell: bool = False,
        optimizer: str = "BFGS",
        sample_every: int | None = None,
    ) -> None:
        self.calculator = calculator
        self.fmax = fmax
        self.steps = steps
        self.relax_cell = relax_cell
        self.optimizer = optimizer
        self.sample_every = sample_every

    def generate(self, structures: Sequence[Atoms | str | Path]) -> list[Atoms]:
        parents = ensure_atoms_list(structures)
        results: list[Atoms] = []
        for p_idx, atoms in enumerate(parents):
            final_atoms, energy, fmax_achieved, frames = run_ase_relax(
                atoms,
                self.calculator,
                fmax=self.fmax,
                steps=self.steps,
                relax_cell=self.relax_cell,
                optimizer=self.optimizer,
                sample_every=self.sample_every,
            )
            if self.sample_every is not None and frames:
                for f in frames:
                    f.info["source_strategy"] = self.name
                    f.info["parent_index"] = p_idx
                    results.append(f)

            final_atoms.info["source_strategy"] = self.name
            final_atoms.info["parent_index"] = p_idx
            final_atoms.info["energy"] = energy
            final_atoms.info["fmax_achieved"] = fmax_achieved
            results.append(final_atoms)
        return results

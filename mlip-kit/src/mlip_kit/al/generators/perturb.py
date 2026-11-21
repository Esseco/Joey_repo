"""General structure perturbation generator with geometry validation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.neighborlist import neighbor_list

from .base import BaseGenerator, ensure_atoms_list


def _is_valid_geometry(
    atoms: Atoms,
    reference_volume: float,
    min_distance: float,
    volume_ratio: tuple[float, float],
) -> bool:
    vol = abs(float(atoms.get_volume()))
    if (
        not np.isfinite(vol)
        or not np.isfinite(atoms.positions).all()
        or not np.isfinite(atoms.cell.array).all()
        or vol <= 0
        or not (volume_ratio[0] * reference_volume <= vol <= volume_ratio[1] * reference_volume)
    ):
        return False
    return len(neighbor_list("d", atoms, min_distance, self_interaction=False)) == 0


class PerturbGenerator(BaseGenerator):
    """Generate perturbed structures via cell strain and atomic displacements."""

    name = "perturb"

    def __init__(
        self,
        *,
        frames_per_parent: int = 10,
        cell_strain: float | tuple[float, float, float] = 0.01,
        atom_displacement: float | Mapping[str, float] = 0.1,
        min_distance: float = 1.0,
        volume_ratio: tuple[float, float] = (0.75, 1.25),
        include_parent: bool = False,
        max_attempts_multiplier: int = 5,
        seed: int = 42,
    ) -> None:
        if frames_per_parent < 1:
            raise ValueError("frames_per_parent must be >= 1")
        self.frames_per_parent = frames_per_parent
        self.cell_strain = cell_strain
        self.atom_displacement = atom_displacement
        self.min_distance = min_distance
        self.volume_ratio = volume_ratio
        self.include_parent = include_parent
        self.max_attempts_multiplier = max_attempts_multiplier
        self.seed = seed

    def _strain_vector(self, rng: np.random.Generator) -> np.ndarray:
        if isinstance(self.cell_strain, (int, float)):
            s = float(self.cell_strain)
            bounds = (s, s, s)
        else:
            bounds = tuple(float(x) for x in self.cell_strain)
            if len(bounds) != 3:
                raise ValueError("cell_strain tuple must have 3 elements (a, b, c)")
        return np.array([1.0 + rng.uniform(-b, b) for b in bounds], dtype=float)

    def _disp_sigma(self, symbol: str) -> float:
        if isinstance(self.atom_displacement, (int, float)):
            return float(self.atom_displacement)
        return float(self.atom_displacement.get(symbol, self.atom_displacement.get("default", 0.08)))

    def generate(self, structures: Sequence[Atoms | str | Path]) -> list[Atoms]:
        parents = ensure_atoms_list(structures)
        rng = np.random.default_rng(self.seed)
        results: list[Atoms] = []

        for p_idx, base in enumerate(parents):
            ref_vol = abs(float(base.get_volume()))
            if self.include_parent:
                parent_copy = base.copy()
                parent_copy.info["source_strategy"] = self.name
                parent_copy.info["parent_index"] = p_idx
                parent_copy.info["perturbation_index"] = 0
                results.append(parent_copy)

            accepted = 0
            attempts = 0
            max_attempts = self.frames_per_parent * self.max_attempts_multiplier
            while accepted < self.frames_per_parent and attempts < max_attempts:
                attempts += 1
                trial = base.copy()
                scales = self._strain_vector(rng)
                trial.set_cell(base.cell @ np.diag(scales), scale_atoms=True)
                for atom_i, sym in enumerate(trial.get_chemical_symbols()):
                    sigma = self._disp_sigma(sym)
                    if sigma > 0:
                        trial.positions[atom_i] += rng.normal(0.0, sigma, 3)

                if _is_valid_geometry(trial, ref_vol, self.min_distance, self.volume_ratio):
                    accepted += 1
                    trial.info["source_strategy"] = self.name
                    trial.info["parent_index"] = p_idx
                    trial.info["perturbation_index"] = accepted
                    results.append(trial)

        return results

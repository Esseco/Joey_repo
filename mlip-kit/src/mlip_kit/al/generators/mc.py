"""MLIP Monte Carlo generator supporting atom-atom and atom-vacancy swaps."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from ase import Atoms
from ase.geometry import get_distances

from .base import BaseGenerator, ensure_atoms_list, run_ase_relax

_KB_EV = 8.617333262e-5


class MCGenerator(BaseGenerator):
    """Metropolis Monte Carlo generator with local MLIP relaxation at each step.

    Supports two swap modes:
    - **Atom-atom swap**: provide ``swap_pairs=[("Fe", "Mn"), ...]``.
    - **Atom-vacancy swap**: provide ``reference_template`` (ideal full-site
      ``Atoms``) and optionally ``swap_species`` (e.g. ``["Na"]``). Unoccupied
      sites on ``reference_template`` act as vacancies.
    """

    name = "mc"

    def __init__(
        self,
        calculator: Any,
        *,
        swap_pairs: Sequence[tuple[str, str]] | None = None,
        reference_template: Atoms | None = None,
        swap_species: Sequence[str] | None = None,
        fmax: float = 0.05,
        temperature: float = 300.0,
        n_steps: int = 20,
        relax_steps: int = 100,
        relax_cell: bool = False,
        optimizer: str = "BFGS",
        site_match_tol: float = 0.6,
        keep_rejected: bool = False,
        seed: int = 42,
    ) -> None:
        if swap_pairs is None and reference_template is None:
            raise ValueError("Provide either swap_pairs (atom swap) or reference_template (vacancy swap)")
        self.calculator = calculator
        self.swap_pairs = [tuple(p) for p in swap_pairs] if swap_pairs is not None else None
        self.reference_template = reference_template.copy() if reference_template is not None else None
        self.swap_species = set(swap_species) if swap_species is not None else None
        self.fmax = fmax
        self.temperature = temperature
        self.n_steps = n_steps
        self.relax_steps = relax_steps
        self.relax_cell = relax_cell
        self.optimizer = optimizer
        self.site_match_tol = site_match_tol
        self.keep_rejected = keep_rejected
        self.seed = seed
        self.last_trace: list[dict[str, Any]] = []

    def _propose_atom_swap(
        self, atoms: Atoms, rng: np.random.Generator
    ) -> tuple[Atoms, dict[str, Any]]:
        assert self.swap_pairs is not None
        symbols = atoms.get_chemical_symbols()
        valid_pairs: list[tuple[int, int]] = []
        for sp_a, sp_b in self.swap_pairs:
            idx_a = [i for i, s in enumerate(symbols) if s == sp_a]
            idx_b = [i for i, s in enumerate(symbols) if s == sp_b]
            if idx_a and idx_b:
                for ia in idx_a:
                    for ib in idx_b:
                        if ia != ib:
                            valid_pairs.append((ia, ib))
        if not valid_pairs:
            raise ValueError(f"No valid atom pairs found for swap_pairs={self.swap_pairs}")

        ia, ib = valid_pairs[int(rng.integers(0, len(valid_pairs)))]
        trial = atoms.copy()
        pos_a = trial.positions[ia].copy()
        trial.positions[ia] = trial.positions[ib].copy()
        trial.positions[ib] = pos_a
        info = {
            "swap_mode": "atom_atom",
            "swapped_atoms": (int(ia), int(ib)),
            "swapped_species": (symbols[ia], symbols[ib]),
        }
        return trial, info

    def _propose_vacancy_swap(
        self, atoms: Atoms, rng: np.random.Generator
    ) -> tuple[Atoms, dict[str, Any]]:
        assert self.reference_template is not None
        ref_pos = self.reference_template.positions
        _, dists = get_distances(ref_pos, atoms.positions, cell=atoms.cell, pbc=atoms.pbc)
        min_dists = np.min(dists, axis=1)
        vacant_sites = np.where(min_dists > self.site_match_tol)[0]
        if len(vacant_sites) == 0:
            raise ValueError("No vacant sites detected relative to reference_template")

        symbols = atoms.get_chemical_symbols()
        mobile_atoms = [
            i for i, s in enumerate(symbols)
            if (self.swap_species is None or s in self.swap_species)
        ]
        if not mobile_atoms:
            raise ValueError(f"No mobile atoms found matching swap_species={self.swap_species}")

        atom_idx = int(mobile_atoms[int(rng.integers(0, len(mobile_atoms)))])
        vac_site_idx = int(vacant_sites[int(rng.integers(0, len(vacant_sites)))])

        trial = atoms.copy()
        old_pos = trial.positions[atom_idx].copy()
        trial.positions[atom_idx] = ref_pos[vac_site_idx].copy()
        info = {
            "swap_mode": "atom_vacancy",
            "swapped_atoms": (atom_idx, f"vac_{vac_site_idx}"),
            "swapped_species": (symbols[atom_idx], "Vac"),
            "from_pos": old_pos.tolist(),
            "to_pos": ref_pos[vac_site_idx].tolist(),
        }
        return trial, info

    def generate(self, structures: Sequence[Atoms | str | Path]) -> list[Atoms]:
        seeds = ensure_atoms_list(structures)
        rng = np.random.default_rng(self.seed)
        results: list[Atoms] = []
        self.last_trace = []

        for p_idx, seed_atoms in enumerate(seeds):
            current, curr_e, curr_fmax, _ = run_ase_relax(
                seed_atoms,
                self.calculator,
                fmax=self.fmax,
                steps=self.relax_steps,
                relax_cell=self.relax_cell,
                optimizer=self.optimizer,
            )

            for step in range(1, self.n_steps + 1):
                if self.reference_template is not None:
                    trial, swap_info = self._propose_vacancy_swap(current, rng)
                else:
                    trial, swap_info = self._propose_atom_swap(current, rng)

                relaxed, trial_e, trial_fmax, _ = run_ase_relax(
                    trial,
                    self.calculator,
                    fmax=self.fmax,
                    steps=self.relax_steps,
                    relax_cell=self.relax_cell,
                    optimizer=self.optimizer,
                )

                delta_e = trial_e - curr_e
                if delta_e <= 0:
                    accepted = True
                elif self.temperature <= 0:
                    accepted = False
                else:
                    prob = float(np.exp(-delta_e / (_KB_EV * self.temperature)))
                    accepted = bool(rng.random() < prob)

                trace_entry = {
                    "parent_index": p_idx,
                    "mc_step": step,
                    "accepted": accepted,
                    "energy": trial_e,
                    "delta_e": delta_e,
                    "fmax_target": self.fmax,
                    "fmax_achieved": trial_fmax,
                    **swap_info,
                }
                self.last_trace.append(trace_entry)

                if accepted:
                    current = relaxed
                    curr_e = trial_e
                    curr_fmax = trial_fmax

                if accepted or self.keep_rejected:
                    out = relaxed.copy()
                    out.info["source_strategy"] = self.name
                    out.info["parent_index"] = p_idx
                    out.info["mc_step"] = step
                    out.info["mc_accepted"] = accepted
                    out.info["swapped_atoms"] = swap_info["swapped_atoms"]
                    out.info["swapped_species"] = swap_info["swapped_species"]
                    out.info["fmax_target"] = self.fmax
                    out.info["fmax_achieved"] = trial_fmax
                    out.info["energy"] = trial_e
                    results.append(out)

        return results

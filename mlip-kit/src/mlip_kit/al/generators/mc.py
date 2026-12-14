"""MLIP Monte Carlo generator supporting composable atom-atom and atom-vacancy swaps."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from ase import Atoms
from ase.constraints import FixAtoms
from ase.geometry import get_distances

from .base import BaseGenerator, ensure_atoms_list, run_ase_relax

_KB_EV = 8.617333262e-5


def metropolis_accept(delta_e, temperature, draw, *, kb=_KB_EV, exp=np.exp):
    """Return (accepted, probability) for a caller-defined energy difference (eV) and K.

    The supplied random draw is consumed only for uphill moves at positive
    temperature. Callers can preserve a published protocol's kB and exponential.
    """
    if delta_e <= 0:
        return True, 1.0
    if temperature <= 0:
        return False, 0.0
    probability = float(exp(-delta_e / (kb * temperature)))
    return bool(draw() < probability), probability


def _get_fixed_indices(atoms: Atoms) -> set[int]:
    """Return atom indices constrained by any ``FixAtoms`` constraint."""
    fixed: set[int] = set()
    for constraint in atoms.constraints:
        if isinstance(constraint, FixAtoms):
            fixed.update(int(i) for i in constraint.get_indices())
    return fixed


class SwapMove(ABC):
    """Base class for a single Monte Carlo trial-move channel."""

    def __init__(self, *, weight: float = 1.0, name: str = "swap") -> None:
        if weight <= 0:
            raise ValueError(f"weight must be positive, got {weight}")
        self.weight = float(weight)
        self.name = name

    @abstractmethod
    def propose(self, atoms: Atoms, rng: np.random.Generator) -> tuple[Atoms, dict[str, Any]]:
        """Propose a trial structure and return ``(trial_atoms, swap_info)``."""


class AtomSwapMove(SwapMove):
    """Canonical atom-atom swap move on a sublattice or active atom region.

    Parameters
    ----------
    swap_pairs:
        Element pairs eligible to swap, e.g. ``[("Ni", "Mn"), ("Fe", "Ti")]``.
    allowed_indices:
        Optional whitelist of atom indices allowed to participate (e.g. free
        surface/subsurface transition-metal indices).
    respect_constraints:
        If ``True`` (default), atoms locked by ``FixAtoms`` are automatically
        excluded so swaps never cross fixed/free boundaries.
    weight:
        Relative selection weight when combined with other moves in
        :class:`MCGenerator`.
    name:
        Label recorded in ``last_trace`` and ``atoms.info["move_name"]``.
    """

    def __init__(
        self,
        swap_pairs: Sequence[tuple[str, str]],
        *,
        allowed_indices: Sequence[int] | None = None,
        respect_constraints: bool = True,
        weight: float = 1.0,
        name: str = "atom_swap",
    ) -> None:
        super().__init__(weight=weight, name=name)
        if not swap_pairs:
            raise ValueError("swap_pairs must be non-empty")
        self.swap_pairs = [tuple(p) for p in swap_pairs]
        self.allowed_indices = set(int(i) for i in allowed_indices) if allowed_indices is not None else None
        self.respect_constraints = respect_constraints

    def propose(self, atoms: Atoms, rng: np.random.Generator) -> tuple[Atoms, dict[str, Any]]:
        symbols = atoms.get_chemical_symbols()
        fixed = _get_fixed_indices(atoms) if self.respect_constraints else set()
        eligible = {
            i for i in range(len(atoms))
            if i not in fixed and (self.allowed_indices is None or i in self.allowed_indices)
        }

        valid_pairs_set: set[tuple[int, int]] = set()
        for sp_a, sp_b in self.swap_pairs:
            idx_a = [i for i in eligible if symbols[i] == sp_a]
            idx_b = [i for i in eligible if symbols[i] == sp_b]
            for ia in idx_a:
                for ib in idx_b:
                    if ia != ib:
                        valid_pairs_set.add((min(ia, ib), max(ia, ib)))

        valid_pairs = sorted(valid_pairs_set)
        if not valid_pairs:
            raise ValueError(f"No valid atom pairs found for swap_pairs={self.swap_pairs}")

        ia, ib = valid_pairs[int(rng.integers(0, len(valid_pairs)))]
        trial = atoms.copy()
        pos_a = trial.positions[ia].copy()
        trial.positions[ia] = trial.positions[ib].copy()
        trial.positions[ib] = pos_a
        info = {
            "move_name": self.name,
            "swap_mode": "atom_atom",
            "swapped_atoms": (int(ia), int(ib)),
            "swapped_species": (symbols[ia], symbols[ib]),
        }
        return trial, info


class VacancySwapMove(SwapMove):
    """Canonical atom-vacancy swap move relative to a full-site template.

    Parameters
    ----------
    reference_template:
        Ideal full-site ``Atoms`` defining all candidate lattice sites.
    swap_species:
        Element symbols allowed to hop into vacancies (e.g. ``["Na"]``).
    template_species:
        Element symbols on ``reference_template`` treated as candidate sites
        for vacancies. Defaults to ``swap_species`` when ``swap_species`` is
        provided, preventing atoms from hopping onto other sublattices.
    allowed_indices:
        Optional whitelist of mobile atom indices in ``atoms``.
    allowed_template_indices:
        Optional whitelist of site indices on ``reference_template`` (e.g.
        surface Na sites only).
    site_match_tol:
        Distance cutoff (in Angstrom) below which a template site is
        considered occupied.
    respect_constraints:
        If ``True`` (default), mobile atoms locked by ``FixAtoms`` are
        excluded.
    weight:
        Relative selection weight when combined with other moves in
        :class:`MCGenerator`.
    name:
        Label recorded in ``last_trace`` and ``atoms.info["move_name"]``.
    """

    def __init__(
        self,
        reference_template: Atoms,
        *,
        swap_species: Sequence[str] | None = None,
        template_species: Sequence[str] | None = None,
        allowed_indices: Sequence[int] | None = None,
        allowed_template_indices: Sequence[int] | None = None,
        site_match_tol: float = 0.6,
        respect_constraints: bool = True,
        weight: float = 1.0,
        name: str = "vacancy_swap",
    ) -> None:
        super().__init__(weight=weight, name=name)
        self.reference_template = reference_template.copy()
        self.swap_species = set(swap_species) if swap_species is not None else None
        if template_species is not None:
            self.template_species: set[str] | None = set(template_species)
        elif self.swap_species is not None:
            self.template_species = set(self.swap_species)
        else:
            self.template_species = None
        self.allowed_indices = set(int(i) for i in allowed_indices) if allowed_indices is not None else None
        self.allowed_template_indices = (
            set(int(i) for i in allowed_template_indices) if allowed_template_indices is not None else None
        )
        self.site_match_tol = site_match_tol
        self.respect_constraints = respect_constraints

    def propose(self, atoms: Atoms, rng: np.random.Generator) -> tuple[Atoms, dict[str, Any]]:
        tmpl_symbols = self.reference_template.get_chemical_symbols()
        candidate_tmpl_indices = [
            i for i, s in enumerate(tmpl_symbols)
            if (self.template_species is None or s in self.template_species)
            and (self.allowed_template_indices is None or i in self.allowed_template_indices)
        ]
        if not candidate_tmpl_indices:
            raise ValueError(
                f"No candidate template sites found for template_species={self.template_species}"
            )

        ref_pos = self.reference_template.positions[candidate_tmpl_indices]
        _, dists = get_distances(ref_pos, atoms.positions, cell=atoms.cell, pbc=atoms.pbc)
        min_dists = np.min(dists, axis=1)
        vacant_local = np.where(min_dists > self.site_match_tol)[0]
        if len(vacant_local) == 0:
            raise ValueError("No vacant sites detected relative to reference_template")
        vacant_sites = [candidate_tmpl_indices[int(idx)] for idx in vacant_local]

        symbols = atoms.get_chemical_symbols()
        fixed = _get_fixed_indices(atoms) if self.respect_constraints else set()
        mobile_atoms = [
            i for i, s in enumerate(symbols)
            if i not in fixed
            and (self.swap_species is None or s in self.swap_species)
            and (self.allowed_indices is None or i in self.allowed_indices)
        ]
        if not mobile_atoms:
            raise ValueError(f"No mobile atoms found matching swap_species={self.swap_species}")

        atom_idx = int(mobile_atoms[int(rng.integers(0, len(mobile_atoms)))])
        vac_site_idx = int(vacant_sites[int(rng.integers(0, len(vacant_sites)))])

        trial = atoms.copy()
        old_pos = trial.positions[atom_idx].copy()
        target_pos = self.reference_template.positions[vac_site_idx].copy()
        trial.positions[atom_idx] = target_pos
        info = {
            "move_name": self.name,
            "swap_mode": "atom_vacancy",
            "swapped_atoms": (atom_idx, f"vac_{vac_site_idx}"),
            "swapped_species": (symbols[atom_idx], "Vac"),
            "from_pos": old_pos.tolist(),
            "to_pos": target_pos.tolist(),
        }
        return trial, info


class MCGenerator(BaseGenerator):
    """Metropolis Monte Carlo generator with local MLIP relaxation at each step.

    Supports composable multi-sublattice moves via ``moves=[...]`` (e.g.
    combining :class:`AtomSwapMove` for TM-TM swaps and
    :class:`VacancySwapMove` for Na-vacancy swaps with custom weights), as well
    as legacy single-mode ``swap_pairs`` / ``reference_template`` arguments.
    """

    name = "mc"

    def __init__(
        self,
        calculator: Any,
        *,
        moves: Sequence[SwapMove] | None = None,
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
        if moves is not None and (swap_pairs is not None or reference_template is not None):
            raise ValueError("Pass either moves or legacy swap_pairs/reference_template, not both")

        resolved_moves: list[SwapMove] = []
        if moves is not None:
            resolved_moves = list(moves)
        else:
            if swap_pairs is not None:
                resolved_moves.append(AtomSwapMove(swap_pairs=swap_pairs))
            if reference_template is not None:
                resolved_moves.append(
                    VacancySwapMove(
                        reference_template=reference_template,
                        swap_species=swap_species,
                        site_match_tol=site_match_tol,
                    )
                )

        if not resolved_moves:
            raise ValueError(
                "Provide moves, or legacy swap_pairs (atom swap) / reference_template (vacancy swap)"
            )

        weights = np.array([m.weight for m in resolved_moves], dtype=float)
        self.moves: list[SwapMove] = resolved_moves
        self._move_probs: np.ndarray = weights / weights.sum()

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

    def _select_move(self, rng: np.random.Generator) -> SwapMove:
        if len(self.moves) == 1:
            return self.moves[0]
        idx = int(rng.choice(len(self.moves), p=self._move_probs))
        return self.moves[idx]

    def move_summary(self) -> dict[str, dict[str, Any]]:
        """Return per-move attempt and acceptance statistics from ``last_trace``."""
        summary: dict[str, dict[str, Any]] = {}
        for entry in self.last_trace:
            mname = str(entry.get("move_name", entry.get("swap_mode", "unknown")))
            stats = summary.setdefault(mname, {"attempted": 0, "accepted": 0, "acceptance_rate": 0.0})
            stats["attempted"] += 1
            if entry.get("accepted"):
                stats["accepted"] += 1
        for stats in summary.values():
            stats["acceptance_rate"] = stats["accepted"] / stats["attempted"] if stats["attempted"] else 0.0
        return summary

    def generate(self, structures: Sequence[Atoms | str | Path]) -> list[Atoms]:
        seeds = ensure_atoms_list(structures)
        rng = np.random.default_rng(self.seed)
        results: list[Atoms] = []
        self.last_trace = []

        for p_idx, seed_atoms in enumerate(seeds):
            current, curr_e, _, _ = run_ase_relax(
                seed_atoms,
                self.calculator,
                fmax=self.fmax,
                steps=self.relax_steps,
                relax_cell=self.relax_cell,
                optimizer=self.optimizer,
            )

            for step in range(1, self.n_steps + 1):
                move = self._select_move(rng)
                trial, swap_info = move.propose(current, rng)

                relaxed, trial_e, trial_fmax, _ = run_ase_relax(
                    trial,
                    self.calculator,
                    fmax=self.fmax,
                    steps=self.relax_steps,
                    relax_cell=self.relax_cell,
                    optimizer=self.optimizer,
                )

                delta_e = trial_e - curr_e
                accepted, _ = metropolis_accept(delta_e, self.temperature, rng.random)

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

                if accepted or self.keep_rejected:
                    out = relaxed.copy()
                    out.info["source_strategy"] = self.name
                    out.info["parent_index"] = p_idx
                    out.info["mc_step"] = step
                    out.info["mc_accepted"] = accepted
                    out.info["move_name"] = swap_info["move_name"]
                    out.info["swap_mode"] = swap_info["swap_mode"]
                    out.info["swapped_atoms"] = swap_info["swapped_atoms"]
                    out.info["swapped_species"] = swap_info["swapped_species"]
                    out.info["fmax_target"] = self.fmax
                    out.info["fmax_achieved"] = trial_fmax
                    out.info["energy"] = trial_e
                    results.append(out)

        return results

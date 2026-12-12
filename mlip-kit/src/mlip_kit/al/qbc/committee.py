"""Query-by-Committee (QBC) inference evaluator over multiple MLIP calculators."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from ase import Atoms

from .metrics import _liu_scores, inverse_rmse_weights


@dataclass
class QBCResult:
    """Committee uncertainty metrics for one structure."""

    n_atoms: int
    energy_mean_per_atom: float
    energy_std_per_atom: float
    energy_var_per_atom: float
    energy_per_model_per_atom: list[float]
    force_std_mean: float
    force_std_max: float
    force_atom_deviation: np.ndarray
    stress_std: np.ndarray | None = None
    liu_u0: float | None = None
    liu_u1: float | None = None
    liu_u2: float | None = None

    def to_summary_dict(self) -> dict[str, Any]:
        """Return scalar summary metrics suitable for DataFrame rows."""
        summary: dict[str, Any] = {
            "n_atoms": self.n_atoms,
            "energy_mean_per_atom": self.energy_mean_per_atom,
            "energy_std_per_atom": self.energy_std_per_atom,
            "energy_var_per_atom": self.energy_var_per_atom,
            "force_std_mean": self.force_std_mean,
            "force_std_max": self.force_std_max,
        }
        if self.stress_std is not None:
            summary["stress_std_mean"] = float(np.mean(self.stress_std))
            summary["stress_std_max"] = float(np.max(self.stress_std))
        if self.liu_u0 is not None:
            summary.update(liu_u0=self.liu_u0, liu_u1=self.liu_u1, liu_u2=self.liu_u2)
        return summary


class CommitteeEvaluator:
    """Evaluate energy, force, and optional stress disagreement across a model committee.

    This class performs inference only; models are trained externally and passed
    in as ASE ``Calculator`` instances.
    """

    def __init__(
        self,
        calculators: Sequence[Any],
        *,
        allow_single: bool = False,
        force_rmse: Sequence[float] | None = None,
    ) -> None:
        calcs = list(calculators)
        if not calcs:
            raise ValueError("calculators must not be empty")
        if len(calcs) < 2 and not allow_single:
            raise ValueError("QBC requires at least 2 calculators (or set allow_single=True)")
        if force_rmse is not None and len(force_rmse) != len(calcs):
            raise ValueError("Supply one force RMSE per calculator in calculator order")
        self.calculators = calcs
        self._liu_weights = np.ones(len(calcs)) if force_rmse is None else inverse_rmse_weights(force_rmse)

    def evaluate(self, atoms: Atoms, *, include_stress: bool = False) -> QBCResult:
        """Run all committee calculators on ``atoms`` and compute disagreement metrics."""
        n_atoms = len(atoms)
        if n_atoms == 0:
            raise ValueError("Cannot evaluate an empty structure")

        energies_per_atom: list[float] = []
        forces_list: list[np.ndarray] = []
        stresses_list: list[np.ndarray] = []

        for calc in self.calculators:
            probe = atoms.copy()
            probe.calc = calc
            energy = float(probe.get_potential_energy())
            forces = np.asarray(probe.get_forces(), dtype=float)
            if not np.isfinite(energy) or not np.all(np.isfinite(forces)):
                raise ValueError("Committee calculator returned non-finite energy or forces")
            energies_per_atom.append(energy / n_atoms)
            forces_list.append(forces)
            if include_stress:
                stress = np.asarray(probe.get_stress(voigt=True), dtype=float)
                stresses_list.append(stress)

        e_arr = np.asarray(energies_per_atom, dtype=float)
        f_arr = np.stack(forces_list, axis=0)  # (K, N, 3)

        e_mean = float(np.mean(e_arr))
        e_std = float(np.std(e_arr))

        f_mean = np.mean(f_arr, axis=0)
        f_diff = f_arr - f_mean[None, :, :]
        # Per-atom RMS force deviation across committee members.
        equal_norm_sq = np.sum(f_diff**2, axis=2)
        atom_dev = np.sqrt(np.mean(equal_norm_sq, axis=0))
        liu_scores = _liu_scores(f_arr, equal_norm_sq, self._liu_weights) if len(f_arr) >= 2 else {}

        stress_std = None
        if include_stress and stresses_list:
            s_arr = np.stack(stresses_list, axis=0)
            stress_std = np.std(s_arr, axis=0)

        return QBCResult(
            n_atoms=n_atoms,
            energy_mean_per_atom=e_mean,
            energy_std_per_atom=e_std,
            energy_var_per_atom=float(e_std**2),
            energy_per_model_per_atom=[float(x) for x in e_arr.tolist()],
            force_std_mean=float(np.mean(atom_dev)),
            force_std_max=float(np.max(atom_dev)),
            force_atom_deviation=atom_dev,
            stress_std=stress_std,
            **liu_scores,
        )

    def evaluate_batch(
        self,
        structures: Sequence[Atoms],
        *,
        ids: Sequence[str] | None = None,
        include_stress: bool = False,
    ) -> pd.DataFrame:
        """Evaluate a batch of structures and return a DataFrame indexed by ``id``."""
        if ids is None:
            resolved_ids = [f"struct_{i:05d}" for i in range(len(structures))]
        else:
            resolved_ids = [str(x) for x in ids]
            if len(resolved_ids) != len(structures):
                raise ValueError("ids length must match structures length")

        rows: list[dict[str, Any]] = []
        for sid, atoms in zip(resolved_ids, structures):
            row = {"id": sid}
            row.update(self.evaluate(atoms, include_stress=include_stress).to_summary_dict())
            rows.append(row)

        df = pd.DataFrame(rows)
        if not df.empty:
            df = df.set_index("id")
        return df

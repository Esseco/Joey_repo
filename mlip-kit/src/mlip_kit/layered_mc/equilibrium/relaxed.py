"""ASE adapter with one preloaded calculator and an explicit site/phase guard."""

from dataclasses import dataclass, field

import numpy as np
from ase import Atoms
from ase.geometry import get_distances

from mlip_kit.md.relax.MLIP_Relax import MLIPRelaxer
from .sampler import _occupation


@dataclass(frozen=True)
class Relaxation:
    occupation: tuple[int, ...]
    atoms: Atoms
    energy: float
    steps: int
    valid: bool
    _origin: object = field(repr=False, compare=False)


class RelaxedNaModel:
    """One fixed host (without Na) and fixed fractional Na site list.

    'matches' checks phase, host integrity and any additional site constraints.
    It receives (atoms, occupation), host first then Na in ascending site order.
    Na are also checked against the closest periodic site on the final cell.
    Reference evaluations always begin from the same host. Inherited evaluations
    are an explicit path-dependence audit and never populate the reference cache.
    """

    def __init__(
        self,
        host,
        scaled_sites,
        calculator,
        *,
        matches,
        fmax=0.05,
        steps=1000,
        relax_cell=True,
        maxstep=0.15,
        site_tolerance=0.75,
    ):
        if (
            not len(host)
            or 11 in host.numbers
            or not host.pbc.all()
            or host.cell.rank != 3
        ):
            raise ValueError("Provide a periodic 3D host without Na")
        self._origin = object()
        self._host = host.copy()
        self._sites = np.array(scaled_sites, float, copy=True)
        if (
            self._sites.ndim != 2
            or self._sites.shape[1] != 3
            or not len(self._sites)
            or not np.isfinite(self._sites).all()
        ):
            raise ValueError("Expected finite fractional Na sites of shape (N, 3)")
        _, d = get_distances(
            self._sites @ host.cell.array, cell=host.cell, pbc=host.pbc
        )
        np.fill_diagonal(d, np.inf)
        if d.min() < 1e-6:
            raise ValueError("Duplicate periodic sites")
        if (
            not callable(matches)
            or not np.isfinite(site_tolerance)
            or site_tolerance <= 0
        ):
            raise ValueError("Require a phase guard and positive site tolerance")
        self._matches = matches
        self._tol = site_tolerance
        self._calculator = calculator
        self._opts = dict(
            fmax=fmax,
            steps=steps,
            optimizer="LBFGS",
            relax_cell=relax_cell,
            maxstep=maxstep,
        )

    @property
    def n_sites(self):
        return len(self._sites)

    def _retained(self, atoms, occ):
        if not occ:
            return True
        _, d = get_distances(
            atoms.positions[len(self._host) :],
            self._sites @ atoms.cell.array,
            cell=atoms.cell,
            pbc=True,
        )
        assigned = d[np.arange(len(occ)), occ]
        d[np.arange(len(occ)), occ] = np.inf
        return bool(np.all((assigned <= self._tol) & (assigned + 1e-8 < d.min(axis=1))))

    def relax(self, occupation, *, parent=None):
        occ = _occupation(occupation, self.n_sites)
        atoms = self._host.copy()
        if parent is not None:
            if (
                parent._origin is not self._origin
                or not parent.valid
                or len(parent.occupation) != len(occ)
                or len(parent.atoms) != len(atoms) + len(occ)
                or not np.array_equal(parent.atoms.numbers[: len(atoms)], atoms.numbers)
            ):
                raise ValueError(
                    "Require an accepted parent from this host with the same Na count"
                )
            atoms.set_cell(parent.atoms.cell)
            atoms.positions[:] = parent.atoms.positions[: len(atoms)]
        if occ:
            pos = self._sites[list(occ)] @ atoms.cell.array
            if parent is not None:
                previous = dict(
                    zip(parent.occupation, parent.atoms.positions[len(atoms) :])
                )
                for index, site in enumerate(occ):
                    if site in previous:
                        pos[index] = previous[site]
            atoms.extend(Atoms("Na" * len(occ), positions=pos))
        result = MLIPRelaxer(atoms, self._calculator, **self._opts).relax(
            traj_file=None, log_file=None
        )
        if not result["optimizer_converged"]:
            raise RuntimeError(f"Unconverged relaxation for {occ}")
        atoms.calc = None
        valid = self._retained(atoms, occ) and bool(self._matches(atoms, occ))
        return Relaxation(
            occ,
            atoms,
            result["energy"],
            result["relax_steps_used"],
            valid,
            self._origin,
        )

    def __call__(self, occupation):
        result = self.relax(occupation)
        return result.energy if result.valid else None

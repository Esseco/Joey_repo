"""Trajectory and channel-network I/O helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import read, write
from pymatgen.io.ase import AseAtomsAdaptor


def save_traj_xyz(
    traj: Any,
    save_name: str | Path,
    include_e: bool = True,
    include_f: bool = False,
    include_s: bool = False,
) -> None:
    """Write a trajectory object to an extxyz/ASE-compatible file."""
    n_frames = len(traj.atom_positions)
    energies = getattr(traj, "energies", [None] * n_frames)
    forces = getattr(traj, "forces", [None] * n_frames)
    stresses = getattr(traj, "stresses", [None] * n_frames)

    atoms_list = []
    for pos, cell, e, f, s in zip(traj.atom_positions, traj.cells, energies, forces, stresses):
        frame = traj.atoms.copy()
        frame.set_positions(pos)
        frame.set_cell(cell)
        frame.calc = SinglePointCalculator(
            frame,
            energy=e if (include_e and e is not None) else None,
            forces=np.array(f) if (include_f and f is not None) else None,
            stress=np.array(s) if (include_s and s is not None) else None,
        )
        atoms_list.append(frame)
    write(str(save_name), atoms_list)


def traj_to_info(
    traj_file: str | Path,
    include_e: bool = True,
    include_f: bool = False,
    include_s: bool = False,
) -> dict[str, list[Any]]:
    """Read an ASE trajectory file into pymatgen Structures and optional properties."""
    atoms_list = read(str(traj_file), index=":")
    adaptor = AseAtomsAdaptor()
    results: dict[str, list[Any]] = {
        "structures": [adaptor.get_structure(a) for a in atoms_list]
    }
    if include_e:
        results["energies"] = [a.get_potential_energy() for a in atoms_list]
    if include_f:
        results["forces"] = [a.get_forces().tolist() for a in atoms_list]
    if include_s:
        results["stresses"] = [a.get_stress().tolist() for a in atoms_list]
    return results


def read_channel_net(path: str | Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Read CCNB/CAVD NET interstitial site and periodic connection tables."""
    path = Path(path)
    sites, connections = [], []
    channel_id, dimension, section = None, None, None
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            fields = line.split()
            if not fields:
                continue
            if fields[0] in {"channeId", "channelId"}:
                channel_id, dimension, section = int(fields[1]), None, None
            elif fields[0] == "dimensionality":
                dimension = int(fields[1])
            elif "Interstitial table:" in line:
                section = "sites"
            elif "Connection table:" in line:
                section = "connections"
            elif section == "sites":
                if len(fields) != 6:
                    raise ValueError(f"Unexpected site row in {path}: {line.strip()}")
                sites.append(
                    {
                        "channel_id": channel_id,
                        "dimension": dimension,
                        "node_id": int(fields[0]),
                        "label": int(fields[1]),
                        "frac_coords": list(map(float, fields[2:5])),
                        "radius_A": float(fields[5]),
                    }
                )
            elif section == "connections":
                if len(fields) != 10:
                    raise ValueError(f"Unexpected connection row in {path}: {line.strip()}")
                connections.append(
                    {
                        "channel_id": channel_id,
                        "dimension": dimension,
                        "start": int(fields[0]),
                        "end": int(fields[1]),
                        "image": list(map(int, fields[2:5])),
                        "bottleneck_frac_coords": list(map(float, fields[5:8])),
                        "bottleneck_radius_A": float(fields[8]),
                        "length_A": float(fields[9]),
                    }
                )
    return sites, connections

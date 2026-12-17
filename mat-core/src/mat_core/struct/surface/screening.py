"""Geometry-only screening for slabs spanned by cell vectors a and b."""

from math import isfinite
from numbers import Integral, Real

import numpy as np
from ase import Atoms
from ase.data import atomic_numbers
from ase.neighborlist import neighbor_list


def _positive(value):
    if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value) or value <= 0:
        raise ValueError("Distances must be finite and positive in angstroms")
    return float(value)


def _detached(atoms, centers, refs, nearest, outward):
    normal = np.cross(*atoms.cell.array[:2])
    normal /= np.linalg.norm(normal)
    z = atoms.positions @ normal
    if atoms.pbc[2]:
        height = abs(atoms.cell[2] @ normal)
        mean = np.exp(2j * np.pi * z[refs] / height).mean()
        if abs(mean) < 1e-10:
            raise ValueError("Ambiguous reference slab center across periodic boundary")
        center = np.angle(mean) * height / (2 * np.pi)
        z = (z - center + height / 2) % height - height / 2
    bottom, top = z[refs].min(), z[refs].max()
    for k in centers:
        excess = max(z[k] - top, bottom - z[k])
        if excess > outward:
            distance = atoms.get_distances(k, refs, mic=True).min()
            if distance > nearest:
                yield {"atom_index_1based": int(k + 1), "element": atoms[k].symbol,
                       "nearest_A": float(distance), "outward_A": float(excess)}


def screen_surface(atoms, *, coordination=None, detachment=None, min_distance=None):
    """Return pass/review, reasons and one-based site evidence for an ASE slab.

    Supply mappings keyed by (center, neighbor) symbols. Coordination values
    are (strict cutoff in angstroms, minimum count), including periodic images.
    Detachment requires BOTH (nearest distance, outward displacement beyond
    the reference layer envelope) to exceed their thresholds in angstroms.
    With periodic c, assume one slab centered on its reference atoms, with
    vacuum opposite their circular mean. Missing centers are allowed. Missing
    references for present centers require review. No project rules are implied.
    """
    if not isinstance(atoms, Atoms):
        raise TypeError("Expected ase.Atoms")
    reasons, sites = [], []
    rules = []
    contact = _positive(min_distance) if min_distance is not None else None
    for kind, mapping in (("coordination", coordination), ("detachment", detachment)):
        for pair, (distance, limit) in (mapping or {}).items():
            if (not isinstance(pair, tuple) or len(pair) != 2 or pair[0] == pair[1]
                    or any(not atomic_numbers.get(s) for s in pair)):
                raise ValueError("Use a pair of distinct element symbols")
            if kind == "coordination":
                if isinstance(limit, bool) or not isinstance(limit, Integral) or limit < 1:
                    raise ValueError("Minimum coordination must be a positive integer")
            else:
                limit = _positive(limit)
            rules.append((kind, *pair, _positive(distance), limit))
    if not rules and contact is None:
        raise ValueError("Specify at least one screening rule")
    if (not len(atoms) or not np.isfinite(atoms.positions).all()
            or not np.isfinite(atoms.cell.array).all()
            or np.linalg.matrix_rank(atoms.cell.array) != 3):
        return dict(status="review", reasons=["invalid_geometry"], sites=[])
    cutoffs = [r[3] for r in rules if r[0] == "coordination"]
    if contact is not None:
        cutoffs.append(contact)
    if cutoffs:
        i, j, d = neighbor_list("ijd", atoms, max(cutoffs))
        if contact is not None and (d < contact).any():
            reasons.append("short_contact")
            idx = d.argmin()
            sites.append(dict(pair_1based=[int(i[idx]+1), int(j[idx]+1)],
                              distance_A=float(d[idx])))
    z = atoms.numbers
    for kind, element, ref, cutoff, limit in rules:
        centers = np.flatnonzero(z == atomic_numbers[element])
        if not len(centers):
            continue
        refs = np.flatnonzero(z == atomic_numbers[ref])
        if not len(refs):
            reasons.append(f"missing_{ref}")
            continue
        if kind == "coordination":
            counts = np.bincount(i[(z[j] == atomic_numbers[ref]) & (d < cutoff)],
                                 minlength=len(atoms))
            bad = centers[counts[centers] < limit]
            if len(bad):
                reasons.append(f"{element}_undercoordinated")
            for k in bad:
                sites.append(dict(atom_index_1based=int(k+1), element=element,
                                  neighbor=ref, count=int(counts[k]),
                                  cutoff_A=cutoff, required=int(limit)))
        else:
            try:
                detached = list(_detached(atoms, centers, refs, cutoff, limit))
            except ValueError:
                reasons.append("ambiguous_slab_geometry")
                continue
            if detached:
                reasons.append(f"{element}_detachment")
                sites.extend(dict(site, neighbor=ref) for site in detached)
    return dict(status="review" if reasons else "pass",
                reasons=list(dict.fromkeys(reasons)), sites=sites)

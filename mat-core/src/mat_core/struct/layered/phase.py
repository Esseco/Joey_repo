"""Layered oxide classification from local coordination and periodic slab registry."""

import numpy as np
from pymatgen.optimization.neighbors import find_points_in_spheres

STACKING_VERSION = "slab-registry-1"


def _neighbors(xyz, centers, radius, lattice):
    i, j, images, dist = find_points_in_spheres(
        xyz, centers, radius, np.ones(3, dtype=np.int64), lattice
    )
    return i, j, xyz[j] + images @ lattice - centers[i], dist


def _coordination(oxygen, mobile, lattice, normal):
    if not len(mobile):
        return []
    i, _, delta, dist = _neighbors(oxygen, mobile, 4.0, lattice)
    order = np.lexsort((dist, i))
    counts = np.bincount(i, minlength=len(mobile))
    valid = counts >= 6
    labels = np.full(len(mobile), "X")
    if valid.any():
        starts = (counts.cumsum() - counts)[valid]
        vec = delta[order[starts[:, None] + np.arange(6)]]
        x = lattice[0] / np.linalg.norm(lattice[0])
        upper = vec @ normal > 0
        phi = np.exp(3j * np.arctan2(vec @ np.cross(normal, x), vec @ x))
        corr = (phi * upper).mean(1) * (phi.conj() * ~upper).mean(1) * 4
        ok = (upper.sum(1) == 3) & (abs(corr) > 0.1)
        labels[valid] = np.where(
            ok & (corr.real > 0.25 * abs(corr)),
            "P",
            np.where(ok & (corr.real < -0.25 * abs(corr)), "O", "X"),
        )
    return labels.tolist()


def _registry(q, metal, oxygen, lattice, normal, tol):
    """Match the three projected sublattices (TM, upper O, lower O) across each gap."""
    height = lattice[2] @ normal
    z = q @ normal % height
    levels = np.sort(z[metal])
    gaps = np.diff(levels, append=levels[0] + height)
    threshold = np.clip(tol * 15, 0.75, 1.5)
    cuts = gaps > threshold
    if not cuts.any():
        return None
    # Use physical gaps so repeating the same cell cannot merge adjacent layers.
    origin = levels[gaps.argmax()] + gaps.max() / 2
    levels = np.sort((levels - origin) % height)
    means = np.array(
        [v.mean() for v in np.split(levels, np.where(np.diff(levels) > threshold)[0] + 1)]
    )
    spacing = np.diff(means, append=means[0] + height)
    if spacing.min() < 3.2:
        return None
    dz = ((z - origin)[:, None] - means + height / 2) % height - height / 2
    layer = np.abs(dz).argmin(axis=1)
    h = dz[np.arange(len(q)), layer]
    if np.any(abs(h[metal]) > 0.75) or np.any((abs(h[oxygen]) < 0.35) | (abs(h[oxygen]) >= min(2.1, spacing.min() / 2))):
        return None
    kind = np.where(metal, 0, np.where(h > 0, 1, 2))
    size = len(means)
    groups = layer * 3 + kind
    if not np.all(np.bincount(groups, minlength=size * 3) == metal.sum() / size):
        return None
    # Project the lower slab onto its upper neighbour, including the true c-axis shear.
    flat = q - h[:, None] * normal
    i, j, vec, dist = _neighbors(flat, flat + spacing[layer, None] * normal, 2.6, lattice)
    nearest = np.full((len(q), 3), np.inf)
    np.minimum.at(nearest, (i, kind[j]), dist)
    result = []
    for k in range(size):
        block = [nearest[groups == 3 * k + t] for t in range(3)]
        matrix = np.array([np.median(b, axis=0) for b in block])
        # For each upper site identify the closest lower sublattice.
        perm = tuple(int(t) for t in matrix.argmin(axis=0))
        # Prismatic slabs may have coincident upper/lower oxygen projections.
        if matrix[0, 0] < 0.35 and matrix[1:, 1:].max() < 0.35:
            result.append("P1")
            continue
        if len(set(perm)) != 3 or not np.isfinite(matrix).all():
            return []
        # Jahn-Teller shear can displace the two *outer* oxygen sheets.
        # Use them for permutation consistency but score the facing interfaces.
        if perm in ((0, 1, 2), (1, 2, 0)):
            d1 = matrix[0, 0]
            d3 = np.median([matrix[1, 0], matrix[0, 2]])
            if d1 + d3 < 1e-6:
                return []
            score = d1 / (d1 + d3)
            if (perm[0] == 0 and score > 0.25) or (perm[0] == 1 and score < 0.75):
                return []
        else:
            first, second = np.sort(matrix, axis=0)[:2]
            if np.any(first > second / 3) or np.any(second < 1e-6):
                return []
        if any(np.mean(b.argmin(1) == perm.index(t)) < 0.8 for t, b in enumerate(block)):
            return []
        result.append(perm)
    return result


def _period(sequence):
    # Compose mappings, requiring both the motif and the lateral registry to repeat.
    idx = (0, 1, 2)
    for step in range(1, 3 * len(sequence) + 1):
        idx = tuple(idx[t] for t in sequence[(step - 1) % len(sequence)])
        k = step % len(sequence)
        if idx == (0, 1, 2) and sequence[k:] + sequence[:k] == sequence:
            return step
    return None


def classify_layered_phase(structure, mobile_ion="Na", oxygen_symbol="O", layer_tol=0.08):
    """Use ab-parallel slabs. Report X for unresolved geometry, never count occupied Na planes."""
    lattice = np.ascontiguousarray(structure.lattice.matrix)
    n = np.cross(lattice[0], lattice[1])
    n /= np.linalg.norm(n)
    if n @ lattice[2] < 0:
        n = -n
    q = structure.cart_coords
    species = np.array([s.specie.symbol for s in structure])
    mobile, oxygen = species == mobile_ion, species == oxygen_symbol
    metal = ~(mobile | oxygen)
    sites = _coordination(q[oxygen], q[mobile], lattice, n) if oxygen.any() else []
    report = dict(
        phase="X",
        phase_with_layers="X",
        layers=0,
        site_types=sites,
        method=STACKING_VERSION,
        layer_types=[],
        reason="invalid_slab",
    )
    if not metal.any() or oxygen.sum() != 2 * metal.sum():
        return report
    keep = ~mobile
    seq = _registry(q[keep], metal[keep], oxygen[keep], lattice, n, layer_tol)
    if seq is None:
        return report
    if not seq:
        return dict(report, reason="ambiguous_registry")
    if "P1" in seq:
        if all(p == "P1" for p in seq) and sites and set(sites) == {"P"}:
            return dict(
                report,
                phase="P",
                phase_with_layers="P1",
                layers=1,
                layer_types=["P"] * len(seq),
                reason=None,
            )
        return dict(report, reason="ambiguous_registry")
    gaps = ["P" if p[2] == 1 else "O" for p in seq]
    period = _period(seq)
    base = "".join(sorted(set(gaps)))
    report.update(layer_types=gaps, registry=seq)
    if base == "OP" or period not in (1, 2, 3) or (base == "P" and period == 1):
        return dict(report, phase=base if base == "OP" else "X", reason="mixed_or_long_period")
    if sites and sites.count(base) / len(sites) < 0.8:
        return dict(report, reason="coordination_conflict")
    return dict(
        report,
        phase=base,
        phase_with_layers=f"{base}{period}",
        layers=period,
        reason=None,
    )

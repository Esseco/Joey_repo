import numpy as np
import pytest
from pymatgen.core import Structure

from mat_core.struct.layered.phase import classify_layered_phase


def slab(perm, mobile=False):
    # Three close-packed sites, ordered as Mn, top O, bottom O.
    xy = [(0, 0), (1 / 3, 2 / 3), (2 / 3, 1 / 3)]
    shift = xy[perm[0]]
    lattice = np.array([[2.9, 0, 0], [-1.45, 2.9 * np.sqrt(3) / 2, 0], [0, 0, 5.4]])
    species, coords = [], []
    order = (0, 1, 2)
    for k in range(3 if perm in [(1, 2, 0), (2, 0, 1)] else 2):
        for t, h in enumerate([0, 1, -1]):
            species.append("Mn" if not t else "O")
            coords.append([*xy[order[t]], k + h / 5.4])
        if mobile:
            species.append("Na")
            coords.append([*xy[order[2]], k + 0.5])
        order = tuple(order[t] for t in perm)
    if perm in [(1, 2, 0), (0, 1, 2)]:
        lattice[2] += shift[0] * lattice[0] + shift[1] * lattice[1]
        end = 4 if mobile else 3
        return Structure(lattice, species[:end], coords[:end])
    n = len(coords) // 3
    lattice[2] *= n
    coords = np.array(coords)
    coords[:, 2] /= n
    return Structure(lattice, species, coords)


@pytest.mark.parametrize(
    "perm,label",
    [
        ((0, 1, 2), "O1"),
        ((1, 2, 0), "O3"),
        ((2, 0, 1), "P3"),
        ((1, 0, 2), "O2"),
        ((0, 2, 1), "P2"),
    ],
)
def test_registry(perm, label):
    s = slab(perm)
    for repeat in (1, 3, 6):
        cell = s * [2, 1, repeat]
        cell.translate_sites(range(len(cell)), [0.11, 0.27, 0.9])
        assert classify_layered_phase(cell)["phase_with_layers"] == label


def test_sparse_and_sliding():
    s = slab((1, 2, 0), True) * [1, 1, 3]
    s.remove_sites([i for i, site in enumerate(s) if site.specie.symbol == "Na"][1:])
    assert classify_layered_phase(s)["phase_with_layers"] == "O3"
    s = slab((1, 2, 0))
    lat = s.lattice.matrix.copy()
    lat[2, :2] *= 0.5
    shifted = Structure(lat, s.species, s.cart_coords, coords_are_cartesian=True)
    assert classify_layered_phase(shifted)["phase_with_layers"] == "X"

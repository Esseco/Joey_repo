import json

import numpy as np
import pytest
from ase import Atoms

from mat_core.struct.surface import screen_surface


def test_periodic_images_and_strict_cutoff():
    a = Atoms('FeO', positions=[[0, 0, 5], [2, 0, 5]], cell=[4, 10, 20], pbc=True)
    assert screen_surface(a, coordination={('Fe', 'O'): (2.01, 2)})['status'] == 'pass'
    out = screen_surface(a, coordination={('Fe', 'O'): (2, 2)}, min_distance=2)
    assert out['reasons'] == ['Fe_undercoordinated']
    assert out['sites'][0]['count'] == 0
    assert out['sites'][0]['atom_index_1based'] == 1
    json.dumps(out, allow_nan=False)


@pytest.mark.parametrize('pbc', [True, False])
def test_both_faces_wrapping_and_rotation(pbc):
    a = Atoms('O2Li2', positions=[[2, 2, 9], [2, 2, 11], [2, 2, 5], [2, 2, 15]],
              cell=[12, 12, 20], pbc=[True, True, pbc])
    a.translate([0, 0, 10])
    a.wrap()
    a.rotate(37, 'x', rotate_cell=True)
    out = screen_surface(a, detachment={('Li', 'O'): (3.5, 2)})
    assert [s['atom_index_1based'] for s in out['sites']] == [3, 4]
    assert [s['outward_A'] for s in out['sites']] == pytest.approx([4, 4])
    for limits in [(4.1, 2), (3.5, 4.1)]:
        assert screen_surface(a, detachment={('Li', 'O'): limits})['status'] == 'pass'


def test_missing_species_invalid_geometry_and_short_contact():
    a = Atoms('Na2', positions=[[0, 0, 0], [0, 0, 0]], cell=[10]*3, pbc=True)
    assert screen_surface(a, coordination={('Fe', 'O'): (2.5, 4)})['status'] == 'pass'
    out = screen_surface(a, min_distance=1.5, detachment={('Na', 'O'): (3, 2)})
    assert out['reasons'] == ['short_contact', 'missing_O']
    assert sorted(out['sites'][0]['pair_1based']) == [1, 2]
    a.positions[0, 1] = np.nan
    assert screen_surface(a, min_distance=1)['status'] == 'review'


def test_combined_site_evidence():
    a = Atoms('FeNaO', positions=[[3, 3, 5], [3, 3, 11], [3, 3, 7]],
              cell=[12, 12, 24], pbc=True)
    out = screen_surface(a, coordination={('Fe','O'): (2.5, 4), ('Na','O'): (2.9, 3)},
                         detachment={('Na','O'): (3.5, 2)})
    assert out['reasons'] == ['Fe_undercoordinated','Na_undercoordinated','Na_detachment']
    assert [s['count'] for s in out['sites'][:2]] == [1, 0]


@pytest.mark.parametrize('options', [
    {}, {'min_distance': -1}, {'min_distance': float('nan')},
    {'coordination': {('C', 'O'): (2, 0)}}, {'coordination': {('Fe', 'O'): (2, 1.5)}},
    {'detachment': {('Xx', 'O'): (3.5, 2)}}, {'detachment': {('Na', 'O'): (3.5, -2)}},
])
def test_invalid_rules(options):
    with pytest.raises(ValueError):
        screen_surface(Atoms(), **options)

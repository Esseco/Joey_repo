import pytest
from scipy.interpolate import PchipInterpolator

from mat_core.struct.phasediagram import estimate_stability_capacity


def estimate(soc, energies, **options):
    return estimate_stability_capacity(
        soc, energies, ehcut_meV_per_atom=80, chemical_capacity_mAh_g=200, **options
    )


def test_pchip_preserves_disjoint_passing_windows_and_crossing_brackets():
    soc = [0, 20, 50, 70, 100]
    energies = [74, 79, 120, 75, 70]
    result = estimate(soc, energies)
    curve = PchipInterpolator(soc, energies)

    first, second = result.windows
    assert result.from_zero == first
    assert result.longest == second
    assert 20 < first.end_soc_percent < 50
    assert curve(first.end_soc_percent) == pytest.approx(80)
    assert first.end_bracket_percent == (20, 50)
    assert second.start_bracket_percent == (50, 70)
    assert 50 < second.start_soc_percent < 70
    assert curve(second.start_soc_percent) == pytest.approx(80)
    assert second.end_soc_percent == 100
    assert second.capacity_mAh_g == pytest.approx(2 * (100 - second.start_soc_percent))


def test_missing_samples_and_explicit_breaks_split_windows():
    result = estimate(
        [0, 10, 20, 30, 40, 70, 100],
        [60, 60, None, 60, 60, 60, 60],
        break_after_soc_percent=[30],
        max_gap_percent=25,
    )
    assert [(w.start_soc_percent, w.end_soc_percent) for w in result.windows] == [
        (0, 10), (30, 30), (40, 40), (70, 70), (100, 100)
    ]
    assert result.from_zero.capacity_mAh_g == 20


@pytest.mark.parametrize(
    ("energies", "expected"),
    [
        ([90, 80, 90], [(50, 50)]),
        ([90, 80, 80], [(50, 100)]),
        ([90, 90, 90], []),
        ([None, 70, 70], [(50, 100)]),
        ([70, 70, 70], [(0, 100)]),
    ],
)
def test_threshold_points_and_unsampled_or_failing_zero_soc(energies, expected):
    result = estimate([0, 50, 100], energies)
    assert [(w.start_soc_percent, w.end_soc_percent) for w in result.windows] == expected
    assert (result.from_zero is not None) == (energies[0] == 70)
    if expected:
        assert result.windows[0].start_bracket_percent is None
        assert result.windows[0].end_bracket_percent is None


def test_duplicate_soc_is_rejected():
    with pytest.raises(ValueError, match="strictly increasing"):
        estimate([0, 25, 25], [60, 65, 70])

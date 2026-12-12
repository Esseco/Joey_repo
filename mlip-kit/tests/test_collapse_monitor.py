"""Tests for MACE element_mean two-tier collapse assessment and monitor."""

import numpy as np
import pytest
from ase import Atoms

from mlip_kit.al.monitoring import (
    MACE_COLLAPSE_THRESHOLDS,
    CollapseDetected,
    assess_structure_collapse,
    mace_collapse_monitor_factory,
)


class _FakeCalculator:
    """Deterministic per-atom descriptor calculator driven by x-coordinates."""

    def get_descriptors(self, atoms, *, invariants_only=True, num_layers=-1):
        del invariants_only, num_layers
        pos = atoms.get_positions()
        # 8-dim descriptor per atom; shifting x by delta changes each atom's L1+L2 predictably.
        feats = np.zeros((len(atoms), 8), dtype=float)
        feats[:, 0] = pos[:, 0]
        feats[:, 1] = pos[:, 1] * 0.5
        return feats


def _make_pair(delta_x: float) -> tuple[Atoms, Atoms]:
    init = Atoms(
        "NaCoO2",
        positions=[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.0, 0.0, 0.0]],
        cell=[8.0, 8.0, 8.0],
        pbc=True,
    )
    final = init.copy()
    final.positions[:, 0] += delta_x
    return init, final


def test_two_tier_mace_collapse_thresholds_and_diagnostics():
    assert MACE_COLLAPSE_THRESHOLDS == {"initial_relax": 50.0, "hull_refresh": 20.0}
    calc = _FakeCalculator()

    # delta_x = 8.0 -> 3 elements * (L1=8) + L2=sqrt(3)*8 = 24 + 13.856 = 37.856
    # Passes tier 1 (initial_relax=50.0), flags collapsed on tier 2 (hull_refresh=20.0).
    init, mid = _make_pair(8.0)
    res_init = assess_structure_collapse(init, mid, calculator=calc, tier="initial_relax")
    assert res_init["status"] == "normal"
    assert res_init["collapsed"] is False
    assert res_init["threshold"] == 50.0
    assert res_init["metric"] == "mace_element_mean_l1_l2"
    assert res_init["elements"] == ["Co", "Na", "O"]
    assert res_init["vector_dim"] == 24
    assert "正常" in res_init["reason"]

    res_refresh = assess_structure_collapse(init, mid, calculator=calc, tier="hull_refresh")
    assert res_refresh["status"] == "collapsed"
    assert res_refresh["collapsed"] is True
    assert res_refresh["threshold"] == 20.0
    assert res_refresh["score"] == pytest.approx(res_init["score"])
    assert "崩塌" in res_refresh["reason"]

    # delta_x = 12.0 -> 3*12 + sqrt(3)*12 = 56.78 -> collapsed even on tier 1 (50.0).
    _, large = _make_pair(12.0)
    res_large = assess_structure_collapse(init, large, calculator=calc, tier="initial_relax")
    assert res_large["collapsed"] is True
    assert res_large["score"] > 50.0


def test_mace_collapse_monitor_factory_stops_on_exceeded_threshold():
    calc = _FakeCalculator()
    init, mid = _make_pair(8.0)

    mon_init = mace_collapse_monitor_factory(
        calculator=calc, tier="initial_relax", stop_on_extrapolation=True
    )(init)
    score = mon_init.check_final(mid)
    assert 20.0 < score < 50.0
    assert mon_init.failures == []

    mon_refresh = mace_collapse_monitor_factory(
        calculator=calc, tier="hull_refresh", stop_on_extrapolation=True
    )(init)
    with pytest.raises(CollapseDetected):
        mon_refresh.check_final(mid)
    assert len(mon_refresh.failures) == 1
    assert mon_refresh.failures[0]["threshold"] == 20.0

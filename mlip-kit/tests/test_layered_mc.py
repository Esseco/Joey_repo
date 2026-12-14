"""Protocol checks without weights or a scheduler."""

import math

import pytest

from mlip_kit.al.generators.mc import metropolis_accept
from mlip_kit.layered_mc.occupation_history import decode_snapshot, encode_snapshot, pack_occupation


def test_no_random_draw_for_deterministic_moves():
    def forbidden():
        pytest.fail("Unexpected RNG advance")

    assert metropolis_accept(-1, 300, forbidden) == (True, 1)
    assert metropolis_accept(0, 0, forbidden) == (True, 1)
    assert metropolis_accept(1, 0, forbidden) == (False, 0)


def test_layered_main_energy_and_rng(monkeypatch):
    pytest.importorskip("mat_core")
    from mlip_kit.layered_mc import LayeredOxide_MCOrderingClass

    runner = object.__new__(LayeredOxide_MCOrderingClass)
    runner.kb = 8.617333262145e-5
    runner.temperature = 300
    runner.main_model_index = 1
    runner.current_eval = {"energy_per_model_per_atom": [50, 0]}
    trial = {"energy_per_model_per_atom": [-50, 0.01]}
    prob = math.exp(-0.01 / (runner.kb * runner.temperature))
    monkeypatch.setattr("random.random", lambda: prob)
    assert runner._accept(trial) == (False, prob, 0.01)
    monkeypatch.setattr("random.random", lambda: prob / 2)
    assert runner._accept(trial) == (True, prob, 0.01)


def test_exact_occupancy_binary_roundtrip():
    rows = [pack_occupation(["Na", "Vac"]), pack_occupation(["Vac", "Na"])]
    assert rows == [b"\x01", b"\x02"]
    header, recovered = decode_snapshot(encode_snapshot("branch", 2, "layout", rows))
    assert header == {"scope": "branch", "site_count": 2, "basis": "layout"}
    assert recovered == rows

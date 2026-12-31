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
    runner.current_eval = {"n_atoms": 10, "energy_per_model_per_atom": [50, 0]}
    trial = {"n_atoms": 10, "energy_per_model_per_atom": [-50, 0.01]}
    prob = math.exp(-0.10 / (runner.kb * runner.temperature))
    monkeypatch.setattr("random.random", lambda: prob)
    assert runner._accept(trial) == (False, prob, 0.10)
    monkeypatch.setattr("random.random", lambda: prob / 2)
    assert runner._accept(trial) == (True, prob, 0.10)


@pytest.mark.parametrize("size", [1, 48, 188])
def test_layered_same_swap_cost_is_independent_of_cell_size(monkeypatch, size):
    pytest.importorskip("mat_core")
    from mlip_kit.layered_mc import LayeredOxide_MCOrderingClass

    runner = object.__new__(LayeredOxide_MCOrderingClass)
    runner.kb, runner.temperature, runner.main_model_index = 8.617333262145e-5, 300, 0
    runner.current_eval = {"n_atoms": size, "energy_per_model_per_atom": [-5.0]}
    trial = {"n_atoms": size, "energy_per_model_per_atom": [-5.0 + 0.1 / size]}
    monkeypatch.setattr("random.random", lambda: 0.5)
    accepted, probability, delta = runner._accept(trial)
    assert not accepted
    assert delta == pytest.approx(0.1)
    assert probability == pytest.approx(math.exp(-0.1 / (runner.kb * 300)))
    runner.current_eval, trial = trial, runner.current_eval
    assert runner._accept(trial) == pytest.approx((True, 1.0, -0.1))


@pytest.mark.parametrize("current,trial", [(None, 4), (4, None), (4, 5), (0, 0), (True, True), (3.5, 3.5)])
def test_layered_acceptance_rejects_invalid_swap_sizes(current, trial):
    pytest.importorskip("mat_core")
    from mlip_kit.layered_mc import LayeredOxide_MCOrderingClass

    runner = object.__new__(LayeredOxide_MCOrderingClass)
    runner.main_model_index = 0
    runner.current_eval = {"n_atoms": current, "energy_per_model_per_atom": [0]}
    with pytest.raises(ValueError, match="atom_count"):
        runner._accept({"n_atoms": trial, "energy_per_model_per_atom": [-1]})


def test_exact_occupancy_binary_roundtrip():
    rows = [pack_occupation(["Na", "Vac"]), pack_occupation(["Vac", "Na"])]
    assert rows == [b"\x01", b"\x02"]
    header, recovered = decode_snapshot(encode_snapshot("branch", 2, "layout", rows))
    assert header == {"scope": "branch", "site_count": 2, "basis": "layout"}
    assert recovered == rows

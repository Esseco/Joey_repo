import math
from collections import Counter
from itertools import combinations

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes
from ase.units import kB

from mlip_kit.layered_mc.equilibrium import (
    NaSampler,
    RelaxedNaModel,
    diagnose,
    integrate,
)


def test_joint_temperatures_preserve_exact_canonical_marginals():
    keys = list(combinations(range(5), 2))
    legal = [k for k in keys if k not in {(0, 1), (3, 4)}]
    calls = Counter()

    def energy(s):
        calls[s] += 1
        if s == (3, 4):
            return None
        return -100 + keys.index(s) * 0.012

    temps = (240, 620, 1400, math.inf)
    model = NaSampler(
        5,
        (2, 0),
        temps,
        energy,
        seed=23,
        exchange_every=2,
        allowed=lambda x: x != (0, 1),
    )
    counts = [Counter() for _ in temps]
    crossed = set()
    attempts = 0
    for rows in model.run(30000):
        assert sorted(r.walker for r in rows) == list(range(4))
        for r in rows:
            assert r.occupation in legal
            if r.step > 1000:
                counts[r.slot][r.occupation] += 1
            if r.exchanged:
                assert rows[r.partner].partner == r.slot
                crossed.add(r.slot)
            attempts += 1
    assert attempts == 120000 and crossed == set(range(4))
    assert calls == Counter(set(keys) - {(0, 1)})
    assert model.evaluations == 9 and model.hits > 50000
    for c, t in zip(counts, temps):
        p = np.exp(-np.array([keys.index(k) * 0.012 for k in legal]) / (kB * t))
        p /= p.sum()
        np.testing.assert_allclose([c[k] / 29000 for k in legal], p, atol=0.016, rtol=0)


def test_reject_stays_and_budget_no_half_sweep():
    a = NaSampler(
        2, (0,), [300], lambda s: 100 if s == (1,) else 0, seed=10, global_probability=0
    )
    rows = list(a.run(25))
    assert all(r.move == "rejected" and r.occupation == (0,) for (r,) in rows)
    assert a.hits == 24
    b = NaSampler(
        2,
        (0,),
        [300, 900],
        lambda s: 1,
        seed=1,
        max_evaluations=1,
        global_probability=0,
    )
    assert list(b.run(20)) == [] and b.stop_reason == "evaluation_budget"
    assert b.step == 0 and b.evaluations == 1
    with pytest.raises(RuntimeError):
        list(b.run(1))


def test_temperatures_exchange_every_attempt_and_chunks_match():
    def make():
        return NaSampler(
            3,
            (0,),
            [300, 500],
            lambda s: 0,
            starts=[(0,), (2,)],
            seed=32,
            exchange_every=1,
        )

    a = make()
    x = list(a.run(60))
    b = make()
    assert x == list(b.run(17)) + list(b.run(43))
    assert all(
        r.exchanged and r.walker == (r.slot + r.step) % 2 for rows in x for r in rows
    )
    assert a.stop_reason == "step_limit"
    c = NaSampler(3, (0,), [300, 500], lambda s: 0, seed=2, exchange_every=0)
    assert all(
        r.partner is None and r.slot == r.walker for rows in c.run(10) for r in rows
    )


@pytest.mark.parametrize("occ", [(), (0, 1)])
def test_endpoints(occ):
    a = NaSampler(2, occ, [300], lambda s: -13.0, seed=1)
    assert all(r.move == "self" and r.occupation == occ for (r,) in a.run(10))
    assert a.evaluations == 1


@pytest.mark.parametrize(
    "temps,occ",
    [
        ([0], (0,)),
        ([300, 300], ()),
        ([math.nan], ()),
        ([], ()),
        ([300], (0, 0)),
        ([300], (-1,)),
        ([300], (2,)),
    ],
)
def test_input(temps, occ):
    with pytest.raises(ValueError):
        NaSampler(2, occ, temps, lambda s: 0, seed=2)


def test_mixed_count_invalid_and_solver_failure_not_rejection():
    with pytest.raises(ValueError):
        NaSampler(2, (), [300, 500], lambda s: 0, seed=2, starts=[(), (0,)])
    a = NaSampler(
        2,
        (0,),
        [300],
        lambda s: 0 if s == (0,) else math.nan,
        seed=33,
        global_probability=0,
    )
    with pytest.raises(ValueError):
        list(a.run(2))
    assert a.stop_reason == "failed" and a.evaluations == 1


def test_free_energy_two_levels_and_offset():
    b = np.linspace(1 / (300 * kB), 0, 401)
    t = [1 / (kB * v) for v in b[:-1]] + [math.inf]
    u = -500 + 0.083 / (1 + np.exp(b * 0.083))
    f = integrate(t, u, log_states=math.log(2))
    for i, temp in enumerate(t[:-1]):
        assert abs(f[temp] - (-500 - np.log1p(np.exp(-b[i] * 0.083)) / b[i])) < 1.0e-6
    with pytest.raises(ValueError):
        integrate(t[:-1], u[:-1], log_states=0)


def test_stationary_stuck_and_drift():
    x = np.random.default_rng(987).standard_normal((4, 4000))
    d = diagnose(x, block=50)
    assert d.split_rhat < 1.01 and 0.006 < d.mcse < 0.011 and d.batch_ess > 9000
    x[0] += 4
    assert diagnose(x, block=50).split_rhat > 1.1
    assert diagnose(x * 0, block=50).batch_ess == 0


class Dummy(Calculator):
    implemented_properties = ["energy", "forces", "stress"]

    def calculate(self, atoms=None, properties=None, system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        self.results = {
            "energy": -4.0,
            "forces": np.zeros((len(atoms), 3)),
            "stress": np.zeros(6),
        }


def test_ase_host_identity_parent_and_cache(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    host = Atoms(
        "FeMnO2", positions=np.arange(12).reshape(4, 3) * 0.2, cell=[9] * 3, pbc=True
    )
    sites = [[0.2, 0.3, 0.6], [0.4, 0.3, 0.6], [0.6, 0.3, 0.6]]
    calc = Dummy()
    model = RelaxedNaModel(host, sites, calc, matches=lambda a, s: True)
    a = model.relax((0, 2))
    assert a.valid and a.atoms.get_chemical_symbols() == [
        "Fe",
        "Mn",
        "O",
        "O",
        "Na",
        "Na",
    ]
    a.atoms.set_cell([10] * 3, scale_atoms=True)
    a.atoms.positions[0, 0] += 0.1
    a.atoms.positions[5, 0] += 0.15
    trial = model.relax((1, 2), parent=a)
    assert trial.valid and np.array_equal(trial.atoms.numbers[:4], host.numbers)
    assert trial.atoms.positions[0, 0] == 0.1
    assert trial.atoms.positions[4, 0] == 4
    assert trial.atoms.positions[5, 0] == pytest.approx(6.15)
    assert model.relax((1, 2)).atoms.positions[0, 0] == 0.0
    assert a.atoms.positions[4, 0] == pytest.approx(2.0)
    sampler = NaSampler(model.n_sites, (0, 2), [300, 800, 1600], model, seed=33)
    list(sampler.run(75))
    assert (
        sampler.evaluations == 3 and host.calc is None and not list(tmp_path.iterdir())
    )
    reject = RelaxedNaModel(host, sites, calc, matches=lambda a, s: False)
    assert reject((1, 2)) is None
    with pytest.raises(ValueError):
        reject.relax((1, 2), parent=a)
    with pytest.raises(ValueError):
        RelaxedNaModel(host, [sites[0], sites[0]], calc, matches=lambda a, s: True)


def test_balanced_binary_does_not_require_folded_variance():
    rng = np.random.default_rng(284)
    chains = np.array([rng.permutation([0, 1] * 1000) for _ in range(4)])
    d = diagnose(chains, block=40)
    assert d.split_rhat < 1.01 and 0 < d.mcse < 0.02 and d.batch_ess > 1000


def test_global_proposals_cross_separated_components():
    allowed = {(0, 2), (1, 3)}

    def run(prob):
        a = NaSampler(
            4,
            (0, 2),
            [300, 900],
            lambda s: 0,
            seed=782,
            allowed=allowed.__contains__,
            global_probability=prob,
        )
        rows = [row[0] for row in a.run(4000)]
        assert all(r.occupation in allowed for r in rows)
        return np.mean([r.occupation == (1, 3) for r in rows])

    assert run(0) == 0
    assert abs(run(0.4) - 0.5) < 0.08


def test_ase_moved_ion_and_optimizer_failure(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    class Shift(Dummy):
        def calculate(self, atoms=None, properties=None, system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            self.results["forces"][-1, 0] = 4.0 - atoms.positions[-1, 0]

    host = Atoms("FeMn", positions=[[0, 0, 0], [0, 0, 1]], cell=[10] * 3, pbc=True)
    sites = [[0.2, 0.3, 0.4], [0.4, 0.3, 0.4]]
    model = RelaxedNaModel(
        host, sites, Shift(), matches=lambda *_: True, relax_cell=False
    )
    assert model((0,)) is None
    assert model((1,)) == -4.0
    bad = RelaxedNaModel(
        host, sites, Shift(), matches=lambda *_: True, steps=0, relax_cell=False
    )
    with pytest.raises(RuntimeError, match="Unconverged"):
        bad((0,))
    assert not list(tmp_path.iterdir())


def test_precision_requires_all_and_distinct_checkpoints():
    from mlip_kit.layered_mc.equilibrium import PrecisionStop

    rng = np.random.default_rng(1)
    a = rng.normal(size=(4, 4500))
    good = diagnose(a[:, :3000], block=20)
    bad = diagnose(a[:, :3500] * 0, block=20)

    def reports(n):
        s = diagnose(a[:, :n], block=20)
        return {"energy": s, "layer": s}

    rule = PrecisionStop({"energy": 0.1, "layer": 0.1}, consecutive=2)
    ok = {"energy": good, "layer": good}
    assert not rule.check(3000, ok)
    with pytest.raises(ValueError):
        rule.check(3000, ok)
    with pytest.raises(ValueError):
        rule.check(3100, {"energy": good})
    with pytest.raises(ValueError, match="new complete block"):
        rule.check(3010, reports(3010))
    assert not rule.check(3500, {"energy": reports(3500)["energy"], "layer": bad})
    assert not rule.check(4000, reports(4000))
    assert rule.check(4500, reports(4500))


def test_integrate_constant_spectrum():
    # Eight legal labelled masks, uniform energy.
    f = integrate([300, 800, math.inf], [-3.5] * 3, log_states=math.log(8))
    for t, y in f.items():
        assert y == pytest.approx(-3.5 - kB * t * math.log(8))

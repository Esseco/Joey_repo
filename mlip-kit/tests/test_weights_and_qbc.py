"""Tests for weight functions and QBC committee evaluator."""

from __future__ import annotations

import numpy as np
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes

from mlip_kit.al.qbc import CommitteeEvaluator
from mlip_kit.al.feature_weights import (
    CallableWeight,
    CompositeWeight,
    DistanceToLabeledWeight,
    GaussianKDEWeight,
    QBCWeight,
)


class _DummyCalc(Calculator):
    implemented_properties = ["energy", "forces", "stress"]

    def __init__(self, scale: float) -> None:
        super().__init__()
        self.scale = scale

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        n = len(atoms)
        self.results = {
            "energy": self.scale * n,
            "forces": np.full((n, 3), self.scale),
            "stress": np.full(6, self.scale * 0.1),
        }


def test_qbc_committee_metrics() -> None:
    atoms = Atoms("Cu2", positions=[[0, 0, 0], [0, 0, 2.5]], cell=[10, 10, 10], pbc=True)
    evaluator = CommitteeEvaluator([_DummyCalc(1.0), _DummyCalc(3.0)])
    res = evaluator.evaluate(atoms, include_stress=True)

    assert res.n_atoms == 2
    assert res.energy_mean_per_atom == 2.0
    assert res.energy_std_per_atom == 1.0
    assert res.force_std_mean > 0
    assert res.force_std_max == res.force_std_mean
    assert res.stress_std is not None

    df = evaluator.evaluate_batch([atoms, atoms], ids=["a", "b"])
    assert list(df.index) == ["a", "b"]
    assert "energy_std_per_atom" in df.columns
    assert "force_std_max" in df.columns
    np.testing.assert_allclose(df[["liu_u0", "liu_u1", "liu_u2"]], np.sqrt(3))

    weighted = CommitteeEvaluator([_DummyCalc(1.0), _DummyCalc(3.0)], force_rmse=[1.0, 3.0])
    weighted_result = weighted.evaluate(atoms)
    np.testing.assert_allclose([weighted_result.liu_u0, weighted_result.liu_u1], np.sqrt(3))
    np.testing.assert_allclose(weighted_result.liu_u2, 1.5)


def test_composite_weight_preserves_all_components() -> None:
    rng = np.random.default_rng(0)
    feats = rng.normal(size=(12, 4))
    lab = rng.normal(size=(3, 4))
    ids = [f"s_{i}" for i in range(12)]

    atoms = Atoms("Cu2", positions=[[0, 0, 0], [0, 0, 2.5]], cell=[10, 10, 10], pbc=True)
    qbc_df = CommitteeEvaluator([_DummyCalc(1.0), _DummyCalc(2.0)]).evaluate_batch(
        [atoms] * 12, ids=ids
    )

    custom = CallableWeight(lambda x, **kw: np.arange(1, len(x) + 1, dtype=float), name="rank_w")
    comp = CompositeWeight(
        [
            (GaussianKDEWeight(mode="inverse"), 1.0),
            (DistanceToLabeledWeight(), 1.0),
            (QBCWeight(metric="force_std_max"), 1.0),
            (custom, 1.0),
        ]
    )
    out = comp(feats, ids=ids, labeled_features=lab, qbc_df=qbc_df)
    df = out.to_dataframe()
    assert len(df) == 12
    for expected in ["kde_density", "dist_to_labeled", "qbc_force_std_max", "rank_w", "total_weight"]:
        assert expected in df.columns

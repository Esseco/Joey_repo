"""Tests for end-to-end ActiveLearningPipeline and featurizer caching."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from ase import Atoms
from ase.build import bulk
from ase.calculators.emt import EMT

from mlip_kit.al import (
    ActiveLearningPipeline,
    BaseFeaturizer,
    CommitteeEvaluator,
    DistanceToLabeledWeight,
    KMeansPlusPlusSampler,
    PerturbGenerator,
)


class _SimplePositionFeaturizer(BaseFeaturizer):
    name = "dummy_pos"

    def extract_atomic(self, atoms: Atoms) -> np.ndarray:
        return np.asarray(atoms.get_positions(), dtype=float)


def test_pipeline_end_to_end_and_export(tmp_path: Path) -> None:
    cu = bulk("Cu", "fcc", a=3.6, cubic=True)
    featurizer = _SimplePositionFeaturizer()

    # Verify .npz cache round-trip
    cache_file = tmp_path / "feats.npz"
    fs1 = featurizer.featurize([cu], ids=["cu_0"], cache_path=cache_file)
    assert cache_file.exists()
    fs2 = featurizer.featurize([cu], ids=["cu_0"], cache_path=cache_file)
    assert np.allclose(fs1.features, fs2.features)

    pipeline = ActiveLearningPipeline(
        featurizer=featurizer,
        generator=PerturbGenerator(frames_per_parent=6, atom_displacement=0.08, min_distance=1.5),
        qbc_evaluator=CommitteeEvaluator([EMT(), EMT()]),
        weight_fn=DistanceToLabeledWeight(),
        sampler=KMeansPlusPlusSampler(mode="fps"),
    )

    out_dir = tmp_path / "al_out"
    res = pipeline.run([cu], labeled_structures=[cu], n_select=3, output_dir=out_dir)

    assert len(res.selection.selected_ids) == 3
    assert len(res.selection.all_weights_df) == 6
    assert "energy_std_per_atom" in res.selection.all_weights_df.columns
    assert (out_dir / "selected.extxyz").exists()
    assert (out_dir / "weights_all.csv").exists()
    assert (out_dir / "qbc.csv").exists()

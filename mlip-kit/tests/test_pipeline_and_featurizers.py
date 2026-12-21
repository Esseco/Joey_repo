"""Tests for end-to-end ActiveLearningPipeline and featurizer caching."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import pytest
from ase import Atoms
from ase.build import bulk
from ase.calculators.emt import EMT

from mlip_kit.al import (
    ActiveLearningPipeline,
    BaseFeaturizer,
    CallableWeight,
    CommitteeEvaluator,
    DIRECTSampler,
    DistanceToLabeledWeight,
    FPSSampler,
    MACEFeaturizer,
    KMeansPlusPlusSampler,
    PerturbGenerator,
    SamplingBatch,
)


class _SimplePositionFeaturizer(BaseFeaturizer):
    name = "dummy_pos"

    def extract_atomic(self, atoms: Atoms) -> np.ndarray:
        return np.asarray(atoms.get_positions(), dtype=float)


class _DescriptorCalculator:
    def __init__(self) -> None:
        self.calls = 0

    def get_descriptors(self, atoms: Atoms, *, invariants_only: bool, num_layers: int) -> np.ndarray:
        assert invariants_only and num_layers == -1
        self.calls += 1
        return atoms.positions[:, :2]


def test_mace_element_mean_pools_by_symbol_with_missing_elements() -> None:
    featurizer = MACEFeaturizer(calculator=_DescriptorCalculator())
    mixed = Atoms("ONaO", positions=[[3, 5, 0], [9, 11, 0], [7, 9, 0]])
    oxygen = Atoms("O", positions=[[2, 4, 0]])
    missing = float(np.float32(1e11))

    features = featurizer.featurize([mixed, oxygen], keep_atomic=True)

    np.testing.assert_array_equal(features.features, [[9, 11, 5, 7], [missing, missing, 2, 4]])
    np.testing.assert_array_equal(features.atomic_features[0], [[3, 5], [9, 11], [7, 9]])
    np.testing.assert_allclose(featurizer.extract_structure(mixed, aggregation="mean"), [19 / 3, 25 / 3])


def test_mace_pipeline_aligns_elements_and_rebuilds_legacy_cache() -> None:
    calculator = _DescriptorCalculator()
    featurizer = MACEFeaturizer(calculator=calculator)
    pipeline = ActiveLearningPipeline(
        featurizer=featurizer,
        weight_fn=DistanceToLabeledWeight(),
        sampler=FPSSampler(),
    )
    candidates = [Atoms("O"), Atoms("O", positions=[[2, 4, 0]])]
    labeled = [Atoms("NaO")]
    with TemporaryDirectory() as directory:
        cache = Path(directory) / "features.npz"
        featurizer.featurize(
            candidates, ids=["cand_00000", "cand_00001"], aggregation="mean", cache_path=cache
        )
        result = pipeline.run(candidates, labeled_structures=labeled, n_select=1, cache_path=cache)
        calls = calculator.calls
        cached = pipeline.run(candidates, labeled_structures=labeled, n_select=1, cache_path=cache)
        assert calculator.calls == calls + len(labeled)
        np.testing.assert_array_equal(cached.features.features, result.features.features)
        assert cached.selection.selected_ids == result.selection.selected_ids
        assert result.features.features.shape == (2, 4)
        assert result.features.element_order == ("Na", "O")
        assert np.all(result.features.features[:, :2] == float(np.float32(1e11)))
        assert np.all(result.selection.all_weights_df["dist_to_labeled"] > 1e11)
        legacy = pipeline.run(candidates, n_select=1, aggregation="mean", cache_path=cache)
        assert legacy.features.features.shape == (2, 2)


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


def test_pipeline_exports_round_with_no_qbc_eligible_candidates(tmp_path: Path) -> None:
    cu = bulk("Cu", "fcc", a=3.6, cubic=True)
    pipeline = ActiveLearningPipeline(
        featurizer=_SimplePositionFeaturizer(),
        qbc_evaluator=CommitteeEvaluator([EMT(), EMT()]),
        sampler=KMeansPlusPlusSampler(qbc_thresholds_mev=(3, 30)),
    )

    res = pipeline.run([cu], n_select=3, output_dir=tmp_path)
    assert res.selection.selected_ids == []
    assert not res.selection.all_weights_df["qbc_eligible"].any()
    assert (tmp_path / "selected.extxyz").stat().st_size == 0


def _candidate(sid: str, x: float) -> Atoms:
    return Atoms("Cu", positions=[[x, 0, 0]], info={"id": sid})


def test_batched_min_count_accepts_low_weights_then_leaves_trigger_for_next_batch() -> None:
    sampler = KMeansPlusPlusSampler(mode="fps")
    weights = {"first": 1.0, "minimum": 0.2, "trigger": 0.3, "high": 0.9}
    pipeline = ActiveLearningPipeline(
        featurizer=_SimplePositionFeaturizer(),
        weight_fn=CallableWeight(lambda features, *, ids, **kwargs: [weights[sid] for sid in ids]),
    )
    result = pipeline.run_batched(
        [
            _candidate("first", 0), _candidate("minimum", 10),
            _candidate("trigger", 5), _candidate("high", 1),
        ],
        batches=[
            SamplingBatch(sampler, min_count=2, max_count=4, min_weight=0.6),
            SamplingBatch(sampler, max_count=1),
        ],
    )

    first, second = result.batches
    assert first.selected_ids == ["first", "minimum"]
    assert first.stop_reason == "min_weight"
    assert first.trigger_id == "trigger"
    assert first.trigger_weight == 0.3
    assert second.selected_ids == ["trigger"]
    assert second.stop_reason == "max_count"
    assert second.selected_structures[0].info["id"] == "trigger"
    assert result.remaining_ids == ["high"]


def test_batched_excludes_existing_structures_and_uses_both_reference_sets() -> None:
    sampler = KMeansPlusPlusSampler(mode="fps")
    pipeline = ActiveLearningPipeline(featurizer=_SimplePositionFeaturizer(), sampler=sampler)
    result = pipeline.run_batched(
        [
            _candidate("copy", 0), _candidate("historical", -50), _candidate("far", 10),
            _candidate("middle", 5), _candidate("near-first", 9), _candidate("near-existing", 2),
        ],
        labeled_structures=[Atoms("Cu"), _candidate("historical", 0)],
        batches=[SamplingBatch(sampler, max_count=1), SamplingBatch(sampler, max_count=1)],
    )

    assert [batch.selected_ids for batch in result.batches] == [["far"], ["middle"]]
    assert result.remaining_ids == ["near-first", "near-existing"]


def test_batched_direct_can_stop_at_first_proposal_and_leave_it_available() -> None:
    direct = DIRECTSampler(scaler="none", n_components=None)
    pipeline = ActiveLearningPipeline(featurizer=_SimplePositionFeaturizer(), sampler=direct)
    result = pipeline.run_batched(
        [_candidate("only", 1)],
        batches=[SamplingBatch(direct, min_weight=1.1), SamplingBatch(direct, min_weight=1)],
    )

    assert result.batches[0].selected_ids == []
    assert result.batches[0].trigger_id == "only"
    assert result.batches[1].selected_ids == ["only"]
    assert result.remaining_ids == []


def test_batched_min_count_respects_exhaustion_and_validates_limits() -> None:
    sampler = KMeansPlusPlusSampler(mode="fps")
    with pytest.raises(ValueError, match="min_count"):
        SamplingBatch(sampler, min_count=2, max_count=1)

    pipeline = ActiveLearningPipeline(featurizer=_SimplePositionFeaturizer(), sampler=sampler)
    result = pipeline.run_batched(
        [_candidate("only", 1)],
        batches=[SamplingBatch(sampler, min_count=2, min_weight=1.1), SamplingBatch(sampler)],
    )

    assert result.batches[0].selected_ids == ["only"]
    assert result.batches[1].selected_ids == []
    assert [batch.stop_reason for batch in result.batches] == ["exhausted", "exhausted"]


def test_batched_direct_can_filter_by_previous_picks_without_removing_filtered_points() -> None:
    kmeans = KMeansPlusPlusSampler(mode="fps")
    direct = DIRECTSampler(scaler="none", n_components=None)
    pipeline = ActiveLearningPipeline(featurizer=_SimplePositionFeaturizer())
    result = pipeline.run_batched(
        [_candidate("first", 10), _candidate("near-first", 9), _candidate("middle", 5)],
        labeled_structures=[Atoms("Cu")],
        batches=[
            SamplingBatch(kmeans, max_count=1),
            SamplingBatch(direct, min_count=2, min_reference_distance=2),
            SamplingBatch(direct, max_count=1),
        ],
    )

    assert [batch.selected_ids for batch in result.batches] == [["first"], ["middle"], ["near-first"]]
    assert result.batches[1].stop_reason == "exhausted"


@pytest.mark.parametrize("sampler", [FPSSampler(), KMeansPlusPlusSampler(mode="fps")])
def test_force_stop_checks_next_nominee_after_minimum(sampler):
    class Committee:
        def evaluate_batch(self, atoms, *, ids, **kwargs):
            return pd.DataFrame({
                "force_std_mean": [0.001, 0.010, 0.009, 0.050],
                "force_std_max": [0.020, 0.020, 0.015, 0.060],
            }, index=ids).iloc[::-1]

    pipeline = ActiveLearningPipeline(
        featurizer=_SimplePositionFeaturizer(), qbc_evaluator=Committee(),
    )
    atoms = [_candidate(k, x) for k, x in zip("abcd", (0, 10, 5, 1))]
    result = pipeline.run_batched(atoms, batches=[
        SamplingBatch(sampler, min_count=1, min_force_std_mev_a=10),
        SamplingBatch(sampler, min_force_std_mev_a=10, force_metric="force_std_max"),
    ])
    first, second = result.batches
    assert first.selected_ids == ["a", "b"]
    assert first.stop_reason == "min_force_std_mev_a"
    assert first.trigger_id == "c"
    assert first.trigger_force_std_mev_a == pytest.approx(9)
    assert first.trigger_weight == 1
    assert second.selected_ids == ["c", "d"]
    assert second.stop_reason == "exhausted"


def test_force_stop_requires_raw_uncertainty():
    sampler = FPSSampler()
    pipeline = ActiveLearningPipeline(featurizer=_SimplePositionFeaturizer())
    with pytest.raises(ValueError, match="force_std_mean"):
        pipeline.run_batched([_candidate("a", 0)], batches=[
            SamplingBatch(sampler, min_force_std_mev_a=10),
        ])
    for value in (-1, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="min_force_std_mev_a"):
            SamplingBatch(sampler, min_force_std_mev_a=value)


def test_fps_callback_stops_during_selection_after_100():
    pool = {str(i): [i] for i in range(105)}
    force = {str(i): 1 if i < 100 else 10 if i == 100 else 9 for i in range(105)}
    calls = []

    def stop(sid, count):
        calls.append(sid)
        return count >= 100 and force[sid] < 10

    result = FPSSampler(distance_power=0).select(
        pool, weights={k: 105 - int(k) for k in pool}, n_select=None, stop_before=stop,
    )
    assert result.selected_ids == list(pool)[:101]
    assert calls == list(pool)[:102]
    assert result.extra["trigger_id"] == "101"
    assert not result.all_weights_df.loc["101", "selected"]

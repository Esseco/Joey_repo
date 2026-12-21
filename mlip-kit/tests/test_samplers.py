"""Tests for DIRECT, FPS, and k-means++ samplers (including labeled & pinned points)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mlip_kit.al.samplers import DIRECTSampler, FPSSampler, KMeansPlusPlusSampler


def _make_pool(n: int = 30, dim: int = 4, seed: int = 7) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    return {f"c_{i:03d}": rng.normal(size=dim) for i in range(n)}


def test_fps_respects_labeled_and_pinned() -> None:
    cands = {
        "c_0": np.array([0.0, 0.0]),
        "c_1": np.array([0.1, 0.0]),
        "c_2": np.array([5.0, 0.0]),
        "c_3": np.array([10.0, 0.0]),
    }
    labeled = {"l_0": np.array([0.0, 0.0])}
    res = FPSSampler(weighted=False).select(cands, labeled=labeled, pinned=["c_1"], n_select=2)

    assert res.selected_ids[0] == "c_1"
    assert res.selected_ids[1] == "c_3"
    assert len(res.all_weights_df) == 4
    assert bool(res.all_weights_df.loc["c_1", "pinned"]) is True
    assert bool(res.all_weights_df.loc["c_3", "selected"]) is True
    assert bool(res.all_weights_df.loc["c_0", "selected"]) is False


def test_kmeans_pp_modes() -> None:
    pool = _make_pool(25, 4)
    res_fps = KMeansPlusPlusSampler(mode="fps").select(pool, n_select=5)
    res_prob_a = KMeansPlusPlusSampler(mode="probabilistic", random_state=123).select(pool, n_select=5)
    res_prob_b = KMeansPlusPlusSampler(mode="probabilistic", random_state=123).select(pool, n_select=5)

    assert len(res_fps.selected_ids) == 5
    assert len(set(res_fps.selected_ids)) == 5
    assert res_prob_a.selected_ids == res_prob_b.selected_ids
    assert set(res_prob_a.all_weights_df.index) == set(pool.keys())


@pytest.mark.parametrize("mode", ["fps", "probabilistic"])
def test_kmeans_pp_stops_when_qbc_eligible_candidates_run_out(mode: str) -> None:
    pool = _make_pool(4)
    pinned, low, energy_boundary, force_boundary = pool
    qbc_df = pd.DataFrame(
        {
            "energy_std_per_atom": [0.0, 0.002, 0.003, 0.002],
            "force_std_max": [0.0, 0.029, 0.001, 0.030],
        },
        index=list(pool),
    ).iloc[::-1]
    sampler = KMeansPlusPlusSampler(mode=mode, random_state=123, qbc_thresholds_mev=(3, 30))

    res = sampler.select(pool, pinned=[pinned], n_select=4, qbc_df=qbc_df)
    assert res.selected_ids[0] == pinned
    assert set(res.selected_ids[1:]) == {energy_boundary, force_boundary}
    assert len(res.all_weights_df) == 4
    assert not res.all_weights_df.loc[low, "qbc_eligible"]
    assert not res.all_weights_df.loc[pinned, "qbc_eligible"]
    assert len(sampler.select(pool, n_select=1, qbc_df=qbc_df).selected_ids) == 1


def test_direct_outputs_cluster_info_for_all_candidates() -> None:
    c1 = np.random.default_rng(1).normal(loc=0.0, scale=0.05, size=(10, 3))
    c2 = np.random.default_rng(2).normal(loc=10.0, scale=0.05, size=(10, 3))
    pts = np.vstack([c1, c2])
    pool = {f"p_{i:02d}": pts[i] for i in range(len(pts))}

    res = DIRECTSampler(scaler="none", n_components=None, threshold=1.0).select(pool)
    assert res.extra["n_clusters"] == 2
    assert len(res.selected_ids) == 2
    assert "cluster_id" in res.all_weights_df.columns
    assert "cluster_size" in res.all_weights_df.columns
    assert set(res.all_weights_df["cluster_size"].unique()) == {10}


def test_invalid_pinned_raises() -> None:
    pool = _make_pool(5, 2)
    with pytest.raises(KeyError):
        FPSSampler().select(pool, pinned=["missing_id"], n_select=2)


@pytest.mark.parametrize("factory", [FPSSampler, lambda **kw: KMeansPlusPlusSampler(mode="fps", **kw)])
def test_weight_fps_distance_power(factory):
    pool = {"near": np.array([0.2]), "far": np.array([0.6]), "dup": np.array([0.0])}
    kwargs = dict(labeled={"ref": np.zeros(1)}, weights={"near": 0.9, "far": 0.2, "dup": 1.0})

    def pick(**options):
        return factory(**options).select(pool, n_select=1, **kwargs).selected_ids

    assert pick() == pick(distance_power=2) == ["far"]
    assert pick(distance_power=1) == pick(distance_power=0.5) == ["near"]
    assert pick(distance_power=0) == ["dup"]
    for power in (0, 0.5, 1, 2):
        result = factory(distance_power=power).select(pool, n_select=1, **kwargs)
        scores = result.all_weights_df["weighted_score"]
        assert scores["near"] == pytest.approx(0.9 * 0.2**power)
        assert scores["dup"] == (1.0 if power == 0 else 0.0)
        assert scores.idxmax() == result.selected_ids[0]
    # The first pick creates a reference for the remaining candidates.
    assert factory(distance_power=1).select(
        pool, weights=kwargs["weights"], n_select=2
    ).selected_ids == ["dup", "near"]


@pytest.mark.parametrize("power", [-1, np.nan, np.inf, True, "1"])
def test_weight_fps_invalid_distance_power(power):
    for sampler in (FPSSampler, KMeansPlusPlusSampler):
        with pytest.raises(ValueError, match="distance_power"):
            sampler(distance_power=power)


@pytest.mark.parametrize("distances", [(2.0, 3.0), (0.2, 0.3)])
def test_extreme_distance_power_preserves_fps_and_probabilities(distances):
    pool = {name: np.array([distance]) for name, distance in zip(("near", "far"), distances)}
    kwargs = dict(labeled={"ref": np.zeros(1)}, n_select=1)
    fps = FPSSampler(distance_power=1024).select(pool, **kwargs)
    assert fps.selected_ids == ["far"]
    assert fps.all_weights_df["relative_weighted_score"].idxmax() == "far"
    for seed in range(5):
        sampler = KMeansPlusPlusSampler(mode="probabilistic", random_state=seed, distance_power=1024)
        assert sampler.select(pool, **kwargs).selected_ids == ["far"]


def test_distance_selection_scores_for_integer_inputs():
    from mlip_kit.al.samplers.base import distance_selection_scores

    scores = distance_selection_scores(np.array([1, 1]), np.array([2, 3]), 1024)
    assert np.all(np.isfinite(scores)) and scores[1] > scores[0]
    with pytest.raises(ValueError, match="distance_power"):
        distance_selection_scores(np.ones(2), np.ones(2), -1)


def test_weight_sum_at_rounding_boundary_is_finite():
    from mlip_kit.al.samplers.base import distance_selection_scores

    weights = np.full(3, np.finfo(float).max / 3)
    scores = distance_selection_scores(weights, np.ones(3), 0)
    assert np.isfinite(scores.sum())
    np.testing.assert_allclose(scores / scores.sum(), np.full(3, 1 / 3))


def test_probabilistic_distance_power_handles_overflowing_weight_sum():
    pool = {"zero": np.array([0.0]), "a": np.array([1.0]), "b": np.array([2.0])}
    weights = {"zero": 0.0, "a": 1.0e308, "b": 1.0e308}
    for seed in range(5):
        sampler = KMeansPlusPlusSampler(mode="probabilistic", random_state=seed, distance_power=0)
        assert sampler.select(pool, weights=weights, n_select=1).selected_ids != ["zero"]

"""Tests for DIRECT, FPS, and k-means++ samplers (including labeled & pinned points)."""

from __future__ import annotations

import numpy as np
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

"""Standard DIRECT sampler (Scaler -> PCA -> Birch clustering)."""

from __future__ import annotations

from collections.abc import Hashable, Mapping, Sequence
from typing import Any

import numpy as np
from sklearn.cluster import Birch
from sklearn.decomposition import PCA
from sklearn.preprocessing import RobustScaler, StandardScaler

from mlip_kit.al.feature_weights.base import WeightOutput

from .base import BaseSampler, SelectionResult, nearest_distances


class DIRECTSampler(BaseSampler):
    """Standard DIRECT sampling via feature scaling, PCA, and Birch clustering.

    For each Birch cluster, the candidate closest to the cluster centroid is
    selected. ``all_weights_df`` records ``cluster_id`` and ``cluster_size`` for
    every candidate in feature space.
    """

    def __init__(
        self,
        *,
        scaler: str = "standard",
        n_components: int | float | None = 0.95,
        threshold: float = 0.5,
        branching_factor: int = 50,
        chunk_size: int = 512,
    ) -> None:
        super().__init__(chunk_size=chunk_size)
        if scaler not in {"standard", "robust", "none"}:
            raise ValueError("scaler must be 'standard', 'robust', or 'none'")
        self.scaler = scaler
        self.n_components = n_components
        self.threshold = threshold
        self.branching_factor = branching_factor

    def _transform_pca(self, points: np.ndarray) -> np.ndarray:
        if points.shape[0] <= 1:
            return points
        if self.scaler == "standard":
            scaled = StandardScaler().fit_transform(points)
        elif self.scaler == "robust":
            scaled = RobustScaler().fit_transform(points)
        else:
            scaled = points

        n_samples, n_features = scaled.shape
        if self.n_components is None:
            return scaled
        if isinstance(self.n_components, int) and self.n_components >= min(n_samples, n_features):
            return scaled
        pca = PCA(n_components=self.n_components)
        return pca.fit_transform(scaled)

    def select(
        self,
        candidates: Mapping[Hashable, Any],
        *,
        labeled: Mapping[Hashable, Any] | None = None,
        pinned: Sequence[Hashable] | None = None,
        weights: Mapping[Hashable, float] | WeightOutput | None = None,
        n_select: int | None = None,
    ) -> SelectionResult:
        prep = self._prepare(candidates, labeled=labeled, pinned=pinned, weights=weights)
        n = len(prep.candidate_ids)
        if n == 0:
            df = self._build_weights_df(prep, [])
            return SelectionResult(selected_ids=[], pinned_ids=[], all_weights_df=df)

        reduced = self._transform_pca(prep.candidate_points)
        birch = Birch(
            n_clusters=None,
            threshold=self.threshold,
            branching_factor=self.branching_factor,
        )
        labels = birch.fit_predict(reduced)
        unique_labels, counts = np.unique(labels, return_counts=True)
        count_map = {int(lbl): int(cnt) for lbl, cnt in zip(unique_labels, counts)}
        cluster_sizes = np.asarray([count_map[int(lbl)] for lbl in labels], dtype=int)

        # Pick representative closest to each cluster centroid (ordered by descending cluster size).
        cluster_reps: list[int] = []
        for lbl in unique_labels[np.argsort(-counts)]:
            members = np.where(labels == lbl)[0]
            centroid = np.mean(reduced[members], axis=0)
            dists = np.linalg.norm(reduced[members] - centroid, axis=1)
            rep_idx = int(members[int(np.argmin(dists))])
            cluster_reps.append(rep_idx)

        chosen: list[int] = []
        chosen_set: set[int] = set()
        for idx in prep.pinned_indices:
            if n_select is not None and len(chosen) >= n_select:
                break
            if idx not in chosen_set:
                chosen.append(idx)
                chosen_set.add(idx)

        for idx in cluster_reps:
            if n_select is not None and len(chosen) >= n_select:
                break
            if idx not in chosen_set:
                chosen.append(idx)
                chosen_set.add(idx)

        # If user explicitly requested more points than Birch clusters, fill by cluster size / weight.
        if n_select is not None and len(chosen) < min(n_select, n):
            remaining = [i for i in range(n) if i not in chosen_set]
            remaining.sort(key=lambda i: (-prep.weights[i], -cluster_sizes[i]))
            for idx in remaining:
                if len(chosen) >= n_select:
                    break
                chosen.append(idx)
                chosen_set.add(idx)

        initial_nearest = nearest_distances(prep.candidate_points, prep.labeled_points, self.chunk_size)
        df = self._build_weights_df(
            prep,
            chosen,
            initial_nearest=initial_nearest,
            extra_columns={"cluster_id": labels, "cluster_size": cluster_sizes},
        )
        selected_ids = [prep.candidate_ids[i] for i in chosen]
        pinned_ids = [prep.candidate_ids[i] for i in prep.pinned_indices]
        return SelectionResult(
            selected_ids=selected_ids,
            pinned_ids=pinned_ids,
            all_weights_df=df,
            extra={"n_clusters": int(len(unique_labels))},
        )

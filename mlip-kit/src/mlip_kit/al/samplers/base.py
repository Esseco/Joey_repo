"""Shared base classes, input preparation, and distance helpers for samplers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from mlip_kit.al.feature_weights.base import WeightOutput


@dataclass
class SelectionResult:
    """Sampling outcome plus full-pool weight/distance diagnostics."""

    selected_ids: list[str]
    pinned_ids: list[str]
    all_weights_df: pd.DataFrame
    extra: dict[str, Any] = field(default_factory=dict)

    def save_weights(self, path: str | Path) -> Path:
        """Persist ``all_weights_df`` to CSV or Parquet based on suffix."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.suffix.lower() == ".parquet":
            self.all_weights_df.to_parquet(target)
        else:
            self.all_weights_df.to_csv(target)
        return target


@dataclass
class _PreparedInputs:
    candidate_ids: list[str]
    candidate_points: np.ndarray
    labeled_points: np.ndarray
    weights: np.ndarray
    weight_components: dict[str, np.ndarray]
    pinned_indices: list[int]


def _extract_vector(value: Any, label: str) -> np.ndarray:
    raw = value.get("features") if isinstance(value, Mapping) else value
    if raw is None:
        raise ValueError(f"{label} has no 'features' entry")
    vec = np.asarray(raw, dtype=float)
    if vec.ndim != 1 or vec.size == 0:
        raise ValueError(f"{label} features must be a non-empty 1-D vector")
    if not np.all(np.isfinite(vec)):
        raise ValueError(f"{label} features contain NaN or inf")
    return vec


def _stack_mapping(items: Mapping[Hashable, Any] | None, label: str) -> tuple[list[str], np.ndarray]:
    if items is None:
        return [], np.empty((0, 0), dtype=float)
    if not isinstance(items, Mapping):
        raise TypeError(f"{label} must be a mapping of id -> feature vector")
    ids = [str(k) for k in items.keys()]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{label} contains duplicate IDs after string conversion")
    if not ids:
        return [], np.empty((0, 0), dtype=float)
    vecs = [_extract_vector(v, f"{label}[{k!r}]") for k, v in items.items()]
    dims = {v.size for v in vecs}
    if len(dims) > 1:
        raise ValueError(f"{label} has inconsistent feature dimensions: {sorted(dims)}")
    return ids, np.vstack(vecs)


def nearest_distances(points: np.ndarray, reference: np.ndarray, chunk_size: int = 512) -> np.ndarray:
    """Compute nearest Euclidean distance from each row of ``points`` to ``reference``."""
    n = points.shape[0]
    if reference.shape[0] == 0:
        return np.full(n, np.inf, dtype=float)
    out = np.empty(n, dtype=float)
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        out[start:end] = np.min(cdist(points[start:end], reference, metric="euclidean"), axis=1)
    return out


def update_nearest(points: np.ndarray, nearest: np.ndarray, picked_idx: int) -> None:
    """Update running nearest-distance vector in-place after selecting ``picked_idx``."""
    dists = np.linalg.norm(points - points[picked_idx], axis=1)
    np.minimum(nearest, dists, out=nearest)


def validate_distance_power(power: float) -> float:
    """Zero ranks by weight alone. Negative powers are undefined at duplicates."""
    if isinstance(power, (bool, np.bool_)) or not isinstance(power, (int, float, np.integer, np.floating)):
        raise ValueError("distance_power must be a finite non-negative number")
    if not np.isfinite(power) or power < 0:
        raise ValueError("distance_power must be a finite non-negative number")
    return float(power)


def _distance_scores(weights: np.ndarray, distances: np.ndarray, power: float) -> np.ndarray:
    """Without references (infinite distance), rank by weight alone."""
    if power == 0 or np.all(np.isinf(distances)):
        return weights
    return weights * (distances ** power)


def select_u_indices(
    points: np.ndarray,
    weights: np.ndarray,
    reference: np.ndarray,
    n_select: int,
    *,
    method: str,
    distance_power: float = 2.0,
    rng: np.random.Generator | None = None,
    chunk_size: int = 512,
    pinned_indices: Sequence[int] = (),
    eligible_indices: Sequence[int] | None = None,
    stop_before: Callable[[int, int], bool] | None = None,
) -> tuple[list[int], np.ndarray]:
    """Shared weighted distance-based selection (``probabilistic`` or ``fps``).

    Returns ``(selected_indices, initial_nearest_distances)``.
    """
    n = points.shape[0]
    if n == 0 or n_select <= 0:
        return [], nearest_distances(points, reference, chunk_size)

    nearest = nearest_distances(points, reference, chunk_size)
    initial_nearest = nearest.copy()

    chosen: list[int] = []
    chosen_set: set[int] = set()

    for idx in pinned_indices:
        if len(chosen) >= n_select:
            break
        if idx not in chosen_set:
            chosen.append(idx)
            chosen_set.add(idx)
            update_nearest(points, nearest, idx)

    eligible = range(n) if eligible_indices is None else eligible_indices
    while len(chosen) < n_select:
        available = [i for i in eligible if i not in chosen_set]
        if not available:
            break
        avail_arr = np.asarray(available, dtype=int)

        scores = _distance_scores(weights[avail_arr], nearest[avail_arr], distance_power)

        if method == "fps":
            best_pos = int(np.argmax(scores))
            picked = int(avail_arr[best_pos])
        elif method == "probabilistic":
            assert rng is not None
            total = float(np.sum(scores))
            if total <= 0 or not np.isfinite(total):
                picked = int(rng.choice(avail_arr))
            else:
                probs = scores / total
                picked = int(rng.choice(avail_arr, p=probs))
        else:
            raise ValueError(f"Unsupported method: {method!r}")

        if stop_before is not None and stop_before(picked, len(chosen)):
            break
        chosen.append(picked)
        chosen_set.add(picked)
        update_nearest(points, nearest, picked)

    return chosen, initial_nearest


class BaseSampler(ABC):
    """Unified sampler interface supporting ``labeled`` reference points and ``pinned`` picks."""

    def __init__(self, *, chunk_size: int = 512) -> None:
        self.chunk_size = chunk_size

    def _prepare(
        self,
        candidates: Mapping[Hashable, Any],
        *,
        labeled: Mapping[Hashable, Any] | None = None,
        pinned: Sequence[Hashable] | None = None,
        weights: Mapping[Hashable, float] | WeightOutput | None = None,
    ) -> _PreparedInputs:
        cand_ids, cand_pts = _stack_mapping(candidates, "candidates")
        lab_ids, lab_pts = _stack_mapping(labeled, "labeled")
        if lab_pts.size > 0 and cand_pts.size > 0 and lab_pts.shape[1] != cand_pts.shape[1]:
            raise ValueError(
                f"Feature dimension mismatch: candidates={cand_pts.shape[1]}, labeled={lab_pts.shape[1]}"
            )

        id_to_idx = {sid: i for i, sid in enumerate(cand_ids)}
        pinned_indices: list[int] = []
        if pinned is not None:
            for p in pinned:
                ps = str(p)
                if ps not in id_to_idx:
                    raise KeyError(f"Pinned ID {ps!r} not found in candidates")
                idx = id_to_idx[ps]
                if idx not in pinned_indices:
                    pinned_indices.append(idx)

        components: dict[str, np.ndarray] = {}
        if weights is None:
            w_arr = np.ones(len(cand_ids), dtype=float)
        elif isinstance(weights, WeightOutput):
            w_map = weights.to_mapping()
            w_arr = np.asarray([w_map[sid] for sid in cand_ids], dtype=float)
            # Align component arrays to candidate order.
            df = weights.to_dataframe().loc[cand_ids]
            for col in df.columns:
                if col != "total_weight":
                    components[col] = df[col].to_numpy(dtype=float)
        else:
            w_arr = np.asarray([float(weights[sid]) for sid in cand_ids], dtype=float)

        if np.any(w_arr < 0) or not np.all(np.isfinite(w_arr)):
            raise ValueError("weights must be finite and non-negative")

        return _PreparedInputs(
            candidate_ids=cand_ids,
            candidate_points=cand_pts,
            labeled_points=lab_pts,
            weights=w_arr,
            weight_components=components,
            pinned_indices=pinned_indices,
        )

    @abstractmethod
    def select(
        self,
        candidates: Mapping[Hashable, Any],
        *,
        labeled: Mapping[Hashable, Any] | None = None,
        pinned: Sequence[Hashable] | None = None,
        weights: Mapping[Hashable, float] | WeightOutput | None = None,
        n_select: int | None = 10,
    ) -> SelectionResult:
        """Select candidate IDs and return full-pool diagnostics."""

    @staticmethod
    def _build_weights_df(
        prepared: _PreparedInputs,
        selected_indices: Sequence[int],
        initial_nearest: np.ndarray | None = None,
        extra_columns: Mapping[str, np.ndarray] | None = None,
        distance_power: float = 2.0,
        effective_weights: np.ndarray | None = None,
    ) -> pd.DataFrame:
        n = len(prepared.candidate_ids)
        selected_flag = np.zeros(n, dtype=bool)
        selection_order = np.full(n, -1, dtype=int)
        for order, idx in enumerate(selected_indices):
            selected_flag[idx] = True
            selection_order[idx] = order

        pinned_flag = np.zeros(n, dtype=bool)
        for idx in prepared.pinned_indices:
            pinned_flag[idx] = True

        data: dict[str, Any] = {"id": prepared.candidate_ids}
        for col, vals in prepared.weight_components.items():
            data[col] = vals
        data["weight"] = prepared.weights
        if initial_nearest is not None:
            data["dist_to_labeled"] = initial_nearest
            data["weighted_score"] = _distance_scores(
                prepared.weights if effective_weights is None else effective_weights,
                initial_nearest,
                distance_power,
            )
        if extra_columns:
            for col, vals in extra_columns.items():
                data[col] = vals
        data["pinned"] = pinned_flag
        data["selected"] = selected_flag
        data["selection_order"] = selection_order
        return pd.DataFrame(data).set_index("id")

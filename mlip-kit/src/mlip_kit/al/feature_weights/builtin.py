"""Built-in weight functions (KDE density, distance-to-labeled, QBC, composite)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import gaussian_kde

from .base import WeightFunction, WeightOutput


def _normalize(values: np.ndarray, mode: str) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if arr.size == 0 or mode == "none":
        return arr
    if mode == "max":
        vmax = float(np.max(arr))
        return arr / vmax if vmax > 0 else np.ones_like(arr)
    if mode == "sum":
        vsum = float(np.sum(arr))
        return arr / vsum if vsum > 0 else np.full_like(arr, 1.0 / arr.size)
    if mode == "minmax":
        vmin, vmax = float(np.min(arr)), float(np.max(arr))
        return (arr - vmin) / (vmax - vmin) if vmax > vmin else np.ones_like(arr)
    raise ValueError(f"Unsupported normalization mode: {mode!r}")


class UniformWeight(WeightFunction):
    """Assign equal weight ``1.0`` to every candidate."""

    name = "uniform"

    def __call__(
        self,
        features: np.ndarray,
        *,
        ids: Sequence[str],
        labeled_features: np.ndarray | None = None,
        qbc_df: pd.DataFrame | None = None,
        metadata: Sequence[dict[str, Any]] | None = None,
    ) -> WeightOutput:
        ones = np.ones(len(ids), dtype=float)
        return WeightOutput(ids=[str(x) for x in ids], total_weights=ones, components={"uniform": ones})


class GaussianKDEWeight(WeightFunction):
    """Feature-space Gaussian KDE weight (``inverse`` upweights sparse regions, ``direct`` upweights dense)."""

    name = "kde"

    def __init__(
        self,
        *,
        mode: str = "inverse",
        bandwidth: str | float = "scott",
        normalize: str = "max",
        eps: float = 1e-12,
    ) -> None:
        if mode not in {"inverse", "direct"}:
            raise ValueError("mode must be 'inverse' or 'direct'")
        self.mode = mode
        self.bandwidth = bandwidth
        self.normalize = normalize
        self.eps = eps

    def __call__(
        self,
        features: np.ndarray,
        *,
        ids: Sequence[str],
        labeled_features: np.ndarray | None = None,
        qbc_df: pd.DataFrame | None = None,
        metadata: Sequence[dict[str, Any]] | None = None,
    ) -> WeightOutput:
        pts = np.asarray(features, dtype=float)
        n = pts.shape[0]
        if n == 0:
            empty = np.empty(0, dtype=float)
            return WeightOutput(ids=[], total_weights=empty, components={"kde_density": empty})

        # Handle degenerate low-rank / small-sample cases gracefully.
        if n <= pts.shape[1]:
            density = np.ones(n, dtype=float)
        else:
            try:
                kde = gaussian_kde(pts.T, bw_method=self.bandwidth)
                density = np.asarray(kde(pts.T), dtype=float)
            except np.linalg.LinAlgError:
                density = np.ones(n, dtype=float)

        raw = 1.0 / np.maximum(density, self.eps) if self.mode == "inverse" else density
        weights = _normalize(raw, self.normalize)
        return WeightOutput(
            ids=[str(x) for x in ids],
            total_weights=weights,
            components={"kde_density": density, f"kde_{self.mode}_weight": weights},
        )


class DistanceToLabeledWeight(WeightFunction):
    """Weight proportional to ``(nearest Euclidean distance to labeled_features) ** power``."""

    name = "distance_to_labeled"

    def __init__(self, *, power: float = 1.0, normalize: str = "max", chunk_size: int = 512) -> None:
        self.power = power
        self.normalize = normalize
        self.chunk_size = chunk_size

    def __call__(
        self,
        features: np.ndarray,
        *,
        ids: Sequence[str],
        labeled_features: np.ndarray | None = None,
        qbc_df: pd.DataFrame | None = None,
        metadata: Sequence[dict[str, Any]] | None = None,
    ) -> WeightOutput:
        pts = np.asarray(features, dtype=float)
        n = pts.shape[0]
        if labeled_features is None or len(labeled_features) == 0:
            ones = np.ones(n, dtype=float)
            return WeightOutput(
                ids=[str(x) for x in ids],
                total_weights=ones,
                components={"dist_to_labeled": np.full(n, np.inf)},
            )

        ref = np.asarray(labeled_features, dtype=float)
        dists = np.empty(n, dtype=float)
        for start in range(0, n, self.chunk_size):
            end = min(start + self.chunk_size, n)
            dists[start:end] = np.min(cdist(pts[start:end], ref, metric="euclidean"), axis=1)

        weights = _normalize(np.power(dists, self.power), self.normalize)
        return WeightOutput(
            ids=[str(x) for x in ids],
            total_weights=weights,
            components={"dist_to_labeled": dists, "dist_weight": weights},
        )


class QBCWeight(WeightFunction):
    """Extract a QBC uncertainty column from ``qbc_df`` as candidate weights."""

    name = "qbc"

    def __init__(
        self,
        *,
        metric: str = "force_std_max",
        power: float = 1.0,
        normalize: str = "max",
    ) -> None:
        self.metric = metric
        self.power = power
        self.normalize = normalize

    def __call__(
        self,
        features: np.ndarray,
        *,
        ids: Sequence[str],
        labeled_features: np.ndarray | None = None,
        qbc_df: pd.DataFrame | None = None,
        metadata: Sequence[dict[str, Any]] | None = None,
    ) -> WeightOutput:
        if qbc_df is None:
            raise ValueError("QBCWeight requires qbc_df")
        if self.metric not in qbc_df.columns:
            raise KeyError(f"Metric {self.metric!r} not found in qbc_df columns {list(qbc_df.columns)}")
        aligned = qbc_df.loc[list(ids), self.metric].to_numpy(dtype=float)
        weights = _normalize(np.power(np.maximum(aligned, 0.0), self.power), self.normalize)
        return WeightOutput(
            ids=[str(x) for x in ids],
            total_weights=weights,
            components={f"qbc_{self.metric}": aligned, "qbc_weight": weights},
        )


class CompositeWeight(WeightFunction):
    """Combine multiple ``WeightFunction`` terms by weighted ``product`` or ``sum``."""

    name = "composite"

    def __init__(
        self,
        terms: Sequence[tuple[WeightFunction, float]],
        *,
        combine: str = "product",
        normalize: str = "max",
    ) -> None:
        if not terms:
            raise ValueError("terms must not be empty")
        if combine not in {"product", "sum"}:
            raise ValueError("combine must be 'product' or 'sum'")
        self.terms = list(terms)
        self.combine = combine
        self.normalize = normalize

    def __call__(
        self,
        features: np.ndarray,
        *,
        ids: Sequence[str],
        labeled_features: np.ndarray | None = None,
        qbc_df: pd.DataFrame | None = None,
        metadata: Sequence[dict[str, Any]] | None = None,
    ) -> WeightOutput:
        all_components: dict[str, np.ndarray] = {}
        acc = (
            np.ones(len(ids), dtype=float)
            if self.combine == "product"
            else np.zeros(len(ids), dtype=float)
        )

        for idx, (fn, factor) in enumerate(self.terms):
            out = fn(
                features,
                ids=ids,
                labeled_features=labeled_features,
                qbc_df=qbc_df,
                metadata=metadata,
            )
            for key, val in out.components.items():
                col_name = key if key not in all_components else f"{key}_{idx}"
                all_components[col_name] = val
            if self.combine == "product":
                acc = acc * np.power(out.total_weights, factor)
            else:
                acc = acc + factor * out.total_weights

        total = _normalize(acc, self.normalize)
        return WeightOutput(ids=[str(x) for x in ids], total_weights=total, components=all_components)

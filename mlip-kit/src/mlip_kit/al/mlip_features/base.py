"""Base abstractions and caching utilities for MLIP feature extraction."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from ase import Atoms
from ase.io import read

_AGGREGATIONS = frozenset({"mean", "sum", "mean_std"})


def load_atoms(item: Atoms | str | Path) -> Atoms:
    """Return an ``Atoms`` copy from an ``Atoms`` instance or structure file."""
    if isinstance(item, Atoms):
        return item.copy()
    return read(str(item), index=0)


def aggregate_atomic_features(atomic_feats: np.ndarray, mode: str = "mean") -> np.ndarray:
    """Aggregate per-atom feature matrix ``(n_atoms, dim)`` into one 1-D structure vector."""
    arr = np.asarray(atomic_feats, dtype=float)
    if arr.ndim == 1:
        return arr
    if arr.ndim != 2 or arr.shape[0] == 0:
        raise ValueError(f"Expected 2-D non-empty atomic features, got shape {arr.shape}")
    if mode not in _AGGREGATIONS:
        raise ValueError(f"aggregation must be one of {sorted(_AGGREGATIONS)}, got {mode!r}")
    if mode == "mean":
        return np.mean(arr, axis=0)
    if mode == "sum":
        return np.sum(arr, axis=0)
    return np.concatenate([np.mean(arr, axis=0), np.std(arr, axis=0)])


@dataclass
class FeatureSet:
    """Container for extracted structure-level (and optional atomic-level) features."""

    ids: list[str]
    features: np.ndarray
    atomic_features: list[np.ndarray] | None = None
    metadata: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.features = np.asarray(self.features, dtype=float)
        if self.features.ndim != 2:
            raise ValueError(f"features must be 2-D, got shape {self.features.shape}")
        if len(self.ids) != self.features.shape[0]:
            raise ValueError("ids length must match features rows")
        if not np.all(np.isfinite(self.features)):
            raise ValueError("features contain NaN or inf")

    def to_mapping(self) -> dict[str, np.ndarray]:
        """Return ``{id: 1D feature vector}`` mapping for samplers."""
        return {sid: self.features[idx] for idx, sid in enumerate(self.ids)}

    def save_npz(self, path: str | Path) -> Path:
        """Persist structure features and IDs to a compressed ``.npz`` file."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            target,
            ids=np.asarray(self.ids, dtype=str),
            features=self.features,
        )
        return target

    @classmethod
    def load_npz(cls, path: str | Path) -> FeatureSet:
        """Load a previously saved ``FeatureSet`` from ``.npz``."""
        data = np.load(str(path), allow_pickle=False)
        ids = [str(x) for x in data["ids"].tolist()]
        return cls(ids=ids, features=np.asarray(data["features"], dtype=float))


class BaseFeaturizer(ABC):
    """Abstract base class for MLIP structure/atomic featurizers."""

    name: str = "base"

    @abstractmethod
    def extract_atomic(self, atoms: Atoms) -> np.ndarray:
        """Return per-atom features of shape ``(n_atoms, dim)`` for one structure."""

    def extract_structure(self, atoms: Atoms, aggregation: str = "mean") -> np.ndarray:
        """Return a 1-D structure-level feature vector."""
        return aggregate_atomic_features(self.extract_atomic(atoms), mode=aggregation)

    def featurize(
        self,
        structures: Sequence[Atoms | str | Path],
        *,
        ids: Sequence[str] | None = None,
        aggregation: str = "mean",
        keep_atomic: bool = False,
        cache_path: str | Path | None = None,
    ) -> FeatureSet:
        """Extract features for a sequence of structures, with optional ``.npz`` cache."""
        if cache_path is not None and not keep_atomic and Path(cache_path).exists():
            return FeatureSet.load_npz(cache_path)

        n_items = len(structures)
        if ids is None:
            resolved_ids = [f"struct_{i:05d}" for i in range(n_items)]
        else:
            resolved_ids = [str(x) for x in ids]
            if len(resolved_ids) != n_items:
                raise ValueError("ids length must match structures length")
            if len(set(resolved_ids)) != n_items:
                raise ValueError("ids must be unique")

        struct_vectors: list[np.ndarray] = []
        atomic_list: list[np.ndarray] | None = [] if keep_atomic else None
        meta_list: list[dict[str, Any]] = []

        for item in structures:
            atoms = load_atoms(item)
            if keep_atomic:
                atomic = np.asarray(self.extract_atomic(atoms), dtype=float)
                atomic_list.append(atomic)  # type: ignore[union-attr]
                vec = aggregate_atomic_features(atomic, mode=aggregation)
            else:
                vec = self.extract_structure(atoms, aggregation=aggregation)
            struct_vectors.append(vec)
            meta_list.append(dict(atoms.info))

        feature_matrix = np.vstack(struct_vectors) if struct_vectors else np.empty((0, 0))
        feature_set = FeatureSet(
            ids=resolved_ids,
            features=feature_matrix,
            atomic_features=atomic_list,
            metadata=meta_list,
        )
        if cache_path is not None:
            feature_set.save_npz(cache_path)
        return feature_set

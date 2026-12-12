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


def get_element_order(structures: Sequence[Atoms]) -> tuple[str, ...]:
    return tuple(sorted({symbol for atoms in structures for symbol in atoms.symbols}))


def _element_means(atoms: Atoms, atomic: np.ndarray, elements: tuple[str, ...]) -> np.ndarray:
    if atomic.ndim != 2 or atomic.shape[0] != len(atoms) or not len(atoms) or not atomic.shape[1]:
        raise ValueError(f"Expected one non-empty descriptor per atom, got shape {atomic.shape}")
    symbols = np.asarray(atoms.get_chemical_symbols())
    # Match MACE replay FPS: missing elements dominate distances across element sets.
    blocks = np.full((len(elements), atomic.shape[1]), 1e11, dtype=np.float32)
    for index, element in enumerate(elements):
        mask = symbols == element
        if np.any(mask):
            blocks[index] = atomic[mask].mean(axis=0)
    return blocks.ravel()


@dataclass
class FeatureSet:
    """Container for extracted structure-level (and optional atomic-level) features."""

    ids: list[str]
    features: np.ndarray
    atomic_features: list[np.ndarray] | None = None
    metadata: list[dict[str, Any]] = field(default_factory=list)
    element_order: tuple[str, ...] | None = None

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
        arrays = {"ids": np.asarray(self.ids, dtype=str), "features": self.features}
        if self.element_order is not None:
            arrays["element_order"] = np.asarray(self.element_order, dtype=str)
        np.savez_compressed(target, **arrays)
        return target

    @classmethod
    def load_npz(cls, path: str | Path) -> FeatureSet:
        """Load a previously saved ``FeatureSet`` from ``.npz``."""
        with np.load(str(path), allow_pickle=False) as data:
            ids = [str(x) for x in data["ids"].tolist()]
            elements = tuple(data["element_order"].tolist()) if "element_order" in data else None
            return cls(ids=ids, features=data["features"], element_order=elements)


class BaseFeaturizer(ABC):
    """Abstract base class for MLIP structure/atomic featurizers."""

    name: str = "base"
    default_aggregation: str = "mean"

    @abstractmethod
    def extract_atomic(self, atoms: Atoms) -> np.ndarray:
        """Return per-atom features of shape ``(n_atoms, dim)`` for one structure."""

    def extract_structure(self, atoms: Atoms, aggregation: str | None = None) -> np.ndarray:
        """Return a 1-D structure-level feature vector."""
        if aggregation is None:
            aggregation = self.default_aggregation
        if aggregation == "element_mean":
            return _element_means(atoms, self.extract_atomic(atoms), get_element_order([atoms]))
        return aggregate_atomic_features(self.extract_atomic(atoms), mode=aggregation)

    def featurize(
        self,
        structures: Sequence[Atoms | str | Path],
        *,
        ids: Sequence[str] | None = None,
        aggregation: str | None = None,
        keep_atomic: bool = False,
        cache_path: str | Path | None = None,
        element_order: tuple[str, ...] | None = None,
    ) -> FeatureSet:
        """Extract features, using a shared element order for ``element_mean`` if supplied."""
        if aggregation is None:
            aggregation = self.default_aggregation
        loaded_structures: list[Atoms] | None = None
        if aggregation == "element_mean":
            loaded_structures = [load_atoms(item) for item in structures]
            present = get_element_order(loaded_structures)
            if element_order is None:
                element_order = present
            elif len(set(element_order)) != len(element_order) or not set(present).issubset(element_order):
                raise ValueError("element_order must include every element in the structures without duplicates")
        elif element_order is not None:
            raise ValueError("element_order requires aggregation='element_mean'")

        n_items = len(structures)
        if ids is None:
            resolved_ids = [f"struct_{i:05d}" for i in range(n_items)]
        else:
            resolved_ids = [str(x) for x in ids]
            if len(resolved_ids) != n_items:
                raise ValueError("ids length must match structures length")
            if len(set(resolved_ids)) != n_items:
                raise ValueError("ids must be unique")

        if cache_path is not None and not keep_atomic and Path(cache_path).exists():
            cached = FeatureSet.load_npz(cache_path)
            if cached.element_order == element_order and cached.ids == resolved_ids:
                if loaded_structures is not None:
                    cached.metadata = [dict(atoms.info) for atoms in loaded_structures]
                return cached

        struct_vectors: list[np.ndarray] = []
        atomic_list: list[np.ndarray] | None = [] if keep_atomic else None
        meta_list: list[dict[str, Any]] = []

        atoms_iter = loaded_structures if loaded_structures is not None else (load_atoms(item) for item in structures)
        for atoms in atoms_iter:
            if element_order is not None:
                atomic = np.asarray(self.extract_atomic(atoms), dtype=float)
                if atomic_list is not None:
                    atomic_list.append(atomic)
                vec = _element_means(atoms, atomic, element_order)
            elif atomic_list is not None:
                atomic = np.asarray(self.extract_atomic(atoms), dtype=float)
                atomic_list.append(atomic)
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
            element_order=element_order,
        )
        if cache_path is not None:
            feature_set.save_npz(cache_path)
        return feature_set

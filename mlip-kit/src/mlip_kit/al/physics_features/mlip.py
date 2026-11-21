"""Optional MLIP embedding features delegated to ``mlip_al.featurizers``."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from pymatgen.core import Structure

from .registry import FEATURE_SETS

__all__ = ["MLIPFeatures"]

_PREFIX = FEATURE_SETS["mlip"].prefix
_AGGREGATIONS = ("atom_mean", "element_mean")


class MLIPFeatures:
    """Lazy-loading wrapper around ``mlip_al.featurizers`` (optional extra)."""

    prefix = _PREFIX

    def __init__(
        self,
        model_path: str | Path,
        *,
        encoder: str = "mace",
        device: str = "cpu",
        head: str | None = None,
        layers: str | int | tuple[int, ...] | list[int] = "all",
        aggregate: str = "atom_mean",
    ) -> None:
        if aggregate not in _AGGREGATIONS:
            raise ValueError(f"aggregate must be one of {_AGGREGATIONS}, got {aggregate!r}")
        try:
            from mlip_kit.al.mlip_features import (
                CHGNetFeaturizer,
                M3GNetFeaturizer,
                MACEFeaturizer,
            )
        except ImportError as exc:
            raise ImportError(
                "MLIPFeatures requires `mlip-kit` featurizers."
            ) from exc

        self.model_path = str(model_path)
        self.encoder_name = encoder
        self.aggregate = aggregate
        self._dimensions: int | None = None
        self._elements: tuple[str, ...] | None = None
        self.layers = layers

        if encoder == "mace":
            self._featurizer: Any = MACEFeaturizer(
                model_path=self.model_path,
                device=device,
                head=head,
                layers=layers,
                aggregate=aggregate,
            )
        elif encoder == "chgnet":
            self._featurizer = CHGNetFeaturizer(device=device)
        elif encoder == "m3gnet":
            self._featurizer = M3GNetFeaturizer(model_path=self.model_path)
        else:
            raise ValueError(f"Unsupported encoder {encoder!r}; expected 'mace', 'chgnet', or 'm3gnet'")

    @property
    def metadata(self) -> dict[str, Any]:
        return {
            "encoder": self.encoder_name,
            "model_path": self.model_path,
            "layers": self.layers,
            "aggregate": self.aggregate,
            "dimensions": self._dimensions,
        }

    @property
    def names(self) -> list[str]:
        if self._dimensions is None:
            raise RuntimeError("column names are only known after the first compute()")
        width = max(3, len(str(self._dimensions - 1)))
        return [f"d{index:0{width}d}" for index in range(self._dimensions)]

    def compute(
        self, structure: Structure, *, with_sites: bool = False
    ) -> tuple[dict[str, float], list[dict[str, Any]]]:
        from pymatgen.io.ase import AseAtomsAdaptor

        atoms = AseAtomsAdaptor.get_atoms(structure)
        vec = np.asarray(self._featurizer.featurize([atoms])[0], dtype=float).reshape(-1)
        if self._dimensions is None:
            self._dimensions = int(vec.size)
        elif int(vec.size) != self._dimensions:
            raise ValueError(f"embedding dimension changed from {self._dimensions} to {vec.size}")
        return dict(zip(self.names, (float(v) for v in vec))), []

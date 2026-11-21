"""M3GNet featurizer using the ``maml`` / ``m3gnet`` (TensorFlow) stack."""

from __future__ import annotations

from typing import Any

import numpy as np
from ase import Atoms

from .base import BaseFeaturizer


class M3GNetFeaturizer(BaseFeaturizer):
    """Extract structure or site features via ``maml.describers.M3GNetSite`` / ``M3GNetStructure``.

    Users may pass a pre-configured ``describer`` directly or let the featurizer
    construct the default ``maml`` M3GNet describer lazily.
    """

    name = "m3gnet_maml"

    def __init__(
        self,
        *,
        describer: Any = None,
        feature_batch: str = "pandas_concat",
        output_layers: tuple[str, ...] = ("readout",),
        level: str = "structure",
    ) -> None:
        if level not in {"structure", "site"}:
            raise ValueError("level must be 'structure' or 'site'")
        self.level = level

        if describer is not None:
            self.describer = describer
        else:
            self.describer = self._build_default_describer(
                level=level,
                feature_batch=feature_batch,
                output_layers=output_layers,
            )

    @staticmethod
    def _build_default_describer(
        *,
        level: str,
        feature_batch: str,
        output_layers: tuple[str, ...],
    ) -> Any:
        try:
            from maml.describers import M3GNetSite, M3GNetStructure
        except ImportError as exc:
            raise ImportError(
                "M3GNetFeaturizer requires `maml` and `m3gnet` (e.g. your m3gnet_tf environment)."
            ) from exc

        cls = M3GNetStructure if level == "structure" else M3GNetSite
        return cls(feature_batch=feature_batch, output_layers=list(output_layers))

    @staticmethod
    def _to_pmg(atoms: Atoms) -> Any:
        from pymatgen.io.ase import AseAtomsAdaptor

        return AseAtomsAdaptor.get_structure(atoms)

    def extract_atomic(self, atoms: Atoms) -> np.ndarray:
        """Return site-level features (or 1-row structure feature when ``level='structure'``)."""
        pmg_struct = self._to_pmg(atoms)
        raw = self.describer.transform_one(pmg_struct)
        arr = np.asarray(raw, dtype=float)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        return arr

    def extract_structure(self, atoms: Atoms, aggregation: str = "mean") -> np.ndarray:
        """Return 1-D structure feature directly for ``level='structure'`` or aggregated site features."""
        arr = self.extract_atomic(atoms)
        if self.level == "structure" and arr.shape[0] == 1:
            return arr[0]
        return super().extract_structure(atoms, aggregation=aggregation)

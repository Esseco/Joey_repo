"""CHGNet embedding featurizer."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from ase import Atoms

from .base import BaseFeaturizer, aggregate_atomic_features


class CHGNetFeaturizer(BaseFeaturizer):
    """Extract crystal or atomic graph embeddings from CHGNet.

    Supports ``aggregation="crystal"`` to use CHGNet's built-in crystal-level
    feature directly, or ``"mean"`` / ``"sum"`` / ``"mean_std"`` over atom features.
    """

    name = "chgnet"

    def __init__(
        self,
        model_path: str | Path | None = None,
        *,
        model: Any = None,
        model_name: str = "0.3.0",
        device: str = "cuda",
    ) -> None:
        if model is not None:
            self.model = model
        else:
            try:
                from chgnet.model.model import CHGNet
            except ImportError as exc:
                raise ImportError(
                    "CHGNetFeaturizer requires `chgnet` (and `pymatgen`). "
                    "Please install/run `mlip-al` inside your CHGNet environment."
                ) from exc

            if model_path is not None:
                path = Path(model_path)
                if not path.exists():
                    raise FileNotFoundError(f"CHGNet checkpoint not found: {path}")
                self.model = CHGNet.from_file(str(path))
            else:
                self.model = CHGNet.load(model_name=model_name, use_device=device)

    @staticmethod
    def _to_pmg(atoms: Atoms) -> Any:
        from pymatgen.io.ase import AseAtomsAdaptor

        return AseAtomsAdaptor.get_structure(atoms)

    def _predict(self, atoms: Atoms) -> dict[str, Any]:
        pmg_struct = self._to_pmg(atoms)
        return self.model.predict_structure(
            pmg_struct,
            task="ef",
            return_atom_feas=True,
            return_crystal_feas=True,
        )

    def extract_atomic(self, atoms: Atoms) -> np.ndarray:
        """Return CHGNet per-atom features of shape ``(n_atoms, dim)``."""
        pred = self._predict(atoms)
        arr = np.asarray(pred["atom_fea"], dtype=float)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        return arr

    def extract_structure(self, atoms: Atoms, aggregation: str = "mean") -> np.ndarray:
        """Return CHGNet structure vector (``crystal`` or aggregated ``atom_fea``)."""
        pred = self._predict(atoms)
        if aggregation == "crystal":
            return np.asarray(pred["crystal_fea"], dtype=float).ravel()
        return aggregate_atomic_features(pred["atom_fea"], mode=aggregation)

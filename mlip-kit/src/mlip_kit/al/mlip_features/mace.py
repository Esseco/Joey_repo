"""MACE descriptor featurizer."""

from __future__ import annotations

from pathlib import Path
import os
from typing import Any

import numpy as np
from ase import Atoms

from .base import BaseFeaturizer


class MACEFeaturizer(BaseFeaturizer):
    """Extract per-atom or structure-level descriptors from a MACE model.

    Structure descriptors default to the element-wise means used by MACE replay FPS.
    Requires ``mace-torch`` in the active environment unless an initialized
    ``calculator`` is supplied directly.
    """

    name = "mace"
    default_aggregation = "element_mean"

    def __init__(
        self,
        model_path: str | Path | None = None,
        *,
        calculator: Any = None,
        device: str = "cuda",
        default_dtype: str = "float64",
        invariants_only: bool = True,
        num_layers: int = -1,
        head: str | None = None,
    ) -> None:
        if calculator is not None:
            self.calculator = calculator
        else:
            if model_path is None:
                raise ValueError("Provide either model_path or an initialized calculator")
            path = Path(model_path)
            if not path.exists():
                raise FileNotFoundError(f"MACE model not found: {path}")
            os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
            try:
                from mace.calculators import MACECalculator
            except ImportError as exc:
                raise ImportError(
                    "MACEFeaturizer requires `mace-torch` (and `torch`). "
                    "Please install/run `mlip-al` inside your MACE environment (e.g. `py-mace`)."
                ) from exc

            kwargs: dict[str, Any] = {
                "model_paths": str(path),
                "device": device,
                "default_dtype": default_dtype,
            }
            if head is not None:
                kwargs["head"] = head
            self.calculator = MACECalculator(**kwargs)

        self.invariants_only = invariants_only
        self.num_layers = num_layers

    def extract_atomic(self, atoms: Atoms) -> np.ndarray:
        """Return MACE atomic descriptors of shape ``(n_atoms, dim)``."""
        descriptors = self.calculator.get_descriptors(
            atoms,
            invariants_only=self.invariants_only,
            num_layers=self.num_layers,
        )
        arr = np.asarray(descriptors, dtype=float)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        return arr

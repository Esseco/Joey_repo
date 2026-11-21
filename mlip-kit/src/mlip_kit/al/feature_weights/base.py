"""Weight function abstractions and full-pool weight output containers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class WeightOutput:
    """Full-pool weight values across all candidates in feature space."""

    ids: list[str]
    total_weights: np.ndarray
    components: dict[str, np.ndarray] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.total_weights = np.asarray(self.total_weights, dtype=float)
        if self.total_weights.ndim != 1 or len(self.total_weights) != len(self.ids):
            raise ValueError("total_weights must be 1-D with same length as ids")
        if not np.all(np.isfinite(self.total_weights)) or np.any(self.total_weights < 0):
            raise ValueError("total_weights must be finite and non-negative")

    def to_mapping(self) -> dict[str, float]:
        """Return ``{id: total_weight}`` mapping."""
        return {sid: float(w) for sid, w in zip(self.ids, self.total_weights)}

    def to_dataframe(self) -> pd.DataFrame:
        """Return a DataFrame containing all component weights and ``total_weight``."""
        data: dict[str, Any] = {"id": self.ids}
        for name, values in self.components.items():
            data[name] = np.asarray(values, dtype=float)
        data["total_weight"] = self.total_weights
        return pd.DataFrame(data).set_index("id")


class WeightFunction(ABC):
    """Base class for computing candidate weights in feature space."""

    name: str = "weight"

    @abstractmethod
    def __call__(
        self,
        features: np.ndarray,
        *,
        ids: Sequence[str],
        labeled_features: np.ndarray | None = None,
        qbc_df: pd.DataFrame | None = None,
        metadata: Sequence[dict[str, Any]] | None = None,
    ) -> WeightOutput:
        """Compute non-negative weights for every candidate row in ``features``."""


class CallableWeight(WeightFunction):
    """Wrap a plain user function ``fn(features, **kwargs) -> 1D array`` as a ``WeightFunction``."""

    def __init__(self, fn: Callable[..., np.ndarray], name: str = "custom_weight") -> None:
        self.fn = fn
        self.name = name

    def __call__(
        self,
        features: np.ndarray,
        *,
        ids: Sequence[str],
        labeled_features: np.ndarray | None = None,
        qbc_df: pd.DataFrame | None = None,
        metadata: Sequence[dict[str, Any]] | None = None,
    ) -> WeightOutput:
        values = np.asarray(
            self.fn(
                features,
                ids=ids,
                labeled_features=labeled_features,
                qbc_df=qbc_df,
                metadata=metadata,
            ),
            dtype=float,
        )
        return WeightOutput(
            ids=[str(x) for x in ids],
            total_weights=values,
            components={self.name: values},
        )

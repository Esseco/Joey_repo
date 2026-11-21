"""Weighted k-means++ sampler with probabilistic and deterministic FPS modes."""

from __future__ import annotations

from collections.abc import Hashable, Mapping, Sequence
from typing import Any

import numpy as np

from mlip_kit.al.feature_weights.base import WeightOutput

from .base import BaseSampler, SelectionResult, select_u_indices

_MODES = frozenset({"probabilistic", "fps"})


class KMeansPlusPlusSampler(BaseSampler):
    """Weighted k-means++ sampler.

    - ``mode="probabilistic"``: samples each point with ``P(i) ∝ w_i * d_i^2``.
    - ``mode="fps"``: deterministic ``argmax_i w_i * d_i^2``.
    """

    def __init__(
        self,
        *,
        mode: str = "probabilistic",
        random_state: int | None = None,
        chunk_size: int = 512,
    ) -> None:
        super().__init__(chunk_size=chunk_size)
        if mode not in _MODES:
            raise ValueError(f"mode must be one of {sorted(_MODES)}, got {mode!r}")
        self.mode = mode
        self.random_state = random_state

    def select(
        self,
        candidates: Mapping[Hashable, Any],
        *,
        labeled: Mapping[Hashable, Any] | None = None,
        pinned: Sequence[Hashable] | None = None,
        weights: Mapping[Hashable, float] | WeightOutput | None = None,
        n_select: int | None = 10,
    ) -> SelectionResult:
        if n_select is None or n_select < 0:
            raise ValueError("n_select must be a non-negative integer")
        prep = self._prepare(candidates, labeled=labeled, pinned=pinned, weights=weights)
        rng = np.random.default_rng(self.random_state) if self.mode == "probabilistic" else None

        chosen_idx, initial_nearest = select_u_indices(
            prep.candidate_points,
            prep.weights,
            prep.labeled_points,
            n_select,
            method=self.mode,
            rng=rng,
            chunk_size=self.chunk_size,
            pinned_indices=prep.pinned_indices,
        )
        selected_ids = [prep.candidate_ids[i] for i in chosen_idx]
        pinned_ids = [prep.candidate_ids[i] for i in prep.pinned_indices]
        df = self._build_weights_df(prep, chosen_idx, initial_nearest=initial_nearest)
        return SelectionResult(selected_ids=selected_ids, pinned_ids=pinned_ids, all_weights_df=df)

"""Farthest Point Sampling (FPS), supporting optional weights and pre-selected points."""

from __future__ import annotations

from collections.abc import Callable, Hashable, Mapping, Sequence
from typing import Any

import numpy as np

from mlip_kit.al.feature_weights.base import WeightOutput

from .base import BaseSampler, SelectionResult, select_u_indices, validate_distance_power


class FPSSampler(BaseSampler):
    """Farthest Point Sampling in feature space.

    Weight FPS (default) maximizes ``w_i * d_i ** distance_power`` (power 2 by default).
    When ``weighted=False``, uses unit weights. Power zero ignores distance.
    """

    def __init__(self, *, weighted: bool = True, distance_power: float = 2.0, chunk_size: int = 512) -> None:
        super().__init__(chunk_size=chunk_size)
        self.distance_power = validate_distance_power(distance_power)
        self.weighted = weighted

    def select(
        self,
        candidates: Mapping[Hashable, Any],
        *,
        labeled: Mapping[Hashable, Any] | None = None,
        pinned: Sequence[Hashable] | None = None,
        weights: Mapping[Hashable, float] | WeightOutput | None = None,
        n_select: int | None = 10,
        stop_before: Callable[[str, int], bool] | None = None,
    ) -> SelectionResult:
        """Check stop_before(candidate_id, accepted_count) before each automatic pick.

        Pinned picks count toward the minimum. Use n_select=None with a callback
        to continue until it stops the batch or the candidate pool is exhausted.
        """
        if n_select is None and stop_before is not None:
            n_select = len(candidates)
        if n_select is None or n_select < 0:
            raise ValueError("n_select must be a non-negative integer")
        prep = self._prepare(candidates, labeled=labeled, pinned=pinned, weights=weights)
        effective_weights = prep.weights if self.weighted else np.ones_like(prep.weights)

        extra = {}

        def should_stop(index: int, count: int) -> bool:
            sid = prep.candidate_ids[index]
            if stop_before is not None and stop_before(sid, count):
                extra["trigger_id"] = sid
                return True
            return False

        chosen_idx, initial_nearest = select_u_indices(
            prep.candidate_points,
            effective_weights,
            prep.labeled_points,
            n_select,
            method="fps",
            rng=None,
            chunk_size=self.chunk_size,
            distance_power=self.distance_power,
            pinned_indices=prep.pinned_indices,
            stop_before=should_stop if stop_before is not None else None,
        )
        selected_ids = [prep.candidate_ids[i] for i in chosen_idx]
        pinned_ids = [prep.candidate_ids[i] for i in prep.pinned_indices]
        df = self._build_weights_df(
            prep, chosen_idx, initial_nearest=initial_nearest,
            distance_power=self.distance_power, effective_weights=effective_weights,
        )
        return SelectionResult(selected_ids=selected_ids, pinned_ids=pinned_ids, all_weights_df=df, extra=extra)

"""Weighted k-means++ sampler with probabilistic and deterministic FPS modes."""

from __future__ import annotations

from collections.abc import Callable, Hashable, Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from mlip_kit.al.feature_weights.base import WeightOutput

from .base import BaseSampler, SelectionResult, select_u_indices, validate_distance_power

_MODES = frozenset({"probabilistic", "fps"})


class KMeansPlusPlusSampler(BaseSampler):
    """Weighted k-means++ sampler with p = distance_power (default 2).

    - ``mode="probabilistic"``: samples each point with ``P(i) ∝ w_i * d_i^p``.
    - ``mode="fps"``: Weight FPS, deterministic ``argmax_i w_i * d_i^p``.
    """

    def __init__(
        self,
        *,
        mode: str = "probabilistic",
        distance_power: float = 2.0,
        random_state: int | None = None,
        chunk_size: int = 512,
        qbc_thresholds_mev: tuple[float, float] | None = None,
    ) -> None:
        super().__init__(chunk_size=chunk_size)
        self.distance_power = validate_distance_power(distance_power)
        if mode not in _MODES:
            raise ValueError(f"mode must be one of {sorted(_MODES)}, got {mode!r}")
        self.mode = mode
        self.random_state = random_state
        if qbc_thresholds_mev is not None:
            thresholds = np.asarray(qbc_thresholds_mev, dtype=float)
            if thresholds.shape != (2,) or not np.all(np.isfinite(thresholds) & (thresholds > 0)):
                raise ValueError("qbc_thresholds_mev must contain two positive finite thresholds")
        self.qbc_thresholds_mev = qbc_thresholds_mev

    def select(
        self,
        candidates: Mapping[Hashable, Any],
        *,
        labeled: Mapping[Hashable, Any] | None = None,
        pinned: Sequence[Hashable] | None = None,
        weights: Mapping[Hashable, float] | WeightOutput | None = None,
        n_select: int | None = 10,
        qbc_df: pd.DataFrame | None = None,
        stop_before: Callable[[str, int], bool] | None = None,
    ) -> SelectionResult:
        """Select up to ``n_select`` candidates, including pinned picks.

        ``qbc_thresholds_mev=(energy, force)`` uses meV/atom and meV/Å.
        Supply raw committee metrics in eV/atom and eV/Å in ``qbc_df``,
        indexed by candidate ID. Automatic picks must meet either threshold.
        ``stop_before(candidate_id, n_accepted)`` can end selection before an automatic pick.
        """
        if n_select is None or n_select < 0:
            raise ValueError("n_select must be a non-negative integer")
        prep = self._prepare(candidates, labeled=labeled, pinned=pinned, weights=weights)
        rng = np.random.default_rng(self.random_state) if self.mode == "probabilistic" else None

        eligible_indices = None
        extra_columns = None
        if self.qbc_thresholds_mev is not None:
            eligible = np.zeros(len(prep.candidate_ids), dtype=bool)
            if prep.candidate_ids:
                if qbc_df is None or not qbc_df.index.is_unique:
                    raise ValueError("QBC thresholds require qbc_df with unique candidate IDs")
                columns = ["energy_std_per_atom", "force_std_max"]
                std = qbc_df.loc[prep.candidate_ids, columns].to_numpy(dtype=float)
                if not np.all(np.isfinite(std) & (std >= 0)):
                    raise ValueError("QBC standard deviations must be finite and non-negative")
                thresholds_ev = np.asarray(self.qbc_thresholds_mev) / 1000.0
                eligible = np.any(std >= thresholds_ev, axis=1)
            eligible_indices = np.flatnonzero(eligible).tolist()
            extra_columns = {"qbc_eligible": eligible}

        stop_at_index = None
        if stop_before is not None:
            def stop_at_index(index: int, n_accepted: int) -> bool:
                return stop_before(prep.candidate_ids[index], n_accepted)

        chosen_idx, initial_nearest = select_u_indices(
            prep.candidate_points,
            prep.weights,
            prep.labeled_points,
            n_select,
            method=self.mode,
            rng=rng,
            chunk_size=self.chunk_size,
            distance_power=self.distance_power,
            pinned_indices=prep.pinned_indices,
            eligible_indices=eligible_indices,
            stop_before=stop_at_index,
        )
        selected_ids = [prep.candidate_ids[i] for i in chosen_idx]
        pinned_ids = [prep.candidate_ids[i] for i in prep.pinned_indices]
        df = self._build_weights_df(
            prep, chosen_idx, initial_nearest=initial_nearest, extra_columns=extra_columns,
            distance_power=self.distance_power,
        )
        return SelectionResult(selected_ids=selected_ids, pinned_ids=pinned_ids, all_weights_df=df)

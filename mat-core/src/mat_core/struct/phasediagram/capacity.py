"""Estimate capacity windows on a sampled SOC–energy-above-hull path."""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from math import isfinite

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq


@dataclass(frozen=True)
class CapacityWindow:
    """One passing window, with sample brackets for interpolated boundaries."""

    start_soc_percent: float
    end_soc_percent: float
    capacity_mAh_g: float
    start_bracket_percent: tuple[float, float] | None
    end_bracket_percent: tuple[float, float] | None


@dataclass(frozen=True)
class StabilityCapacity:
    """Passing windows in SOC order and the two capacity selections."""

    windows: tuple[CapacityWindow, ...]
    from_zero: CapacityWindow | None
    longest: CapacityWindow | None


def estimate_stability_capacity(
    soc_percent: Sequence[float],
    ehull_meV_per_atom: Sequence[float | None],
    *,
    ehcut_meV_per_atom: float,
    chemical_capacity_mAh_g: float,
    break_after_soc_percent: Iterable[float] = (),
    max_gap_percent: float | None = None,
) -> StabilityCapacity:
    """Estimate windows where the PCHIP interpolant is at or below `ehcut`.

    Supply one composition–parent path in strictly increasing SOC order, from
    0 (fully lithiated) to 100 at the chemical capacity limit. The data may
    cover a smaller range. None/NaN energies, explicit breaks after sampled
    SOCs, and gaps larger than `max_gap_percent` split the path. Finite
    segments are interpolated independently within their sampled domains.

    Each bracket records the two samples used to estimate a crossing. A
    boundary at a sampled SOC has no bracket. Isolated passing points have
    zero width. `from_zero` is None when there is no passing window starting
    at SOC 0. Equally long windows are returned in favor of the earlier one.
    """
    soc = np.asarray(soc_percent, dtype=float)
    energies = np.asarray(ehull_meV_per_atom, dtype=float)
    if soc.ndim != 1 or energies.shape != soc.shape or not len(soc):
        raise ValueError("SOC and Ehull must be nonempty, one-dimensional, and equal in length")
    if not np.all(np.isfinite(soc)) or soc[0] < 0 or soc[-1] > 100 or np.any(np.diff(soc) <= 0):
        raise ValueError("SOC must be strictly increasing within [0, 100]")
    if np.any(np.isinf(energies)) or not isfinite(ehcut_meV_per_atom):
        raise ValueError("Ehull must be finite or missing and Ehcut must be finite")
    if not isfinite(chemical_capacity_mAh_g) or chemical_capacity_mAh_g < 0:
        raise ValueError("Chemical capacity must be finite and nonnegative")
    if max_gap_percent is not None and (not isfinite(max_gap_percent) or max_gap_percent <= 0):
        raise ValueError("Maximum gap must be finite and positive")
    breaks = set(break_after_soc_percent)
    if not breaks.issubset(soc[:-1]):
        raise ValueError("Explicit breaks must follow a sampled SOC before the last point")

    boundaries = np.isin(soc[:-1], list(breaks)) | np.isnan(energies[:-1]) | np.isnan(energies[1:])
    if max_gap_percent is not None:
        boundaries |= np.diff(soc) > max_gap_percent
    windows = []
    for indexes in np.split(np.arange(len(soc)), np.flatnonzero(boundaries) + 1):
        x, y = soc[indexes], energies[indexes]
        if not np.isnan(y[0]):
            windows.extend(_segment_windows(x, y, ehcut_meV_per_atom, chemical_capacity_mAh_g))
    first = windows[0] if windows and windows[0].start_soc_percent == 0 else None
    longest = max(windows, key=lambda w: w.end_soc_percent - w.start_soc_percent, default=None)
    return StabilityCapacity(tuple(windows), first, longest)


def _segment_windows(soc, ehull, cutoff, capacity):
    if len(soc) > 1:
        curve = PchipInterpolator(soc, ehull - cutoff, extrapolate=False)
    passing = ehull <= cutoff
    start = float(soc[0]) if passing[0] else None
    start_bracket = None
    for i in np.flatnonzero(passing[:-1] != passing[1:]):
        left, right = float(soc[i]), float(soc[i + 1])
        bracket = None
        if ehull[i] == cutoff:
            crossing = left
        elif ehull[i + 1] == cutoff:
            crossing = right
        else:
            crossing = brentq(curve, left, right)
            bracket = (left, right)
        if passing[i]:
            yield CapacityWindow(start, crossing, (crossing - start) / 100 * capacity,
                                 start_bracket, bracket)
            start = None
        else:
            start, start_bracket = crossing, bracket
    if start is not None:
        end = float(soc[-1])
        yield CapacityWindow(start, end, (end - start) / 100 * capacity, start_bracket, None)

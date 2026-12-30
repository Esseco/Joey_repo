"""Postprocessing for fixed-temperature slots. No count-based early success."""

from dataclasses import dataclass
from math import inf, isfinite
import numpy as np
from scipy.stats import rankdata, norm
from scipy.integrate import trapezoid
from ase.units import kB

from .sampler import _temperatures, _count


@dataclass(frozen=True)
class Diagnostic:
    mean: float
    mcse: float
    batch_ess: float
    split_rhat: float
    used_per_ladder: int


def _split_rank_rhat(x):
    n = x.shape[1] // 2

    def estimate(values):
        split = np.concatenate([values[:, :n], values[:, -n:]])
        z = norm.ppf(
            (rankdata(split).reshape(split.shape) - 0.375) / (split.size + 0.25)
        )
        W = z.var(axis=1, ddof=1).mean()
        if W == 0:
            return inf
        return float(np.sqrt((n - 1) / n + z.mean(axis=1).var(ddof=1) / W))

    folded = np.abs(x - np.median(x))
    # A perfectly balanced binary observable folds to a constant.
    if np.ptp(folded) == 0:
        return estimate(x)
    return max(estimate(x), estimate(folded))


def diagnose(chains, *, block):
    """Independent ladders x post-warmup draws at ONE temperature for ONE observable.

    Non-overlapping batch means for MCSE and approximate ESS. Vary block length
    to check sensitivity. Constant histories cannot establish mixing.
    """
    x = np.asarray(chains, float)
    block = _count(block, "block", 2)
    if (
        x.ndim != 2
        or x.shape[0] < 2
        or x.shape[1] < 4 * block
        or not np.isfinite(x).all()
    ):
        raise ValueError("Need >=2 independent finite chains with >=4 blocks each")
    n = x.shape[1] // block * block
    x = x[:, :n]
    batches = x.reshape(-1, block).mean(axis=1)
    r = _split_rank_rhat(x)
    if not isfinite(r) or np.ptp(batches) == 0 or np.any(np.ptp(x, axis=1) == 0):
        return Diagnostic(float(x.mean()), inf, 0.0, inf, n)
    se = float(batches.std(ddof=1) / np.sqrt(len(batches)))
    ess = min(float(x.size), float(x.var(ddof=1) / se**2))
    return Diagnostic(float(x.mean()), se, ess, r, n)


class PrecisionStop:
    """Optional checkpoint rule for multiple observed quantities.

    Call once per increasing checkpoint with the same keys. Include every
    temperature and observable needed for the target estimate. Tolerances
    apply to each observable in its own units, after warmup removal.
    """

    def __init__(self, tolerances, *, min_ess=400, max_rhat=1.01, consecutive=3):
        self._tol = dict(tolerances)
        if not self._tol or any(not isfinite(t) or t <= 0 for t in self._tol.values()):
            raise ValueError("Require finite positive MCSE limits")
        if not isfinite(max_rhat) or max_rhat <= 1:
            raise ValueError("max_rhat must exceed one")
        self._ess = _count(min_ess, "min_ess", 1)
        self._rhat = max_rhat
        self._need = _count(consecutive, "consecutive", 1)
        self._used = dict.fromkeys(self._tol, 0)
        self._last = 0
        self.streak = 0

    def check(self, step, reports):
        """True only after consecutive successful, distinct checkpoints."""
        step = _count(step, "step", 1)
        if step <= self._last or set(reports) != set(self._tol):
            raise ValueError("Require increasing steps and all declared diagnostics")
        used = {name: r.used_per_ladder for name, r in reports.items()}
        if any(not self._used[name] < n <= step for name, n in used.items()):
            raise ValueError("Every observable must include a new complete block")
        ok = all(
            r.batch_ess >= self._ess
            and r.split_rhat < self._rhat
            and r.mcse <= self._tol[name]
            for name, r in reports.items()
        )
        self._used = used
        self._last = step
        self.streak = self.streak + 1 if ok else 0
        return self.streak >= self._need


def integrate(temperatures, mean_energies, *, log_states):
    """Approximate F (total eV) at finite slots via beta integration from +inf K.

    log_states must count the same valid occupations as the sampler. The caller
    must establish this count and verify mixing and quadrature refinement.
    """
    t = _temperatures(temperatures)
    if len(t) < 2 or t[-1] != inf or not isfinite(log_states) or log_states < 0:
        raise ValueError(
            "Require beta=0 anchor and nonnegative log of exact support size"
        )
    u = np.asarray(mean_energies, float)
    if u.shape != (len(t),) or not np.isfinite(u).all():
        raise ValueError("Need one mean total energy per slot, including +inf K")
    b = 1 / (kB * np.asarray(t))
    # Center for extensive energy offsets.
    return {
        temp: float(
            u[0] + (trapezoid(u[i:][::-1] - u[0], x=b[i:][::-1]) - log_states) / b[i]
        )
        for i, temp in enumerate(t[:-1])
    }

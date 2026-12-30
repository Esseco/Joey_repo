"""Canonical Na/vacancy chains, one immutable host and one Na count per sampler."""

from dataclasses import dataclass
from math import isfinite, isnan
from numbers import Integral
from random import Random

from ase.units import kB
from mlip_kit.al.generators.mc import metropolis_accept

Occupation = tuple[int, ...]


@dataclass(frozen=True)
class Sample:
    step: int
    slot: int
    temperature: float
    walker: int
    occupation: Occupation
    proposed: Occupation
    energy: float  # total eV, after any exchange
    move: str  # local proposal at this slot, before exchange
    cached: bool
    partner: int | None
    exchanged: bool


def _count(n, name, minimum=0):
    if isinstance(n, bool) or not isinstance(n, Integral) or n < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(n)


def _occupation(indices, n_sites):
    result = tuple(sorted(_count(i, "site index") for i in indices))
    if len(set(result)) != len(result) or (result and result[-1] >= n_sites):
        raise ValueError("Duplicate or out-of-range Na site")
    return result


def _temperatures(values):
    temps = tuple(map(float, values))
    if (
        not temps
        or any(isnan(t) or t <= 0 for t in temps)
        or any(a >= b for a, b in zip(temps, temps[1:]))
    ):
        raise ValueError("Temperatures must be positive, strictly increasing in K")
    if any(kB * t == 0 or not isfinite(1 / (kB * t)) for t in temps):
        raise ValueError("Invalid inverse temperature")
    return temps


class NaSampler:
    """Synchronous replica exchange. One evaluate callback and cache for all slots.

    The callback takes a sorted tuple of occupied site indices. It must return
    reproducible *total* eV or None for a deterministically excluded state.
    Solver failures must raise. Never change the model or reference mid-run.
    Use separate instances for distinct hosts, phases, registries and ladders.
    One start is copied into all slots unless starts is supplied explicitly.
    """

    def __init__(
        self,
        n_sites,
        initial,
        temperatures,
        evaluate,
        *,
        seed,
        starts=None,
        allowed=None,
        exchange_every=10,
        global_probability=0.05,
        max_evaluations=None,
    ):
        self.n_sites = _count(n_sites, "n_sites", 1)
        self.temperatures = _temperatures(temperatures)
        self.exchange_every = _count(exchange_every, "exchange_every")
        self._global = float(global_probability)
        if not 0 <= self._global <= 1:
            raise ValueError("global_probability must be in [0,1]")
        self._rng = Random(_count(seed, "seed"))
        self._evaluate = evaluate
        self._allowed = allowed
        self._cache = {}
        self.max_evaluations = (
            None
            if max_evaluations is None
            else _count(max_evaluations, "max_evaluations", 1)
        )
        self.step = 0
        self.stop_reason = None
        self.hits = 0
        self._failed = False
        occ = _occupation(initial, self.n_sites)
        self._state = (
            [occ] * len(self.temperatures)
            if starts is None
            else [_occupation(s, self.n_sites) for s in starts]
        )
        if (
            len(self._state) != len(self.temperatures)
            or self._state[0] != occ
            or any(len(s) != len(occ) for s in self._state)
        ):
            raise ValueError(
                "One start per slot, first = initial and same Na count required"
            )
        if (
            self.max_evaluations is not None
            and len(set(self._state)) > self.max_evaluations
        ):
            raise ValueError("Budget smaller than number of distinct starts")
        self._walker = list(range(len(self._state)))
        self._beta = tuple(1 / (kB * t) for t in self.temperatures)
        for s in self._state:
            if not self._legal(s) or self._energy(s) is None:
                raise ValueError(f"Invalid initial state {s}")

    @property
    def evaluations(self):
        return len(self._cache)

    def _legal(self, state):
        return self._allowed is None or self._allowed(state)

    def _energy(self, state):
        if state not in self._cache:
            e = self._evaluate(state)
            if e is not None:
                e = float(e)
                if not isfinite(e):
                    raise ValueError("Non-finite total energy")
            self._cache[state] = e
        return self._cache[state]

    def _propose(self, current):
        if not current or len(current) == self.n_sites:
            return current
        # Symmetric uniform fixed-count proposals connect disjoint local graphs.
        # Reject forbidden states once. Do not redraw conditionally.
        if self._global and self._rng.random() < self._global:
            return tuple(sorted(self._rng.sample(range(self.n_sites), len(current))))
        occupied = set(current)
        vacant = [i for i in range(self.n_sites) if i not in occupied]
        occupied.remove(self._rng.choice(current))
        occupied.add(self._rng.choice(vacant))
        return tuple(sorted(occupied))

    def _advance(self):
        proposals = [self._propose(s) for s in self._state]
        legal = [self._legal(p) for p in proposals]
        need = {p for p, ok in zip(proposals, legal) if ok and p not in self._cache}
        # Never emit half a sweep, or retry with fresh proposals until one fits.
        if (
            self.max_evaluations is not None
            and self.evaluations + len(need) > self.max_evaluations
        ):
            self.stop_reason = "evaluation_budget"
            return None
        moves = []
        hits = []
        for i, (new, ok) in enumerate(zip(proposals, legal)):
            old = self._state[i]
            hit = ok and new in self._cache
            hits.append(hit)
            self.hits += int(hit)
            if old == new:
                moves.append("self")
            elif not ok or (e := self._energy(new)) is None:
                moves.append("excluded")
            elif metropolis_accept(
                e - self._cache[old], self.temperatures[i], self._rng.random, kb=kB
            )[0]:
                self._state[i] = new
                moves.append("accepted")
            else:
                moves.append("rejected")

        self.step += 1
        size = len(self._state)
        partners = [None] * size
        swaps = [False] * size
        if self.exchange_every and self.step % self.exchange_every == 0:
            parity = (self.step // self.exchange_every - 1) % 2 if size > 2 else 0
            for i in range(parity, size - 1, 2):
                j = i + 1
                partners[i], partners[j] = j, i
                ei, ej = (self._cache[self._state[k]] for k in (i, j))
                # exp[(beta_i - beta_j)(E_i - E_j)]
                cost = (self._beta[i] - self._beta[j]) * (ej - ei)
                if metropolis_accept(cost, 1.0, self._rng.random, kb=1.0)[0]:
                    for values in (self._state, self._walker):
                        values[i], values[j] = values[j], values[i]
                    swaps[i] = swaps[j] = True
        return tuple(
            Sample(
                self.step,
                i,
                t,
                self._walker[i],
                s,
                proposals[i],
                self._cache[s],
                moves[i],
                hits[i],
                partners[i],
                swaps[i],
            )
            for i, (t, s) in enumerate(zip(self.temperatures, self._state))
        )

    def run(self, steps):
        """Yield one row per temperature per attempt, including all self-loops.

        Chunks continue the same random stream. A budget stop or evaluator
        failure is terminal. A step limit makes no claim of convergence.
        """
        steps = _count(steps, "steps", 1)
        if self._failed or self.stop_reason == "evaluation_budget":
            raise RuntimeError("Sampler stopped permanently")
        self.stop_reason = None
        for _ in range(steps):
            try:
                rows = self._advance()
            except Exception:
                self._failed = True
                self.stop_reason = "failed"
                raise
            if rows is None:
                return
            yield rows
        self.stop_reason = "step_limit"

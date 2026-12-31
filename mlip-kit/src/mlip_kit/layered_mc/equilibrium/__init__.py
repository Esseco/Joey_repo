"""Fixed-host Na sampling. One optional preloaded ASE calculator per worker."""

from .sampler import NaSampler, Sample
from .diagnostics import Diagnostic, PrecisionStop, diagnose, integrate

__all__ = [
    "NaSampler",
    "Sample",
    "Diagnostic",
    "PrecisionStop",
    "diagnose",
    "integrate",
    "RelaxedNaModel",
]


def __getattr__(name):
    if name == "RelaxedNaModel":
        from .relaxed import RelaxedNaModel

        return RelaxedNaModel
    raise AttributeError(name)

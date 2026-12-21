"""mlip_kit.layered_mc public API, imported lazily to keep standalone Relax light."""

__all__ = [
    "LayeredOxide_MCOrderingClass",
    "check_structure",
    "LayeredFrameworkReference",
    "plan_ordering_search",
    "prepare_ordering_search",
    "run_ordering_search",
    "reconcile_ordering_search",
    "inspect_ordering_search",
]


def __getattr__(name):
    if name in {"check_structure", "LayeredFrameworkReference"}:
        from mat_core.struct.analysis import framework_check as structure_check

        return getattr(structure_check, name)
    if name in {
        "plan_ordering_search",
        "prepare_ordering_search",
        "run_ordering_search",
        "reconcile_ordering_search",
        "inspect_ordering_search",
    }:
        from .ordering import api

        return getattr(api, name)
    if name == "LayeredOxide_MCOrderingClass":
        from .engine import LayeredOxide_MCOrderingClass

        return LayeredOxide_MCOrderingClass
    raise AttributeError(name)

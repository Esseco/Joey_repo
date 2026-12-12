"""Ewald-ranked removal and substitution at surface sites."""

from __future__ import annotations

from collections.abc import Mapping
from math import isclose
from numbers import Integral, Real
from typing import TypedDict

from pymatgen.analysis.ewald import EwaldSummation
from pymatgen.core import Element, Species, Structure, get_el_sp
from pymatgen.transformations.standard_transformations import OrderDisorderedStructureTransformation

from .fixer import SurfaceFixer


class SurfaceChange(TypedDict):
    structure: Structure
    ewald_energy: float
    changed_indices: tuple[int, ...]


def _site_count(amount: int | float, available: int) -> int:
    if isinstance(amount, bool):
        raise ValueError("Use an integer count or a fractional float for amount")
    if isinstance(amount, Integral) and 0 <= amount <= available:
        return int(amount)
    if isinstance(amount, Real) and not isinstance(amount, Integral) and 0 <= amount <= 1:
        count = amount * available
        if isclose(count, round(count), abs_tol=1e-8, rel_tol=0):
            return round(count)
    raise ValueError(f"Amount {amount!r} must select a whole number of sites out of {available}")


def rank_surface_changes(
    structure: Structure,
    element: str,
    amount: int | float | tuple[int | float, int | float],
    *,
    equal_sides: bool = True,
    replacement: str | Element | Species | None = None,
    oxidation_states: Mapping[str, float] | None = None,
    surface_layers: int = 1,
    layer_tol: float = 0.1,
    nstr: int = 10,
) -> list[SurfaceChange]:
    """Rank surface removals or substitutions on an ordered slab by Ewald energy.

    Select the target element within the outermost Cartesian z layers on
    each side. Integers specify site counts, floats in [0, 1] specify fractions
    that must select whole sites, and a tuple specifies (top, bottom) amounts
    on the respective sides. A scalar applies to the combined site pool.
    With ``equal_sides=True``, each side must change the same number of sites.
    With ``equal_sides=False``, a scalar lets Ewald ranking determine the split.

    Supply oxidation states for undecorated elements, including a bare
    replacement element. Explicitly decorated species retain their charges.
    Target sites within each partially changed group must share a charge.
    Passing ``replacement=None`` produces vacancies. Results include up to
    ``nstr`` configurations with Ewald energies in eV and zero-based input
    indices. Output structures retain the input site order and properties.
    """
    if not isinstance(nstr, Integral) or isinstance(nstr, bool) or nstr < 1:
        raise ValueError("nstr must be a positive integer")
    if not len(structure) or not structure.is_ordered:
        raise ValueError("An ordered, non-empty slab is required")

    symbol = Element(element).symbol
    layers = SurfaceFixer(structure).classify_layers(surface_layers, 0, layer_tol=layer_tol)
    top, bottom = (
        [i for i in layers[side]["surface"] if structure[i].specie.symbol == symbol]
        for side in ("top", "bottom")
    )
    if not (top or bottom):
        raise ValueError(f"No {symbol} sites found in the selected surface layers")
    if isinstance(amount, tuple):
        top_amount, bottom_amount = amount
        counts = (_site_count(top_amount, len(top)), _site_count(bottom_amount, len(bottom)))
        if equal_sides and counts[0] != counts[1]:
            raise ValueError("equal_sides requires the same count on both sides")
        groups = list(zip((top, bottom), counts))
    else:
        count = _site_count(amount, len(top) + len(bottom))
        if equal_sides:
            if count % 2 or count // 2 > min(len(top), len(bottom)):
                raise ValueError("equal_sides requires an even total and enough sites on each side")
            groups = [(top, count // 2), (bottom, count // 2)]
        else:
            groups = [(top + bottom, count)]

    def charged(species: Element | Species) -> Species:
        if isinstance(species, Species):
            return species
        if oxidation_states is not None and species.symbol in oxidation_states:
            return Species(species.symbol, oxidation_states[species.symbol])
        raise ValueError(f"Supply an oxidation state for {species.symbol}")

    replacement_species = get_el_sp(replacement) if replacement is not None else None
    replacement_charge = charged(replacement_species) if replacement_species is not None else None
    work = structure.copy()
    for i, site in enumerate(structure):
        work[i] = charged(site.specie)
    index_property = "_surface_input_index"
    while index_property in work.site_properties:
        index_property += "_"
    work.add_site_property(index_property, list(range(len(work))))

    used_symbols = {site.specie.symbol for site in structure}
    if replacement_species is not None:
        used_symbols.add(replacement_species.symbol)
    labels = (s for s in ("Xe", "Kr", "Ne", "Ar", "He", "Rn") if s not in used_symbols)
    label_to_original: dict[Species, Species] = {}
    removed = []
    active_sites = set()
    for indices, count in groups:
        if not count:
            continue
        active_sites.update(indices)
        if count == len(indices):
            if replacement_charge is None:
                removed.extend(indices)
            else:
                work[indices] = replacement_charge
            continue
        charges = {work[i].specie.oxi_state for i in indices}
        if len(charges) != 1:
            raise ValueError("Target sites in each partially changed group must share an oxidation state")
        label_symbol = next(labels, None)
        if label_symbol is None:
            raise ValueError("No unused surface placeholder element is available")
        label = Species(label_symbol, charges.pop())
        label_to_original[label] = work[indices[0]].specie
        fraction = count / len(indices)
        occupancy = {label: 1 - fraction}
        if replacement_charge is not None:
            occupancy[replacement_charge] = fraction
        work[indices] = occupancy

    work.remove_sites(removed)
    if not len(work):
        raise ValueError("The requested removal would leave an empty slab")
    if work.is_ordered:
        ordered = [work]
    else:
        order = OrderDisorderedStructureTransformation()
        ordered = [row["structure"] for row in order.apply_transformation(work, int(nstr))]

    results: list[SurfaceChange] = []
    for candidate in ordered:
        result = structure.copy()
        kept = set()
        changed = []
        for i, site in enumerate(candidate):
            index = site.properties[index_property]
            kept.add(index)
            if site.specie in label_to_original:
                candidate[i] = label_to_original[site.specie]
            elif replacement_species is not None and index in active_sites:
                result[index] = replacement_species
                changed.append(index)
        missing = sorted(set(range(len(structure))) - kept)
        result.remove_sites(missing)
        results.append({
            "structure": result,
            "ewald_energy": float(EwaldSummation(candidate).total_energy),
            "changed_indices": tuple(sorted(changed + missing)),
        })
    return sorted(results, key=lambda row: (row["ewald_energy"], row["changed_indices"]))

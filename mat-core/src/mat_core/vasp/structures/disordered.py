"""Disordered and layered-oxide VASP structure builders (reusing mat_struct)."""

from __future__ import annotations

import random
from fractions import Fraction
from pathlib import Path

from mat_core.struct.core import (
    deduplicate,
    deduplicate_df,
    deduplicate_dict,
    gen_ESGS_structure,
    generate_neb_endpoints,
)
from pymatgen.core import Element, Species, Structure
from pymatgen.transformations.standard_transformations import (
    OxidationStateDecorationTransformation,
)


def _as_structure(struct: Structure | str | Path) -> Structure:
    if isinstance(struct, Structure):
        return struct.copy()
    return Structure.from_file(str(struct))


def _oxidation_state_dict(struct: Structure) -> dict[str, int | float]:
    reference = struct.copy()
    reference.remove_oxidation_states()
    try:
        reference.add_oxidation_state_by_guess()
    except Exception as error:
        raise ValueError(
            "Automatic oxidation-state guessing failed; pass oxidation_states explicitly"
        ) from error
    table: dict[str, int | float] = {}
    for site in reference:
        for specie in site.species:
            if getattr(specie, "oxi_state", None) is not None:
                table[specie.symbol] = specie.oxi_state
    return table


def _disordered_for_content(
    struct: Structure,
    species: str,
    content: float,
    full: float,
    oxidation_states: dict[str, int | float],
) -> Structure:
    decorated = struct.copy()
    decorated.remove_oxidation_states()
    if content:
        decorated.replace_species({Element(species): {Element(species): content / full}})
    else:
        decorated.remove_species([species])
    return OxidationStateDecorationTransformation(oxidation_states).apply_transformation(
        decorated
    )


def gen_ESGS_by_content(
    struct: Structure | str | Path,
    species: str = "Na",
    contents: list[float] | None = None,
    nstr: int = 3,
    oxidation_states: dict[str, int | float] | None = None,
    dedu: bool = False,
) -> dict[float, list[Structure]]:
    """Generate electrostatic ground-state structures for each target ``species`` content."""
    if nstr < 1:
        raise ValueError("nstr must be positive")
    base = _as_structure(struct)
    full = float(base.composition.get(species, 0.0))
    if full <= 0:
        raise ValueError(f"Structure has no {species}")
    states = dict(oxidation_states) if oxidation_states is not None else _oxidation_state_dict(base)
    if contents is None:
        contents = [float(n) for n in range(int(round(full)), 0, -1)]

    results: dict[float, list[Structure]] = {}
    for content in contents:
        if content < 0 or content > full:
            raise ValueError(f"content {content} outside [0, {full}] for {species}")
        if content == full:
            clean = base.copy()
            clean.remove_oxidation_states()
            results[content] = [clean]
            continue
        if content == 0:
            clean = base.copy()
            clean.remove_oxidation_states()
            clean.remove_species([species])
            results[content] = [clean]
            continue
        decorated = _disordered_for_content(base, species, content, full, states)
        candidates = gen_ESGS_structure(decorated, nstr)
        for cand in candidates:
            cand.remove_oxidation_states()
        results[content] = deduplicate(candidates) if dedu else candidates
    return results


def check_layer_equal(
    structure: Structure,
    element: str = "Na",
    target_layers: int = 3,
    EL_Equal: bool = True,
) -> bool:
    """Check whether ``element`` forms at least ``target_layers`` equally populated layers."""
    tol = 0.05
    z = sorted(s.frac_coords[2] for s in structure if element in s.species_string)
    if not z:
        return False

    gaps = [z[i + 1] - z[i] for i in range(len(z) - 1)]
    gaps.append(z[0] + 1.0 - z[-1])
    max_gap_val = max(gaps)
    max_gap_idx = gaps.index(max_gap_val)
    shift = 1.0 - (z[max_gap_idx] + max_gap_val / 2)
    z_shifted = sorted((val + shift) % 1.0 for val in z)

    layers: list[list[float]] = []
    current_layer = [z_shifted[0]]
    for val in z_shifted[1:]:
        if val - current_layer[-1] < tol:
            current_layer.append(val)
        else:
            layers.append(current_layer)
            current_layer = [val]
    layers.append(current_layer)

    layer_num_ok = len(layers) >= target_layers
    counts_equal = len({len(layer) for layer in layers}) == 1 if EL_Equal else True
    return layer_num_ok and counts_equal


def build_redox_disordered_structure(struct: Structure, na_num_now: int) -> Structure:
    """Build an oxidation-state-decorated Na-deintercalated Mn/Fe layered oxide structure."""
    s = struct.copy()
    na_num_full = int(struct.composition["Na"])
    n_removed = na_num_full - na_num_now
    n_mn = int(struct.composition.get("Mn", 0))
    n_fe = int(struct.composition.get("Fe", 0))
    n_mn4 = min(n_removed, n_mn)
    n_fe4 = max(0, n_removed - n_mn)
    if n_fe4 > n_fe:
        raise ValueError("Redox capacity exceeded")

    replace_dict: dict = {Element("Na"): {Species("Na", 1): na_num_now / na_num_full}}
    if n_mn:
        replace_dict[Element("Mn")] = {
            Species("Mn", 3): 1 - n_mn4 / n_mn,
            Species("Mn", 4): n_mn4 / n_mn,
        }
    if n_fe:
        replace_dict[Element("Fe")] = {
            Species("Fe", 3): 1 - n_fe4 / n_fe,
            Species("Fe", 4): n_fe4 / n_fe,
        }
    s.replace_species(replace_dict)
    for i, site in enumerate(s):
        if site.species_string == "O":
            s[i] = Species("O", -2)
    return s


def remove_oxi(struct: Structure) -> Structure:
    """Strip oxidation states from all sites of a structure."""
    s = struct.copy()
    for i, site in enumerate(s):
        sp = site.specie
        if hasattr(sp, "element"):
            s[i] = sp.element
    return s


__all__ = [
    "build_redox_disordered_structure",
    "check_layer_equal",
    "deduplicate",
    "deduplicate_df",
    "deduplicate_dict",
    "gen_ESGS_by_content",
    "gen_ESGS_structure",
    "generate_neb_endpoints",
    "remove_oxi",
]

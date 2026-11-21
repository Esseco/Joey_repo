"""Structure enumeration helpers: electrostatic ground state (ESGS) and NEB endpoints."""

from __future__ import annotations

import random
import warnings
from collections.abc import Iterable

from pymatgen.core import Structure
from pymatgen.transformations.standard_transformations import (
    OrderDisorderedStructureTransformation,
)

from mat_core.struct.core.deduplication import deduplicate


def gen_ESGS_structure(disordered_structure: Structure, nstr: int) -> list[Structure]:
    """Enumerate up to ``nstr`` electrostatic ground-state ordered structures."""
    order = OrderDisorderedStructureTransformation(algo=2, no_oxi_states=False)
    ordered_structure_dict = order.apply_transformation(disordered_structure, nstr)
    return [item["structure"] for item in ordered_structure_dict]


def generate_neb_endpoints(
    fully_intercalated_structure: Structure,
    deintercalated_structure: Structure,
    mobile_ion: str,
    mode: str = "random",
    num_paths_per_ion: int = 1,
    indices: int | Iterable[int] | None = None,
    random_num: int = 3,
    max_distance: float = 5.0,
    dedu: bool = False,
    match_tol: float = 0.6,
    overlap_tol: float = 0.5,
    seed: int | None = None,
) -> list[tuple[Structure, Structure]]:
    """Generate NEB ``(initial, final)`` endpoint pairs for ion-vacancy hops."""
    if num_paths_per_ion < 1 or max_distance <= 0:
        raise ValueError("num_paths_per_ion and max_distance must be positive")
    if mode not in {"select", "random"}:
        raise ValueError("mode must be 'select' or 'random'")

    full_ion_indices = [
        i for i, site in enumerate(fully_intercalated_structure) if site.specie.symbol == mobile_ion
    ]
    remaining_ion_indices = [
        i for i, site in enumerate(deintercalated_structure) if site.specie.symbol == mobile_ion
    ]

    distances = sorted(
        (
            deintercalated_structure.lattice.get_distance_and_image(
                fully_intercalated_structure[i].frac_coords,
                deintercalated_structure[j].frac_coords,
            )[0],
            i,
            j,
        )
        for i in full_ion_indices
        for j in remaining_ion_indices
    )
    full_to_deintercalated: dict[int, int] = {}
    matched_deintercalated_indices: set[int] = set()
    for distance, full_index, deintercalated_index in distances:
        if distance > match_tol:
            break
        if full_index not in full_to_deintercalated and deintercalated_index not in matched_deintercalated_indices:
            full_to_deintercalated[full_index] = deintercalated_index
            matched_deintercalated_indices.add(deintercalated_index)

    vacancies = [i for i in full_ion_indices if i not in full_to_deintercalated]
    if not vacancies:
        raise ValueError(f"No {mobile_ion} vacancy in deintercalated_structure was found")

    deintercalated_to_full = {v: k for k, v in full_to_deintercalated.items()}

    def valid_hop(moving_index: int, vacancy_index: int) -> bool:
        vacancy_frac = fully_intercalated_structure[vacancy_index].frac_coords
        hop_distance = deintercalated_structure.lattice.get_distance_and_image(
            deintercalated_structure[moving_index].frac_coords, vacancy_frac
        )[0]
        return hop_distance >= overlap_tol and not any(
            i != moving_index
            and deintercalated_structure.lattice.get_distance_and_image(
                vacancy_frac, site.frac_coords
            )[0]
            < overlap_tol
            for i, site in enumerate(deintercalated_structure)
        )

    if mode == "select":
        if indices is None:
            raise ValueError("indices is required in select mode")
        selected = [indices] if isinstance(indices, int) else list(indices)
        if invalid := set(selected) - set(remaining_ion_indices):
            raise ValueError(f"Not {mobile_ion} indices in deintercalated_structure: {invalid}")
        selected_hops = []
        for moving_index in selected:
            full_moving_index = deintercalated_to_full[moving_index]
            nearby_hops = sorted(
                (
                    fully_intercalated_structure.get_distance(full_moving_index, vacancy_index),
                    moving_index,
                    vacancy_index,
                )
                for vacancy_index in vacancies
                if 0 < fully_intercalated_structure.get_distance(full_moving_index, vacancy_index) < max_distance
                and valid_hop(moving_index, vacancy_index)
            )
            selected_hops.extend(nearby_hops[:num_paths_per_ion])
    else:
        if random_num < 1:
            raise ValueError("positive random_num is required in random mode")
        rng = random.Random(seed)
        ion_pairs = list(full_to_deintercalated.items())
        rng.shuffle(ion_pairs)
        selected_hops = []
        for full_index, moving_index in ion_pairs:
            shuffled_vacancies = vacancies.copy()
            rng.shuffle(shuffled_vacancies)
            for vacancy_index in shuffled_vacancies:
                distance = fully_intercalated_structure.get_distance(full_index, vacancy_index)
                if 0 < distance < max_distance and valid_hop(moving_index, vacancy_index):
                    selected_hops.append((distance, moving_index, vacancy_index))
                    if len(selected_hops) == random_num:
                        break
            if len(selected_hops) == random_num:
                break
        if len(selected_hops) < random_num:
            warnings.warn(
                f"Requested {random_num} random paths, but only {len(selected_hops)} valid paths were found; returning all.",
                stacklevel=2,
            )

    finals = []
    for _, moving_index, vacancy_index in selected_hops:
        final = deintercalated_structure.copy()
        moving_site = final[moving_index]
        final.replace(
            moving_index,
            moving_site.species,
            fully_intercalated_structure[vacancy_index].frac_coords,
            properties=moving_site.properties,
        )
        finals.append(final)

    if dedu:
        finals = deduplicate(finals)
    return [(deintercalated_structure.copy(), final) for final in finals]

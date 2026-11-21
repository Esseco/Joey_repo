"""mat_core.struct: crystal structure utilities, chemistry, analysis, layered, and phase diagrams."""

from mat_core.struct.analysis import (
    LayeredFrameworkReference,
    analyze_percolation,
    check_structure,
    compact_structure_check,
    estimate_spatial_capacity,
)
from mat_core.struct.chemistry import (
    batch_estimate_mobile_ion_windows,
    batch_estimate_redox_capacity,
    estimate_mobile_ion_window,
    estimate_redox_capacity,
    generate_compositions,
    screen_compositions,
)
from mat_core.struct.core import (
    WyckoffSiteGroup,
    calc_formation_energy,
    deduplicate,
    deduplicate_df,
    deduplicate_dict,
    gen_ESGS_structure,
    generate_neb_endpoints,
    get_supercell_matrices,
    get_wyckoff_sites,
    read_channel_net,
    save_traj_xyz,
    theoretical_specific_capacity,
    traj_to_info,
)

__all__ = [
    "LayeredFrameworkReference",
    "WyckoffSiteGroup",
    "analyze_percolation",
    "batch_estimate_mobile_ion_windows",
    "batch_estimate_redox_capacity",
    "calc_formation_energy",
    "check_structure",
    "compact_structure_check",
    "deduplicate",
    "deduplicate_df",
    "deduplicate_dict",
    "estimate_mobile_ion_window",
    "estimate_redox_capacity",
    "estimate_spatial_capacity",
    "gen_ESGS_structure",
    "generate_compositions",
    "generate_neb_endpoints",
    "get_supercell_matrices",
    "get_wyckoff_sites",
    "read_channel_net",
    "save_traj_xyz",
    "screen_compositions",
    "theoretical_specific_capacity",
    "traj_to_info",
]

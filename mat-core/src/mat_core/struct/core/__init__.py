"""Core crystal structure utilities."""

from mat_core.struct.core.deduplication import deduplicate, deduplicate_df, deduplicate_dict
from mat_core.struct.core.energy import calc_formation_energy, theoretical_specific_capacity
from mat_core.struct.core.enumeration import gen_ESGS_structure, generate_neb_endpoints
from mat_core.struct.core.io import read_channel_net, save_traj_xyz, traj_to_info
from mat_core.struct.core.supercell import get_supercell_matrices
from mat_core.struct.core.wyckoff import WyckoffSiteGroup, get_wyckoff_sites

__all__ = [
    "WyckoffSiteGroup",
    "calc_formation_energy",
    "deduplicate",
    "deduplicate_df",
    "deduplicate_dict",
    "gen_ESGS_structure",
    "generate_neb_endpoints",
    "get_supercell_matrices",
    "get_wyckoff_sites",
    "read_channel_net",
    "save_traj_xyz",
    "theoretical_specific_capacity",
    "traj_to_info",
]

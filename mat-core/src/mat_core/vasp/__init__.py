"""vasp-kit: VASP input generation, output parsing, magnetism, and workflows."""

from mat_core.vasp.inputs.amset_task import generate_amset_task
from mat_core.vasp.inputs.continue_task import continue_task
from mat_core.vasp.inputs.excitation import generate_excited_input
from mat_core.vasp.inputs.followup import generate_followup_task
from mat_core.vasp.inputs.generation import (
    convert_dos_to_unix,
    convert_files_in_directory,
    generate_atomate_input,
    generate_vasp_input,
    get_INCAR_NUPDOWN,
)
from mat_core.vasp.inputs.incar import copy_file, copy_vasp_files, set_incar_tags, update_incar
from mat_core.vasp.results.completed import get_completed_result
from mat_core.vasp.results.dos import read_dos, read_ipr, read_ipr_data
from mat_core.vasp.results.magmom_legacy import check_magnetic_moments, detect_converge
from mat_core.vasp.results.magnetic_check import (
    DEFAULT_EMPIRICAL_RANGES,
    check_batch_magnetic_moments,
    check_dft_magnetic_moments,
    check_layered_oxide_moments,
    infer_tm_oxidation_states,
    read_dft_magnetic_data,
    read_outcar_moments_fast,
    read_poscar_elements_fast,
)
from mat_core.vasp.results.magnetism import read_element_moments, read_magnetic_moments_outcar
from mat_core.vasp.results.reader import read_vasp_output
from mat_core.vasp.results.status import read_vasp_status
from mat_core.vasp.structures.disordered import (
    build_redox_disordered_structure,
    check_layer_equal,
    deduplicate,
    deduplicate_df,
    deduplicate_dict,
    gen_ESGS_by_content,
    gen_ESGS_structure,
    generate_neb_endpoints,
    remove_oxi,
)
from mat_core.vasp.export import vasp_to_chgnet_json, vasp_to_xyz

__all__ = [
    "DEFAULT_EMPIRICAL_RANGES",
    "build_redox_disordered_structure",
    "check_batch_magnetic_moments",
    "check_dft_magnetic_moments",
    "check_layer_equal",
    "check_layered_oxide_moments",
    "check_magnetic_moments",
    "continue_task",
    "convert_dos_to_unix",
    "convert_files_in_directory",
    "copy_file",
    "copy_vasp_files",
    "deduplicate",
    "deduplicate_df",
    "deduplicate_dict",
    "detect_converge",
    "gen_ESGS_by_content",
    "gen_ESGS_structure",
    "generate_amset_task",
    "generate_atomate_input",
    "generate_excited_input",
    "generate_followup_task",
    "generate_neb_endpoints",
    "generate_vasp_input",
    "get_INCAR_NUPDOWN",
    "get_completed_result",
    "infer_tm_oxidation_states",
    "read_dft_magnetic_data",
    "read_dos",
    "read_element_moments",
    "read_ipr",
    "read_ipr_data",
    "read_magnetic_moments_outcar",
    "read_outcar_moments_fast",
    "read_poscar_elements_fast",
    "read_vasp_output",
    "read_vasp_status",
    "remove_oxi",
    "set_incar_tags",
    "update_incar",
    "vasp_to_chgnet_json",
    "vasp_to_xyz",
]

"""One structure, one calculator, one continuous NVT run and replaceable review."""
from dataclasses import dataclass, field
from datetime import datetime, timezone
from itertools import islice
from pathlib import Path
from typing import Callable

import numpy as np
from ase import Atoms
from ase.io import write
from ase.io.trajectory import Trajectory
from mlip_kit.md.dynamics import (MDResult, MDRunner, describe_alkali_state,
                        get_structure_info, prepare_structure)
from mlip_kit.md.transport import describe_cell, save_csv, save_json
from mlip_kit.md.dynamics.structure import estimate_hop_distance

from .analysis import analyze_check
from .archiving import archive_md_output
from .config import ScreeningConfig
from .calculators import create_default_calculator, model_path_for_config
from .review import CheckReport, Decision
from .stopping import TransportStopper
from .stability import assess_framework
from .reporting import initialize_outputs, record_progress, write_summary


@dataclass
class WorkflowResult:
    output_dir: Path
    status: str = "running"
    md: MDResult | None = None
    check_reports: list[Path] = field(default_factory=list)
    last_check: CheckReport | None = None
    error: str | None = None
    relaxation: dict | None = None


def _summary(report: CheckReport) -> dict:
    transport = report.transport
    interval = report.uncertainty
    upper_bounds = report.zero_hop_upper_bounds
    return dict(
        check_index=report.index, phase=report.phase, total_time_ps=report.total_time_ps,
        production_time_ps=report.production_time_ps,
        framework_msd_A2=report.framework.framework_msd_A2,
        rdf_difference=report.framework.rdf_difference,
        coordination_change_fraction=report.framework.coordination_change_fraction,
        framework_status=report.framework_status,
        mobility_status=report.mobility_status,
        n_jumps=None if report.jumps is None else report.jumps.n_jumps,
        n_jumping_ions=None if report.jumps is None else report.jumps.n_jumping_ions,
        site_coverage=None if report.jumps is None else report.jumps.site_coverage,
        plateau_relative_change=report.stop_metrics.get("plateau_relative_change"),
        transport_status=report.transport_status,
        diffusion_cm2_s=None if transport is None else transport.diffusion_cm2_s,
        conductivity_NE_S_cm=None if transport is None else transport.conductivity_NE_S_cm,
        zero_hop_confidence_level=None if upper_bounds is None else upper_bounds.confidence_level,
        zero_hop_diffusion_upper_cm2_s=None if upper_bounds is None else upper_bounds.diffusion_upper_cm2_s,
        zero_hop_conductivity_NE_upper_S_cm=None if upper_bounds is None else upper_bounds.conductivity_NE_upper_S_cm,
        r_squared=None if transport is None else transport.r_squared,
        msd_at_fit_end_A2=report.stop_metrics.get("msd_at_fit_end_A2"),
        msd_threshold_A2=report.stop_metrics.get("msd_threshold_A2"),
        hop_distance_A=report.stop_metrics.get("hop_distance_A"),
        uncertainty_status=None if interval is None else interval.status,
        kinisi_diffusion_median_cm2_s=None if interval is None else interval.diffusion_median_cm2_s,
        kinisi_diffusion_lower_cm2_s=None if interval is None else interval.diffusion_lower_cm2_s,
        kinisi_diffusion_upper_cm2_s=None if interval is None else interval.diffusion_upper_cm2_s,
        kinisi_diffusion_variance_cm4_s2=None if interval is None else interval.diffusion_variance_cm4_s2,
        kinisi_conductivity_NE_median_S_cm=None if interval is None else interval.conductivity_NE_median_S_cm,
        kinisi_conductivity_NE_lower_S_cm=None if interval is None else interval.conductivity_NE_lower_S_cm,
        kinisi_conductivity_NE_upper_S_cm=None if interval is None else interval.conductivity_NE_upper_S_cm,
        action=None if report.decision is None else report.decision.action,
        reason=None if report.decision is None else report.decision.reason,
    )


def _estimate_uncertainty(event: dict, config: ScreeningConfig, report: CheckReport):
    from mlip_kit.md.transport import analyze_diffusion_uncertainty

    fit = report.transport
    with Trajectory(str(event["trajectory_file"]), "r") as frames:
        start = config.steps(config.precheck_ps) // config.trajectory_interval
        return analyze_diffusion_uncertainty(
            islice(frames, start, None), species=config.mobile_species,
            frame_interval_ps=config.frame_interval_ps, axes=config.axes,
            fit_start_ps=fit.fit_start_ps, fit_end_ps=fit.fit_end_ps,
            temperature_K=config.temperature_K, volume_A3=fit.volume_A3,
            ion_charge=config.ion_charge, n_samples=config.uncertainty_samples, seed=config.seed,
        )


def run_screening(
    structure: Atoms | str | Path, *, calculator=None, output_dir: str | Path,
    config: ScreeningConfig | None = None,
    reviewer: Callable[[CheckReport], Decision] | None = None,
    reference_sites: Atoms | str | Path | None = None,
) -> WorkflowResult:
    """Run a supplied SOC structure; output_dir must be new.

    Defaults to local MACE-OMat and a coarse transport stopping rule. An
    injected calculator or reviewer overrides the corresponding default.
    stop_criteria=None with no reviewer restores record-only budget runs.
    reference_sites must supply all mobile sites (including vacancies) in
    the INPUT cell; the same supercell matrix is applied to both inputs.
    A confirmed zero-hop review reports upper bounds. Optional kinisi runs after acceptance of an MSD fit.
    Exceptions are recorded and re-raised. This API does not resume a run.
    """
    if reviewer is not None and not callable(reviewer):
        raise TypeError("reviewer must be callable or None")
    config = ScreeningConfig() if config is None else config
    if not isinstance(config, ScreeningConfig):
        raise TypeError("config must be ScreeningConfig")
    if reference_sites is None:
        raise ValueError("reference_sites is required: supply the full-site reference structure")
    root = Path(output_dir).resolve()
    root.mkdir(parents=True, exist_ok=False)
    result = WorkflowResult(root)
    automatic_review = reviewer is None and config.stop_criteria is not None
    metadata = dict(
        schema_version=1, workflow_version="0.1.0", config=config,
        created_at_utc=datetime.now(timezone.utc).isoformat(),
        input_source=str(Path(structure).resolve()) if isinstance(structure, (str, Path)) else "ASE Atoms",
        calculator_class=None if calculator is None else f"{type(calculator).__module__}.{type(calculator).__name__}",
        default_model=(config.model_label or ("mace-omat" if config.model_type == "mace" else config.model_type))
        if calculator is None else None,
        review_mode="coarse_transport" if automatic_review else ("record_only" if reviewer is None else "caller_supplied"),
        stage="preparing", structure=None,
        reference_source=str(Path(reference_sites).resolve()) if isinstance(reference_sites, (str, Path)) else "ASE Atoms",
    )
    summaries = []
    previous_progress = None
    initialize_outputs(root, metadata)

    def persist() -> None:
        nonlocal previous_progress
        save_json({**metadata, "result": result}, root / "run.json", overwrite=True)
        write_summary(root, metadata, result)
        progress = (metadata["stage"], result.status, len(result.check_reports))
        if progress != previous_progress:
            record_progress(root, metadata, result)
            previous_progress = progress

    persist()
    try:
        atoms = prepare_structure(structure, target_atoms=config.target_atoms)
        state = describe_alkali_state(atoms, mobile_species=config.mobile_species,
                                      configuration_id=config.configuration_id)
        if not atoms.pbc.all():
            raise ValueError("Screening requires full 3D PBC")
        if state.n_mobile_atoms == 0 or state.n_mobile_atoms == len(atoms):
            raise ValueError("Screening requires mobile ions and framework atoms")
        prepared = root / "prepared"
        prepared.mkdir()
        write(str(prepared / "structure.extxyz"), atoms, format="extxyz")
        metadata["structure"] = dict(info=get_structure_info(atoms), alkali_state=state,
                                     cell=describe_cell(atoms), supercell_matrix=atoms.info["process_md_supercell_matrix"])
        original_sites = prepare_structure(reference_sites)
        if not original_sites.pbc.all():
            raise ValueError("reference_sites requires full 3D PBC")
        matrix = np.asarray(atoms.info["process_md_supercell_matrix"])
        if not np.allclose(matrix @ original_sites.cell.array, atoms.cell.array, rtol=1e-9, atol=1e-8):
            raise ValueError("reference_sites must use the input structure cell before supercell expansion")
        sites = prepare_structure(original_sites, supercell_matrix=matrix)
        if sites.get_chemical_symbols().count(config.mobile_species) < state.n_mobile_atoms:
            raise ValueError("reference_sites must contain at least as many mobile species sites as the current structure")
        write(str(prepared / "reference_sites.extxyz"), sites, format="extxyz")
        metadata["jump_reference"] = "supplied_complete_sites"
        metadata["reference_source"] = str(Path(reference_sites).resolve()) if isinstance(reference_sites, (str, Path)) else "ASE Atoms"
        nearest = estimate_hop_distance(sites, species=config.mobile_species)
        metadata["reference_nearest_neighbor_A"] = nearest
        active_reviewer = reviewer
        if automatic_review:
            distance = config.hop_distance_A
            if distance is None:
                distance = nearest
            metadata["hop_distance"] = dict(distance_A=distance,
                source="user_override" if config.hop_distance_A is not None else "reference_mobile_sites",
                limitation="Geometric proxy only; vacancies and allowed migration paths are not inferred.")
            active_reviewer = TransportStopper(hop_distance_A=distance, criteria=config.stop_criteria)
        jump_check_steps = config.zero_hop_check_steps
        if config.jump_analysis and (jump_check_steps is not None or config.stop_criteria is None):
            metadata["stage"] = "checking_jump_backend"
            persist()
            from mlip_kit.md.transport import check_jump_backend
            check_jump_backend()
        if calculator is None:
            metadata["model_path"] = str(model_path_for_config(config))
            metadata["stage"] = "loading_model"
            persist()
            calculator = create_default_calculator(config, atoms=atoms)
            metadata["calculator_class"] = f"{type(calculator).__module__}.{type(calculator).__name__}"
        if config.pre_relax:
            from mlip_kit.md.relax.pre_relax import _run_pre_relax, _validate_pre_relax

            metadata["stage"] = "pre_relaxation"
            persist()
            relax_dir = root / "relaxation"
            relaxation_config = _validate_pre_relax(dict(
                enabled=True, relax_cell=config.relax_cell, optimizer=config.relax_optimizer,
                fmax=config.relax_fmax_ev_A, steps=config.relax_steps,
                maxstep=config.relax_maxstep_A,
                require_convergence=config.require_relax_convergence,
            ))
            relaxed = _run_pre_relax(
                atoms, calculator, relax_dir, relaxation_config,
                model_metadata=dict(model_path=metadata.get("model_path")),
            )
            atoms = relaxed["final_atoms"]
            result.relaxation = {key: value for key, value in relaxed.items() if key != "final_atoms"}
            write(str(prepared / "relaxed_structure.extxyz"), atoms, format="extxyz")
            if config.require_relax_convergence and not relaxed["optimizer_converged"]:
                raise RuntimeError(
                    "Pre-relaxation did not converge; increase relax_steps or set "
                    "require_relax_convergence=False to continue into MD"
                )
            metadata["structure"].update(
                info=get_structure_info(atoms), cell=describe_cell(atoms),
                relaxed_cell=atoms.cell.array.tolist(),
            )
            if config.relax_cell:
                # Apply the same cell deformation to full-site reference positions.
                sites.set_cell(atoms.cell, scale_atoms=True)
                write(str(prepared / "reference_sites.extxyz"), sites, format="extxyz")
                nearest = estimate_hop_distance(sites, species=config.mobile_species)
                metadata["reference_nearest_neighbor_A"] = nearest
                if automatic_review:
                    distance = config.hop_distance_A if config.hop_distance_A is not None else nearest
                    metadata["hop_distance"] = dict(
                        distance_A=distance,
                        source="user_override" if config.hop_distance_A is not None else "reference_mobile_sites",
                        limitation="Geometric proxy only; vacancies and allowed migration paths are not inferred.",
                    )
                    active_reviewer = TransportStopper(hop_distance_A=distance, criteria=config.stop_criteria)
        metadata["stage"] = "md"
        persist()

        def on_segment(event: dict) -> bool:
            elapsed = event["steps_completed"]
            initial = config.steps(config.precheck_ps)
            production_steps = elapsed - initial
            if production_steps < 0 or (
                production_steps % config.steps(config.check_interval_ps)
                and production_steps != jump_check_steps
            ):
                return False
            metadata["stage"] = "analyzing"
            metadata["elapsed_time_ps"] = elapsed * config.timestep_fs / 1000
            metadata["phase"] = "precheck" if elapsed == initial else "production"
            persist()
            report = analyze_check(event, config, len(result.check_reports), reference_sites=sites,
                                   stop_on_instability=automatic_review,
                                   zero_hop_stopper=active_reviewer if automatic_review else None)
            unstable = assess_framework(report, config.framework_criteria)
            directory = root / "checks" / f"{report.index:03d}_{report.phase}"
            path = save_json(report, directory / "report.json")
            result.check_reports.append(path)
            result.last_check = report
            summaries.append(_summary(report))
            if report.msd is not None:
                save_csv([dict(lag_time_ps=t, msd_A2=m, **{f"msd_{axis}_A2": xyz[i] for i, axis in enumerate("xyz")})
                          for t, m, xyz in zip(report.msd.time_ps, report.msd.msd_A2, report.msd.components_A2)],
                         directory / "msd.csv")
            metadata["stage"] = "reviewing"
            persist()
            if automatic_review and unstable:
                decision = Decision("stop", "Framework instability: large, persistently growing framework MSD and changed window-averaged RDF. Melting, amorphization or model error require review; temperature is unchanged.")
            else:
                decision = Decision() if active_reviewer is None else active_reviewer(report)
            if not isinstance(decision, Decision):
                raise TypeError("reviewer must return Decision")
            if decision.action == "accept" and (report.phase != "production" or report.transport_status != "estimated"):
                raise ValueError("accept requires a production transport estimate; precheck/unresolved data cannot be accepted")
            report.decision = decision
            save_json(report, path, overwrite=True)
            if decision.action == "accept" and config.uncertainty_on_stop:
                metadata["stage"] = "uncertainty"
                persist()
                report.uncertainty = _estimate_uncertainty(event, config, report)
                save_json(report, path, overwrite=True)
            summaries[-1] = _summary(report)
            save_csv(summaries, root / "summary.csv", overwrite=True)
            if decision.action != "continue":
                result.status = ("heuristic_ready" if automatic_review else "accepted") if decision.action == "accept" else "needs_review"
                if automatic_review and unstable:
                    result.status = "framework_unstable"
                elif report.zero_hop_upper_bounds is not None:
                    result.status = "zero_hops_upper_bound"
            metadata["stage"] = "md"
            persist()
            return decision.action != "continue"

        result.md = MDRunner(calculator).run(
            atoms, temperature_K=config.temperature_K,
            duration_ps=(config.steps(config.precheck_ps) + config.steps(config.max_production_ps)) * config.timestep_fs / 1000,
            timestep_fs=config.timestep_fs, output_dir=root / "md",
            trajectory_interval=config.trajectory_interval, seed=config.seed,
            segment_ps=config.backend_segment_ps, on_segment=on_segment,
        )
        if result.status == "running":
            result.status = "budget_exhausted"
        metadata["stage"] = "finished"
        persist()  # Finish all analysis and final structure exports before archiving.
        if config.compress_trajectory:
            metadata["stage"] = "archiving"
            persist()
            source = result.md.trajectory
            try:
                metadata["trajectory_archive"] = archive_md_output(result.md)
                metadata["stage"] = "finished"
                persist()  # All manifests must point to the verified archive first.
                Path(source).unlink()
            except Exception as exc:
                metadata["trajectory_archive"] = dict(
                    status="failed", error=f"{type(exc).__name__}: {exc}",
                    source_retained=Path(source).is_file(),
                )
                metadata["stage"] = "finished"
                persist()
        return result
    except (Exception, KeyboardInterrupt) as exc:
        result.status = "failed"
        result.error = f"{type(exc).__name__}: {exc}"
        if summaries:
            save_csv(summaries, root / "summary.csv", overwrite=True)
        persist()
        raise

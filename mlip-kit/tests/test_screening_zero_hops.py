import csv
import json

import pytest
from ase import Atoms
from ase.calculators.emt import EMT
from ase.io.trajectory import Trajectory

from mlip_kit.md import dynamics, transport
from mlip_kit.md.screening import CheckReport, ScreeningConfig, TransportStopper, run_screening
from mlip_kit.md.screening import analysis, workflow
from mlip_kit.md.transport.jumps import JumpResult


def _jumps(n_frames, count=0, coverage=1.0):
    return JumpResult("Li", 1, 0.2, 0.8, 2, 2, n_frames, "explicit_reference", "test",
                      status="estimated", n_jumps=count, site_coverage=coverage,
                      minimum_ion_site_coverage=coverage)


def test_screening_stops_at_20ps_with_zero_hop_limits_without_kinisi(tmp_path, monkeypatch):
    atoms = Atoms("Li2O", positions=[[0, 0, 0], [2, 0, 0], [4, 4, 4]], cell=[10, 10, 10], pbc=True)
    config = ScreeningConfig(
        target_atoms=None, pre_relax=False, precheck_ps=5, check_interval_ps=15,
        max_production_ps=30, timestep_fs=1000, trajectory_interval=1,
        temperature_K=800, hop_distance_A=2, ion_charge=2, uncertainty_on_stop=True,
    )

    def run_segments(_runner, atoms, *, output_dir, duration_ps, segment_ps, on_segment, **kwargs):
        path = output_dir / "frames.traj"
        path.parent.mkdir()
        with Trajectory(path, "w") as trajectory:
            for _ in range(round(duration_ps) + 1):
                trajectory.write(atoms)
        for steps in range(round(segment_ps), round(duration_ps) + 1, round(segment_ps)):
            if on_segment(dict(steps_completed=steps, trajectory_file=path, log_file=path)):
                break
        return dynamics.MDResult(None, trajectory=path, steps_completed=steps)

    def unexpected_kinisi(*args, **kwargs):
        pytest.fail("Zero-hop limit must not require kinisi")

    def insufficient_msd(frames, **kwargs):
        assert len(list(frames)) < 21, "Zero-hop limit must be available before the MSD fit"
        raise ValueError("Not enough data for pymatgen multi-origin MSD: test production prefix")

    monkeypatch.setattr(workflow.MDRunner, "run", run_segments)
    monkeypatch.setattr(transport, "check_jump_backend", lambda: None)
    monkeypatch.setattr(transport, "analyze_jumps", lambda frames, **kwargs: _jumps(len(list(frames))))
    monkeypatch.setattr(transport, "check_uncertainty_backend", unexpected_kinisi)
    monkeypatch.setattr(workflow, "_estimate_uncertainty", unexpected_kinisi)
    monkeypatch.setattr(analysis, "calculate_msd", insufficient_msd)
    monkeypatch.setattr(analysis, "validate_framework", lambda *args, **kwargs: dynamics.ValidationResult(
        ("O",), framework_msd_A2=0.1, framework_msd_curve_A2=[0.1] * 8, rdf_difference=0.1,
    ))
    monkeypatch.setattr(analysis, "summarize_md_log", lambda *args, **kwargs: {})

    output = tmp_path / "screening"
    result = run_screening(atoms, reference_sites=atoms, calculator=EMT(), output_dir=output, config=config)
    assert result.status == "zero_hops_upper_bound"
    assert result.md.steps_completed == 25
    report = json.loads(result.check_reports[-1].read_text(encoding="utf-8"))
    assert report["production_time_ps"] == 20
    assert report["jumps"]["n_frames"] == 21
    assert report["transport"] is None and report["uncertainty"] is None
    bounds = report["zero_hop_upper_bounds"]
    assert bounds["confidence_level"] == 0.95
    assert bounds["diffusion_upper_cm2_s"] == pytest.approx(4.992887e-6)
    assert bounds["conductivity_NE_upper_S_cm"] == pytest.approx(0.09283019)
    with (output / "summary.csv").open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    assert float(rows[-1]["zero_hop_diffusion_upper_cm2_s"]) == bounds["diffusion_upper_cm2_s"]
    summary = json.loads((output / "results/summary.json").read_text(encoding="utf-8"))
    assert summary["zero_hop_upper_bounds"] == bounds


@pytest.mark.parametrize("time_ps, count, coverage", [(19, 0, 1.0), (20, None, 1.0), (20, 0, 0.7), (20, 1, 1.0)])
def test_screening_zero_hop_limit_requires_confirmed_absence(time_ps, count, coverage):
    report = CheckReport(1, "production", time_ps + 5, time_ps, None, None,
                         jumps=_jumps(time_ps + 1, count, coverage))
    stopper = TransportStopper(hop_distance_A=2.8)
    stopper.check_zero_hops(report, volume_A3=1500, temperature_K=800, ion_charge=1, dimensions=3)
    assert report.zero_hop_upper_bounds is None
    assert stopper(report).action == "continue"

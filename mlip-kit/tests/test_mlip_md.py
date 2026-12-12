"""Smoke and unit tests for mlip-md."""

from __future__ import annotations

import numpy as np
from ase import Atoms
from ase.calculators.emt import EMT
from ase.optimize import BFGS

import mlip_kit.md
import mlip_kit.md.benchmark
import mlip_kit.md.dynamics
import mlip_kit.md.relax
import mlip_kit.md.screening
import mlip_kit.md.transport


def test_public_imports_and_screening_preset() -> None:
    preset = mlip_kit.md.screening.screening_preset(temperature_K=600)
    assert preset.temperature_K == 600
    assert callable(mlip_kit.md.create_mlip_calculator)
    assert callable(mlip_kit.md.MDRunner)
    assert callable(mlip_kit.md.relax.MLIPRelaxer)
    assert callable(mlip_kit.md.dynamics.run_md)
    assert callable(mlip_kit.md.transport.DXR_MSD)

    from pymatgen.core import Lattice, Structure
    from mlip_kit.al.physics_features import extract_features

    s = Structure(
        Lattice.cubic(4.2),
        ["Na", "Mn", "O", "O"],
        [[0.0, 0.0, 0.0], [0.5, 0.5, 0.5], [0.5, 0.5, 0.0], [0.0, 0.5, 0.5]],
    )
    res = extract_features(s, sets=["geometry"])
    assert "geom.a" in res.values


def test_ase_emt_md_smoke(tmp_path) -> None:
    atoms = Atoms(
        "Cu4",
        positions=[[0, 0, 0], [1.8, 1.8, 0], [1.8, 0, 1.8], [0, 1.8, 1.8]],
        cell=[3.6, 3.6, 3.6],
        pbc=True,
    )
    atoms.positions[0] += np.array([0.05, 0.0, 0.0])
    atoms.calc = EMT()
    opt = BFGS(atoms, logfile=None)
    opt.run(fmax=0.05, steps=10)
    assert len(atoms) == 4


def test_benchmark_cli_runs_cpu_speed_stages():
    import json
    from pathlib import Path
    from tempfile import TemporaryDirectory

    import yaml
    from ase.build import bulk
    from ase.io import write

    from mlip_kit.md.benchmark.__main__ import main

    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        write(root / "cu.extxyz", bulk("Cu", cubic=True))
        config = root / "speed.yaml"
        config.write_text(yaml.safe_dump({
            "output_dir": "result",
            "models": [{"id": "emt", "type": "emt"}],
            "structures": [{"id": "cu", "path": "cu.extxyz"}],
            "relax": {"steps": 5},
            "md": {"steps": 2, "trajectory_interval": 1, "log_interval": 1},
        }), encoding="utf-8")

        assert main(["speed", str(config)]) == 0
        stage_root = root / "result" / "speed" / "emt" / "cu"
        md = json.loads((stage_root / "md" / "result.json").read_text())
        relax = json.loads((stage_root / "relax" / "result.json").read_text())
        assert md["status"] == "completed"
        assert md["steps_completed"] == 2
        assert md["steps_per_second"] > 0
        assert relax["status"] == "completed"
        assert relax["force_evaluations"] > 0
        assert relax["force_count_definition"] == "ASE_logging_wrapper_force_requests_may_use_backend_cache"


def test_benchmark_cli_finalizes_kokkos_after_main(monkeypatch):
    import sys
    from types import SimpleNamespace

    import pytest

    from mlip_kit.md.benchmark import __main__ as cli

    events = []
    runtime = SimpleNamespace(
        _kokkos_is_initialized=lambda: True,
        _finalize_kokkos=lambda: events.append("finalized"),
    )

    def main():
        monkeypatch.setitem(sys.modules, "symmetrix", runtime)
        events.append("benchmark returned")
        return 1

    monkeypatch.setattr(cli, "main", main)
    with pytest.raises(SystemExit) as exc:
        cli._run_cli()
    assert exc.value.code == 1
    assert events == ["benchmark returned", "finalized"]

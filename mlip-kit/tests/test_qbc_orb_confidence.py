import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes
from ase.io import write
import numpy as np
import pytest

from mlip_kit.al.qbc import batch
from mlip_kit.md.benchmark import registry
from mlip_kit.md.calculators import create_mlip_calculator
from mlip_kit.md.model_config import model_config


class _TestCalculator(Calculator):
    implemented_properties = ["energy", "forces", "stress"]

    def __init__(self, probabilities):
        super().__init__()
        self.probabilities = probabilities
        edges = np.arange(51, dtype=float) ** 2 / 10000
        self.model = SimpleNamespace(heads={"confidence": SimpleNamespace(bin_edges=edges)})

    def calculate(self, atoms=None, properties=None, system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        self.results = dict(energy=0.0, forces=np.zeros((len(atoms), 3)), stress=np.zeros(6))
        if self.probabilities is not None:
            self.results["confidence"] = self.probabilities


@pytest.mark.parametrize("uses_adapter", [False, True])
def test_orb_factory_retains_confidence_only_when_requested(monkeypatch, uses_adapter):
    probabilities = np.eye(50)[[2]]
    model, adapter = object(), object()

    class ORBCalculator(_TestCalculator):
        implemented_properties = [*_TestCalculator.implemented_properties, "confidence"]

        def __init__(self, loaded, *, device, atoms_adapter=None):
            assert loaded is model
            assert atoms_adapter is (adapter if uses_adapter else None)
            super().__init__(probabilities)

    pretrained = SimpleNamespace(orb_v3_conservative_inf_omat=lambda **_: (model, adapter)
                                if uses_adapter else model)
    monkeypatch.setitem(sys.modules, "orb_models", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "orb_models.forcefield", SimpleNamespace(pretrained=pretrained))
    calculator_module = "inference.calculator" if uses_adapter else "calculator"
    monkeypatch.setitem(sys.modules, f"orb_models.forcefield.{calculator_module}",
                        SimpleNamespace(ORBCalculator=ORBCalculator))
    atoms = Atoms("Cu")
    for options in ({}, {"retain_confidence": True}, {"retain_confidence": False}):
        atoms.calc = create_mlip_calculator(model_config("orb", device="cpu", **options))
        np.testing.assert_array_equal(atoms.get_forces(), [[0, 0, 0]])
        if options.get("retain_confidence"):
            np.testing.assert_array_equal(atoms.calc.results["confidence"], probabilities)
        else:
            assert "confidence" not in atoms.calc.implemented_properties
            assert "confidence" not in atoms.calc.results


@pytest.mark.parametrize("orb_has_confidence", [True, False])
def test_predict_records_only_requested_orb_confidence(monkeypatch, orb_has_confidence):
    with TemporaryDirectory() as temporary:
        root = Path(temporary)
        structure = root / "structures.extxyz"
        write(structure, Atoms("Cu3", positions=[[0, 0, 0], [1, 0, 0], [2, 0, 0]]))
        profile = root / "profile.json"
        checkpoint = root / "checkpoint"
        checkpoint.write_bytes(b"synthetic")
        profile.write_text(json.dumps({"weights_root": str(root), "models": {
            "orb": {"checkpoint": checkpoint.name, "model_name": "orb-v3-conservative-inf-omat"},
            "mace": {"checkpoint": checkpoint.name},
        }}))
        cache = root / "predictions"
        probabilities = np.eye(50)[[9, 2, 9]]

        def calculator(job):
            if job["type"] == "orb":
                assert job["parameters"]["model_name"] == "orb-v3-conservative-inf-omat"
                assert job["parameters"]["retain_confidence"] is True
                return _TestCalculator(probabilities if orb_has_confidence else None)
            return _TestCalculator(None)

        def run_worker(profile, module_flag, module_name, worker, job, **options):
            return SimpleNamespace(returncode=batch._worker(job))

        monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(version=SimpleNamespace(cuda=None)))
        monkeypatch.setattr(registry, "create_calculator", calculator)
        monkeypatch.setattr(batch, "_subprocess", run_worker)
        argv = ["mlip-qbc", "predict", str(structure), "--config", str(profile),
                "--models", "orb,mace", "--device", "cpu", "--output", str(cache)]
        monkeypatch.setattr(sys, "argv", [*argv, "--orb-confidence"])
        assert batch.main() == int(not orb_has_confidence)
        assert "orb_confidence" not in batch._load(cache / "mace" / "000000001.json")
        orb = batch._load(cache / "orb" / "000000001.json")
        if orb_has_confidence:
            result = orb["orb_confidence"]
            assert {k: result[k] for k in ("atom_error_bins", "max_error_bin", "max_error_bin_atom_index")} == {
                "atom_error_bins": [9, 2, 9], "max_error_bin": 9, "max_error_bin_atom_index": 0,
            }
            np.testing.assert_allclose(result["atom_force_mae_ranges_eV_A"],
                                       [[0.0081, 0.01], [0.0004, 0.0009], [0.0081, 0.01]])
            assert result["atom_force_mae_midpoints_eV_A"] == pytest.approx([0.00905, 0.00065, 0.00905])
            assert result["max_force_mae_range_eV_A"] == pytest.approx([0.0081, 0.01])
            assert result["max_force_mae_midpoint_eV_A"] == pytest.approx(0.00905)
            assert batch.main() == 0
            assert batch._load(cache / "orb" / "report.json")["new_predictions"] == 0
        else:
            assert orb["status"] == "error"
            assert "Expected ORB-v3 confidence probabilities" in orb["error"]

        manifest = (cache / "manifest.json").read_bytes()
        monkeypatch.setattr(sys, "argv", argv)
        with pytest.raises(ValueError, match="confidence setting differs"):
            batch.main()
        assert (cache / "manifest.json").read_bytes() == manifest

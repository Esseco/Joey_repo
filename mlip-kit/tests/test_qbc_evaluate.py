import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import write
import pytest

from mlip_kit.al.qbc.batch import main
from mlip_kit.md.benchmark.storage import file_hash


@pytest.mark.parametrize("vasp_export", [False, True])
def test_evaluate_cached_predictions(monkeypatch, vasp_export):
    with TemporaryDirectory() as temporary:
        root = Path(temporary)
        reference = root / "dft.extxyz"
        frames = [Atoms("Na", positions=[[0, 0, 0]]),
                  Atoms("NaO", positions=[[0, 0, 0], [1, 0, 0]])]
        for atoms in frames:
            energy = -2.0 * len(atoms)
            forces = [[1, 0, 0]] * len(atoms)
            if vasp_export:
                import numpy as np

                atoms.info["REF_energy"] = energy
                atoms.arrays["REF_forces"] = np.asarray(forces)
            else:
                atoms.calc = SinglePointCalculator(atoms, energy=energy, forces=forces)
        write(reference, frames)
        cache = root / "predictions"
        models = ("mace", "orb")
        for model in models:
            (cache / model).mkdir(parents=True)
        manifest = {"input_sha256": file_hash(reference), "models": dict.fromkeys(models, True)}
        (cache / "manifest.json").write_text(json.dumps(manifest))
        for model in models:
            for index, atoms in enumerate(frames, 1):
                forces = [[1, 0, 0]] * len(atoms)
                if model == "mace" and index == 2:
                    forces[-1] = [4, 4, 0]
                row = dict(index=index, structure_id=str(index), numbers=atoms.numbers.tolist(),
                           status="ok", model_id=model, checkpoint=model + ".pt", forces_eV_A=forces,
                           energy_eV=-2.0 * len(atoms) + (2 if model == "mace" else 0))
                (cache / model / f"{index:09d}.json").write_text(json.dumps(row))
        report = root / "evaluation.json"
        monkeypatch.setattr(sys, "argv", ["mlip-qbc", "evaluate", str(reference), "--output", str(cache),
                                          "--models", "mace,orb", "--report", str(report)])
        assert main() == 0
        result = json.loads(report.read_text())["models"]
        mace = result["mace"]
        assert mace["force_mae_eV_A"] == pytest.approx(7 / 9)
        assert mace["force_rmse_eV_A"] == pytest.approx(5 / 3)
        assert mace["energy_mae_eV_per_atom"] == pytest.approx(1.5)
        assert mace["energy_rmse_eV_per_atom"] == pytest.approx(2.5**0.5)
        assert mace["structures"][1]["max_force_error_eV_A"] == pytest.approx(5)
        assert mace["structures"][1]["max_force_error_atom_index"] == 1
        assert mace["structures"][1]["max_force_error_element"] == "O"
        assert mace["structures"][1]["energy_error_eV"] == 2
        assert result["orb"]["force_rmse_eV_A"] == 0

        sys.argv[sys.argv.index("--models") + 1] = "mace"
        assert main() == 0
        assert list(json.loads(report.read_text())["models"]) == ["mace"]

        frames[0].positions[0, 0] = 0.5
        write(reference, frames)
        with pytest.raises(ValueError, match="different input file"):
            main()

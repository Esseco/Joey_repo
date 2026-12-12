import json
import sys

import numpy as np
import pytest

from mlip_kit.al.qbc.batch import main
from mlip_kit.al.qbc.metrics import force_statistics


def test_liu_reduces_atom_before_model_and_selects_correct_mean():
    forces = np.zeros((3, 2, 3))
    forces[:, :, 0] = [[0, 4], [2, 0], [7, 1]]
    weights = np.array([1, 2, 7]) / 10
    result = force_statistics(forces, weights)

    def expected(center, w):
        maxima = [max(np.linalg.norm(force - center, axis=1)) for force in forces]
        return np.sqrt(np.average(np.square(maxima), weights=w))

    assert result["liu_u0"] == pytest.approx(expected(forces.mean(axis=0), None))
    assert result["liu_u1"] == pytest.approx(expected(forces.mean(axis=0), weights))
    assert result["liu_u2"] == pytest.approx(expected(np.average(forces, axis=0, weights=weights), weights))
    np.testing.assert_allclose(result["force_component_variance"], np.var(forces, axis=0))


def test_qbc_uses_published_force_rmse_only_for_matching_checkpoints(tmp_path, monkeypatch):
    cache = tmp_path / "predictions"
    models = {
        "eqv2": ("eqV2_31M_omat.pt", 0.0),
        "sevennet-omat": ("checkpoint_sevennet_omat.pth", 1.0),
        "orb-direct-20": ("orb-v3-direct-20-omat-20250404.ckpt", 3.0),
        "grace-3l": ("GRACE-3L-OMAT-large-ft-AM", 4.0),
    }
    for model, (checkpoint, x) in models.items():
        directory = cache / model
        directory.mkdir(parents=True)
        (directory / "metadata.json").write_text(json.dumps({"parameters": {"model_path": checkpoint}}))
        (directory / "000000001.json").write_text(json.dumps({
            "status": "ok", "index": 1, "structure_id": "na-1",
            "numbers": [11], "forces_eV_A": [[x, 0, 0]],
        }))
    (cache / "manifest.json").write_text(json.dumps({"models": dict.fromkeys(models, True)}))
    report = tmp_path / "qbc.json"

    def run(selection, *options):
        monkeypatch.setattr(sys, "argv", ["mlip-qbc", "qbc", "--output", str(cache),
                            "--models", selection, "--report", str(report), *options])
        return main()

    selection = "eqv2,sevennet-omat,orb-direct-20"
    assert run(selection, "--liu-omat24") == 0
    published = json.loads(report.read_text())
    assert published["force_rmse_eV_A"] == {"eqv2": 0.243, "sevennet-omat": 0.254, "orb-direct-20": 0.506}
    assert published["weight_source"]["doi"] == "10.1038/s41524-025-01905-x"
    weights = np.reciprocal([0.243, 0.254, 0.506])
    np.testing.assert_allclose(list(published["model_weights"].values()), weights / weights.sum())
    with pytest.raises(ValueError, match="No Liu Table S1 mapping for: grace-3l"):
        run(selection + ",grace-3l", "--liu-omat24")
    (cache / "eqv2" / "metadata.json").write_text(
        json.dumps({"parameters": {"model_path": "eqV2_86M_omat.pt"}}))
    with pytest.raises(ValueError, match="checkpoint or modal"):
        run(selection, "--liu-omat24")
    assert run(selection + ",grace-3l") == 0
    equal = json.loads(report.read_text())["structures"][0]
    assert equal["liu_u1"] == pytest.approx(equal["liu_u0"])
    assert equal["liu_u2"] == pytest.approx(equal["liu_u0"])

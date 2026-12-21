"""Smoke and unit tests for vasp-kit."""

from __future__ import annotations

import pytest
from pymatgen.core import Lattice, Structure

import mat_core.vasp
import mat_core.vasp.inputs
import mat_core.vasp.results
import mat_core.vasp.static_workflow
import mat_core.vasp.structures
import mat_core.vasp.workflows
from mat_core.vasp.workflows.atomate_runner import kpoint_generator_options


def test_nupdown_and_dedup_reuse() -> None:
    s = Structure(
        Lattice.cubic(4.2),
        ["Na", "Fe", "Mn", "O", "O"],
        [[0.0, 0.0, 0.0], [0.5, 0.5, 0.5], [0.5, 0.0, 0.0], [0.5, 0.5, 0.0], [0.0, 0.5, 0.5]],
    )
    nup = mat_core.vasp.get_INCAR_NUPDOWN(s)
    assert nup > 0
    assert len(mat_core.vasp.deduplicate([s, s.copy()])) == 1


def test_check_layer_equal() -> None:
    s = Structure(
        Lattice.orthorhombic(3.0, 3.0, 12.0),
        ["Na", "Na", "Na", "O"],
        [[0.0, 0.0, 0.1], [0.0, 0.0, 0.4], [0.0, 0.0, 0.7], [0.5, 0.5, 0.25]],
    )
    assert mat_core.vasp.check_layer_equal(s, element="Na", target_layers=3, EL_Equal=True)


def test_kpoint_centering_is_a_generator_option() -> None:
    settings = {"reciprocal_density": 64, "force_gamma": False}
    assert kpoint_generator_options(settings) == {
        "user_kpoints_settings": {"reciprocal_density": 64},
        "force_gamma": False,
    }
    assert settings["force_gamma"] is False
    assert kpoint_generator_options(None) == {"user_kpoints_settings": {}}
    with pytest.raises(ValueError, match="boolean"):
        kpoint_generator_options({"force_gamma": "False"})


@pytest.mark.parametrize("flag", [True, False, None])
def test_static_job_passes_centering_outside_the_mesh(monkeypatch, flag):
    import sys
    from types import SimpleNamespace
    from mat_core.vasp.workflows.atomate_runner import _job

    def maker(**kwargs):
        return SimpleNamespace(make=lambda structure: kwargs["input_set_generator"])

    monkeypatch.setitem(sys.modules, "atomate2.vasp.jobs.core",
                        SimpleNamespace(RelaxMaker=maker, StaticMaker=maker, NonSCFMaker=maker))
    monkeypatch.setitem(sys.modules, "atomate2.vasp.sets.core",
                        SimpleNamespace(RelaxSetGenerator=dict, StaticSetGenerator=dict, NonSCFSetGenerator=dict))
    settings = {"reciprocal_density": 48}
    if flag is not None:
        settings["force_gamma"] = flag
    result = _job("static", object(), None, {"kpoints_settings": {"static": settings}})
    assert result["user_kpoints_settings"] == {"reciprocal_density": 48}
    assert result.get("force_gamma") is flag
    assert ("force_gamma" in result) == (flag is not None)

"""Regression tests for ordering plan validation and interrupted publication."""

import json

import pytest
from pymatgen.core import Lattice, Structure

from mlip_kit.layered_mc.ordering import api


@pytest.fixture
def plan_input(tmp_path):
    reference = Structure(
        Lattice.hexagonal(3.2, 10.0),
        ["Na", "Ni", "O", "O"],
        [[0, 0, 0], [0, 0, 0.5], [1 / 3, 2 / 3, 0.2], [2 / 3, 1 / 3, 0.8]],
    )
    model = tmp_path / "dummy.model"
    model.write_text("injected evaluator", encoding="utf-8")
    return dict(
        reference=reference, phase="O1", tm_ratios={"Ni": 1}, na_content=1,
        oxidation_states={"Na": 1, "Ni": 3, "O": -2},
        model={"version": "test", "model_path": str(model)},
        options={"workers": 1, "chains_per_H": 1, "initial_pool_size": 1, "max_steps": 1, "min_distance": 1.5},
    )


def test_ordering_h_rejects_c_axis_mixing_and_accepts_c_repeats(plan_input):
    with pytest.raises(ValueError, match="preserve the basal plane"):
        api.plan_ordering_search(**plan_input, h_matrices=[[2, 0, 1], [0, 2, 0], [0, 0, 1]])
    with pytest.raises(ValueError, match="positive c repeat"):
        api.plan_ordering_search(**plan_input, h_matrices=[[-1, 0, 0], [0, 1, 0], [0, 0, -1]])
    H = [[1, 0, 0], [0, 1, 0], [1, 0, 2]]
    assert api.plan_ordering_search(**plan_input, h_matrices=H)["matrices"][0]["H"] == H


@pytest.fixture
def prepared(plan_input, tmp_path):
    plan = api.plan_ordering_search(**plan_input, h_matrices=[[1, 0], [0, 1]])
    root = tmp_path / "search"
    api.prepare_ordering_search(plan, root)
    return root


def test_ordering_no_valid_candidates_is_not_reported_as_completed(prepared):
    def evaluate(structure, _context):
        return dict(energy_per_atom=-1.0, structure=structure, converged=True, phase="X")

    result = api.run_ordering_search(prepared, evaluator=evaluate)
    assert result["status"] == "no_valid_candidates"
    assert result["representative_count"] == 0
    chain, = result["chains"]
    assert chain["status"] == chain["stop_reason"] == "no_valid_initial_state"
    assert api.inspect_ordering_search(prepared)["status"] == "no_valid_candidates"


def test_ordering_export_interruption_resumes_without_restarting_search(prepared, monkeypatch):
    calls = []

    def evaluate(structure, context):
        calls.append(context["occupation_key"])
        return dict(energy_per_atom=-1.0, structure=structure, converged=True, phase="O1")

    original_write = api.write_json
    original_execute = api.ThreadPoolExecutor

    def interrupted_write(path, value):
        if path.name == "result_manifest.json":
            raise OSError("simulated interruption")
        original_write(path, value)

    with monkeypatch.context() as patch:
        patch.setattr(api, "write_json", interrupted_write)
        with pytest.raises(OSError, match="simulated interruption"):
            api.run_ordering_search(prepared, evaluator=evaluate)
    assert not (prepared / "result.json").exists()

    def fail_restart(*args, **kwargs):
        pytest.fail("completed search restarted during export recovery")

    with monkeypatch.context() as patch:
        patch.setattr(api, "ThreadPoolExecutor", fail_restart)
        result = api.run_ordering_search(prepared, evaluator=evaluate)
        assert result["status"] == "completed"
        assert result["representative_count"] == 1
    assert len(calls) == 1
    assert not (prepared / "search_summary.json").exists()
    assert api.inspect_ordering_search(prepared)["plan_id"] == result["plan_id"]

    # An older exporter could leave a completed result before binding/manifest.
    (prepared / "result_manifest.json").unlink()
    (prepared / "result.json").write_text(
        json.dumps({"plan_id": result["plan_id"], "status": "completed"}), encoding="utf-8",
    )
    assert api.run_ordering_search(prepared, evaluator=evaluate)["status"] == "completed"
    assert len(calls) == 1
    assert api.inspect_ordering_search(prepared)["representative_count"] == 1


@pytest.mark.parametrize("remove", [False, True])
def test_published_structure_corruption_is_not_recertified(prepared, remove):
    def evaluate(structure, context):
        return dict(energy_per_atom=-1.0, structure=structure, converged=True, phase="O1")

    api.run_ordering_search(prepared, evaluator=evaluate)
    manifest = prepared / "result_manifest.json"
    before = manifest.read_bytes()
    structure = next(prepared.glob("matrices/*/structures/*.vasp"))
    if remove:
        structure.unlink()
    else:
        structure.write_text("damaged", encoding="utf-8")
    with pytest.raises(ValueError, match="checksum mismatch"):
        api.run_ordering_search(prepared, evaluator=evaluate)
    assert manifest.read_bytes() == before


def test_failed_claim_requires_reconciliation_before_empty_result(prepared):
    def fail(structure, context):
        raise RuntimeError("expected evaluator failure")

    for _ in range(2):
        assert api.run_ordering_search(prepared, evaluator=fail)["status"] == "partial_failure"
    assert api.inspect_ordering_search(prepared)["status"] == "partial_failure"

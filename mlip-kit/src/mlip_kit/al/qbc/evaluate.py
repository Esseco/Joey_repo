"""Compare cached MLIP predictions with DFT labels on the same frames."""

import numpy as np
from ase.calculators.calculator import PropertyNotImplementedError
from ase.io import iread

from ...md.benchmark.storage import file_hash, output_lock, write_json


def evaluate(args, load):
    cache = args.output.resolve()
    reference = args.input.resolve(strict=True)
    report = args.report.resolve()
    if report == reference or report.is_relative_to(cache):
        raise ValueError("Write the evaluation report outside the prediction cache and reference file")

    with output_lock(cache):
        manifest = load(cache / "manifest.json")
        digest = file_hash(reference)
        if manifest["input_sha256"] != digest:
            raise ValueError("Prediction cache was generated from a different input file")
        for model in args.models:
            if not manifest["models"].get(model):
                raise ValueError(f"Complete predictions required for: {model}")

        models = {model: {"structures": []} for model in args.models}
        absolute_force_sums = dict.fromkeys(args.models, 0.0)
        squared_force_sums = dict.fromkeys(args.models, 0.0)
        components = 0
        for index, atoms in enumerate(iread(reference, index=":"), 1):
            structure_id = str(atoms.info.get("structure_id", index))
            label = f"frame {index} ({structure_id})"
            try:
                if "REF_energy" in atoms.info or "REF_forces" in atoms.arrays:
                    reference_energy = float(atoms.info["REF_energy"])
                    reference_forces = np.asarray(atoms.arrays["REF_forces"], dtype=float)
                else:
                    reference_energy = float(atoms.get_potential_energy(apply_constraint=False))
                    reference_forces = np.asarray(atoms.get_forces(apply_constraint=False), dtype=float)
            except (KeyError, RuntimeError, PropertyNotImplementedError) as exc:
                raise ValueError(f"DFT energy and forces required for {label}") from exc
            if (not len(atoms) or reference_forces.shape != (len(atoms), 3)
                    or not np.isfinite(reference_forces).all() or not np.isfinite(reference_energy)):
                raise ValueError(f"Invalid DFT energy or forces for {label}")
            components += reference_forces.size

            for model, result in models.items():
                path = cache / model / f"{index:09d}.json"
                if not path.is_file():
                    raise ValueError(f"Missing cached prediction for {model}, {label}")
                row = load(path)
                if (row["status"] != "ok" or row["model_id"] != model or row["index"] != index
                        or row["structure_id"] != structure_id or row["numbers"] != atoms.numbers.tolist()):
                    raise ValueError(f"Inconsistent cached prediction for {model}, {label}")
                energy_error = float(row["energy_eV"]) - reference_energy
                forces = np.asarray(row["forces_eV_A"], dtype=float)
                if (forces.shape != reference_forces.shape or not np.isfinite(forces).all()
                        or not np.isfinite(energy_error)):
                    raise ValueError(f"Invalid cached energy or forces for {model}, {label}")
                force_error = forces - reference_forces
                squared_force_error = np.square(force_error)
                absolute_force_sums[model] += float(np.abs(force_error).sum())
                squared_force_sums[model] += float(squared_force_error.sum())
                squared_atom_errors = squared_force_error.sum(axis=1)
                atom_index = int(squared_atom_errors.argmax())
                result["structures"].append(dict(
                    index=index, structure_id=structure_id, n_atoms=len(atoms),
                    max_force_error_eV_A=float(np.sqrt(squared_atom_errors[atom_index])),
                    max_force_error_atom_index=atom_index, max_force_error_element=atoms[atom_index].symbol,
                    energy_error_eV=energy_error, energy_error_eV_per_atom=energy_error / len(atoms),
                ))

        if not components:
            raise ValueError("No DFT frames found")
        if file_hash(reference) != digest:
            raise ValueError("DFT input file changed during evaluation")
        for model, result in models.items():
            energy_errors = np.asarray([row["energy_error_eV_per_atom"] for row in result["structures"]])
            result.update(
                force_mae_eV_A=absolute_force_sums[model] / components,
                force_rmse_eV_A=float(np.sqrt(squared_force_sums[model] / components)),
                energy_mae_eV_per_atom=float(np.abs(energy_errors).mean()),
                energy_rmse_eV_per_atom=float(np.sqrt(np.square(energy_errors).mean())),
            )
        write_json(report, {"input_sha256": digest, "n_structures": index, "models": models})
    return 0

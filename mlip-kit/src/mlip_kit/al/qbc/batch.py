"""Run one checkpoint per subprocess and compute QBC from cached ASE outputs."""

import argparse
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from time import perf_counter
import traceback

from ...md.benchmark.storage import file_hash, output_lock, write_json


MODELS = json.loads(Path(__file__).with_name("models.json").read_text(encoding="utf-8"))


def _load(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _models(value, *, from_cache=False):
    models = list(MODELS) if value == "all" else value.split(",")
    if len(set(models)) != len(models) or any(not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", name) for name in models):
        raise argparse.ArgumentTypeError("Choose unique model IDs with letters, numbers, hyphens or underscores")
    if not from_cache and set(models) - MODELS.keys():
        raise argparse.ArgumentTypeError(f"Choose unique models from {', '.join(MODELS)}")
    return models


def _profiles(path, models):
    config = _load(path)
    root = (path.parent / Path(config["weights_root"]).expanduser()).resolve()
    for name in models:
        model = MODELS[name]
        override = config.get("models", {}).get(name, {})
        interpreter = config.get("python", {}).get(model["environment"], sys.executable)
        checkpoint = Path(override.get("checkpoint", model["checkpoint"])).expanduser()
        parameters = {**model.get("parameters", {}), "model_path": str(root / checkpoint)}
        if model["package"] == "orb-models" and "model_name" in override:
            parameters["model_name"] = override["model_name"]
        yield {
            "type": name, "environment": model["environment"], "package": model["package"],
            "python": str((path.parent / Path(interpreter).expanduser()).resolve()),
            "parameters": parameters,
            "reference": model["reference"],
        }


def _subprocess(profile, *args, gpu=None, **kwargs):
    env = os.environ.copy()
    source = str(Path(__file__).resolve().parents[3])
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (source, env.get("PYTHONPATH"))))
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = gpu
    return subprocess.run([profile["python"], *map(str, args)], env=env, **kwargs)


def _doctor(profiles):
    probe = """import sys, importlib.metadata as m
print("  Python", sys.version.split()[0])
for name in sys.argv[1:]:
    try:
        print(" ", name, m.version(name))
    except m.PackageNotFoundError:
        print(" ", name, "missing")
try:
    import torch
    print("  CUDA runtime:", torch.version.cuda, "available:", torch.cuda.is_available())
except ImportError:
    pass
"""
    for profile in profiles:
        checkpoint = Path(profile["parameters"]["model_path"])
        status = "present" if checkpoint.is_file() and checkpoint.stat().st_size else "missing"
        print(f'{profile["type"]}: {profile["python"]} | {status} {checkpoint}', flush=True)
        try:
            _subprocess(profile, "-c", probe, "ase", "torch", profile["package"], timeout=20)
        except (OSError, subprocess.TimeoutExpired) as exc:
            print(f"  Python probe failed: {exc}", file=sys.stderr)


def _predict(args, profiles):
    out = args.output.resolve()
    source = args.input.resolve(strict=True)
    if args.orb_confidence and not any(profile["package"] == "orb-models" for profile in profiles):
        raise ValueError("--orb-confidence requires an ORB model in --models")
    with output_lock(out):
        digest = file_hash(source)
        manifest_path = out / "manifest.json"
        manifest = _load(manifest_path) if manifest_path.is_file() else {"input_sha256": digest, "models": {}}
        if manifest["input_sha256"] != digest:
            raise ValueError("Output already contains predictions for a different input file")
        batch_hash = file_hash(__file__)
        for profile in profiles:
            directory = out / profile["type"]
            metadata = directory / "metadata.json"
            if not metadata.is_file():
                continue
            cached = _load(metadata)
            confidence = args.orb_confidence and profile["package"] == "orb-models"
            if (cached.get("orb_confidence", False) != confidence
                    or cached.get("implementation", {}).get(Path(__file__).name) != batch_hash):
                raise ValueError("Cached prediction code or confidence setting differs. "
                                 f"Use a fresh output directory: {directory}")
        failed = False
        for profile in profiles:
            name = profile["type"]
            job = {**profile, "device": args.device, "input": str(source)}
            if args.orb_confidence and profile["package"] == "orb-models":
                job["orb_confidence"] = True
                job["parameters"] = {**profile["parameters"], "retain_confidence": True}
            job_path = out / f"{name}.job.json"
            write_json(job_path, job)
            manifest["models"][name] = False
            write_json(manifest_path, manifest)
            try:
                with (out / f"{name}.log").open("w", encoding="utf-8") as log:
                    result = _subprocess(profile, "-m", __spec__.name, "_worker", job_path,
                                         gpu=args.gpu, stdout=log, stderr=subprocess.STDOUT)
                success = result.returncode == 0
            except OSError as exc:
                (out / f"{name}.log").write_text(str(exc), encoding="utf-8")
                success = False
            manifest["models"][name] = success
            write_json(manifest_path, manifest)
            failed |= not success
            print(f"{name}: {'ok' if success else 'failed'} ({out / (name + '.log')})")
    return int(failed)


def _worker(job_path):
    import numpy as np
    import torch
    from ase.io import iread
    from ...md.benchmark.registry import create_calculator

    job = _load(job_path)
    name = job["type"]
    record_confidence = job.get("orb_confidence", False)
    checkpoint = Path(job["parameters"]["model_path"])
    if not checkpoint.is_file() or not checkpoint.stat().st_size:
        raise FileNotFoundError(f"Missing or empty checkpoint: {checkpoint}")
    if job["device"] == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in this interpreter")
    versions = {}
    for package in ("ase", "numpy", "torch", job["package"], "e3nn",
                    "torch-geometric", "torch-scatter", "torch-sparse"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            pass
    identity = {
        "schema": 1, "input_sha256": file_hash(job["input"]),
        "model_id": name, "checkpoint_sha256": file_hash(checkpoint),
        "parameters": job["parameters"], "device": job["device"],
        "python": sys.version, "executable": sys.executable, "packages": versions,
        "gpu": torch.cuda.get_device_name() if job["device"] == "cuda" else None,
        "torch_cuda": torch.version.cuda,
        "implementation": {path.name: file_hash(path) for path in (
            Path(__file__), Path(__file__).parents[2] / "md" / "calculators.py",
            Path(__file__).parents[2] / "md" / "model_config.py",
            Path(__file__).parents[2] / "md" / "benchmark" / "registry.py")},
    }
    if record_confidence:
        identity["orb_confidence"] = True
    directory = Path(job_path).parent / name
    metadata = directory / "metadata.json"
    if metadata.is_file() and _load(metadata) != identity:
        raise ValueError(f"Cached model inputs differ. Use a fresh output directory: {directory}")
    write_json(metadata, identity)
    calc = None
    confidence_edges = None
    count = failures = written = 0
    for count, atoms in enumerate(iread(job["input"], index=":"), 1):
        row_path = directory / f"{count:09d}.json"
        if row_path.is_file() and _load(row_path)["status"] == "ok":
            continue
        row = {"index": count, "structure_id": str(atoms.info.get("structure_id", count)),
               "numbers": atoms.numbers.tolist(), "model_id": name,
               "checkpoint": checkpoint.name}
        started = perf_counter()
        try:
            if calc is None:
                calc = create_calculator(job)
                started = perf_counter()
            atoms.calc = calc
            energy = float(atoms.get_potential_energy(apply_constraint=False))
            forces = np.asarray(atoms.get_forces(apply_constraint=False))
            stress = np.asarray(atoms.get_stress(voigt=True, apply_constraint=False))
            if (forces.shape != (len(atoms), 3) or stress.shape != (6,)
                    or not all(np.isfinite(x).all() for x in (energy, forces, stress))):
                raise ValueError("Calculator returned invalid energy, forces or stress")
            if record_confidence:
                probabilities = np.asarray(calc.results.get("confidence"), dtype=float)
                if (not len(atoms) or probabilities.shape != (len(atoms), 50)
                        or not np.isfinite(probabilities).all() or (probabilities < 0).any()
                        or not np.allclose(probabilities.sum(axis=1), 1, atol=1e-5, rtol=0)):
                    raise ValueError("Expected ORB-v3 confidence probabilities with shape (n_atoms, 50)")
                if confidence_edges is None:
                    try:
                        edges = np.asarray(calc.model.heads["confidence"].bin_edges.tolist(), dtype=float)
                    except (AttributeError, KeyError) as exc:
                        raise ValueError("ORB-v3 confidence head does not expose its error bin edges") from exc
                    if (edges.shape != (probabilities.shape[1] + 1,) or not np.isfinite(edges).all()
                            or edges[0] != 0 or not (np.diff(edges) > 0).all()):
                        raise ValueError("Invalid ORB-v3 confidence error bin edges")
                    confidence_edges = edges
                bins = probabilities.argmax(axis=1)
                atom_index = int(bins.argmax())
                ranges = np.column_stack((confidence_edges[bins], confidence_edges[bins + 1]))
                midpoints = ranges.mean(axis=1)
                row["orb_confidence"] = dict(
                    atom_error_bins=bins.tolist(), max_error_bin=int(bins[atom_index]),
                    max_error_bin_atom_index=atom_index,
                    atom_force_mae_ranges_eV_A=ranges.tolist(),
                    atom_force_mae_midpoints_eV_A=midpoints.tolist(),
                    max_force_mae_range_eV_A=ranges[atom_index].tolist(),
                    max_force_mae_midpoint_eV_A=float(midpoints[atom_index]),
                )
            row.update(status="ok", energy_eV=energy, forces_eV_A=forces.tolist(),
                       stress_eV_A3=stress.tolist())
            written += 1
        except Exception as exc:
            row.update(status="error", error=str(exc))
            failures += 1
            traceback.print_exc()
        row["seconds"] = perf_counter() - started
        write_json(row_path, row)
        if calc is None:
            break
    report = {"structures_seen": count, "new_predictions": written,
              "failures": failures, "torch_peak_allocated_bytes": None}
    if job["device"] == "cuda" and written:
        report["torch_peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
    write_json(directory / "report.json", report)
    print(json.dumps(report))
    return int(not count or bool(failures))


def _paper_rmse(output, model_ids):
    table = _load(Path(__file__).with_name("liu_omat24_table_s1.json"))
    references = {row["joey_id"]: row for row in table["models"] if "joey_id" in row}
    missing = [model for model in model_ids if model not in references]
    if missing:
        raise ValueError(f"No Liu Table S1 mapping for: {', '.join(missing)}. Supply project RMSE for all models with --rmse.")
    for model in model_ids:
        ref = references[model]
        parameters = _load(output / model / "metadata.json")["parameters"]
        filename = parameters["model_path"].replace("\\", "/").rsplit("/", 1)[-1]
        checkpoints = (ref["checkpoint"], ref.get("checkpoint_alias"))
        if filename not in checkpoints or parameters.get("modal") != ref.get("modal"):
            raise ValueError(f"Cached checkpoint or modal for {model} does not match Liu Table S1")
    source = {key: table[key] for key in ("doi", "table", "dataset")}
    return [references[model]["force_rmse"] for model in model_ids], source


def _qbc(args):
    from .metrics import force_statistics, inverse_rmse_weights

    if len(args.models) < 2:
        raise ValueError("QBC requires at least two models")
    if args.report.resolve().is_relative_to(args.output.resolve()):
        raise ValueError("Write the QBC report outside the prediction cache")
    with output_lock(args.output):
        manifest = _load(args.output / "manifest.json")
        unavailable = [name for name in args.models if not manifest["models"].get(name)]
        if unavailable:
            raise ValueError(f"Complete predictions required for: {', '.join(unavailable)}")
        paths = [sorted((args.output / name).glob("[0-9]*.json")) for name in args.models]
        if not paths[0] or any(len(group) != len(paths[0]) for group in paths):
            raise ValueError("Cached models have different numbers of structures")
        weights = None
        source = "equal"
        errors = None
        if args.rmse:
            mapping = _load(args.rmse)
            missing = [model for model in args.models if model not in mapping]
            if missing:
                raise ValueError(f"Missing force RMSE for: {', '.join(missing)}")
            errors = [float(mapping[name]) for name in args.models]
            source = "user_supplied"
        elif args.liu_omat24:
            errors, source = _paper_rmse(args.output, args.models)
        if errors is not None:
            weights = inverse_rmse_weights(errors).tolist()
        results = []
        for group in zip(*paths, strict=True):
            rows = [_load(path) for path in group]
            first = rows[0]
            keys = ("index", "structure_id", "numbers")
            if any(row["status"] != "ok" or any(row[k] != first[k] for k in keys) for row in rows):
                raise ValueError(f"Inconsistent predictions for structure {first['structure_id']}")
            summary = force_statistics([row["forces_eV_A"] for row in rows], weights)
            results.append(dict(index=first["index"], structure_id=first["structure_id"], **summary))
        model_weights = ([1 / len(args.models)] * len(args.models) if weights is None
                         else [weight / sum(weights) for weight in weights])
        write_json(args.report, {
            "models": args.models,
            "inverse_rmse_relative_weights": weights,
            "model_weights": dict(zip(args.models, model_weights)),
            "force_rmse_eV_A": None if errors is None else dict(zip(args.models, errors)),
            "weight_source": source,
            "structures": results,
        })
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    doctor = commands.add_parser("doctor")
    predict = commands.add_parser("predict")
    qbc = commands.add_parser("qbc")
    evaluate_cmd = commands.add_parser("evaluate", help="Compare cached energy and forces with DFT labels")
    worker = commands.add_parser("_worker")
    worker.add_argument("job", type=Path)
    for command in (doctor, predict):
        command.add_argument("--models", type=_models, default="all")
    qbc.add_argument("--models", type=lambda value: _models(value, from_cache=True), default="all")
    evaluate_cmd.add_argument("--models", type=lambda value: _models(value, from_cache=True), required=True)
    for command in (doctor, predict):
        command.add_argument("--config", type=Path, required=True)
    for command in (predict, qbc, evaluate_cmd):
        command.add_argument("--output", type=Path, required=True)
    predict.add_argument("input", type=Path)
    predict.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    predict.add_argument("--gpu", help="CUDA_VISIBLE_DEVICES override, e.g. 0")
    predict.add_argument("--orb-confidence", action="store_true",
                         help="Save ORB-v3 per-atom error bins, ranges and midpoints")
    rmse_source = qbc.add_mutually_exclusive_group()
    rmse_source.add_argument("--rmse", type=Path, help="JSON mapping model IDs to force RMSE in eV/angstrom")
    rmse_source.add_argument("--liu-omat24", action="store_true",
                             help="Use Liu et al. Table S1 OMat24 force RMSE for matching cached models")
    qbc.add_argument("--report", type=Path, required=True)
    evaluate_cmd.add_argument("input", type=Path, help="Same ASE-readable DFT-labeled file used by predict")
    evaluate_cmd.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "_worker":
        return _worker(args.job)
    if args.command == "qbc":
        return _qbc(args)
    if args.command == "evaluate":
        from .evaluate import evaluate

        return evaluate(args, _load)
    profiles = list(_profiles(args.config.resolve(), args.models))
    if args.command == "doctor":
        _doctor(profiles)
        return 0
    return _predict(args, profiles)


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Generate and validate VASP static inputs directly via pymatgen MPStaticSet."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from pymatgen.core import Structure
from pymatgen.io.vasp.inputs import Kpoints
from pymatgen.io.vasp.sets import MPStaticSet


def validate_frame_dir(frame_dir: Path, expected_incar: dict) -> list[str]:
    """Validate INCAR, KPOINTS (line 2 == '0'), and POSCAR in ``frame_dir``."""
    errors: list[str] = []
    for req in ("INCAR", "KPOINTS", "POSCAR"):
        p = frame_dir / req
        if not p.exists() or p.stat().st_size == 0:
            errors.append(f"{frame_dir.name}: missing or empty {req}")
    if errors:
        return errors

    kp_lines = (frame_dir / "KPOINTS").read_text(encoding="utf-8", errors="ignore").splitlines()
    if len(kp_lines) < 4 or kp_lines[1].strip() != "0":
        line2 = kp_lines[1].strip() if len(kp_lines) >= 2 else "<EOF>"
        errors.append(f"{frame_dir.name}: KPOINTS line 2 must be '0', got {line2!r}")

    incar_text = (frame_dir / "INCAR").read_text(encoding="utf-8", errors="ignore").upper()
    for key in ("ENCUT", "ISMEAR", "NCORE", "KPAR"):
        if key in expected_incar and key not in incar_text:
            errors.append(f"{frame_dir.name}: INCAR missing {key}")

    return errors


def generate_inputs(
    config: dict,
    pool_dir: Path,
    out_dir: Path,
    pool_ids_path: Path,
    write_potcar: bool = False,
) -> list[str]:
    """Generate inputs/<pool_id>/ directly via pymatgen MPStaticSet + Kpoints."""
    vasp_cfg = config["vasp_static"]
    overrides = vasp_cfg["incar_overrides"]
    gamma_mesh = tuple(vasp_cfg["kpoints_gamma"])
    potcar_mapping = vasp_cfg.get("potcar_mapping")
    functional = vasp_cfg.get("functional", "PBE")

    poscars = sorted(pool_dir.glob("*.vasp")) + sorted(pool_dir.glob("POSCAR*"))
    if not poscars:
        raise FileNotFoundError(f"No .vasp or POSCAR* files found in {pool_dir}")

    out_dir.mkdir(parents=True, exist_ok=True)
    pool_ids: list[str] = []
    kpoints = Kpoints.gamma_automatic(kpts=gamma_mesh)

    for src in poscars:
        pid = src.stem
        frame_dir = out_dir / pid
        struct = Structure.from_file(str(src))
        vset = MPStaticSet(
            struct,
            user_incar_settings=overrides,
            user_kpoints_settings=kpoints,
            user_potcar_functional=functional,
            user_potcar_settings=potcar_mapping,
        )
        vset.write_input(
            str(frame_dir),
            make_dir_if_not_present=True,
            include_cif=False,
            potcar_spec=not write_potcar,
        )
        (frame_dir / "meta.json").write_text(
            json.dumps({"pool_id": pid, "source_poscar": str(src)}, indent=2) + "\n",
            encoding="utf-8",
        )
        pool_ids.append(pid)

    pool_ids_path.write_text("\n".join(pool_ids) + "\n", encoding="utf-8")
    return pool_ids


def check_all(out_dir: Path, pool_ids_path: Path, expected_incar: dict) -> tuple[int, list[str]]:
    """Validate all frames listed in ``pool_ids_path``."""
    ids = [ln.strip() for ln in pool_ids_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    all_errors: list[str] = []
    for pid in ids:
        all_errors.extend(validate_frame_dir(out_dir / pid, expected_incar))
    return len(ids), all_errors


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate and validate VASP static inputs via pymatgen.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--pool-dir", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--pool-ids", type=Path, required=True)
    parser.add_argument("--write-potcar", action="store_true", help="Write real POTCAR instead of POTCAR.spec")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()

    config = json.loads(args.config.read_text(encoding="utf-8"))
    if not args.check_only:
        if args.pool_dir is None:
            raise ValueError("--pool-dir is required unless --check-only is set")
        generate_inputs(config, args.pool_dir, args.out_dir, args.pool_ids, write_potcar=args.write_potcar)

    total, errors = check_all(args.out_dir, args.pool_ids, config["vasp_static"]["incar_overrides"])
    if errors:
        print(f"VALIDATION FAILED ({len(errors)} errors across {total} frames):")
        for err in errors[:20]:
            print("  -", err)
        raise SystemExit(1)
    print(f"VALIDATION PASSED: {total} frames in {args.out_dir}")


if __name__ == "__main__":
    main()

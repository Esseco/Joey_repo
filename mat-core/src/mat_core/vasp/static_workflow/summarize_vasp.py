#!/usr/bin/env python3
"""Summarize one VASP static calculation without depending on caller cwd.

OUTCAR and OSZICAR are always resolved from the explicit ``--outdir`` path.
"""
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

SCF_LINE = re.compile(r"^\s*(?:DAV|RMM|CG)\s*:", re.M)
IONIC_LINE = re.compile(r"^\s*\d+\s+F=", re.M)
MAG_LINE = re.compile(r"mag\s*=\s*([-+0-9.eE]+)")
ENERGY_RE = re.compile(r"energy\s+without\s+entropy=\s*([-+0-9.eE]+)")
STRESS_RE = re.compile(r"in kB\s+([-\d.\s]+)")
NIONS_RE = re.compile(r"NIONS\s*=\s*(\d+)")
CPU_RE = re.compile(r"Total CPU time used \(sec\):\s*([0-9.]+)")


def parse_max_force(outcar_text: str) -> float | None:
    """Return max absolute atomic force component (eV/A) from the last block."""
    if "TOTAL-FORCE (eV/Angst)" not in outcar_text:
        return None
    block = outcar_text.split("TOTAL-FORCE (eV/Angst)")[-1]
    parts = block.split("---")
    if len(parts) < 2:
        return None
    forces: list[float] = []
    for line in parts[1].strip().splitlines():
        cols = line.split()
        if len(cols) >= 6:
            try:
                forces.append(max(abs(float(cols[3])), abs(float(cols[4])), abs(float(cols[5]))))
            except ValueError:
                pass
    return max(forces) if forces else None


def summarize_outdir(outdir: Path, pool_id: str, wall_s: float | None = None) -> dict:
    """Parse OUTCAR/OSZICAR in ``outdir`` and write ``probe_summary.json``."""
    resolved = outdir.resolve()
    outcar = resolved / "OUTCAR"
    oszicar = resolved / "OSZICAR"

    outcar_text = outcar.read_text(encoding="utf-8", errors="ignore") if outcar.exists() else ""
    oszicar_text = oszicar.read_text(encoding="utf-8", errors="ignore") if oszicar.exists() else ""

    energies = [float(m) for m in ENERGY_RE.findall(outcar_text)]
    e0 = energies[-1] if energies else None

    nions_match = NIONS_RE.search(outcar_text)
    nions = int(nions_match.group(1)) if nions_match else None
    e_per_atom = (e0 / nions) if (e0 is not None and nions) else None

    stress_matches = STRESS_RE.findall(outcar_text)
    stress = [float(v) for v in stress_matches[-1].split()[:6]] if stress_matches else None

    cpu_match = CPU_RE.search(outcar_text)
    total_cpu_s = float(cpu_match.group(1)) if cpu_match else None

    electronic_scf_steps = len(SCF_LINE.findall(oszicar_text))
    ionic_lines = IONIC_LINE.findall(oszicar_text)
    ionic_steps = len(ionic_lines)

    mag_matches = MAG_LINE.findall(oszicar_text)
    total_moment = float(mag_matches[-1]) if mag_matches else None
    mag_ok = total_moment is not None and math.isfinite(total_moment)

    converged = "aborting loop because EDIFF is reached" in outcar_text

    summary = {
        "pool_id": pool_id,
        "source_outcar": str(outcar),
        "E0_eV": e0,
        "E_per_atom_eV": e_per_atom,
        "max_force_eV_A": parse_max_force(outcar_text),
        "stress_kB": stress,
        "converged": converged,
        "electronic_scf_steps": electronic_scf_steps,
        "ionic_steps": ionic_steps,
        "total_moment_uB": total_moment,
        "n_scf": ionic_steps,
        "wall_s": wall_s,
        "total_cpu_s": total_cpu_s,
        "magnetization_ok": mag_ok,
    }
    (resolved / "probe_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize a single VASP static directory.")
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--pool-id", required=True)
    parser.add_argument("--wall-s", type=float, default=None)
    args = parser.parse_args()
    summary = summarize_outdir(args.outdir, args.pool_id, args.wall_s)
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()

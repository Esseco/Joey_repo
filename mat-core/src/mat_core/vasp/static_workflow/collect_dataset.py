#!/usr/bin/env python3
"""Collect per-frame probe_summary.json into static_summary.csv and failed_ids.txt."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from summarize_vasp import summarize_outdir

CSV_FIELDS = [
    "pool_id",
    "converged",
    "E0_eV",
    "E_per_atom_eV",
    "max_force_eV_A",
    "electronic_scf_steps",
    "ionic_steps",
    "total_moment_uB",
    "wall_s",
    "total_cpu_s",
    "source_outcar",
]


def collect_results(
    pool_ids_path: Path,
    results_dir: Path,
    reparse_missing: bool = False,
) -> tuple[list[dict], list[str]]:
    """Collect summaries for all frames in ``pool_ids_path``."""
    ids = [ln.strip() for ln in pool_ids_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    rows: list[dict] = []
    failed_ids: list[str] = []

    for pid in ids:
        frame_dir = results_dir / pid
        summary_file = frame_dir / "probe_summary.json"
        if reparse_missing and (frame_dir / "OUTCAR").exists() and not summary_file.exists():
            summarize_outdir(frame_dir, pid)

        if not summary_file.exists():
            rows.append({"pool_id": pid, "converged": False})
            failed_ids.append(pid)
            continue

        data = json.loads(summary_file.read_text(encoding="utf-8"))
        rows.append(data)
        if not data.get("converged"):
            failed_ids.append(pid)

    results_dir.mkdir(parents=True, exist_ok=True)
    csv_path = results_dir / "static_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    (results_dir / "failed_ids.txt").write_text(
        ("\n".join(failed_ids) + "\n") if failed_ids else "",
        encoding="utf-8",
    )
    return rows, failed_ids


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect VASP static results into CSV.")
    parser.add_argument("--pool-ids", type=Path, required=True)
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--reparse-missing", action="store_true")
    args = parser.parse_args()

    rows, failed = collect_results(args.pool_ids, args.results_dir, args.reparse_missing)
    ok_count = len(rows) - len(failed)
    print(f"COLLECTED: total={len(rows)} converged={ok_count} failed_or_missing={len(failed)}")


if __name__ == "__main__":
    main()

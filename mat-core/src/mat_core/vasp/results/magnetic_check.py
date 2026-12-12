"""Read-only VASP local-moment diagnostics and fast batch outlier detection.

Never modifies DFT directories and never serves as a magnetic ground-state proof.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import reduce
import gzip
import itertools
import math
import os
from pathlib import Path
import statistics
import time
from typing import Iterable, Mapping, Sequence

RANGES: dict[str, tuple[float, float]] = {"Fe": (3.5, 4.5), "Mn": (3.0, 4.0)}
DEFAULT_EMPIRICAL_RANGES = RANGES

_DEFAULT_FIXED_VALENCES: dict[str, int] = {
    "Li": 1, "Na": 1, "K": 1, "Rb": 1, "Cs": 1,
    "Mg": 2, "Ca": 2, "Sr": 2, "Ba": 2, "Zn": 2, "Cd": 2,
    "Al": 3, "Ga": 3, "In": 3, "Sc": 3, "Y": 3, "La": 3,
    "Ti": 4, "Zr": 4, "Hf": 4, "Si": 4, "Ge": 4, "Sn": 4,
    "Nb": 5, "Ta": 5, "Mo": 6, "W": 6,
    "O": -2, "S": -2, "Se": -2, "Te": -2,
    "F": -1, "Cl": -1, "Br": -1, "I": -1, "N": -3,
}

# Ordered by preference when multiple integer charge-neutral assignments exist.
_TM_OX_CANDIDATES: dict[str, tuple[int, ...]] = {
    "Ni": (2, 3, 4),
    "Cu": (2, 3, 1),
    "Co": (3, 4, 2),
    "Fe": (3, 4, 2),
    "Mn": (4, 3, 2),
    "Cr": (3, 4, 6),
    "V": (4, 3, 5),
    "Ru": (4, 3, 5),
    "Rh": (3, 4),
    "Ir": (4, 3),
}

_MAGNETIC_TMS = frozenset(_TM_OX_CANDIDATES)


def _resolve_vasp_file(directory: Path, name: str) -> Path | None:
    """Locate plain or gzipped VASP file without monty/pymatgen overhead."""
    for suffix in ("", ".gz"):
        candidate = directory / f"{name}{suffix}"
        if candidate.is_file():
            return candidate
    return None


def _open_text_fast(path: Path):
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8", errors="ignore")
    return path.open("r", encoding="utf-8", errors="ignore")


def read_poscar_elements_fast(path_or_dir: str | Path) -> list[str]:
    """Parse per-atom element symbols from POSCAR/CONTCAR lines 6-7 without pymatgen.

    Falls back to ``pymatgen.core.Structure.from_file`` only for non-VASP5 headers.
    """
    target = Path(path_or_dir)
    if target.is_dir():
        poscar = _resolve_vasp_file(target, "POSCAR") or _resolve_vasp_file(target, "CONTCAR")
        if poscar is None:
            raise FileNotFoundError(f"No POSCAR or CONTCAR found in {target}")
    else:
        poscar = target

    lines: list[str] = []
    with _open_text_fast(poscar) as handle:
        for _ in range(8):
            line = handle.readline()
            if not line:
                break
            lines.append(line.strip())

    if len(lines) >= 7:
        symbols = lines[5].split()
        counts_raw = lines[6].split()
        if symbols and len(symbols) == len(counts_raw) and all(s.isalpha() for s in symbols):
            try:
                counts = [int(c) for c in counts_raw]
            except ValueError:
                counts = []
            if len(counts) == len(symbols) and all(c > 0 for c in counts):
                elements: list[str] = []
                for sym, cnt in zip(symbols, counts):
                    elements.extend([sym] * cnt)
                return elements

    from monty.os.path import zpath
    from pymatgen.core import Structure

    struct = Structure.from_file(zpath(poscar))
    return [site.specie.symbol for site in struct]


def _parse_last_magnetization_block(
    lines: Sequence[str], n_atoms: int
) -> tuple[list[float] | list[list[float]], float | None, bool] | None:
    """Extract the final magnetization table from a sequence of OUTCAR lines."""
    blocks: dict[str, tuple[list[float], float | None]] = {}
    i = 0
    total_lines = len(lines)
    while i < total_lines:
        line = lines[i]
        if "magnetization (" in line:
            low = line.lower()
            axis = None
            for cand in ("x", "y", "z"):
                if f"magnetization ({cand})" in low:
                    axis = cand
                    break
            if axis is not None:
                if axis == "x":
                    # New ionic step starts at magnetization (x).
                    blocks = {}
                j = i + 1
                values: list[float] = []
                tot_val: float | None = None
                while j < total_lines:
                    s = lines[j].strip()
                    j += 1
                    if not s or s.startswith("---") or s.startswith("# of ion"):
                        continue
                    parts = s.split()
                    if parts[0].isdigit():
                        try:
                            values.append(float(parts[-1]))
                        except ValueError:
                            break
                        continue
                    if parts[0].lower() == "tot":
                        try:
                            tot_val = float(parts[-1])
                        except ValueError:
                            tot_val = None
                        break
                    # Any other non-table text ends the block.
                    break
                if len(values) == n_atoms:
                    blocks[axis] = (values, tot_val)
                i = j
                continue
        i += 1

    if "x" not in blocks:
        return None
    if "y" in blocks and "z" in blocks:
        mx, tx = blocks["x"]
        my, _ = blocks["y"]
        mz, _ = blocks["z"]
        vec = [[vx, vy, vz] for vx, vy, vz in zip(mx, my, mz)]
        return vec, None, True
    mx, tx = blocks["x"]
    return mx, tx, False


def _read_tail_lines(path: Path, tail_bytes: int) -> list[str]:
    """Read the last ``tail_bytes`` of a plain OUTCAR file as text lines."""
    size = path.stat().st_size
    start = max(0, size - tail_bytes)
    with path.open("rb") as handle:
        if start > 0:
            handle.seek(start)
        chunk = handle.read()
    text = chunk.decode("utf-8", errors="ignore")
    lines = text.splitlines()
    if start > 0 and lines:
        # Drop potentially partial first line after seek.
        lines = lines[1:]
    return lines


def read_outcar_moments_fast(
    directory: str | Path,
    *,
    elements: Sequence[str] | None = None,
    tail_bytes: int = 262144,
) -> dict:
    """Fast read-only reader for the final OUTCAR local magnetic moments.

    For uncompressed OUTCAR files, reads only the tail (expanding up to 4 MiB if
    needed) instead of loading multi-megabyte ionic trajectories into memory.
    """
    root = Path(directory)
    if elements is None:
        elements_list = read_poscar_elements_fast(root)
    else:
        elements_list = list(elements)
    n_atoms = len(elements_list)

    raw = {
        "schema": "vasp-final-site-moments-v1",
        "unit": "mu_B",
        "elements": elements_list,
        "moments": None,
        "sites": [],
        "status": "unavailable",
        "noncollinear": False,
    }

    outcar = _resolve_vasp_file(root, "OUTCAR")
    if outcar is None:
        raw["read_error"] = f"FileNotFoundError: OUTCAR not found in {root}"
        return raw

    try:
        parsed = None
        if outcar.suffix == ".gz":
            # Stream gzipped OUTCAR keeping only the latest magnetization section.
            with gzip.open(outcar, "rt", encoding="utf-8", errors="ignore") as handle:
                tail_buf: list[str] = []
                capturing = False
                for line in handle:
                    if "magnetization (x)" in line.lower():
                        tail_buf = [line]
                        capturing = True
                    elif capturing:
                        tail_buf.append(line)
                        if len(tail_buf) > max(4096, 4 * n_atoms + 128):
                            capturing = False
            if tail_buf:
                parsed = _parse_last_magnetization_block(tail_buf, n_atoms)
        else:
            file_size = outcar.stat().st_size
            window = max(tail_bytes, 4096)
            max_window = min(file_size, max(4 * 1024 * 1024, tail_bytes * 16))
            while True:
                lines = _read_tail_lines(outcar, window)
                parsed = _parse_last_magnetization_block(lines, n_atoms)
                if parsed is not None or window >= file_size or window >= max_window:
                    break
                window = min(file_size, window * 4)

        if parsed is None:
            raise ValueError("missing or incomplete final magnetization table")

        moments, total_local_moment, noncollinear = parsed
        flattened = (
            [c for vec in moments for c in vec] if noncollinear else moments
        )
        if not all(math.isfinite(m) for m in flattened):
            raise ValueError("nonfinite magnetization values")

        raw["noncollinear"] = noncollinear
        raw.update(
            status="available",
            moments=moments,
            sites=[
                {"atom_index": idx, "element": el, "moment": mom}
                for idx, (el, mom) in enumerate(zip(elements_list, moments))
            ],
            total_local_moment=None if noncollinear else (
                total_local_moment if total_local_moment is not None else sum(moments)
            ),
            source="OUTCAR_final_local_projection",
        )
    except (OSError, ValueError, KeyError, TypeError, IndexError) as error:
        raw["read_error"] = f"{type(error).__name__}: {error}"
    return raw


def _reduced_formula(counts: Mapping[str, int | float]) -> str:
    """Build a deterministic reduced formula string from element counts."""
    int_counts = {el: int(round(v)) for el, v in counts.items() if v > 0}
    if not int_counts:
        return ""
    if all(abs(counts[el] - int_counts[el]) < 1e-6 for el in int_counts):
        divisor = reduce(math.gcd, int_counts.values())
        parts = [
            f"{el}{'' if int_counts[el] // divisor == 1 else int_counts[el] // divisor}"
            for el in sorted(int_counts)
        ]
        return "".join(parts)
    parts = [f"{el}{counts[el]:.3g}" for el in sorted(counts) if counts[el] > 0]
    return "".join(parts)


def _to_counts(composition: Mapping[str, float | int] | Sequence[str] | str) -> dict[str, float]:
    if isinstance(composition, Mapping):
        return {str(k): float(v) for k, v in composition.items() if float(v) > 0}
    if isinstance(composition, str):
        from pymatgen.core import Composition

        comp = Composition(composition)
        return {el.symbol: float(amt) for el, amt in comp.items() if float(amt) > 0}
    return {k: float(v) for k, v in Counter(composition).items()}


def infer_tm_oxidation_states(
    composition: Mapping[str, float | int] | Sequence[str] | str,
    *,
    fixed_valences: Mapping[str, int] | None = None,
    tol: float = 0.05,
) -> dict:
    """Infer theoretical transition-metal oxidation states and mixed-valence status.

    Uses fixed-valence ions + electroneutrality. Returns per-TM oxidation state,
    whether mixed valence is present, and a canonical ``valence_tag`` for grouping.
    """
    counts = _to_counts(composition)
    fixed = dict(_DEFAULT_FIXED_VALENCES)
    if fixed_valences:
        fixed.update(fixed_valences)

    fixed_charge = 0.0
    tm_counts: dict[str, float] = {}
    unknown_elements: list[str] = []
    for el, amt in sorted(counts.items()):
        if el in fixed:
            fixed_charge += amt * fixed[el]
        elif el in _MAGNETIC_TMS:
            tm_counts[el] = amt
        else:
            unknown_elements.append(el)

    formula = _reduced_formula(counts)
    if not tm_counts:
        return {
            "formula": formula,
            "valence_tag": "no_variable_tm",
            "elements": {},
            "mixed_valence": False,
            "unknown_elements": unknown_elements,
        }

    remaining_charge = -fixed_charge
    if unknown_elements:
        return {
            "formula": formula,
            "valence_tag": "unknown_elements",
            "elements": {
                el: {"count": amt, "oxidation_state": None, "mixed_valence": False}
                for el, amt in tm_counts.items()
            },
            "mixed_valence": False,
            "unknown_elements": unknown_elements,
        }

    tm_names = sorted(tm_counts)
    if len(tm_names) == 1:
        el = tm_names[0]
        avg_ox = remaining_charge / tm_counts[el]
        rounded = round(avg_ox)
        is_mixed = abs(avg_ox - rounded) > tol
        ox_val = float(avg_ox) if is_mixed else int(rounded)
        tag = f"{el}{avg_ox:+.2f}_mixed" if is_mixed else f"{el}{int(rounded):+d}"
        return {
            "formula": formula,
            "valence_tag": tag,
            "elements": {
                el: {
                    "count": tm_counts[el],
                    "oxidation_state": ox_val,
                    "mixed_valence": is_mixed,
                }
            },
            "mixed_valence": is_mixed,
            "unknown_elements": [],
        }

    # Multi-TM case: search integer candidate combinations minimizing preference penalty.
    cand_lists = [_TM_OX_CANDIDATES[el] for el in tm_names]
    best_solution: tuple[int, tuple[int, ...]] | None = None
    best_approx: tuple[float, int, tuple[int, ...]] | None = None

    for combo in itertools.product(*cand_lists):
        charge = sum(tm_counts[el] * ox for el, ox in zip(tm_names, combo))
        residual = abs(charge - remaining_charge)
        penalty = sum(_TM_OX_CANDIDATES[el].index(ox) for el, ox in zip(tm_names, combo))
        if residual <= tol * sum(tm_counts.values()):
            if best_solution is None or penalty < best_solution[0]:
                best_solution = (penalty, combo)
        approx_key = (residual, penalty)
        if best_approx is None or approx_key < best_approx[:2]:
            best_approx = (residual, penalty, combo)

    if best_solution is not None:
        _, combo = best_solution
        el_info = {
            el: {"count": tm_counts[el], "oxidation_state": int(ox), "mixed_valence": False}
            for el, ox in zip(tm_names, combo)
        }
        tag = "_".join(f"{el}{ox:+d}" for el, ox in zip(tm_names, combo))
        return {
            "formula": formula,
            "valence_tag": tag,
            "elements": el_info,
            "mixed_valence": False,
            "unknown_elements": [],
        }

    # Non-integer charge balance across multiple TMs -> mixed valence.
    _, _, approx_combo = best_approx  # type: ignore[misc]
    residual_charge = remaining_charge - sum(
        tm_counts[el] * ox for el, ox in zip(tm_names, approx_combo)
    )
    # Attribute fractional redox to the TM(s) with largest candidate flexibility,
    # or mark the system as mixed-valence if charge cannot be balanced by integers.
    total_tm = sum(tm_counts.values())
    el_info = {}
    tag_parts = []
    # Prefer attributing redox to Ni -> Cu -> Co -> Fe -> Mn when off-stoichiometric.
    redox_order = ("Ni", "Cu", "Co", "Fe", "Mn", "Cr", "V", "Ru", "Rh", "Ir")
    redox_target = next((el for el in redox_order if el in tm_counts), tm_names[0])
    for el, ox in zip(tm_names, approx_combo):
        if el == redox_target and abs(residual_charge) > tol * total_tm:
            eff_ox = ox + residual_charge / tm_counts[el]
            el_info[el] = {
                "count": tm_counts[el],
                "oxidation_state": round(eff_ox, 3),
                "mixed_valence": True,
            }
            tag_parts.append(f"{el}{eff_ox:+.2f}_mixed")
        else:
            el_info[el] = {
                "count": tm_counts[el],
                "oxidation_state": int(ox),
                "mixed_valence": False,
            }
            tag_parts.append(f"{el}{ox:+d}")

    return {
        "formula": formula,
        "valence_tag": "_".join(tag_parts),
        "elements": el_info,
        "mixed_valence": True,
        "unknown_elements": [],
    }


def _check_single_frame_fast(
    directory: str | Path,
    *,
    ranges: Mapping[str, tuple[float, float]],
    tail_bytes: int,
) -> dict:
    root = Path(directory)
    try:
        elements = read_poscar_elements_fast(root)
    except (OSError, ValueError) as error:
        return {
            "directory": str(root),
            "status": "unknown",
            "reason": f"poscar_read_error: {error}",
            "formula": "",
            "valence_tag": "",
            "valence_info": None,
            "elements": {},
            "empirical_anomalies": [],
            "group_outliers": [],
            "site_outliers": [],
        }

    counts = Counter(elements)
    valence_info = infer_tm_oxidation_states(counts)
    raw = read_outcar_moments_fast(root, elements=elements, tail_bytes=tail_bytes)

    base = {
        "directory": str(root),
        "formula": valence_info["formula"],
        "valence_tag": valence_info["valence_tag"],
        "valence_info": valence_info,
        "noncollinear": raw.get("noncollinear", False),
        "total_local_moment": raw.get("total_local_moment"),
        "elements": {},
        "empirical_anomalies": [],
        "group_outliers": [],
        "site_outliers": [],
    }

    if raw.get("status") != "available":
        base["status"] = "unknown"
        base["reason"] = raw.get("read_error", "missing_or_invalid_local_moments")
        return base

    if raw.get("noncollinear"):
        base["status"] = "unknown"
        base["reason"] = "noncollinear_or_SOC_not_supported"
        return base

    moments = raw["moments"]
    per_el_abs: dict[str, list[float]] = defaultdict(list)
    per_el_idx: dict[str, list[tuple[int, float]]] = defaultdict(list)
    for idx, (el, mom) in enumerate(zip(elements, moments)):
        per_el_abs[el].append(abs(mom))
        per_el_idx[el].append((idx, mom))

    el_summary: dict[str, dict] = {}
    empirical_anomalies: list[dict] = []

    for el, abs_vals in per_el_abs.items():
        ox_entry = valence_info["elements"].get(el, {})
        is_mixed = bool(ox_entry.get("mixed_valence", False))
        mean_abs = sum(abs_vals) / len(abs_vals)
        el_summary[el] = {
            "count": len(abs_vals),
            "mean_abs": mean_abs,
            "min_abs": min(abs_vals),
            "max_abs": max(abs_vals),
            "mixed_valence": is_mixed,
            "oxidation_state": ox_entry.get("oxidation_state"),
        }
        if el in ranges:
            low, high = ranges[el]
            for idx, mom in per_el_idx[el]:
                am = abs(mom)
                # For mixed-valence TM sites, allow wider upper/bimodal spread;
                # still flag low-spin collapse below the lower empirical bound.
                in_bounds = (am >= low) if is_mixed else (low <= am <= high)
                if not in_bounds:
                    empirical_anomalies.append(
                        {
                            "atom_index": idx,
                            "element": el,
                            "moment": mom,
                            "absolute_moment": am,
                            "expected_abs_range": [low, high],
                            "mixed_valence": is_mixed,
                        }
                    )

    base["elements"] = el_summary
    base["empirical_anomalies"] = empirical_anomalies
    base["_site_moments"] = {
        el: per_el_idx[el]
        for el in el_summary
        if el in _MAGNETIC_TMS or el in ranges
    }
    base["status"] = "warning" if empirical_anomalies else "passed"
    base["reason"] = "empirical_range_violation" if empirical_anomalies else "ok"
    return base


def check_batch_magnetic_moments(
    directories: Iterable[str | Path],
    *,
    ranges: Mapping[str, tuple[float, float]] | None = None,
    min_group_size: int = 5,
    mad_k: float = 3.0,
    min_tol: float = 0.20,
    site_mad_k: float = 5.0,
    site_min_tol: float = 0.50,
    max_workers: int | None = None,
    tail_bytes: int = 262144,
) -> dict:
    """Fast three-layer read-only magnetic moment check across a batch of VASP runs.

    Layers:
      A. Empirical per-site |mu| bounds (default Fe: 3.5-4.5, Mn: 3.0-4.0 mu_B).
      B. Same-(formula, valence_tag) group robust outlier detection using
         ``median +/- max(min_tol, mad_k * 1.4826 * MAD)`` on per-frame ``mean(|mu|)``.
      C. Mixed-valence compatibility: suppresses intra-frame site-spread false
         alarms when formal oxidation state is non-integer, while still checking
         empirical lower bounds and group-mean consistency.
    """
    t0 = time.perf_counter()
    dir_list = [Path(d) for d in directories]
    active_ranges = dict(RANGES if ranges is None else ranges)

    if max_workers is None:
        max_workers = min(8, os.cpu_count() or 4) if len(dir_list) >= 8 else 1

    if max_workers > 1 and len(dir_list) > 1:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            frames = list(
                pool.map(
                    lambda d: _check_single_frame_fast(
                        d, ranges=active_ranges, tail_bytes=tail_bytes
                    ),
                    dir_list,
                )
            )
    else:
        frames = [
            _check_single_frame_fast(d, ranges=active_ranges, tail_bytes=tail_bytes)
            for d in dir_list
        ]

    # Group available collinear frames by (formula, valence_tag).
    grouped: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for frame in frames:
        if frame["status"] in ("passed", "warning") and frame["elements"]:
            grouped[(frame["formula"], frame["valence_tag"])].append(frame)

    groups_report: dict[str, dict] = {}
    for (formula, valence_tag), members in sorted(grouped.items()):
        group_key = f"{formula}|{valence_tag}"
        el_names = sorted(
            {el for m in members for el in m["elements"] if el in _MAGNETIC_TMS or el in active_ranges}
        )
        group_entry: dict = {
            "formula": formula,
            "valence_tag": valence_tag,
            "count": len(members),
            "checked_for_outliers": len(members) >= min_group_size,
            "elements": {},
            "outlier_directories": [],
        }

        if len(members) >= min_group_size:
            for el in el_names:
                vals = [
                    m["elements"][el]["mean_abs"]
                    for m in members
                    if el in m["elements"]
                ]
                if len(vals) < min_group_size:
                    continue
                med = statistics.median(vals)
                mad = statistics.median([abs(v - med) for v in vals])
                tol = max(min_tol, mad_k * 1.4826 * mad)
                group_entry["elements"][el] = {
                    "median": med,
                    "mad": mad,
                    "threshold": tol,
                }
                for m in members:
                    if el not in m["elements"]:
                        continue
                    val = m["elements"][el]["mean_abs"]
                    delta = val - med
                    if abs(delta) > tol:
                        m["group_outliers"].append(
                            {
                                "element": el,
                                "mean_abs": val,
                                "group_median": med,
                                "group_mad": mad,
                                "threshold": tol,
                                "delta": delta,
                            }
                        )
                        m["status"] = "warning"
                        if m["reason"] == "ok":
                            m["reason"] = "group_mad_outlier"
                        elif "group_mad_outlier" not in m["reason"]:
                            m["reason"] = f"{m['reason']}+group_mad_outlier"
                        if m["directory"] not in group_entry["outlier_directories"]:
                            group_entry["outlier_directories"].append(m["directory"])

                # Per-atom (site-level) severe outlier check within the same group.
                all_site_abs = [
                    abs(mom)
                    for m in members
                    for _, mom in m.get("_site_moments", {}).get(el, ())
                ]
                if all_site_abs:
                    site_med = statistics.median(all_site_abs)
                    site_mad = statistics.median([abs(v - site_med) for v in all_site_abs])
                    site_tol = max(site_min_tol, site_mad_k * 1.4826 * site_mad)
                    group_entry["elements"][el].update(
                        site_median=site_med,
                        site_mad=site_mad,
                        site_threshold=site_tol,
                    )
                    for m in members:
                        site_list = m.get("_site_moments", {}).get(el)
                        if not site_list:
                            continue
                        is_mixed = bool(m["elements"][el].get("mixed_valence", False))
                        for atom_idx, mom in site_list:
                            am = abs(mom)
                            site_delta = am - site_med
                            is_outlier = (
                                (site_delta < -site_tol)
                                if is_mixed
                                else (abs(site_delta) > site_tol)
                            )
                            if is_outlier:
                                m["site_outliers"].append(
                                    {
                                        "atom_index": atom_idx,
                                        "element": el,
                                        "moment": mom,
                                        "abs_moment": am,
                                        "site_median": site_med,
                                        "site_mad": site_mad,
                                        "threshold": site_tol,
                                        "delta": site_delta,
                                    }
                                )
                                m["status"] = "warning"
                                if m["reason"] == "ok":
                                    m["reason"] = "severe_site_outlier"
                                elif "severe_site_outlier" not in m["reason"]:
                                    m["reason"] = f"{m['reason']}+severe_site_outlier"

        groups_report[group_key] = group_entry

    for f in frames:
        f.pop("_site_moments", None)

    flagged = [f["directory"] for f in frames if f["status"] == "warning"]
    severe_site_dirs = [f["directory"] for f in frames if f["site_outliers"]]
    counts_by_status = Counter(f["status"] for f in frames)
    elapsed = time.perf_counter() - t0

    return {
        "schema": "vasp-batch-magnetic-check-v1",
        "unit": "mu_B",
        "summary": {
            "total": len(frames),
            "passed": counts_by_status.get("passed", 0),
            "warning": counts_by_status.get("warning", 0),
            "unknown": counts_by_status.get("unknown", 0),
            "severe_site_outlier_frames": len(severe_site_dirs),
            "group_count": len(groups_report),
            "elapsed_seconds": round(elapsed, 4),
        },
        "flagged_directories": flagged,
        "severe_site_outlier_directories": severe_site_dirs,
        "groups": groups_report,
        "frames": frames,
    }


def check_layered_oxide_moments(
    elements,
    moments=None,
    *,
    is_layered_oxide=None,
    noncollinear=False,
    total_moment=None,
):
    """Check supported elements' absolute scalar moments in mu_B, without writes.

    Layered identity must be supplied by the caller, not inferred from Fe/O alone.
    Negative collinear moments are valid. A warning is an empirical range miss,
    not proof of an excited state. Unsupported sites are never checked.
    """
    elements = list(elements)
    supported = sorted(set(elements) & set(RANGES))
    report = {
        "schema": "layered-fe-mn-moments-v1",
        "unit": "mu_B",
        "supported_elements": supported,
        "elements": elements,
        "expected_abs_ranges": {key: list(value) for key, value in RANGES.items()},
        "moments": None,
        "total_local_moment": total_moment,
        "is_layered_oxide": is_layered_oxide,
        "noncollinear": bool(noncollinear),
        "checked_atoms": 0,
        "reasonable_atoms": [],
        "anomalous_atoms": [],
        "heuristic_only": True,
    }
    if not supported or is_layered_oxide is False or "O" not in elements:
        report.update(
            status="skipped",
            reason="no_supported_elements" if not supported else "not_layered_oxide",
        )
        return report
    if noncollinear:
        report.update(status="unknown", reason="noncollinear_or_SOC_not_supported")
        return report
    try:
        values = [float(m) for m in moments]
        if len(values) != len(elements) or not all(math.isfinite(m) for m in values):
            raise ValueError("invalid shape or nonfinite moments")
    except (TypeError, ValueError, OverflowError):
        report.update(status="unknown", reason="missing_or_invalid_local_moments")
        return report
    report["moments"] = values
    if is_layered_oxide is not True:
        report.update(status="unknown", reason="layered_identity_unavailable")
        return report
    for index, (element, moment) in enumerate(zip(elements, values)):
        if element not in RANGES:
            continue
        report["checked_atoms"] += 1
        low, high = RANGES[element]
        atom = {
            "atom_index": index,
            "element": element,
            "moment": moment,
            "absolute_moment": abs(moment),
            "expected_abs_range": [low, high],
        }
        if not low <= abs(moment) <= high:
            report["anomalous_atoms"].append(atom)
        else:
            report["reasonable_atoms"].append(atom)
    report["status"] = "warning" if report["anomalous_atoms"] else "passed"
    return report


def check_dft_magnetic_moments(
    directory,
    *,
    structure=None,
    is_layered_oxide=None,
    parameters=None,
):
    """Read the final collinear OUTCAR table (including gzip), then diagnose.

    No files are changed. The caller may supply the matching final Structure.
    Missing/invalid magnetization is unknown, never a fabricated zero/pass.
    """
    from monty.os.path import zpath
    from pymatgen.core import Structure

    root = Path(directory)
    if structure is None:
        structure = Structure.from_file(zpath(root / "POSCAR"))
    elements = [site.specie.symbol for site in structure]
    if not set(elements) & set(RANGES) or is_layered_oxide is False or "O" not in elements:
        return check_layered_oxide_moments(elements, is_layered_oxide=is_layered_oxide)
    if parameters and (
        _boolean(parameters.get("LNONCOLLINEAR", False))
        or _boolean(parameters.get("LSORBIT", False))
    ):
        return check_layered_oxide_moments(
            elements, is_layered_oxide=is_layered_oxide, noncollinear=True
        )
    raw = read_dft_magnetic_data(root, structure=structure, parameters=parameters)
    report = check_layered_oxide_moments(
        elements,
        raw.get("moments"),
        is_layered_oxide=is_layered_oxide,
        noncollinear=raw.get("noncollinear", False),
        total_moment=raw.get("total_local_moment"),
    )
    report.update(
        {key: raw[key] for key in ("source", "nupdown", "read_error") if key in raw}
    )
    return report


def read_dft_magnetic_data(directory, *, structure=None, parameters=None):
    """Read final per-site moments for ALL elements, without accepting/rejecting spins.

    Units are mu_B. Scalar collinear or Cartesian vector noncollinear moments
    follow the Structure's atom order. Missing data are explicit, never zeros.
    No writes, phase identification, scientific filtering or VASP execution.
    """
    from monty.os.path import zpath
    from pymatgen.core import Structure
    from pymatgen.io.vasp.inputs import Incar
    from pymatgen.io.vasp.outputs import Outcar

    root = Path(directory)
    if structure is None:
        structure = Structure.from_file(zpath(root / "POSCAR"))
    elements = [site.specie.symbol for site in structure]
    raw = {
        "schema": "vasp-final-site-moments-v1",
        "unit": "mu_B",
        "elements": elements,
        "moments": None,
        "sites": [],
        "status": "unavailable",
        "noncollinear": False,
    }
    try:
        if parameters is None:
            incar_path = Path(zpath(root / "INCAR"))
            parameters = Incar.from_file(incar_path) if incar_path.is_file() else {}
        outcar = Outcar(zpath(root / "OUTCAR"))
        values = [site["tot"] for site in outcar.magnetization]
        noncollinear = (
            bool(getattr(outcar, "noncollinear", False))
            or _boolean(parameters.get("LNONCOLLINEAR", False))
            or _boolean(parameters.get("LSORBIT", False))
        )
        raw["noncollinear"] = noncollinear
        moments = [
            list(map(float, value.moment if hasattr(value, "moment") else value))
            if noncollinear
            else float(value)
            for value in values
        ]
        flattened = (
            [component for value in moments for component in value]
            if noncollinear
            else moments
        )
        if (
            len(moments) != len(elements)
            or not all(math.isfinite(m) for m in flattened)
            or noncollinear
            and any(len(value) != 3 for value in moments)
        ):
            raise ValueError("missing, incomplete or nonfinite final magnetization table")
        raw.update(
            status="available",
            moments=moments,
            sites=[
                {"atom_index": index, "element": element, "moment": moment}
                for index, (element, moment) in enumerate(zip(elements, moments))
            ],
            total_local_moment=None if noncollinear else sum(moments),
            source="OUTCAR_final_local_projection",
            nupdown=parameters.get("NUPDOWN"),
        )
    except (OSError, ValueError, KeyError, TypeError, IndexError) as error:
        raw["read_error"] = f"{type(error).__name__}: {error}"
    return raw


def _boolean(value):
    if isinstance(value, str):
        return value.strip().upper() in {"T", "TRUE", ".TRUE.", "1"}
    return bool(value)

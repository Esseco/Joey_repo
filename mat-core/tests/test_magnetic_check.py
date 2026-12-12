"""Unit tests and performance benchmark for fast VASP magnetic moment checking."""
from __future__ import annotations

import gzip
from pathlib import Path

import pytest

from mat_core.vasp.results.magnetic_check import (
    check_batch_magnetic_moments,
    infer_tm_oxidation_states,
    read_outcar_moments_fast,
    read_poscar_elements_fast,
)


def _write_poscar(directory: Path, symbols: list[str], counts: list[int], *, gz: bool = False) -> None:
    lines = [
        "test structure",
        "1.0",
        "3.0 0.0 0.0",
        "0.0 3.0 0.0",
        "0.0 0.0 10.0",
        " ".join(symbols),
        " ".join(str(c) for c in counts),
        "Direct",
    ]
    total = sum(counts)
    for i in range(total):
        lines.append(f"0.0 0.0 {i / max(total, 1):.6f}")
    text = "\n".join(lines) + "\n"
    if gz:
        with gzip.open(directory / "POSCAR.gz", "wt", encoding="utf-8") as f:
            f.write(text)
    else:
        (directory / "POSCAR").write_text(text, encoding="utf-8")


def _format_mag_block(moments: list[float], axis: str = "x") -> str:
    rows = [
        f" magnetization ({axis})",
        "",
        "# of ion       s       p       d     tot",
        "----------------------------------------",
    ]
    for idx, m in enumerate(moments, start=1):
        rows.append(f"{idx:5d}    0.010   0.020   {m - 0.030:7.3f}   {m:7.3f}")
    rows.append("------------------------------------------------")
    rows.append(f"tot        0.050   0.100   {sum(moments) - 0.150:7.3f}   {sum(moments):7.3f}")
    return "\n".join(rows) + "\n"


def _write_outcar(
    directory: Path,
    final_moments: list[float],
    *,
    earlier_moments: list[float] | None = None,
    padding_bytes: int = 0,
    gz: bool = False,
) -> None:
    chunks: list[str] = []
    if earlier_moments is not None:
        chunks.append(_format_mag_block(earlier_moments, "x"))
    if padding_bytes > 0:
        line = " EDIFF  = 1E-5  dummy VASP ionic step log line\n"
        repeat = max(1, padding_bytes // len(line))
        chunks.append(line * repeat)
    chunks.append(_format_mag_block(final_moments, "x"))
    chunks.append(" General timing and accounting informations for this job:\n")
    text = "\n".join(chunks)
    if gz:
        with gzip.open(directory / "OUTCAR.gz", "wt", encoding="utf-8") as f:
            f.write(text)
    else:
        (directory / "OUTCAR").write_text(text, encoding="utf-8")


def test_fast_readers_collinear_and_gzip(tmp_path: Path) -> None:
    d1 = tmp_path / "plain"
    d1.mkdir()
    _write_poscar(d1, ["Na", "Fe", "Mn", "O"], [2, 1, 1, 4])
    # Earlier step had collapsed Fe=1.0; final step has valid moments with negative Mn.
    _write_outcar(
        d1,
        final_moments=[0.0, 0.0, 4.25, -3.45, 0.05, 0.05, 0.05, 0.05],
        earlier_moments=[0.0, 0.0, 1.00, 1.00, 0.0, 0.0, 0.0, 0.0],
        padding_bytes=300_000,  # > default 256 KB tail window to test expansion/seek
    )

    elements = read_poscar_elements_fast(d1)
    assert elements == ["Na", "Na", "Fe", "Mn", "O", "O", "O", "O"]

    raw = read_outcar_moments_fast(d1, elements=elements)
    assert raw["status"] == "available"
    assert raw["noncollinear"] is False
    assert raw["moments"][2] == pytest.approx(4.25)
    assert raw["moments"][3] == pytest.approx(-3.45)

    d2 = tmp_path / "gzipped"
    d2.mkdir()
    _write_poscar(d2, ["Na", "Fe", "O"], [1, 1, 2], gz=True)
    _write_outcar(d2, final_moments=[0.0, 4.10, 0.02, 0.02], gz=True)

    raw_gz = read_outcar_moments_fast(d2)
    assert raw_gz["status"] == "available"
    assert raw_gz["moments"] == pytest.approx([0.0, 4.10, 0.02, 0.02])


def test_fast_reader_noncollinear_and_missing(tmp_path: Path) -> None:
    d_soc = tmp_path / "soc"
    d_soc.mkdir()
    _write_poscar(d_soc, ["Na", "Fe", "O"], [1, 1, 2])
    text = (
        _format_mag_block([0.0, 3.0, 0.0, 0.0], "x")
        + _format_mag_block([0.0, 2.0, 0.0, 0.0], "y")
        + _format_mag_block([0.0, 1.0, 0.0, 0.0], "z")
    )
    (d_soc / "OUTCAR").write_text(text, encoding="utf-8")

    raw_soc = read_outcar_moments_fast(d_soc)
    assert raw_soc["status"] == "available"
    assert raw_soc["noncollinear"] is True
    assert raw_soc["moments"][1] == pytest.approx([3.0, 2.0, 1.0])

    d_missing = tmp_path / "missing"
    d_missing.mkdir()
    _write_poscar(d_missing, ["Na", "Fe", "O"], [1, 1, 2])
    raw_missing = read_outcar_moments_fast(d_missing)
    assert raw_missing["status"] == "unavailable"


def test_infer_tm_oxidation_states() -> None:
    # Single TM integer valence
    res_fe3 = infer_tm_oxidation_states({"Na": 1, "Fe": 1, "O": 2})
    assert res_fe3["mixed_valence"] is False
    assert res_fe3["elements"]["Fe"]["oxidation_state"] == 3

    # Single TM mixed valence (Na0.67MnO2)
    res_mixed = infer_tm_oxidation_states({"Na": 0.67, "Mn": 1.0, "O": 2.0})
    assert res_mixed["mixed_valence"] is True
    assert res_mixed["elements"]["Mn"]["mixed_valence"] is True
    assert res_mixed["elements"]["Mn"]["oxidation_state"] == pytest.approx(3.33, abs=1e-2)

    # Multi-TM 3TM (Na2FeMnTiO6 -> Fe3+, Mn3+, Ti4+)
    res_3tm = infer_tm_oxidation_states({"Na": 2, "Fe": 1, "Mn": 1, "Ti": 1, "O": 6})
    assert res_3tm["mixed_valence"] is False
    assert res_3tm["elements"]["Fe"]["oxidation_state"] == 3
    assert res_3tm["elements"]["Mn"]["oxidation_state"] == 3

    # Multi-TM 5TM (Na5NiFeMnCuTiO10 -> Ni2+, Fe3+, Mn4+, Cu2+, Ti4+)
    res_5tm = infer_tm_oxidation_states(
        {"Na": 5, "Ni": 1, "Fe": 1, "Mn": 1, "Cu": 1, "Ti": 1, "O": 10}
    )
    assert res_5tm["mixed_valence"] is False
    assert res_5tm["elements"]["Ni"]["oxidation_state"] == 2
    assert res_5tm["elements"]["Fe"]["oxidation_state"] == 3
    assert res_5tm["elements"]["Mn"]["oxidation_state"] == 4
    assert res_5tm["elements"]["Cu"]["oxidation_state"] == 2

    # Na-deficient 5TM -> mixed valence (Na4.5NiFeMnCuTiO10 -> non-integer charge)
    res_5tm_def = infer_tm_oxidation_states(
        {"Na": 4.5, "Ni": 1, "Fe": 1, "Mn": 1, "Cu": 1, "Ti": 1, "O": 10}
    )
    assert res_5tm_def["mixed_valence"] is True


def test_batch_check_catches_empirical_and_mad_outliers_and_respects_mixed_valence(
    tmp_path: Path,
) -> None:
    dirs: list[Path] = []
    # Group 1: 6 frames of Na3FeMnTiO6 (3TM, Fe+3, Mn+3)
    # Frames 0..4 normal: Fe ~ 4.27, Mn ~ 3.45
    # Frame 5: Fe = 3.73 (inside empirical 3.5-4.5, but a clear MAD outlier vs 4.27!)
    fe_vals = [4.26, 4.27, 4.28, 4.25, 4.29, 3.73]
    for i, fe_m in enumerate(fe_vals):
        d = tmp_path / f"3tm_{i}"
        d.mkdir()
        _write_poscar(d, ["Na", "Fe", "Mn", "Ti", "O"], [3, 1, 1, 1, 6])
        _write_outcar(d, [0.0, 0.0, 0.0, fe_m, -3.45, 0.0] + [0.0] * 6)
        dirs.append(d)

    # Frame with empirical Mn low-spin collapse (Mn = 2.578 < 3.0)
    d_emp = tmp_path / "mn_low"
    d_emp.mkdir()
    _write_poscar(d_emp, ["Na", "Fe", "Mn", "Ti", "O"], [3, 1, 1, 1, 6])
    _write_outcar(d_emp, [0.0, 0.0, 0.0, 4.27, 2.578, 0.0] + [0.0] * 6)
    dirs.append(d_emp)

    # Group 2: Mixed-valence Na2Mn3O6? Use Na2Mn3O6 -> Mn+3.33 (mixed)
    # Intra-frame Mn has Mn4+(3.10) and Mn3+(3.90) -> both >= 3.0, should PASS!
    d_mix = tmp_path / "mixed_ok"
    d_mix.mkdir()
    _write_poscar(d_mix, ["Na", "Mn", "O"], [2, 3, 6])
    _write_outcar(d_mix, [0.0, 0.0, 3.10, 3.90, 3.12] + [0.0] * 6)
    dirs.append(d_mix)

    report = check_batch_magnetic_moments(dirs, min_group_size=5, mad_k=3.0, min_tol=0.20)
    by_dir = {f["directory"]: f for f in report["frames"]}

    assert by_dir[str(dirs[0])]["status"] == "passed"
    assert by_dir[str(dirs[5])]["status"] == "warning"
    assert len(by_dir[str(dirs[5])]["group_outliers"]) == 1
    assert by_dir[str(dirs[5])]["group_outliers"][0]["element"] == "Fe"

    assert by_dir[str(d_emp)]["status"] == "warning"
    assert len(by_dir[str(d_emp)]["empirical_anomalies"]) == 1

    assert by_dir[str(d_mix)]["status"] == "passed"


def test_batch_check_catches_severe_single_atom_site_outlier(tmp_path: Path) -> None:
    dirs: list[Path] = []
    # 6 frames of Na6Fe2Mn6O16? Use Na10Fe2Mn6Ni2O20 -> 6 Mn per frame.
    # In frame 5, only 1 Mn collapses to 1.05 while 5 Mn stay 3.45 (mean=3.05, delta=-0.40,
    # or test with Ni=0.40 among 6 Ni=1.75 where empirical RANGES doesn't cover Ni!).
    for i in range(6):
        d = tmp_path / f"site_{i}"
        d.mkdir()
        _write_poscar(d, ["Na", "Fe", "Mn", "Ni", "O"], [5, 1, 2, 6, 14])
        ni_moms = [1.75] * 6
        if i == 5:
            ni_moms[2] = 0.35  # single Ni severe collapse, not in empirical RANGES
        _write_outcar(d, [0.0] * 5 + [4.26] + [3.25, 3.25] + ni_moms + [0.0] * 14)
        dirs.append(d)

    report = check_batch_magnetic_moments(dirs, min_group_size=5, site_min_tol=0.50)
    assert str(dirs[5]) in report["severe_site_outlier_directories"]
    f5 = [f for f in report["frames"] if f["directory"] == str(dirs[5])][0]
    assert len(f5["site_outliers"]) == 1
    assert f5["site_outliers"][0]["element"] == "Ni"
    assert f5["site_outliers"][0]["moment"] == pytest.approx(0.35)


def test_batch_check_performance_200_frames(tmp_path: Path) -> None:
    dirs: list[Path] = []
    for i in range(200):
        d = tmp_path / f"perf_{i:03d}"
        d.mkdir()
        _write_poscar(d, ["Na", "Fe", "Mn", "O"], [2, 1, 1, 4])
        _write_outcar(
            d,
            [0.0, 0.0, 4.25, 3.45, 0.0, 0.0, 0.0, 0.0],
            padding_bytes=200_000,  # ~40 MB total across 200 OUTCARs
        )
        dirs.append(d)

    report = check_batch_magnetic_moments(dirs)
    assert report["summary"]["total"] == 200
    assert report["summary"]["passed"] == 200
    assert report["summary"]["elapsed_seconds"] < 5.0

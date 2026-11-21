"""Export converged VASP directories to CHGNet JSON format (requires chgnet)."""

from __future__ import annotations

from pathlib import Path

from mat_core.vasp.inputs.incar import update_incar
from mat_core.vasp.results.magmom_legacy import check_magnetic_moments, detect_converge


def _rename_overwrite(src: Path, dst: Path) -> None:
    if dst.exists():
        dst.unlink()
    src.rename(dst)


def vasp_to_chgnet_json(
    init_dir: str | Path,
    tar_path: str | Path,
    update: bool = True,
    check_converge: bool = True,
) -> int:
    """Convert a VASP calculation directory to a CHGNet JSON file.

    Returns ``1`` if converted, ``0`` if skipped.
    """
    from chgnet.utils import parse_vasp_dir

    root = Path(init_dir)
    target = Path(tar_path)
    lsf = root / "vasp.lsf"
    bak = root / "vasplsf"

    if target.exists():
        if lsf.exists():
            _rename_overwrite(lsf, bak)
        return 0

    mag_ok, cor_mag = check_magnetic_moments(root)
    if not mag_ok:
        if update:
            update_incar(root, root, mag_ok, cor_mag, NSW=100)
            if bak.exists():
                _rename_overwrite(bak, lsf)
        return 0

    converged, *_ = detect_converge(root)
    if not converged and check_converge:
        if lsf.exists():
            _rename_overwrite(lsf, bak)
        return 0

    parse_vasp_dir(base_dir=root, save_path=target)
    if lsf.exists():
        _rename_overwrite(lsf, bak)
    return 1

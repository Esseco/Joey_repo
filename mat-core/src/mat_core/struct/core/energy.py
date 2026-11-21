"""Theoretical specific capacity and formation energy / voltage helpers."""

from __future__ import annotations

import re

import pandas as pd
from pymatgen.core import Composition

FARADAY_CONSTANT = 96485.33212  # C mol^-1
_COMMON_ION_CHARGES: dict[str, int] = {
    "H": 1,
    "Li": 1,
    "Na": 1,
    "K": 1,
    "Mg": 2,
    "Ca": 2,
    "Zn": 2,
    "Al": 3,
}
_ION_PATTERN = re.compile(r"^([A-Z][a-z]?)(?:(\d+)([+-])|([+-]))?$")


def _parse_migrating_ion(ion: str) -> tuple[str, int]:
    """Return the element symbol and absolute charge of an ion."""
    compact_ion = ion.strip().replace(" ", "")
    match = _ION_PATTERN.fullmatch(compact_ion)
    if match is None:
        raise ValueError(f"Invalid migrating ion format: {ion!r}")

    symbol, charge_text, sign, single_sign = match.groups()
    if sign is not None:
        charge = int(charge_text)
    elif single_sign is not None:
        charge = 1
    else:
        try:
            charge = _COMMON_ION_CHARGES[symbol]
        except KeyError as exc:
            raise ValueError(f"Cannot infer charge for {symbol}; specify explicitly.") from exc
    return symbol, charge


def theoretical_specific_capacity(formula: str, migrating_ion: str | None = None) -> float:
    """Calculate theoretical specific capacity in mAh/g."""
    if not migrating_ion:
        migrating_ion = "Li" if "Li" in formula else "Na"
    composition = Composition(formula)
    element, charge = _parse_migrating_ion(migrating_ion)
    ion_count = float(composition.get(element, 0.0))
    if ion_count <= 0:
        return 0.0
    electrons = ion_count * charge
    return float(electrons * FARADAY_CONSTANT / (3.6 * composition.weight))


def calc_formation_energy(
    df: pd.DataFrame,
    comp_col: str,
    energy_col: str,
    fix_ion: str | None = None,
    ion: str | None = None,
    calc_voltage: bool = False,
) -> dict[str, pd.DataFrame]:
    """Compute normalized formation energies and optional voltage profile."""
    df = df.copy()
    raw = df[comp_col].apply(Composition)

    if ion is None:
        ion = "Na" if any(c["Na"] > 0 for c in raw) else "Li"
    if ion not in {"Na", "Li"}:
        raise ValueError("Only Na and Li deintercalation are supported")

    ion_energy = {"Na": -1.288, "Li": -2.00}[ion]

    if fix_ion is None:
        fix_el = next(el for el in ["O", "S", "Cl", "F", "N", "C"] if any(c[el] > 0 for c in raw))
        fix_num = min(c[fix_el] for c in raw if c[fix_el] > 0)
    else:
        fix_el, fix_num = list(Composition(fix_ion).items())[0]

    def _norm(c: Composition) -> Composition:
        if c[fix_el] == 0:
            raise ValueError(f"{c.formula} does not contain {fix_el}")
        return c * (fix_num / c[fix_el])

    comps = raw.apply(_norm)
    df["formula_norm"] = comps.apply(lambda c: c.formula.replace(" ", ""))
    df["x"] = comps.apply(lambda c: c[ion])
    df["energy_formula"] = [e * c.num_atoms for e, c in zip(df[energy_col], comps)]

    xmin, xmax = df["x"].min(), df["x"].max()
    if xmax == xmin:
        df["E_form"] = 0.0
    else:
        e_min = df.loc[df["x"].eq(xmin), "energy_formula"].min()
        e_max = df.loc[df["x"].eq(xmax), "energy_formula"].min()
        frac = (df["x"] - xmin) / (xmax - xmin)
        df["E_form"] = df["energy_formula"] - (frac * e_max + (1 - frac) * e_min)
        df.loc[df["x"].isin([xmin, xmax]), "E_form"] = 0.0

    if not calc_voltage:
        return {"ehull_df": df}

    d = (
        df.loc[df.groupby("x")["energy_formula"].idxmin()]
        .sort_values("x", ascending=False)
        .reset_index(drop=True)
    )
    rows, points = [], []
    for i in range(len(d) - 1):
        x1, x2 = d.loc[i, "x"], d.loc[i + 1, "x"]
        e1, e2 = d.loc[i, "energy_formula"], d.loc[i + 1, "energy_formula"]
        dx = x1 - x2
        if dx == 0:
            continue
        voltage = -(e1 - e2 - dx * ion_energy) / dx
        rows.append(
            {
                "ion": ion,
                "x_start": x1,
                "x_end": x2,
                "formula_start": d.loc[i, "formula_norm"],
                "formula_end": d.loc[i + 1, "formula_norm"],
                "delta_x": dx,
                "voltage": voltage,
            }
        )
        points.extend([{"x": x1, "voltage": voltage}, {"x": x2, "voltage": voltage}])

    return {
        "ehull_df": df,
        "vol_df": pd.DataFrame(rows),
        "vol_points": pd.DataFrame(points),
    }

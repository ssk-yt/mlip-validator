"""Equation-of-State fit for bulk modulus via MACE-MP-0 (§5.5).

Volume sweep around the relaxed structure, energy at each point, then an ASE
EquationOfState fit. Bulk modulus is reported in GPa (converted at this boundary
from eV/A^3). Raw (V, E) points are returned inline; the MCP layer offloads them
to disk (§6.3).
"""

from __future__ import annotations

import sys
import time
from contextlib import redirect_stdout
from typing import Literal

import numpy as np
from ase.eos import EquationOfState
from ase.optimize import LBFGS

from .calculators import _detect_best_device, get_calculator
from .structures import structure_dict_to_atoms
from ..utils.logging import get_logger

logger = get_logger("eos")

# eV/A^3 -> GPa
_EV_PER_A3_TO_GPA = 160.21766208

# Our EOS-type names -> ASE EquationOfState tokens.
_EOS_TYPE = {
    "birch_murnaghan": "birchmurnaghan",
    "vinet": "vinet",
    "murnaghan": "murnaghan",
}


class ConvergenceError(Exception):
    """Geometry relaxation failed to reach the requested force tolerance."""


def _relax_positions(atoms, fmax: float, steps: int = 200) -> None:
    """Relax internal coordinates only (cell fixed); stdout -> stderr."""
    with redirect_stdout(sys.stderr):
        opt = LBFGS(atoms, logfile=None)
        converged = opt.run(fmax=fmax, steps=steps)
    if not converged:
        raise ConvergenceError(
            f"LBFGS did not reach fmax={fmax} within {steps} steps"
        )


def compute_eos(
    structure_dict: dict,
    model: str = "mace-mp-0-medium",
    n_volumes: int = 9,
    strain_range: tuple[float, float] = (-0.05, 0.05),
    eos_type: Literal["birch_murnaghan", "vinet", "murnaghan"] = "birch_murnaghan",
    relax_each: bool = True,
    fmax_relax: float = 0.01,
) -> dict:
    """Fit an equation of state and return the bulk modulus (GPa).

    Args:
        structure_dict: pymatgen Structure dict.
        model: MACE-MP-0 size variant.
        n_volumes: number of volume points in the sweep.
        strain_range: (min, max) volumetric strain.
        eos_type: EOS model to fit.
        relax_each: relax internal coordinates at each volume (cell fixed).
        fmax_relax: force convergence threshold (eV/A).
    """
    if eos_type not in _EOS_TYPE:
        raise ValueError(f"unknown eos_type {eos_type!r}; expected {list(_EOS_TYPE)}")

    t0 = time.perf_counter()
    calc = get_calculator(model)  # type: ignore[arg-type]
    # Report the device the calculator actually loaded on (may differ from the
    # detected best device after an MPS->CPU fallback).
    device = str(getattr(calc, "device", _detect_best_device()))

    atoms = structure_dict_to_atoms(structure_dict)
    n_atoms = len(atoms)
    atoms.calc = calc

    # Initial relaxation of internal coordinates. [要検証: セル緩和を入れて平衡体積を
    # 厳密化するか。Phase 0 は内部座標のみ緩和し、平衡体積は EOS フィットから取る]
    if relax_each:
        _relax_positions(atoms, fmax_relax)

    strain_min, strain_max = strain_range
    strains = np.linspace(strain_min, strain_max, n_volumes)

    volumes: list[float] = []
    energies: list[float] = []
    for strain in strains:
        atoms_s = atoms.copy()
        atoms_s.calc = calc
        scale = (1.0 + strain) ** (1.0 / 3.0)
        atoms_s.set_cell(atoms_s.cell * scale, scale_atoms=True)
        # LBFGS on atoms moves only positions; the (strained) cell stays fixed,
        # which is the correct constant-volume relaxation for an EOS point.
        if relax_each:
            _relax_positions(atoms_s, fmax_relax)
        with redirect_stdout(sys.stderr):
            energy = atoms_s.get_potential_energy()
        volumes.append(float(atoms_s.get_volume()))
        energies.append(float(energy))

    eos = EquationOfState(volumes, energies, eos=_EOS_TYPE[eos_type])
    try:
        v0, e0, bulk_modulus_ev = eos.fit()
    except Exception as exc:  # ASE raises bare exceptions on bad fits
        raise ConvergenceError(f"EOS fit failed: {exc}") from exc

    fit_quality = _fit_quality(volumes, energies)
    elapsed = time.perf_counter() - t0

    return {
        "bulk_modulus_GPa": float(bulk_modulus_ev * _EV_PER_A3_TO_GPA),
        "equilibrium_volume_per_atom": float(v0 / n_atoms),
        "equilibrium_energy_per_atom": float(e0 / n_atoms),
        "fit_quality": fit_quality,
        "raw_data": [
            {"volume": v, "energy": e} for v, e in zip(volumes, energies)
        ],
        "metadata": {
            "model": model,
            "device": device,
            "n_atoms": n_atoms,
            "eos_type": eos_type,
            "compute_time_seconds": round(elapsed, 2),
        },
    }


def _fit_quality(volumes: list[float], energies: list[float]) -> dict:
    """Smoothness diagnostic: r^2 / RMSE of a cubic E(V) fit.

    Not the EOS fit itself — a low r^2 here flags non-smooth E-V curves
    (e.g. a relaxation that jumped to a different minimum).
    """
    v = np.asarray(volumes)
    e = np.asarray(energies)
    coeffs = np.polyfit(v, e, deg=min(3, len(v) - 1))
    pred = np.polyval(coeffs, v)
    residuals = e - pred
    ss_res = float(np.sum(residuals**2))
    ss_tot = float(np.sum((e - e.mean()) ** 2))
    r_squared = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0
    rmse = float(np.sqrt(np.mean(residuals**2)))
    return {"r_squared": r_squared, "rmse": rmse}

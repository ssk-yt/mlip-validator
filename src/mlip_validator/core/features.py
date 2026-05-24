"""System feature extraction for risk detection (§5.3).

Pure analysis of composition + geometry via pymatgen. The output feeds
``rules.detect_risks``; keep features cheap and deterministic.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel
from pymatgen.core import Element, Structure

from ..utils.logging import get_logger

logger = get_logger("features")

# 3d transition metals whose spin state matters for MLIP accuracy.
_MAGNETIC_3D = {"V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu"}
# Lanthanoids with partially filled 4f (La / Lu excluded: f0 / f14).
_MAGNETIC_LANTHANOIDS = {
    "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd",
    "Tb", "Dy", "Ho", "Er", "Tm", "Yb",
}
_MAGNETIC = _MAGNETIC_3D | _MAGNETIC_LANTHANOIDS

# "Late" 3d metals that, in oxides/chalcogenides, often need DFT+U.
_LATE_3D = {"Mn", "Fe", "Co", "Ni", "Cu"}

_HALOGENS = {"F", "Cl", "Br", "I", "At"}
_CHALCOGENS = {"S", "Se", "Te"}  # O handled separately as "oxide"


class SystemFeatures(BaseModel):
    # Composition
    formula: str
    elements: list[str]
    n_atoms: int
    n_species: int

    # Elemental character
    has_magnetic_elements: bool
    magnetic_elements: list[str]
    has_d_block: bool
    has_f_block: bool
    has_alkali: bool
    has_alkaline_earth: bool

    # Strong correlation
    is_likely_strongly_correlated: bool
    strongly_correlated_reason: str | None

    # Bonding / polarity
    has_oxide: bool
    has_halide: bool
    has_chalcogenide: bool

    # Structural
    density: float  # g/cm^3
    spacegroup_number: int | None
    dimensionality: Literal[0, 1, 2, 3]

    # Electronic (heuristic)
    likely_open_shell: bool | None
    estimated_band_gap_class: Literal["metal", "semiconductor", "insulator", "unknown"]


def _dimensionality(structure: Structure) -> Literal[0, 1, 2, 3]:
    """Best-effort dimensionality; defaults to 3D if analysis is unavailable."""
    import warnings

    try:
        from pymatgen.analysis.dimensionality import get_dimensionality_larsen
        from pymatgen.analysis.local_env import CrystalNN

        # StructureGraph moved to pymatgen.core.graphs (with_local_env_strategy
        # is deprecated); fall back to the old location for older pymatgen.
        try:
            from pymatgen.core.graphs import StructureGraph

            build = StructureGraph.from_local_env_strategy
        except ImportError:  # pragma: no cover - older pymatgen
            from pymatgen.analysis.graphs import StructureGraph

            build = StructureGraph.with_local_env_strategy

        with warnings.catch_warnings():
            # CrystalNN emits oxidation-state / radius warnings on bare structures.
            warnings.simplefilter("ignore")
            sg = build(structure, CrystalNN())
            dim = get_dimensionality_larsen(sg)
        if dim in (0, 1, 2, 3):
            return dim  # type: ignore[return-value]
    except Exception as exc:
        logger.warning("dimensionality analysis failed: %s", exc)
    return 3


def extract_features(structure_dict: dict) -> dict:
    """Extract :class:`SystemFeatures` from a pymatgen Structure dict.

    Returns the model serialised with ``model_dump()`` (wire format).
    """
    structure = Structure.from_dict(structure_dict)
    comp = structure.composition

    elements = sorted({str(el) for el in comp.elements})
    element_objs = [Element(sym) for sym in elements]

    magnetic_elements = [e for e in elements if e in _MAGNETIC]
    has_oxide = "O" in elements
    has_halide = bool(set(elements) & _HALOGENS)
    has_chalcogenide = bool(set(elements) & _CHALCOGENS)

    # Strong correlation heuristic.
    is_sc = False
    sc_reason: str | None = None
    late_3d_present = sorted(set(elements) & _LATE_3D)
    if late_3d_present and (has_oxide or has_chalcogenide):
        anion = "oxide" if has_oxide else "chalcogenide"
        is_sc = True
        sc_reason = f"late 3d transition-metal {anion} ({', '.join(late_3d_present)})"
    elif any(e.is_lanthanoid or e.is_actinoid for e in element_objs):
        is_sc = True
        f_syms = [str(e) for e in element_objs if e.is_lanthanoid or e.is_actinoid]
        sc_reason = f"f-electron system ({', '.join(f_syms)})"

    has_d_block = any(e.block == "d" for e in element_objs)
    has_f_block = any(e.block == "f" for e in element_objs)
    has_alkali = any(e.is_alkali for e in element_objs)
    has_alkaline_earth = any(e.is_alkaline for e in element_objs)

    # Band-gap class: only a coarse guess without DFT. Pure metallic systems with
    # no electronegative anions -> "metal"; everything else stays "unknown".
    anions_present = has_oxide or has_halide or has_chalcogenide or "N" in elements
    all_metallic = all(e.is_metal for e in element_objs)
    band_gap_class: Literal["metal", "semiconductor", "insulator", "unknown"]
    if all_metallic and not anions_present:
        band_gap_class = "metal"
    else:
        band_gap_class = "unknown"

    features = SystemFeatures(
        formula=comp.reduced_formula,
        elements=elements,
        n_atoms=len(structure),
        n_species=len(elements),
        has_magnetic_elements=bool(magnetic_elements),
        magnetic_elements=magnetic_elements,
        has_d_block=has_d_block,
        has_f_block=has_f_block,
        has_alkali=has_alkali,
        has_alkaline_earth=has_alkaline_earth,
        is_likely_strongly_correlated=is_sc,
        strongly_correlated_reason=sc_reason,
        has_oxide=has_oxide,
        has_halide=has_halide,
        has_chalcogenide=has_chalcogenide,
        density=float(structure.density),
        spacegroup_number=_safe_spacegroup_number(structure),
        dimensionality=_dimensionality(structure),
        likely_open_shell=True if magnetic_elements else None,
        estimated_band_gap_class=band_gap_class,
    )
    return features.model_dump()


def _safe_spacegroup_number(structure: Structure) -> int | None:
    try:
        from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

        return SpacegroupAnalyzer(structure).get_space_group_number()
    except Exception as exc:
        logger.warning("spacegroup number analysis failed: %s", exc)
        return None

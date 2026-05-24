"""Structure retrieval and interconversion (§5.2).

Canonical wire format between tools and the agent is the pymatgen
``Structure.as_dict()`` representation. Convert to ASE Atoms only at compute
boundaries via ``structure_dict_to_atoms`` / ``atoms_to_structure_dict``.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from ase import Atoms
from pymatgen.core import Structure
from pymatgen.io.ase import AseAtomsAdaptor

from ..utils.cache import _data_dir
from ..utils.logging import get_logger

logger = get_logger("structures")

_MP_API_KEY_ENV = "MP_API_KEY"

# Fields pulled from the MP summary endpoint.
_MP_FIELDS = [
    "material_id",
    "formula_pretty",
    "structure",
    "symmetry",
    "nsites",
    "energy_per_atom",
    "band_gap",
    "formation_energy_per_atom",
    "energy_above_hull",
]


class StructureNotFoundError(Exception):
    """No structure matched the query (MP lookup or local file)."""


def _structures_dir() -> Path:
    path = _data_dir() / "structures"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _doc_to_result(doc) -> dict:
    """Map an MP summary doc to our structure result dict."""
    symmetry = getattr(doc, "symmetry", None)
    spacegroup = getattr(symmetry, "symbol", None) if symmetry else None
    structure: Structure = doc.structure
    return {
        "structure_dict": structure.as_dict(),
        "mp_id": str(doc.material_id),
        "formula": doc.formula_pretty,
        "spacegroup": spacegroup,
        "n_atoms": doc.nsites,
        "energy_per_atom": doc.energy_per_atom,
        "band_gap": doc.band_gap,
        "formation_energy_per_atom": doc.formation_energy_per_atom,
    }


def fetch_from_mp(
    formula: str | None = None,
    mp_id: str | None = None,
    spacegroup: int | None = None,
) -> dict:
    """Fetch a structure from Materials Project.

    Provide ``formula`` and/or ``mp_id``. When several entries match a formula,
    the most stable (lowest ``energy_above_hull``) is returned. Results are
    cached under ``data/structures/``.
    """
    if not formula and not mp_id:
        raise ValueError("provide at least one of formula / mp_id")

    api_key = os.environ.get(_MP_API_KEY_ENV)
    if not api_key:
        raise RuntimeError(
            f"{_MP_API_KEY_ENV} is not set; cannot query Materials Project"
        )

    cache_name = mp_id or formula
    cache_fp = _structures_dir() / f"{cache_name}.json"
    if cache_fp.exists():
        try:
            with cache_fp.open("r", encoding="utf-8") as f:
                logger.info("structure cache hit: %s", cache_name)
                return json.load(f)
        except (json.JSONDecodeError, OSError) as exc:
            logger.warning("structure cache unreadable (%s): %s", cache_name, exc)

    from mp_api.client import MPRester

    query: dict = {"fields": _MP_FIELDS}
    if mp_id:
        query["material_ids"] = [mp_id]
    if formula:
        query["formula"] = formula
    if spacegroup is not None:
        query["spacegroup_number"] = spacegroup

    logger.info("querying MP: %s", {k: v for k, v in query.items() if k != "fields"})
    with MPRester(api_key) as mpr:
        docs = mpr.materials.summary.search(**query)

    if not docs:
        raise StructureNotFoundError(
            f"no MP structure for formula={formula!r} mp_id={mp_id!r} "
            f"spacegroup={spacegroup!r}"
        )

    # Prefer the most stable entry when several match.
    docs.sort(key=lambda d: (d.energy_above_hull is None, d.energy_above_hull or 0.0))
    result = _doc_to_result(docs[0])

    try:
        with cache_fp.open("w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False)
    except OSError as exc:
        logger.warning("could not cache structure %s: %s", cache_name, exc)

    return result


def load_cif(filepath: str) -> dict:
    """Load a structure from a local CIF file."""
    fp = Path(filepath)
    if not fp.exists():
        raise StructureNotFoundError(f"CIF file not found: {filepath}")

    structure = Structure.from_file(str(fp))
    sga_spacegroup = None
    try:
        from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

        sga_spacegroup = SpacegroupAnalyzer(structure).get_space_group_symbol()
    except Exception as exc:  # symmetry analysis is best-effort
        logger.warning("spacegroup analysis failed for %s: %s", filepath, exc)

    return {
        "structure_dict": structure.as_dict(),
        "mp_id": None,
        "formula": structure.composition.reduced_formula,
        "spacegroup": sga_spacegroup,
        "n_atoms": len(structure),
        "energy_per_atom": None,
        "band_gap": None,
        "formation_energy_per_atom": None,
    }


def structure_dict_to_atoms(structure_dict: dict) -> Atoms:
    """Convert a pymatgen Structure dict to an ASE Atoms object."""
    structure = Structure.from_dict(structure_dict)
    return AseAtomsAdaptor.get_atoms(structure)


def atoms_to_structure_dict(atoms: Atoms) -> dict:
    """Convert an ASE Atoms object to a pymatgen Structure dict (wire format)."""
    structure = AseAtomsAdaptor.get_structure(atoms)
    return structure.as_dict()

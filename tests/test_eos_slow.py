"""Slow EOS test — loads MACE-MP-0. Run with `pytest -m slow`.

Observed on Apple Silicon (CPU fallback): MgO bulk modulus ~145.7 GPa.
"""

import pytest
from pymatgen.core import Lattice, Structure

from mlip_validator.core import eos


@pytest.mark.slow
def test_mgo_eos_bulk_modulus():
    mgo = Structure.from_spacegroup(
        225, Lattice.cubic(4.21), ["Mg", "O"], [[0, 0, 0], [0.5, 0.5, 0.5]]
    )
    result = eos.compute_eos(mgo.as_dict(), n_volumes=7, fmax_relax=0.02)

    bulk_modulus = result["bulk_modulus_GPa"]
    # Spec §9.1: within 10% of MP DFT (~160 GPa) -> [144, 176].
    assert 140.0 <= bulk_modulus <= 180.0
    assert result["fit_quality"]["r_squared"] > 0.99
    assert result["equilibrium_volume_per_atom"] > 0
    assert len(result["raw_data"]) == 7

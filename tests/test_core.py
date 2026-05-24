"""Core tests for feature extraction, conversions and UQ (no MACE/MP)."""

import pytest
from pymatgen.core import Lattice, Structure

from mlip_validator.core import features, rules, structures, uq


def _mgo() -> Structure:
    return Structure(Lattice.cubic(4.21), ["Mg", "O"], [[0, 0, 0], [0.5, 0.5, 0.5]])


def _lacoo3() -> Structure:
    return Structure(
        Lattice.cubic(3.80),
        ["La", "Co", "O", "O", "O"],
        [[0, 0, 0], [0.5, 0.5, 0.5], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]],
    )


def _puo2() -> Structure:
    return Structure(
        Lattice.cubic(5.40),
        ["Pu", "O", "O"],
        [[0, 0, 0], [0.25, 0.25, 0.25], [0.75, 0.75, 0.75]],
    )


def test_mgo_features_clean():
    f = features.extract_features(_mgo().as_dict())
    assert f["formula"] == "MgO"
    assert f["has_magnetic_elements"] is False
    assert f["is_likely_strongly_correlated"] is False
    assert f["has_oxide"] is True
    assert f["density"] > 0


def test_lacoo3_features_flag_correlation():
    f = features.extract_features(_lacoo3().as_dict())
    assert "Co" in f["magnetic_elements"]
    assert f["is_likely_strongly_correlated"] is True
    assert f["strongly_correlated_reason"] is not None
    # end-to-end through the rule engine
    assert rules.detect_risks(f)["overall_severity"] == "high"


def test_puo2_features_to_critical():
    f = features.extract_features(_puo2().as_dict())
    assert "Pu" in f["elements"]
    assert rules.detect_risks(f)["overall_severity"] == "critical"


def test_structure_dict_atoms_roundtrip():
    d = _mgo().as_dict()
    atoms = structures.structure_dict_to_atoms(d)
    assert len(atoms) == 2
    back = structures.atoms_to_structure_dict(atoms)
    assert Structure.from_dict(back).composition.reduced_formula == "MgO"


def test_uq_no_reference_uses_domain_risk():
    risks = rules.detect_risks(
        features.extract_features(_mgo().as_dict())
    )
    report = uq.assess_uncertainty(
        primary_result={"bulk_modulus_GPa": 165.0},
        structure_dict=_mgo().as_dict(),
        features_dict=features.extract_features(_mgo().as_dict()),
        risks_dict=risks,
    )
    assert report["overall_confidence"] == "high"  # info severity -> 0.9
    assert report["reference_match_score"] is None


def test_uq_reference_match_penalizes_deviation():
    risks = rules.detect_risks(features.extract_features(_mgo().as_dict()))
    far = uq.assess_uncertainty(
        primary_result={"bulk_modulus_GPa": 300.0},
        structure_dict=_mgo().as_dict(),
        features_dict=features.extract_features(_mgo().as_dict()),
        risks_dict=risks,
        reference_value=160.0,
    )
    assert far["reference_match_score"] is not None
    assert far["reference_match_score"] < 0.2  # ~88% deviation

"""Risk-rule tests — no MACE/MP needed (pure feature-dict -> assessment)."""

from mlip_validator.core import rules


def _features(**overrides) -> dict:
    base = {
        "elements": ["Mg", "O"],
        "magnetic_elements": [],
        "is_likely_strongly_correlated": False,
        "strongly_correlated_reason": None,
    }
    base.update(overrides)
    return base


def test_mgo_no_risks():
    assessment = rules.detect_risks(_features())
    assert assessment["overall_severity"] == "info"
    assert assessment["risks"] == []


def test_lacoo3_magnetic_and_correlation_high():
    assessment = rules.detect_risks(
        _features(
            elements=["La", "Co", "O"],
            magnetic_elements=["Co"],
            is_likely_strongly_correlated=True,
            strongly_correlated_reason="late 3d transition-metal oxide (Co)",
        )
    )
    categories = {r["category"] for r in assessment["risks"]}
    assert categories == {"magnetic_elements", "strong_correlation"}
    assert assessment["overall_severity"] == "high"


def test_puo2_ood_critical():
    assessment = rules.detect_risks(
        _features(
            elements=["Pu", "O"],
            is_likely_strongly_correlated=True,
            strongly_correlated_reason="f-electron system (Pu)",
        )
    )
    categories = {r["category"] for r in assessment["risks"]}
    assert "out_of_distribution_elements" in categories
    assert assessment["overall_severity"] == "critical"
    ood = next(
        r for r in assessment["risks"]
        if r["category"] == "out_of_distribution_elements"
    )
    assert "Pu" in ood["message"]

"""Domain-risk detection rules (§5.4).

Declarative rule list so Phase 1+ can extend it without touching the engine.
Each rule maps :class:`SystemFeatures` (as a dict) to zero or one :class:`Risk`.
"""

from __future__ import annotations

from typing import Callable, Literal

from pydantic import BaseModel

from ..utils.logging import get_logger

logger = get_logger("rules")

Severity = Literal["info", "low", "medium", "high", "critical"]

_SEVERITY_ORDER: dict[Severity, int] = {
    "info": 0,
    "low": 1,
    "medium": 2,
    "high": 3,
    "critical": 4,
}

# Elements essentially absent from MACE-MP-0 training data.
_OOD_ELEMENTS = {"Pu", "Am", "Cm", "Bk", "Cf"}


class Risk(BaseModel):
    category: str
    severity: Severity
    message: str
    details: str
    suggested_checks: list[str]


class RiskAssessment(BaseModel):
    risks: list[Risk]
    overall_severity: Severity
    summary: str


class _Rule(BaseModel):
    category: str
    condition: Callable[[dict], bool]
    severity: Severity
    message: Callable[[dict], str]
    details: str
    suggested_checks: list[str]

    model_config = {"arbitrary_types_allowed": True}


RULES: list[_Rule] = [
    _Rule(
        category="magnetic_elements",
        condition=lambda f: bool(f["magnetic_elements"]),
        severity="high",
        message=lambda f: f"系に磁性元素が含まれます: {f['magnetic_elements']}",
        details=(
            "磁性元素のスピン状態は MLIP の予測精度に大きく影響します。"
            "MLIP の学習データが特定のスピン状態に偏っている場合、"
            "別のスピン状態を持つ系では結果が信頼できません。"
        ),
        suggested_checks=["spin_state_energy_comparison"],
    ),
    _Rule(
        category="strong_correlation",
        condition=lambda f: bool(f["is_likely_strongly_correlated"]),
        severity="high",
        message=lambda f: f"強相関系の可能性: {f['strongly_correlated_reason']}",
        details=(
            "後期 3d 遷移金属酸化物やランタノイド系は DFT+U が必要なことが多く、"
            "MLIP の学習設定によっては結果が信頼できません。"
        ),
        suggested_checks=["dft_u_comparison", "spin_state_energy_comparison"],
    ),
    _Rule(
        category="out_of_distribution_elements",
        condition=lambda f: bool(set(f["elements"]) & _OOD_ELEMENTS),
        severity="critical",
        message=lambda f: (
            "学習データにほぼ含まれない元素: "
            f"{sorted(set(f['elements']) & _OOD_ELEMENTS)}"
        ),
        details=(
            "MACE-MP-0 の学習データには超ウラン元素がほぼ含まれません。"
            "別の MLIP の検討を推奨します。"
        ),
        suggested_checks=[],
    ),
]


def detect_risks(features_dict: dict) -> dict:
    """Evaluate all rules against extracted features.

    Returns a :class:`RiskAssessment` dict. ``overall_severity`` is the maximum
    severity among triggered risks, or ``"info"`` when none fire.
    """
    risks: list[Risk] = []
    for rule in RULES:
        try:
            if rule.condition(features_dict):
                risks.append(
                    Risk(
                        category=rule.category,
                        severity=rule.severity,
                        message=rule.message(features_dict),
                        details=rule.details,
                        suggested_checks=list(rule.suggested_checks),
                    )
                )
        except (KeyError, TypeError) as exc:
            logger.warning("rule %s failed to evaluate: %s", rule.category, exc)

    if risks:
        overall = max(risks, key=lambda r: _SEVERITY_ORDER[r.severity]).severity
        summary = _summarize(risks, overall)
    else:
        overall = "info"
        summary = "検出されたドメインリスクはありません。"

    return RiskAssessment(
        risks=risks, overall_severity=overall, summary=summary
    ).model_dump()


def _summarize(risks: list[Risk], overall: Severity) -> str:
    categories = ", ".join(r.category for r in risks)
    return f"{len(risks)} 件のリスクを検出 (最大重要度: {overall}): {categories}"

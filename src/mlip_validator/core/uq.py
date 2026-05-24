"""Uncertainty quantification (§5.8).

Phase 0 minimal: combine a domain-risk heuristic with an optional reference
deviation and optional ensemble disagreement. The core differentiator is giving
a defensible confidence even when no DFT reference value exists.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from pydantic import BaseModel

from ..utils.logging import get_logger

logger = get_logger("uq")

Confidence = Literal["high", "medium", "low", "unknown"]

# Map domain-risk severity to a confidence contribution in [0, 1].
_SEVERITY_TO_SCORE = {
    "critical": 0.1,
    "high": 0.3,
    "medium": 0.5,
    "low": 0.7,
    "info": 0.9,
}


class UQReport(BaseModel):
    overall_confidence: Confidence

    physical_consistency: float | None = None
    ensemble_disagreement: float | None = None
    distribution_distance: float | None = None
    domain_risk_score: float | None = None
    reference_match_score: float | None = None

    reasoning: str
    warnings: list[str]
    recommendations: list[str]


def _extract_primary(primary_result: dict) -> float | None:
    """Pull the scalar to compare against a reference value."""
    if "primary_value" in primary_result:
        return primary_result["primary_value"]
    for key in ("bulk_modulus_GPa", "value"):
        if key in primary_result:
            return primary_result[key]
    return None


def assess_uncertainty(
    primary_result: dict,
    structure_dict: dict,
    features_dict: dict,
    risks_dict: dict,
    reference_value: float | None = None,
    ensemble_results: list[dict] | None = None,
) -> dict:
    """Assess confidence in a validation result. Returns a :class:`UQReport` dict."""
    scores: dict[str, float] = {}

    overall_severity = risks_dict.get("overall_severity", "info")
    scores["domain_risk"] = _SEVERITY_TO_SCORE.get(overall_severity, 0.5)

    reference_match: float | None = None
    primary_value = _extract_primary(primary_result)
    if reference_value is not None and primary_value is not None and reference_value != 0:
        deviation = abs(primary_value - reference_value) / abs(reference_value)
        reference_match = max(0.0, 1.0 - deviation)
        scores["reference_match"] = reference_match

    ensemble_score: float | None = None
    if ensemble_results and len(ensemble_results) > 1:
        values = [
            _extract_primary(r) for r in ensemble_results
        ]
        values = [v for v in values if v is not None]
        if len(values) > 1 and np.mean(values) != 0:
            std_rel = float(np.std(values) / abs(np.mean(values)))
            ensemble_score = max(0.0, 1.0 - std_rel * 10)
            scores["ensemble"] = ensemble_score

    # Combine. [議論の余地: 単純平均は粗い。Phase 1+ で Bayesian / 学習ベース統合]
    if scores:
        overall_score = float(np.mean(list(scores.values())))
        if overall_score > 0.7:
            overall_confidence: Confidence = "high"
        elif overall_score > 0.4:
            overall_confidence = "medium"
        else:
            overall_confidence = "low"
    else:
        overall_confidence = "unknown"

    report = UQReport(
        overall_confidence=overall_confidence,
        domain_risk_score=scores.get("domain_risk"),
        ensemble_disagreement=ensemble_score,
        reference_match_score=reference_match,
        reasoning=_generate_reasoning(scores, risks_dict, reference_value),
        warnings=_generate_warnings(risks_dict),
        recommendations=_generate_recommendations(scores, risks_dict),
    )
    return report.model_dump()


def _generate_reasoning(
    scores: dict[str, float], risks_dict: dict, reference_value: float | None
) -> str:
    parts = [
        f"ドメインリスク重要度は '{risks_dict.get('overall_severity', 'info')}' "
        f"(信頼度寄与 {scores.get('domain_risk', float('nan')):.2f})。"
    ]
    if "reference_match" in scores:
        parts.append(
            f"参照値との一致度は {scores['reference_match']:.2f} "
            f"(参照値 {reference_value})。"
        )
    else:
        parts.append("参照値が無いため、ドメインリスク主体の heuristic 判定。")
    if "ensemble" in scores:
        parts.append(f"アンサンブル一致度は {scores['ensemble']:.2f}。")
    return " ".join(parts)


def _generate_warnings(risks_dict: dict) -> list[str]:
    return [
        f"[{r['severity']}] {r['message']}"
        for r in risks_dict.get("risks", [])
        if r["severity"] in ("high", "critical")
    ]


def _generate_recommendations(scores: dict[str, float], risks_dict: dict) -> list[str]:
    recs: list[str] = []
    for r in risks_dict.get("risks", []):
        recs.extend(r.get("suggested_checks", []))
    if "reference_match" not in scores:
        recs.append("DFT/実験の参照値があれば assess_uncertainty に渡して再評価")
    if "ensemble" not in scores:
        recs.append("複数 MLIP モデルでの ensemble 比較 [Phase 1+]")
    # de-duplicate, preserve order
    seen: set[str] = set()
    return [r for r in recs if not (r in seen or seen.add(r))]

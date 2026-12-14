"""Pydantic schemas matching dataset/output_json.md and dataset/sample_output.csv."""

from __future__ import annotations

import json
from typing import Any, Literal, Optional
from pydantic import BaseModel, Field

MetricStatus = Literal["confirmed", "pending", "unavailable", "partial_window", "projected"]


def _clean_number(val: float | int) -> float | int:
    """Return int if float represents a whole number (e.g. 55.0 -> 55), else rounded float."""
    if isinstance(val, bool):
        return int(val)
    if isinstance(val, int):
        return val
    if float(val).is_integer():
        return int(val)
    return round(float(val), 4)


class ScopeRef(BaseModel):
    scope_id: str


class AllocationItem(BaseModel):
    ad_variant_id: str
    scope: ScopeRef
    allocation_usd: float = Field(..., ge=0)

    def to_export_dict(self) -> dict[str, Any]:
        return {
            "ad_variant_id": self.ad_variant_id,
            "scope": {"scope_id": self.scope.scope_id},
            "allocation_usd": _clean_number(self.allocation_usd),
        }


class PrimaryMetric(BaseModel):
    name: str
    value: Optional[float] = None
    unit: str
    status: MetricStatus

    def to_export_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "value": None if self.value is None else round(float(self.value), 2),
            "unit": self.unit,
            "status": self.status,
        }


class SecondaryMetric(BaseModel):
    name: str
    value: Optional[float] = None
    unit: str = "percent"
    status: MetricStatus
    operator: Literal["<=", ">="]
    limit: float
    meets_limit: Optional[bool] = None

    def to_export_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "value": None if self.value is None else round(float(self.value), 2),
            "unit": self.unit,
            "status": self.status,
            "operator": self.operator,
            "limit": _clean_number(self.limit),
            "meets_limit": self.meets_limit,
        }


class DecisionMetricItem(BaseModel):
    ad_variant_id: str
    scope: ScopeRef
    spend_usd: Optional[float] = None
    qualifying_outcomes: Optional[int] = None
    primary: PrimaryMetric
    secondary: SecondaryMetric

    def to_export_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "ad_variant_id": self.ad_variant_id,
            "scope": {"scope_id": self.scope.scope_id},
        }
        if self.spend_usd is not None:
            out["spend_usd"] = round(float(self.spend_usd), 2)
        if self.qualifying_outcomes is not None:
            out["qualifying_outcomes"] = int(self.qualifying_outcomes)
        out["primary"] = self.primary.to_export_dict()
        out["secondary"] = self.secondary.to_export_dict()
        return out


class CreativeRecommendationItem(BaseModel):
    ad_variant_id: Optional[str] = None
    element: str
    proposed_change: str
    reference: Optional[str] = None
    reason: Optional[str] = None
    source_id: Optional[str] = None

    def to_export_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "ad_variant_id": self.ad_variant_id,
            "element": self.element,
            "proposed_change": self.proposed_change,
        }
        if self.reference is not None:
            out["reference"] = self.reference
        if self.reason is not None:
            out["reason"] = self.reason
        if self.source_id is not None:
            out["source_id"] = self.source_id
        return out


class ComparisonItem(BaseModel):
    status: Literal["analyzed", "proposed"]
    comparison_id: Optional[str] = None
    arms: list[str]
    varied: list[str]
    held_fixed: list[str]
    finding: Optional[str] = None
    decision_rule: Optional[str] = None
    estimated_cost_usd: Optional[float] = None
    available_for_test_usd: Optional[float] = None
    fits_budget: Optional[bool] = None
    fits_deadline: Optional[bool] = None

    def to_export_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "status": self.status,
            "comparison_id": self.comparison_id,
            "arms": list(self.arms),
            "varied": list(self.varied),
            "held_fixed": list(self.held_fixed),
        }
        if self.finding is not None:
            out["finding"] = self.finding
        if self.decision_rule is not None:
            out["decision_rule"] = self.decision_rule
        if self.estimated_cost_usd is not None:
            out["estimated_cost_usd"] = _clean_number(self.estimated_cost_usd)
        if self.available_for_test_usd is not None:
            out["available_for_test_usd"] = _clean_number(self.available_for_test_usd)
        if self.fits_budget is not None:
            out["fits_budget"] = self.fits_budget
        if self.fits_deadline is not None:
            out["fits_deadline"] = self.fits_deadline
        return out


class EvidenceRefItem(BaseModel):
    source_id: str
    detail: str

    def to_export_dict(self) -> dict[str, Any]:
        return {"source_id": self.source_id, "detail": self.detail}


def _compact_json(items: list[dict[str, Any]]) -> str:
    return json.dumps(items, ensure_ascii=False, separators=(",", ":"))


def _single_line(text: str) -> str:
    import re
    cleaned = re.sub(r"</?[a-zA-Z_][a-zA-Z0-9_-]*>", " ", text)
    return " ".join(cleaned.splitlines()).strip()


class CampaignPlanOutput(BaseModel):
    case_id: str
    allocations: list[AllocationItem] = Field(default_factory=list)
    unallocated_budget_usd: float = Field(..., ge=0)
    decision_metrics: list[DecisionMetricItem] = Field(default_factory=list)
    creative_recommendations: list[CreativeRecommendationItem] = Field(default_factory=list)
    comparisons: list[ComparisonItem] = Field(default_factory=list)
    evidence_refs: list[EvidenceRefItem] = Field(default_factory=list)
    rationale: str

    def to_csv_row(self) -> dict[str, str]:
        return {
            "case_id": self.case_id,
            "allocations_json": _compact_json([a.to_export_dict() for a in self.allocations]),
            "unallocated_budget_usd": str(_clean_number(self.unallocated_budget_usd)),
            "decision_metrics_json": _compact_json([d.to_export_dict() for d in self.decision_metrics]),
            "creative_recommendations_json": _compact_json(
                [c.to_export_dict() for c in self.creative_recommendations]
            ),
            "comparisons_json": _compact_json([c.to_export_dict() for c in self.comparisons]),
            "evidence_refs_json": _compact_json([e.to_export_dict() for e in self.evidence_refs]),
            "rationale": _single_line(self.rationale),
        }

    @classmethod
    def from_csv_row(cls, row: dict[str, str]) -> "CampaignPlanOutput":
        return cls(
            case_id=row["case_id"],
            allocations=[AllocationItem.model_validate(x) for x in json.loads(row["allocations_json"])],
            unallocated_budget_usd=float(row["unallocated_budget_usd"]),
            decision_metrics=[
                DecisionMetricItem.model_validate(x) for x in json.loads(row["decision_metrics_json"])
            ],
            creative_recommendations=[
                CreativeRecommendationItem.model_validate(x)
                for x in json.loads(row["creative_recommendations_json"])
            ],
            comparisons=[ComparisonItem.model_validate(x) for x in json.loads(row["comparisons_json"])],
            evidence_refs=[EvidenceRefItem.model_validate(x) for x in json.loads(row["evidence_refs_json"])],
            rationale=row["rationale"],
        )

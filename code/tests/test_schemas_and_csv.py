import csv
import json
from pathlib import Path
import pytest

from src.schemas import (
    AllocationItem,
    CampaignPlanOutput,
    ComparisonItem,
    CreativeRecommendationItem,
    DecisionMetricItem,
    EvidenceRefItem,
    PrimaryMetric,
    ScopeRef,
    SecondaryMetric,
)
from src.csv_writer import write_output_csv, REQUIRED_COLUMNS


def test_compact_json_preserves_required_nulls_and_zeros():
    plan = CampaignPlanOutput(
        case_id="case_01",
        allocations=[
            AllocationItem(
                ad_variant_id="ad_12",
                scope=ScopeRef(scope_id="scope_110"),
                allocation_usd=55,
            )
        ],
        unallocated_budget_usd=0,
        decision_metrics=[
            DecisionMetricItem(
                ad_variant_id="ad_12",
                scope=ScopeRef(scope_id="scope_29"),
                spend_usd=72.0,
                qualifying_outcomes=0,
                primary=PrimaryMetric(
                    name="cost_per_outcome", value=None, unit="USD", status="unavailable"
                ),
                secondary=SecondaryMetric(
                    name="seven_day_uninstall_rate",
                    value=None,
                    unit="percent",
                    status="pending",
                    operator="<=",
                    limit=10.0,
                    meets_limit=None,
                ),
            )
        ],
        creative_recommendations=[
            CreativeRecommendationItem(
                ad_variant_id=None,
                element="new concept",
                proposed_change="Create a 15s demo opener.",
                reference="00:00-00:03",
                reason="Shows product value early.",
                source_id="video-segment_01",
            )
        ],
        comparisons=[
            ComparisonItem(
                status="proposed",
                comparison_id=None,
                arms=["A: control", "B: variant"],
                varied=["opening scene"],
                held_fixed=["copy", "audience"],
                decision_rule="Switch if CPA drops and uninstalls <= 10%.",
            )
        ],
        evidence_refs=[
            EvidenceRefItem(source_id="case_01", detail="Budget $55")
        ],
        rationale="Fund ad_12 in scope_110.",
    )

    row = plan.to_csv_row()
    assert list(row.keys()) == REQUIRED_COLUMNS
    assert row["unallocated_budget_usd"] == "0"

    dm = json.loads(row["decision_metrics_json"])
    assert dm[0]["qualifying_outcomes"] == 0
    assert dm[0]["primary"]["value"] is None
    assert dm[0]["secondary"]["value"] is None
    assert dm[0]["secondary"]["meets_limit"] is None

    cr = json.loads(row["creative_recommendations_json"])
    assert "ad_variant_id" in cr[0] and cr[0]["ad_variant_id"] is None

    cmp = json.loads(row["comparisons_json"])
    assert "comparison_id" in cmp[0] and cmp[0]["comparison_id"] is None
    assert "estimated_cost_usd" not in cmp[0]
    assert "fits_deadline" not in cmp[0]
    assert "finding" not in cmp[0]


def test_csv_writer_utf8_lf_and_single_line_json(tmp_path: Path):
    plan = CampaignPlanOutput(
        case_id="case_99",
        allocations=[],
        unallocated_budget_usd=100,
        decision_metrics=[],
        creative_recommendations=[],
        comparisons=[],
        evidence_refs=[EvidenceRefItem(source_id="case_99", detail="No eligible ad")],
        rationale="Line 1.\nLine 2.",
    )
    out_file = tmp_path / "output.csv"
    write_output_csv([plan], out_file)

    raw = out_file.read_bytes()
    assert b"\r\n" not in raw
    text = raw.decode("utf-8")
    lines = text.splitlines()
    assert lines[0] == ",".join(REQUIRED_COLUMNS)

    with out_file.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1
    assert rows[0]["case_id"] == "case_99"
    assert rows[0]["allocations_json"] == "[]"
    assert rows[0]["rationale"] == "Line 1. Line 2."

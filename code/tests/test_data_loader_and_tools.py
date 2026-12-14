import csv
import json
from pathlib import Path
import pytest

from src.data_loader import DatasetLoader
from src.schemas import CampaignPlanOutput
from src.tools.brief_tool import get_client_brief
from src.tools.performance_tool import query_performance
from src.tools.comparison_tool import query_comparisons
from src.tools.validator_tool import verify_draft_plan

REPO_ROOT = Path(__file__).resolve().parents[2]
DATASET_DIR = REPO_ROOT / "dataset"


@pytest.fixture(scope="module")
def loader() -> DatasetLoader:
    return DatasetLoader(DATASET_DIR)


def test_temporal_cutoff_replaces_snapshot_only_after_reported_on(loader: DatasetLoader):
    # delivery_1000 has outcome-report_2056 (2026-08-20, count=140)
    # and outcome-report_2059 (2026-08-28, count=70)
    early = loader.get_latest_outcome_report(
        "delivery_1000", "verified_first_sandbox_campaign_published", as_of="2026-08-25"
    )
    assert early is not None
    assert early["report_id"] == "outcome-report_2056"
    assert early["count"] == 140

    late = loader.get_latest_outcome_report(
        "delivery_1000", "verified_first_sandbox_campaign_published", as_of="2026-08-28"
    )
    assert late is not None
    assert late["report_id"] == "outcome-report_2059"
    assert late["count"] == 70


def test_case_01_pending_secondary_is_not_leaked_at_as_of(loader: DatasetLoader):
    perf = query_performance(loader, "case_01")
    # delivery_04 is ad_12 in scope_29 (Seattle). On 2026-06-05, secondary-report_04 is pending.
    seattle_ad12 = [
        r for r in perf["deliveries"]
        if r["scope_id"] == "scope_29" and r["ad_id"] == "ad_12"
    ]
    assert len(seattle_ad12) == 1
    sec = seattle_ad12[0]["secondary_metric"]
    assert sec["report_id"] == "secondary-report_04"
    assert sec["status"] == "pending"
    assert sec["value"] is None
    assert sec["meets_limit"] is None
    assert sec["settles_on"] == "2026-06-08"


def test_case_01_brief_scopes_and_ad_limits(loader: DatasetLoader):
    brief = get_client_brief(loader, "case_01")
    assert brief["request"]["campaign_id"] == "campaign_03"
    assert "Starbucks" in brief["campaign_brief_markdown"]
    scope_ids = {s["scope_id"] for s in brief["scopes"]}
    assert "scope_110" in scope_ids
    assert "scope_29" in scope_ids
    limits = {(l["scope_id"], l["ad_id"]): l for l in brief["ad_limits"]}
    assert limits[("scope_110", "ad_12")]["max_spend_usd"] == 55.0


def test_case_01_comparisons_respect_as_of(loader: DatasetLoader):
    cmps = query_comparisons(loader, "case_01")
    assert len(cmps["comparisons"]) >= 1
    assert any(c["comparison_id"] == "ab-test_01" for c in cmps["comparisons"])

    # If cutoff is before 2026-06-03, ab-test_01 must not appear
    early = query_comparisons(loader, "case_01", as_of_override="2026-06-01")
    assert all(c["comparison_id"] != "ab-test_01" for c in early["comparisons"])


def test_validator_accepts_worked_sample_case_01_and_catches_errors(loader: DatasetLoader):
    with (DATASET_DIR / "sample_output.csv").open("r", encoding="utf-8") as f:
        sample_row = next(r for r in csv.DictReader(f) if r["case_id"] == "case_01")

    valid_plan = CampaignPlanOutput.from_csv_row(sample_row)
    res = verify_draft_plan(loader, "case_01", valid_plan)
    assert res["valid"] is True, f"Expected valid=True, got errors: {res['errors']}"

    # Break budget sum
    bad_budget = valid_plan.model_copy(deep=True)
    bad_budget.unallocated_budget_usd = 999
    res_b = verify_draft_plan(loader, "case_01", bad_budget)
    assert res_b["valid"] is False
    assert any("budget" in e.lower() for e in res_b["errors"])

    # Break ad_limit cap (ad_12 in scope_110 has max_spend_usd=55)
    bad_cap = valid_plan.model_copy(deep=True)
    bad_cap.allocations[0].allocation_usd = 60
    bad_cap.unallocated_budget_usd = 10
    res_c = verify_draft_plan(loader, "case_01", bad_cap)
    assert res_c["valid"] is False
    assert any("limit" in e.lower() or "cap" in e.lower() for e in res_c["errors"])

    # Break secondary limit compliance (ad_13 in scope_110 failed 12% > 10%)
    bad_sec = valid_plan.model_copy(deep=True)
    bad_sec.allocations[0].ad_variant_id = "ad_13"
    res_s = verify_draft_plan(loader, "case_01", bad_sec)
    assert res_s["valid"] is False
    assert any("secondary" in e.lower() or "limit" in e.lower() for e in res_s["errors"])

    # Hallucinated source_id
    bad_ref = valid_plan.model_copy(deep=True)
    bad_ref.evidence_refs[0].source_id = "outcome-report_999999"
    res_r = verify_draft_plan(loader, "case_01", bad_ref)
    assert res_r["valid"] is False
    assert any("source_id" in e.lower() or "citation" in e.lower() for e in res_r["errors"])


def test_validator_accepts_all_37_worked_sample_outputs(loader: DatasetLoader):
    with (DATASET_DIR / "sample_output.csv").open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 37
    failures = []
    for row in rows:
        plan = CampaignPlanOutput.from_csv_row(row)
        res = verify_draft_plan(loader, row["case_id"], plan)
        if not res["valid"]:
            failures.append((row["case_id"], res["errors"]))
    assert failures == [], f"Validator rejected worked samples: {failures}"


def test_video_keyframe_extraction_on_real_asset():
    from src.tools.creative_tool import extract_video_keyframes

    mp4s = list((DATASET_DIR / "media").rglob("*.mp4"))
    assert len(mp4s) > 0
    duration_sec, frames = extract_video_keyframes(mp4s[0], max_frames=8)
    assert duration_sec > 0
    assert len(frames) >= 2
    ts0, jpg0 = frames[0]
    assert ts0 == "00:00"
    assert jpg0[:2] == b"\xff\xd8"  # JPEG magic bytes


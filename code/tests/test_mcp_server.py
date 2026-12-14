from pathlib import Path
import json
import pytest

from src.mcp_server import (
    mcp,
    get_client_brief_mcp,
    query_performance_mcp,
    query_comparisons_mcp,
    inspect_creative_mcp,
    verify_draft_plan_mcp,
)


def test_mcp_server_tools_execute_and_respect_as_of():
    assert mcp.name == "orchestrate-campaign-mcp"

    brief = get_client_brief_mcp("case_01")
    assert brief["request"]["campaign_id"] == "campaign_03"
    assert brief["request"]["as_of"] == "2026-06-05"

    perf = query_performance_mcp("case_01", include_peer=False)
    assert len(perf["deliveries"]) == 4
    assert "scope_summaries_ranked" in perf

    cmps = query_comparisons_mcp("case_01")
    assert any(c["comparison_id"] == "ab-test_01" for c in cmps["comparisons"])

    cr = inspect_creative_mcp("ad_13")
    assert cr["ad_id"] == "ad_13"
    assert cr["media_abs_path"].endswith("scheduled-pickup-1094349916323568.mp4")

    bad_check = verify_draft_plan_mcp(
        "case_01",
        json.dumps(
            {
                "case_id": "case_01",
                "allocations": [],
                "unallocated_budget_usd": 999,
                "decision_metrics": [],
                "creative_recommendations": [],
                "comparisons": [],
                "evidence_refs": [{"source_id": "case_01", "detail": "test"}],
                "rationale": "test",
            }
        ),
    )
    assert bad_check["valid"] is False
    assert any("budget" in e.lower() for e in bad_check["errors"])

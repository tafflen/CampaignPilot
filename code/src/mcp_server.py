"""MCP server exposing the 5 campaign tools and trace persistence for Antigravity/MCP clients."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Optional

from mcp.server.mcpserver import MCPServer

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from src.config import get_settings
from src.data_loader import DatasetLoader
from src.schemas import CampaignPlanOutput
from src.tools.brief_tool import get_client_brief
from src.tools.comparison_tool import query_comparisons
from src.tools.creative_tool import inspect_creative
from src.tools.performance_tool import query_performance
from src.tools.validator_tool import verify_draft_plan

mcp = MCPServer("orchestrate-campaign-mcp")
_SETTINGS = get_settings()
_LOADER = DatasetLoader(_SETTINGS.dataset_dir)


@mcp.tool()
def get_client_brief_mcp(case_id: str) -> dict[str, Any]:
    """Retrieve the client request, campaign brief, eligible/ineligible scopes, ad limits (<= as_of), and ads."""
    return get_client_brief(_LOADER, case_id)


@mcp.tool()
def query_performance_mcp(case_id: str, include_peer: bool = False) -> dict[str, Any]:
    """Query deliveries, outcomes, secondary metrics, video segments, and ranked scope summaries <= as_of."""
    return query_performance(_LOADER, case_id, include_peer=include_peer)


@mcp.tool()
def query_comparisons_mcp(case_id: str) -> dict[str, Any]:
    """Fetch completed A/B comparisons strictly <= as_of with arm-level performance."""
    return query_comparisons(_LOADER, case_id)


@mcp.tool()
def inspect_creative_mcp(ad_id: str, focus_question: Optional[str] = None) -> dict[str, Any]:
    """Inspect ad copy, CTA, cached VLM analysis, and absolute media file path for multimodal inspection."""
    res = inspect_creative(_LOADER, _SETTINGS, ad_id=ad_id, focus_question=focus_question)
    rel = res.get("media_path") or ""
    res["media_abs_path"] = str((_LOADER.dataset_dir / rel).resolve()) if rel else ""
    return res


@mcp.tool()
def verify_draft_plan_mcp(case_id: str, plan_json: str) -> dict[str, Any]:
    """Deterministically verify a draft CampaignPlanOutput JSON against budget, caps, secondary limit, and as_of citations."""
    plan = CampaignPlanOutput.model_validate_json(plan_json)
    return verify_draft_plan(_LOADER, case_id, plan)


@mcp.tool()
def save_verified_plan_mcp(
    case_id: str,
    plan_json: str,
    model_label: str = "antigravity:mcp-agent",
    tool_calls_json: str = "[]",
) -> dict[str, Any]:
    """Verify a CampaignPlanOutput JSON and persist the scored trace to code/traces/<case_id>.json."""
    plan = CampaignPlanOutput.model_validate_json(plan_json)
    ver = verify_draft_plan(_LOADER, case_id, plan)
    if not ver["valid"]:
        return {"saved": False, "verification": ver}

    req = _LOADER.get_request(case_id)
    trace = {
        "case_id": case_id,
        "campaign_id": req["campaign_id"],
        "as_of": req["as_of"],
        "model": model_label,
        "latency_seconds": 0.0,
        "tool_calls": json.loads(tool_calls_json),
        "verification": ver,
        "usage": {
            "llm_model": model_label,
            "llm_requests": 1,
            "llm_input_tokens": 0,
            "llm_cache_read_tokens": 0,
            "llm_cache_write_tokens": 0,
            "llm_output_tokens": 0,
            "llm_cost_usd": 0.0,
            "vlm_calls": 0,
            "vlm_input_tokens": 0,
            "vlm_output_tokens": 0,
            "vlm_cost_usd": 0.0,
            "total_cost_usd": 0.0,
        },
        "output": plan.to_csv_row(),
        "raw_output": plan.model_dump(),
    }
    trace_path = _SETTINGS.traces_dir / f"{case_id}.json"
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = trace_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(trace, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(trace_path)
    return {"saved": True, "trace_path": str(trace_path), "verification": ver}


if __name__ == "__main__":
    mcp.run()

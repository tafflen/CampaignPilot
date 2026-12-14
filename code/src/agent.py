"""Pydantic AI campaign planning agent with tool-call tracing and self-verification."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from pydantic import BaseModel, Field
from pydantic_ai import Agent, ModelRetry, RunContext
from pydantic_ai.capabilities import Caching
from pydantic_ai.models.test import TestModel
from pydantic_ai.settings import ModelSettings

from src.config import Settings, estimate_cost_usd, pydantic_ai_model_id
from src.data_loader import DatasetLoader
from src.prompts import AGENT_SYSTEM_PROMPT
from src.schemas import AllocationItem, CampaignPlanOutput, EvidenceRefItem
from src.tools.brief_tool import get_client_brief
from src.tools.comparison_tool import query_comparisons
from src.tools.creative_tool import inspect_creative
from src.tools.performance_tool import query_performance
from src.tools.validator_tool import verify_draft_plan


class DraftCheckInput(BaseModel):
    """Lightweight allocation and citation check before emitting full CampaignPlanOutput."""

    allocations: list[AllocationItem] = Field(default_factory=list)
    unallocated_budget_usd: float = Field(..., ge=0)
    evidence_source_ids: list[str] = Field(default_factory=list)
    analyzed_comparison_ids: list[str] = Field(default_factory=list)


@dataclass
class AgentDeps:
    loader: DatasetLoader
    settings: Settings
    case_id: str
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    vlm_usage: list[dict[str, Any]] = field(default_factory=list)
    is_test_model: bool = False


def build_campaign_agent(
    settings: Settings,
    model_override: Any = None,
) -> Agent[AgentDeps, CampaignPlanOutput]:
    """Construct the Pydantic AI campaign planning agent."""
    model = model_override or pydantic_ai_model_id(settings.provider, settings.agent_model)
    if model_override is not None:
        model_settings = None
        capabilities: list[Any] = []
    elif settings.provider == "anthropic":
        model_settings = ModelSettings(timeout=settings.timeout_seconds)
        capabilities = [Caching()]
    else:
        model_settings = ModelSettings(temperature=settings.temperature, timeout=settings.timeout_seconds)
        capabilities = [Caching()]

    agent: Agent[AgentDeps, CampaignPlanOutput] = Agent(
        model,
        deps_type=AgentDeps,
        output_type=CampaignPlanOutput,
        instructions=AGENT_SYSTEM_PROMPT,
        model_settings=model_settings,
        capabilities=capabilities,
        retries=3,
    )

    @agent.tool
    def get_client_brief_tool(ctx: RunContext[AgentDeps]) -> dict[str, Any]:
        """Get the client request, campaign brief, eligible/ineligible scopes, ad limits (<= as_of), and ads."""
        res = get_client_brief(ctx.deps.loader, ctx.deps.case_id)
        ctx.deps.tool_calls.append(
            {
                "tool": "get_client_brief_tool",
                "args": {"case_id": ctx.deps.case_id},
                "summary": {
                    "campaign_id": res["request"]["campaign_id"],
                    "as_of": res["request"]["as_of"],
                    "scopes": len(res["scopes"]),
                    "ad_limits": len(res["ad_limits"]),
                    "ads": len(res["ads"]),
                },
            }
        )
        return res

    @agent.tool
    def query_performance_tool(
        ctx: RunContext[AgentDeps], include_peer: bool = False
    ) -> dict[str, Any]:
        """Query deliveries, outcomes, secondary metrics, and video segment metrics strictly <= as_of."""
        res = query_performance(ctx.deps.loader, ctx.deps.case_id, include_peer=include_peer)
        ctx.deps.tool_calls.append(
            {
                "tool": "query_performance_tool",
                "args": {"case_id": ctx.deps.case_id, "include_peer": include_peer},
                "summary": {
                    "deliveries": len(res["deliveries"]),
                    "peer_deliveries": len(res.get("peer_deliveries", [])),
                },
            }
        )
        return res

    @agent.tool
    def query_comparisons_tool(ctx: RunContext[AgentDeps]) -> dict[str, Any]:
        """Fetch completed A/B comparisons strictly <= as_of with arm-level performance."""
        res = query_comparisons(ctx.deps.loader, ctx.deps.case_id)
        ctx.deps.tool_calls.append(
            {
                "tool": "query_comparisons_tool",
                "args": {"case_id": ctx.deps.case_id},
                "summary": {"comparisons": len(res["comparisons"])},
            }
        )
        return res

    @agent.tool
    def inspect_creative_tool(
        ctx: RunContext[AgentDeps],
        ad_id: str,
        focus_question: Optional[str] = None,
    ) -> dict[str, Any]:
        """Inspect ad copy, CTA, and cached VLM visual/video timestamp breakdown for an ad_id."""
        res = inspect_creative(
            ctx.deps.loader,
            ctx.deps.settings,
            ad_id=ad_id,
            focus_question=focus_question,
        )
        vlm_u = res.get("vlm_usage", {})
        if vlm_u.get("input_tokens", 0) or vlm_u.get("output_tokens", 0):
            ctx.deps.vlm_usage.append({"ad_id": ad_id, **vlm_u})
        ctx.deps.tool_calls.append(
            {
                "tool": "inspect_creative_tool",
                "args": {"ad_id": ad_id, "focus_question": focus_question},
                "summary": {
                    "media_path": res.get("media_path"),
                    "cache_hit": res.get("cache_hit"),
                },
            }
        )
        return res

    @agent.tool
    def verify_draft_plan_tool(
        ctx: RunContext[AgentDeps], draft_check: DraftCheckInput
    ) -> dict[str, Any]:
        """Verify budget sum, scope eligibility/caps, ad_limits, secondary limits, and source_id citations."""
        synthetic = CampaignPlanOutput(
            case_id=ctx.deps.case_id,
            allocations=draft_check.allocations,
            unallocated_budget_usd=draft_check.unallocated_budget_usd,
            evidence_refs=[
                EvidenceRefItem(source_id=sid, detail="check")
                for sid in draft_check.evidence_source_ids
            ],
            rationale="draft check",
        )
        res = verify_draft_plan(ctx.deps.loader, ctx.deps.case_id, synthetic)
        valid_ids = ctx.deps.loader.get_valid_source_ids_as_of(
            ctx.deps.case_id, ctx.deps.loader.get_request(ctx.deps.case_id)["as_of"]
        )
        for cid in draft_check.analyzed_comparison_ids:
            if cid not in valid_ids:
                res["valid"] = False
                res["errors"].append(f"Analyzed comparison '{cid}' not found <= as_of.")
        ctx.deps.tool_calls.append(
            {
                "tool": "verify_draft_plan_tool",
                "args": {"case_id": ctx.deps.case_id},
                "result": res,
            }
        )
        return res

    @agent.output_validator
    def validate_final_plan(
        ctx: RunContext[AgentDeps], output: CampaignPlanOutput
    ) -> CampaignPlanOutput:
        if ctx.deps.is_test_model or isinstance(ctx.model, TestModel):
            return output
        res = verify_draft_plan(ctx.deps.loader, ctx.deps.case_id, output)
        if not res["valid"]:
            raise ModelRetry(
                "Final output failed deterministic verification. Fix all errors and re-submit:\n- "
                + "\n- ".join(res["errors"])
            )
        return output

    return agent


async def run_single_case(
    agent: Agent[AgentDeps, CampaignPlanOutput],
    deps: AgentDeps,
    trace_path: Optional[Path] = None,
) -> dict[str, Any]:
    """Run the campaign agent on one case_id and save its full JSON trace."""
    req = deps.loader.get_request(deps.case_id)
    user_prompt = (
        f"Analyze marketing request `{req['case_id']}` for `{req['campaign_id']}`.\n"
        f"Decision cutoff (`as_of`): {req['as_of']} | Decision deadline: {req['decision_deadline']}\n"
        f"Budget: ${req['budget_usd']} | Objective: {req['objective']} | Success event: {req['success_event']}\n"
        f"Secondary constraint: {req['secondary_metric']} {req['secondary_operator']} {req['secondary_limit_pct']}%\n"
        f"Question: {req['question']}\n\n"
        "Use your tools to gather evidence <= as_of, verify allocations & citations with `verify_draft_plan_tool`, "
        "and return the final `CampaignPlanOutput`."
    )

    t0 = time.perf_counter()
    if isinstance(agent.model, TestModel):
        deps.is_test_model = True
    result = await agent.run(user_prompt, deps=deps)
    elapsed_sec = round(time.perf_counter() - t0, 3)

    usage = result.usage
    in_tokens = int(getattr(usage, "input_tokens", 0) or 0)
    out_tokens = int(getattr(usage, "output_tokens", 0) or 0)
    cache_read = int(getattr(usage, "cache_read_tokens", 0) or 0)
    cache_write = int(getattr(usage, "cache_write_tokens", 0) or 0)
    requests_count = int(getattr(usage, "requests", 0) or 0)

    model_label = f"{deps.settings.provider}:{deps.settings.agent_model}"
    llm_cost = estimate_cost_usd(
        deps.settings.agent_model,
        in_tokens,
        out_tokens,
        cache_read_tokens=cache_read,
        cache_write_tokens=cache_write,
    )
    vlm_in = sum(v.get("input_tokens", 0) for v in deps.vlm_usage)
    vlm_out = sum(v.get("output_tokens", 0) for v in deps.vlm_usage)
    vlm_cost = sum(v.get("cost_usd", 0.0) for v in deps.vlm_usage)

    verification = verify_draft_plan(deps.loader, deps.case_id, result.output)

    trace = {
        "case_id": deps.case_id,
        "campaign_id": req["campaign_id"],
        "as_of": req["as_of"],
        "model": model_label,
        "latency_seconds": elapsed_sec,
        "tool_calls": deps.tool_calls,
        "verification": verification,
        "usage": {
            "llm_model": deps.settings.agent_model,
            "llm_requests": requests_count,
            "llm_input_tokens": in_tokens,
            "llm_cache_read_tokens": cache_read,
            "llm_cache_write_tokens": cache_write,
            "llm_output_tokens": out_tokens,
            "llm_cost_usd": round(llm_cost, 6),
            "vlm_calls": len(deps.vlm_usage),
            "vlm_input_tokens": vlm_in,
            "vlm_output_tokens": vlm_out,
            "vlm_cost_usd": round(vlm_cost, 6),
            "total_cost_usd": round(llm_cost + vlm_cost, 6),
        },
        "output": result.output.to_csv_row(),
        "raw_output": result.output.model_dump(),
    }

    if trace_path is not None:
        trace_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = trace_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(trace, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(trace_path)

    return {"plan": result.output, "trace": trace}

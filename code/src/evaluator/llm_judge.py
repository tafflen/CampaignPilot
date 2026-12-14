"""Layer 2 LLM-as-judge evaluator for trace reasoning, comparisons, and creative grounding."""

from __future__ import annotations

import json
from typing import Any, Literal
from pydantic import BaseModel, Field
from pydantic_ai import Agent
from pydantic_ai.capabilities import Caching
from pydantic_ai.settings import ModelSettings

from src.config import Settings, estimate_cost_usd, pydantic_ai_model_id
from src.data_loader import DatasetLoader


class JudgeVerdict(BaseModel):
    evidence_score: int = Field(..., ge=1, le=5)
    reasoning_score: int = Field(..., ge=1, le=5)
    decision_score: int = Field(..., ge=1, le=5)
    overall_verdict: Literal["PASS", "WARN", "FAIL"]
    summary_reason: str
    failure_modes: list[str] = Field(default_factory=list)


JUDGE_INSTRUCTIONS = """You are an independent QA auditor reviewing a marketing campaign planning agent's trace.
Score the agent strictly on three 1-5 dimensions and assign an overall verdict (PASS, WARN, or FAIL):
1. evidence_score (1-5): Did the agent retrieve the brief, scopes, deliveries, comparisons, and creative details <= as_of without future leakage or hallucinated citations?
2. reasoning_score (1-5): Are primary/secondary metrics, pending states, net_value/unit terms, A/B comparison findings or proposed test designs (varied, held_fixed, decision_rule, cost/deadline feasibility), and creative references (timestamp/visual/copy) accurate and logically sound?
3. decision_score (1-5): Do the funded allocations, unallocated budget, limit protection, and rationale directly answer the client's question and optimize their objective?

Assign PASS if deterministic checks passed and all 3 scores >= 4; WARN if minor omissions exist (scores >= 3); FAIL if deterministic checks failed or there is a material reasoning/decision error. Keep summary_reason concise (1-2 sentences)."""


def build_judge_agent(settings: Settings, model_override: Any = None) -> Agent[None, JudgeVerdict]:
    model = model_override or pydantic_ai_model_id(settings.provider, settings.eval_model)
    if model_override is not None:
        model_settings = None
        capabilities: list[Any] = []
    elif settings.provider == "anthropic":
        model_settings = ModelSettings(timeout=settings.timeout_seconds)
        capabilities = [Caching()]
    else:
        model_settings = ModelSettings(temperature=0.0, timeout=settings.timeout_seconds)
        capabilities = [Caching()]
    return Agent(
        model,
        output_type=JudgeVerdict,
        instructions=JUDGE_INSTRUCTIONS,
        model_settings=model_settings,
        capabilities=capabilities,
        retries=2,
    )


async def judge_case_trace(
    judge_agent: Agent[None, JudgeVerdict],
    settings: Settings,
    loader: DatasetLoader,
    trace: dict[str, Any],
    det_result: dict[str, Any],
) -> dict[str, Any]:
    """Run LLM judge on one case trace and return verdict + token usage."""
    case_id = trace["case_id"]
    req = loader.get_request(case_id)
    brief_file, brief_md = loader.get_brief(req["campaign_id"])

    payload = {
        "case_id": case_id,
        "as_of": req["as_of"],
        "decision_deadline": req["decision_deadline"],
        "budget_usd": req["budget_usd"],
        "objective": req["objective"],
        "secondary_constraint": f"{req['secondary_metric']} {req['secondary_operator']} {req['secondary_limit_pct']}%",
        "question": req["question"],
        "brief_excerpt": brief_md[:600],
        "deterministic_audit": det_result,
        "tool_calls": trace.get("tool_calls", []),
        "agent_plan": trace.get("raw_output", {}),
    }

    res = await judge_agent.run(
        "Audit this campaign agent trace and return your JudgeVerdict:\n"
        + json.dumps(payload, ensure_ascii=False)
    )
    usage = res.usage
    in_tok = int(getattr(usage, "input_tokens", 0) or 0)
    out_tok = int(getattr(usage, "output_tokens", 0) or 0)
    cache_read = int(getattr(usage, "cache_read_tokens", 0) or 0)
    cache_write = int(getattr(usage, "cache_write_tokens", 0) or 0)
    cost = estimate_cost_usd(
        settings.eval_model,
        in_tok,
        out_tok,
        cache_read_tokens=cache_read,
        cache_write_tokens=cache_write,
    )

    return {
        "case_id": case_id,
        "verdict": res.output.model_dump(),
        "eval_usage": {
            "model": settings.eval_model,
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "cost_usd": round(cost, 6),
        },
    }

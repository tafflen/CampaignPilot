"""Configuration and model pricing settings for the campaign agent and evaluator."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv

CODE_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = CODE_DIR.parent
DATASET_DIR = REPO_ROOT / "dataset"
CACHE_DIR = CODE_DIR / "cache"
TRACES_DIR = CODE_DIR / "traces"
EVALUATION_DIR = CODE_DIR / "evaluation"

# Load code/.env if present without overriding existing process env vars
load_dotenv(CODE_DIR / ".env", override=False)

# Support CLAUDE_API_KEY alias for Anthropic SDK / Pydantic AI
if not os.environ.get("ANTHROPIC_API_KEY") and os.environ.get("CLAUDE_API_KEY"):
    os.environ["ANTHROPIC_API_KEY"] = os.environ["CLAUDE_API_KEY"]

# Support GOOGLE_API_KEY alias for Gemini SDK / Pydantic AI
if not os.environ.get("GEMINI_API_KEY") and os.environ.get("GOOGLE_API_KEY"):
    os.environ["GEMINI_API_KEY"] = os.environ["GOOGLE_API_KEY"]
if not os.environ.get("GOOGLE_API_KEY") and os.environ.get("GEMINI_API_KEY"):
    os.environ["GOOGLE_API_KEY"] = os.environ["GEMINI_API_KEY"]


# Approximate USD per 1M tokens for usage_report.md cost estimation
MODEL_PRICING_USD_PER_1M: dict[str, tuple[float, float]] = {
    "gemini-2.5-flash": (0.15, 0.60),
    "gemini-2.5-pro": (1.25, 10.00),
    "claude-sonnet-4-5-20250929": (3.00, 15.00),
    "claude-3-5-sonnet-latest": (3.00, 15.00),
    "claude-3-5-haiku-latest": (0.80, 4.00),
    "claude-haiku-4-5-20251001": (1.00, 5.00),
}


@dataclass(frozen=True)
class Settings:
    provider: str
    agent_model: str
    vlm_model: str
    eval_model: str
    max_concurrency: int
    timeout_seconds: float
    temperature: float
    dataset_dir: Path = DATASET_DIR
    cache_dir: Path = CACHE_DIR
    traces_dir: Path = TRACES_DIR
    evaluation_dir: Path = EVALUATION_DIR
    output_csv_path: Path = REPO_ROOT / "output.csv"


def get_settings() -> Settings:
    provider = os.environ.get("LLM_PROVIDER", "").strip().lower()
    if not provider:
        if os.environ.get("GEMINI_API_KEY"):
            provider = "gemini"
        elif os.environ.get("ANTHROPIC_API_KEY"):
            provider = "anthropic"
        else:
            provider = "gemini"

    if provider == "anthropic":
        default_agent = "claude-haiku-4-5-20251001"
        default_vlm = "claude-haiku-4-5-20251001"
        default_eval = "claude-haiku-4-5-20251001"
    else:
        default_agent = "gemini-2.5-flash"
        default_vlm = "gemini-2.5-flash"
        default_eval = "gemini-2.5-flash"

    return Settings(
        provider=provider,
        agent_model=os.environ.get("AGENT_MODEL", default_agent),
        vlm_model=os.environ.get("VLM_MODEL", default_vlm),
        eval_model=os.environ.get("EVAL_MODEL", default_eval),
        max_concurrency=int(os.environ.get("MAX_CONCURRENCY", "8")),
        timeout_seconds=float(os.environ.get("REQUEST_TIMEOUT_SECONDS", "90")),
        temperature=float(os.environ.get("TEMPERATURE", "0.0")),
    )


def pydantic_ai_model_id(provider: str, model_name: str) -> str:
    if ":" in model_name:
        return model_name
    if provider == "gemini":
        return f"google:{model_name}"
    if provider == "anthropic":
        return f"anthropic:{model_name}"
    return f"{provider}:{model_name}"


def estimate_cost_usd(
    model_name: str,
    input_tokens: int,
    output_tokens: int,
    cache_read_tokens: int = 0,
    cache_write_tokens: int = 0,
) -> float:
    clean = model_name.split(":", 1)[-1]
    in_rate, out_rate = MODEL_PRICING_USD_PER_1M.get(clean, (0.30, 1.20))
    uncached_in = max(0, input_tokens - cache_read_tokens - cache_write_tokens)
    return (
        uncached_in * in_rate
        + cache_read_tokens * (in_rate * 0.10)
        + cache_write_tokens * (in_rate * 1.25)
        + output_tokens * out_rate
    ) / 1_000_000.0

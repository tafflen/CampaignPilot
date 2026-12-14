# Are the Campaigns Working? — Campaign Budget & Creative Strategy Agent

Production-grade AI agent and whole-agent evaluator built for **HackerRank Orchestrate (December 2026)**.

## 1. Architecture Overview

The system combines a tool-using **Pydantic AI** reasoning agent, a cached multimodal VLM creative inspector, deterministic constraint verification, and a two-layer whole-agent evaluator:

```text
dataset/ (read-only)
  ├── marketing_requests.csv / sample_marketing_requests.csv
  ├── campaign_briefs/*.md
  ├── *.sqlite (8 read-only SQLite databases)
  └── media/* (.jpg, .mp4)
         │
         ▼
code/src/data_loader.py          (Strict <= as_of temporal filtering & latest-report resolution)
         │
         ▼
code/src/tools/
  ├── brief_tool.py              (Request, campaign brief, scopes, ad_limits <= as_of, ad catalog)
  ├── performance_tool.py        (Deliveries, outcomes, secondary rates, video segments, scope_summaries_ranked)
  ├── comparison_tool.py         (Completed A/B tests <= as_of with arm-level metrics)
  ├── creative_tool.py           (Ad copy/CTA + OpenCV timestamped keyframes + disk-cached VLM analysis)
  └── validator_tool.py          (Deterministic verifier: budget sum, eligibility, caps, secondary limits, citations)
         │
         ▼
code/src/agent.py + runner.py    (Async Pydantic AI agent, prompt caching, output_validator retries, trace checkpoints)
code/src/mcp_server.py           (MCPServer exposing all 5 tools + trace persistence for Antigravity/MCP clients)
         │
         ├──▶ code/traces/<case_id>.json
         └──▶ ../output.csv      (UTF-8, LF, compact single-line JSON)
         │
         ▼
code/src/evaluator/
  ├── deterministic_checks.py    (Layer 1: CSV integrity, tool usage, caps, secondary limits, as_of citation checks)
  ├── llm_judge.py               (Layer 2: LLM-as-judge on evidence, reasoning, comparisons, creative grounding)
  └── run_eval.py                (Generates evaluation/evaluation.md + evaluation/usage_report.md)
```

## 2. Environment Setup

Run from the repository root (`hackerrank-orchestrate-december26/`):

```bash
python -m venv code/.venv
```

Activate the virtual environment and install dependencies:

- **Windows (PowerShell):**
  ```powershell
  .\code\.venv\Scripts\Activate.ps1
  pip install -r code\requirements.txt
  ```
- **macOS / Linux:**
  ```bash
  source code/.venv/bin/activate
  pip install -r code/requirements.txt
  ```

Configure API credentials (never commit `code/.env` or include it in `code.zip`):

```bash
cp code/.env.example code/.env
```

Set either `ANTHROPIC_API_KEY` / `CLAUDE_API_KEY` (`LLM_PROVIDER=anthropic`) or `GEMINI_API_KEY` (`LLM_PROVIDER=gemini`) in `code/.env`.

## 3. Reproducing `output.csv` and Evaluation Reports

Run from the repository root (or inside `code/`):

1. **Run unit tests (12 tests covering schemas, CSV formatting, temporal cutoffs, all 37 worked sample validations, keyframe extraction, and evaluator checks):**
   ```bash
   cd code && pytest -v
   ```
2. **Generate `output.csv` across all 500 scored requests (with per-case checkpointing in `code/traces/`):**
   ```bash
   python code/main.py
   ```
   *(Optional flags: `--sample` runs the 37 validation cases; `--case-id case_01` runs a single case; `--force` ignores cached traces.)*
3. **Run the whole-agent evaluator across all 500 scored traces:**
   ```bash
   python code/evaluation/main.py
   ```
   This audits `output.csv` and every trace in `code/traces/`, generating:
   - `code/evaluation/evaluation.md` (aggregate pass rates + one verdict per scored `case_id`)
   - `code/evaluation/usage_report.md` (model calls, input/output/cached tokens, VLM cache hit rate, latency, and estimated USD cost)

4. **Run the MCP Server (Optional Interactive / Antigravity Integration):**
   ```bash
   python code/src/mcp_server.py
   ```
   Exposes `get_client_brief_mcp`, `query_performance_mcp`, `query_comparisons_mcp`, `inspect_creative_mcp`, `verify_draft_plan_mcp`, and `save_verified_plan_mcp` over stdio MCP (`mcp.server.mcpserver.MCPServer`).

## 4. How the Agent Uses A/B Comparisons & Proposes Tests

- **Analyzed Comparisons (`status: "analyzed"`):** `query_comparisons_tool` retrieves completed `ab_tests.sqlite` entries with `reported_on <= as_of`, joining each `arm_id` to its `delivery_report`, `outcome_reports`, and `secondary_reports` at `as_of`. The agent reports exact `comparison_id`, `arm_id`s, `varied`, `held_fixed`, primary and secondary results, secondary limit compliance, and whether confounding changes (e.g., changing both flavor and cup count) prevent isolating a single element.
- **Proposed Tests (`status: "proposed"`, `comparison_id: null`):** When evidence is pending, confounded, or the request asks what to test next, the agent designs a controlled follow-up test specifying `arms`, `varied`, `held_fixed`, and a concrete `decision_rule` tied to the primary metric and secondary limit. When test prices are specified, it computes `estimated_cost_usd`, `available_for_test_usd`, and `fits_budget`; when a test-result deadline is specified, it evaluates `fits_deadline` against delivery and reporting window duration.

## 5. How the Evaluator Audits Decisions

1. **Layer 1 — Deterministic Audits (`deterministic_checks.py`):**
   - Verifies `output.csv` UTF-8 encoding, LF line endings, exact 8-column header, 500-row 1-to-1 `case_id` coverage, and compact single-line JSON arrays.
   - Verifies every trace called the required retrieval and verification tools (`get_client_brief_tool`, `query_performance_tool`, `query_comparisons_tool`, `verify_draft_plan_tool`).
   - Re-runs `verify_draft_plan` on every trace and CSV row: exact budget reconciliation, scope eligibility (`eligible=1`), `scope.max_spend_usd` and `ad_limits.max_spend_usd` (`<= as_of`) compliance, campaign vs. peer ad protection, confirmed secondary limit compliance on all funded placements, and zero post-`as_of` or hallucinated `source_id` citations.
2. **Layer 2 — LLM-as-Judge (`llm_judge.py`):**
   - Evaluates each trace against the original request and campaign brief on 1–5 scales for **Evidence**, **Reasoning** (metrics, pending states, comparisons, test design, creative grounding), and **Decision**, producing a `PASS` / `WARN` / `FAIL` verdict and structured failure modes.

## 6. Nondeterminism & Reproducibility Controls

- **Model Sampling & Provider Behavior:** LLM and VLM generations have inherent nondeterminism across runs (and Anthropic API version `2026-10-21` omits custom `temperature` parameters).
- **Mixed-Provider Execution Note:** In the submitted 500-case run, cases 1–195 were solved via `anthropic:claude-haiku-4-5-20251001` (with metered tokens/costs) and the remaining 305 cases + 15 uncached image inspections + 500 LLM-judge verdicts were executed via Antigravity `run_workflow` (`flash` / `flash_lite`) using the same retrieved dossiers and deterministic `verify_draft_plan` verification. All 500 scored rows pass `audit_output_csv` (`500/500` deterministic pass; `500/500` judge `PASS`, mean scores `5.00 / 5.00 / 4.99`).
- **Reproducibility Controls:**
  - All data retrieval, `as_of` cutoffs, metric math, ranking (`scope_summaries_ranked`), and constraint checks (`verify_draft_plan`) are 100% deterministic.
  - Multimodal VLM inspections are persisted in `code/cache/creative_cache.json` keyed by `<media_path>:<sha256_16>`, ensuring consistent visual/timestamp descriptions across repeated ad references.
  - Per-case execution traces (`code/traces/<case_id>.json`) and evaluator judge outputs (`code/cache/eval_scored_cache/`) are checkpointed so runs are resumable and auditable.

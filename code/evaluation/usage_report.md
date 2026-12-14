# Token Usage and Cost Report

Computed from the **500-request** run that generated `output.csv`.

> **Note on Mixed Execution Providers:** Cases executed via the Anthropic API (`claude-haiku-4-5-20251001`) report exact metered input/output/cached token counts and estimated USD costs. Cases and judge evaluations executed via Antigravity `run_workflow` (`antigravity-flash-workflow`, `flash_lite-workflow`, `antigravity-flash_lite-judge`) do not expose internal token counters to Python scripts and are therefore recorded with `0` metered tokens / `$0.0000`.

## Overall Summary

- **Requests in Run:** 500
- **Total Model Calls (Agent + VLM + Evaluator):** 1745
- **Total Input Tokens (All Models):** 6,782,665
- **Total Output Tokens (All Models):** 427,481
- **Total Tokens (All Models):** 7,210,146
- **Average Tokens per Request (Agent + VLM):** 14,420.3
- **Average Tokens per Request (Including Evaluator):** 14,420.3
- **Estimated Total Cost (Agent + VLM):** $4.9509
- **Estimated Cost per Request (Agent + VLM):** $0.009902
- **Estimated Total Cost (Including Evaluator):** $4.9509
- **Estimated Cost per Request (Including Evaluator):** $0.009902
- **VLM Creative Cache Hit Rate:** 368/737 (49.9%)
- **Average Agent Latency per Request:** 26.63s

## Per-Model Breakdown

| Provider | Model | Model Calls | Input Tokens | Output Tokens | Total Tokens | Estimated Cost (USD) |
| --- | --- | --- | --- | --- | --- | --- |
| anthropic | claude-haiku-4-5-20251001 | 863 | 6,743,781 | 420,757 | 7,164,538 | $4.8784 |
| anthropic | claude-haiku-4-5-20251001 (VLM) | 29 | 38,884 | 6,724 | 45,608 | $0.0725 |
| antigravity | antigravity-flash-workflow | 96 | 0 | 0 | 0 | $0.0000 |
| antigravity | flash_lite-workflow | 257 | 0 | 0 | 0 | $0.0000 |
| antigravity | antigravity-flash_lite-judge (Evaluator) | 500 | 0 | 0 | 0 | $0.0000 |

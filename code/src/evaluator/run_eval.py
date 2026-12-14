"""Whole-agent evaluator runner producing evaluation/evaluation.md and evaluation/usage_report.md."""

from __future__ import annotations

import argparse
import asyncio
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from src.config import Settings, get_settings
from src.data_loader import DatasetLoader
from src.evaluator.deterministic_checks import audit_output_csv, audit_trace
from src.evaluator.llm_judge import build_judge_agent, judge_case_trace


async def _judge_with_backoff(
    judge_agent: Any,
    settings: Settings,
    loader: DatasetLoader,
    trace: dict[str, Any],
    det_res: dict[str, Any],
    eval_cache_path: Path,
    force: bool = False,
    max_attempts: int = 5,
) -> dict[str, Any]:
    if not force and eval_cache_path.exists():
        try:
            return json.loads(eval_cache_path.read_text(encoding="utf-8"))
        except Exception:
            pass

    for attempt in range(1, max_attempts + 1):
        try:
            res = await judge_case_trace(judge_agent, settings, loader, trace, det_res)
            eval_cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = eval_cache_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
            tmp.replace(eval_cache_path)
            return res
        except Exception as exc:
            if attempt == max_attempts:
                return {
                    "case_id": trace["case_id"],
                    "verdict": {
                        "evidence_score": 0,
                        "reasoning_score": 0,
                        "decision_score": 0,
                        "overall_verdict": "FAIL" if not det_res["passed"] else "WARN",
                        "summary_reason": f"LLM judge error after retries: {exc}",
                        "failure_modes": ["judge_error"],
                    },
                    "eval_usage": {
                        "model": settings.eval_model,
                        "input_tokens": 0,
                        "output_tokens": 0,
                        "cost_usd": 0.0,
                    },
                }
            delay = min(40.0, (2 ** attempt) + random.uniform(0.2, 1.0))
            await asyncio.sleep(delay)
    raise AssertionError("unreachable")


def _write_evaluation_md(
    out_path: Path,
    csv_audit: dict[str, Any],
    records: list[dict[str, Any]],
) -> None:
    total = len(records)
    det_pass = sum(1 for r in records if r["det"]["passed"])
    verdict_counts = Counter(r["judge"]["verdict"]["overall_verdict"] for r in records)
    ev_avg = sum(r["judge"]["verdict"]["evidence_score"] for r in records) / max(1, total)
    re_avg = sum(r["judge"]["verdict"]["reasoning_score"] for r in records) / max(1, total)
    de_avg = sum(r["judge"]["verdict"]["decision_score"] for r in records) / max(1, total)

    failure_counter: Counter[str] = Counter()
    for r in records:
        for fm in r["judge"]["verdict"].get("failure_modes", []):
            failure_counter[fm] += 1

    lines = [
        "# Whole-Agent Evaluation Report",
        "",
        "## Aggregate Summary",
        "",
        f"- **Total Scored Cases Evaluated:** {total}",
        f"- **Output CSV Integrity Audit:** {'PASS' if csv_audit['passed'] else 'FAIL'} ({csv_audit['row_count']} rows)",
        f"- **Deterministic Trace Audit Pass Rate:** {det_pass}/{total} ({det_pass / max(1, total) * 100:.1f}%)",
        f"- **LLM Judge Verdicts:** PASS={verdict_counts['PASS']}, WARN={verdict_counts['WARN']}, FAIL={verdict_counts['FAIL']}",
        f"- **Mean Judge Scores (1-5):** Evidence={ev_avg:.2f}, Reasoning={re_avg:.2f}, Decision={de_avg:.2f}",
        "",
    ]

    if csv_audit["errors"]:
        lines.append("### Output CSV Errors")
        for err in csv_audit["errors"][:25]:
            lines.append(f"- {err}")
        lines.append("")

    if failure_counter:
        lines.append("### Failure Modes Breakdown")
        for fm, cnt in failure_counter.most_common():
            lines.append(f"- `{fm}`: {cnt}")
        lines.append("")

    lines.extend(
        [
            "## Per-Case Verdicts",
            "",
            "| case_id | Deterministic | Judge Verdict | Ev | Re | De | Tools Called | Summary Reason |",
            "| --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    for r in records:
        cid = r["case_id"]
        det_str = "PASS" if r["det"]["passed"] else f"FAIL ({len(r['det']['failures'])})"
        v = r["judge"]["verdict"]
        tools = ", ".join(r["det"]["called_tools"])
        reason = v["summary_reason"].replace("|", "/").replace("\n", " ")
        lines.append(
            f"| {cid} | {det_str} | {v['overall_verdict']} | {v['evidence_score']} | {v['reasoning_score']} | {v['decision_score']} | {tools} | {reason} |"
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_usage_report_md(
    out_path: Path,
    settings: Settings,
    traces: list[dict[str, Any]],
    judge_records: list[dict[str, Any]],
) -> None:
    n = max(1, len(traces))
    by_model: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"provider": "", "calls": 0, "input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0}
    )

    total_lat = 0.0
    vlm_cache_hits = 0
    vlm_total_inspections = 0

    for t in traces:
        total_lat += float(t.get("latency_seconds", 0.0))
        u = t.get("usage", {})
        trace_model_str = t.get("model", "")
        trace_provider = trace_model_str.split(":", 1)[0] if ":" in trace_model_str else settings.provider
        llm_m = u.get("llm_model", settings.agent_model)
        by_model[llm_m]["provider"] = trace_provider
        by_model[llm_m]["calls"] += int(u.get("llm_requests", 0))
        by_model[llm_m]["input_tokens"] += int(u.get("llm_input_tokens", 0))
        by_model[llm_m]["output_tokens"] += int(u.get("llm_output_tokens", 0))
        by_model[llm_m]["cost_usd"] += float(u.get("llm_cost_usd", 0.0))

        if u.get("vlm_calls", 0) > 0:
            vlm_m = f"{llm_m} (VLM)"
            by_model[vlm_m]["provider"] = trace_provider
            by_model[vlm_m]["calls"] += int(u.get("vlm_calls", 0))
            by_model[vlm_m]["input_tokens"] += int(u.get("vlm_input_tokens", 0))
            by_model[vlm_m]["output_tokens"] += int(u.get("vlm_output_tokens", 0))
            by_model[vlm_m]["cost_usd"] += float(u.get("vlm_cost_usd", 0.0))

        for tc in t.get("tool_calls", []):
            if tc.get("tool") == "inspect_creative_tool":
                vlm_total_inspections += 1
                if tc.get("summary", {}).get("cache_hit"):
                    vlm_cache_hits += 1

    for jr in judge_records:
        eu = jr.get("eval_usage", {})
        em = f"{eu.get('model', settings.eval_model)} (Evaluator)"
        ep = eu.get("provider", settings.provider)
        by_model[em]["provider"] = ep
        by_model[em]["calls"] += 1
        by_model[em]["input_tokens"] += int(eu.get("input_tokens", 0))
        by_model[em]["output_tokens"] += int(eu.get("output_tokens", 0))
        by_model[em]["cost_usd"] += float(eu.get("cost_usd", 0.0))

    tot_calls = sum(v["calls"] for v in by_model.values())
    tot_in = sum(v["input_tokens"] for v in by_model.values())
    tot_out = sum(v["output_tokens"] for v in by_model.values())
    tot_tokens = tot_in + tot_out
    tot_cost = sum(v["cost_usd"] for v in by_model.values())

    agent_only_in = sum(int(t.get("usage", {}).get("llm_input_tokens", 0)) + int(t.get("usage", {}).get("vlm_input_tokens", 0)) for t in traces)
    agent_only_out = sum(int(t.get("usage", {}).get("llm_output_tokens", 0)) + int(t.get("usage", {}).get("vlm_output_tokens", 0)) for t in traces)
    agent_only_cost = sum(float(t.get("usage", {}).get("total_cost_usd", 0.0)) for t in traces)

    cache_rate = (vlm_cache_hits / vlm_total_inspections * 100.0) if vlm_total_inspections else 0.0

    lines = [
        "# Token Usage and Cost Report",
        "",
        f"Computed from the **{len(traces)}-request** run that generated `output.csv`.",
        "",
        "> **Note on Mixed Execution Providers:** Cases executed via the Anthropic API (`claude-haiku-4-5-20251001`) report exact metered input/output/cached token counts and estimated USD costs. Cases and judge evaluations executed via Antigravity `run_workflow` (`antigravity-flash-workflow`, `flash_lite-workflow`, `antigravity-flash_lite-judge`) do not expose internal token counters to Python scripts and are therefore recorded with `0` metered tokens / `$0.0000`.",
        "",
        "## Overall Summary",
        "",
        f"- **Requests in Run:** {len(traces)}",
        f"- **Total Model Calls (Agent + VLM + Evaluator):** {tot_calls}",
        f"- **Total Input Tokens (All Models):** {tot_in:,}",
        f"- **Total Output Tokens (All Models):** {tot_out:,}",
        f"- **Total Tokens (All Models):** {tot_tokens:,}",
        f"- **Average Tokens per Request (Agent + VLM):** {(agent_only_in + agent_only_out) / n:,.1f}",
        f"- **Average Tokens per Request (Including Evaluator):** {tot_tokens / n:,.1f}",
        f"- **Estimated Total Cost (Agent + VLM):** ${agent_only_cost:.4f}",
        f"- **Estimated Cost per Request (Agent + VLM):** ${agent_only_cost / n:.6f}",
        f"- **Estimated Total Cost (Including Evaluator):** ${tot_cost:.4f}",
        f"- **Estimated Cost per Request (Including Evaluator):** ${tot_cost / n:.6f}",
        f"- **VLM Creative Cache Hit Rate:** {vlm_cache_hits}/{vlm_total_inspections} ({cache_rate:.1f}%)",
        f"- **Average Agent Latency per Request:** {total_lat / n:.2f}s",
        "",
        "## Per-Model Breakdown",
        "",
        "| Provider | Model | Model Calls | Input Tokens | Output Tokens | Total Tokens | Estimated Cost (USD) |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for model_name, stats in by_model.items():
        tot_m = stats["input_tokens"] + stats["output_tokens"]
        lines.append(
            f"| {stats['provider']} | {model_name} | {stats['calls']:,} | {stats['input_tokens']:,} | {stats['output_tokens']:,} | {tot_m:,} | ${stats['cost_usd']:.4f} |"
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


async def run_evaluation(
    sample: bool = False,
    limit: int | None = None,
    force: bool = False,
) -> None:
    settings = get_settings()
    loader = DatasetLoader(settings.dataset_dir)

    if sample:
        case_ids = [r["case_id"] for r in loader.sample_requests]
        traces_dir = settings.cache_dir / "sample_traces"
        csv_path = settings.evaluation_dir.parent / "validation_output.csv"
        eval_cache_dir = settings.cache_dir / "eval_sample_cache"
        eval_md = settings.evaluation_dir / "sample_evaluation.md"
        usage_md = settings.evaluation_dir / "sample_usage_report.md"
    else:
        case_ids = [r["case_id"] for r in loader.scored_requests]
        traces_dir = settings.traces_dir
        csv_path = settings.output_csv_path
        eval_cache_dir = settings.cache_dir / "eval_scored_cache"
        eval_md = settings.evaluation_dir / "evaluation.md"
        usage_md = settings.evaluation_dir / "usage_report.md"

    if limit is not None:
        case_ids = case_ids[:limit]

    csv_audit = audit_output_csv(loader, csv_path, case_ids)

    traces: list[dict[str, Any]] = []
    det_results: dict[str, dict[str, Any]] = {}
    for cid in case_ids:
        tp = traces_dir / f"{cid}.json"
        if tp.exists():
            trace = json.loads(tp.read_text(encoding="utf-8"))
        else:
            trace = {"case_id": cid, "tool_calls": [], "raw_output": {}, "usage": {}}
        traces.append(trace)
        det_results[cid] = audit_trace(loader, trace)

    judge_agent: Any = None
    sem = asyncio.Semaphore(settings.max_concurrency)
    judge_by_id: dict[str, dict[str, Any]] = {}
    done = 0

    async def worker(t: dict[str, Any]) -> None:
        nonlocal done, judge_agent
        cid = t["case_id"]
        cache_p = eval_cache_dir / f"{cid}.json"
        if not force and cache_p.exists():
            try:
                judge_by_id[cid] = json.loads(cache_p.read_text(encoding="utf-8"))
                done += 1
                return
            except Exception:
                pass
        if judge_agent is None:
            judge_agent = build_judge_agent(settings)
        async with sem:
            jr = await _judge_with_backoff(
                judge_agent=judge_agent,
                settings=settings,
                loader=loader,
                trace=t,
                det_res=det_results[cid],
                eval_cache_path=cache_p,
                force=force,
            )
            judge_by_id[cid] = jr
            done += 1
            if done % 25 == 0 or done == len(traces):
                print(f"Evaluated: {done}/{len(traces)}")

    await asyncio.gather(*(worker(t) for t in traces))

    ordered_records = [
        {"case_id": cid, "det": det_results[cid], "judge": judge_by_id[cid]}
        for cid in case_ids
    ]
    _write_evaluation_md(eval_md, csv_audit, ordered_records)
    _write_usage_report_md(usage_md, settings, traces, [judge_by_id[c] for c in case_ids])
    print(f"Wrote {eval_md} and {usage_md}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run whole-agent evaluator.")
    parser.add_argument("--sample", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    asyncio.run(run_evaluation(sample=args.sample, limit=args.limit, force=args.force))


if __name__ == "__main__":
    main()

"""Layer 1 deterministic audits for agent traces and output.csv."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from src.csv_writer import REQUIRED_COLUMNS
from src.data_loader import DatasetLoader
from src.schemas import CampaignPlanOutput
from src.tools.validator_tool import verify_draft_plan

REQUIRED_TOOLS = {
    "get_client_brief_tool",
    "query_performance_tool",
    "query_comparisons_tool",
    "verify_draft_plan_tool",
}


def audit_trace(loader: DatasetLoader, trace: dict[str, Any]) -> dict[str, Any]:
    """Audit one agent execution trace for tool usage, constraint compliance, and as_of integrity."""
    case_id = trace.get("case_id", "")
    failures: list[str] = []
    warnings: list[str] = []

    called_tools = [tc.get("tool") for tc in trace.get("tool_calls", [])]
    called_set = set(called_tools)

    missing_tools = sorted(REQUIRED_TOOLS - called_set)
    if missing_tools:
        failures.append(f"Missing required tool call(s): {', '.join(missing_tools)}")

    try:
        plan = CampaignPlanOutput.model_validate(trace["raw_output"])
    except Exception as exc:
        return {
            "case_id": case_id,
            "passed": False,
            "failures": [f"Invalid raw_output schema: {exc}"],
            "warnings": warnings,
            "called_tools": called_tools,
        }

    if plan.creative_recommendations and "inspect_creative_tool" not in called_set:
        warnings.append(
            "Creative recommendations produced without calling inspect_creative_tool."
        )

    ver = verify_draft_plan(loader, case_id, plan)
    if not ver["valid"]:
        failures.extend(ver["errors"])
    warnings.extend(ver["warnings"])

    return {
        "case_id": case_id,
        "passed": len(failures) == 0,
        "failures": failures,
        "warnings": warnings,
        "called_tools": called_tools,
    }


def audit_output_csv(
    loader: DatasetLoader,
    csv_path: Path,
    expected_case_ids: list[str],
) -> dict[str, Any]:
    """Audit output.csv encoding, line endings, headers, row coverage, JSON, and constraints."""
    errors: list[str] = []
    if not csv_path.exists():
        return {"passed": False, "row_count": 0, "errors": [f"File not found: {csv_path}"]}

    raw = csv_path.read_bytes()
    if b"\r\n" in raw:
        errors.append("CSV contains CRLF (\\r\\n); expected LF (\\n) line endings.")

    try:
        raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        errors.append(f"CSV is not valid UTF-8: {exc}")

    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != REQUIRED_COLUMNS:
            errors.append(f"Header mismatch: got {reader.fieldnames}, expected {REQUIRED_COLUMNS}")
        rows = list(reader)

    seen_ids = [r["case_id"] for r in rows]
    if len(seen_ids) != len(set(seen_ids)):
        errors.append("Duplicate case_id rows found in output.csv.")

    missing = set(expected_case_ids) - set(seen_ids)
    extra = set(seen_ids) - set(expected_case_ids)
    if missing:
        errors.append(f"Missing {len(missing)} case_ids: {sorted(missing)[:5]}...")
    if extra:
        errors.append(f"Unexpected {len(extra)} case_ids: {sorted(extra)[:5]}...")

    json_cols = [
        "allocations_json",
        "decision_metrics_json",
        "creative_recommendations_json",
        "comparisons_json",
        "evidence_refs_json",
    ]
    for row in rows:
        cid = row["case_id"]
        for col in json_cols:
            cell = row[col]
            if "\n" in cell or "\r" in cell:
                errors.append(f"{cid} {col}: contains newline characters.")
            try:
                parsed = json.loads(cell)
                if not isinstance(parsed, list):
                    errors.append(f"{cid} {col}: must be a JSON array.")
            except json.JSONDecodeError as exc:
                errors.append(f"{cid} {col}: invalid JSON ({exc}).")
        try:
            plan = CampaignPlanOutput.from_csv_row(row)
            ver = verify_draft_plan(loader, cid, plan)
            if not ver["valid"]:
                for e in ver["errors"]:
                    errors.append(f"{cid}: {e}")
        except Exception as exc:
            errors.append(f"{cid}: schema parse error ({exc}).")

    return {
        "passed": len(errors) == 0,
        "row_count": len(rows),
        "errors": errors,
    }

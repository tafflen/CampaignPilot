from pathlib import Path
import json
import pytest

from src.data_loader import DatasetLoader
from src.schemas import CampaignPlanOutput
from src.evaluator.deterministic_checks import audit_trace, audit_output_csv
from src.csv_writer import write_output_csv

REPO_ROOT = Path(__file__).resolve().parents[2]
DATASET_DIR = REPO_ROOT / "dataset"


def test_audit_trace_detects_missing_tools_and_passes_complete_trace():
    loader = DatasetLoader(DATASET_DIR)
    import csv

    with (DATASET_DIR / "sample_output.csv").open("r", encoding="utf-8") as f:
        row = next(r for r in csv.DictReader(f) if r["case_id"] == "case_01")
    plan = CampaignPlanOutput.from_csv_row(row)

    good_trace = {
        "case_id": "case_01",
        "tool_calls": [
            {"tool": "get_client_brief_tool"},
            {"tool": "query_performance_tool"},
            {"tool": "query_comparisons_tool"},
            {"tool": "inspect_creative_tool"},
            {"tool": "verify_draft_plan_tool"},
        ],
        "raw_output": plan.model_dump(),
        "usage": {
            "llm_model": "gemini-2.5-flash",
            "llm_input_tokens": 1000,
            "llm_output_tokens": 300,
            "llm_cost_usd": 0.00033,
            "vlm_calls": 1,
            "vlm_input_tokens": 500,
            "vlm_output_tokens": 100,
            "vlm_cost_usd": 0.000135,
            "total_cost_usd": 0.000465,
        },
    }
    res_good = audit_trace(loader, good_trace)
    assert res_good["passed"] is True, res_good["failures"]

    # Missing required tool calls
    bad_trace = {**good_trace, "tool_calls": [{"tool": "get_client_brief_tool"}]}
    res_bad = audit_trace(loader, bad_trace)
    assert res_bad["passed"] is False
    assert any("missing required tool" in f.lower() for f in res_bad["failures"])


def test_audit_output_csv_checks_row_coverage_and_lf(tmp_path: Path):
    loader = DatasetLoader(DATASET_DIR)
    import csv

    with (DATASET_DIR / "sample_output.csv").open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    plans = [CampaignPlanOutput.from_csv_row(r) for r in rows]
    csv_path = tmp_path / "sample_out.csv"
    write_output_csv(plans, csv_path)

    expected_ids = [r["case_id"] for r in loader.sample_requests]
    res = audit_output_csv(loader, csv_path, expected_ids)
    assert res["passed"] is True, res["errors"]
    assert res["row_count"] == 37

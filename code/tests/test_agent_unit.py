from pathlib import Path
import json
import pytest
from pydantic_ai.models.test import TestModel

from src.config import get_settings
from src.data_loader import DatasetLoader
from src.agent import AgentDeps, build_campaign_agent, run_single_case

REPO_ROOT = Path(__file__).resolve().parents[2]
DATASET_DIR = REPO_ROOT / "dataset"


@pytest.mark.asyncio
async def test_agent_runs_with_test_model_and_records_trace(tmp_path: Path):
    loader = DatasetLoader(DATASET_DIR)
    settings = get_settings()
    agent = build_campaign_agent(settings, model_override=TestModel())
    deps = AgentDeps(loader=loader, settings=settings, case_id="case_01")

    trace_path = tmp_path / "case_01.json"
    result = await run_single_case(
        agent=agent,
        deps=deps,
        trace_path=trace_path,
    )
    assert result["plan"].case_id is not None
    assert trace_path.exists()
    trace_data = json.loads(trace_path.read_text(encoding="utf-8"))
    assert trace_data["case_id"] == "case_01"
    assert "tool_calls" in trace_data
    assert "usage" in trace_data

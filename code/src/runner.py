"""Async batch runner with per-case checkpointing, retries, and CSV export."""

from __future__ import annotations

import asyncio
import json
import random
from pathlib import Path
from typing import Any, Optional

from src.agent import AgentDeps, build_campaign_agent, run_single_case
from src.config import Settings
from src.csv_writer import write_output_csv
from src.data_loader import DatasetLoader
from src.schemas import CampaignPlanOutput


async def _run_with_backoff(
    agent: Any,
    loader: DatasetLoader,
    settings: Settings,
    case_id: str,
    trace_path: Path,
    max_attempts: int = 5,
) -> CampaignPlanOutput:
    for attempt in range(1, max_attempts + 1):
        try:
            deps = AgentDeps(loader=loader, settings=settings, case_id=case_id)
            res = await run_single_case(agent=agent, deps=deps, trace_path=trace_path)
            return res["plan"]
        except Exception as exc:
            if attempt == max_attempts:
                raise RuntimeError(f"Failed {case_id} after {max_attempts} attempts: {exc}") from exc
            delay = min(45.0, (2 ** attempt) + random.uniform(0.2, 1.2))
            print(f"[retry {attempt}/{max_attempts}] {case_id}: {type(exc).__name__}: {exc} -> sleeping {delay:.1f}s")
            await asyncio.sleep(delay)
    raise AssertionError("unreachable")


async def run_batch(
    loader: DatasetLoader,
    settings: Settings,
    case_ids: list[str],
    traces_dir: Path,
    output_csv_path: Path,
    force: bool = False,
) -> list[CampaignPlanOutput]:
    """Run all requested case_ids concurrently with checkpoint resume and write output CSV."""
    traces_dir.mkdir(parents=True, exist_ok=True)
    sem = asyncio.Semaphore(settings.max_concurrency)

    results_by_id: dict[str, CampaignPlanOutput] = {}
    pending_ids: list[str] = []

    for cid in case_ids:
        tp = traces_dir / f"{cid}.json"
        if not force and tp.exists():
            try:
                data = json.loads(tp.read_text(encoding="utf-8"))
                plan = CampaignPlanOutput.model_validate(data["raw_output"])
                if data.get("verification", {}).get("valid") is True:
                    results_by_id[cid] = plan
                    continue
            except Exception:
                pass
        pending_ids.append(cid)

    print(
        f"Batch: {len(case_ids)} total | {len(results_by_id)} cached valid | {len(pending_ids)} to run "
        f"(provider={settings.provider}, model={settings.agent_model}, concurrency={settings.max_concurrency})"
    )

    if pending_ids:
        agent = build_campaign_agent(settings)

        completed = 0

        async def worker(cid: str) -> None:
            nonlocal completed
            async with sem:
                plan = await _run_with_backoff(
                    agent=agent,
                    loader=loader,
                    settings=settings,
                    case_id=cid,
                    trace_path=traces_dir / f"{cid}.json",
                )
                results_by_id[cid] = plan
                completed += 1
                if completed % 10 == 0 or completed == len(pending_ids):
                    print(f"Progress: {completed}/{len(pending_ids)} newly completed")

        await asyncio.gather(*(worker(cid) for cid in pending_ids))

    ordered_plans = [results_by_id[cid] for cid in case_ids]
    written = write_output_csv(ordered_plans, output_csv_path)
    print(f"Wrote {written} rows to {output_csv_path}")
    return ordered_plans

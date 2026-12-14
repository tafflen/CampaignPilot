"""Strict UTF-8, LF, compact-JSON writer for output.csv."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Iterable

from src.schemas import CampaignPlanOutput

REQUIRED_COLUMNS = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]


def write_output_csv(plans: Iterable[CampaignPlanOutput], output_path: Path) -> int:
    """Write campaign plans to output.csv with UTF-8 encoding and LF line endings."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with output_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=REQUIRED_COLUMNS,
            lineterminator="\n",
            quoting=csv.QUOTE_MINIMAL,
        )
        writer.writeheader()
        for plan in plans:
            writer.writerow(plan.to_csv_row())
            count += 1
    return count

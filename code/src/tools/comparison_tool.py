"""Tool to fetch completed A/B comparisons strictly <= as_of with arm-level metrics."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Optional

from src.data_loader import DatasetLoader
from src.tools.performance_tool import summarize_delivery


def query_comparisons(
    loader: DatasetLoader,
    case_id: str,
    as_of_override: Optional[str] = None,
) -> dict[str, Any]:
    """Return completed A/B comparisons <= as_of touching this case's scopes/deliveries."""
    req = loader.get_request(case_id)
    as_of = as_of_override or req["as_of"]
    scopes = loader.get_case_scopes(case_id)
    scope_ids = [s["scope_id"] for s in scopes]
    deliveries = loader.get_deliveries_for_scopes(scope_ids, as_of)
    delivery_ids = [d["delivery_id"] for d in deliveries]

    ab_rows = loader.get_ab_tests_for_deliveries(delivery_ids, as_of)
    by_comp: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for r in ab_rows:
        by_comp[r["comparison_id"]][r["arm_id"]].append(r)

    comparisons = []
    for comp_id, arms_map in sorted(by_comp.items()):
        arms_summary = []
        for arm_id, arm_rows in sorted(arms_map.items()):
            arm_deliveries = []
            for row in arm_rows:
                d = loader.get_delivery(row["delivery_id"])
                if d and d["delivery_date"] <= as_of:
                    arm_deliveries.append(summarize_delivery(loader, d, req, as_of))
            arms_summary.append(
                {
                    "arm_id": arm_id,
                    "assignment_method": arm_rows[0]["assignment_method"],
                    "changed_element": arm_rows[0]["changed_element"],
                    "held_fixed": arm_rows[0]["held_fixed"],
                    "reported_on": arm_rows[0]["reported_on"],
                    "deliveries": arm_deliveries,
                }
            )
        comparisons.append(
            {
                "comparison_id": comp_id,
                "reported_on": arms_summary[0]["reported_on"] if arms_summary else None,
                "arms": arms_summary,
            }
        )

    return {
        "case_id": case_id,
        "as_of": as_of,
        "comparisons": comparisons,
    }

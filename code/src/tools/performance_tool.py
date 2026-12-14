"""Tool to query primary, secondary, funnel, and video segment performance strictly <= as_of."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Optional

from src.data_loader import DatasetLoader


def _ms_to_ts(ms: int) -> str:
    sec = max(0, ms // 1000)
    return f"{sec // 60:02d}:{sec % 60:02d}"


def evaluate_secondary_metric(
    report: Optional[dict[str, Any]],
    metric_name: str,
    operator: str,
    limit_pct: float,
) -> dict[str, Any]:
    """Compute secondary metric status, percentage value, and limit compliance."""
    if report is None:
        return {
            "report_id": None,
            "name": metric_name,
            "value": None,
            "unit": "percent",
            "status": "unavailable",
            "operator": operator,
            "limit": limit_pct,
            "meets_limit": None,
            "numerator": None,
            "denominator": None,
            "window_days": None,
            "reported_on": None,
            "settles_on": None,
        }

    num = report["numerator"]
    den = report["denominator"]
    if num is None:
        return {
            "report_id": report["report_id"],
            "name": metric_name,
            "value": None,
            "unit": "percent",
            "status": "pending",
            "operator": operator,
            "limit": limit_pct,
            "meets_limit": None,
            "numerator": None,
            "denominator": den,
            "window_days": report["window_days"],
            "reported_on": report["reported_on"],
            "settles_on": report["settles_on"],
        }

    if den is None or den == 0:
        return {
            "report_id": report["report_id"],
            "name": metric_name,
            "value": None,
            "unit": "percent",
            "status": "unavailable",
            "operator": operator,
            "limit": limit_pct,
            "meets_limit": None,
            "numerator": num,
            "denominator": den,
            "window_days": report["window_days"],
            "reported_on": report["reported_on"],
            "settles_on": report["settles_on"],
        }

    pct = round((num / den) * 100.0, 2)
    meets = (pct <= limit_pct) if operator == "<=" else (pct >= limit_pct)
    return {
        "report_id": report["report_id"],
        "name": metric_name,
        "value": pct,
        "unit": "percent",
        "status": "confirmed",
        "operator": operator,
        "limit": limit_pct,
        "meets_limit": meets,
        "numerator": num,
        "denominator": den,
        "window_days": report["window_days"],
        "reported_on": report["reported_on"],
        "settles_on": report["settles_on"],
    }


def evaluate_primary_metric(
    outcome_report: Optional[dict[str, Any]],
    spend_usd: float,
    objective: str,
    outcome_value_usd: Optional[float],
    incentive_cost_usd: Optional[float],
) -> dict[str, Any]:
    """Compute primary metric value and status from the latest outcome report <= as_of."""
    unit = "count" if objective == "max_confirmed_outcomes" else "USD"
    if outcome_report is None:
        return {
            "report_id": None,
            "name": objective,
            "value": None,
            "unit": unit,
            "status": "unavailable",
            "qualifying_outcomes": None,
            "reported_on": None,
            "settles_on": None,
            "measurement_definition": None,
        }

    cnt = outcome_report["count"]
    if cnt is None:
        return {
            "report_id": outcome_report["report_id"],
            "name": objective,
            "value": None,
            "unit": unit,
            "status": "pending",
            "qualifying_outcomes": None,
            "reported_on": outcome_report["reported_on"],
            "settles_on": outcome_report["settles_on"],
            "measurement_definition": outcome_report["measurement_definition"],
        }

    value: Optional[float] = None
    status = "confirmed"
    note: Optional[str] = None

    if objective == "cost_per_outcome":
        if cnt > 0:
            value = round(spend_usd / cnt, 2)
        else:
            status = "unavailable"
    elif objective == "max_confirmed_outcomes":
        value = float(cnt)
    elif objective == "net_value":
        if outcome_value_usd is not None:
            per_unit = outcome_value_usd - (incentive_cost_usd or 0.0)
            value = round(cnt * per_unit - spend_usd, 2)
        else:
            status = "unavailable"
            note = (
                "outcome_value_usd is blank in CSV; inspect request question and ad_limits.reason "
                "for per-ad signed contribution terms."
            )

    res: dict[str, Any] = {
        "report_id": outcome_report["report_id"],
        "name": objective,
        "value": value,
        "unit": unit,
        "status": status,
        "qualifying_outcomes": int(cnt),
        "reported_on": outcome_report["reported_on"],
        "settles_on": outcome_report["settles_on"],
        "measurement_definition": outcome_report["measurement_definition"],
    }
    if note:
        res["note"] = note
    return res


def summarize_delivery(
    loader: DatasetLoader,
    delivery: dict[str, Any],
    req: dict[str, Any],
    as_of: str,
) -> dict[str, Any]:
    """Assemble full performance record for one delivery strictly <= as_of."""
    did = delivery["delivery_id"]
    ad = loader.get_ad(delivery["ad_id"]) or {}
    scope = loader.get_scope(delivery["scope_id"]) or {}

    outcome_rep = loader.get_latest_outcome_report(did, req["success_event"], as_of)
    all_outcomes = loader.get_all_latest_outcome_reports(did, as_of)
    sec_rep = loader.get_latest_secondary_report(did, req["secondary_metric"], as_of)
    segments = loader.get_video_segments(did, as_of)

    formatted_segments = []
    for seg in segments:
        starts = seg["playbacks_at_start"]
        cta = seg["cta_clicks"]
        cta_rate = round((cta / starts) * 100.0, 2) if (cta is not None and starts > 0) else None
        formatted_segments.append(
            {
                "segment_report_id": seg["segment_report_id"],
                "timestamp_range": f"{_ms_to_ts(seg['segment_start_ms'])}-{_ms_to_ts(seg['segment_end_ms'])}",
                "segment_start_ms": seg["segment_start_ms"],
                "segment_end_ms": seg["segment_end_ms"],
                "playbacks_at_start": starts,
                "playbacks_at_end": seg["playbacks_at_end"],
                "cta_clicks": cta,
                "cta_clicks_per_100_starts": cta_rate,
                "reported_on": seg["reported_on"],
            }
        )

    funnel_summary = [
        {"report_id": o["report_id"], "event": o["event"], "count": o["count"], "reported_on": o["reported_on"]}
        for o in all_outcomes
        if o["event"] != req["success_event"]
    ]

    return {
        "delivery_id": did,
        "scope_id": delivery["scope_id"],
        "scope_eligible": scope.get("eligible"),
        "scope_region": scope.get("region"),
        "ad_id": delivery["ad_id"],
        "ad_source": ad.get("ad_source"),
        "delivery_date": delivery["delivery_date"],
        "impressions": delivery["impressions"],
        "clicks": delivery["clicks"],
        "video_starts": delivery["video_starts"],
        "spend_usd": delivery["spend_usd"],
        "primary_metric": evaluate_primary_metric(
            outcome_rep,
            delivery["spend_usd"],
            req["objective"],
            req["outcome_value_usd"],
            req["incentive_cost_usd"],
        ),
        "secondary_metric": evaluate_secondary_metric(
            sec_rep,
            req["secondary_metric"],
            req["secondary_operator"],
            req["secondary_limit_pct"],
        ),
        "other_funnel_reports": funnel_summary,
        "video_segments": formatted_segments,
    }


def query_performance(
    loader: DatasetLoader,
    case_id: str,
    include_peer: bool = False,
    as_of_override: Optional[str] = None,
) -> dict[str, Any]:
    """Query deliveries, outcomes, secondary metrics, and video segments strictly <= as_of."""
    req = loader.get_request(case_id)
    as_of = as_of_override or req["as_of"]
    scopes = loader.get_case_scopes(case_id)
    scope_ids = [s["scope_id"] for s in scopes]
    deliveries = loader.get_deliveries_for_scopes(scope_ids, as_of)

    summarized = [summarize_delivery(loader, d, req, as_of) for d in deliveries]

    # Aggregate when multiple deliveries exist for the same (scope_id, ad_id)
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for item in summarized:
        grouped[(item["scope_id"], item["ad_id"])].append(item)

    aggregated_by_scope_ad = []
    for (sid, aid), items in grouped.items():
        if len(items) == 1:
            continue
        total_spend = round(sum(x["spend_usd"] for x in items), 2)
        all_primary_confirmed = all(x["primary_metric"]["status"] == "confirmed" for x in items)
        total_outcomes = (
            sum(x["primary_metric"]["qualifying_outcomes"] for x in items)
            if all(x["primary_metric"]["qualifying_outcomes"] is not None for x in items)
            else None
        )
        all_sec_confirmed = all(x["secondary_metric"]["status"] == "confirmed" for x in items)
        sec_pct: Optional[float] = None
        sec_meets: Optional[bool] = None
        if all_sec_confirmed:
            num = sum(x["secondary_metric"]["numerator"] for x in items)
            den = sum(x["secondary_metric"]["denominator"] for x in items)
            if den > 0:
                sec_pct = round((num / den) * 100.0, 2)
                op = req["secondary_operator"]
                lim = req["secondary_limit_pct"]
                sec_meets = (sec_pct <= lim) if op == "<=" else (sec_pct >= lim)
        aggregated_by_scope_ad.append(
            {
                "scope_id": sid,
                "ad_id": aid,
                "delivery_ids": [x["delivery_id"] for x in items],
                "total_spend_usd": total_spend,
                "total_qualifying_outcomes": total_outcomes,
                "combined_cost_per_outcome": (
                    round(total_spend / total_outcomes, 2)
                    if (all_primary_confirmed and total_outcomes and total_outcomes > 0)
                    else None
                ),
                "combined_secondary_pct": sec_pct,
                "combined_meets_limit": sec_meets,
            }
        )

    # Build scope-grouped, objective-ranked summaries so eligible vs ineligible scopes stay unambiguous
    ad_limits = loader.get_ad_limits(scope_ids, as_of)
    limits_map: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for lim in ad_limits:
        limits_map[(lim["scope_id"], lim["ad_id"])].append(lim)

    def _rank_key(item: dict[str, Any]) -> tuple[int, float]:
        sec_ok = item["secondary_metric"]["meets_limit"] is True
        pri = item["primary_metric"]
        pri_ok = pri["status"] == "confirmed" and pri["value"] is not None
        if sec_ok and pri_ok:
            tier = 0
        elif item["secondary_metric"]["status"] in ("pending", "unavailable") or pri["status"] in ("pending", "unavailable"):
            tier = 1
        else:
            tier = 2
        val = pri["value"]
        if val is None:
            return (tier, 1e12)
        if req["objective"] in ("max_confirmed_outcomes", "net_value"):
            return (tier, -float(val))
        return (tier, float(val))

    scope_summaries = []
    for s in scopes:
        sid = s["scope_id"]
        s_items = [x for x in summarized if x["scope_id"] == sid]
        s_items_sorted = sorted(s_items, key=_rank_key)
        candidates = []
        for x in s_items_sorted:
            aid = x["ad_id"]
            lims = [r for r in limits_map.get((sid, aid), []) if r["max_spend_usd"] is not None]
            ad_cap = lims[-1]["max_spend_usd"] if lims else None
            candidates.append(
                {
                    "ad_id": aid,
                    "delivery_id": x["delivery_id"],
                    "past_cohort_spend_usd": x["spend_usd"],
                    "primary_status": x["primary_metric"]["status"],
                    "primary_value": x["primary_metric"]["value"],
                    "qualifying_outcomes": x["primary_metric"]["qualifying_outcomes"],
                    "secondary_status": x["secondary_metric"]["status"],
                    "secondary_value_pct": x["secondary_metric"]["value"],
                    "meets_limit": x["secondary_metric"]["meets_limit"],
                    "ad_new_spend_cap_usd": ad_cap,
                }
            )
        best_rank = _rank_key(s_items_sorted[0]) if s_items_sorted else (3, 1e12)
        scope_summaries.append(
            {
                "scope_id": sid,
                "eligible": s["eligible"] == 1,
                "region": s["region"],
                "country": s["country"],
                "available_new_allocation_cap_usd": s["max_spend_usd"],
                "candidates_ranked": candidates,
                "_sort_key": (0 if s["eligible"] == 1 else 1, best_rank, sid),
            }
        )
    scope_summaries.sort(key=lambda item: item.pop("_sort_key"))

    out: dict[str, Any] = {
        "case_id": case_id,
        "as_of": as_of,
        "scope_summaries_ranked": scope_summaries,
        "deliveries": summarized,
        "aggregated_multi_delivery_pairs": aggregated_by_scope_ad,
    }
    if include_peer:
        peer_deliveries = loader.get_peer_deliveries_for_campaign(req["campaign_id"], as_of)
        out["peer_deliveries"] = [summarize_delivery(loader, d, req, as_of) for d in peer_deliveries]
    return out

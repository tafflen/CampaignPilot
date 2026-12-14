"""Deterministic constraint verifier for draft campaign plans."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from src.data_loader import DatasetLoader
from src.schemas import CampaignPlanOutput
from src.tools.performance_tool import query_performance


def verify_draft_plan(
    loader: DatasetLoader,
    case_id: str,
    plan: CampaignPlanOutput,
) -> dict[str, Any]:
    """Verify budget reconciliation, scope eligibility/caps, ad_limits, secondary limit, and citations."""
    errors: list[str] = []
    warnings: list[str] = []

    req = loader.get_request(case_id)
    as_of = req["as_of"]

    if plan.case_id != case_id:
        errors.append(f"Plan case_id '{plan.case_id}' does not match request '{case_id}'.")

    # 1. Budget reconciliation
    alloc_sum = sum(a.allocation_usd for a in plan.allocations)
    total = alloc_sum + plan.unallocated_budget_usd
    if abs(total - req["budget_usd"]) > 0.01:
        errors.append(
            f"Budget mismatch: sum(allocations)={alloc_sum} + unallocated={plan.unallocated_budget_usd} "
            f"= {total}, expected {req['budget_usd']}."
        )

    # 2. Scope eligibility & spend caps
    scopes = {s["scope_id"]: s for s in loader.get_case_scopes(case_id)}
    scope_ids = list(scopes.keys())
    spend_by_scope: dict[str, float] = defaultdict(float)

    # 3. Ad validity & ad_limits <= as_of
    campaign_ads = {a["ad_id"]: a for a in loader.get_campaign_ads(req["campaign_id"], include_peer=True)}
    ad_limits_rows = loader.get_ad_limits(scope_ids, as_of)
    limits_by_pair: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in ad_limits_rows:
        limits_by_pair[(row["scope_id"], row["ad_id"])].append(row)

    # 4. Performance lookup <= as_of
    perf = query_performance(loader, case_id, include_peer=False)
    perf_by_pair: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for d in perf["deliveries"]:
        perf_by_pair[(d["scope_id"], d["ad_id"])].append(d)

    for alloc in plan.allocations:
        sid = alloc.scope.scope_id
        aid = alloc.ad_variant_id
        amt = alloc.allocation_usd

        if amt <= 0:
            errors.append(f"Allocation for ({aid}, {sid}) must be > 0 (got {amt}).")

        if sid not in scopes:
            errors.append(f"Scope '{sid}' does not belong to {case_id}.")
            continue

        scope = scopes[sid]
        if scope["eligible"] != 1:
            errors.append(f"Scope '{sid}' is ineligible (eligible={scope['eligible']}).")

        spend_by_scope[sid] += amt

        if aid not in campaign_ads:
            errors.append(f"Ad '{aid}' does not belong to campaign '{req['campaign_id']}'.")
        elif campaign_ads[aid]["ad_source"] != "campaign":
            errors.append(f"Ad '{aid}' is a peer ad (ad_source='peer') and cannot be funded.")

        # Check ad_limits (latest reported_on <= as_of with max_spend_usd)
        pair_limits = limits_by_pair.get((sid, aid), [])
        max_caps = [r["max_spend_usd"] for r in pair_limits if r["max_spend_usd"] is not None]
        if max_caps:
            # Latest limit row's max_spend_usd applies
            latest_cap = [r for r in pair_limits if r["max_spend_usd"] is not None][-1]["max_spend_usd"]
            if amt > latest_cap + 1e-6:
                errors.append(
                    f"Allocation {amt} for ({aid}, {sid}) exceeds ad_limit cap {latest_cap}."
                )

        # Check secondary limit protection on observed deliveries
        pair_dels = perf_by_pair.get((sid, aid), [])
        if not pair_dels:
            warnings.append(f"No historical delivery observed <= {as_of} for funded ({aid}, {sid}).")
        else:
            # Check aggregated if multiple deliveries, else single delivery
            agg = next(
                (
                    x
                    for x in perf["aggregated_multi_delivery_pairs"]
                    if x["scope_id"] == sid and x["ad_id"] == aid
                ),
                None,
            )
            if agg is not None:
                if agg["combined_meets_limit"] is not True:
                    errors.append(
                        f"Funded ({aid}, {sid}) does not have a confirmed passing secondary metric "
                        f"(combined_meets_limit={agg['combined_meets_limit']})."
                    )
            else:
                sec = pair_dels[-1]["secondary_metric"]
                if sec["meets_limit"] is not True:
                    errors.append(
                        f"Funded ({aid}, {sid}) fails or has pending secondary limit "
                        f"(status={sec['status']}, value={sec['value']}, meets_limit={sec['meets_limit']})."
                    )

    for sid, total_s in spend_by_scope.items():
        cap = scopes[sid]["max_spend_usd"]
        if cap is not None and total_s > cap + 1e-6:
            errors.append(f"Total allocation {total_s} in scope '{sid}' exceeds scope cap {cap}.")

    # Soft check: warn if unallocated budget remains while an eligible passing (ad, scope) has unused cap
    if plan.unallocated_budget_usd > 0 and req["objective"] != "net_value":
        funded_amounts = {(a.ad_variant_id, a.scope.scope_id): a.allocation_usd for a in plan.allocations}
        for (sid, aid), pair_dels in perf_by_pair.items():
            if sid not in scopes or scopes[sid]["eligible"] != 1:
                continue
            if campaign_ads.get(aid, {}).get("ad_source") != "campaign":
                continue
            agg = next(
                (x for x in perf["aggregated_multi_delivery_pairs"] if x["scope_id"] == sid and x["ad_id"] == aid),
                None,
            )
            passes = agg["combined_meets_limit"] is True if agg else pair_dels[-1]["secondary_metric"]["meets_limit"] is True
            if not passes:
                continue
            cur_amt = funded_amounts.get((aid, sid), 0.0)
            scope_cap = scopes[sid]["max_spend_usd"]
            scope_rem = (scope_cap - spend_by_scope.get(sid, 0.0)) if scope_cap is not None else req["budget_usd"]
            pair_limits = [r["max_spend_usd"] for r in limits_by_pair.get((sid, aid), []) if r["max_spend_usd"] is not None]
            ad_rem = (pair_limits[-1] - cur_amt) if pair_limits else scope_rem
            extra_room = min(scope_rem, ad_rem, plan.unallocated_budget_usd)
            if extra_room > 0.01:
                warnings.append(
                    f"Under-allocated budget ({plan.unallocated_budget_usd} left): eligible passing ({aid}, {sid}) "
                    f"currently has ${cur_amt} and can absorb ${extra_room} more (do not subtract past cohort spend from caps)."
                )

    # 5. Comparisons structure check
    for cmp in plan.comparisons:
        if len(cmp.arms) < 2:
            errors.append("Every comparison (analyzed or proposed) must list at least 2 arms in `arms`.")
        if cmp.status == "analyzed" and not cmp.comparison_id:
            errors.append("Analyzed comparison must include a valid comparison_id.")
        if cmp.status == "proposed":
            if cmp.comparison_id is not None:
                errors.append("Proposed comparison must have comparison_id=null.")
            if not cmp.decision_rule:
                errors.append("Proposed comparison must specify decision_rule.")

    # 6. Citation existence & as_of validity check
    valid_ids = loader.get_valid_source_ids_as_of(case_id, as_of)
    if not plan.evidence_refs:
        errors.append("evidence_refs must not be empty.")
    for ref in plan.evidence_refs:
        if ref.source_id not in valid_ids:
            errors.append(
                f"Citation source_id '{ref.source_id}' not found or not available by as_of={as_of}."
            )
    for cr in plan.creative_recommendations:
        if cr.source_id and cr.source_id not in valid_ids:
            errors.append(
                f"Creative recommendation source_id '{cr.source_id}' not found or post-as_of={as_of}."
            )
    for cmp in plan.comparisons:
        if cmp.status == "analyzed" and cmp.comparison_id and cmp.comparison_id not in valid_ids:
            errors.append(
                f"Comparison ID '{cmp.comparison_id}' not found or not reported by as_of={as_of}."
            )

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
    }

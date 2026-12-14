"""Tool to retrieve client request details, campaign brief, scopes, ad limits, and ad catalog."""

from __future__ import annotations

from typing import Any

from src.data_loader import DatasetLoader


def get_client_brief(loader: DatasetLoader, case_id: str) -> dict[str, Any]:
    """Retrieve the client request, campaign brief markdown, scopes, ad limits (<= as_of), and ads."""
    req = loader.get_request(case_id)
    as_of = req["as_of"]
    brief_file, brief_md = loader.get_brief(req["campaign_id"])
    scopes = loader.get_case_scopes(case_id)
    scope_ids = [s["scope_id"] for s in scopes]
    ad_limits = loader.get_ad_limits(scope_ids, as_of)
    ads = loader.get_campaign_ads(req["campaign_id"], include_peer=True)

    return {
        "request": req,
        "campaign_brief_file": brief_file,
        "campaign_brief_markdown": brief_md,
        "scopes": scopes,
        "ad_limits": ad_limits,
        "ads": ads,
    }

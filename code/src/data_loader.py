"""Read-only dataset loader with strict as_of temporal filtering."""

from __future__ import annotations

import csv
import re
import sqlite3
from pathlib import Path
from typing import Any, Optional


class DatasetLoader:
    """Read-only interface over dataset/ CSVs, campaign briefs, media, and SQLite DBs."""

    def __init__(self, dataset_dir: Path) -> None:
        self.dataset_dir = Path(dataset_dir)
        self.scored_requests: list[dict[str, str]] = self._load_csv(
            self.dataset_dir / "marketing_requests.csv"
        )
        self.sample_requests: list[dict[str, str]] = self._load_csv(
            self.dataset_dir / "sample_marketing_requests.csv"
        )
        self.requests_by_id: dict[str, dict[str, str]] = {}
        for row in self.sample_requests + self.scored_requests:
            self.requests_by_id[row["case_id"]] = row

        self.briefs_by_campaign: dict[str, tuple[str, str]] = self._load_briefs()

    @staticmethod
    def _load_csv(path: Path) -> list[dict[str, str]]:
        with path.open("r", encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))

    def _load_briefs(self) -> dict[str, tuple[str, str]]:
        mapping: dict[str, tuple[str, str]] = {}
        for path in sorted((self.dataset_dir / "campaign_briefs").glob("*.md")):
            text = path.read_text(encoding="utf-8")
            match = re.search(r"`(campaign_\d+)`", text)
            if match:
                mapping[match.group(1)] = (path.name, text)
        return mapping

    def _query(self, db_name: str, sql: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
        db_uri = f"{(self.dataset_dir / db_name).resolve().as_uri()}?mode=ro"
        conn = sqlite3.connect(db_uri, uri=True)
        conn.row_factory = sqlite3.Row
        try:
            return [dict(r) for r in conn.execute(sql, params).fetchall()]
        finally:
            conn.close()

    def get_request(self, case_id: str) -> dict[str, Any]:
        if case_id not in self.requests_by_id:
            raise KeyError(f"Unknown case_id: {case_id}")
        raw = dict(self.requests_by_id[case_id])
        return {
            "case_id": raw["case_id"],
            "campaign_id": raw["campaign_id"],
            "question": raw["question"],
            "as_of": raw["as_of"],
            "decision_deadline": raw["decision_deadline"] or None,
            "budget_usd": float(raw["budget_usd"]),
            "objective": raw["objective"],
            "success_event": raw["success_event"],
            "outcome_value_usd": float(raw["outcome_value_usd"]) if raw["outcome_value_usd"] else None,
            "incentive_cost_usd": float(raw["incentive_cost_usd"]) if raw["incentive_cost_usd"] else None,
            "secondary_metric": raw["secondary_metric"],
            "secondary_operator": raw["secondary_operator"],
            "secondary_limit_pct": float(raw["secondary_limit_pct"]),
        }

    def get_brief(self, campaign_id: str) -> tuple[str, str]:
        if campaign_id not in self.briefs_by_campaign:
            raise KeyError(f"Unknown campaign_id: {campaign_id}")
        return self.briefs_by_campaign[campaign_id]

    def get_case_scopes(self, case_id: str) -> list[dict[str, Any]]:
        return self._query(
            "case_scopes.sqlite",
            "SELECT * FROM case_scopes WHERE case_id = ? ORDER BY scope_id",
            (case_id,),
        )

    def get_scope(self, scope_id: str) -> Optional[dict[str, Any]]:
        rows = self._query("case_scopes.sqlite", "SELECT * FROM case_scopes WHERE scope_id = ?", (scope_id,))
        return rows[0] if rows else None

    def get_peer_scopes(self) -> list[dict[str, Any]]:
        return self._query(
            "case_scopes.sqlite",
            "SELECT * FROM case_scopes WHERE case_id IS NULL ORDER BY scope_id",
        )

    def get_ad(self, ad_id: str) -> Optional[dict[str, Any]]:
        rows = self._query("ads.sqlite", "SELECT * FROM ads WHERE ad_id = ?", (ad_id,))
        return rows[0] if rows else None

    def get_campaign_ads(self, campaign_id: str, include_peer: bool = True) -> list[dict[str, Any]]:
        if include_peer:
            return self._query(
                "ads.sqlite",
                "SELECT * FROM ads WHERE campaign_id = ? ORDER BY ad_source, ad_id",
                (campaign_id,),
            )
        return self._query(
            "ads.sqlite",
            "SELECT * FROM ads WHERE campaign_id = ? AND ad_source = 'campaign' ORDER BY ad_id",
            (campaign_id,),
        )

    def get_ad_limits(self, scope_ids: list[str], as_of: str) -> list[dict[str, Any]]:
        if not scope_ids:
            return []
        placeholders = ",".join("?" for _ in scope_ids)
        return self._query(
            "ad_limits.sqlite",
            f"""
            SELECT * FROM ad_limits
            WHERE scope_id IN ({placeholders}) AND reported_on <= ?
            ORDER BY scope_id, ad_id, reported_on ASC, effective_on ASC, limit_id ASC
            """,
            (*scope_ids, as_of),
        )

    def get_deliveries_for_scopes(self, scope_ids: list[str], as_of: str) -> list[dict[str, Any]]:
        if not scope_ids:
            return []
        placeholders = ",".join("?" for _ in scope_ids)
        return self._query(
            "delivery_report.sqlite",
            f"""
            SELECT * FROM delivery_report
            WHERE scope_id IN ({placeholders}) AND delivery_date <= ?
            ORDER BY scope_id, ad_id, delivery_date, delivery_id
            """,
            (*scope_ids, as_of),
        )

    def get_delivery(self, delivery_id: str) -> Optional[dict[str, Any]]:
        rows = self._query(
            "delivery_report.sqlite", "SELECT * FROM delivery_report WHERE delivery_id = ?", (delivery_id,)
        )
        return rows[0] if rows else None

    def get_latest_outcome_report(
        self, delivery_id: str, event: str, as_of: str
    ) -> Optional[dict[str, Any]]:
        rows = self._query(
            "outcome_reports.sqlite",
            """
            SELECT * FROM outcome_reports
            WHERE delivery_id = ? AND event = ? AND reported_on <= ?
            ORDER BY reported_on DESC, report_id DESC
            LIMIT 1
            """,
            (delivery_id, event, as_of),
        )
        return rows[0] if rows else None

    def get_all_latest_outcome_reports(self, delivery_id: str, as_of: str) -> list[dict[str, Any]]:
        rows = self._query(
            "outcome_reports.sqlite",
            """
            SELECT * FROM outcome_reports
            WHERE delivery_id = ? AND reported_on <= ?
            ORDER BY event, reported_on DESC, report_id DESC
            """,
            (delivery_id, as_of),
        )
        latest: dict[str, dict[str, Any]] = {}
        for r in rows:
            if r["event"] not in latest:
                latest[r["event"]] = r
        return list(latest.values())

    def get_latest_secondary_report(
        self, delivery_id: str, metric: str, as_of: str
    ) -> Optional[dict[str, Any]]:
        rows = self._query(
            "secondary_reports.sqlite",
            """
            SELECT * FROM secondary_reports
            WHERE delivery_id = ? AND metric = ? AND reported_on <= ?
            ORDER BY reported_on DESC, report_id DESC
            LIMIT 1
            """,
            (delivery_id, metric, as_of),
        )
        return rows[0] if rows else None

    def get_video_segments(self, delivery_id: str, as_of: str) -> list[dict[str, Any]]:
        return self._query(
            "video_segment_metrics.sqlite",
            """
            SELECT * FROM video_segment_metrics
            WHERE delivery_id = ? AND reported_on <= ?
            ORDER BY segment_start_ms ASC, segment_report_id ASC
            """,
            (delivery_id, as_of),
        )

    def get_ab_tests_for_deliveries(self, delivery_ids: list[str], as_of: str) -> list[dict[str, Any]]:
        if not delivery_ids:
            return []
        placeholders = ",".join("?" for _ in delivery_ids)
        comp_rows = self._query(
            "ab_tests.sqlite",
            f"""
            SELECT DISTINCT comparison_id FROM ab_tests
            WHERE delivery_id IN ({placeholders}) AND reported_on <= ?
            """,
            (*delivery_ids, as_of),
        )
        if not comp_rows:
            return []
        comp_ids = [r["comparison_id"] for r in comp_rows]
        c_ph = ",".join("?" for _ in comp_ids)
        return self._query(
            "ab_tests.sqlite",
            f"""
            SELECT * FROM ab_tests
            WHERE comparison_id IN ({c_ph}) AND reported_on <= ?
            ORDER BY comparison_id, arm_id, delivery_id
            """,
            (*comp_ids, as_of),
        )

    def get_peer_deliveries_for_campaign(self, campaign_id: str, as_of: str) -> list[dict[str, Any]]:
        peer_ads = [a for a in self.get_campaign_ads(campaign_id, include_peer=True) if a["ad_source"] == "peer"]
        if not peer_ads:
            return []
        ad_ids = [a["ad_id"] for a in peer_ads]
        ph = ",".join("?" for _ in ad_ids)
        return self._query(
            "delivery_report.sqlite",
            f"""
            SELECT * FROM delivery_report
            WHERE ad_id IN ({ph}) AND delivery_date <= ?
            ORDER BY ad_id, delivery_date, delivery_id
            """,
            (*ad_ids, as_of),
        )

    def get_valid_source_ids_as_of(self, case_id: str, as_of: str) -> set[str]:
        """Collect every valid source_id visible at as_of for this case (and its campaign/peer ads)."""
        req = self.get_request(case_id)
        valid: set[str] = {case_id, req["campaign_id"]}

        scopes = self.get_case_scopes(case_id)
        scope_ids = [s["scope_id"] for s in scopes]
        valid.update(scope_ids)

        for ad in self.get_campaign_ads(req["campaign_id"], include_peer=True):
            valid.add(ad["ad_id"])

        for lim in self.get_ad_limits(scope_ids, as_of):
            valid.add(lim["limit_id"])

        deliveries = self.get_deliveries_for_scopes(scope_ids, as_of)
        peer_deliveries = self.get_peer_deliveries_for_campaign(req["campaign_id"], as_of)
        all_deliveries = deliveries + peer_deliveries
        delivery_ids = [d["delivery_id"] for d in all_deliveries]
        valid.update(delivery_ids)

        # Also include deliveries referenced by matching ab_tests
        ab_rows = self.get_ab_tests_for_deliveries(delivery_ids, as_of)
        for ab in ab_rows:
            valid.add(ab["comparison_id"])
            valid.add(ab["delivery_id"])
            if ab["delivery_id"] not in delivery_ids:
                delivery_ids.append(ab["delivery_id"])

        for did in delivery_ids:
            for o in self.get_all_latest_outcome_reports(did, as_of):
                valid.add(o["report_id"])
            # Include all secondary metrics reported <= as_of for this delivery
            sec_rows = self._query(
                "secondary_reports.sqlite",
                "SELECT report_id FROM secondary_reports WHERE delivery_id = ? AND reported_on <= ?",
                (did, as_of),
            )
            valid.update(r["report_id"] for r in sec_rows)
            for v in self.get_video_segments(did, as_of):
                valid.add(v["segment_report_id"])

        return valid

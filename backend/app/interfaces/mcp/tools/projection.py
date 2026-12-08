"""Stored rows projected into the flat records tools return."""

from __future__ import annotations

from typing import Any

from app.domain.feature_store.models import FeatureRunDomain
from app.domain.scanning.scoring import is_core_scored
from app.models.market_breadth import MarketBreadth
from app.schemas.scanning import ScanResultItem


# Fields a candidate record projects from ``ScanResultItem``.
# The record is a projection of the shared schema, not a second field list: a new
# fact is added in ``ScanResultItem`` and appears here by being named once.
CANDIDATE_FIELDS = frozenset(
    {
        "symbol",
        "company_name",
        "composite_score",
        "rating",
        "current_price",
        "rs_rating",
        "stage",
        "gics_sector",
        "ibd_industry_group",
        "market_cap",
        "volume",
        "eps_growth_qq",
        "sales_growth_qq",
        "minervini_rating",
        "canslim_rating",
        "volume_breakthrough_rating",
        "data_status",
        "is_scannable",
        "action_state",
        "opportunity_state",
        "vcp_detected",
        "vcp_num_bases",
        "volume_surge",
        "se_setup_score",
        "se_setup_ready",
        "se_readiness_score",
        "se_quality_score",
        "se_pattern_primary",
        "se_pivot_price",
        "se_pivot_type",
        "se_pivot_date",
        "se_distance_to_pivot_pct",
        "se_in_early_zone",
        "se_extended_from_pivot",
        "se_atr14_pct",
        "se_volume_vs_50d",
    }
)
# find_setups filters on these leadership flags, so its records carry them too.
SETUP_FIELDS = CANDIDATE_FIELDS | {"se_rs_line_new_high", "se_rs_line_blue_dot", "se_bb_squeeze"}


def candidate_record(item: Any, fields: frozenset[str] = CANDIDATE_FIELDS) -> dict[str, Any]:
    """Project one scan result into the flat MCP candidate record.

    The record is a projection of ``ScanResultItem`` - the same model the
    HTTP API, the UI and the static export use - so a new fact reaches every
    surface from one field definition. Nothing is recomputed here: the
    schema only reads the persisted ``extended_fields``.
    """
    record = ScanResultItem.from_domain(
        item,
        include_setup_payload=False,
    ).model_dump(mode="json", include=fields)
    if record["composite_score"] is not None:
        record["composite_score"] = round(record["composite_score"], 2)
    return record


def is_core_scored_item(item: Any) -> bool:
    fields = item.extended_fields
    return is_core_scored(fields.get("minervini_score"), fields.get("canslim_score"))


def run_record(run: FeatureRunDomain | None) -> dict[str, Any] | None:
    if run is None:
        return None
    return {
        "id": run.id,
        "as_of_date": run.as_of_date.isoformat(),
        "status": run.status.value,
        "published_at": run.published_at.isoformat() if run.published_at else None,
        "completed_at": run.completed_at.isoformat() if run.completed_at else None,
    }


def market_run_record(run: FeatureRunDomain, market: str | None) -> dict[str, Any]:
    """The run record, plus its market provenance when an explicit market selected it."""
    record = run_record(run)
    if market is not None:
        # resolve_strict_market_run verified the stored metadata against this market.
        record.update(market=market, universe_type="market", pointer_key=f"latest_published_market:{market}")
    return record


def market_breadth_record(row: MarketBreadth | None) -> dict[str, Any] | None:
    if row is None:
        return None
    return {
        "date": row.date.isoformat(),
        "stocks_up_4pct": row.stocks_up_4pct,
        "stocks_down_4pct": row.stocks_down_4pct,
        "ratio_5day": row.ratio_5day,
        "ratio_10day": row.ratio_10day,
        "total_stocks_scanned": row.total_stocks_scanned,
    }

"""SQLAlchemy implementation of ScanResultRepository."""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from datetime import date, datetime
from typing import Any

from sqlalchemy import String, func, type_coerce
from sqlalchemy.dialects.postgresql import insert as postgresql_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.orm import Session

from app.analysis.patterns.report import validate_setup_engine_report_payload
from app.domain.common.query import BooleanFilter, PageSpec, SortSpec
from app.domain.relative_strength import BALANCED_RS_FORMULA_VERSION
from app.domain.scanning.filter_expression_model import FilterExpression, QuerySpec
from app.domain.scanning.models import FilterOptions, ResultPage, ScanResultItemDomain
from app.domain.scanning.ports import ScanResultRepository, ScanResultRsAudit
from app.infra.db.composite_rank import composite_rank_order
from app.infra.db.models.feature_store import table_details
from app.infra.db.portability import is_postgres, json_text
from app.infra.query.scan_result_query import (
    apply_filter_expression,
    apply_sort_all,
    apply_sort_and_paginate,
)
from app.infra.serialization import (
    coerce_bool_or_false,
    convert_numpy_types,
    normalize_string_list,
    vcp_num_bases_from_details,
)
from app.models.industry import IBDGroupRank, IBDIndustryGroup
from app.models.scan_result import ScanResult
from app.models.stock import StockFundamental, StockIndustry
from app.models.stock_universe import StockUniverse
from app.services.growth_cadence_service import build_row_field_availability
from app.services.market_taxonomy_service import (
    MarketTaxonomyService,
    get_market_taxonomy_service,
)

logger = logging.getLogger(__name__)


def _normalize_legacy_setup_engine_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Backfill fields absent from setup-engine payloads written by older runs."""
    explain = payload.get("explain")
    if not isinstance(explain, dict):
        return payload
    invalidation_flags = explain.get("invalidation_flags")
    if not isinstance(invalidation_flags, list):
        return payload

    normalized_flags: list[Any] = []
    changed = False
    for flag in invalidation_flags:
        if isinstance(flag, dict) and "is_hard" not in flag:
            normalized_flags.append({**flag, "is_hard": False})
            changed = True
        else:
            normalized_flags.append(flag)

    if not changed:
        return payload
    return {
        **payload,
        "explain": {**explain, "invalidation_flags": normalized_flags},
    }


def _rs_publication_identity(
    payload: dict[str, Any],
) -> tuple[str, int | None] | None:
    formula_version = str(payload.get("rs_formula_version") or "").strip()
    if not formula_version:
        return None
    run_id = payload.get("market_rs_run_id")
    return formula_version, int(run_id) if run_id is not None else None


def _scan_results_query(session: Session, scan_id: str):
    """Base query for scan results that joins market-identity + USD-normalised fields.

    Used by every read path that needs to *materialise* result rows; the joined
    columns (market, exchange, currency, market_cap_usd, adv_usd, ownership/
    sentiment raw values, growth-cadence metadata) are SELECTed so HTTP response
    shaping can populate ``field_availability`` and the flat growth-cadence
    fields without extra queries. Symbol-only paths use
    ``_scan_results_symbol_query`` instead — same joins, lean SELECT.
    """
    return (
        session.query(
            ScanResult,
            StockUniverse.name,
            StockUniverse.market,
            StockUniverse.exchange,
            StockUniverse.currency,
            StockFundamental.market_cap_usd,
            StockFundamental.adv_usd,
            # Raw ownership/sentiment values — inputs to the ownership
            # graceful-degrade derivation (T5.6 / T8.7).
            StockFundamental.institutional_ownership,
            StockFundamental.insider_ownership,
            StockFundamental.short_interest,
            # Growth cadence metadata (T5.7) — passed through flat and also
            # used to derive growth-field availability entries (T8.7).
            StockFundamental.growth_reporting_cadence,
            StockFundamental.growth_metric_basis,
        )
        .outerjoin(StockUniverse, ScanResult.symbol == StockUniverse.symbol)
        .outerjoin(StockFundamental, ScanResult.symbol == StockFundamental.symbol)
        .filter(ScanResult.scan_id == scan_id)
    )


def _scan_results_symbol_query(session: Session, scan_id: str):
    """Symbol-only variant of ``_scan_results_query``.

    Applies the same StockUniverse + StockFundamental outer joins so filters/
    sorts on joined columns still resolve through ``_FIELD_BINDINGS``, but selects
    only ``ScanResult.symbol`` to avoid hydrating full ORM rows for symbol-list
    endpoints. Callers that need ``ScanResult.details`` (Python-sort fields)
    must use the row-fetching variant instead.
    """
    return (
        session.query(ScanResult.symbol)
        .outerjoin(StockUniverse, ScanResult.symbol == StockUniverse.symbol)
        .outerjoin(StockFundamental, ScanResult.symbol == StockFundamental.symbol)
        .filter(ScanResult.scan_id == scan_id)
    )


def _unpack_joined_row(row) -> tuple[ScanResult, dict[str, Any]]:
    """Split a ``_scan_results_query`` row into the ORM row + joined fields.

    Also computes the merged ``field_availability`` dict (ownership/sentiment
    graceful-degrade + growth-cadence fallback) so the HTTP mapper receives a
    single, already-filtered "why is this null" signal per row. Only
    non-``available`` entries are retained to keep response size bounded.
    """
    (
        result,
        name,
        market,
        exchange,
        currency,
        market_cap_usd,
        adv_usd,
        institutional_ownership,
        insider_ownership,
        short_interest,
        growth_reporting_cadence,
        growth_metric_basis,
    ) = row

    joined = {
        "company_name": name,
        "market": market,
        "exchange": exchange,
        "currency": currency,
        "market_cap_usd": market_cap_usd,
        "adv_usd": adv_usd,
        "field_availability": build_row_field_availability(
            market=market,
            institutional_ownership=institutional_ownership,
            insider_ownership=insider_ownership,
            short_interest=short_interest,
            growth_metric_basis=growth_metric_basis,
            growth_reporting_cadence=growth_reporting_cadence,
        ),
        "growth_reporting_cadence": growth_reporting_cadence,
        "growth_metric_basis": growth_metric_basis,
    }
    return result, joined


# jsonb rejects \u0000 and lone surrogates, which details (json) stores, and
# PostgreSQL's -> and ->> then fail on that whole details document. The copy
# drops them, so filters and sorts read clean text and never parse that details.
_JSONB_REJECTS = re.compile(r"[\x00\ud800-\udfff]")


def _without_jsonb_rejects(value):
    if isinstance(value, str):
        return _JSONB_REJECTS.sub("", value)
    if isinstance(value, dict):
        return {_without_jsonb_rejects(k): _without_jsonb_rejects(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_without_jsonb_rejects(v) for v in value]
    return value


def _jsonb_safe_table_details(details):
    return _without_jsonb_rejects(table_details(details))


def _map_orchestrator_result(scan_id: str, symbol: str, raw: dict) -> dict:
    """Map a raw orchestrator result dict to ScanResult column values.

    This is a **pure function** — no DB queries, no side-effects.
    IBD/GICS classification lookups are *not* performed here; if needed
    the caller should pre-populate ``ibd_industry_group`` etc. in *raw*.
    """
    # Normalise numpy/pandas types to native Python before extraction.
    # Without this, numpy floats/ints from the ScanOrchestrator would
    # cause JSON serialization failures in the ``details`` column.
    raw = convert_numpy_types(raw)

    setup_engine = raw.get("setup_engine")
    if isinstance(setup_engine, dict):
        setup_engine = _normalize_legacy_setup_engine_payload(setup_engine)
        if setup_engine is not raw.get("setup_engine"):
            raw = {**raw, "setup_engine": setup_engine}
        validation_errors = validate_setup_engine_report_payload(setup_engine)
        if validation_errors:
            logger.warning(
                "%s setup_engine payload validation failed; dropping payload. errors=%s",
                symbol.upper(),
                validation_errors[:5],
            )
            raw = dict(raw)
            raw.pop("setup_engine", None)
            raw["setup_engine_validation_errors"] = validation_errors

    r: dict[str, Any] = {}

    r["scan_id"] = scan_id
    r["symbol"] = symbol.upper()

    # Scores
    r["composite_score"] = raw.get("composite_score", raw.get("minervini_score", 0))
    r["minervini_score"] = raw.get("minervini_score")
    r["canslim_score"] = raw.get("canslim_score")
    r["ipo_score"] = raw.get("ipo_score")
    r["custom_score"] = raw.get("custom_score")
    r["volume_breakthrough_score"] = raw.get("volume_breakthrough_score")

    # Rating (backward-compat fallback)
    rating = raw.get("rating")
    if not rating:
        passes = raw.get("passes_template", False)
        cs = r["composite_score"] or 0
        if passes and cs >= 80:
            rating = "Strong Buy"
        elif passes:
            rating = "Buy"
        elif cs >= 60:
            rating = "Watch"
        else:
            rating = "Pass"
    r["rating"] = rating

    # Price / volume / cap
    r["price"] = raw.get("current_price")
    r["volume"] = raw.get("avg_dollar_volume")
    r["market_cap"] = raw.get("market_cap")

    # Indexed technical fields
    r["stage"] = raw.get("stage")
    r["rs_rating"] = raw.get("rs_rating")
    r["rs_rating_1m"] = raw.get("rs_rating_1m")
    r["rs_rating_3m"] = raw.get("rs_rating_3m")
    r["rs_rating_12m"] = raw.get("rs_rating_12m")
    r["eps_growth_qq"] = raw.get("eps_growth_qq")
    r["sales_growth_qq"] = raw.get("sales_growth_qq")
    r["eps_growth_yy"] = raw.get("eps_growth_yy")
    r["sales_growth_yy"] = raw.get("sales_growth_yy")
    r["peg_ratio"] = raw.get("peg_ratio")
    r["adr_percent"] = raw.get("adr_percent")
    r["eps_rating"] = raw.get("eps_rating")
    r["ipo_date"] = raw.get("ipo_date")

    # Beta / Beta-Adjusted RS
    r["beta"] = raw.get("beta")
    r["beta_adj_rs"] = raw.get("beta_adj_rs")
    r["beta_adj_rs_1m"] = raw.get("beta_adj_rs_1m")
    r["beta_adj_rs_3m"] = raw.get("beta_adj_rs_3m")
    r["beta_adj_rs_12m"] = raw.get("beta_adj_rs_12m")

    # Sparklines
    r["rs_sparkline_data"] = raw.get("rs_sparkline_data")
    r["rs_trend"] = raw.get("rs_trend")
    r["rs_line_new_high"] = coerce_bool_or_false(raw.get("rs_line_new_high"))
    r["rs_line_new_high_before_price"] = coerce_bool_or_false(
        raw.get("rs_line_new_high_before_price")
    )
    r["rs_line_blue_dot_recent"] = coerce_bool_or_false(raw.get("rs_line_blue_dot_recent"))
    r["rs_line_new_high_date"] = raw.get("rs_line_new_high_date")
    r["price_sparkline_data"] = raw.get("price_sparkline_data")
    r["price_change_1d"] = raw.get("price_change_1d")
    r["price_trend"] = raw.get("price_trend")

    # Performance metrics
    r["perf_week"] = raw.get("perf_week")
    r["perf_month"] = raw.get("perf_month")
    r["perf_3m"] = raw.get("perf_3m")
    r["perf_6m"] = raw.get("perf_6m")

    # Episodic Pivot
    r["gap_percent"] = raw.get("gap_percent")
    r["volume_surge"] = raw.get("volume_surge")

    # EMA distances
    r["ema_10_distance"] = raw.get("ema_10_distance")
    r["ema_20_distance"] = raw.get("ema_20_distance")
    r["ema_50_distance"] = raw.get("ema_50_distance")

    # 52-week distances
    r["week_52_high_distance"] = raw.get("from_52w_high_pct")
    r["week_52_low_distance"] = raw.get("above_52w_low_pct")

    # IBD/GICS (caller may pre-populate in raw)
    r["ibd_industry_group"] = raw.get("ibd_industry_group")
    r["ibd_group_rank"] = raw.get("ibd_group_rank")
    r["gics_sector"] = raw.get("gics_sector")
    r["gics_industry"] = raw.get("gics_industry")

    # Full result dict stored as JSON
    r["details"] = raw

    return r


class SqlScanResultRepository(ScanResultRepository):
    """Persist and retrieve ScanResult rows via SQLAlchemy."""

    def __init__(
        self,
        session: Session,
        *,
        taxonomy_service: MarketTaxonomyService | None = None,
    ) -> None:
        self._session = session
        self._taxonomy_service = taxonomy_service or get_market_taxonomy_service()

    def bulk_insert(self, rows: list[dict]) -> int:
        # Last row wins: Postgres rejects an ON CONFLICT that hits one row twice.
        # Whatever writes details also writes the slim copy filters and sorts read.
        unique_rows = list({
            (row["scan_id"], row["symbol"]): (
                {**row, "table_details": _jsonb_safe_table_details(row["details"])}
                if "details" in row
                else row
            )
            for row in rows
        }.values())
        if not unique_rows:
            return 0
        insert = postgresql_insert if is_postgres(self._session) else sqlite_insert
        batches_by_shape: dict[frozenset[str], list[dict]] = {}
        for row in unique_rows:
            batches_by_shape.setdefault(frozenset(row), []).append(row)
        for keys, batch in batches_by_shape.items():
            # The Table, not the mapped class: an ORM bulk INSERT drops each
            # row's None keys and splits the chunk into one statement per
            # None pattern; Core sends it as one multi-row INSERT.
            statement = insert(ScanResult.__table__)
            update_cols = {
                column: statement.excluded[column]
                for column in keys
                if column not in ("scan_id", "symbol")
            }
            stmt = (
                statement.on_conflict_do_update(
                    index_elements=("scan_id", "symbol"),
                    set_=update_cols,
                )
                if update_cols
                else statement.on_conflict_do_nothing(
                    index_elements=("scan_id", "symbol"),
                )
            )
            self._session.execute(stmt, batch)
        return len(unique_rows)

    def persist_orchestrator_results(
        self, scan_id: str, results: list[tuple[str, dict]]
    ) -> int:
        if not results:
            return 0

        symbols = [symbol.upper() for symbol, _ in results]
        rs_identity_by_symbol = {
            symbol.upper(): identity
            for symbol, result in results
            if (identity := _rs_publication_identity(result)) is not None
        }
        enrichment = self._load_symbol_enrichment(
            symbols,
            rs_identity_by_symbol=rs_identity_by_symbol,
        )

        rows = [
            _map_orchestrator_result(
                scan_id,
                symbol,
                self._enrich_raw_result(symbol.upper(), result, enrichment),
            )
            for symbol, result in results
        ]
        return self.bulk_insert(rows)

    def _load_symbol_enrichment(
        self,
        symbols: list[str],
        *,
        ranking_date: date | None = None,
        rs_identity_by_symbol: dict[str, tuple[str, int | None]] | None = None,
    ) -> dict[str, dict[str, Any]]:
        """Load enrichment fields used by scan result persistence in bulk."""
        if not symbols:
            return {}

        unique_symbols = sorted(set(symbols))
        enrichment: dict[str, dict[str, Any]] = {
            s: {} for s in unique_symbols
        }

        fundamentals_rows = (
            self._session.query(
                StockFundamental.symbol,
                StockFundamental.eps_rating,
                StockFundamental.ipo_date,
                StockFundamental.sector,
                StockFundamental.industry,
            )
            .filter(StockFundamental.symbol.in_(unique_symbols))
            .all()
        )
        for row in fundamentals_rows:
            d = enrichment.setdefault(row.symbol, {})
            d["eps_rating"] = row.eps_rating
            d["ipo_date"] = row.ipo_date
            d["sector"] = row.sector
            d["industry"] = row.industry

        industry_rows = (
            self._session.query(
                StockIndustry.symbol,
                StockIndustry.sector,
                StockIndustry.industry,
            )
            .filter(StockIndustry.symbol.in_(unique_symbols))
            .all()
        )
        for row in industry_rows:
            d = enrichment.setdefault(row.symbol, {})
            # Only backfill missing values from stock_industry.
            if not d.get("sector"):
                d["sector"] = row.sector
            if not d.get("industry"):
                d["industry"] = row.industry

        universe_rows = (
            self._session.query(
                StockUniverse.symbol,
                StockUniverse.market,
                StockUniverse.exchange,
            )
            .filter(StockUniverse.symbol.in_(unique_symbols))
            .all()
        )
        for row in universe_rows:
            d = enrichment.setdefault(row.symbol, {})
            d["market"] = row.market
            d["exchange"] = row.exchange

        ibd_group_rows = (
            self._session.query(
                IBDIndustryGroup.symbol,
                IBDIndustryGroup.industry_group,
            )
            .filter(IBDIndustryGroup.symbol.in_(unique_symbols))
            .all()
        )
        for row in ibd_group_rows:
            d = enrichment.setdefault(row.symbol, {})
            d["ibd_industry_group"] = row.industry_group

        for symbol, d in enrichment.items():
            market = str(d.get("market") or "").strip().upper()
            if market in {"", "US"}:
                d.setdefault("market_themes", [])
                continue

            entry = self._taxonomy_service.get(
                symbol,
                market=market,
                exchange=d.get("exchange"),
            )
            if entry is None:
                d.setdefault("market_themes", [])
                continue

            if entry.industry_group:
                d["ibd_industry_group"] = entry.industry_group
            if entry.sector:
                d["sector"] = entry.sector
            if entry.industry:
                d["industry"] = entry.industry
            d["market_themes"] = entry.themes_list()

        rank_maps: dict[
            tuple[str, str, int | None, bool],
            dict[str, int],
        ] = {}
        rank_dates: dict[tuple[str, str, int | None, bool], date | None] = {}
        rank_identity_by_symbol: dict[
            str,
            tuple[str, str, int | None, bool],
        ] = {}
        requested_identities: set[tuple[str, str, int | None, bool]] = set()
        pinned_identities = rs_identity_by_symbol or {}
        for symbol, d in enrichment.items():
            if not d.get("ibd_industry_group"):
                continue
            market = str(d.get("market") or "US").strip().upper() or "US"
            pinned_identity = pinned_identities.get(symbol)
            if pinned_identity is None:
                rank_identity = (market, BALANCED_RS_FORMULA_VERSION, None, False)
            else:
                formula_version, market_rs_run_id = pinned_identity
                rank_identity = (
                    market,
                    formula_version,
                    market_rs_run_id,
                    True,
                )
            rank_identity_by_symbol[symbol] = rank_identity
            requested_identities.add(rank_identity)

        for rank_identity in requested_identities:
            market, formula_version, market_rs_run_id, is_pinned = rank_identity
            snapshot_date = ranking_date
            if snapshot_date is None:
                date_query = self._session.query(func.max(IBDGroupRank.date)).filter(
                    IBDGroupRank.market == market,
                    IBDGroupRank.rs_formula_version == formula_version,
                )
                if is_pinned:
                    date_query = date_query.filter(
                        IBDGroupRank.market_rs_run_id == market_rs_run_id,
                    )
                snapshot_date = date_query.scalar()
            rank_dates[rank_identity] = snapshot_date
            if snapshot_date is None:
                rank_maps[rank_identity] = {}
                continue
            rank_query = self._session.query(
                IBDGroupRank.industry_group,
                IBDGroupRank.rank,
            ).filter(
                IBDGroupRank.market == market,
                IBDGroupRank.date == snapshot_date,
                IBDGroupRank.rs_formula_version == formula_version,
            )
            if is_pinned:
                rank_query = rank_query.filter(
                    IBDGroupRank.market_rs_run_id == market_rs_run_id,
                )
            rank_maps[rank_identity] = dict(rank_query.all())

        for symbol, d in enrichment.items():
            group_name = d.get("ibd_industry_group")
            if not group_name:
                continue
            rank_identity = rank_identity_by_symbol[symbol]
            group_rank = rank_maps.get(rank_identity, {}).get(str(group_name))
            snapshot_date = rank_dates.get(rank_identity)
            d["ibd_group_rank"] = group_rank
            d["ibd_group_rank_date"] = (
                snapshot_date.isoformat()
                if group_rank is not None and snapshot_date is not None
                else None
            )

        return enrichment

    def backfill_ibd_metadata_for_scan(
        self,
        scan_id: str,
        *,
        ranking_date: date | None = None,
    ) -> dict[str, Any]:
        """Repair IBD classification/rank fields for an existing scan's rows."""
        rows = (
            self._session.query(ScanResult)
            .filter(ScanResult.scan_id == scan_id)
            .all()
        )
        if not rows:
            return {
                "scan_id": scan_id,
                "ranking_date": ranking_date.isoformat() if ranking_date else None,
                "total_rows": 0,
                "updated_rows": 0,
                "missing_industry_rows": 0,
                "missing_rank_rows": 0,
            }

        rs_identity_by_symbol = {
            row.symbol.upper(): identity
            for row in rows
            if (identity := _rs_publication_identity(dict(row.details or {})))
            is not None
        }
        enrichment = self._load_symbol_enrichment(
            [row.symbol for row in rows],
            ranking_date=ranking_date,
            rs_identity_by_symbol=rs_identity_by_symbol,
        )
        updated_rows = 0
        missing_industry_rows = 0
        missing_rank_rows = 0

        for row in rows:
            meta = enrichment.get(row.symbol, {})
            industry_group = meta.get("ibd_industry_group")
            group_rank = meta.get("ibd_group_rank")
            group_rank_date = meta.get("ibd_group_rank_date")
            if industry_group is None:
                missing_industry_rows += 1
            elif group_rank is None:
                missing_rank_rows += 1

            details = dict(row.details or {})
            if (
                row.ibd_industry_group != industry_group
                or row.ibd_group_rank != group_rank
                or details.get("ibd_group_rank_date") != group_rank_date
            ):
                row.ibd_industry_group = industry_group
                row.ibd_group_rank = group_rank
                details["ibd_industry_group"] = industry_group
                details["ibd_group_rank"] = group_rank
                details["ibd_group_rank_date"] = group_rank_date
                row.details = details
                row.table_details = _jsonb_safe_table_details(details)
                updated_rows += 1

        self._session.flush()
        return {
            "scan_id": scan_id,
            "ranking_date": ranking_date.isoformat() if ranking_date else None,
            "total_rows": len(rows),
            "updated_rows": updated_rows,
            "missing_industry_rows": missing_industry_rows,
            "missing_rank_rows": missing_rank_rows,
        }

    def _enrich_raw_result(
        self,
        symbol: str,
        raw: dict[str, Any],
        enrichment: dict[str, dict[str, Any]],
    ) -> dict[str, Any]:
        """Backfill missing classification/fundamental keys before persistence."""
        enriched = dict(raw)
        meta = enrichment.get(symbol, {})

        if enriched.get("eps_rating") is None and meta.get("eps_rating") is not None:
            enriched["eps_rating"] = meta["eps_rating"]

        if not enriched.get("ipo_date"):
            if meta.get("ipo_date"):
                enriched["ipo_date"] = _to_iso_date(meta["ipo_date"])
            else:
                ipo_from_screener = (
                    (
                        enriched.get("details", {})
                        .get("screeners", {})
                        .get("ipo", {})
                        .get("details", {})
                        .get("ipo_date")
                    )
                    if isinstance(enriched.get("details"), dict)
                    else None
                )
                if ipo_from_screener:
                    enriched["ipo_date"] = _to_iso_date(ipo_from_screener)

        normalized_market = str(meta.get("market") or "").strip().upper()
        should_override_sector = normalized_market not in {"", "US"} and meta.get("sector")
        should_override_industry = normalized_market not in {"", "US"} and meta.get("industry")

        if should_override_sector and enriched.get("gics_sector") != meta.get("sector"):
            enriched["gics_sector"] = meta["sector"]
        elif not enriched.get("gics_sector") and meta.get("sector"):
            enriched["gics_sector"] = meta["sector"]
        if should_override_industry and enriched.get("gics_industry") != meta.get("industry"):
            enriched["gics_industry"] = meta["industry"]
        elif not enriched.get("gics_industry") and meta.get("industry"):
            enriched["gics_industry"] = meta["industry"]

        should_override_industry_group = (
            normalized_market not in {"", "US"} and meta.get("ibd_industry_group")
        )
        should_override_group_rank = (
            normalized_market not in {"", "US"} and meta.get("ibd_group_rank") is not None
        )

        if should_override_industry_group and enriched.get("ibd_industry_group") != meta.get("ibd_industry_group"):
            enriched["ibd_industry_group"] = meta["ibd_industry_group"]
        elif not enriched.get("ibd_industry_group") and meta.get("ibd_industry_group"):
            enriched["ibd_industry_group"] = meta["ibd_industry_group"]
        if should_override_group_rank and enriched.get("ibd_group_rank") != meta.get("ibd_group_rank"):
            enriched["ibd_group_rank"] = meta["ibd_group_rank"]
        elif (
            enriched.get("ibd_group_rank") is None
            and meta.get("ibd_group_rank") is not None
        ):
            enriched["ibd_group_rank"] = meta["ibd_group_rank"]
        if (
            enriched.get("ibd_group_rank") is not None
            and enriched.get("ibd_group_rank") == meta.get("ibd_group_rank")
            and not enriched.get("ibd_group_rank_date")
            and meta.get("ibd_group_rank_date")
        ):
            enriched["ibd_group_rank_date"] = meta["ibd_group_rank_date"]
        if "market_themes" not in enriched:
            enriched["market_themes"] = normalize_string_list(meta.get("market_themes"))

        return enriched

    def count_by_scan_id(self, scan_id: str) -> int:
        return (
            self._session.query(func.count(ScanResult.id))
            .filter(ScanResult.scan_id == scan_id)
            .scalar()
            or 0
        )

    def list_symbols_by_scan_id(self, scan_id: str) -> frozenset[str]:
        rows = self._session.query(ScanResult.symbol).filter(ScanResult.scan_id == scan_id)
        return frozenset(symbol.upper() for (symbol,) in rows)

    def count_passed_by_scan_id(self, scan_id: str) -> int:
        query = self._session.query(func.count(ScanResult.id)).filter(
            ScanResult.scan_id == scan_id
        )
        passes = FilterExpression(
            required_conditions=(BooleanFilter("passes_template", True),)
        )
        return apply_filter_expression(query, passes).scalar() or 0

    def list_rs_audits_by_scan_id(
        self,
        scan_id: str,
    ) -> tuple[ScanResultRsAudit, ...]:
        # ->> yields text (or a bare SQLite scalar), not JSON to decode.
        rows = self._session.query(
            ScanResult.symbol,
            type_coerce(json_text(ScanResult.details, ("rs_formula_version",)), String),
            type_coerce(json_text(ScanResult.details, ("market_rs_run_id",)), String),
        ).filter(ScanResult.scan_id == scan_id)
        return tuple(
            ScanResultRsAudit.from_payload(
                symbol,
                {"rs_formula_version": formula_version, "market_rs_run_id": run_id},
            )
            for symbol, formula_version, run_id in rows
        )

    def query(
        self,
        scan_id: str,
        spec: QuerySpec,
        *,
        include_sparklines: bool = True,
        include_setup_payload: bool = True,
        include_counts: bool = True,
    ) -> ResultPage:
        q = _scan_results_query(self._session, scan_id)
        q = apply_filter_expression(q, spec.expression)

        rows, total = apply_sort_and_paginate(
            q, spec.sort, spec.page, include_total=include_counts
        )

        items = tuple(
            _map_row_to_domain(
                *_unpack_joined_row(row),
                include_sparklines=include_sparklines,
                include_setup_payload=include_setup_payload,
            )
            for row in rows
        )

        return ResultPage(
            items=items,
            total=total,
            page=spec.page.page,
            per_page=spec.page.per_page,
        )

    def query_symbols(
        self,
        scan_id: str,
        expression: FilterExpression,
        sort: SortSpec,
        *,
        page: PageSpec | None = None,
    ) -> tuple[tuple[str, ...], int]:
        """Return filtered/sorted symbols for navigation."""
        q = _scan_results_symbol_query(self._session, scan_id)
        q = apply_filter_expression(q, expression)

        if page is None:
            rows = apply_sort_all(q, sort)
            symbols = tuple(symbol for (symbol,) in rows)
            return symbols, len(symbols)

        rows, total = apply_sort_and_paginate(q, sort, page)
        symbols = tuple(symbol for (symbol,) in rows)
        return symbols, total

    def query_all(
        self,
        scan_id: str,
        expression: FilterExpression,
        sort: SortSpec,
        *,
        include_sparklines: bool = False,
    ) -> tuple[ScanResultItemDomain, ...]:
        q = _scan_results_query(self._session, scan_id)
        q = apply_filter_expression(q, expression)
        rows = apply_sort_all(q, sort)
        return tuple(
            _map_row_to_domain(
                *_unpack_joined_row(row),
                include_sparklines=include_sparklines,
            )
            for row in rows
        )

    def get_by_symbol(
        self,
        scan_id: str,
        symbol: str,
        *,
        include_setup_payload: bool = True,
    ) -> ScanResultItemDomain | None:
        """Return a single result by scan_id + symbol, or None."""
        row = (
            _scan_results_query(self._session, scan_id)
            .filter(ScanResult.symbol == symbol)
            .first()
        )
        if row is None:
            return None
        return _map_row_to_domain(
            *_unpack_joined_row(row),
            include_sparklines=True,
            include_setup_payload=include_setup_payload,
        )

    def get_by_symbols(
        self, scan_id: str, symbols: Sequence[str]
    ) -> dict[str, ScanResultItemDomain]:
        """The scan's rows for ``symbols`` in one query, keyed by stored symbol."""
        unique_symbols = {
            symbol.strip().upper()
            for symbol in symbols
            if symbol and symbol.strip()
        }
        if not unique_symbols:
            return {}
        rows = (
            _scan_results_query(self._session, scan_id)
            .filter(ScanResult.symbol.in_(unique_symbols))
            .all()
        )
        items = (
            _map_row_to_domain(
                *_unpack_joined_row(row),
                include_sparklines=False,
                include_setup_payload=False,
            )
            for row in rows
        )
        return {item.symbol: item for item in items}

    def get_peers_by_industry(
        self, scan_id: str, ibd_industry_group: str
    ) -> tuple[ScanResultItemDomain, ...]:
        rows = (
            _scan_results_query(self._session, scan_id)
            .filter(ScanResult.ibd_industry_group == ibd_industry_group)
            .order_by(*composite_rank_order(ScanResult))
            .all()
        )
        return tuple(
            _map_row_to_domain(*_unpack_joined_row(row), include_sparklines=True)
            for row in rows
        )

    def get_peers_by_sector(
        self, scan_id: str, gics_sector: str
    ) -> tuple[ScanResultItemDomain, ...]:
        rows = (
            _scan_results_query(self._session, scan_id)
            .filter(ScanResult.gics_sector == gics_sector)
            .order_by(*composite_rank_order(ScanResult))
            .all()
        )
        return tuple(
            _map_row_to_domain(*_unpack_joined_row(row), include_sparklines=True)
            for row in rows
        )

    def get_details_by_symbol(
        self, scan_id: str, symbol: str
    ) -> dict | None:
        """Return the raw details JSON blob for a single result, or None."""
        row = (
            self._session.query(ScanResult.details)
            .filter(ScanResult.scan_id == scan_id, ScanResult.symbol == symbol)
            .first()
        )
        return row[0] if row else None

    def get_setup_payload(self, scan_id: str, symbol: str) -> dict | None:
        """Return setup-engine explain payload for a symbol, or None if missing."""
        row = (
            self._session.query(ScanResult.details)
            .filter(ScanResult.scan_id == scan_id, ScanResult.symbol == symbol)
            .first()
        )
        if not row:
            return None

        details = row[0] if isinstance(row[0], dict) else {}
        se_data = details.get("setup_engine") if isinstance(details, dict) else None
        se_data = se_data if isinstance(se_data, dict) else {}
        return {
            "se_explain": se_data.get("explain"),
            "se_candidates": se_data.get("candidates"),
        }

    def get_filter_options(self, scan_id: str) -> FilterOptions:
        """Query distinct categorical values for filter dropdowns."""

        def _distinct_non_empty(column):
            """Return sorted unique non-null, non-empty values for *column*."""
            rows = (
                self._session.query(column)
                .filter(
                    ScanResult.scan_id == scan_id,
                    column.isnot(None),
                    column != "",
                )
                .distinct()
                .all()
            )
            return tuple(sorted(v for (v,) in rows if v))

        return FilterOptions(
            ibd_industries=_distinct_non_empty(ScanResult.ibd_industry_group),
            gics_sectors=_distinct_non_empty(ScanResult.gics_sector),
            ratings=_distinct_non_empty(ScanResult.rating),
        )


def _map_row_to_domain(
    result: ScanResult,
    joined: dict[str, Any],
    include_sparklines: bool,
    *,
    include_setup_payload: bool = True,
) -> ScanResultItemDomain:
    """Map a ScanResult ORM row to a domain value object.

    ``joined`` carries fields from the ``StockUniverse`` and
    ``StockFundamental`` outer joins (see ``_unpack_joined_row``):
    company_name, market, exchange, currency, market_cap_usd, adv_usd.
    """
    details = result.details or {}

    extended: dict[str, Any] = {
        "company_name": joined.get("company_name"),
        "market": joined.get("market"),
        "exchange": joined.get("exchange"),
        "currency": joined.get("currency"),
        "market_cap_usd": joined.get("market_cap_usd"),
        "adv_usd": joined.get("adv_usd"),
        "field_availability": joined.get("field_availability"),
        "growth_reporting_cadence": joined.get("growth_reporting_cadence"),
        "growth_metric_basis": joined.get("growth_metric_basis"),
        "correction_survivor": details.get("correction_survivor"),
        "resilience_score": details.get("resilience_score"),
        "action_state": details.get("action_state"),
        "opportunity_state": details.get("opportunity_state"),
        "minervini_score": result.minervini_score,
        "minervini_rating": details.get("minervini_rating"),
        "canslim_score": result.canslim_score,
        "canslim_rating": details.get("canslim_rating"),
        "ipo_score": result.ipo_score,
        "custom_score": result.custom_score,
        "volume_breakthrough_score": result.volume_breakthrough_score,
        "volume_breakthrough_rating": details.get("volume_breakthrough_rating"),
        "rs_rating": result.rs_rating,
        "rs_rating_1m": result.rs_rating_1m,
        "rs_rating_3m": result.rs_rating_3m,
        "rs_rating_12m": result.rs_rating_12m,
        "stage": result.stage,
        "stage_name": details.get("stage_name"),
        "volume": result.volume,
        "market_cap": result.market_cap,
        "ma_alignment": details.get("ma_alignment"),
        "vcp_detected": details.get("vcp_detected"),
        "vcp_num_bases": vcp_num_bases_from_details(details),
        "vcp_score": details.get("vcp_score"),
        "vcp_pivot": details.get("vcp_pivot"),
        "vcp_ready_for_breakout": details.get("vcp_ready_for_breakout"),
        "vcp_contraction_ratio": details.get("vcp_contraction_ratio"),
        "vcp_atr_score": details.get("vcp_atr_score"),
        "passes_template": details.get("passes_template"),
        "adr_percent": result.adr_percent,
        "eps_growth_qq": result.eps_growth_qq,
        "sales_growth_qq": result.sales_growth_qq,
        "eps_growth_yy": result.eps_growth_yy,
        "sales_growth_yy": result.sales_growth_yy,
        "peg_ratio": result.peg_ratio,
        "eps_rating": result.eps_rating,
        "ibd_industry_group": result.ibd_industry_group,
        "ibd_group_rank": result.ibd_group_rank,
        "ibd_group_rank_date": details.get("ibd_group_rank_date"),
        "market_themes": normalize_string_list(details.get("market_themes")),
        "gics_sector": result.gics_sector,
        "gics_industry": result.gics_industry,
        "rs_sparkline_data": result.rs_sparkline_data if include_sparklines else None,
        "rs_trend": result.rs_trend,
        "rs_line_new_high": result.rs_line_new_high,
        "rs_line_new_high_before_price": result.rs_line_new_high_before_price,
        "rs_line_blue_dot_recent": result.rs_line_blue_dot_recent,
        "rs_line_new_high_date": result.rs_line_new_high_date,
        "price_sparkline_data": result.price_sparkline_data if include_sparklines else None,
        "price_change_1d": result.price_change_1d,
        "price_trend": result.price_trend,
        "ipo_date": result.ipo_date,
        "beta": result.beta,
        "beta_adj_rs": result.beta_adj_rs,
        "beta_adj_rs_1m": result.beta_adj_rs_1m,
        "beta_adj_rs_3m": result.beta_adj_rs_3m,
        "beta_adj_rs_12m": result.beta_adj_rs_12m,
        "perf_week": result.perf_week,
        "perf_month": result.perf_month,
        "perf_3m": result.perf_3m,
        "perf_6m": result.perf_6m,
        "gap_percent": result.gap_percent,
        "volume_surge": result.volume_surge,
        "pocket_pivot": details.get("pocket_pivot"),
        "power_trend": details.get("power_trend"),
        "ema_10_distance": result.ema_10_distance,
        "ema_20_distance": result.ema_20_distance,
        "ema_50_distance": result.ema_50_distance,
        "week_52_high_distance": result.week_52_high_distance,
        "week_52_low_distance": result.week_52_low_distance,
    }

    # Setup Engine fields (extracted from details JSON blob)
    se_data = details.get("setup_engine", {}) or {}
    extended["se_setup_score"] = se_data.get("setup_score")
    extended["se_pattern_primary"] = se_data.get("pattern_primary")
    extended["se_distance_to_pivot_pct"] = se_data.get("distance_to_pivot_pct")
    extended["se_in_early_zone"] = se_data.get("in_early_zone")
    extended["se_extended_from_pivot"] = se_data.get("extended_from_pivot")
    extended["se_base_length_weeks"] = se_data.get("base_length_weeks")
    extended["se_base_depth_pct"] = se_data.get("base_depth_pct")
    extended["se_support_tests_count"] = se_data.get("support_tests_count")
    extended["se_tight_closes_count"] = se_data.get("tight_closes_count")
    extended["se_bb_width_pctile_252"] = se_data.get("bb_width_pctile_252")
    extended["se_bb_squeeze"] = se_data.get("bb_squeeze")
    extended["se_volume_vs_50d"] = se_data.get("volume_vs_50d")
    extended["se_up_down_volume_ratio_10d"] = se_data.get("up_down_volume_ratio_10d")
    extended["se_quiet_days_10d"] = se_data.get("quiet_days_10d")
    extended["se_rs_line_new_high"] = se_data.get("rs_line_new_high")
    extended["se_rs_line_blue_dot"] = se_data.get("rs_line_blue_dot")
    extended["se_pivot_price"] = se_data.get("pivot_price")
    extended["se_setup_ready"] = se_data.get("setup_ready")

    # Additional SE fields for explain drawer
    extended["se_quality_score"] = se_data.get("quality_score")
    extended["se_readiness_score"] = se_data.get("readiness_score")
    extended["se_pattern_confidence"] = se_data.get("pattern_confidence")
    extended["se_pivot_type"] = se_data.get("pivot_type")
    extended["se_pivot_date"] = se_data.get("pivot_date")
    extended["se_timeframe"] = se_data.get("timeframe")
    extended["se_atr14_pct"] = se_data.get("atr14_pct")
    extended["se_atr14_pct_trend"] = se_data.get("atr14_pct_trend")
    extended["se_bb_width_pct"] = se_data.get("bb_width_pct")
    extended["se_rs"] = se_data.get("rs")
    extended["se_rs_vs_spy_65d"] = se_data.get("rs_vs_spy_65d")
    extended["se_rs_vs_spy_trend_20d"] = se_data.get("rs_vs_spy_trend_20d")
    extended["data_status"] = details.get("data_status")
    extended["is_scannable"] = details.get("is_scannable")
    extended["scan_mode"] = details.get("scan_mode")
    extended["history_bars"] = details.get("history_bars")
    extended["applicable_screeners"] = details.get("applicable_screeners")
    extended["unavailable_screeners"] = details.get("unavailable_screeners")
    extended["composite_reason"] = details.get("composite_reason")
    extended["ipo_bonus"] = details.get("ipo_bonus")
    if include_setup_payload:
        extended["se_explain"] = se_data.get("explain")
        extended["se_candidates"] = se_data.get("candidates")

    # Clamp score to 0-100 to satisfy domain invariant; legacy data may exceed.
    raw_score = result.composite_score
    clamped_score = (
        None if raw_score is None else max(0.0, min(100.0, float(raw_score)))
    )

    return ScanResultItemDomain(
        symbol=result.symbol,
        composite_score=clamped_score,
        rating=result.rating or "Pass",
        current_price=result.price,
        screener_outputs={},  # not populated for list queries
        screeners_run=details.get("screeners_run", []),
        composite_method=details.get("composite_method", "weighted_average"),
        screeners_passed=details.get("screeners_passed", 0),
        screeners_total=details.get("screeners_total", 0),
        extended_fields=extended,
    )


def _to_iso_date(value: Any) -> str | None:
    """Normalize date-like values to YYYY-MM-DD strings."""
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.date().isoformat()
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, str):
        return value
    return str(value)

"""SQLAlchemy implementation of FeatureStoreRepository."""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from sqlalchemy import Text, case, cast, exists, func, text, type_coerce
from sqlalchemy.dialects.postgresql import JSONB, array
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from app.domain.common.errors import EntityNotFoundError
from app.domain.common.query import (
    FilterSpec,
    PageSpec,
    SortSpec,
)
from app.domain.feature_store.models import (
    INT_TO_RATING,
    FeaturePage,
    FeatureRow,
    FeatureRowWrite,
)
from app.domain.feature_store.ports import FeatureStoreRepository
from app.domain.feature_store.quality import DQInputs
from app.domain.scanning.filter_expression_model import FilterExpression, QuerySpec
from app.domain.scanning.models import FilterOptions, ResultPage, ScanResultItemDomain
from app.infra.db.composite_rank import composite_rank_order
from app.infra.db.models.feature_store import (
    FeatureRun,
    FeatureRunPointer,
    FeatureRunUniverseSymbol,
    StockFeatureDaily,
    castable_details,
    derived_details_columns,
)
from app.infra.db.portability import dialect_name, is_postgres, json_text
from app.infra.query.feature_store_query import (
    DetailsLevel,
    apply_filter_expression,
    apply_filters,
    apply_sort_all,
    apply_sort_and_paginate,
)
from app.infra.serialization import (
    coerce_bool_or_false,
    convert_numpy_types,
    normalize_string_list,
    vcp_num_bases_from_details,
)
from app.models.stock import StockFundamental
from app.models.stock_universe import StockUniverse
from app.services.growth_cadence_service import build_row_field_availability

logger = logging.getLogger(__name__)

_BATCH_SIZE = 500
# Below PostgreSQL's default 1s deadlock_timeout so a publish-time ANALYZE
# backs off instead of cancelling an in-progress autovacuum on the table.
_PLANNER_STATS_LOCK_TIMEOUT = "900ms"
_PLANNER_STATS_STATEMENT_TIMEOUT = "30s"
_ANALYZE_RUN_ID_SQL = text("ANALYZE stock_feature_daily (run_id)")
_SET_LOCK_TIMEOUT_SQL = text(f"SET LOCAL lock_timeout = '{_PLANNER_STATS_LOCK_TIMEOUT}'")
_SET_STATEMENT_TIMEOUT_SQL = text(
    f"SET LOCAL statement_timeout = '{_PLANNER_STATS_STATEMENT_TIMEOUT}'"
)

_FEATURE_JOINED_COLUMNS = (
    StockUniverse.name,
    StockUniverse.market,
    StockUniverse.exchange,
    StockUniverse.currency,
    StockFundamental.market_cap_usd,
    StockFundamental.adv_usd,
    StockFundamental.institutional_ownership,
    StockFundamental.insider_ownership,
    StockFundamental.short_interest,
    StockFundamental.growth_reporting_cadence,
    StockFundamental.growth_metric_basis,
)


@dataclass(frozen=True)
class _ProjectedFeatureRow:
    run_id: int
    symbol: str
    as_of_date: Any
    composite_score: Any
    overall_rating: Any
    passes_count: Any
    rs_line_new_high: Any
    rs_line_new_high_before_price: Any
    rs_line_blue_dot_recent: Any
    rs_line_new_high_date: Any
    details_json: Any


_PROJECTED_FEATURE_FIELD_COUNT = len(_ProjectedFeatureRow.__dataclass_fields__)


def _feature_results_query(session: Session, run_id: int):
    """Base feature-store query joining market-identity + USD-normalised fields.

    Mirrors ``_scan_results_query`` in scan_result_repo so feature-store-backed
    scans expose the same `market`, `exchange`, `currency`, `market_cap_usd`,
    and `adv_usd` columns to filtering, sorting, and HTTP serialisation. The
    symbol-only variant is ``_feature_results_symbol_query``.
    """
    return (
        session.query(
            StockFeatureDaily,
            *_FEATURE_JOINED_COLUMNS,
        )
        .outerjoin(StockUniverse, StockFeatureDaily.symbol == StockUniverse.symbol)
        .outerjoin(StockFundamental, StockFeatureDaily.symbol == StockFundamental.symbol)
        .filter(StockFeatureDaily.run_id == run_id)
    )


def _feature_results_without_setup_payload_query(
    session: Session, run_id: int, *, table_details: bool
):
    """Project details_json without setup explain/candidate blobs.

    Reads the stored copy when every row has one. Otherwise strips in SQL,
    which runs per returned row: fine for export, wrong below a page's Sort.
    """
    details = (
        StockFeatureDaily.table_details_json
        if table_details
        else _details_without_setup_payload(session)
    )
    return (
        session.query(
            StockFeatureDaily.run_id,
            StockFeatureDaily.symbol,
            StockFeatureDaily.as_of_date,
            StockFeatureDaily.composite_score,
            StockFeatureDaily.overall_rating,
            StockFeatureDaily.passes_count,
            StockFeatureDaily.rs_line_new_high,
            StockFeatureDaily.rs_line_new_high_before_price,
            StockFeatureDaily.rs_line_blue_dot_recent,
            StockFeatureDaily.rs_line_new_high_date,
            details.label("details_json"),
            *_FEATURE_JOINED_COLUMNS,
        )
        .outerjoin(StockUniverse, StockFeatureDaily.symbol == StockUniverse.symbol)
        .outerjoin(StockFundamental, StockFeatureDaily.symbol == StockFundamental.symbol)
        .filter(StockFeatureDaily.run_id == run_id)
    )


def _details_without_setup_payload(session: Session):
    column = StockFeatureDaily.details_json
    if is_postgres(session):
        return (
            cast(column, JSONB)
            .op("#-")(array(["setup_engine", "explain"]))
            .op("#-")(array(["setup_engine", "candidates"]))
        )
    if dialect_name(session) == "sqlite":
        return type_coerce(
            func.json_remove(
                column,
                "$.setup_engine.explain",
                "$.setup_engine.candidates",
            ),
            column.type,
        )
    return column


def _feature_results_symbol_query(session: Session, run_id: int):
    """Symbol-only variant of ``_feature_results_query`` (see analogous helper
    in scan_result_repo for rationale)."""
    return (
        session.query(StockFeatureDaily.symbol)
        .outerjoin(StockUniverse, StockFeatureDaily.symbol == StockUniverse.symbol)
        .outerjoin(StockFundamental, StockFeatureDaily.symbol == StockFundamental.symbol)
        .filter(StockFeatureDaily.run_id == run_id)
    )


def _unpack_feature_joined_row(row) -> tuple[Any, dict[str, Any]]:
    """Split a ``_feature_results_query`` row into the ORM row + joined fields.

    Computes the merged ``field_availability`` dict (ownership/sentiment +
    growth-cadence fallback) analogously to ``_unpack_joined_row`` in
    scan_result_repo, so feature-store-backed and legacy-table scans expose
    the same transparency signal.
    """
    values = tuple(row)
    if len(values) == _PROJECTED_FEATURE_FIELD_COUNT + len(_FEATURE_JOINED_COLUMNS):
        feature_row = _ProjectedFeatureRow(
            *values[:_PROJECTED_FEATURE_FIELD_COUNT]
        )
        joined_values = values[_PROJECTED_FEATURE_FIELD_COUNT:]
    else:
        feature_row = values[0]
        joined_values = values[1:]

    (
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
    ) = joined_values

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
    return feature_row, joined


def _coerce_details_dict(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return {}
        return parsed if isinstance(parsed, dict) else {}
    return {}


def _upsert_stmt(session: Session, values: list[dict[str, Any]]):
    stmt = pg_insert(StockFeatureDaily).values(values)
    return stmt.on_conflict_do_update(
        index_elements=["run_id", "symbol"],
        set_={
            "as_of_date": stmt.excluded.as_of_date,
            "composite_score": stmt.excluded.composite_score,
            "overall_rating": stmt.excluded.overall_rating,
            "passes_count": stmt.excluded.passes_count,
            "rs_line_new_high": stmt.excluded.rs_line_new_high,
            "rs_line_new_high_before_price": stmt.excluded.rs_line_new_high_before_price,
            "rs_line_blue_dot_recent": stmt.excluded.rs_line_blue_dot_recent,
            "rs_line_new_high_date": stmt.excluded.rs_line_new_high_date,
            "details_json": stmt.excluded.details_json,
            **{
                column: stmt.excluded[column]
                for column in derived_details_columns(None)
            },
        },
    )


def _snapshot_row_values(run_id: int, row: FeatureRowWrite) -> dict[str, Any]:
    details = castable_details(convert_numpy_types(row.details) or {})
    return {
        "run_id": run_id,
        "symbol": row.symbol,
        "as_of_date": row.as_of_date,
        "composite_score": convert_numpy_types(row.composite_score),
        "overall_rating": convert_numpy_types(row.overall_rating),
        "passes_count": convert_numpy_types(row.passes_count),
        "rs_line_new_high": coerce_bool_or_false(details.get("rs_line_new_high")),
        "rs_line_new_high_before_price": coerce_bool_or_false(
            details.get("rs_line_new_high_before_price")
        ),
        "rs_line_blue_dot_recent": coerce_bool_or_false(details.get("rs_line_blue_dot_recent")),
        "rs_line_new_high_date": details.get("rs_line_new_high_date"),
        "details_json": details,
        **derived_details_columns(details),
    }


class SqlFeatureStoreRepository(FeatureStoreRepository):
    """Persist and query per-symbol feature rows via SQLAlchemy."""

    def __init__(self, session: Session) -> None:
        self._session = session
        # ``_require_run`` results for published runs probed in this session.
        self._published_levels: dict[int, DetailsLevel] = {}

    def upsert_snapshot_rows(
        self,
        run_id: int,
        rows: Sequence[FeatureRowWrite],
    ) -> int:
        if not rows:
            return 0
        self._published_levels.pop(run_id, None)

        count = 0
        for i in range(0, len(rows), _BATCH_SIZE):
            batch = rows[i : i + _BATCH_SIZE]
            values = [_snapshot_row_values(run_id, row) for row in batch]
            stmt = _upsert_stmt(self._session, values)
            self._session.execute(stmt)
            count += len(batch)

        self._session.flush()
        return count

    def save_run_universe_symbols(
        self,
        run_id: int,
        symbols: Sequence[str],
    ) -> None:
        if not symbols:
            return

        for i in range(0, len(symbols), _BATCH_SIZE):
            batch = symbols[i : i + _BATCH_SIZE]
            objects = [
                FeatureRunUniverseSymbol(run_id=run_id, symbol=s) for s in batch
            ]
            self._session.bulk_save_objects(objects)

        self._session.flush()

    def count_by_run_id(self, run_id: int) -> int:
        return (
            self._session.query(func.count(StockFeatureDaily.symbol))
            .filter(StockFeatureDaily.run_id == run_id)
            .scalar()
            or 0
        )

    def query_latest(
        self,
        filters=None,
        sort=None,
        page=None,
    ) -> FeaturePage:
        p = page or PageSpec()
        pointer = (
            self._session.query(FeatureRunPointer)
            .filter(FeatureRunPointer.key == "latest_published")
            .first()
        )
        if pointer is None:
            return FeaturePage(items=(), total=0, page=p.page, per_page=p.per_page)

        return self._query_features(
            pointer.run_id,
            filters or FilterSpec(),
            sort or SortSpec(),
            p,
        )

    def query_run(
        self,
        run_id: int,
        filters=None,
        sort=None,
        page=None,
    ) -> FeaturePage:
        return self._query_features(
            run_id,
            filters or FilterSpec(),
            sort or SortSpec(),
            page or PageSpec(),
        )

    def get_run_dq_inputs(self, run_id: int) -> DQInputs:
        row_count, null_count, mean_score = (
            self._session.query(
                func.count(StockFeatureDaily.symbol),
                func.sum(
                    case(
                        (StockFeatureDaily.composite_score.is_(None), 1),
                        else_=0,
                    )
                ),
                func.avg(StockFeatureDaily.composite_score),
            )
            .filter(StockFeatureDaily.run_id == run_id)
            .one()
        )
        result_symbols = tuple(
            symbol
            for (symbol,) in (
                self._session.query(StockFeatureDaily.symbol)
                .filter(StockFeatureDaily.run_id == run_id)
                .all()
            )
        )
        distinct_rating_count = (
            self._session.query(func.count(func.distinct(StockFeatureDaily.overall_rating)))
            .filter(
                StockFeatureDaily.run_id == run_id,
                StockFeatureDaily.overall_rating.isnot(None),
            )
            .scalar()
        )
        universe_symbols = tuple(
            symbol
            for (symbol,) in (
                self._session.query(FeatureRunUniverseSymbol.symbol)
                .filter(FeatureRunUniverseSymbol.run_id == run_id)
                .all()
            )
        )

        return DQInputs(
            expected_row_count=len(universe_symbols),
            actual_row_count=int(row_count or 0),
            null_score_count=int(null_count or 0),
            total_row_count=int(row_count or 0),
            score_mean=float(mean_score) if mean_score is not None else None,
            distinct_rating_count=int(distinct_rating_count or 0),
            universe_symbols=universe_symbols,
            result_symbols=result_symbols,
        )

    # -- Private helpers ---------------------------------------------------

    def _require_run(self, run_id: int) -> DetailsLevel:
        """Raise unless the run exists; return what every row of it carries.

        Rows written before 20261011_0064 have no ``table_details_json`` and
        rows before 20261013_0066 no hot typed columns. A filter over either
        would silently miss such rows, so a run reads them only when every row
        carries them. The probes check NULL flags only, not the blobs, and ride
        on the run lookup so they cost no extra round trip.

        The probes still scan the whole run, so a published run's answer is
        kept for the rest of the session: its rows no longer change.
        """
        cached = self._published_levels.get(run_id)
        if cached is not None:
            return cached

        def missing(column):
            return exists().where(
                StockFeatureDaily.run_id == run_id,
                column.is_(None),
                StockFeatureDaily.details_json.isnot(None),
            )

        found = (
            self._session.query(
                FeatureRun.status,
                ~missing(StockFeatureDaily.table_details_json),
                ~missing(StockFeatureDaily.hot_fields_stored),
            )
            .filter(FeatureRun.id == run_id)
            .first()
        )
        if found is None:
            raise EntityNotFoundError("FeatureRun", run_id)
        status, table_ready, typed_ready = found
        if not table_ready:
            level = DetailsLevel.LEGACY
        else:
            level = DetailsLevel.TYPED if typed_ready else DetailsLevel.TABLE
        if status == "published":
            self._published_levels[run_id] = level
        return level

    def _details_field(self, level: DetailsLevel, field: str):
        """``field`` of each row's details, from the cheapest source at ``level``."""
        if level == DetailsLevel.TYPED:
            return getattr(StockFeatureDaily, field)
        column = (
            StockFeatureDaily.table_details_json
            if level == DetailsLevel.TABLE
            else StockFeatureDaily.details_json
        )
        return json_text(column, (field,), bind_or_session=self._session)

    def _query_features(
        self,
        run_id: int,
        filters: FilterSpec,
        sort: SortSpec,
        page: PageSpec,
    ) -> FeaturePage:
        """Build and execute a filtered, sorted, paginated feature query.

        Applies the StockUniverse + StockFundamental outer joins so the
        joined-column entries in ``feature_store_query._FIELD_BINDINGS``
        (market, exchange, currency, market_cap_usd, adv_usd) resolve to
        valid SQL even though FeaturePage rows don't surface those columns.
        Without the joins, a filter referencing them would produce broken
        SQL or silently drop.
        """
        ready = self._require_run(run_id)
        q = (
            self._session.query(StockFeatureDaily)
            .outerjoin(StockUniverse, StockFeatureDaily.symbol == StockUniverse.symbol)
            .outerjoin(StockFundamental, StockFeatureDaily.symbol == StockFundamental.symbol)
            .filter(StockFeatureDaily.run_id == run_id)
        )
        q = apply_filters(q, filters, table_details=ready)
        rows, total = apply_sort_and_paginate(q, sort, page, table_details=ready)

        items = tuple(self._to_domain_row(r) for r in rows)
        return FeaturePage(
            items=items,
            total=total,
            page=page.page,
            per_page=page.per_page,
        )

    def query_run_as_scan_results(
        self,
        run_id: int,
        spec: QuerySpec,
        *,
        include_sparklines: bool = True,
        include_setup_payload: bool = True,
        include_counts: bool = True,
    ) -> ResultPage:
        """Query feature store and return results as ScanResultItemDomain.

        Bridge method for dual-source queries — allows GetScanResultsUseCase
        to read from the feature store while returning the same domain type
        as the legacy scan_results path.
        """
        ready = self._require_run(run_id)
        # Never strip the payload in SQL here: that runs below the Sort for
        # every row of the run (>10 s vs. 13 ms on a 10k-row run). Read the
        # stored copy, or the plain column, whose TOAST pointer the Sort
        # carries so only the page's rows are read; the mapper drops the payload.
        q = (
            _feature_results_without_setup_payload_query(
                self._session, run_id, table_details=True
            )
            if ready and not include_setup_payload
            else _feature_results_query(self._session, run_id)
        )
        q = apply_filter_expression(q, spec.expression, table_details=ready)
        rows, total = apply_sort_and_paginate(
            q,
            spec.sort,
            spec.page,
            table_details=ready,
            include_total=include_counts,
        )

        items = tuple(
            _map_feature_to_scan_result(
                *_unpack_feature_joined_row(row),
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

    def get_filter_options_for_run(self, run_id: int) -> FilterOptions:
        """Return distinct filter dropdown values from the feature store.

        Bridge method for dual-source queries — matches the return type
        of ``ScanResultRepository.get_filter_options()``.
        """
        level = self._require_run(run_id)
        details = (
            StockFeatureDaily.details_json
            if level == DetailsLevel.LEGACY
            else StockFeatureDaily.table_details_json
        )

        # Ratings from indexed integer column (fast)
        rating_rows = (
            self._session.query(StockFeatureDaily.overall_rating)
            .filter(
                StockFeatureDaily.run_id == run_id,
                StockFeatureDaily.overall_rating.isnot(None),
            )
            .distinct()
            .all()
        )
        ratings = tuple(sorted(
            INT_TO_RATING[r.overall_rating]
            for r in rating_rows
            if r.overall_rating in INT_TO_RATING
        ))

        legacy_rating_col = cast(
            json_text(
                details,
                ("rating",),
                bind_or_session=self._session,
            ),
            Text,
        )
        legacy_rating_rows = (
            self._session.query(legacy_rating_col)
            .filter(
                StockFeatureDaily.run_id == run_id,
                StockFeatureDaily.overall_rating.is_(None),
                legacy_rating_col.isnot(None),
                legacy_rating_col != "",
            )
            .distinct()
            .all()
        )
        ratings = tuple(sorted({
            *ratings,
            *(row[0] for row in legacy_rating_rows),
        }))

        # Industries and sectors from JSON
        industry_col = cast(
            self._details_field(level, "ibd_industry_group"), Text
        )
        industry_rows = (
            self._session.query(industry_col)
            .filter(
                StockFeatureDaily.run_id == run_id,
                industry_col.isnot(None),
                industry_col != "",
            )
            .distinct()
            .all()
        )
        industries = tuple(sorted(r[0] for r in industry_rows))

        sector_col = cast(self._details_field(level, "gics_sector"), Text)
        sector_rows = (
            self._session.query(sector_col)
            .filter(
                StockFeatureDaily.run_id == run_id,
                sector_col.isnot(None),
                sector_col != "",
            )
            .distinct()
            .all()
        )
        sectors = tuple(sorted(r[0] for r in sector_rows))

        return FilterOptions(
            ibd_industries=industries,
            gics_sectors=sectors,
            ratings=ratings,
        )

    def get_by_symbol_for_run(
        self,
        run_id: int,
        symbol: str,
        *,
        include_sparklines: bool = True,
        include_setup_payload: bool = True,
    ) -> ScanResultItemDomain | None:
        """Look up a single symbol in a feature run.

        Bridge method for dual-source queries — matches the return type
        of ``ScanResultRepository.get_by_symbol()``.
        Returns None if symbol not found; raises EntityNotFoundError if
        the run itself doesn't exist.
        """
        run = self._session.get(FeatureRun, run_id)
        if run is None:
            raise EntityNotFoundError("FeatureRun", run_id)

        result = (
            _feature_results_query(self._session, run_id)
            .filter(StockFeatureDaily.symbol == symbol)
            .first()
        )
        if result is None:
            return None

        return _map_feature_to_scan_result(
            *_unpack_feature_joined_row(result),
            include_sparklines=include_sparklines,
            include_setup_payload=include_setup_payload,
        )

    def get_by_symbols_for_run(
        self, run_id: int, symbols: Sequence[str]
    ) -> dict[str, ScanResultItemDomain]:
        if self._session.get(FeatureRun, run_id) is None:
            raise EntityNotFoundError("FeatureRun", run_id)
        unique_symbols = set(symbols)
        if not unique_symbols:
            return {}
        # Watchlists cap at MAX_CUSTOM_UNIVERSE_SYMBOLS (2000), well within bind limits.
        rows = (
            _feature_results_query(self._session, run_id)
            .filter(StockFeatureDaily.symbol.in_(unique_symbols))
            .all()
        )
        items = (
            _map_feature_to_scan_result(
                *_unpack_feature_joined_row(row),
                include_sparklines=False,
                include_setup_payload=False,
            )
            for row in rows
        )
        return {item.symbol: item for item in items}

    def get_row_and_item_for_run(
        self, run_id: int, symbol: str
    ) -> tuple[FeatureRow, ScanResultItemDomain] | None:
        if self._session.get(FeatureRun, run_id) is None:
            raise EntityNotFoundError("FeatureRun", run_id)
        result = (
            _feature_results_query(self._session, run_id)
            .filter(StockFeatureDaily.symbol == symbol)
            .first()
        )
        if result is None:
            return None
        row, joined = _unpack_feature_joined_row(result)
        item = _map_feature_to_scan_result(row, joined, include_sparklines=False)
        return self._to_domain_row(row), item

    def get_peers_by_industry_for_run(
        self,
        run_id: int,
        ibd_industry_group: str,
        *,
        include_sparklines: bool = False,
        limit: int | None = None,
        exclude_symbol: str | None = None,
    ) -> tuple[ScanResultItemDomain, ...]:
        """Return stocks in the same IBD industry group for a feature run.

        Bridge method for dual-source queries — matches the return type
        of ``ScanResultRepository.get_peers_by_industry()``. ``limit`` and
        ``exclude_symbol`` bound the read in SQL; omitted, every member returns.
        """
        industry_col = self._details_field(
            self._require_run(run_id), "ibd_industry_group"
        )
        query = _feature_results_query(self._session, run_id).filter(
            industry_col == ibd_industry_group
        )
        if exclude_symbol is not None:
            query = query.filter(StockFeatureDaily.symbol != exclude_symbol)
        rows = (
            query.order_by(*composite_rank_order(StockFeatureDaily))
            .limit(limit)
            .all()
        )
        return tuple(
            _map_feature_to_scan_result(
                *_unpack_feature_joined_row(row),
                include_sparklines=include_sparklines,
            )
            for row in rows
        )

    def get_peers_by_sector_for_run(
        self,
        run_id: int,
        gics_sector: str,
    ) -> tuple[ScanResultItemDomain, ...]:
        """Return all stocks in the same GICS sector for a feature run.

        Bridge method for dual-source queries — matches the return type
        of ``ScanResultRepository.get_peers_by_sector()``.
        """
        sector_col = self._details_field(
            self._require_run(run_id), "gics_sector"
        )
        rows = (
            _feature_results_query(self._session, run_id)
            .filter(sector_col == gics_sector)
            .order_by(*composite_rank_order(StockFeatureDaily))
            .all()
        )
        return tuple(
            _map_feature_to_scan_result(
                *_unpack_feature_joined_row(row),
                include_sparklines=False,
            )
            for row in rows
        )

    def query_all_as_scan_results(
        self,
        run_id: int,
        expression: FilterExpression,
        sort: SortSpec,
        *,
        include_sparklines: bool = False,
        include_setup_payload: bool = True,
    ) -> tuple[ScanResultItemDomain, ...]:
        """Query feature store and return ALL results (no pagination).

        Bridge method for dual-source export queries — matches the return
        type of ``ScanResultRepository.query_all()``.
        """
        ready = self._require_run(run_id)
        q = (
            _feature_results_query(self._session, run_id)
            if include_setup_payload
            else _feature_results_without_setup_payload_query(
                self._session, run_id, table_details=ready
            )
        )
        q = apply_filter_expression(q, expression, table_details=ready)
        rows = apply_sort_all(q, sort, table_details=ready)

        return tuple(
            _map_feature_to_scan_result(
                *_unpack_feature_joined_row(row),
                include_sparklines=include_sparklines,
                include_setup_payload=include_setup_payload,
            )
            for row in rows
        )

    def query_run_symbols(
        self,
        run_id: int,
        expression: FilterExpression,
        sort: SortSpec,
        page: PageSpec | None = None,
    ) -> tuple[tuple[str, ...], int]:
        ready = self._require_run(run_id)
        q = _feature_results_symbol_query(self._session, run_id)
        q = apply_filter_expression(q, expression, table_details=ready)

        if page is None:
            rows = apply_sort_all(q, sort, table_details=ready)
            symbols = tuple(symbol for (symbol,) in rows)
            return symbols, len(symbols)

        rows, total = apply_sort_and_paginate(q, sort, page, table_details=ready)
        symbols = tuple(symbol for (symbol,) in rows)
        return symbols, total

    def query_run_details(
        self,
        run_id: int,
        filters: FilterSpec | None = None,
        *,
        symbols: Sequence[str] | None = None,
    ) -> list[tuple[str, dict]]:
        ready = self._require_run(run_id)

        # We only need symbol + details_json. The StockUniverse +
        # StockFundamental joins must still be present so any filter or
        # sort field that lives on those tables (market_cap_usd, adv_usd…)
        # resolves at SQL time — same convention as the bridge methods.
        q = (
            self._session.query(
                StockFeatureDaily.symbol,
                StockFeatureDaily.details_json,
            )
            .outerjoin(StockUniverse, StockFeatureDaily.symbol == StockUniverse.symbol)
            .outerjoin(StockFundamental, StockFeatureDaily.symbol == StockFundamental.symbol)
            .filter(StockFeatureDaily.run_id == run_id)
        )

        if symbols is not None:
            normalized = sorted({
                str(s).strip().upper() for s in symbols if str(s).strip()
            })
            if not normalized:
                return []
            q = q.filter(StockFeatureDaily.symbol.in_(normalized))

        if filters is not None:
            q = apply_filters(q, filters, table_details=ready)

        rows = q.all()
        return [
            (symbol, details if isinstance(details, dict) else {})
            for symbol, details in rows
        ]

    def get_setup_payload_for_run(self, run_id: int, symbol: str) -> dict | None:
        run = self._session.get(FeatureRun, run_id)
        if run is None:
            raise EntityNotFoundError("FeatureRun", run_id)

        row = (
            self._session.query(StockFeatureDaily.details_json)
            .filter(
                StockFeatureDaily.run_id == run_id,
                StockFeatureDaily.symbol == symbol,
            )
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

    def get_row_by_symbol(self, run_id: int, symbol: str) -> FeatureRow | None:
        row = (
            self._session.query(StockFeatureDaily)
            .filter(
                StockFeatureDaily.run_id == run_id,
                func.upper(StockFeatureDaily.symbol) == symbol.upper(),
            )
            .first()
        )
        if row is None:
            return None
        return self._to_domain_row(row)

    def get_scores_for_run(
        self, run_id: int
    ) -> dict[str, tuple[float | None, int | None]]:
        run = self._session.get(FeatureRun, run_id)
        if run is None:
            raise EntityNotFoundError("FeatureRun", run_id)

        rows = (
            self._session.query(
                StockFeatureDaily.symbol,
                StockFeatureDaily.composite_score,
                StockFeatureDaily.overall_rating,
            )
            .filter(StockFeatureDaily.run_id == run_id)
            .all()
        )
        return {r.symbol: (r.composite_score, r.overall_rating) for r in rows}

    def refresh_planner_stats(self) -> None:
        """Refresh PostgreSQL ``run_id`` MCV statistics after publishing a run.

        Each daily snapshot inserts ~10k rows under a brand-new ``run_id`` that
        is absent from ``pg_stats.most_common_vals`` until ``ANALYZE`` runs.
        Without it, PostgreSQL estimates ``rows=1`` for ``WHERE run_id = <new>``
        and falls back to ``ix_stock_feature_daily_run_id`` + heap filtering
        over TOASTed ``details_json``.

        Targeted column ``ANALYZE stock_feature_daily (run_id)`` updates
        ``reltuples`` and ``run_id`` MCVs in <1s without recomputing the
        table's ~30 JSON expression indexes (which takes minutes for bare
        ``ANALYZE stock_feature_daily``). Runs on an isolated ``Engine``
        transaction with bounded ``lock_timeout`` and ``statement_timeout``,
        and never fails publish.
        """
        try:
            bind = self._session.get_bind()
            if not isinstance(bind, Engine) or bind.dialect.name != "postgresql":
                return
            with bind.begin() as conn:
                conn.execute(_SET_LOCK_TIMEOUT_SQL)
                conn.execute(_SET_STATEMENT_TIMEOUT_SQL)
                conn.execute(_ANALYZE_RUN_ID_SQL)
        except Exception as exc:  # noqa: BLE001 - best-effort maintenance must not fail publish
            logger.warning(
                "Best-effort ANALYZE stock_feature_daily (run_id) failed: %s",
                exc,
            )

    @staticmethod
    def _to_domain_row(row: StockFeatureDaily) -> FeatureRow:
        """Map ORM model to domain value object."""
        return FeatureRow(
            run_id=row.run_id,
            symbol=row.symbol,
            as_of_date=row.as_of_date,
            composite_score=row.composite_score,
            overall_rating=row.overall_rating,
            passes_count=row.passes_count,
            details=row.details_json,
        )


# ---------------------------------------------------------------------------
# Bridge mapper: StockFeatureDaily → ScanResultItemDomain
# ---------------------------------------------------------------------------


def _map_feature_to_scan_result(
    row: StockFeatureDaily,
    joined: dict[str, Any],
    include_sparklines: bool,
    *,
    include_setup_payload: bool = True,
) -> ScanResultItemDomain:
    """Map a feature store ORM row to a ScanResultItemDomain.

    Analogous to ``_map_row_to_domain`` in scan_result_repo.py, but
    extracts all fields from the details_json blob rather than from
    dedicated SQL columns. ``joined`` carries the StockUniverse +
    StockFundamental outer-join columns (see ``_unpack_feature_joined_row``).
    """
    d = _coerce_details_dict(row.details_json)

    raw_score = row.composite_score
    clamped_score = (
        None if raw_score is None else max(0.0, min(100.0, float(raw_score)))
    )

    # Filtering uses the persisted details rating, so result explainability
    # must use that same value before falling back to the compact integer.
    rating = d.get("rating") or INT_TO_RATING.get(row.overall_rating, "Pass")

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
        "data_status": d.get("data_status"),
        "is_scannable": d.get("is_scannable"),
        "scan_mode": d.get("scan_mode"),
        "history_bars": d.get("history_bars"),
        "applicable_screeners": d.get("applicable_screeners"),
        "unavailable_screeners": d.get("unavailable_screeners"),
        "composite_reason": d.get("composite_reason"),
        "ipo_bonus": d.get("ipo_bonus"),
        "correction_survivor": d.get("correction_survivor"),
        "resilience_score": d.get("resilience_score"),
        "action_state": d.get("action_state"),
        "opportunity_state": d.get("opportunity_state"),
        "minervini_score": d.get("minervini_score"),
        "minervini_rating": d.get("minervini_rating"),
        "canslim_score": d.get("canslim_score"),
        "canslim_rating": d.get("canslim_rating"),
        "ipo_score": d.get("ipo_score"),
        "custom_score": d.get("custom_score"),
        "volume_breakthrough_score": d.get("volume_breakthrough_score"),
        "volume_breakthrough_rating": d.get("volume_breakthrough_rating"),
        "rs_rating": d.get("rs_rating"),
        "rs_rating_1m": d.get("rs_rating_1m"),
        "rs_rating_3m": d.get("rs_rating_3m"),
        "rs_rating_12m": d.get("rs_rating_12m"),
        "stage": d.get("stage"),
        "stage_name": d.get("stage_name"),
        "volume": d.get("avg_dollar_volume"),
        "market_cap": d.get("market_cap"),
        "ma_alignment": d.get("ma_alignment"),
        "vcp_detected": d.get("vcp_detected"),
        "vcp_num_bases": vcp_num_bases_from_details(d),
        "vcp_score": d.get("vcp_score"),
        "vcp_pivot": d.get("vcp_pivot"),
        "vcp_ready_for_breakout": d.get("vcp_ready_for_breakout"),
        "vcp_contraction_ratio": d.get("vcp_contraction_ratio"),
        "vcp_atr_score": d.get("vcp_atr_score"),
        "passes_template": d.get("passes_template"),
        "adr_percent": d.get("adr_percent"),
        "eps_growth_qq": d.get("eps_growth_qq"),
        "sales_growth_qq": d.get("sales_growth_qq"),
        "eps_growth_yy": d.get("eps_growth_yy"),
        "sales_growth_yy": d.get("sales_growth_yy"),
        "peg_ratio": d.get("peg_ratio"),
        "eps_rating": d.get("eps_rating"),
        "ibd_industry_group": d.get("ibd_industry_group"),
        "ibd_group_rank": d.get("ibd_group_rank"),
        "ibd_group_rank_date": d.get("ibd_group_rank_date"),
        "market_themes": normalize_string_list(d.get("market_themes")),
        "gics_sector": d.get("gics_sector"),
        "gics_industry": d.get("gics_industry"),
        "rs_sparkline_data": d.get("rs_sparkline_data") if include_sparklines else None,
        "rs_trend": d.get("rs_trend"),
        "rs_line_new_high": (
            row.rs_line_new_high
            if row.rs_line_new_high is not None
            else d.get("rs_line_new_high")
        ),
        "rs_line_new_high_before_price": (
            row.rs_line_new_high_before_price
            if row.rs_line_new_high_before_price is not None
            else d.get("rs_line_new_high_before_price")
        ),
        "rs_line_blue_dot_recent": (
            row.rs_line_blue_dot_recent
            if row.rs_line_blue_dot_recent is not None
            else d.get("rs_line_blue_dot_recent")
        ),
        "rs_line_new_high_date": row.rs_line_new_high_date or d.get("rs_line_new_high_date"),
        "price_sparkline_data": d.get("price_sparkline_data") if include_sparklines else None,
        "price_change_1d": d.get("price_change_1d"),
        "price_trend": d.get("price_trend"),
        "ipo_date": d.get("ipo_date"),
        "beta": d.get("beta"),
        "beta_adj_rs": d.get("beta_adj_rs"),
        "beta_adj_rs_1m": d.get("beta_adj_rs_1m"),
        "beta_adj_rs_3m": d.get("beta_adj_rs_3m"),
        "beta_adj_rs_12m": d.get("beta_adj_rs_12m"),
        "perf_week": d.get("perf_week"),
        "perf_month": d.get("perf_month"),
        "perf_3m": d.get("perf_3m"),
        "perf_6m": d.get("perf_6m"),
        "gap_percent": d.get("gap_percent"),
        "volume_surge": d.get("volume_surge"),
        "pocket_pivot": d.get("pocket_pivot"),
        "power_trend": d.get("power_trend"),
        "ema_10_distance": d.get("ema_10_distance"),
        "ema_20_distance": d.get("ema_20_distance"),
        "ema_50_distance": d.get("ema_50_distance"),
        "week_52_high_distance": d.get("from_52w_high_pct"),
        "week_52_low_distance": d.get("above_52w_low_pct"),
    }

    # Setup Engine fields (extracted from details JSON blob)
    _se = d.get("setup_engine", {}) or {}
    extended["se_setup_score"] = _se.get("setup_score")
    extended["se_pattern_primary"] = _se.get("pattern_primary")
    extended["se_distance_to_pivot_pct"] = _se.get("distance_to_pivot_pct")
    extended["se_in_early_zone"] = _se.get("in_early_zone")
    extended["se_extended_from_pivot"] = _se.get("extended_from_pivot")
    extended["se_base_length_weeks"] = _se.get("base_length_weeks")
    extended["se_base_depth_pct"] = _se.get("base_depth_pct")
    extended["se_support_tests_count"] = _se.get("support_tests_count")
    extended["se_tight_closes_count"] = _se.get("tight_closes_count")
    extended["se_bb_width_pctile_252"] = _se.get("bb_width_pctile_252")
    extended["se_bb_squeeze"] = _se.get("bb_squeeze")
    extended["se_volume_vs_50d"] = _se.get("volume_vs_50d")
    extended["se_up_down_volume_ratio_10d"] = _se.get("up_down_volume_ratio_10d")
    extended["se_quiet_days_10d"] = _se.get("quiet_days_10d")
    extended["se_rs_line_new_high"] = _se.get("rs_line_new_high")
    extended["se_rs_line_blue_dot"] = _se.get("rs_line_blue_dot")
    extended["se_pivot_price"] = _se.get("pivot_price")
    extended["se_setup_ready"] = _se.get("setup_ready")
    extended["se_quality_score"] = _se.get("quality_score")
    extended["se_readiness_score"] = _se.get("readiness_score")
    extended["se_pattern_confidence"] = _se.get("pattern_confidence")
    extended["se_pivot_type"] = _se.get("pivot_type")
    extended["se_pivot_date"] = _se.get("pivot_date")
    extended["se_timeframe"] = _se.get("timeframe")
    extended["se_atr14_pct"] = _se.get("atr14_pct")
    extended["se_atr14_pct_trend"] = _se.get("atr14_pct_trend")
    extended["se_bb_width_pct"] = _se.get("bb_width_pct")
    extended["se_rs"] = _se.get("rs")
    extended["se_rs_vs_spy_65d"] = _se.get("rs_vs_spy_65d")
    extended["se_rs_vs_spy_trend_20d"] = _se.get("rs_vs_spy_trend_20d")
    if include_setup_payload:
        extended["se_explain"] = _se.get("explain")
        extended["se_candidates"] = _se.get("candidates")

    return ScanResultItemDomain(
        symbol=row.symbol,
        composite_score=clamped_score,
        rating=rating,
        current_price=d.get("current_price"),
        screener_outputs={},
        screeners_run=d.get("screeners_run", []),
        composite_method=d.get("composite_method", "weighted_average"),
        screeners_passed=d.get("screeners_passed", 0),
        screeners_total=d.get("screeners_total", 0),
        extended_fields=extended,
    )

"""Panel-backed Market RS backfill keeps single-date parity with fewer queries."""

from __future__ import annotations

import math
from contextlib import contextmanager
from dataclasses import replace
from datetime import date, timedelta
from unittest.mock import MagicMock

from sqlalchemy import event, insert

from app.domain.relative_strength import HORIZON_SESSIONS
from app.infra.db.models.relative_strength import (
    MarketRsRun,
    StockRsPlacementSnapshot,
    StockRsSnapshot,
)
from app.infra.db.repositories.market_rs_repo import MarketRsRunRepository
from app.models.stock import StockPrice
from app.services.market_rs_backfill_service import MarketRsBackfillService
from app.services.market_rs_inputs import (
    PRICE_PANEL_CHUNK_SESSIONS,
    MarketRsInputLoader,
    MarketRsInputUnavailable,
    MarketRsPricePanel,
)
from app.services.market_rs_snapshot_service import MarketRsSnapshotService
from app.services.point_in_time_universe_service import (
    PointInTimeUniverse,
    hash_point_in_time_universe_symbols,
)

LOOKBACK = max(HORIZON_SESSIONS.values())
MARKET = "DE"
PRIMARY, FALLBACK = "^GDAXI", "EXS1.DE"


def _weekdays(start: date, count: int) -> tuple[date, ...]:
    days: list[date] = []
    day = start
    while len(days) < count:
        if day.weekday() < 5:
            days.append(day)
        day += timedelta(days=1)
    return tuple(days)


SESSIONS = _weekdays(date(2023, 1, 2), LOOKBACK + 40)
REGULAR = tuple(f"S{i:02d}" for i in range(24))
OUTAGE = REGULAR[12:]


class _Calendar:
    @staticmethod
    def trading_days(_market, start, end):
        return [day for day in SESSIONS if start <= day <= end]

    @staticmethod
    def session_anchors(_market, as_of_date, *, offsets):
        index = SESSIONS.index(as_of_date)
        if index < max(offsets):
            raise ValueError(f"{index + 1} sessions; {max(offsets) + 1} required")
        return {0: as_of_date, **{offset: SESSIONS[index - offset] for offset in offsets}}

    @staticmethod
    def calendar_metadata(market):
        return {"market": market}


class _Universe:
    def __init__(self, joined: dict[str, date]):
        self.joined = joined

    def resolve(self, _db, *, market, as_of_date):
        symbols = tuple(sorted(s for s, day in self.joined.items() if day <= as_of_date))
        return PointInTimeUniverse(
            market=market,
            as_of_date=as_of_date,
            symbols=symbols,
            universe_hash=hash_point_in_time_universe_symbols(symbols),
        )


class _SingleDateLoader(MarketRsInputLoader):
    """The pre-panel path: every date queries its own anchor prices."""

    def load(self, db, *, market, as_of_date, price_panel=None):
        return super().load(db, market=market, as_of_date=as_of_date)


def _price(seed: int, index: int) -> float:
    return round(
        40 + seed + 25 * (1 + math.sin(index / (7 + seed % 5))) + index * 0.05 * (seed % 3),
        4,
    )


def _rows(symbol: str, seed: int, indexes, overrides=None):
    overrides = overrides or {}
    return [
        {
            "symbol": symbol,
            "date": SESSIONS[i],
            "close": _price(seed, i),
            "adj_close": overrides.get(i, _price(seed, i)),
        }
        for i in indexes
    ]


def _seed_edge_cases(db) -> dict[str, date]:
    """Benchmark fallback, a coverage outage, a halt, dormant, never-priced,
    young and late-listed symbols, and rows after every backfilled date."""
    every = range(len(SESSIONS))
    rows = [
        # Invalid first row, missing row at LOOKBACK + 10: fallback covers it.
        *_rows(PRIMARY, 100, (i for i in every if i != LOOKBACK + 10), {0: None}),
        *_rows(FALLBACK, 101, range(5, len(SESSIONS))),
        *_rows("HALT", 30, (i for i in every if i not in (LOOKBACK + 6, LOOKBACK + 7))),
        *_rows("DORM", 31, range(LOOKBACK + 9)),
        *_rows("YOUNG", 32, range(LOOKBACK - 50, len(SESSIONS))),
        *_rows("LATE", 33, range(LOOKBACK + 20, len(SESSIONS))),
    ]
    outage = range(LOOKBACK + 2, LOOKBACK + 5)
    for seed, symbol in enumerate(REGULAR):
        indexes = (i for i in every if not (symbol in OUTAGE and i in outage))
        overrides = {LOOKBACK + 15: 0.0} if symbol == "S03" else {}
        rows.extend(_rows(symbol, seed, indexes, overrides))
    db.execute(insert(StockPrice), rows)
    db.commit()
    joined = {symbol: SESSIONS[0] for symbol in (*REGULAR, "HALT", "DORM", "NEVER", "LATE")}
    joined["YOUNG"] = SESSIONS[LOOKBACK + 3]
    return joined


def _seed_complete(db) -> dict[str, date]:
    every = range(len(SESSIONS))
    rows = _rows(PRIMARY, 100, every)
    for seed, symbol in enumerate(REGULAR):
        rows.extend(_rows(symbol, seed, every))
    db.execute(insert(StockPrice), rows)
    db.commit()
    return {symbol: SESSIONS[0] for symbol in REGULAR}


def _loader(joined, cls=MarketRsInputLoader):
    return cls(point_in_time_universe=_Universe(joined), market_calendar=_Calendar())


def _service(loader):
    repository = MarketRsRunRepository()
    return MarketRsBackfillService(
        calendar_service=_Calendar(),
        input_loader=loader,
        snapshot_service=MarketRsSnapshotService(input_loader=loader, repository=repository),
        repository=repository,
        group_service=MagicMock(),
    )


def _outcome(loader, db, as_of_date, **kwargs):
    try:
        return loader.load(db, market=MARKET, as_of_date=as_of_date, **kwargs)
    except MarketRsInputUnavailable as exc:
        return (
            exc.reason_code,
            exc.diagnostics,
            exc.benchmark_symbol,
            exc.universe_hash,
            exc.expected_symbol_count,
        )


def _eligible(outcome) -> bool:
    return not isinstance(outcome, tuple) and len(outcome.excess_returns_by_symbol) >= 2


def _published(db):
    def rows(model, run_id):
        columns = [c.name for c in model.__table__.columns if c.name != "run_id"]
        return [
            {name: getattr(row, name) for name in columns}
            for row in db.query(model).filter_by(run_id=run_id).order_by(model.symbol)
        ]

    return [
        {
            "as_of_date": run.as_of_date,
            "status": run.status,
            "benchmark_symbol": run.benchmark_symbol,
            "benchmark_as_of_date": run.benchmark_as_of_date,
            "universe_hash": run.universe_hash,
            "expected_symbol_count": run.expected_symbol_count,
            "eligible_symbol_count": run.eligible_symbol_count,
            "excluded_symbol_count": run.excluded_symbol_count,
            "placed_symbol_count": run.placed_symbol_count,
            "diagnostics": run.diagnostics_json,
            "rows": rows(StockRsSnapshot, run.id),
            "placements": rows(StockRsPlacementSnapshot, run.id),
        }
        for run in db.query(MarketRsRun).order_by(MarketRsRun.as_of_date)
    ]


def _without_run_ids(report):
    return replace(
        report,
        latest_run_id=None,
        results=tuple(
            replace(result, market_rs_run_id=None, group_market_rs_run_id=None)
            for result in report.results
        ),
    )


@contextmanager
def _price_queries(db):
    statements: list[str] = []

    def record(_conn, _cursor, statement, *_args):
        if "FROM stock_prices" in statement:
            statements.append(statement)

    engine = db.get_bind()
    event.listen(engine, "before_cursor_execute", record)
    try:
        yield statements
    finally:
        event.remove(engine, "before_cursor_execute", record)


def test_panel_inputs_match_single_date_loads_on_every_session(db_session):
    joined = _seed_edge_cases(db_session)
    loader = _loader(joined)
    probed = SESSIONS[LOOKBACK - 2 :]
    panel = MarketRsPricePanel(market=MARKET, sessions=probed, market_calendar=_Calendar())

    for as_of_date in probed:
        assert _outcome(loader, db_session, as_of_date, price_panel=panel) == _outcome(
            loader, db_session, as_of_date
        ), as_of_date


def test_earliest_backfillable_date_matches_a_linear_scan_over_non_monotonic_history(
    db_session,
):
    joined = _seed_edge_cases(db_session)
    reference = [
        _eligible(_outcome(_loader(joined), db_session, day)) for day in SESSIONS
    ]
    first = reference.index(True)
    # A later failing session makes the predicate non-monotonic, so a binary
    # search could land past the true first date.
    assert not all(reference[first:])

    assert _service(_loader(joined)).earliest_backfillable_date(
        db_session, market=MARKET, through_date=SESSIONS[-1]
    ) == SESSIONS[first]


def test_panel_backfill_publishes_the_same_runs_as_single_date_backfill(db_session):
    joined = _seed_edge_cases(db_session)
    through_date = SESSIONS[LOOKBACK + 30]

    expected_report = _service(_loader(joined, _SingleDateLoader)).backfill(
        db_session, market=MARKET, through_date=through_date
    )
    expected_runs = _published(db_session)
    db_session.query(MarketRsRun).delete()
    db_session.commit()

    report = _service(_loader(joined)).backfill(
        db_session, market=MARKET, through_date=through_date
    )

    assert expected_report.first_valid_date == SESSIONS[LOOKBACK + 1]
    assert expected_report.completed_count and expected_report.failed_count
    assert {run["benchmark_symbol"] for run in expected_runs} == {PRIMARY, FALLBACK}
    assert any(run["placements"] for run in expected_runs)
    assert _without_run_ids(report) == _without_run_ids(expected_report)
    assert _published(db_session) == expected_runs


def test_earliest_backfillable_date_never_probes_dates_without_a_full_lookback(
    db_session,
):
    service = _service(_loader(_seed_complete(db_session)))

    with _price_queries(db_session) as statements:
        earliest = service.earliest_backfillable_date(
            db_session, market=MARKET, through_date=SESSIONS[-1]
        )

    assert earliest == SESSIONS[LOOKBACK]
    # The benchmark start date, then one anchor panel chunk.
    assert len(statements) == 2


def test_backfill_loads_anchor_prices_in_bounded_chunks(db_session):
    service = _service(_loader(_seed_complete(db_session)))
    dates = 35

    with _price_queries(db_session) as statements:
        report = service.backfill(
            db_session, market=MARKET, through_date=SESSIONS[LOOKBACK + dates - 1]
        )

    assert report.completed_count == dates
    # Row-loading queries: start date, plus bounded chunks (reusing the panel warmed
    # during earliest_backfillable_date rather than discarding the first chunk).
    row_loads = [s for s in statements if "/* panel_revalidate */" not in s.lower()]
    assert len(row_loads) == 1 + math.ceil(dates / PRICE_PANEL_CHUNK_SESSIONS)


def test_panel_revalidates_and_reloads_when_prices_change_in_new_transaction(db_session):
    joined = _seed_complete(db_session)
    loader = _loader(joined)
    day1, day2 = SESSIONS[LOOKBACK], SESSIONS[LOOKBACK + 1]
    panel = MarketRsPricePanel(market=MARKET, sessions=(day1, day2), market_calendar=_Calendar())

    first = loader.load(db_session, market=MARKET, as_of_date=day1, price_panel=panel)
    assert first.excess_returns_by_symbol

    # Commit an adjusted-close correction for day2 in a new transaction.
    db_session.commit()
    (
        db_session.query(StockPrice)
        .filter(StockPrice.symbol == REGULAR[0], StockPrice.date == day2)
        .update({"adj_close": 999.0})
    )
    db_session.commit()

    panel_second = loader.load(db_session, market=MARKET, as_of_date=day2, price_panel=panel)
    fresh_second = loader.load(db_session, market=MARKET, as_of_date=day2)
    assert panel_second == fresh_second


def test_panel_revalidates_and_reloads_when_two_symbols_swap_prices_in_new_transaction(db_session):
    joined = _seed_complete(db_session)
    loader = _loader(joined)
    day1, day2 = SESSIONS[LOOKBACK], SESSIONS[LOOKBACK + 1]
    panel = MarketRsPricePanel(market=MARKET, sessions=(day1, day2), market_calendar=_Calendar())

    first = loader.load(db_session, market=MARKET, as_of_date=day1, price_panel=panel)
    assert first.excess_returns_by_symbol

    # Swap REGULAR[0] and REGULAR[1] adj_close on day2: preserves COUNT, SUM, MIN, and MAX.
    db_session.commit()
    row0 = (
        db_session.query(StockPrice)
        .filter(StockPrice.symbol == REGULAR[0], StockPrice.date == day2)
        .one()
    )
    row1 = (
        db_session.query(StockPrice)
        .filter(StockPrice.symbol == REGULAR[1], StockPrice.date == day2)
        .one()
    )
    assert row0.adj_close != row1.adj_close
    row0.adj_close, row1.adj_close = row1.adj_close, row0.adj_close
    db_session.commit()

    panel_second = loader.load(db_session, market=MARKET, as_of_date=day2, price_panel=panel)
    fresh_second = loader.load(db_session, market=MARKET, as_of_date=day2)
    assert panel_second == fresh_second


def test_postgresql_fingerprint_sql_and_panel_xor_paths():
    from sqlalchemy.dialects import postgresql
    from app.services.market_rs_inputs import (
        _PG_REVALIDATE_SLICE_SQL,
        _PG_SELECT_VALID_PRICES_SQL,
        _PG_SELECT_VALID_PRICES_WITH_HASHES_SQL,
        _postgresql_slice_fingerprint_matches,
    )

    for sql_obj in (
        _PG_SELECT_VALID_PRICES_SQL,
        _PG_SELECT_VALID_PRICES_WITH_HASHES_SQL,
        _PG_REVALIDATE_SLICE_SQL,
    ):
        sql = str(sql_obj)
        assert "symbol = ANY(:syms)" in sql
        assert "date = ANY(:dates)" in sql

    reval_sql = str(_PG_REVALIDATE_SLICE_SQL)
    assert "/* panel_revalidate */" in reval_sql
    assert "BIT_XOR(hashtextextended(" in reval_sql
    assert "float8send(adj_close::double precision)" in reval_sql
    assert "string_agg(" not in reval_sql.lower()

    # Verify MarketRsPricePanel fast-path (same universe), subset-path (delisted symbol),
    # and invalidation-on-mismatch using signed 64-bit negative hashes.
    day1, day2 = SESSIONS[LOOKBACK], SESSIONS[LOOKBACK + 1]
    a1 = set(_Calendar.session_anchors(MARKET, day1, offsets=tuple(HORIZON_SESSIONS.values())).values())
    a2 = set(_Calendar.session_anchors(MARKET, day2, offsets=tuple(HORIZON_SESSIONS.values())).values())
    all_dates = sorted(a1 | a2)

    # Signed 64-bit hashes including negatives to validate Python/PG two's-complement XOR parity.
    store: dict[tuple[str, date], tuple[float, int, int]] = {}
    for sym_idx, sym in enumerate(("AAPL", "MSFT", "GOOG")):
        for d_idx, d in enumerate(all_dates):
            h0 = -((sym_idx + 1) * 1_000_000_007 + d_idx * 31)
            h1 = ((sym_idx + 1) * 982_451_653) ^ (d_idx * 97)
            store[(sym, d)] = (100.0 + sym_idx + d_idx * 0.1, h0, h1)

    executed: list[str] = []

    class _FakePGSession:
        bind = type("_Bind", (), {"dialect": postgresql.dialect()})()

        def get_bind(self, mapper=None):
            return self.bind

        def execute(self, stmt, params):
            sql_text = str(stmt)
            executed.append(sql_text)
            syms = set(params["syms"])
            dates = set(params["dates"])
            matching = [
                (sym, d, *vals)
                for (sym, d), vals in store.items()
                if sym in syms and d in dates
            ]
            if "/* panel_revalidate */" in sql_text:
                cnt = len(matching)
                x0 = 0
                x1 = 0
                for _s, _d, _adj, h0, h1 in matching:
                    x0 ^= h0
                    x1 ^= h1

                class _One:
                    def one(self):
                        return (cnt, x0, x1)

                return _One()

            class _Many:
                def fetchall(self):
                    return matching

            return _Many()

    pg_db = _FakePGSession()
    assert _postgresql_slice_fingerprint_matches(
        pg_db, ("AAPL",), {day1}, expected_count=1, expected_xor0=store[("AAPL", day1)][1], expected_xor1=store[("AAPL", day1)][2]
    )

    executed.clear()
    panel = MarketRsPricePanel(market=MARKET, sessions=(day1, day2), market_calendar=_Calendar())
    # 1. Initial chunk load for ("AAPL", "MSFT", "GOOG")
    p1 = panel.prices(pg_db, ("AAPL", "MSFT", "GOOG"), a1)
    assert len(p1) == 3 * len(a1)
    assert len(executed) == 1 and "/* panel_revalidate */" not in executed[0]

    # 2. Same universe on day2 -> fast O(anchors) XOR path, 1 revalidation query, 0 row loads
    p2 = panel.prices(pg_db, ("AAPL", "MSFT", "GOOG"), a2)
    assert len(p2) == 3 * len(a2)
    assert len(executed) == 2 and "/* panel_revalidate */" in executed[-1]

    # 3. Subset universe ("AAPL", "MSFT") -> subset XOR path, 1 revalidation query, 0 row loads
    p3 = panel.prices(pg_db, ("AAPL", "MSFT"), a2)
    assert len(p3) == 2 * len(a2)
    assert len(executed) == 3 and "/* panel_revalidate */" in executed[-1]

    # 4. Mutate AAPL on day2 -> revalidation fails and reloads fresh value
    store[("AAPL", day2)] = (777.0, 12345, -67890)
    p4 = panel.prices(pg_db, ("AAPL", "MSFT"), a2)
    assert p4[("AAPL", day2)] == 777.0
    assert len(executed) == 5  # 1 failed revalidate + 1 fresh reload


def test_panel_detects_tiny_price_edit_and_same_transaction_updates(db_session):
    joined = _seed_complete(db_session)
    loader = _loader(joined)
    day1, day2 = SESSIONS[LOOKBACK], SESSIONS[LOOKBACK + 1]
    panel = MarketRsPricePanel(market=MARKET, sessions=(day1, day2), market_calendar=_Calendar())

    # Prime the panel in the current transaction.
    loader.load(db_session, market=MARKET, as_of_date=day1, price_panel=panel)

    # Apply a tiny 1e-11 edit WITHOUT ending the transaction (simulating READ COMMITTED visibility).
    row = (
        db_session.query(StockPrice)
        .filter(StockPrice.symbol == REGULAR[0], StockPrice.date == day2)
        .one()
    )
    original = float(row.adj_close)
    row.adj_close = original + 1e-11
    db_session.flush()

    panel_second = loader.load(db_session, market=MARKET, as_of_date=day2, price_panel=panel)
    fresh_second = loader.load(db_session, market=MARKET, as_of_date=day2)
    assert panel_second == fresh_second

    # Exact float64 round-trip on SQLite: 1.0000000000000002 must still match unchanged cache.
    from app.services.market_rs_inputs import _valid_adjusted_prices_match_db

    precise = 1.0000000000000002
    row.adj_close = precise
    db_session.commit()
    assert _valid_adjusted_prices_match_db(
        db_session, (REGULAR[0],), {day2}, {(REGULAR[0], day2): precise}
    )
    assert not _valid_adjusted_prices_match_db(
        db_session, (REGULAR[0],), {day2}, {(REGULAR[0], day2): 1.0}
    )


def test_backfill_honors_class_level_monkeypatch_of_earliest_backfillable_date(
    db_session, monkeypatch
):
    service = _service(_loader(_seed_complete(db_session)))
    forced_first_valid = SESSIONS[LOOKBACK + 5]
    through_date = SESSIONS[LOOKBACK + 7]
    calls: list[tuple[str, date]] = []

    def _patched_earliest(self, db, *, market, through_date):
        calls.append((market, through_date))
        return forced_first_valid

    monkeypatch.setattr(
        MarketRsBackfillService, "earliest_backfillable_date", _patched_earliest
    )

    report = service.backfill(db_session, market=MARKET, through_date=through_date)

    assert calls == [(MARKET, through_date)]
    assert report.first_valid_date == forced_first_valid
    assert report.candidate_count == 3
    assert report.completed_count == 3

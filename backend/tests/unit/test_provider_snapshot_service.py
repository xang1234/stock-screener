from __future__ import annotations

import gzip
import json
import tempfile
from datetime import UTC, date, datetime
from types import SimpleNamespace
from unittest.mock import MagicMock

import pandas as pd
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.database import Base
from app.models.provider_snapshot import (
    ProviderSnapshotPointer,
    ProviderSnapshotRow,
    ProviderSnapshotRun,
)
from app.models.stock import StockFundamental
from app.models.stock_universe import (
    StockUniverse,
    StockUniverseStatusEvent,
    UNIVERSE_EVENT_STATUS_CHANGED,
    UNIVERSE_STATUS_ACTIVE,
    UNIVERSE_STATUS_INACTIVE_MANUAL,
)
import app.services.fundamentals_cache_service as fundamentals_cache_module
import app.services.provider_snapshot_service as provider_snapshot_module
from app.services.fundamentals_cache_service import FundamentalsCacheService
from app.services.point_in_time_universe_service import PointInTimeUniverseService
from app.services.provider_snapshot_service import ProviderSnapshotService, settings


class _StubFundamentalsCache:
    def __init__(
        self,
        cached: dict[str, dict] | None = None,
        *,
        fail_symbols: set[str] | None = None,
    ):
        self.stored: dict[str, dict] = {}
        self.cached = cached or {}
        self.fail_symbols = fail_symbols or set()

    def get_many(self, symbols):
        return {symbol: dict(self.cached.get(symbol) or {}) for symbol in symbols}

    @staticmethod
    def _merge_fundamentals(primary, fallback):
        merged = dict(primary)
        for key, value in fallback.items():
            if key not in merged or merged[key] is None:
                merged[key] = value
        return merged

    def store(self, symbol, data, data_source="snapshot", market=None):
        if symbol in self.fail_symbols:
            return False
        payload = dict(data)
        payload["data_source"] = data_source
        payload["market"] = market or payload.get("market")
        self.stored[symbol] = payload
        return True


class _StubPriceCache:
    @staticmethod
    def get_many(symbols, period="2y"):
        return {symbol: None for symbol in symbols}

    @staticmethod
    def get_many_cached_only(symbols, period="2y"):
        return {symbol: None for symbol in symbols}

    @staticmethod
    def get_many_cached_only_fresh(symbols, period="2y"):
        return {symbol: None for symbol in symbols}


class _StubTechnicalCalc:
    @staticmethod
    def calculate_batch(price_data):
        return {}


class _StaticImportCalendarStub:
    @staticmethod
    def normalize_market(market):
        return market.upper()

    @staticmethod
    def market_now(_market):
        return datetime(2026, 7, 24, tzinfo=UTC)


def _make_session():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    TestingSessionLocal = sessionmaker(bind=engine, autocommit=False, autoflush=False)
    return TestingSessionLocal


def _make_provider_snapshot_service(
    *,
    fundamentals_cache=None,
    price_cache=None,
):
    return ProviderSnapshotService(
        price_cache=price_cache or _StubPriceCache(),
        fundamentals_cache=fundamentals_cache or _StubFundamentalsCache(),
        rate_limiter=MagicMock(),
    )


def test_build_snapshot_rows_merges_the_category_views_of_a_symbol(monkeypatch):
    service = _make_provider_snapshot_service()
    views = {
        111: [
            {"Ticker": "A", "Company": "Agilent", "Sector": "Healthcare", "Market Cap": "38.00B"},
            {"Ticker": "SPY", "Company": "SPDR", "Industry": "Exchange Traded Fund"},
        ],
        121: [{"Ticker": "A", "P/E": "27.02", "Forward P/E": "24.54"}],
        131: [{"Ticker": "A", "Short Float": "1.64%"}],
        161: [{"Ticker": "A", "ROIC": "13.42%"}],
    }
    monkeypatch.setattr(service, "EXCHANGES", ("NYSE",))
    monkeypatch.setattr(
        provider_snapshot_module, "read_exchange", lambda exchange, *, view: views[view]
    )

    rows = service._build_snapshot_rows()

    assert sorted(rows) == ["A", "SPY"]
    assert rows["A"]["raw_payload"]["overview"]["Market Cap"] == "38.00B"
    payload = rows["A"]["normalized_payload"]
    assert (payload["forward_pe"], payload["short_float"], payload["roic"]) == (24.54, 1.64, 13.42)
    assert rows["SPY"]["normalized_payload"]["industry"] == "Exchange Traded Fund"


# Cell text from https://finviz.com/screener/stocks, 2026-12-19. The expected units
# are those the AAPL and PLUG quote pages gave for the same columns that day.
_SCREENER_ROWS = {
    "overview": (
        111,
        {"Ticker": "AAPL", "Company": "Apple Inc", "Sector": "Technology",
         "Industry": "Consumer Electronics", "Country": "USA", "Market Cap": "4908.39B",
         "P/E": "37.64", "Price": "337.76", "Change": "2.75%", "Volume": "146,212,457"},
        {"company_name": "Apple Inc", "sector": "Technology",
         "industry": "Consumer Electronics", "country": "USA",
         "market_cap": 4_908_390_000_000, "pe_ratio": 37.64},
    ),
    "valuation": (
        121,
        {"Ticker": "AAPL", "Market Cap": "4908.39B", "P/E": "37.64", "Forward P/E": "32.15",
         "PEG": "3.76", "P/S": "10.25", "P/B": "43.79", "P/C": "86.53", "P/FCF": "36.08",
         "EPS This Y": "5.02%", "EPS Next Y": "11.40%", "EPS Past 5Y": "9.85%",
         "EPS Next 5Y": "8.56%", "Sales Past 5Y": "5.53%", "Price": "337.76",
         "Change": "2.75%", "Volume": "146,212,457"},
        # No eps_next_y: the column holds the quote page's dollars per share
        # (10.51), and the screener cell is the growth rate.
        {"market_cap": 4_908_390_000_000, "pe_ratio": 37.64, "forward_pe": 32.15,
         "peg_ratio": 3.76, "price_to_sales": 10.25, "price_to_book": 43.79,
         "price_to_cash": 86.53, "price_to_fcf": 36.08, "earnings_growth": 5.02,
         "eps_next_5y": 8.56, "sales_past_5y": 5.53},
    ),
    "financial": (
        161,
        {"Ticker": "AAPL", "Market Cap": "4908.39B", "Dividend": "0.33%", "ROA": "34.61%",
         "ROE": "142.26%", "ROIC": "71.95%", "Curr R": "1.02", "Quick R": "0.94",
         "LTDebt/Eq": "0.64", "Debt/Eq": "0.77", "Gross M": "48.79%", "Oper M": "33.01%",
         "Profit M": "27.60%", "Earnings": "Nov 02/a", "Price": "337.76", "Change": "2.75%",
         "Volume": "146,212,457"},
        # No dividend_yield: the column holds the trailing yield (0.32), and the
        # screener cell is the forward estimate.
        {"market_cap": 4_908_390_000_000, "roa": 34.61, "roe": 142.26, "roic": 71.95,
         "current_ratio": 1.02, "quick_ratio": 0.94, "lt_debt_to_equity": 0.64,
         "debt_to_equity": 0.77, "gross_margin": 48.79, "operating_margin": 33.01,
         "profit_margin": 27.60},
    ),
    "ownership": (
        131,
        {"Ticker": "AAPL", "Market Cap": "4908.39B", "Outstanding": "14.53B",
         "Float": "14.51B", "Insider Own": "0.12%", "Insider Trans": "-2.82%",
         "Inst Own": "69.18%", "Inst Trans": "-0.56%", "Short Float": "1.14%",
         "Short Ratio": "3.80", "Avg Volume": "43.37M", "Price": "337.76",
         "Change": "2.75%", "Volume": "146,212,457"},
        {"market_cap": 4_908_390_000_000, "shares_outstanding": 14_530_000_000,
         "shares_float": 14_510_000_000, "insider_ownership": 0.12,
         "insider_transactions": -2.82, "institutional_ownership": 69.18,
         "institutional_transactions": -0.56, "short_float": 1.14, "short_ratio": 3.80,
         "avg_volume": 43_370_000},
    ),
    "valuation of a loss-maker": (
        121,
        {"Ticker": "PLUG", "Market Cap": "1.58B", "P/E": "-", "Forward P/E": "-", "PEG": "-",
         "P/S": "2.06", "P/B": "2.24", "P/C": "5.64", "P/FCF": "-", "EPS This Y": "80.19%",
         "EPS Next Y": "46.86%", "EPS Past 5Y": "3.27%", "EPS Next 5Y": "59.98%",
         "Sales Past 5Y": "18.29%", "Price": "1.13", "Change": "5.61%",
         "Volume": "79,888,127"},
        {"market_cap": 1_580_000_000, "price_to_sales": 2.06, "price_to_book": 2.24,
         "price_to_cash": 5.64, "earnings_growth": 80.19, "eps_next_5y": 59.98,
         "sales_past_5y": 18.29},
    ),
    "financial of a loss-maker": (
        161,
        {"Ticker": "PLUG", "Market Cap": "1.58B", "Dividend": "-", "ROA": "-45.30%",
         "ROE": "-111.16%", "ROIC": "-80.18%", "Curr R": "2.21", "Quick R": "1.27",
         "LTDebt/Eq": "1.08", "Debt/Eq": "1.26", "Gross M": "-3.02%", "Oper M": "-44.50%",
         "Profit M": "-153.68%", "Earnings": "Nov 09/a", "Price": "1.13", "Change": "5.61%",
         "Volume": "79,888,127"},
        {"market_cap": 1_580_000_000, "roa": -45.30, "roe": -111.16, "roic": -80.18,
         "current_ratio": 2.21, "quick_ratio": 1.27, "lt_debt_to_equity": 1.08,
         "debt_to_equity": 1.26, "gross_margin": -3.02, "operating_margin": -44.50,
         "profit_margin": -153.68},
    ),
}


@pytest.mark.parametrize("view, cells, expected", _SCREENER_ROWS.values(), ids=_SCREENER_ROWS)
def test_build_snapshot_rows_keeps_every_screener_number_in_quote_page_units(
    monkeypatch, view, cells, expected
):
    service = _make_provider_snapshot_service()
    monkeypatch.setattr(service, "EXCHANGES", ("NASDAQ",))
    rows_by_view = {view: [cells]}
    monkeypatch.setattr(
        provider_snapshot_module,
        "read_exchange",
        lambda exchange, *, view: rows_by_view.get(view, []),
    )

    payload = service._build_snapshot_rows()[cells["Ticker"]]["normalized_payload"]

    assert payload == {"symbol": cells["Ticker"], "exchange": "NASDAQ", **expected}


def test_create_snapshot_run_blocks_publish_when_coverage_below_threshold(monkeypatch):
    TestingSessionLocal = _make_session()
    db = TestingSessionLocal()
    db.add_all(
        [
            StockUniverse(
                symbol="AAPL",
                exchange="NASDAQ",
                is_active=True,
                status=UNIVERSE_STATUS_ACTIVE,
                status_reason="active",
            ),
            StockUniverse(
                symbol="MSFT",
                exchange="NASDAQ",
                is_active=True,
                status=UNIVERSE_STATUS_ACTIVE,
                status_reason="active",
            ),
        ]
    )
    db.commit()

    service = _make_provider_snapshot_service()
    monkeypatch.setattr(
        service,
        "_build_snapshot_rows",
        lambda exchange_filter=None, **kwargs: {
            "AAPL": {
                "exchange": "NASDAQ",
                "row_hash": "hash-aapl",
                "normalized_payload": {"symbol": "AAPL", "exchange": "NASDAQ"},
                "raw_payload": {"overview": {"Ticker": "AAPL"}},
            }
        },
    )
    monkeypatch.setattr(settings, "provider_snapshot_min_active_coverage_us", 0.98)
    monkeypatch.setattr(settings, "provider_snapshot_max_missing_ratio_us", 0.005)

    result = service.create_snapshot_run(db, run_mode="publish", publish=True)

    blocked_run = db.query(ProviderSnapshotRun).filter(ProviderSnapshotRun.id == result["run_id"]).one()
    assert result["published"] is False
    assert result["warnings"]
    assert result["coverage_thresholds"]["market"] == "US"
    assert blocked_run.status == "publish_blocked"
    assert db.query(ProviderSnapshotPointer).count() == 0
    db.close()


@pytest.mark.parametrize(
    ("us_name", "hk_name", "requested_market"),
    [
        pytest.param(None, None, "US", id="market_scope_ignores_other_markets"),
        pytest.param("Apple Inc.", "Tencent", "us", id="normalizes_lowercase_market_before_scoping"),
    ],
)
def test_create_snapshot_run_scopes_coverage_to_the_requested_market(
    monkeypatch, us_name, hk_name, requested_market
):
    TestingSessionLocal = _make_session()
    db = TestingSessionLocal()
    db.add_all(
        [
            StockUniverse(
                symbol="AAPL",
                market="US",
                exchange="NASDAQ",
                name=us_name,
                is_active=True,
                status=UNIVERSE_STATUS_ACTIVE,
                status_reason="active",
            ),
            StockUniverse(
                symbol="0700.HK",
                market="HK",
                exchange="XHKG",
                name=hk_name,
                is_active=True,
                status=UNIVERSE_STATUS_ACTIVE,
                status_reason="active",
            ),
        ]
    )
    db.commit()

    service = _make_provider_snapshot_service()
    monkeypatch.setattr(
        service,
        "_build_snapshot_rows",
        lambda exchange_filter=None, **kwargs: {
            "AAPL": {
                "exchange": "NASDAQ",
                "row_hash": "hash-aapl",
                "normalized_payload": {"symbol": "AAPL", "exchange": "NASDAQ"},
                "raw_payload": {"overview": {"Ticker": "AAPL"}},
            }
        },
    )
    monkeypatch.setattr(settings, "provider_snapshot_min_active_coverage_us", 0.98)
    monkeypatch.setattr(settings, "provider_snapshot_max_missing_ratio_us", 0.005)

    result = service.create_snapshot_run(
        db,
        run_mode="publish",
        market=requested_market,
        publish=True,
    )

    assert result["published"] is True
    assert result["coverage"]["active_symbols"] == 1
    assert result["coverage"]["covered_active_symbols"] == 1
    assert result["coverage"]["missing_active_symbols"] == 0
    assert result["coverage_thresholds"]["market"] == "US"
    db.close()


def test_create_snapshot_run_does_not_backfill_weekly_seed_cache_in_generic_path(
    monkeypatch,
):
    TestingSessionLocal = _make_session()
    db = TestingSessionLocal()
    db.add_all(
        [
            StockUniverse(
                symbol="AAPL",
                market="US",
                exchange="NASDAQ",
                name="Apple Inc.",
                is_active=True,
                status=UNIVERSE_STATUS_ACTIVE,
                status_reason="active",
            ),
            StockUniverse(
                symbol="MSFT",
                market="US",
                exchange="NASDAQ",
                name="Microsoft Corp.",
                is_active=True,
                status=UNIVERSE_STATUS_ACTIVE,
                status_reason="active",
            ),
        ]
    )
    db.commit()

    service = _make_provider_snapshot_service(
        fundamentals_cache=_StubFundamentalsCache(
            cached={
                "MSFT": {
                    "symbol": "MSFT",
                    "company_name": "Microsoft Corp.",
                    "market_cap": 3_000_000_000_000,
                }
            }
        )
    )
    monkeypatch.setattr(
        service,
        "_build_snapshot_rows",
        lambda exchange_filter=None, **kwargs: {
            "AAPL": {
                "exchange": "NASDAQ",
                "row_hash": "hash-aapl",
                "normalized_payload": {"symbol": "AAPL", "exchange": "NASDAQ"},
                "raw_payload": {"overview": {"Ticker": "AAPL"}},
            }
        },
    )
    monkeypatch.setattr(settings, "provider_snapshot_min_active_coverage_us", 0.98)
    monkeypatch.setattr(settings, "provider_snapshot_max_missing_ratio_us", 0.005)

    result = service.create_snapshot_run(
        db,
        run_mode="publish",
        market="US",
        publish=True,
    )

    rows = db.query(ProviderSnapshotRow).order_by(ProviderSnapshotRow.symbol.asc()).all()
    assert result["published"] is False
    assert result["coverage"]["active_symbols"] == 2
    assert result["coverage"]["covered_active_symbols"] == 1
    assert result["coverage"]["missing_active_symbols"] == 1
    assert "backfilled_active_symbols" not in result["coverage"]
    assert "backfilled_active_symbols" not in result["parity"]
    assert not any("Backfilled" in warning for warning in result["warnings"])
    assert [row.symbol for row in rows] == ["AAPL"]
    db.close()


@pytest.mark.parametrize(
    ("market", "exchange", "code_width", "suffix"),
    [
        pytest.param("HK", "XHKG", "04d", ".HK", id="HK"),
        pytest.param("KR", "KOSPI", "06d", ".KS", id="KR"),
    ],
)
def test_create_snapshot_run_uses_market_specific_thresholds(monkeypatch, market, exchange, code_width, suffix):
    TestingSessionLocal = _make_session()
    db = TestingSessionLocal()
    db.add_all(
        [
            StockUniverse(
                symbol=f"{code:{code_width}}{suffix}",
                market=market,
                exchange=exchange,
                is_active=True,
                status=UNIVERSE_STATUS_ACTIVE,
                status_reason="active",
            )
            for code in range(1, 11)
        ]
    )
    db.commit()

    service = _make_provider_snapshot_service()
    monkeypatch.setattr(
        service,
        "_build_snapshot_rows",
        lambda exchange_filter=None, **kwargs: {
            f"{code:{code_width}}{suffix}": {
                "exchange": exchange,
                "row_hash": f"hash-{code:{code_width}}",
                "normalized_payload": {"symbol": f"{code:{code_width}}{suffix}", "exchange": exchange},
                "raw_payload": {"overview": {"Ticker": f"{code:{code_width}}{suffix}"}},
            }
            for code in range(1, 8)
        },
    )

    result = service.create_snapshot_run(
        db,
        run_mode="publish",
        snapshot_key=ProviderSnapshotService.snapshot_key_for_market(market),
        market=market,
        publish=True,
    )

    assert result["published"] is True
    assert result["coverage"]["active_symbols"] == 10
    assert result["coverage"]["covered_active_symbols"] == 7
    assert result["coverage_thresholds"]["market"] == market
    assert result["coverage_thresholds"]["active_coverage"] == pytest.approx(0.7)
    assert result["coverage_thresholds"]["missing_ratio"] == pytest.approx(0.3)
    db.close()


def test_coverage_gate_resolves_thresholds_for_every_weekly_reference_market():
    """Regression: ensure every market in WEEKLY_REFERENCE_MARKETS has the
    pair of ``provider_snapshot_min_active_coverage_<m>`` /
    ``provider_snapshot_max_missing_ratio_<m>`` settings defined.

    ``_coverage_gate`` reads these via plain ``getattr`` (no default), so a
    missing pair raises ``AttributeError`` at runtime — surfaced as a hard
    failure of ``create_snapshot_run`` / ``publish_market_snapshot_run``.
    Adding a market to WEEKLY_REFERENCE_MARKETS without adding the matching
    settings is what regressed DE in the first cut of this PR.
    """
    from app.services.provider_snapshot_service import WEEKLY_REFERENCE_MARKETS

    service = _make_provider_snapshot_service()
    coverage_stats = {
        "active_symbols": 100,
        "covered_active_symbols": 80,
        "missing_active_symbols": 20,
    }
    for market in WEEKLY_REFERENCE_MARKETS:
        ok, warnings, thresholds = service._coverage_gate(coverage_stats, market=market)
        assert thresholds["market"] == market, market
        assert isinstance(thresholds["min_active_coverage"], float), market
        assert isinstance(thresholds["max_missing_ratio"], float), market
        # warnings list may be non-empty if the synthetic stats fall below
        # the market's threshold — that's not the regression we're guarding.
        assert isinstance(ok, bool)
        assert isinstance(warnings, list)


def test_hydrate_published_snapshot_fetches_yahoo_only_fields_for_missing_scan_data():
    TestingSessionLocal = _make_session()
    db = TestingSessionLocal()
    db.add(
        StockUniverse(
            symbol="AAPL",
            exchange="NASDAQ",
            is_active=True,
            status=UNIVERSE_STATUS_ACTIVE,
            status_reason="active",
        )
    )
    run = ProviderSnapshotRun(
        snapshot_key=ProviderSnapshotService.SNAPSHOT_KEY_FUNDAMENTALS,
        run_mode="publish",
        status="published",
        source_revision="fundamentals_v1:20260319010101",
        created_at=datetime.utcnow(),
        published_at=datetime.utcnow(),
    )
    db.add(run)
    db.flush()
    db.add(
        ProviderSnapshotRow(
            run_id=run.id,
            symbol="AAPL",
            exchange="NASDAQ",
            row_hash="row-hash",
            normalized_payload_json=json.dumps(
                {"symbol": "AAPL", "exchange": "NASDAQ", "market_cap": 1000, "sector": "Tech"}
            ),
            raw_payload_json=json.dumps({"overview": {"Ticker": "AAPL"}}),
        )
    )
    db.add(
        ProviderSnapshotPointer(
            snapshot_key=ProviderSnapshotService.SNAPSHOT_KEY_FUNDAMENTALS,
            run_id=run.id,
        )
    )
    db.commit()

    service = _make_provider_snapshot_service()
    service.fundamentals_cache = _StubFundamentalsCache()
    service.price_cache = _StubPriceCache()
    service.technical_calc = _StubTechnicalCalc()
    service._fetch_yahoo_only_fields = lambda symbol: {
        "ipo_date": date(2020, 1, 2),
        "first_trade_date": 1577923200,
        "eps_growth_qq": 12.3,
        "sales_growth_qq": 4.5,
        "eps_growth_yy": 22.0,
        "sales_growth_yy": 9.0,
        "recent_quarter_date": "2025-12-31",
        "previous_quarter_date": "2025-09-30",
        "eps_5yr_cagr": 18.1,
        "eps_q1_yoy": 15.0,
        "eps_q2_yoy": 13.0,
        "eps_raw_score": 78.0,
        "eps_years_available": 5,
        "market_cap": 1_000,
        "shares_outstanding": 50_000_000,
        "event_calendar_as_of_date": date.today(),
        "next_earnings_date": None,
        "yahoo_profile_refreshed_at": "2026-03-19T00:00:00",
        "yahoo_statements_refreshed_at": "2026-03-19T00:00:00",
    }

    stats = service.hydrate_published_snapshot(db)

    stored = service.fundamentals_cache.stored["AAPL"]
    assert stats["yahoo_hydrated"] == 1
    assert stats["missing_yahoo"] == 0
    assert stored["ipo_date"] == date(2020, 1, 2)
    assert stored["first_trade_date"] == 1577923200
    assert stored["eps_growth_qq"] == 12.3
    assert stored["data_source"] == "snapshot"
    db.close()


def test_hydrate_published_snapshot_can_skip_yahoo_when_disabled():
    TestingSessionLocal = _make_session()
    db = TestingSessionLocal()
    db.add(
        StockUniverse(
            symbol="AAPL",
            exchange="NASDAQ",
            is_active=True,
            status=UNIVERSE_STATUS_ACTIVE,
            status_reason="active",
        )
    )
    run = ProviderSnapshotRun(
        snapshot_key=ProviderSnapshotService.SNAPSHOT_KEY_FUNDAMENTALS,
        run_mode="publish",
        status="published",
        source_revision="fundamentals_v1:20260319010101",
        created_at=datetime.utcnow(),
        published_at=datetime.utcnow(),
    )
    db.add(run)
    db.flush()
    db.add(
        ProviderSnapshotRow(
            run_id=run.id,
            symbol="AAPL",
            exchange="NASDAQ",
            row_hash="row-hash",
            normalized_payload_json=json.dumps({"symbol": "AAPL", "exchange": "NASDAQ", "market_cap": 1000}),
            raw_payload_json=None,
        )
    )
    db.add(
        ProviderSnapshotPointer(
            snapshot_key=ProviderSnapshotService.SNAPSHOT_KEY_FUNDAMENTALS,
            run_id=run.id,
        )
    )
    db.commit()

    service = _make_provider_snapshot_service()
    service.fundamentals_cache = _StubFundamentalsCache()
    service.price_cache = _StubPriceCache()
    service.technical_calc = _StubTechnicalCalc()
    yahoo_calls: list[str] = []
    service._fetch_yahoo_only_fields = lambda symbol: yahoo_calls.append(symbol) or {}

    stats = service.hydrate_published_snapshot(db, allow_yahoo_hydration=False)

    assert stats["yahoo_hydrated"] == 0
    assert stats["missing_yahoo"] == 1
    assert yahoo_calls == []
    db.close()


def test_hydrate_published_snapshot_does_not_count_a_row_that_was_not_saved():
    db = _make_session()()
    run = ProviderSnapshotRun(
        snapshot_key=ProviderSnapshotService.SNAPSHOT_KEY_FUNDAMENTALS,
        run_mode="publish",
        status="published",
        source_revision="fundamentals_v1:20260319010101",
        created_at=datetime.utcnow(),
        published_at=datetime.utcnow(),
    )
    db.add(run)
    db.flush()
    for symbol in ("AAPL", "MSFT"):
        db.add(
            StockUniverse(
                symbol=symbol,
                exchange="NASDAQ",
                is_active=True,
                status=UNIVERSE_STATUS_ACTIVE,
                status_reason="active",
            )
        )
        db.add(
            ProviderSnapshotRow(
                run_id=run.id,
                symbol=symbol,
                exchange="NASDAQ",
                row_hash=symbol,
                normalized_payload_json=json.dumps({"symbol": symbol, "market_cap": 1000}),
            )
        )
    db.add(
        ProviderSnapshotPointer(
            snapshot_key=ProviderSnapshotService.SNAPSHOT_KEY_FUNDAMENTALS,
            run_id=run.id,
        )
    )
    db.commit()
    cache = _StubFundamentalsCache(fail_symbols={"MSFT"})
    service = _make_provider_snapshot_service(fundamentals_cache=cache, price_cache=_StubPriceCache())
    service.technical_calc = _StubTechnicalCalc()

    stats = service.hydrate_published_snapshot(db, allow_yahoo_hydration=False)

    assert set(cache.stored) == {"AAPL"}
    assert stats["hydrated"] == 1
    db.close()


def test_hydrate_published_snapshot_skips_unsupported_yahoo_symbols():
    TestingSessionLocal = _make_session()
    db = TestingSessionLocal()
    db.add_all(
        [
            StockUniverse(
                symbol="AAPL",
                exchange="NASDAQ",
                is_active=True,
                status=UNIVERSE_STATUS_ACTIVE,
                status_reason="active",
            ),
            StockUniverse(
                symbol="BIII-U",
                exchange="NASDAQ",
                is_active=True,
                status=UNIVERSE_STATUS_ACTIVE,
                status_reason="active",
            ),
        ]
    )
    run = ProviderSnapshotRun(
        snapshot_key=ProviderSnapshotService.SNAPSHOT_KEY_FUNDAMENTALS,
        run_mode="publish",
        status="published",
        source_revision="fundamentals_v1:20260404161000",
        created_at=datetime.utcnow(),
        published_at=datetime.utcnow(),
    )
    db.add(run)
    db.flush()
    for symbol in ("AAPL", "BIII-U"):
        db.add(
            ProviderSnapshotRow(
                run_id=run.id,
                symbol=symbol,
                exchange="NASDAQ",
                row_hash=f"row-hash-{symbol}",
                normalized_payload_json=json.dumps({"symbol": symbol, "exchange": "NASDAQ", "market_cap": 1000}),
                raw_payload_json=None,
            )
        )
    db.add(
        ProviderSnapshotPointer(
            snapshot_key=ProviderSnapshotService.SNAPSHOT_KEY_FUNDAMENTALS,
            run_id=run.id,
        )
    )
    db.commit()

    class _RecordingPriceCache:
        def __init__(self):
            self.live_calls: list[tuple[list[str], str]] = []
            self.cached_only_fresh_calls: list[tuple[list[str], str]] = []

        def get_many(self, symbols, period="2y"):
            self.live_calls.append((list(symbols), period))
            return {symbol: None for symbol in symbols}

        def get_many_cached_only_fresh(self, symbols, period="2y"):
            self.cached_only_fresh_calls.append((list(symbols), period))
            return {symbol: None for symbol in symbols}

    service = _make_provider_snapshot_service()
    service.fundamentals_cache = _StubFundamentalsCache()
    service.price_cache = _RecordingPriceCache()
    service.technical_calc = _StubTechnicalCalc()
    yahoo_calls: list[str] = []
    service._fetch_yahoo_only_fields = lambda symbol: yahoo_calls.append(symbol) or {}

    stats = service.hydrate_published_snapshot(db, allow_yahoo_hydration=True)

    assert service.price_cache.live_calls == [(["AAPL"], "2y")]
    assert service.price_cache.cached_only_fresh_calls == [(["BIII-U"], "2y")]
    assert yahoo_calls == ["AAPL", "BIII-U"]
    assert stats["missing_prices"] == 2
    assert stats["skipped_yahoo_price_symbols"] == 1
    assert stats["skipped_yahoo_field_symbols"] == 0
    db.close()


def test_hydrate_published_snapshot_emits_progress_events():
    TestingSessionLocal = _make_session()
    db = TestingSessionLocal()
    db.add(
        StockUniverse(
            symbol="AAPL",
            exchange="NASDAQ",
            is_active=True,
            status=UNIVERSE_STATUS_ACTIVE,
            status_reason="active",
        )
    )
    run = ProviderSnapshotRun(
        snapshot_key=ProviderSnapshotService.SNAPSHOT_KEY_FUNDAMENTALS,
        run_mode="publish",
        status="published",
        source_revision="fundamentals_v1:20260404161000",
        created_at=datetime.utcnow(),
        published_at=datetime.utcnow(),
    )
    db.add(run)
    db.flush()
    db.add(
        ProviderSnapshotRow(
            run_id=run.id,
            symbol="AAPL",
            exchange="NASDAQ",
            row_hash="row-hash",
            normalized_payload_json=json.dumps({"symbol": "AAPL", "exchange": "NASDAQ", "market_cap": 1000}),
            raw_payload_json=None,
        )
    )
    db.add(
        ProviderSnapshotPointer(
            snapshot_key=ProviderSnapshotService.SNAPSHOT_KEY_FUNDAMENTALS,
            run_id=run.id,
        )
    )
    db.commit()

    service = _make_provider_snapshot_service()
    service.fundamentals_cache = _StubFundamentalsCache()
    service.price_cache = _StubPriceCache()
    service.technical_calc = _StubTechnicalCalc()
    progress_events: list[dict[str, object]] = []

    service.hydrate_published_snapshot(
        db,
        allow_yahoo_hydration=False,
        progress_callback=progress_events.append,
    )

    assert progress_events[0]["stage"] == "hydrate_start"
    assert progress_events[0]["total_symbols"] == 1
    assert progress_events[1]["stage"] == "hydrate_chunk_complete"
    assert progress_events[1]["processed_symbols"] == 1
    assert progress_events[1]["percent_complete"] == 100.0
    db.close()


def test_hydrate_all_published_snapshots_falls_back_to_legacy_snapshot_key():
    TestingSessionLocal = _make_session()
    db = TestingSessionLocal()
    run = ProviderSnapshotRun(
        snapshot_key="fundamentals_v1",
        run_mode="publish",
        status="published",
        source_revision="fundamentals_v1:20260416110000",
        created_at=datetime.utcnow(),
        published_at=datetime.utcnow(),
    )
    db.add(run)
    db.flush()
    db.add(
        ProviderSnapshotPointer(
            snapshot_key="fundamentals_v1",
            run_id=run.id,
        )
    )
    db.commit()

    service = _make_provider_snapshot_service()
    hydrate_calls: list[str] = []

    def fake_hydrate(db, *, snapshot_key=ProviderSnapshotService.SNAPSHOT_KEY_FUNDAMENTALS, **kwargs):
        hydrate_calls.append(snapshot_key)
        return {"snapshot_key": snapshot_key}

    service.hydrate_published_snapshot = fake_hydrate

    result = service.hydrate_all_published_snapshots(db, allow_yahoo_hydration=False)

    assert hydrate_calls == ["fundamentals_v1"]
    assert result == {"US": {"snapshot_key": "fundamentals_v1"}}
    db.close()


def test_get_snapshot_stats_falls_back_to_legacy_snapshot_key():
    TestingSessionLocal = _make_session()
    db = TestingSessionLocal()
    run = ProviderSnapshotRun(
        snapshot_key="fundamentals_v1",
        run_mode="publish",
        status="published",
        source_revision="fundamentals_v1:20260416110000",
        coverage_stats_json=json.dumps({"active_symbols": 1, "covered_active_symbols": 1}),
        parity_stats_json=json.dumps({"missing_active_symbols": []}),
        created_at=datetime.utcnow(),
        published_at=datetime.utcnow(),
    )
    db.add(run)
    db.flush()
    db.add(
        ProviderSnapshotPointer(
            snapshot_key="fundamentals_v1",
            run_id=run.id,
        )
    )
    db.commit()

    service = _make_provider_snapshot_service()
    stats = service.get_snapshot_stats(db)

    assert stats["published_snapshot_revision"] == "fundamentals_v1:20260416110000"
    assert stats["snapshot_coverage"] == {"active_symbols": 1, "covered_active_symbols": 1}
    assert stats["parity_summary"] == {"missing_active_symbols": []}
    db.close()


def test_snapshot_active_coverage_ignores_status_active_rows_marked_inactive(monkeypatch):
    TestingSessionLocal = _make_session()
    db = TestingSessionLocal()
    db.add_all(
        [
            StockUniverse(
                symbol="AAPL",
                exchange="NASDAQ",
                is_active=True,
                status=UNIVERSE_STATUS_ACTIVE,
                status_reason="active",
            ),
            StockUniverse(
                symbol="OLD",
                exchange="NYSE",
                is_active=False,
                status=UNIVERSE_STATUS_ACTIVE,
                status_reason=None,
            ),
        ]
    )
    db.commit()

    service = _make_provider_snapshot_service()
    monkeypatch.setattr(
        service,
        "_build_snapshot_rows",
        lambda exchange_filter=None, **kwargs: {
            "AAPL": {
                "exchange": "NASDAQ",
                "row_hash": "hash-aapl",
                "normalized_payload": {"symbol": "AAPL", "exchange": "NASDAQ"},
                "raw_payload": {"overview": {"Ticker": "AAPL"}},
            }
        },
    )
    result = service.create_snapshot_run(db, run_mode="preview", publish=False)

    assert result["coverage"]["active_symbols"] == 1
    assert result["coverage"]["covered_active_symbols"] == 1
    assert result["coverage"]["missing_active_symbols"] == 0
    db.close()


def test_weekly_reference_bundle_round_trips_active_universe_and_enriched_snapshot(tmp_path):
    TestingSessionLocal = _make_session()
    db = TestingSessionLocal()
    db.add_all(
        [
            StockUniverse(
                symbol="AAPL",
                market="US",
                exchange="NASDAQ",
                currency="USD",
                timezone="America/New_York",
                local_code="AAPL",
                is_active=True,
                status=UNIVERSE_STATUS_ACTIVE,
                status_reason="active",
                sector="Technology",
                industry="Software",
                market_cap=123.0,
            ),
            StockUniverse(
                symbol="0700.HK",
                market="HK",
                exchange="HKEX",
                currency="HKD",
                timezone="Asia/Hong_Kong",
                local_code="0700",
                is_active=True,
                status=UNIVERSE_STATUS_ACTIVE,
                status_reason="active",
                sector="Technology",
                industry="Internet Content & Information",
                market_cap=456.0,
            ),
            StockUniverse(
                symbol="OLD",
                exchange="NYSE",
                is_active=False,
                status=UNIVERSE_STATUS_ACTIVE,
                status_reason=None,
            ),
        ]
    )
    run = ProviderSnapshotRun(
        snapshot_key=ProviderSnapshotService.SNAPSHOT_KEY_FUNDAMENTALS,
        run_mode="publish",
        status="published",
        source_revision="fundamentals_v1_us:20260402081000",
        coverage_stats_json=json.dumps({"active_symbols": 1, "covered_active_symbols": 1, "missing_active_symbols": 0}),
        parity_stats_json=json.dumps({"missing_active_symbols": []}),
        warnings_json=json.dumps([]),
        symbols_total=1,
        symbols_published=1,
        created_at=datetime.utcnow(),
        published_at=datetime.utcnow(),
    )
    db.add(run)
    db.flush()
    db.add(
        ProviderSnapshotRow(
            run_id=run.id,
            symbol="AAPL",
            exchange="NASDAQ",
            row_hash="row-hash",
            normalized_payload_json=json.dumps({"symbol": "AAPL", "exchange": "NASDAQ", "market_cap": 1000}),
            raw_payload_json=json.dumps({"overview": {"Ticker": "AAPL"}}),
        )
    )
    db.add(
        ProviderSnapshotPointer(
            snapshot_key=ProviderSnapshotService.SNAPSHOT_KEY_FUNDAMENTALS,
            run_id=run.id,
        )
    )
    db.commit()

    service = _make_provider_snapshot_service()
    service.fundamentals_cache = _StubFundamentalsCache(
        cached={
            "AAPL": {
                "ipo_date": date(2020, 1, 2),
                "first_trade_date": 1577923200,
                "eps_growth_qq": 12.3,
                "sales_growth_qq": 4.5,
                "eps_growth_yy": 22.0,
                "sales_growth_yy": 9.0,
                "description_yfinance": "Long summary",
            }
        }
    )

    bundle_path = tmp_path / "weekly-reference-20260402.json.gz"
    latest_manifest_path = tmp_path / "weekly-reference-latest.json"
    export_stats = service.export_weekly_reference_bundle(
        db,
        output_path=bundle_path,
        bundle_asset_name=bundle_path.name,
        latest_manifest_path=latest_manifest_path,
    )

    with gzip.open(bundle_path, "rt", encoding="utf-8") as fh:
        payload = json.load(fh)

    assert export_stats["rows"] == 1
    assert export_stats["universe_rows"] == 1
    assert export_stats["market"] == "US"
    assert payload["schema_version"] == ProviderSnapshotService.WEEKLY_REFERENCE_BUNDLE_SCHEMA_VERSION
    assert payload["market"] == "US"
    assert len(payload["snapshot"]["rows"]) == 1
    assert payload["snapshot"]["rows"][0]["normalized_payload"]["ipo_date"] == "2020-01-02"
    assert payload["snapshot"]["rows"][0]["normalized_payload"]["description_yfinance"] == "Long summary"
    assert len(payload["universe"]) == 1
    us_row = payload["universe"][0]
    assert us_row["symbol"] == "AAPL"
    assert us_row["market"] == "US"

    manifest = json.loads(latest_manifest_path.read_text(encoding="utf-8"))
    assert manifest["bundle_asset_name"] == bundle_path.name
    assert manifest["sha256"]
    assert manifest["market"] == "US"

    unrelated_run = ProviderSnapshotRun(
        snapshot_key="other_snapshot",
        run_mode="publish",
        status="published",
        source_revision="other-snapshot:20260401000000",
    )
    db.add(unrelated_run)
    db.flush()
    db.add(
        ProviderSnapshotRow(
            run_id=unrelated_run.id,
            symbol="QQQ",
            exchange="NASDAQ",
            row_hash="other-row-hash",
            normalized_payload_json=json.dumps({"symbol": "QQQ"}),
            raw_payload_json=None,
        )
    )
    db.add(
        ProviderSnapshotPointer(
            snapshot_key="other_snapshot",
            run_id=unrelated_run.id,
        )
    )
    db.commit()

    import_stats = service.import_weekly_reference_bundle(db, input_path=bundle_path)

    imported_run = service.get_published_run(db)
    imported_row = db.query(ProviderSnapshotRow).filter(ProviderSnapshotRow.run_id == imported_run.id).one()
    imported_payload = json.loads(imported_row.normalized_payload_json)
    imported_universe_rows = db.query(StockUniverse).order_by(StockUniverse.symbol.asc()).all()
    imported_symbols = [row.symbol for row in imported_universe_rows]
    imported_hk_row = next(row for row in imported_universe_rows if row.symbol == "0700.HK")

    assert import_stats["rows"] == 1
    assert import_stats["universe_rows"] == 1
    assert import_stats["market"] == "US"
    assert import_stats["hydrate_cache"] is True
    assert import_stats["hydrate_mode"] == "static"
    assert import_stats["hydrated_symbols"] == 1
    assert imported_run.source_revision == "fundamentals_v1_us:20260402081000"
    assert imported_payload["ipo_date"] == "2020-01-02"
    assert imported_symbols == ["0700.HK", "AAPL"]
    assert imported_hk_row.market == "HK"
    assert service.fundamentals_cache.stored["AAPL"]["data_source"] == "bundle_import"
    assert db.query(ProviderSnapshotRun).filter(
        ProviderSnapshotRun.snapshot_key == ProviderSnapshotService.SNAPSHOT_KEY_FUNDAMENTALS
    ).count() == 1
    assert db.query(ProviderSnapshotRun).filter(
        ProviderSnapshotRun.snapshot_key == "other_snapshot"
    ).count() == 1
    assert db.query(ProviderSnapshotPointer).count() == 2
    db.close()


@pytest.mark.parametrize(
    ("market", "symbol", "exchange", "expected_symbols"),
    [
        ("HK", "0700.HK", "XHKG", ["0700.HK", "AAPL", "2330.TW"]),
        ("JP", "7203.T", "XTKS", ["2330.TW", "7203.T", "AAPL"]),
    ],
)
def test_import_weekly_reference_bundle_preserves_other_market_universe_rows(
    tmp_path,
    market,
    symbol,
    exchange,
    expected_symbols,
):
    TestingSessionLocal = _make_session()
    db = TestingSessionLocal()
    db.add_all(
        [
            StockUniverse(
                symbol="AAPL",
                market="US",
                exchange="NASDAQ",
                is_active=True,
                status=UNIVERSE_STATUS_ACTIVE,
                status_reason="active",
            ),
            StockUniverse(
                symbol="2330.TW",
                market="TW",
                exchange="TWSE",
                is_active=True,
                status=UNIVERSE_STATUS_ACTIVE,
                status_reason="active",
            ),
        ]
    )
    db.commit()

    service = _make_provider_snapshot_service()
    snapshot_key = ProviderSnapshotService.snapshot_key_for_market(market)
    bundle_path = tmp_path / f"weekly-reference-{market.lower()}.json.gz"
    payload = {
        "schema_version": service.WEEKLY_REFERENCE_BUNDLE_SCHEMA_VERSION,
        "market": market,
        "generated_at": "2026-04-11T12:00:00Z",
        "as_of_date": "2026-04-11",
        "snapshot": {
            "snapshot_key": snapshot_key,
            "run_mode": "publish",
            "status": "published",
            "source_revision": f"{snapshot_key}:20260411120000",
            "created_at": "2026-04-11T12:00:00Z",
            "published_at": "2026-04-11T12:00:00Z",
            "rows": [
                {
                    "symbol": symbol,
                    "exchange": exchange,
                    "row_hash": "row-hash-1",
                    "normalized_payload": {
                        "symbol": symbol,
                        "exchange": exchange,
                        "market": market,
                    },
                }
            ],
        },
        "universe": [
            {
                "symbol": symbol,
                "exchange": exchange,
                "market": market,
                "is_active": True,
                "status": UNIVERSE_STATUS_ACTIVE,
            }
        ],
    }
    with gzip.open(bundle_path, "wt", encoding="utf-8") as fh:
        json.dump(payload, fh, sort_keys=True)

    service.import_weekly_reference_bundle(db, input_path=bundle_path)

    imported_symbols = [
        row.symbol
        for row in db.query(StockUniverse).order_by(StockUniverse.symbol.asc()).all()
    ]
    assert imported_symbols == sorted(expected_symbols)
    db.close()


def test_import_weekly_reference_bundle_seeds_lifecycle_events_for_pit_static_build(
    tmp_path,
):
    TestingSessionLocal = _make_session()
    db = TestingSessionLocal()
    service = _make_provider_snapshot_service()
    snapshot_key = ProviderSnapshotService.snapshot_key_for_market("HK")
    bundle_path = tmp_path / "weekly-reference-hk.json.gz"
    payload = {
        "schema_version": service.WEEKLY_REFERENCE_BUNDLE_SCHEMA_VERSION,
        "market": "HK",
        "generated_at": "2026-07-23T12:00:00Z",
        "as_of_date": "2026-07-23",
        "snapshot": {
            "snapshot_key": snapshot_key,
            "run_mode": "publish",
            "status": "published",
            "source_revision": f"{snapshot_key}:20260723120000",
            "created_at": "2026-07-23T12:00:00Z",
            "published_at": "2026-07-23T12:00:00Z",
            "rows": [
                {
                    "symbol": "0700.HK",
                    "exchange": "XHKG",
                    "row_hash": "row-hash-hk",
                    "normalized_payload": {
                        "symbol": "0700.HK",
                        "exchange": "XHKG",
                        "market": "HK",
                    },
                }
            ],
        },
        "universe": [
            {
                "symbol": "0700.HK",
                "exchange": "XHKG",
                "market": "HK",
                "is_active": True,
                "status": UNIVERSE_STATUS_ACTIVE,
                "first_seen_at": "2026-07-23T00:00:00+00:00",
            }
        ],
    }
    with gzip.open(bundle_path, "wt", encoding="utf-8") as fh:
        json.dump(payload, fh, sort_keys=True)

    service.import_weekly_reference_bundle(
        db,
        input_path=bundle_path,
        hydrate_cache=False,
    )

    snapshot = PointInTimeUniverseService(
        market_calendar=_StaticImportCalendarStub()
    ).resolve(db, market="HK", as_of_date=date(2026, 7, 23))
    event = (
        db.query(StockUniverseStatusEvent)
        .filter(
            StockUniverseStatusEvent.symbol == "0700.HK",
            StockUniverseStatusEvent.event_type == UNIVERSE_EVENT_STATUS_CHANGED,
        )
        .one()
    )
    event_at = event.created_at
    if event_at.tzinfo is None:
        event_at = event_at.replace(tzinfo=UTC)

    assert snapshot.symbols == ("0700.HK",)
    assert event.new_status == UNIVERSE_STATUS_ACTIVE
    assert event.trigger_source == "weekly_reference_import"
    assert event_at < datetime(2026, 7, 23, 16, tzinfo=UTC)
    db.close()


def test_import_weekly_reference_bundle_reactivation_seed_supersedes_newer_inactive_event(
    tmp_path,
):
    TestingSessionLocal = _make_session()
    db = TestingSessionLocal()
    service = _make_provider_snapshot_service()
    snapshot_key = ProviderSnapshotService.snapshot_key_for_market("HK")
    db.add(
        StockUniverse(
            symbol="0700.HK",
            market="HK",
            exchange="XHKG",
            currency="HKD",
            timezone="Asia/Hong_Kong",
            local_code="0700",
            is_active=False,
            status=UNIVERSE_STATUS_INACTIVE_MANUAL,
            first_seen_at=datetime(2026, 1, 1, tzinfo=UTC),
        )
    )
    db.add_all(
        [
            StockUniverseStatusEvent(
                symbol="0700.HK",
                event_type=UNIVERSE_EVENT_STATUS_CHANGED,
                new_status=UNIVERSE_STATUS_ACTIVE,
                trigger_source="test",
                created_at=datetime(2026, 1, 1, tzinfo=UTC),
            ),
            StockUniverseStatusEvent(
                symbol="0700.HK",
                event_type=UNIVERSE_EVENT_STATUS_CHANGED,
                new_status=UNIVERSE_STATUS_INACTIVE_MANUAL,
                trigger_source="test",
                created_at=datetime(2026, 7, 22, 12, tzinfo=UTC),
            ),
        ]
    )
    db.commit()
    bundle_path = tmp_path / "weekly-reference-hk.json.gz"
    payload = {
        "schema_version": service.WEEKLY_REFERENCE_BUNDLE_SCHEMA_VERSION,
        "market": "HK",
        "generated_at": "2026-07-23T12:00:00Z",
        "as_of_date": "2026-07-23",
        "snapshot": {
            "snapshot_key": snapshot_key,
            "run_mode": "publish",
            "status": "published",
            "source_revision": f"{snapshot_key}:20260723120000",
            "created_at": "2026-07-23T12:00:00Z",
            "published_at": "2026-07-23T12:00:00Z",
            "rows": [
                {
                    "symbol": "0700.HK",
                    "exchange": "XHKG",
                    "row_hash": "row-hash-hk",
                    "normalized_payload": {
                        "symbol": "0700.HK",
                        "exchange": "XHKG",
                        "market": "HK",
                    },
                }
            ],
        },
        "universe": [
            {
                "symbol": "0700.HK",
                "exchange": "XHKG",
                "market": "HK",
                "is_active": True,
                "status": UNIVERSE_STATUS_ACTIVE,
                "first_seen_at": "2026-01-01T00:00:00+00:00",
            }
        ],
    }
    with gzip.open(bundle_path, "wt", encoding="utf-8") as fh:
        json.dump(payload, fh, sort_keys=True)

    service.import_weekly_reference_bundle(
        db,
        input_path=bundle_path,
        hydrate_cache=False,
    )

    snapshot = PointInTimeUniverseService(
        market_calendar=_StaticImportCalendarStub()
    ).resolve(db, market="HK", as_of_date=date(2026, 7, 23))
    events = (
        db.query(StockUniverseStatusEvent)
        .filter(
            StockUniverseStatusEvent.symbol == "0700.HK",
            StockUniverseStatusEvent.event_type == UNIVERSE_EVENT_STATUS_CHANGED,
        )
        .order_by(StockUniverseStatusEvent.created_at.asc())
        .all()
    )

    assert snapshot.symbols == ("0700.HK",)
    assert [event.new_status for event in events] == [
        UNIVERSE_STATUS_ACTIVE,
        UNIVERSE_STATUS_INACTIVE_MANUAL,
        UNIVERSE_STATUS_ACTIVE,
    ]
    db.close()


def test_import_weekly_reference_bundle_uses_local_midnight_lifecycle_seed_for_us(
    tmp_path,
):
    TestingSessionLocal = _make_session()
    db = TestingSessionLocal()
    service = _make_provider_snapshot_service()
    snapshot_key = ProviderSnapshotService.snapshot_key_for_market("US")
    db.add(
        StockUniverseStatusEvent(
            symbol="AAPL",
            event_type=UNIVERSE_EVENT_STATUS_CHANGED,
            new_status=UNIVERSE_STATUS_INACTIVE_MANUAL,
            trigger_source="test",
            created_at=datetime(2026, 1, 1, tzinfo=UTC),
        )
    )
    db.commit()
    bundle_path = tmp_path / "weekly-reference-us.json.gz"
    payload = {
        "schema_version": service.WEEKLY_REFERENCE_BUNDLE_SCHEMA_VERSION,
        "market": "US",
        "generated_at": "2026-07-23T12:00:00Z",
        "as_of_date": "2026-07-23",
        "snapshot": {
            "snapshot_key": snapshot_key,
            "run_mode": "publish",
            "status": "published",
            "source_revision": f"{snapshot_key}:20260723120000",
            "created_at": "2026-07-23T12:00:00Z",
            "published_at": "2026-07-23T12:00:00Z",
            "rows": [
                {
                    "symbol": "AAPL",
                    "exchange": "NASDAQ",
                    "row_hash": "row-hash-us",
                    "normalized_payload": {
                        "symbol": "AAPL",
                        "exchange": "NASDAQ",
                        "market": "US",
                    },
                }
            ],
        },
        "universe": [
            {
                "symbol": "AAPL",
                "exchange": "NASDAQ",
                "market": "US",
                "is_active": True,
                "status": UNIVERSE_STATUS_ACTIVE,
                "first_seen_at": "2026-01-01T00:00:00+00:00",
            }
        ],
    }
    with gzip.open(bundle_path, "wt", encoding="utf-8") as fh:
        json.dump(payload, fh, sort_keys=True)

    service.import_weekly_reference_bundle(
        db,
        input_path=bundle_path,
        hydrate_cache=False,
    )

    resolver = PointInTimeUniverseService(market_calendar=_StaticImportCalendarStub())
    previous_snapshot = resolver.resolve(db, market="US", as_of_date=date(2026, 7, 22))
    imported_snapshot = resolver.resolve(db, market="US", as_of_date=date(2026, 7, 23))
    event = (
        db.query(StockUniverseStatusEvent)
        .filter(
            StockUniverseStatusEvent.symbol == "AAPL",
            StockUniverseStatusEvent.event_type == UNIVERSE_EVENT_STATUS_CHANGED,
            StockUniverseStatusEvent.trigger_source == "weekly_reference_import",
        )
        .one()
    )
    imported_row = db.query(StockUniverse).filter(StockUniverse.symbol == "AAPL").one()
    event_at = event.created_at
    if event_at.tzinfo is None:
        event_at = event_at.replace(tzinfo=UTC)
    first_seen_at = imported_row.first_seen_at
    if first_seen_at.tzinfo is None:
        first_seen_at = first_seen_at.replace(tzinfo=UTC)

    assert previous_snapshot.symbols == ()
    assert imported_snapshot.symbols == ("AAPL",)
    assert event_at == datetime(2026, 7, 23, 4, tzinfo=UTC)
    assert first_seen_at == datetime(2026, 1, 1, tzinfo=UTC)
    db.close()


def test_import_weekly_reference_bundle_clamps_first_seen_to_seed_without_prior_events_for_us(
    tmp_path,
):
    TestingSessionLocal = _make_session()
    db = TestingSessionLocal()
    service = _make_provider_snapshot_service()
    snapshot_key = ProviderSnapshotService.snapshot_key_for_market("US")
    bundle_path = tmp_path / "weekly-reference-us.json.gz"
    payload = {
        "schema_version": service.WEEKLY_REFERENCE_BUNDLE_SCHEMA_VERSION,
        "market": "US",
        "generated_at": "2026-07-23T12:00:00Z",
        "as_of_date": "2026-07-23",
        "snapshot": {
            "snapshot_key": snapshot_key,
            "run_mode": "publish",
            "status": "published",
            "source_revision": f"{snapshot_key}:20260723120000",
            "created_at": "2026-07-23T12:00:00Z",
            "published_at": "2026-07-23T12:00:00Z",
            "rows": [
                {
                    "symbol": "AAPL",
                    "exchange": "NASDAQ",
                    "row_hash": "row-hash-us",
                    "normalized_payload": {
                        "symbol": "AAPL",
                        "exchange": "NASDAQ",
                        "market": "US",
                    },
                }
            ],
        },
        "universe": [
            {
                "symbol": "AAPL",
                "exchange": "NASDAQ",
                "market": "US",
                "is_active": True,
                "status": UNIVERSE_STATUS_ACTIVE,
                "first_seen_at": "2026-07-23T00:00:00+00:00",
            }
        ],
    }
    with gzip.open(bundle_path, "wt", encoding="utf-8") as fh:
        json.dump(payload, fh, sort_keys=True)

    service.import_weekly_reference_bundle(
        db,
        input_path=bundle_path,
        hydrate_cache=False,
    )

    resolver = PointInTimeUniverseService(market_calendar=_StaticImportCalendarStub())
    previous_snapshot = resolver.resolve(db, market="US", as_of_date=date(2026, 7, 22))
    imported_snapshot = resolver.resolve(db, market="US", as_of_date=date(2026, 7, 23))
    imported_row = db.query(StockUniverse).filter(StockUniverse.symbol == "AAPL").one()
    first_seen_at = imported_row.first_seen_at
    if first_seen_at.tzinfo is None:
        first_seen_at = first_seen_at.replace(tzinfo=UTC)

    assert previous_snapshot.symbols == ()
    assert imported_snapshot.symbols == ("AAPL",)
    assert first_seen_at == datetime(2026, 7, 23, 4, tzinfo=UTC)
    db.close()


def test_import_weekly_reference_bundle_clamps_weekend_seed_to_latest_trading_day_for_us(
    tmp_path,
):
    class _AfterWeekendCalendarStub(_StaticImportCalendarStub):
        @staticmethod
        def market_now(_market):
            return datetime(2026, 7, 27, tzinfo=UTC)

    TestingSessionLocal = _make_session()
    db = TestingSessionLocal()
    service = _make_provider_snapshot_service()
    snapshot_key = ProviderSnapshotService.snapshot_key_for_market("US")
    db.add(
        StockUniverseStatusEvent(
            symbol="AAPL",
            event_type=UNIVERSE_EVENT_STATUS_CHANGED,
            new_status=UNIVERSE_STATUS_INACTIVE_MANUAL,
            trigger_source="test",
            created_at=datetime(2026, 1, 1, tzinfo=UTC),
        )
    )
    db.commit()
    bundle_path = tmp_path / "weekly-reference-us.json.gz"
    payload = {
        "schema_version": service.WEEKLY_REFERENCE_BUNDLE_SCHEMA_VERSION,
        "market": "US",
        "generated_at": "2026-07-25T12:00:00Z",
        "as_of_date": "2026-07-25",
        "snapshot": {
            "snapshot_key": snapshot_key,
            "run_mode": "publish",
            "status": "published",
            "source_revision": f"{snapshot_key}:20260725120000",
            "created_at": "2026-07-25T12:00:00Z",
            "published_at": "2026-07-25T12:00:00Z",
            "rows": [
                {
                    "symbol": "AAPL",
                    "exchange": "NASDAQ",
                    "row_hash": "row-hash-us",
                    "normalized_payload": {
                        "symbol": "AAPL",
                        "exchange": "NASDAQ",
                        "market": "US",
                    },
                }
            ],
        },
        "universe": [
            {
                "symbol": "AAPL",
                "exchange": "NASDAQ",
                "market": "US",
                "is_active": True,
                "status": UNIVERSE_STATUS_ACTIVE,
                "first_seen_at": "2026-01-01T00:00:00+00:00",
            }
        ],
    }
    with gzip.open(bundle_path, "wt", encoding="utf-8") as fh:
        json.dump(payload, fh, sort_keys=True)

    service.import_weekly_reference_bundle(
        db,
        input_path=bundle_path,
        hydrate_cache=False,
    )

    resolver = PointInTimeUniverseService(market_calendar=_AfterWeekendCalendarStub())
    previous_snapshot = resolver.resolve(db, market="US", as_of_date=date(2026, 7, 23))
    imported_snapshot = resolver.resolve(db, market="US", as_of_date=date(2026, 7, 24))
    event = (
        db.query(StockUniverseStatusEvent)
        .filter(
            StockUniverseStatusEvent.symbol == "AAPL",
            StockUniverseStatusEvent.event_type == UNIVERSE_EVENT_STATUS_CHANGED,
            StockUniverseStatusEvent.trigger_source == "weekly_reference_import",
        )
        .one()
    )
    event_at = event.created_at
    if event_at.tzinfo is None:
        event_at = event_at.replace(tzinfo=UTC)

    assert previous_snapshot.symbols == ()
    assert imported_snapshot.symbols == ("AAPL",)
    assert event_at == datetime(2026, 7, 24, 4, tzinfo=UTC)
    db.close()


def test_import_weekly_reference_bundle_clamps_future_first_seen_to_weekend_seed_for_us(
    tmp_path,
):
    class _AfterWeekendCalendarStub(_StaticImportCalendarStub):
        @staticmethod
        def market_now(_market):
            return datetime(2026, 7, 27, tzinfo=UTC)

    TestingSessionLocal = _make_session()
    db = TestingSessionLocal()
    service = _make_provider_snapshot_service()
    snapshot_key = ProviderSnapshotService.snapshot_key_for_market("US")
    bundle_path = tmp_path / "weekly-reference-us.json.gz"
    payload = {
        "schema_version": service.WEEKLY_REFERENCE_BUNDLE_SCHEMA_VERSION,
        "market": "US",
        "generated_at": "2026-07-25T12:00:00Z",
        "as_of_date": "2026-07-25",
        "snapshot": {
            "snapshot_key": snapshot_key,
            "run_mode": "publish",
            "status": "published",
            "source_revision": f"{snapshot_key}:20260725120000",
            "created_at": "2026-07-25T12:00:00Z",
            "published_at": "2026-07-25T12:00:00Z",
            "rows": [
                {
                    "symbol": "AAPL",
                    "exchange": "NASDAQ",
                    "row_hash": "row-hash-us",
                    "normalized_payload": {
                        "symbol": "AAPL",
                        "exchange": "NASDAQ",
                        "market": "US",
                    },
                }
            ],
        },
        "universe": [
            {
                "symbol": "AAPL",
                "exchange": "NASDAQ",
                "market": "US",
                "is_active": True,
                "status": UNIVERSE_STATUS_ACTIVE,
                "first_seen_at": "2026-07-25T12:00:00+00:00",
            }
        ],
    }
    with gzip.open(bundle_path, "wt", encoding="utf-8") as fh:
        json.dump(payload, fh, sort_keys=True)

    service.import_weekly_reference_bundle(
        db,
        input_path=bundle_path,
        hydrate_cache=False,
    )

    resolver = PointInTimeUniverseService(market_calendar=_AfterWeekendCalendarStub())
    imported_snapshot = resolver.resolve(db, market="US", as_of_date=date(2026, 7, 24))
    imported_row = db.query(StockUniverse).filter(StockUniverse.symbol == "AAPL").one()
    first_seen_at = imported_row.first_seen_at
    if first_seen_at.tzinfo is None:
        first_seen_at = first_seen_at.replace(tzinfo=UTC)

    assert imported_snapshot.symbols == ("AAPL",)
    assert first_seen_at == datetime(2026, 7, 24, 4, tzinfo=UTC)
    db.close()


def test_import_weekly_reference_bundle_clamps_future_first_seen_with_prior_lifecycle_for_us(
    tmp_path,
):
    class _AfterWeekendCalendarStub(_StaticImportCalendarStub):
        @staticmethod
        def market_now(_market):
            return datetime(2026, 7, 27, tzinfo=UTC)

    TestingSessionLocal = _make_session()
    db = TestingSessionLocal()
    service = _make_provider_snapshot_service()
    snapshot_key = ProviderSnapshotService.snapshot_key_for_market("US")
    db.add(
        StockUniverseStatusEvent(
            symbol="AAPL",
            event_type=UNIVERSE_EVENT_STATUS_CHANGED,
            new_status=UNIVERSE_STATUS_INACTIVE_MANUAL,
            trigger_source="test",
            created_at=datetime(2026, 1, 1, tzinfo=UTC),
        )
    )
    db.commit()
    bundle_path = tmp_path / "weekly-reference-us.json.gz"
    payload = {
        "schema_version": service.WEEKLY_REFERENCE_BUNDLE_SCHEMA_VERSION,
        "market": "US",
        "generated_at": "2026-07-25T12:00:00Z",
        "as_of_date": "2026-07-25",
        "snapshot": {
            "snapshot_key": snapshot_key,
            "run_mode": "publish",
            "status": "published",
            "source_revision": f"{snapshot_key}:20260725120000",
            "created_at": "2026-07-25T12:00:00Z",
            "published_at": "2026-07-25T12:00:00Z",
            "rows": [
                {
                    "symbol": "AAPL",
                    "exchange": "NASDAQ",
                    "row_hash": "row-hash-us",
                    "normalized_payload": {
                        "symbol": "AAPL",
                        "exchange": "NASDAQ",
                        "market": "US",
                    },
                }
            ],
        },
        "universe": [
            {
                "symbol": "AAPL",
                "exchange": "NASDAQ",
                "market": "US",
                "is_active": True,
                "status": UNIVERSE_STATUS_ACTIVE,
                "first_seen_at": "2026-07-25T12:00:00+00:00",
            }
        ],
    }
    with gzip.open(bundle_path, "wt", encoding="utf-8") as fh:
        json.dump(payload, fh, sort_keys=True)

    service.import_weekly_reference_bundle(
        db,
        input_path=bundle_path,
        hydrate_cache=False,
    )

    resolver = PointInTimeUniverseService(market_calendar=_AfterWeekendCalendarStub())
    imported_snapshot = resolver.resolve(db, market="US", as_of_date=date(2026, 7, 24))
    imported_row = db.query(StockUniverse).filter(StockUniverse.symbol == "AAPL").one()
    first_seen_at = imported_row.first_seen_at
    if first_seen_at.tzinfo is None:
        first_seen_at = first_seen_at.replace(tzinfo=UTC)

    assert imported_snapshot.symbols == ("AAPL",)
    assert first_seen_at == datetime(2026, 7, 24, 4, tzinfo=UTC)
    db.close()


def test_import_weekly_reference_bundle_seed_not_deduped_by_future_matching_event(
    tmp_path,
):
    TestingSessionLocal = _make_session()
    db = TestingSessionLocal()
    service = _make_provider_snapshot_service()
    snapshot_key = ProviderSnapshotService.snapshot_key_for_market("HK")
    db.add(
        StockUniverseStatusEvent(
            symbol="0700.HK",
            event_type=UNIVERSE_EVENT_STATUS_CHANGED,
            new_status=UNIVERSE_STATUS_ACTIVE,
            trigger_source="test",
            created_at=datetime(2026, 7, 24, tzinfo=UTC),
        )
    )
    db.commit()
    bundle_path = tmp_path / "weekly-reference-hk.json.gz"
    payload = {
        "schema_version": service.WEEKLY_REFERENCE_BUNDLE_SCHEMA_VERSION,
        "market": "HK",
        "generated_at": "2026-07-23T12:00:00Z",
        "as_of_date": "2026-07-23",
        "snapshot": {
            "snapshot_key": snapshot_key,
            "run_mode": "publish",
            "status": "published",
            "source_revision": f"{snapshot_key}:20260723120000",
            "created_at": "2026-07-23T12:00:00Z",
            "published_at": "2026-07-23T12:00:00Z",
            "rows": [
                {
                    "symbol": "0700.HK",
                    "exchange": "XHKG",
                    "row_hash": "row-hash-hk",
                    "normalized_payload": {
                        "symbol": "0700.HK",
                        "exchange": "XHKG",
                        "market": "HK",
                    },
                }
            ],
        },
        "universe": [
            {
                "symbol": "0700.HK",
                "exchange": "XHKG",
                "market": "HK",
                "is_active": True,
                "status": UNIVERSE_STATUS_ACTIVE,
                "first_seen_at": "2026-01-01T00:00:00+00:00",
            }
        ],
    }
    with gzip.open(bundle_path, "wt", encoding="utf-8") as fh:
        json.dump(payload, fh, sort_keys=True)

    service.import_weekly_reference_bundle(
        db,
        input_path=bundle_path,
        hydrate_cache=False,
    )
    service.import_weekly_reference_bundle(
        db,
        input_path=bundle_path,
        hydrate_cache=False,
    )

    snapshot = PointInTimeUniverseService(
        market_calendar=_StaticImportCalendarStub()
    ).resolve(db, market="HK", as_of_date=date(2026, 7, 23))
    events = (
        db.query(StockUniverseStatusEvent)
        .filter(
            StockUniverseStatusEvent.symbol == "0700.HK",
            StockUniverseStatusEvent.event_type == UNIVERSE_EVENT_STATUS_CHANGED,
        )
        .order_by(StockUniverseStatusEvent.created_at.asc())
        .all()
    )
    seeded_event_at = events[0].created_at
    if seeded_event_at.tzinfo is None:
        seeded_event_at = seeded_event_at.replace(tzinfo=UTC)

    assert snapshot.symbols == ("0700.HK",)
    assert [event.trigger_source for event in events] == [
        "weekly_reference_import",
        "test",
    ]
    assert seeded_event_at < datetime(2026, 7, 23, 16, tzinfo=UTC)
    db.close()


def test_import_legacy_weekly_reference_bundle_replaces_global_universe(tmp_path):
    TestingSessionLocal = _make_session()
    db = TestingSessionLocal()
    db.add_all(
        [
            StockUniverse(
                symbol="AAPL",
                market="US",
                exchange="NASDAQ",
                is_active=True,
                status=UNIVERSE_STATUS_ACTIVE,
                status_reason="active",
            ),
            StockUniverse(
                symbol="2330.TW",
                market="TW",
                exchange="TWSE",
                is_active=True,
                status=UNIVERSE_STATUS_ACTIVE,
                status_reason="active",
            ),
        ]
    )
    db.commit()

    service = _make_provider_snapshot_service()
    bundle_path = tmp_path / "weekly-reference-legacy.json.gz"
    payload = {
        "schema_version": service.WEEKLY_REFERENCE_BUNDLE_SCHEMA_VERSION,
        "generated_at": "2026-04-11T12:00:00Z",
        "as_of_date": "2026-04-11",
        "snapshot": {
            "snapshot_key": "fundamentals_v1",
            "run_mode": "publish",
            "status": "published",
            "source_revision": "fundamentals_v1:20260411120000",
            "created_at": "2026-04-11T12:00:00Z",
            "published_at": "2026-04-11T12:00:00Z",
            "rows": [
                {
                    "symbol": "AAPL",
                    "exchange": "NASDAQ",
                    "row_hash": "row-hash-aapl",
                    "normalized_payload": {"symbol": "AAPL", "exchange": "NASDAQ"},
                },
                {
                    "symbol": "0700.HK",
                    "exchange": "XHKG",
                    "row_hash": "row-hash-hk",
                    "normalized_payload": {"symbol": "0700.HK", "exchange": "XHKG"},
                },
            ],
        },
        "universe": [
            {
                "symbol": "AAPL",
                "exchange": "NASDAQ",
                "market": "US",
                "is_active": True,
                "status": UNIVERSE_STATUS_ACTIVE,
            },
            {
                "symbol": "0700.HK",
                "exchange": "XHKG",
                "market": "HK",
                "is_active": True,
                "status": UNIVERSE_STATUS_ACTIVE,
            },
        ],
    }
    with gzip.open(bundle_path, "wt", encoding="utf-8") as fh:
        json.dump(payload, fh, sort_keys=True)

    import_stats = service.import_weekly_reference_bundle(db, input_path=bundle_path)

    imported_symbols = [
        row.symbol
        for row in db.query(StockUniverse).order_by(StockUniverse.symbol.asc()).all()
    ]
    imported_run = service.get_published_run(db, snapshot_key="fundamentals_v1")

    assert import_stats["market"] == "MULTI"
    assert import_stats["universe_rows"] == 2
    assert imported_symbols == ["0700.HK", "AAPL"]
    assert imported_run is not None
    assert imported_run.source_revision == "fundamentals_v1:20260411120000"
    db.close()


def test_import_legacy_weekly_reference_bundle_seeds_lifecycle_by_row_market(
    tmp_path,
):
    class _AfterWeekendCalendarStub(_StaticImportCalendarStub):
        @staticmethod
        def market_now(_market):
            return datetime(2026, 7, 27, tzinfo=UTC)

    TestingSessionLocal = _make_session()
    db = TestingSessionLocal()
    service = _make_provider_snapshot_service()
    bundle_path = tmp_path / "weekly-reference-legacy.json.gz"
    payload = {
        "schema_version": service.WEEKLY_REFERENCE_BUNDLE_SCHEMA_VERSION,
        "generated_at": "2026-07-25T12:00:00Z",
        "as_of_date": "2026-07-25",
        "snapshot": {
            "snapshot_key": "fundamentals_v1",
            "run_mode": "publish",
            "status": "published",
            "source_revision": "fundamentals_v1:20260725120000",
            "created_at": "2026-07-25T12:00:00Z",
            "published_at": "2026-07-25T12:00:00Z",
            "rows": [
                {
                    "symbol": "0700.HK",
                    "exchange": "XHKG",
                    "row_hash": "row-hash-hk",
                    "normalized_payload": {
                        "symbol": "0700.HK",
                        "exchange": "XHKG",
                    },
                },
                {
                    "symbol": "AAPL",
                    "exchange": "NASDAQ",
                    "row_hash": "row-hash-aapl",
                    "normalized_payload": {
                        "symbol": "AAPL",
                        "exchange": "NASDAQ",
                    },
                },
            ],
        },
        "universe": [
            {
                "symbol": "0700.HK",
                "exchange": "XHKG",
                "market": "HK",
                "is_active": True,
                "status": UNIVERSE_STATUS_ACTIVE,
                "first_seen_at": "2026-07-25T12:00:00+00:00",
            },
            {
                "symbol": "AAPL",
                "exchange": "NASDAQ",
                "market": "US",
                "is_active": True,
                "status": UNIVERSE_STATUS_ACTIVE,
                "first_seen_at": "2026-07-25T12:00:00+00:00",
            },
        ],
    }
    with gzip.open(bundle_path, "wt", encoding="utf-8") as fh:
        json.dump(payload, fh, sort_keys=True)

    service.import_weekly_reference_bundle(
        db,
        input_path=bundle_path,
        hydrate_cache=False,
    )

    resolver = PointInTimeUniverseService(market_calendar=_AfterWeekendCalendarStub())
    us_previous_snapshot = resolver.resolve(
        db,
        market="US",
        as_of_date=date(2026, 7, 23),
    )
    us_imported_snapshot = resolver.resolve(
        db,
        market="US",
        as_of_date=date(2026, 7, 24),
    )
    hk_previous_snapshot = resolver.resolve(
        db,
        market="HK",
        as_of_date=date(2026, 7, 23),
    )
    hk_imported_snapshot = resolver.resolve(
        db,
        market="HK",
        as_of_date=date(2026, 7, 24),
    )
    events = (
        db.query(StockUniverseStatusEvent)
        .filter(
            StockUniverseStatusEvent.event_type == UNIVERSE_EVENT_STATUS_CHANGED,
            StockUniverseStatusEvent.trigger_source == "weekly_reference_import",
        )
        .all()
    )
    event_at_by_symbol = {}
    for event in events:
        event_at = event.created_at
        if event_at.tzinfo is None:
            event_at = event_at.replace(tzinfo=UTC)
        event_at_by_symbol[event.symbol] = event_at

    assert us_previous_snapshot.symbols == ()
    assert us_imported_snapshot.symbols == ("AAPL",)
    assert hk_previous_snapshot.symbols == ()
    assert hk_imported_snapshot.symbols == ("0700.HK",)
    assert event_at_by_symbol == {
        "0700.HK": datetime(2026, 7, 23, 16, tzinfo=UTC),
        "AAPL": datetime(2026, 7, 24, 4, tzinfo=UTC),
    }
    db.close()


def test_import_weekly_reference_bundle_can_skip_cache_hydration(tmp_path):
    TestingSessionLocal = _make_session()
    db = TestingSessionLocal()
    service = _make_provider_snapshot_service()

    bundle_path = tmp_path / "weekly-reference-us.json.gz"
    payload = {
        "schema_version": service.WEEKLY_REFERENCE_BUNDLE_SCHEMA_VERSION,
        "market": "US",
        "generated_at": "2026-04-11T12:00:00Z",
        "as_of_date": "2026-04-11",
        "snapshot": {
            "snapshot_key": service.SNAPSHOT_KEY_FUNDAMENTALS,
            "run_mode": "publish",
            "status": "published",
            "source_revision": "fundamentals_v1_us:20260411120000",
            "created_at": "2026-04-11T12:00:00Z",
            "published_at": "2026-04-11T12:00:00Z",
            "rows": [
                {
                    "symbol": "AAPL",
                    "exchange": "NASDAQ",
                    "row_hash": "row-hash-aapl",
                    "normalized_payload": {"symbol": "AAPL", "exchange": "NASDAQ", "market": "US"},
                }
            ],
        },
        "universe": [
            {
                "symbol": "AAPL",
                "exchange": "NASDAQ",
                "market": "US",
                "is_active": True,
                "status": UNIVERSE_STATUS_ACTIVE,
            }
        ],
    }
    with gzip.open(bundle_path, "wt", encoding="utf-8") as fh:
        json.dump(payload, fh, sort_keys=True)

    stats = service.import_weekly_reference_bundle(
        db,
        input_path=bundle_path,
        hydrate_cache=False,
    )

    assert stats["hydrate_cache"] is False
    assert stats["hydrated_symbols"] == 0
    assert service.fundamentals_cache.stored == {}
    db.close()


def test_import_weekly_reference_bundle_raises_on_cache_hydration_failure(tmp_path):
    TestingSessionLocal = _make_session()
    db = TestingSessionLocal()
    service = _make_provider_snapshot_service(
        fundamentals_cache=_StubFundamentalsCache(fail_symbols={"AAPL"})
    )

    bundle_path = tmp_path / "weekly-reference-us.json.gz"
    payload = {
        "schema_version": service.WEEKLY_REFERENCE_BUNDLE_SCHEMA_VERSION,
        "market": "US",
        "generated_at": "2026-04-11T12:00:00Z",
        "as_of_date": "2026-04-11",
        "snapshot": {
            "snapshot_key": service.SNAPSHOT_KEY_FUNDAMENTALS,
            "run_mode": "publish",
            "status": "published",
            "source_revision": "fundamentals_v1_us:20260411120000",
            "created_at": "2026-04-11T12:00:00Z",
            "published_at": "2026-04-11T12:00:00Z",
            "rows": [
                {
                    "symbol": "AAPL",
                    "exchange": "NASDAQ",
                    "row_hash": "row-hash-aapl",
                    "normalized_payload": {
                        "symbol": "AAPL",
                        "exchange": "NASDAQ",
                        "market": "US",
                    },
                }
            ],
        },
        "universe": [
            {
                "symbol": "AAPL",
                "exchange": "NASDAQ",
                "market": "US",
                "is_active": True,
                "status": UNIVERSE_STATUS_ACTIVE,
            }
        ],
    }
    with gzip.open(bundle_path, "wt", encoding="utf-8") as fh:
        json.dump(payload, fh, sort_keys=True)

    with pytest.raises(RuntimeError, match="Failed to persist imported fundamentals"):
        service.import_weekly_reference_bundle(db, input_path=bundle_path)
    db.close()


def test_import_weekly_reference_bundle_rolls_back_on_error(tmp_path):
    TestingSessionLocal = _make_session()
    db = TestingSessionLocal()
    db.add(
        StockUniverse(
            symbol="AAPL",
            market="US",
            exchange="NASDAQ",
            is_active=True,
            status=UNIVERSE_STATUS_ACTIVE,
            status_reason="active",
        )
    )
    existing_run = ProviderSnapshotRun(
        snapshot_key=ProviderSnapshotService.SNAPSHOT_KEY_FUNDAMENTALS,
        run_mode="publish",
        status="published",
        source_revision="fundamentals_v1_us:20260401000000",
        created_at=datetime.utcnow(),
        published_at=datetime.utcnow(),
    )
    db.add(existing_run)
    db.flush()
    db.add(
        ProviderSnapshotPointer(
            snapshot_key=ProviderSnapshotService.SNAPSHOT_KEY_FUNDAMENTALS,
            run_id=existing_run.id,
        )
    )
    db.commit()

    service = _make_provider_snapshot_service()
    bundle_path = tmp_path / "weekly-reference-invalid.json.gz"
    payload = {
        "schema_version": service.WEEKLY_REFERENCE_BUNDLE_SCHEMA_VERSION,
        "market": "US",
        "generated_at": "2026-04-11T12:00:00Z",
        "as_of_date": "2026-04-11",
        "snapshot": {
            "snapshot_key": ProviderSnapshotService.SNAPSHOT_KEY_FUNDAMENTALS,
            "run_mode": "publish",
            "status": "published",
            "source_revision": "fundamentals_v1_us:20260411120000",
            "created_at": "2026-04-11T12:00:00Z",
            "published_at": "2026-04-11T12:00:00Z",
            "rows": [
                {
                    "symbol": "AAPL",
                    "exchange": "NASDAQ",
                    "normalized_payload": {"symbol": "AAPL", "exchange": "NASDAQ", "market": "US"},
                }
            ],
        },
        "universe": [
            {
                "symbol": "AAPL",
                "exchange": "NASDAQ",
                "market": "US",
                "is_active": True,
                "status": UNIVERSE_STATUS_ACTIVE,
            }
        ],
    }
    with gzip.open(bundle_path, "wt", encoding="utf-8") as fh:
        json.dump(payload, fh, sort_keys=True)

    with pytest.raises(KeyError):
        service.import_weekly_reference_bundle(db, input_path=bundle_path)

    original_run = service.get_published_run(db)
    symbols = [row.symbol for row in db.query(StockUniverse).order_by(StockUniverse.symbol.asc()).all()]

    assert original_run is not None
    assert original_run.source_revision == "fundamentals_v1_us:20260401000000"
    assert symbols == ["AAPL"]
    db.close()


def test_imported_weekly_reference_bundle_hydrates_ipo_date_back_to_database(tmp_path, monkeypatch):
    TestingSessionLocal = _make_session()
    db = TestingSessionLocal()
    db.add(
        StockUniverse(
            symbol="AAPL",
            exchange="NASDAQ",
            is_active=True,
            status=UNIVERSE_STATUS_ACTIVE,
            status_reason="active",
        )
    )
    run = ProviderSnapshotRun(
        snapshot_key=ProviderSnapshotService.SNAPSHOT_KEY_FUNDAMENTALS,
        run_mode="publish",
        status="published",
        source_revision="fundamentals_v1:20260404161000",
        coverage_stats_json=json.dumps({"active_symbols": 1, "covered_active_symbols": 1, "missing_active_symbols": 0}),
        parity_stats_json=json.dumps({"missing_active_symbols": []}),
        warnings_json=json.dumps([]),
        symbols_total=1,
        symbols_published=1,
        created_at=datetime.utcnow(),
        published_at=datetime.utcnow(),
    )
    db.add(run)
    db.flush()
    db.add(
        ProviderSnapshotRow(
            run_id=run.id,
            symbol="AAPL",
            exchange="NASDAQ",
            row_hash="row-hash",
            normalized_payload_json=json.dumps({"symbol": "AAPL", "exchange": "NASDAQ", "market_cap": 1000}),
            raw_payload_json=json.dumps({"overview": {"Ticker": "AAPL"}}),
        )
    )
    db.add(
        ProviderSnapshotPointer(
            snapshot_key=ProviderSnapshotService.SNAPSHOT_KEY_FUNDAMENTALS,
            run_id=run.id,
        )
    )
    db.commit()

    service = _make_provider_snapshot_service()
    service.fundamentals_cache = _StubFundamentalsCache(
        cached={
            "AAPL": {
                "ipo_date": date(2020, 1, 2),
                "first_trade_date": 1577923200,
                "eps_growth_qq": 12.3,
                "sales_growth_qq": 4.5,
                "eps_growth_yy": 22.0,
                "sales_growth_yy": 9.0,
                "eps_rating": 95,
                "sector": "Technology",
                "industry": "Software",
                "market_cap": 1000,
                "avg_volume": 500000,
            }
        }
    )

    bundle_path = tmp_path / "weekly-reference-20260404.json.gz"
    service.export_weekly_reference_bundle(
        db,
        output_path=bundle_path,
        bundle_asset_name=bundle_path.name,
    )
    service.import_weekly_reference_bundle(db, input_path=bundle_path)

    monkeypatch.setattr(fundamentals_cache_module, "get_redis_client", lambda: None)

    service.fundamentals_cache = FundamentalsCacheService(
        redis_client=None,
        session_factory=TestingSessionLocal,
    )
    service.price_cache = _StubPriceCache()
    service.technical_calc = _StubTechnicalCalc()

    stats = service.hydrate_published_snapshot(db, allow_yahoo_hydration=False)

    stored = db.query(StockFundamental).filter(StockFundamental.symbol == "AAPL").one()
    assert stats["hydrated"] == 1
    assert stored.ipo_date == date(2020, 1, 2)
    db.close()


def test_import_weekly_reference_bundle_canonicalizes_snapshot_row_symbol(tmp_path):
    TestingSessionLocal = _make_session()
    db = TestingSessionLocal()
    service = _make_provider_snapshot_service()

    bundle_path = tmp_path / "weekly_reference_bundle.json.gz"
    payload = {
        "schema_version": service.WEEKLY_REFERENCE_BUNDLE_SCHEMA_VERSION,
        "generated_at": "2026-04-11T12:00:00Z",
        "as_of_date": "2026-04-11",
        "snapshot": {
            "snapshot_key": service.SNAPSHOT_KEY_FUNDAMENTALS,
            "run_mode": "publish",
            "status": "published",
            "source_revision": "fundamentals_v1:20260411120000",
            "created_at": "2026-04-11T12:00:00Z",
            "published_at": "2026-04-11T12:00:00Z",
            "rows": [
                {
                    "symbol": "3008.TW",
                    "exchange": "TPEX",
                    "row_hash": "row-hash-1",
                    "normalized_payload": {"symbol": "3008.TW", "exchange": "TPEX"},
                }
            ],
        },
        "universe": [
            {
                "symbol": "3008.TW",
                "exchange": "TPEX",
                "is_active": True,
                "status": UNIVERSE_STATUS_ACTIVE,
            }
        ],
    }
    with gzip.open(bundle_path, "wt", encoding="utf-8") as fh:
        json.dump(payload, fh, sort_keys=True)

    service.import_weekly_reference_bundle(db, input_path=bundle_path)

    run = service.get_published_run(db)
    row = db.query(ProviderSnapshotRow).filter(ProviderSnapshotRow.run_id == run.id).one()
    payload = json.loads(row.normalized_payload_json)
    assert row.symbol == "3008.TWO"
    assert row.exchange == "TPEX"
    assert payload["symbol"] == "3008.TWO"
    assert payload["market"] == "TW"
    assert payload["exchange"] == "TPEX"
    assert payload["currency"] == "TWD"
    assert payload["timezone"] == "Asia/Taipei"
    assert payload["local_code"] == "3008"
    db.close()


def test_sync_weekly_reference_from_github_preserves_import_error_when_download_dir_has_extra_files(
    tmp_path,
):
    TestingSessionLocal = _make_session()
    db = TestingSessionLocal()
    service = _make_provider_snapshot_service()

    download_dir = tmp_path / "weekly-reference-download"
    download_dir.mkdir()
    bundle_path = download_dir / "weekly-reference-us-20260411.json.gz"
    bundle_path.write_bytes(b"bundle")
    (download_dir / "manifest.json").write_text("{}", encoding="utf-8")

    original_mkdtemp = tempfile.mkdtemp

    try:
        tempfile.mkdtemp = lambda prefix="": str(download_dir)
        service.import_weekly_reference_bundle = MagicMock(side_effect=RuntimeError("import failed"))

        with pytest.raises(RuntimeError, match="import failed"):
            service.sync_weekly_reference_from_github(
                db,
                market="US",
                github_sync_service=SimpleNamespace(
                    fetch_latest_bundle=lambda **kwargs: {
                        "status": "success",
                        "bundle_path": str(bundle_path),
                        "bundle_asset_name": bundle_path.name,
                        "source_revision": "fundamentals_v1_us:20260411120000",
                        "manifest": {
                            "market": "US",
                            "as_of_date": "2026-04-11",
                            "bundle_asset_name": bundle_path.name,
                            "source_revision": "fundamentals_v1_us:20260411120000",
                            "sha256": "unused",
                        },
                    }
                ),
            )
    finally:
        tempfile.mkdtemp = original_mkdtemp

    db.close()


def test_get_fundamentals_fetches_on_demand_when_fresh_cache_is_missing_required_fields(monkeypatch):
    monkeypatch.setattr(fundamentals_cache_module, "get_redis_client", lambda: None)
    service = FundamentalsCacheService(
        redis_client=None,
        session_factory=lambda: MagicMock(),
    )
    incomplete = {
        "sector": "Technology",
        "industry": "Software",
        "eps_growth_qq": 10.0,
        "sales_growth_qq": 8.0,
        "eps_growth_yy": 12.0,
        "sales_growth_yy": 9.0,
        "market_cap": 1000,
        "avg_volume": 500000,
        "eps_rating": 92,
        "ipo_date": None,
        "first_trade_date": None,
    }
    enriched = dict(incomplete)
    enriched.update({"ipo_date": date(2020, 1, 2), "first_trade_date": 1577923200})

    monkeypatch.setattr(service, "_get_from_database", lambda symbol: (dict(incomplete), datetime.utcnow()))
    fetch_calls = []

    def fake_fetch(symbol, market=None):
        fetch_calls.append(symbol)
        return dict(enriched)

    monkeypatch.setattr(service, "_fetch_and_cache", fake_fetch)

    result = service.get_fundamentals("AAPL")

    assert result == enriched
    assert fetch_calls == ["AAPL"]


def test_fundamentals_cache_store_normalizes_recommendation_strings(monkeypatch):
    TestingSessionLocal = _make_session()
    monkeypatch.setattr(fundamentals_cache_module, "get_redis_client", lambda: None)
    service = FundamentalsCacheService(
        redis_client=None,
        session_factory=TestingSessionLocal,
    )

    assert service.store(
        "0700.HK",
        {
            "symbol": "0700.HK",
            "market": "HK",
            "exchange": "XHKG",
            "recommendation": "strong_buy",
        },
        data_source="hybrid",
        market="HK",
    )

    db = TestingSessionLocal()
    stored = db.query(StockFundamental).filter(StockFundamental.symbol == "0700.HK").one()
    assert stored.recommendation == 1.0
    db.close()


def test_fundamentals_cache_rejects_nonfinite_recommendation_values(monkeypatch):
    TestingSessionLocal = _make_session()
    monkeypatch.setattr(fundamentals_cache_module, "get_redis_client", lambda: None)
    service = FundamentalsCacheService(
        redis_client=None,
        session_factory=TestingSessionLocal,
    )

    assert service.store(
        "9999.HK",
        {
            "symbol": "9999.HK",
            "market": "HK",
            "exchange": "XHKG",
            "recommendation": "nan",
        },
        data_source="hybrid",
        market="HK",
    )

    db = TestingSessionLocal()
    stored = db.query(StockFundamental).filter(StockFundamental.symbol == "9999.HK").one()
    assert stored.recommendation is None
    db.close()


def test_fetch_and_cache_normalizes_recommendation_before_writes(monkeypatch):
    monkeypatch.setattr(fundamentals_cache_module, "get_redis_client", lambda: None)
    fake_db = MagicMock()
    service = FundamentalsCacheService(
        redis_client=None,
        session_factory=lambda: fake_db,
    )

    captured_redis = {}
    captured_db = {}
    captured_fx = {}

    monkeypatch.setattr(
        fundamentals_cache_module,
        "get_data_source_service",
        lambda: None,
        raising=False,
    )

    import app.wiring.bootstrap as bootstrap_module

    bootstrap_module.get_data_source_service = lambda: SimpleNamespace(
        get_fundamentals=lambda symbol, market=None: {
            "currency": "HKD",
            "market_cap": 1000,
            "recommendation": "strong_buy",
            "data_source": "yfinance",
        }
    )
    monkeypatch.setattr(service, "record_on_demand_fallback", lambda: None)
    monkeypatch.setattr(service, "_resolve_market", lambda symbol: "HK")
    monkeypatch.setattr(service, "_enrich_with_quality_metadata", lambda symbol, fundamentals, market: market)
    monkeypatch.setattr(
        service,
        "_enrich_with_fx_normalization",
        lambda fundamentals, currency, *, market=None: captured_fx.update(
            {"currency": currency, "market": market}
        ),
    )
    monkeypatch.setattr(
        service,
        "_store_in_redis",
        lambda symbol, data, market=None: captured_redis.update({symbol: dict(data)}),
    )
    monkeypatch.setattr(
        service,
        "_store_in_database",
        lambda symbol, data, data_source="unknown", market=None, **_kwargs: captured_db.update(
            {symbol: {"data": dict(data), "data_source": data_source, "market": market}}
        ) or True,
    )

    result = service._fetch_and_cache("0700.HK", market="HK")

    assert result is not None
    assert captured_redis["0700.HK"]["recommendation"] == 1.0
    assert captured_db["0700.HK"]["data"]["recommendation"] == 1.0
    assert result["recommendation"] == 1.0
    assert captured_fx == {"currency": "HKD", "market": "HK"}


def test_deserialize_universe_row_infers_hk_from_xhkg_exchange():
    row = ProviderSnapshotService._deserialize_universe_row(
        {
            "symbol": "0700",
            "exchange": "XHKG",
            "market": "",
            "currency": None,
            "timezone": None,
            "local_code": None,
        }
    )

    assert row["symbol"] == "0700.HK"
    assert row["market"] == "HK"
    assert row["currency"] == "HKD"
    assert row["timezone"] == "Asia/Hong_Kong"
    assert row["local_code"] == "0700"


def test_deserialize_legacy_manual_universe_row_defaults_non_common():
    manual = ProviderSnapshotService._deserialize_universe_row(
        {"symbol": "SPY", "market": "US", "source": "manual"}
    )
    official = ProviderSnapshotService._deserialize_universe_row(
        {"symbol": "AAPL", "market": "US", "source": "finviz"}
    )

    assert manual["is_common_stock"] is False
    assert official["is_common_stock"] is True


def test_deserialize_universe_row_marks_funds_not_common_stock():
    rows = [
        {"symbol": "SPY", "industry": "Exchange Traded Fund", "is_common_stock": True},
        {"symbol": "PDI", "industry": "Closed-End Fund - Debt", "is_common_stock": True},
        {"symbol": "QQQ", "industry": "Exchange Traded Fund"},
        {"symbol": "AAPL", "industry": "Consumer Electronics", "is_common_stock": True},
        {"symbol": "PFD", "industry": "Banks - Regional", "is_common_stock": False},
    ]

    flags = {
        row["symbol"]: ProviderSnapshotService._deserialize_universe_row(
            {"market": "US", "source": "finviz", **row}
        )["is_common_stock"]
        for row in rows
    }

    assert flags == {"SPY": False, "PDI": False, "QQQ": False, "AAPL": True, "PFD": False}


def test_deserialize_universe_row_normalizes_tpex_symbol_to_two_suffix():
    row = ProviderSnapshotService._deserialize_universe_row(
        {
            "symbol": "3008.TW",
            "exchange": "TPEX",
            "market": "TW",
            "currency": "TWD",
            "timezone": "Asia/Taipei",
            "local_code": "3008",
        }
    )

    assert row["symbol"] == "3008.TWO"
    assert row["exchange"] == "TPEX"
    assert row["market"] == "TW"


def test_build_market_snapshot_row_trusts_already_canonical_symbol():
    # StockUniverse.symbol is already canonical at ingest time. The weekly build
    # must NOT re-derive it from (symbol, exchange): a TPEx row whose stored
    # exchange drifted to a non-TPEX value (e.g. "TWSE") would otherwise be
    # rewritten 8906.TWO -> 8906.TW, colliding with the genuine TWSE 8906.TW row
    # and crashing the whole TW build on uq_provider_snapshot_row_run_symbol.
    service = _make_provider_snapshot_service()

    row = service.build_market_snapshot_row(
        market="TW",
        symbol="8906.TWO",
        exchange="TWSE",  # drifted/wrong exchange on an explicit .TWO symbol
        normalized_payload={"symbol": "8906.TWO"},
    )

    assert row["symbol"] == "8906.TWO"  # explicit suffix preserved, not collapsed
    # The genuine TWSE sibling stays distinct.
    sibling = service.build_market_snapshot_row(
        market="TW",
        symbol="8906.TW",
        exchange="TWSE",
        normalized_payload={"symbol": "8906.TW"},
    )
    assert sibling["symbol"] == "8906.TW"
    assert row["symbol"] != sibling["symbol"]


def test_publish_market_snapshot_run_dedups_colliding_canonical_symbols():
    # Defensive: even if two universe rows resolve to the same canonical symbol,
    # the publisher must not crash the market build on the (run_id, symbol)
    # unique constraint. It should collapse them to a single snapshot row.
    TestingSessionLocal = _make_session()
    db = TestingSessionLocal()
    service = _make_provider_snapshot_service()

    def _row(symbol, marker):
        return {
            "symbol": symbol,
            "exchange": "TWSE",
            "row_hash": f"hash-{marker}",
            "normalized_payload": {"symbol": symbol, "marker": marker},
            "raw_payload": None,
        }

    rows = [_row("8906.TW", "first"), _row("8906.TW", "second")]
    # coverage_stats reflects the PRE-dedup count, exactly as the weekly builder
    # computes it (len(snapshot_rows) before this method dedups). Persisted run
    # metadata must not claim more symbols than rows actually written.
    coverage_stats = {
        "active_symbols": 2,
        "snapshot_symbols": 2,
        "covered_active_symbols": 2,
        "missing_active_symbols": 0,
    }

    result = service.publish_market_snapshot_run(
        db,
        snapshot_key="tw_weekly_reference",
        market="TW",
        source_revision="tw:test",
        rows=rows,
        coverage_stats=coverage_stats,
        publish=False,
    )

    persisted = (
        db.query(ProviderSnapshotRow)
        .filter(ProviderSnapshotRow.run_id == result["run_id"])
        .all()
    )
    assert len(persisted) == 1
    assert persisted[0].symbol == "8906.TW"

    run = db.query(ProviderSnapshotRun).filter(ProviderSnapshotRun.id == result["run_id"]).one()
    assert run.symbols_total == 1  # clamped to actual persisted rows, not pre-dedup 2
    assert run.symbols_published == 1
    db.close()


def test_replace_market_universe_rows_collapses_phantom_canonical_collisions():
    # A mis-suffixed 1240.TW row tagged with the TPEX board re-canonicalizes to
    # 1240.TWO (board alias wins, by design — see the TPEX test above), colliding
    # with the genuine .TWO row and crashing the import on ix_stock_universe_symbol.
    # The import must collapse rows that canonicalize to the same symbol.
    TestingSessionLocal = _make_session()
    db = TestingSessionLocal()

    def _row(symbol):
        return {
            "symbol": symbol, "exchange": "TPEX", "market": "TW", "name": "MORNSUN",
            "currency": "TWD", "timezone": "Asia/Taipei", "local_code": "1240",
            "sector": "Agricultural Technology", "industry": "Agricultural Technology",
        }

    count = ProviderSnapshotService._replace_market_universe_rows(
        db, market="TW", rows=[_row("1240.TW"), _row("1240.TWO")]
    )
    db.commit()

    persisted = db.query(StockUniverse).filter(StockUniverse.market == "TW").all()
    assert count == 1
    assert len(persisted) == 1
    assert persisted[0].symbol == "1240.TWO"  # both rows canonicalize here
    db.close()


def test_replace_market_universe_rows_keeps_tpex_two_rows_stored_under_xtai():
    # Universe rows store the MIC XTAI for both TW boards. XTAI must not demote
    # a TPEx .TWO row to .TW: that collapse silently renamed ~900 TPEx listings
    # to Yahoo-unknown .TW symbols and quarantined every TW static export.
    TestingSessionLocal = _make_session()
    db = TestingSessionLocal()

    count = ProviderSnapshotService._replace_market_universe_rows(
        db,
        market="TW",
        rows=[
            {"symbol": "1240.TWO", "exchange": "XTAI", "market": "TW", "local_code": "1240"},
            {"symbol": "2330.TW", "exchange": "XTAI", "market": "TW", "local_code": "2330"},
        ],
    )
    db.commit()

    symbols = sorted(r.symbol for r in db.query(StockUniverse).all())
    assert count == 2
    assert symbols == ["1240.TWO", "2330.TW"]
    db.close()


def test_import_weekly_reference_bundle_collapses_phantom_collisions_end_to_end(tmp_path):
    # Full import: the phantom .TW/.TWO collapse hits BOTH the universe insert
    # (ix_stock_universe_symbol) AND the snapshot-row insert
    # (uq_provider_snapshot_row_run_symbol). Deduping universe rows alone just
    # moves the crash downstream, so the whole bundle import must survive.
    TestingSessionLocal = _make_session()
    db = TestingSessionLocal()
    service = _make_provider_snapshot_service()
    snapshot_key = ProviderSnapshotService.snapshot_key_for_market("TW")

    def _uni(symbol):
        return {
            "symbol": symbol, "exchange": "TPEX", "market": "TW", "name": "MORNSUN",
            "currency": "TWD", "timezone": "Asia/Taipei", "local_code": "1240",
            "is_active": True, "status": UNIVERSE_STATUS_ACTIVE,
        }

    def _snap(symbol):
        return {
            "symbol": symbol, "exchange": "TPEX", "market": "TW",
            "row_hash": f"hash-{symbol}",
            "normalized_payload": {"symbol": symbol, "exchange": "TPEX", "market": "TW"},
        }

    payload = {
        "schema_version": service.WEEKLY_REFERENCE_BUNDLE_SCHEMA_VERSION,
        "market": "TW",
        "generated_at": "2026-06-03T12:00:00Z",
        "as_of_date": "2026-06-03",
        "snapshot": {
            "snapshot_key": snapshot_key,
            "run_mode": "publish",
            "status": "published",
            "source_revision": f"{snapshot_key}:20260603120000",
            "created_at": "2026-06-03T12:00:00Z",
            "published_at": "2026-06-03T12:00:00Z",
            "rows": [_snap("1240.TW"), _snap("1240.TWO")],
        },
        "universe": [_uni("1240.TW"), _uni("1240.TWO")],
    }
    bundle_path = tmp_path / "weekly-reference-tw.json.gz"
    with gzip.open(bundle_path, "wt", encoding="utf-8") as fh:
        json.dump(payload, fh, sort_keys=True)

    service.import_weekly_reference_bundle(db, input_path=bundle_path, hydrate_cache=False)

    universe = db.query(StockUniverse).filter(StockUniverse.market == "TW").all()
    snap_rows = db.query(ProviderSnapshotRow).all()
    assert [r.symbol for r in universe] == ["1240.TWO"]
    assert [r.symbol for r in snap_rows] == ["1240.TWO"]
    # run metadata clamped to the actual persisted row count, not the pre-dedup 2.
    run = db.query(ProviderSnapshotRun).filter(ProviderSnapshotRun.snapshot_key == snapshot_key).one()
    assert run.symbols_total == 1
    assert run.symbols_published == 1
    db.close()


def test_import_snapshot_row_preserves_non_default_currency_and_timezone(tmp_path):
    # A snapshot row carries currency/timezone only inside normalized_payload (the
    # export format has no top-level keys for them). The import must read them from
    # there, not hard-overwrite with the market default — otherwise a security that
    # legitimately trades in a non-default currency gets flattened on re-import.
    TestingSessionLocal = _make_session()
    db = TestingSessionLocal()
    service = _make_provider_snapshot_service()
    snapshot_key = ProviderSnapshotService.snapshot_key_for_market("TW")

    payload = {
        "schema_version": service.WEEKLY_REFERENCE_BUNDLE_SCHEMA_VERSION,
        "market": "TW",
        "generated_at": "2026-06-03T12:00:00Z",
        "as_of_date": "2026-06-03",
        "snapshot": {
            "snapshot_key": snapshot_key,
            "run_mode": "publish",
            "status": "published",
            "source_revision": f"{snapshot_key}:20260603120000",
            "created_at": "2026-06-03T12:00:00Z",
            "published_at": "2026-06-03T12:00:00Z",
            "rows": [
                {
                    "symbol": "9999.TW",
                    "exchange": "XTAI",
                    "row_hash": "h",
                    "normalized_payload": {
                        "symbol": "9999.TW",
                        "exchange": "XTAI",
                        "market": "TW",
                        "currency": "USD",            # non-default for TW (TWD)
                        "timezone": "America/New_York",  # non-default for TW
                    },
                }
            ],
        },
        "universe": [
            {"symbol": "9999.TW", "exchange": "XTAI", "market": "TW",
             "is_active": True, "status": UNIVERSE_STATUS_ACTIVE},
        ],
    }
    bundle_path = tmp_path / "weekly-reference-tw.json.gz"
    with gzip.open(bundle_path, "wt", encoding="utf-8") as fh:
        json.dump(payload, fh, sort_keys=True)

    service.import_weekly_reference_bundle(db, input_path=bundle_path, hydrate_cache=False)

    row = db.query(ProviderSnapshotRow).filter(ProviderSnapshotRow.symbol == "9999.TW").one()
    stored = json.loads(row.normalized_payload_json)
    assert stored["currency"] == "USD"               # not flattened to TWD
    assert stored["timezone"] == "America/New_York"   # not flattened to Asia/Taipei
    db.close()


def test_export_weekly_reference_bundle_omits_excluded_symbols(tmp_path):
    """#481: listings the weekly build drops stay active in the DB but not in the bundle."""
    TestingSessionLocal = _make_session()
    db = TestingSessionLocal()
    for symbol in ("AAPL", "TRUST"):
        db.add(
            StockUniverse(
                symbol=symbol,
                exchange="NASDAQ",
                is_active=True,
                status=UNIVERSE_STATUS_ACTIVE,
                status_reason="active",
            )
        )
    run = ProviderSnapshotRun(
        snapshot_key=ProviderSnapshotService.SNAPSHOT_KEY_FUNDAMENTALS,
        run_mode="publish",
        status="published",
        source_revision="fundamentals_v1:20261002000000",
        symbols_total=2,
        symbols_published=2,
        created_at=datetime.utcnow(),
        published_at=datetime.utcnow(),
    )
    db.add(run)
    db.flush()
    for symbol in ("AAPL", "TRUST"):
        db.add(
            ProviderSnapshotRow(
                run_id=run.id,
                symbol=symbol,
                exchange="NASDAQ",
                row_hash=f"{symbol}-hash",
                normalized_payload_json=json.dumps({"symbol": symbol}),
                raw_payload_json=None,
            )
        )
    db.add(ProviderSnapshotPointer(snapshot_key=ProviderSnapshotService.SNAPSHOT_KEY_FUNDAMENTALS, run_id=run.id))
    db.commit()

    service = _make_provider_snapshot_service()
    service.fundamentals_cache = _StubFundamentalsCache(cached={})
    bundle_path = tmp_path / "weekly-reference.json.gz"
    service.export_weekly_reference_bundle(
        db,
        output_path=bundle_path,
        bundle_asset_name=bundle_path.name,
        excluded_symbols={"TRUST"},
    )

    with gzip.open(bundle_path, "rt", encoding="utf-8") as fh:
        payload = json.load(fh)
    assert [row["symbol"] for row in payload["universe"]] == ["AAPL"]
    assert [row["symbol"] for row in payload["snapshot"]["rows"]] == ["AAPL"]
    db.close()


def test_export_weekly_reference_bundle_keeps_the_average_volume_behind_adv_usd(tmp_path):
    """Hydration stores our 50-day average and derives adv_usd and relative_volume from it."""
    TestingSessionLocal = _make_session()
    db = TestingSessionLocal()
    run = ProviderSnapshotRun(
        snapshot_key=ProviderSnapshotService.SNAPSHOT_KEY_FUNDAMENTALS,
        run_mode="publish",
        status="published",
        source_revision="fundamentals_v1:20261219000000",
        symbols_total=2,
        symbols_published=2,
        created_at=datetime.utcnow(),
        published_at=datetime.utcnow(),
    )
    db.add(run)
    db.flush()
    for symbol in ("AAPL", "NOPRICE"):
        db.add(
            StockUniverse(
                symbol=symbol,
                exchange="NASDAQ",
                is_active=True,
                status=UNIVERSE_STATUS_ACTIVE,
                status_reason="active",
            )
        )
        db.add(
            ProviderSnapshotRow(
                run_id=run.id,
                symbol=symbol,
                exchange="NASDAQ",
                row_hash=f"{symbol}-hash",
                normalized_payload_json=json.dumps({"symbol": symbol, "avg_volume": 43_370_000}),
                raw_payload_json=None,
            )
        )
    db.add(ProviderSnapshotPointer(snapshot_key=ProviderSnapshotService.SNAPSHOT_KEY_FUNDAMENTALS, run_id=run.id))
    db.commit()

    service = _make_provider_snapshot_service()
    service.fundamentals_cache = _StubFundamentalsCache(
        cached={"AAPL": {"avg_volume": 52_000_000, "adv_usd": 17_566_158_293}}
    )
    bundle_path = tmp_path / "weekly-reference.json.gz"
    service.export_weekly_reference_bundle(
        db, output_path=bundle_path, bundle_asset_name=bundle_path.name
    )

    with gzip.open(bundle_path, "rt", encoding="utf-8") as fh:
        rows = json.load(fh)["snapshot"]["rows"]
    volumes = {row["symbol"]: row["normalized_payload"]["avg_volume"] for row in rows}
    assert volumes == {"AAPL": 52_000_000, "NOPRICE": 43_370_000}
    db.close()


def test_create_snapshot_run_rolls_back_its_run_when_finviz_fetch_fails(monkeypatch):
    """#520: a Finviz HTTP error must not leave a half-built run in the session."""
    import requests

    TestingSessionLocal = _make_session()
    db = TestingSessionLocal()
    service = _make_provider_snapshot_service()

    def refuse(exchange_filter=None, **kwargs):
        raise requests.HTTPError("403 Client Error: Forbidden")

    monkeypatch.setattr(service, "_build_snapshot_rows", refuse)

    with pytest.raises(requests.HTTPError):
        service.create_snapshot_run(db, run_mode="publish", publish=True)

    assert db.query(ProviderSnapshotRun).count() == 0
    db.close()


def test_export_weekly_reference_bundle_dates_reused_seed_by_its_data(tmp_path):
    """#520: a bundle rebuilt from a prior seed must not claim this week's date."""
    TestingSessionLocal = _make_session()
    db = TestingSessionLocal()
    db.add(
        StockUniverse(
            symbol="AAPL",
            exchange="NASDAQ",
            is_active=True,
            status=UNIVERSE_STATUS_ACTIVE,
            status_reason="active",
        )
    )
    run = ProviderSnapshotRun(
        snapshot_key=ProviderSnapshotService.SNAPSHOT_KEY_FUNDAMENTALS,
        run_mode="publish",
        status="published",
        source_revision="fundamentals_v1:20261003161500-seeded-fallback",
        coverage_stats_json=json.dumps({"seed_as_of_date": "2026-09-26"}),
        symbols_total=1,
        symbols_published=1,
        created_at=datetime(2026, 10, 3, 16, 15),
        published_at=datetime(2026, 10, 3, 16, 15),
    )
    db.add(run)
    db.flush()
    db.add(
        ProviderSnapshotRow(
            run_id=run.id,
            symbol="AAPL",
            exchange="NASDAQ",
            row_hash="AAPL-hash",
            normalized_payload_json=json.dumps({"symbol": "AAPL"}),
            raw_payload_json=None,
        )
    )
    db.add(ProviderSnapshotPointer(snapshot_key=ProviderSnapshotService.SNAPSHOT_KEY_FUNDAMENTALS, run_id=run.id))
    db.commit()

    service = _make_provider_snapshot_service()
    service.fundamentals_cache = _StubFundamentalsCache(cached={})
    bundle_path = tmp_path / "weekly-reference.json.gz"
    manifest_path = tmp_path / "weekly-reference-latest.json"
    result = service.export_weekly_reference_bundle(
        db,
        output_path=bundle_path,
        bundle_asset_name=bundle_path.name,
        latest_manifest_path=manifest_path,
    )

    assert result["as_of_date"] == "2026-09-26"
    assert json.loads(manifest_path.read_text())["as_of_date"] == "2026-09-26"
    db.close()


@pytest.mark.parametrize(
    "reused_source", ["prior_weekly_reference_seed", "seeded_weekly_reference_cache"]
)
def test_hydrate_keeps_the_finviz_timestamp_of_rows_republished_from_a_prior_bundle(reused_source):
    """#520: rows reused when Finviz failed must not look freshly observed downstream."""
    TestingSessionLocal = _make_session()
    db = TestingSessionLocal()
    for symbol in ("AAPL", "MSFT"):
        db.add(
            StockUniverse(
                symbol=symbol,
                exchange="NASDAQ",
                is_active=True,
                status=UNIVERSE_STATUS_ACTIVE,
                status_reason="active",
            )
        )
    published_at = datetime(2026, 10, 3, 16, 15)
    run = ProviderSnapshotRun(
        snapshot_key=ProviderSnapshotService.SNAPSHOT_KEY_FUNDAMENTALS,
        run_mode="publish",
        status="published",
        source_revision="fundamentals_v1:20261003161500-seeded-fallback",
        created_at=published_at,
        published_at=published_at,
    )
    db.add(run)
    db.flush()
    db.add_all(
        [
            ProviderSnapshotRow(
                run_id=run.id,
                symbol="AAPL",
                exchange="NASDAQ",
                row_hash="aapl",
                normalized_payload_json=json.dumps({"symbol": "AAPL", "market_cap": 1000}),
                raw_payload_json=json.dumps({"overview": {"Ticker": "AAPL"}}),
            ),
            ProviderSnapshotRow(
                run_id=run.id,
                symbol="MSFT",
                exchange="NASDAQ",
                row_hash="msft",
                normalized_payload_json=json.dumps(
                    {
                        "symbol": "MSFT",
                        "market_cap": 2000,
                        "finviz_snapshot_at": "2026-09-26T17:14:27",
                        "finviz_snapshot_revision": "fundamentals_v1:20260926171427",
                    }
                ),
                raw_payload_json=json.dumps({"source": reused_source}),
            ),
        ]
    )
    db.add(
        ProviderSnapshotPointer(
            snapshot_key=ProviderSnapshotService.SNAPSHOT_KEY_FUNDAMENTALS,
            run_id=run.id,
        )
    )
    db.commit()

    service = _make_provider_snapshot_service()
    service.fundamentals_cache = _StubFundamentalsCache()
    service.price_cache = _StubPriceCache()
    service.technical_calc = _StubTechnicalCalc()

    service.hydrate_published_snapshot(db, allow_yahoo_hydration=False)

    stored = service.fundamentals_cache.stored
    assert stored["AAPL"]["finviz_snapshot_at"] == published_at.isoformat()
    assert stored["AAPL"]["finviz_snapshot_revision"] == run.source_revision
    assert stored["MSFT"]["finviz_snapshot_at"] == "2026-09-26T17:14:27"
    assert stored["MSFT"]["finviz_snapshot_revision"] == "fundamentals_v1:20260926171427"
    db.close()

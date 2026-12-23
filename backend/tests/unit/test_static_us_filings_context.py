from __future__ import annotations

from datetime import date
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
import sqlalchemy as sa
import yaml
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.infra.db.models.feature_store import FeatureRun, FeatureRunPointer, StockFeatureDaily
from app.models.sec_8k_event import Sec8kEvent
from app.models.short_interest import SecFtdHistory, ShortInterestHistory
from app.models.stock import StockFundamental
from app.models.stock_universe import StockUniverse
from app.services import static_us_filings_context as context_module
from app.services.sec_8k_service import SecCikNotFoundError, SecUpstreamError
from app.services.short_interest_service import ShortInterestUpstreamError
from app.services.static_chart_bundle_exporter import StaticChartBundleExporter
from app.services.static_us_filings_context import (
    build_public_stock_filings_context,
    previous_sec_ftd_period,
    recent_sec_ftd_period,
    sync_static_us_filings_context,
    top_static_us_symbols,
)

WORKFLOW = Path(__file__).resolve().parents[3] / ".github" / "workflows" / "static-site.yml"


@pytest.fixture
def db():
    engine = sa.create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    for model in (
        Sec8kEvent,
        ShortInterestHistory,
        SecFtdHistory,
        StockFundamental,
        StockUniverse,
        FeatureRun,
        FeatureRunPointer,
        StockFeatureDaily,
    ):
        model.__table__.create(engine)
    session = sessionmaker(bind=engine)()
    yield session
    session.close()


# --- FTD period -----------------------------------------------------------------


def test_recent_ftd_period_boundaries():
    assert recent_sec_ftd_period(date(2027, 1, 4)) == (2026, 12, "a")  # Dec 15
    assert recent_sec_ftd_period(date(2027, 1, 5)) == (2026, 12, "b")  # Dec 16
    assert recent_sec_ftd_period(date(2027, 1, 20)) == (2026, 12, "b")  # Dec 31
    assert recent_sec_ftd_period(date(2027, 1, 21)) == (2027, 1, "a")  # Jan 1


def test_previous_ftd_period_crosses_month_and_year():
    assert previous_sec_ftd_period(2026, 12, "b") == (2026, 12, "a")
    assert previous_sec_ftd_period(2026, 12, "a") == (2026, 11, "b")
    assert previous_sec_ftd_period(2027, 1, "a") == (2026, 12, "b")


# --- symbol selection -----------------------------------------------------------


def test_top_symbols_prefer_the_latest_us_run_then_market_cap(db):
    db.add_all(
        [
            StockUniverse(symbol="AAPL", market="US", is_active=True),
            StockUniverse(symbol="MSFT", market="US", is_active=True),
            StockUniverse(symbol="OLD", market="US", is_active=False),
            StockUniverse(symbol="7203.T", market="JP", is_active=True),
            StockFundamental(symbol="AAPL", market_cap_usd=3_000),
            StockFundamental(symbol="MSFT", market_cap_usd=4_000),
            StockFundamental(symbol="OLD", market_cap_usd=9_000),
            StockFundamental(symbol="7203.T", market_cap_usd=9_000),
        ]
    )
    db.commit()
    assert top_static_us_symbols(db, 5) == ["MSFT", "AAPL"]

    db.add(FeatureRun(id=7, as_of_date=date(2026, 12, 18), run_type="daily_snapshot", status="published"))
    db.add(FeatureRunPointer(key="latest_published_market:US", run_id=7))
    db.add_all(
        [
            StockFeatureDaily(run_id=7, symbol="NVDA", as_of_date=date(2026, 12, 18), composite_score=90.0),
            StockFeatureDaily(run_id=7, symbol="AMD", as_of_date=date(2026, 12, 18), composite_score=None),
            StockFeatureDaily(run_id=7, symbol="TSLA", as_of_date=date(2026, 12, 18), composite_score=95.0),
        ]
    )
    db.commit()
    assert top_static_us_symbols(db, 2) == ["TSLA", "NVDA"]
    assert top_static_us_symbols(db, 5) == ["TSLA", "NVDA", "AMD"]


# --- sync -------------------------------------------------------------------------


class _Calls:
    def __init__(self, monkeypatch, *, sec=True, finra=True):
        self.eight_k: list[str] = []
        self.short: list[str] = []
        self.ftd: list[tuple] = []
        self.eight_k_errors: dict[str, Exception] = {}
        self.short_errors: dict[str, Exception] = {}
        self.ftd_errors: dict[tuple, Exception] = {}
        monkeypatch.setattr(context_module, "get_sec_user_agent", lambda: "UA test@example.com" if sec else "")
        monkeypatch.setattr(context_module, "is_finra_configured", lambda: finra)
        monkeypatch.setattr(context_module, "sync_symbol_8k_events", self._eight_k)
        monkeypatch.setattr(context_module, "sync_symbol_short_interest", self._short)
        monkeypatch.setattr(context_module, "sync_sec_ftd_period", self._ftd)

    def _eight_k(self, _db, symbol, *, limit):
        self.eight_k.append(symbol)
        if symbol in self.eight_k_errors:
            raise self.eight_k_errors[symbol]
        return []

    def _short(self, _db, symbol, *, limit):
        self.short.append(symbol)
        if symbol in self.short_errors:
            raise self.short_errors[symbol]
        return 2

    def _ftd(self, _db, year, month, half, *, symbols):
        self.ftd.append((year, month, half, frozenset(symbols)))
        if (year, month, half) in self.ftd_errors:
            raise self.ftd_errors[(year, month, half)]
        return 7


def test_sync_is_a_no_op_without_credentials(db, monkeypatch):
    calls = _Calls(monkeypatch, sec=False, finra=False)
    summary = sync_static_us_filings_context(db, ["AAPL"], as_of_date=date(2026, 12, 22))
    assert (calls.eight_k, calls.short, calls.ftd) == ([], [], [])
    assert summary["sec_configured"] is False and summary["finra_configured"] is False
    assert summary["symbols_targeted"] == 1


def test_sync_dedupes_caps_and_syncs_each_configured_source(db, monkeypatch):
    calls = _Calls(monkeypatch)
    summary = sync_static_us_filings_context(
        db, ["aapl", "AAPL", " msft ", "", "NVDA"], as_of_date=date(2026, 12, 22), max_symbols=2
    )
    assert calls.eight_k == ["AAPL", "MSFT"]
    assert calls.short == ["AAPL", "MSFT"]
    assert calls.ftd == [(2026, 12, "a", frozenset({"AAPL", "MSFT"}))]
    assert summary == {
        "symbols_targeted": 2,
        "sec_configured": True,
        "finra_configured": True,
        "sec_8k_synced": 2,
        "sec_8k_errors": 0,
        "short_interest_synced": 2,
        "short_interest_errors": 0,
        "ftd_rows_synced": 7,
        "ftd_period": "202612a",
    }


def test_sync_fails_open_per_symbol_and_falls_back_to_the_previous_ftd_file(db, monkeypatch):
    calls = _Calls(monkeypatch)
    calls.eight_k_errors = {"AAPL": SecUpstreamError("503"), "MSFT": SecCikNotFoundError("none")}
    calls.short_errors = {"NVDA": ShortInterestUpstreamError("500")}
    calls.ftd_errors = {(2026, 12, "a"): ShortInterestUpstreamError("404")}
    summary = sync_static_us_filings_context(db, ["AAPL", "MSFT", "NVDA"], as_of_date=date(2026, 12, 22))
    assert calls.eight_k == ["AAPL", "MSFT", "NVDA"]
    assert calls.short == ["AAPL", "MSFT", "NVDA"]
    assert [call[:3] for call in calls.ftd] == [(2026, 12, "a"), (2026, 11, "b")]
    assert summary["sec_8k_synced"] == 1 and summary["sec_8k_errors"] == 2
    assert summary["short_interest_synced"] == 2 and summary["short_interest_errors"] == 1
    assert summary["ftd_period"] == "202611b"


def test_sync_abandons_a_provider_after_consecutive_failures(db, monkeypatch):
    calls = _Calls(monkeypatch, sec=False)
    symbols = [f"S{index}" for index in range(10)]
    calls.short_errors = {symbol: ShortInterestUpstreamError("down") for symbol in symbols}
    summary = sync_static_us_filings_context(db, symbols)
    assert calls.short == symbols[: context_module.MAX_CONSECUTIVE_UPSTREAM_FAILURES]
    assert summary["short_interest_errors"] == context_module.MAX_CONSECUTIVE_UPSTREAM_FAILURES


# --- public read model ----------------------------------------------------------


def _event(symbol, accession, filed, *, claimable=True, event_type="officer_change"):
    return Sec8kEvent(
        symbol=symbol,
        cik="0000320193",
        accession_number=accession,
        form="8-K",
        filed_date=filed,
        filing_url=f"https://www.sec.gov/Archives/edgar/data/320193/{accession}.htm",
        item_codes=["5.02"],
        events=[{"item_code": "5.02", "event_type": event_type, "label": "x", "claimable": claimable}],
        primary_event_type=event_type if claimable else "exhibits_only",
        is_claimable=claimable,
    )


def test_build_context_reads_public_fields_in_bulk(db):
    db.add_all(
        [
            _event("AAPL", "0001", date(2026, 12, 1)),
            _event("AAPL", "0002", date(2026, 12, 10)),
            _event("AAPL", "0003", date(2026, 12, 15), claimable=False),
            _event("AAPL", "0000", date(2026, 11, 1)),
            ShortInterestHistory(
                symbol="AAPL", settlement_date=date(2026, 11, 14), short_interest=100, days_to_cover=1.5
            ),
            ShortInterestHistory(
                symbol="AAPL",
                settlement_date=date(2026, 11, 28),
                short_interest=120,
                change_pct=20.0,
                days_to_cover=2.0,
            ),
            SecFtdHistory(symbol="AAPL", settlement_date=date(2026, 12, 1), quantity=1500, cusip="037833100"),
            SecFtdHistory(symbol="AAPL", settlement_date=date(2026, 12, 2), quantity=700, price=191.0),
            StockFundamental(symbol="AAPL", shares_outstanding=1_000, short_float=9.9),
            StockFundamental(symbol="MSFT", short_interest=50, short_float=1.2, short_ratio=0.8),
            StockFundamental(symbol="EMPTY", market_cap_usd=1),
        ]
    )
    db.commit()

    context = build_public_stock_filings_context(db, ["aapl", "MSFT", "EMPTY", "NONE"], max_8k=2, max_ftd=1)

    assert set(context) == {"AAPL", "MSFT"}
    aapl = context["AAPL"]
    assert aapl["sec_events"] == [
        {
            "accession_number": "0002",
            "form": "8-K",
            "filed_date": "2026-12-10",
            "primary_event_type": "officer_change",
            "primary_label": "Director or Officer Change",
            "item_codes": ["5.02"],
            "filing_url": "https://www.sec.gov/Archives/edgar/data/320193/0002.htm",
        },
        {
            "accession_number": "0001",
            "form": "8-K",
            "filed_date": "2026-12-01",
            "primary_event_type": "officer_change",
            "primary_label": "Director or Officer Change",
            "item_codes": ["5.02"],
            "filing_url": "https://www.sec.gov/Archives/edgar/data/320193/0001.htm",
        },
    ]
    short = aapl["short_interest"]
    assert short["summary"]["source"] == "finra"
    assert short["summary"]["settlement_date"] == "2026-11-28"
    assert short["summary"]["short_pct_shares"] == pytest.approx(12.0)
    assert short["summary"]["short_pct_basis"] == "shares_outstanding"
    assert [point["settlement_date"] for point in short["history"]] == ["2026-11-14", "2026-11-28"]
    assert short["ftd_history"] == [{"settlement_date": "2026-12-02", "quantity": 700, "price": 191.0}]

    msft = context["MSFT"]
    assert "sec_events" not in msft
    assert msft["short_interest"] == {
        "summary": {
            "source": "fundamentals_snapshot",
            "settlement_date": None,
            "short_interest": 50,
            "short_pct_shares": 1.2,
            "short_pct_basis": "float",
            "days_to_cover": 0.8,
            "change_shares": None,
            "change_pct": None,
        }
    }


# --- chart bundle exporter ------------------------------------------------------


def _exporter(written: dict):
    frame = pd.DataFrame(
        {"Open": [1.0, 2.0], "High": [1.5, 2.5], "Low": [0.5, 1.5], "Close": [1.2, 2.2], "Volume": [10, 20]},
        index=pd.date_range(end=pd.Timestamp.now().normalize(), periods=2, freq="D"),
    )
    return StaticChartBundleExporter(
        price_cache=SimpleNamespace(
            get_many_cached_only=lambda symbols, period="2y": {symbol: frame for symbol in symbols},
            get_cached_only=lambda symbol, period="2y": None,
        ),
        fundamentals_cache=SimpleNamespace(get_many_cached_only=lambda symbols: {}),
        benchmark_cache=SimpleNamespace(get_benchmark_candidates=lambda market: [], get_benchmark_symbol=lambda m: "SPY"),
        json_writer=lambda path, payload: written.__setitem__(Path(path).name, payload),
        scan_row_serializer=lambda row: row,
    )


def test_chart_payloads_carry_filings_context_only_when_present(tmp_path):
    written: dict = {}
    run = SimpleNamespace(as_of_date=date(2026, 12, 18), config={"universe": {"market": "US"}})
    filings = {"AAPL": {"sec_events": [{"accession_number": "0001"}], "short_interest": {"summary": {}}}}
    _exporter(written).export(
        output_dir=tmp_path,
        generated_at="2026-12-18T22:00:00Z",
        run=run,
        rows=[{"symbol": "AAPL"}, {"symbol": "MSFT"}],
        filings_context_by_symbol=filings,
    )
    assert written["AAPL.json"]["sec_events"] == [{"accession_number": "0001"}]
    assert written["AAPL.json"]["short_interest"] == {"summary": {}}
    assert "sec_events" not in written["MSFT.json"] and "short_interest" not in written["MSFT.json"]

    written.clear()
    _exporter(written).export(output_dir=tmp_path, generated_at="x", run=run, rows=[{"symbol": "AAPL"}])
    assert "sec_events" not in written["AAPL.json"]


def test_static_workflow_syncs_us_filings_fail_open_before_the_export():
    steps = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))["jobs"]["build-market"]["steps"]
    names = [step.get("name") for step in steps]
    sync = steps[names.index("Sync US filings context (SEC 8-K, short interest, FTD)")]
    assert names.index(sync["name"]) == names.index("Export market static data bundle") - 1
    assert sync["if"] == "${{ matrix.market == 'US' }}"
    assert sync["continue-on-error"] is True
    assert "python scripts/sync_static_us_filings.py --limit 200" in sync["run"]
    assert set(sync["env"]) == {
        "EXPOSURE_SEC_USER_AGENT",
        "SEC_EDGAR_USER_AGENT",
        "FINRA_CLIENT_ID",
        "FINRA_CLIENT_SECRET",
    }


def test_export_service_passes_filings_context_for_us_only(db):
    from app.services.static_site_export_service import StaticSiteExportService

    db.add(StockFundamental(symbol="AAPL", short_float=3.0))
    db.commit()
    calls: list[dict] = []
    fake_service = SimpleNamespace(_chart_exporter=SimpleNamespace(export=lambda **kwargs: calls.append(kwargs)))
    rows = [{"symbol": "AAPL"}, {"symbol": "MSFT"}]

    StaticSiteExportService._export_chart_bundle(fake_service, db=db, market="US", serialized_rows=rows)
    StaticSiteExportService._export_chart_bundle(fake_service, db=db, market="JP", serialized_rows=rows)

    assert set(calls[0]["filings_context_by_symbol"]) == {"AAPL"}
    assert "filings_context_by_symbol" not in calls[1]


def test_cli_targets_top_us_symbols_and_prints_the_summary(db, monkeypatch, capsys):
    import importlib.util
    import json

    script = Path(__file__).resolve().parents[2] / "scripts" / "sync_static_us_filings.py"
    spec = importlib.util.spec_from_file_location("sync_static_us_filings", script)
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    db.add_all([StockUniverse(symbol="AAPL", market="US", is_active=True), StockFundamental(symbol="AAPL")])
    db.commit()
    monkeypatch.setattr(cli, "SessionLocal", lambda: db)
    calls = _Calls(monkeypatch, sec=False)

    assert cli.main(["--limit", "5"]) == 0

    assert calls.short == ["AAPL"]
    summary = json.loads(capsys.readouterr().out)
    assert summary["symbols_targeted"] == 1 and summary["short_interest_synced"] == 1

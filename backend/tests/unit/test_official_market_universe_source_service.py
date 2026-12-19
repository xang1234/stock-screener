from __future__ import annotations

import json
from datetime import date
from pathlib import Path
import re
from unittest.mock import MagicMock

from celery.exceptions import Retry
import pandas as pd
import pytest
import requests

import app.services.asx_official_universe_source as asx_source_module
from app.services.asx_official_universe_source import ASXOfficialUniverseSource
from app.services.official_market_universe_source_service import (
    OfficialMarketUniverseSourceService,
    OfficialMarketUniverseSnapshot,
    _FetchedSource,
)


FIXTURES = Path(__file__).resolve().parent / "fixtures" / "universe_sources"


def _fixture_bytes(name: str) -> bytes:
    return (FIXTURES / name).read_bytes()


def _fixture_text(name: str) -> str:
    return (FIXTURES / name).read_text(encoding="cp950")


def test_parse_hk_rows_filters_equities_only():
    service = OfficialMarketUniverseSourceService()

    rows = service.parse_hk_rows(_fixture_bytes("hk_list_of_securities_fixture.xlsx"))

    assert [row["symbol"] for row in rows] == ["0001.HK", "0005.HK"]
    assert all(row["exchange"] == "XHKG" for row in rows)


def test_parse_jp_rows_filters_domestic_equities_and_sets_snapshot_date():
    service = OfficialMarketUniverseSourceService()

    snapshot = service.parse_jp_rows(_fixture_bytes("jp_data_j_fixture.xls"))

    assert snapshot.snapshot_as_of == "2026-03-31"
    assert snapshot.snapshot_id == "jpx-data-j-2026-03-31"
    assert [row["symbol"] for row in snapshot.rows] == ["1301.T", "7203.T"]
    assert [row["industry"] for row in snapshot.rows] == ["水産・農林業", "輸送用機器"]


def test_parse_jp_rows_preserves_alphanumeric_jpx_codes():
    service = OfficialMarketUniverseSourceService()
    frame = pd.DataFrame(
        [
            {
                "日付": "2026-06-05",
                "コード": "130A",
                "銘柄名": "Veritas In Silico",
                "市場・商品区分": "グロース（内国株式）",
                "33業種区分": "医薬品",
                "17業種区分": "医薬品",
            },
            {
                "日付": "2026-06-05",
                "コード": "0335",
                "銘柄名": "Bad zero-prefixed code",
                "市場・商品区分": "グロース（内国株式）",
                "33業種区分": "情報・通信業",
                "17業種区分": "情報通信・サービスその他",
            },
            {
                "日付": "2026-06-05",
                "コード": "7203",
                "銘柄名": "Toyota",
                "市場・商品区分": "プライム（内国株式）",
                "33業種区分": "輸送用機器",
                "17業種区分": "自動車・輸送機",
            },
        ]
    )

    rows, snapshot_date = service._parse_jp_frame(frame)

    assert snapshot_date == date(2026, 6, 5)
    assert [row["symbol"] for row in rows] == ["130A.T", "7203.T"]


def test_parse_nse_rows_filters_eq_series_and_canonicalizes_symbols():
    service = OfficialMarketUniverseSourceService()
    content = "\n".join(
        [
            "SYMBOL,NAME OF COMPANY,SERIES,DATE OF LISTING,PAID UP VALUE,MARKET LOT,ISIN NUMBER,FACE VALUE",
            "RELIANCE,Reliance Industries Limited,EQ,29-NOV-1995,10,1,INE002A01018,10",
            "RELBEES,Reliance ETF,BE,29-NOV-1995,10,1,INE999A01018,10",
            "TCS,Tata Consultancy Services Limited,EQ,25-AUG-2004,1,1,INE467B01029,1",
        ]
    ).encode("utf-8")

    rows = service.parse_nse_rows(content)

    assert [row["symbol"] for row in rows] == ["RELIANCE.NS", "TCS.NS"]
    assert all(row["exchange"] == "XNSE" for row in rows)
    assert rows[0]["isin"] == "INE002A01018"


def test_parse_bse_rows_requires_explicit_active_equity():
    service = OfficialMarketUniverseSourceService()
    content = json.dumps(
        [
            {
                "SCRIP_CD": "500325",
                "Issuer_Name": "Reliance Industries Ltd",
                "Status": "Active",
                "Segment": "Equity",
                "ISIN_NUMBER": "INE002A01018",
                "Mktcap": "1950000.0",
            },
            {
                "SCRIP_CD": "500002",
                "Issuer_Name": "ABB India Limited",
                "Status": "",
                "Segment": "Equity",
                "ISIN_NUMBER": "INE117A01022",
            },
            {
                "SCRIP_CD": "500112",
                "Issuer_Name": "State Trading Corporation",
                "Status": "Active",
                "Segment": "",
                "ISIN_NUMBER": "INE655A01013",
            },
        ]
    ).encode("utf-8")

    rows = service.parse_bse_rows(content)

    assert [row["symbol"] for row in rows] == ["500325.BO"]


def test_fetch_in_snapshot_prefers_nse_for_overlapping_isin(monkeypatch):
    service = OfficialMarketUniverseSourceService()

    monkeypatch.setattr(
        service,
        "fetch_nse_snapshot",
        lambda: OfficialMarketUniverseSnapshot(
            market="IN",
            source_name="nse_official",
            snapshot_id="nse-equity-2026-04-21",
            snapshot_as_of="2026-04-21",
            source_metadata={},
            rows=(
                {
                    "symbol": "RELIANCE.NS",
                    "name": "Reliance Industries Limited",
                    "exchange": "XNSE",
                    "sector": "",
                    "industry": "",
                    "market_cap": None,
                    "isin": "INE002A01018",
                },
                {
                    "symbol": "TCS.NS",
                    "name": "Tata Consultancy Services Limited",
                    "exchange": "XNSE",
                    "sector": "",
                    "industry": "",
                    "market_cap": None,
                    "isin": "INE467B01029",
                },
            ),
        ),
    )
    monkeypatch.setattr(
        service,
        "fetch_bse_snapshot",
        lambda: OfficialMarketUniverseSnapshot(
            market="IN",
            source_name="bse_official",
            snapshot_id="bse-equity-2026-04-21",
            snapshot_as_of="2026-04-21",
            source_metadata={},
            rows=(
                {
                    "symbol": "500325.BO",
                    "name": "Reliance Industries Ltd",
                    "exchange": "XBOM",
                    "sector": "",
                    "industry": "",
                    "market_cap": 1950000.0,
                    "isin": "INE002A01018",
                },
                {
                    "symbol": "506854.BO",
                    "name": "TANFAC Industries Ltd.",
                    "exchange": "XBOM",
                    "sector": "",
                    "industry": "",
                    "market_cap": 4816.33,
                    "isin": "INE639B01023",
                },
            ),
        ),
    )

    snapshot = service.fetch_in_snapshot()

    assert snapshot.market == "IN"
    assert [row["symbol"] for row in snapshot.rows] == ["RELIANCE.NS", "TCS.NS", "506854.BO"]
    assert snapshot.source_metadata["nse_count"] == 2
    assert snapshot.source_metadata["bse_count"] == 2
    assert snapshot.source_metadata["overlap_isin_count"] == 1
    assert snapshot.source_metadata["bse_unavailable"] is None


def test_fetch_in_snapshot_falls_back_to_nse_when_bse_source_is_refused(monkeypatch):
    """#480: BSE's scrip API returns HTTP 403; IN is built from NSE alone."""
    service = OfficialMarketUniverseSourceService()
    nse_row = {
        "symbol": "RELIANCE.NS",
        "name": "Reliance Industries Limited",
        "exchange": "XNSE",
        "sector": "",
        "industry": "",
        "market_cap": None,
        "isin": "INE002A01018",
    }
    monkeypatch.setattr(
        service,
        "fetch_nse_snapshot",
        lambda: OfficialMarketUniverseSnapshot(
            market="IN",
            source_name="nse_official",
            snapshot_id="nse-equity-2026-10-02",
            snapshot_as_of="2026-10-02",
            source_metadata={},
            rows=(nse_row,),
        ),
    )

    def refused():
        raise requests.exceptions.HTTPError("403 Client Error: Forbidden")

    monkeypatch.setattr(service, "fetch_bse_snapshot", refused)

    snapshot = service.fetch_in_snapshot()

    assert [row["symbol"] for row in snapshot.rows] == ["RELIANCE.NS"]
    assert snapshot.snapshot_as_of == "2026-10-02"
    assert snapshot.source_metadata["bse_count"] == 0
    assert snapshot.source_metadata["bse_snapshot_id"] is None
    assert snapshot.source_metadata["bse_unavailable"] == "HTTPError: 403 Client Error: Forbidden"


def test_fetch_kr_snapshot_uses_krx_provider_and_records_live_baseline_metadata(monkeypatch):
    provider_as_of_dates = []

    class FakeKrxProvider:
        def listing_rows(self, *, boards, as_of=None):
            assert boards == ("KOSPI", "KOSDAQ")
            provider_as_of_dates.append(as_of)
            kospi_rows = [
                {
                    "symbol": "005930.KS",
                    "local_code": "005930",
                    "name": "Samsung Electronics",
                    "exchange": "KOSPI",
                }
            ]
            kospi_rows.extend(
                {
                    "symbol": f"{index:06d}.KS",
                    "local_code": f"{index:06d}",
                    "name": f"KOSPI Co {index}",
                    "exchange": "KOSPI",
                }
                for index in range(1, 839)
            )
            kosdaq_rows = [
                {
                    "symbol": "091990.KQ",
                    "local_code": "091990",
                    "name": "Celltrion Healthcare",
                    "exchange": "KOSDAQ",
                }
            ]
            kosdaq_rows.extend(
                {
                    "symbol": f"{100000 + index:06d}.KQ",
                    "local_code": f"{100000 + index:06d}",
                    "name": f"KOSDAQ Co {index}",
                    "exchange": "KOSDAQ",
                }
                for index in range(1, 1819)
            )
            return [*kospi_rows, *kosdaq_rows]

    market_calendar = MagicMock()
    market_calendar.last_completed_trading_day.return_value = date(2026, 4, 30)
    service = OfficialMarketUniverseSourceService(
        kr_provider=FakeKrxProvider(),
        market_calendar=market_calendar,
    )

    snapshot = service.fetch_kr_snapshot()

    assert provider_as_of_dates == [date(2026, 4, 30)]
    assert snapshot.market == "KR"
    assert snapshot.source_name == "krx_official"
    assert snapshot.snapshot_id == "krx-listings-2026-04-30"
    assert snapshot.snapshot_as_of == "2026-04-30"
    assert len(snapshot.rows) == 2658
    rows_by_symbol = {row["symbol"]: row for row in snapshot.rows}
    assert rows_by_symbol["005930.KS"]["sector"] == "Information Technology"
    assert rows_by_symbol["091990.KQ"]["industry_group"] == "Biotechnology"
    assert snapshot.source_metadata["row_counts"] == {"kospi": 839, "kosdaq": 1819}
    assert snapshot.source_metadata["source_count"] == 2658
    assert snapshot.source_metadata["listing_as_of"] == "2026-04-30"
    assert snapshot.source_metadata["excluded_boards"] == ["KONEX"]
    assert snapshot.source_metadata["validated_krx_baseline"]["kospi"] == 839
    assert snapshot.source_metadata["validated_krx_baseline"]["kosdaq"] == 1819
    assert snapshot.source_metadata["validated_krx_baseline_tolerance"] == 0.02
    assert snapshot.source_metadata["validated_krx_baseline"]["source_url"].startswith(
        "https://global.krx.co.kr/"
    )


def test_fetch_kr_snapshot_falls_back_to_previous_seoul_weekday_when_calendar_unavailable(monkeypatch):
    provider_as_of_dates = []

    class FakeKrxProvider:
        def listing_rows(self, *, boards, as_of=None):
            provider_as_of_dates.append(as_of)
            return [
                {
                    "symbol": "005930.KS",
                    "local_code": "005930",
                    "name": "Samsung Electronics",
                    "exchange": "KOSPI",
                },
                {
                    "symbol": "091990.KQ",
                    "local_code": "091990",
                    "name": "Celltrion Healthcare",
                    "exchange": "KOSDAQ",
                },
            ]

    market_calendar = MagicMock()
    market_calendar.last_completed_trading_day.side_effect = RuntimeError("calendar unavailable")
    monkeypatch.setattr(
        OfficialMarketUniverseSourceService,
        "_seoul_today",
        staticmethod(lambda: date(2026, 5, 2)),
    )
    service = OfficialMarketUniverseSourceService(
        kr_provider=FakeKrxProvider(),
        market_calendar=market_calendar,
    )

    snapshot = service.fetch_kr_snapshot()

    assert provider_as_of_dates == [date(2026, 5, 1)]
    assert snapshot.snapshot_id == "krx-listings-2026-05-01"
    assert snapshot.snapshot_as_of == "2026-05-01"
    assert snapshot.source_metadata["listing_as_of"] == "2026-05-01"


def test_fetch_kr_snapshot_falls_back_to_current_listing_rows_when_historical_empty(monkeypatch):
    provider_calls = []

    class FakeKrxProvider:
        def listing_rows(self, *, boards, as_of=None):
            provider_calls.append((boards, as_of))
            if as_of is not None:
                return []
            return [
                {
                    "symbol": "005930.KS",
                    "local_code": "005930",
                    "name": "Samsung Electronics",
                    "exchange": "KOSPI",
                },
                {
                    "symbol": "091990.KQ",
                    "local_code": "091990",
                    "name": "Celltrion Healthcare",
                    "exchange": "KOSDAQ",
                },
            ]

    market_calendar = MagicMock()
    market_calendar.last_completed_trading_day.return_value = date(2026, 4, 30)
    monkeypatch.setattr(
        OfficialMarketUniverseSourceService,
        "_seoul_today",
        staticmethod(lambda: date(2026, 5, 2)),
    )
    service = OfficialMarketUniverseSourceService(
        kr_provider=FakeKrxProvider(),
        market_calendar=market_calendar,
    )

    snapshot = service.fetch_kr_snapshot()

    assert provider_calls == [
        (("KOSPI", "KOSDAQ"), date(2026, 4, 30)),
        (("KOSPI", "KOSDAQ"), None),
    ]
    assert [row["symbol"] for row in snapshot.rows] == ["005930.KS", "091990.KQ"]
    assert snapshot.snapshot_id == "krx-listings-2026-04-30"
    assert snapshot.snapshot_as_of == "2026-04-30"
    assert snapshot.source_metadata["requested_listing_as_of"] == "2026-04-30"
    assert snapshot.source_metadata["listing_as_of"] == "2026-04-30"
    assert snapshot.source_metadata["krx_listing_mode"] == "current_listing_fallback"
    assert snapshot.source_metadata["historical_listing_empty"] is True


def test_fetch_kr_snapshot_raises_when_historical_and_current_listing_rows_are_empty():
    class EmptyKrxProvider:
        def listing_rows(self, *, boards, as_of=None):
            return []

    market_calendar = MagicMock()
    market_calendar.last_completed_trading_day.return_value = date(2026, 4, 30)
    service = OfficialMarketUniverseSourceService(
        kr_provider=EmptyKrxProvider(),
        market_calendar=market_calendar,
    )

    with pytest.raises(ValueError, match="KR official universe fetch returned no KOSPI/KOSDAQ rows"):
        service.fetch_kr_snapshot()


def test_fetch_kr_snapshot_falls_back_when_historical_rows_have_no_supported_boards(monkeypatch):
    provider_calls = []

    class FakeKrxProvider:
        def listing_rows(self, *, boards, as_of=None):
            provider_calls.append((boards, as_of))
            if as_of is not None:
                return [
                    {
                        "symbol": "000001.KN",
                        "local_code": "000001",
                        "name": "Konex Only",
                        "exchange": "KONEX",
                    }
                ]
            return [
                {
                    "symbol": "005930.KS",
                    "local_code": "005930",
                    "name": "Samsung Electronics",
                    "exchange": "KOSPI",
                },
                {
                    "symbol": "091990.KQ",
                    "local_code": "091990",
                    "name": "Celltrion Healthcare",
                    "exchange": "KOSDAQ",
                },
            ]

    market_calendar = MagicMock()
    market_calendar.last_completed_trading_day.return_value = date(2026, 4, 30)
    monkeypatch.setattr(
        OfficialMarketUniverseSourceService,
        "_seoul_today",
        staticmethod(lambda: date(2026, 5, 1)),
    )
    service = OfficialMarketUniverseSourceService(
        kr_provider=FakeKrxProvider(),
        market_calendar=market_calendar,
    )

    snapshot = service.fetch_kr_snapshot()

    assert provider_calls == [
        (("KOSPI", "KOSDAQ"), date(2026, 4, 30)),
        (("KOSPI", "KOSDAQ"), None),
    ]
    assert [row["symbol"] for row in snapshot.rows] == ["005930.KS", "091990.KQ"]
    assert snapshot.source_metadata["row_counts"] == {"kospi": 1, "kosdaq": 1}
    assert snapshot.source_metadata["krx_listing_mode"] == "current_listing_fallback"


def test_fetch_kr_snapshot_filters_unsupported_boards_from_mixed_rows():
    class MixedKrxProvider:
        def listing_rows(self, *, boards, as_of=None):
            return [
                {
                    "symbol": "005930.KS",
                    "local_code": "005930",
                    "name": "Samsung Electronics",
                    "exchange": "KOSPI",
                },
                {
                    "symbol": "091990.KQ",
                    "local_code": "091990",
                    "name": "Celltrion Healthcare",
                    "exchange": "KOSDAQ",
                },
                {
                    "symbol": "000001.KN",
                    "local_code": "000001",
                    "name": "Konex Only",
                    "exchange": "KONEX",
                },
            ]

    market_calendar = MagicMock()
    market_calendar.last_completed_trading_day.return_value = date(2026, 4, 30)
    service = OfficialMarketUniverseSourceService(
        kr_provider=MixedKrxProvider(),
        market_calendar=market_calendar,
    )

    snapshot = service.fetch_kr_snapshot()

    assert [row["symbol"] for row in snapshot.rows] == ["005930.KS", "091990.KQ"]
    assert snapshot.source_metadata["row_counts"] == {"kospi": 1, "kosdaq": 1}
    assert snapshot.source_metadata["source_count"] == 2


_KR_ROW_BY_BOARD = {
    "KOSPI": {"symbol": "005930.KS", "local_code": "005930", "exchange": "KOSPI"},
    "KOSDAQ": {"symbol": "091990.KQ", "local_code": "091990", "exchange": "KOSDAQ"},
}


def _kr_service_reading_boards(*, historical, current):
    class BoardKrxProvider:
        def listing_rows(self, *, boards, as_of=None):
            readable = current if as_of is None else historical
            return [dict(_KR_ROW_BY_BOARD[board]) for board in boards if board in readable]

    market_calendar = MagicMock()
    market_calendar.last_completed_trading_day.return_value = date(2026, 4, 30)
    return OfficialMarketUniverseSourceService(
        kr_provider=BoardKrxProvider(),
        market_calendar=market_calendar,
    )


@pytest.mark.parametrize("historical_readable", [True, False])
@pytest.mark.parametrize(("readable", "missing"), [("KOSPI", "KOSDAQ"), ("KOSDAQ", "KOSPI")])
def test_fetch_kr_snapshot_rejects_half_a_market(readable, missing, historical_readable):
    service = _kr_service_reading_boards(
        historical={readable} if historical_readable else set(),
        current={readable},
    )

    with pytest.raises(ValueError, match=f"returned no {missing} rows"):
        service.fetch_kr_snapshot()


def test_fetch_kr_snapshot_replaces_half_a_historical_listing_with_the_current_one():
    service = _kr_service_reading_boards(
        historical={"KOSPI"},
        current={"KOSPI", "KOSDAQ"},
    )

    snapshot = service.fetch_kr_snapshot()

    assert [row["symbol"] for row in snapshot.rows] == ["005930.KS", "091990.KQ"]
    assert snapshot.source_metadata["krx_listing_mode"] == "current_listing_fallback"
    assert snapshot.source_metadata["historical_listing_empty"] is False


def test_fetch_kr_snapshot_raises_when_fallback_has_no_supported_boards():
    class UnsupportedKrxProvider:
        def listing_rows(self, *, boards, as_of=None):
            return [
                {
                    "symbol": "000001.KN",
                    "local_code": "000001",
                    "name": "Konex Only",
                    "exchange": "KONEX",
                }
            ]

    market_calendar = MagicMock()
    market_calendar.last_completed_trading_day.return_value = date(2026, 4, 30)
    service = OfficialMarketUniverseSourceService(
        kr_provider=UnsupportedKrxProvider(),
        market_calendar=market_calendar,
    )

    with pytest.raises(ValueError, match="KR official universe fetch returned no KOSPI/KOSDAQ rows"):
        service.fetch_kr_snapshot()


@pytest.mark.parametrize(
    ("today", "expected_previous"),
    [
        (date(2026, 5, 4), date(2026, 5, 1)),
        (date(2026, 5, 5), date(2026, 5, 4)),
        (date(2026, 5, 9), date(2026, 5, 8)),
        (date(2026, 5, 10), date(2026, 5, 8)),
    ],
)
def test_previous_seoul_business_day_returns_last_completed_weekday(today, expected_previous):
    assert OfficialMarketUniverseSourceService._previous_seoul_business_day(today) == expected_previous


def test_enrich_kr_rows_returns_raw_rows_when_taxonomy_lazy_load_fails(monkeypatch):
    import app.services.market_taxonomy_service as taxonomy_module
    from app.services.market_taxonomy_service import TaxonomyLoadError

    rows = [
        {
            "symbol": "005930.KS",
            "local_code": "005930",
            "name": "Samsung Electronics",
            "exchange": "KOSPI",
            "sector": "",
        }
    ]

    class BrokenTaxonomy:
        @staticmethod
        def get(*args, **kwargs):
            raise TaxonomyLoadError("malformed korea-deep.csv")

    monkeypatch.setattr(taxonomy_module, "get_market_taxonomy_service", lambda: BrokenTaxonomy())

    enriched = OfficialMarketUniverseSourceService._enrich_kr_rows_with_taxonomy(rows)

    assert enriched == rows


def test_fetch_kr_snapshot_records_baseline_drift_without_rejecting_source():
    class LowCountKrxProvider:
        def listing_rows(self, *, boards, as_of=None):
            return [
                {
                    "symbol": "005930.KS",
                    "local_code": "005930",
                    "name": "Samsung Electronics",
                    "exchange": "KOSPI",
                },
                {
                    "symbol": "091990.KQ",
                    "local_code": "091990",
                    "name": "Celltrion Healthcare",
                    "exchange": "KOSDAQ",
                },
            ]

    service = OfficialMarketUniverseSourceService(kr_provider=LowCountKrxProvider())

    snapshot = service.fetch_kr_snapshot()

    assert [row["symbol"] for row in snapshot.rows] == ["005930.KS", "091990.KQ"]
    assert snapshot.source_metadata["krx_baseline_status"] == "outside_static_baseline"
    assert snapshot.source_metadata["validated_krx_baseline_breaches"] == [
        {"board": "kospi", "actual": 1, "expected": 839, "min": 823, "max": 855},
        {"board": "kosdaq", "actual": 1, "expected": 1819, "min": 1783, "max": 1855},
    ]


def test_fetch_cn_snapshot_uses_akshare_provider_and_records_validated_baseline():
    class FakeCnProvider:
        def listing_rows(self, *, as_of=None):
            return [
                {
                    "symbol": "600519.SS",
                    "local_code": "600519",
                    "name": "Kweichow Moutai",
                    "exchange": "SSE",
                    "board": "SSE_MAIN",
                    "industry": "Beverage Manufacturing",
                },
                {
                    "symbol": "000001.SZ",
                    "local_code": "000001",
                    "name": "Ping An Bank",
                    "exchange": "SZSE",
                    "board": "SZSE_MAIN",
                    "industry": "Banking",
                },
                {
                    "symbol": "920118.BJ",
                    "local_code": "920118",
                    "name": "Taihu Snow",
                    "exchange": "BJSE",
                    "board": "BSE",
                    "industry": "Textile Manufacturing",
                },
            ]

    service = OfficialMarketUniverseSourceService(cn_provider=FakeCnProvider())

    snapshot = service.fetch_cn_snapshot()

    assert snapshot.market == "CN"
    assert snapshot.source_name == "cn_akshare_eastmoney"
    assert snapshot.snapshot_id.startswith("cn-a-share-")
    assert [row["symbol"] for row in snapshot.rows] == ["600519.SS", "000001.SZ", "920118.BJ"]
    assert snapshot.source_metadata["row_counts"] == {"sse": 1, "szse": 1, "bse": 1}
    assert snapshot.source_metadata["source_count"] == 3
    assert snapshot.source_metadata["validated_cn_baseline"]["total"] == 5492
    assert snapshot.source_metadata["validated_cn_baseline_tolerance"] == 0.02
    assert snapshot.source_metadata["cn_baseline_status"] == "outside_static_baseline"


def test_get_cn_provider_uses_cn_listing_default_when_timeout_not_overridden(monkeypatch):
    from app.config import settings as settings_module

    monkeypatch.setattr(settings_module, "universe_source_timeout_seconds", 60)
    monkeypatch.setattr(settings_module, "universe_source_timeout_seconds_cn", 300)

    service = OfficialMarketUniverseSourceService()
    cn_provider = service._get_cn_provider()

    assert cn_provider._timeout_seconds == 60
    assert cn_provider._listing_timeout_seconds == 300


def test_get_cn_provider_propagates_explicit_service_level_timeout(monkeypatch):
    from app.config import settings as settings_module

    monkeypatch.setattr(settings_module, "universe_source_timeout_seconds", 60)
    monkeypatch.setattr(settings_module, "universe_source_timeout_seconds_cn", 300)

    service = OfficialMarketUniverseSourceService(timeout_seconds=2)
    cn_provider = service._get_cn_provider()

    assert cn_provider._timeout_seconds == 2
    assert cn_provider._listing_timeout_seconds == 2


def test_fetch_tw_snapshot_combines_twse_and_tpex_rows(monkeypatch):
    service = OfficialMarketUniverseSourceService()
    html_twse = _fixture_bytes("twse_stocks_fixture.html")
    html_tpex = _fixture_bytes("tpex_stocks_fixture.html")

    responses = {
        "https://isin.twse.com.tw/isin/e_C_public.jsp?strMode=2": _FetchedSource(
            url="https://isin.twse.com.tw/isin/e_C_public.jsp?strMode=2",
            content=html_twse,
            fetched_at="2026-04-16T01:00:00+00:00",
            last_modified="Wed, 16 Apr 2026 00:00:00 GMT",
            tls_verification_disabled=False,
        ),
        "https://isin.twse.com.tw/isin/e_C_public.jsp?strMode=4": _FetchedSource(
            url="https://isin.twse.com.tw/isin/e_C_public.jsp?strMode=4",
            content=html_tpex,
            fetched_at="2026-04-16T01:01:00+00:00",
            last_modified="Wed, 16 Apr 2026 00:00:00 GMT",
            tls_verification_disabled=False,
        ),
    }

    monkeypatch.setattr(service, "_http_get", lambda url, allow_insecure_fallback=False: responses[url])

    snapshot = service.fetch_tw_snapshot()

    assert snapshot.source_name == "tw_reference_bundle"
    assert snapshot.snapshot_id == "tw-reference-bundle-2026-04-16"
    assert snapshot.snapshot_as_of == "2026-04-16"
    assert [row["symbol"] for row in snapshot.rows] == ["1101.TW", "2330.TW", "6488.TWO"]
    assert snapshot.source_metadata["row_counts"] == {"twse": 2, "tpex": 1}


def test_fetch_tw_snapshot_retries_when_listing_page_is_transiently_invalid(
    monkeypatch,
):
    service = OfficialMarketUniverseSourceService()
    html_twse = _fixture_bytes("twse_stocks_fixture.html")
    html_tpex = _fixture_bytes("tpex_stocks_fixture.html")
    calls: list[str] = []
    responses = iter(
        [
            _FetchedSource(
                url="twse-maintenance",
                content=b"<html><body>temporarily unavailable</body></html>",
                fetched_at="2026-04-16T01:00:00+00:00",
                last_modified=None,
                tls_verification_disabled=False,
            ),
            _FetchedSource(
                url="tpex",
                content=html_tpex,
                fetched_at="2026-04-16T01:01:00+00:00",
                last_modified=None,
                tls_verification_disabled=False,
            ),
            _FetchedSource(
                url="twse",
                content=html_twse,
                fetched_at="2026-04-16T01:02:00+00:00",
                last_modified=None,
                tls_verification_disabled=False,
            ),
            _FetchedSource(
                url="tpex",
                content=html_tpex,
                fetched_at="2026-04-16T01:03:00+00:00",
                last_modified=None,
                tls_verification_disabled=False,
            ),
        ]
    )

    def fake_get(url, allow_insecure_fallback=False):
        calls.append(url)
        return next(responses)

    monkeypatch.setattr(service, "_http_get", fake_get)
    monkeypatch.setattr(
        "app.services.official_market_universe_source_service.time.sleep",
        lambda seconds: None,
    )

    snapshot = service.fetch_tw_snapshot()

    assert snapshot.snapshot_as_of == "2026-04-16"
    assert [row["symbol"] for row in snapshot.rows] == ["1101.TW", "2330.TW", "6488.TWO"]
    assert calls == [
        "https://isin.twse.com.tw/isin/e_C_public.jsp?strMode=2",
        "https://isin.twse.com.tw/isin/e_C_public.jsp?strMode=4",
        "https://isin.twse.com.tw/isin/e_C_public.jsp?strMode=2",
        "https://isin.twse.com.tw/isin/e_C_public.jsp?strMode=4",
    ]


def test_fetch_tw_snapshot_fails_when_exchange_dates_do_not_match(monkeypatch):
    service = OfficialMarketUniverseSourceService()
    twse_html = _fixture_text("twse_stocks_fixture.html")
    tpex_html = _fixture_text("tpex_stocks_fixture.html").replace("2026/04/16", "2026/04/15")

    def fake_get(url, allow_insecure_fallback=False):
        if "strMode=2" in url:
            return _FetchedSource(
                url="twse",
                content=twse_html.encode("cp950"),
                fetched_at="2026-04-16T01:00:00+00:00",
                last_modified=None,
                tls_verification_disabled=False,
            )
        return _FetchedSource(
            url="tpex",
            content=tpex_html.encode("cp950"),
            fetched_at="2026-04-16T01:01:00+00:00",
            last_modified=None,
            tls_verification_disabled=False,
        )

    monkeypatch.setattr(service, "_http_get", fake_get)
    monkeypatch.setattr(
        "app.services.official_market_universe_source_service.time.sleep",
        lambda seconds: None,
    )

    with pytest.raises(ValueError, match="date mismatch"):
        service.fetch_tw_snapshot()


def test_fetch_tw_snapshot_does_not_retry_permanent_row_parser_errors(monkeypatch):
    service = OfficialMarketUniverseSourceService()
    twse_html = _fixture_bytes("twse_stocks_fixture.html")
    tpex_html = _fixture_bytes("tpex_stocks_fixture.html")
    calls: list[str] = []

    def fake_get(url, allow_insecure_fallback=False):
        calls.append(url)
        return _FetchedSource(
            url=url,
            content=twse_html if "strMode=2" in url else tpex_html,
            fetched_at="2026-04-16T01:00:00+00:00",
            last_modified=None,
            tls_verification_disabled=False,
        )

    monkeypatch.setattr(service, "_http_get", fake_get)
    monkeypatch.setattr(
        service,
        "parse_tw_rows",
        lambda html, *, exchange: (_ for _ in ()).throw(
            ValueError(f"permanent {exchange} schema error")
        ),
    )

    with pytest.raises(ValueError, match="permanent TWSE schema error"):
        service.fetch_tw_snapshot()

    assert calls == [
        "https://isin.twse.com.tw/isin/e_C_public.jsp?strMode=2",
        "https://isin.twse.com.tw/isin/e_C_public.jsp?strMode=4",
    ]


def test_fetch_tw_snapshot_requires_explicit_opt_in_for_insecure_tls(monkeypatch):
    service = OfficialMarketUniverseSourceService()
    html_twse = _fixture_bytes("twse_stocks_fixture.html")
    html_tpex = _fixture_bytes("tpex_stocks_fixture.html")
    calls = []

    def fake_get(url, allow_insecure_fallback=False):
        calls.append((url, allow_insecure_fallback))
        if "strMode=2" in url:
            return _FetchedSource(
                url=url,
                content=html_twse,
                fetched_at="2026-04-16T01:00:00+00:00",
                last_modified=None,
                tls_verification_disabled=False,
            )
        return _FetchedSource(
            url=url,
            content=html_tpex,
            fetched_at="2026-04-16T01:01:00+00:00",
            last_modified=None,
            tls_verification_disabled=False,
        )

    monkeypatch.setattr(service, "_http_get", fake_get)
    monkeypatch.setattr(
        "app.services.official_market_universe_source_service.settings.tw_universe_allow_insecure_fallback",
        False,
    )

    service.fetch_tw_snapshot()

    assert calls == [
        ("https://isin.twse.com.tw/isin/e_C_public.jsp?strMode=2", False),
        ("https://isin.twse.com.tw/isin/e_C_public.jsp?strMode=4", False),
    ]


def test_http_get_retries_timeouts_before_succeeding(monkeypatch):
    service = OfficialMarketUniverseSourceService(timeout_seconds=7)
    calls: list[dict[str, object]] = []
    sleeps: list[float] = []

    class _Response:
        url = "https://example.com/final"
        content = b"ok"
        headers = {"Last-Modified": "Wed, 16 Apr 2026 00:00:00 GMT"}

        def raise_for_status(self) -> None:
            return None

    responses = iter(
        [
            requests.exceptions.ReadTimeout("slow upstream"),
            _Response(),
        ]
    )

    def fake_get(url, headers, timeout, verify=True):
        calls.append(
            {
                "url": url,
                "headers": headers,
                "timeout": timeout,
                "verify": verify,
            }
        )
        value = next(responses)
        if isinstance(value, Exception):
            raise value
        return value

    monkeypatch.setattr(
        "app.services.official_market_universe_source_service.requests.get",
        fake_get,
    )
    monkeypatch.setattr(
        "app.services.official_market_universe_source_service.time.sleep",
        lambda seconds: sleeps.append(seconds),
    )

    fetched = service._http_get("https://example.com/source.csv")

    assert fetched.url == "https://example.com/final"
    assert fetched.content == b"ok"
    assert len(calls) == 2
    assert calls[0]["headers"]["User-Agent"] == service._user_agent
    assert calls[0]["timeout"] == 7
    assert calls[0]["verify"] is True
    assert calls[1]["verify"] is True
    assert sleeps == [1.0]


def test_http_get_raises_after_exhausting_timeout_retries(monkeypatch):
    service = OfficialMarketUniverseSourceService(timeout_seconds=7)
    calls: list[dict[str, object]] = []
    sleeps: list[float] = []

    def fake_get(url, headers, timeout, verify=True):
        calls.append(
            {
                "url": url,
                "headers": headers,
                "timeout": timeout,
                "verify": verify,
            }
        )
        raise requests.exceptions.ReadTimeout("still timing out")

    monkeypatch.setattr(
        "app.services.official_market_universe_source_service.requests.get",
        fake_get,
    )
    monkeypatch.setattr(
        "app.services.official_market_universe_source_service.time.sleep",
        lambda seconds: sleeps.append(seconds),
    )

    with pytest.raises(requests.exceptions.ReadTimeout, match="still timing out"):
        service._http_get("https://example.com/source.csv")

    assert len(calls) == 3
    assert sleeps == [1.0, 2.0]


def test_fetch_nse_snapshot_uses_browser_like_headers(monkeypatch):
    service = OfficialMarketUniverseSourceService()
    calls: list[dict[str, object]] = []

    def fake_get(url, *, allow_insecure_fallback=False, extra_headers=None):
        calls.append(
            {
                "url": url,
                "allow_insecure_fallback": allow_insecure_fallback,
                "extra_headers": dict(extra_headers or {}),
            }
        )
        return _FetchedSource(
            url=url,
            content="\n".join(
                [
                    "SYMBOL,NAME OF COMPANY,SERIES,DATE OF LISTING,PAID UP VALUE,MARKET LOT,ISIN NUMBER,FACE VALUE",
                    "RELIANCE,Reliance Industries Limited,EQ,29-NOV-1995,10,1,INE002A01018,10",
                ]
            ).encode("utf-8"),
            fetched_at="2026-04-22T00:00:00+00:00",
            last_modified="Tue, 21 Apr 2026 21:35:02 GMT",
            tls_verification_disabled=False,
        )

    monkeypatch.setattr(service, "_http_get", fake_get)

    snapshot = service.fetch_nse_snapshot()

    assert snapshot.snapshot_id == "nse-equity-2026-04-21"
    assert len(calls) == 1
    assert calls[0]["url"] == "https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv"
    assert calls[0]["allow_insecure_fallback"] is False
    assert calls[0]["extra_headers"]["Accept"] == "text/csv,*/*"
    assert calls[0]["extra_headers"]["Accept-Language"] == "en-US,en;q=0.9"
    assert calls[0]["extra_headers"]["Referer"] == "https://www.nseindia.com/"
    assert re.match(r"^Mozilla/5\.0", calls[0]["extra_headers"]["User-Agent"])


def test_fetch_nse_snapshot_falls_back_to_archives_after_timeout(monkeypatch):
    service = OfficialMarketUniverseSourceService()
    calls: list[dict[str, object]] = []

    def fake_get(url, *, allow_insecure_fallback=False, extra_headers=None):
        calls.append(
            {
                "url": url,
                "allow_insecure_fallback": allow_insecure_fallback,
                "extra_headers": dict(extra_headers or {}),
            }
        )
        if "nsearchives" in url:
            raise requests.exceptions.ReadTimeout("nsearchives timed out")
        return _FetchedSource(
            url=url,
            content="\n".join(
                [
                    "SYMBOL,NAME OF COMPANY,SERIES,DATE OF LISTING,PAID UP VALUE,MARKET LOT,ISIN NUMBER,FACE VALUE",
                    "TCS,Tata Consultancy Services Limited,EQ,25-AUG-2004,1,1,INE467B01029,1",
                ]
            ).encode("utf-8"),
            fetched_at="2026-04-22T00:00:00+00:00",
            last_modified="Tue, 21 Apr 2026 21:35:02 GMT",
            tls_verification_disabled=False,
        )

    monkeypatch.setattr(service, "_http_get", fake_get)

    snapshot = service.fetch_nse_snapshot()

    assert [row["symbol"] for row in snapshot.rows] == ["TCS.NS"]
    assert [call["url"] for call in calls] == [
        "https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv",
        "https://archives.nseindia.com/content/equities/EQUITY_L.csv",
    ]
    assert snapshot.source_metadata["source_urls"] == [
        "https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv",
        "https://archives.nseindia.com/content/equities/EQUITY_L.csv",
    ]


def test_refresh_official_market_universe_ingests_snapshot(monkeypatch):
    import app.tasks.universe_tasks as module
    import app.wiring.bootstrap as bootstrap

    snapshot = OfficialMarketUniverseSnapshot(
        market="HK",
        source_name="hkex_official",
        snapshot_id="hkex-listofsecurities-2026-04-16",
        snapshot_as_of="2026-04-16",
        source_metadata={"filters": {"category_equals": "Equity"}},
        rows=(
            {
                "symbol": "0001.HK",
                "name": "CKH HOLDINGS",
                "exchange": "XHKG",
                "sector": "",
                "industry": "",
                "market_cap": None,
            },
        ),
    )

    fake_lock = MagicMock()
    fake_lock.acquire.return_value = (True, False)
    monkeypatch.setattr(bootstrap, "get_data_fetch_lock", lambda: fake_lock)
    monkeypatch.setattr("app.services.runtime_preferences_service.is_market_enabled_now", lambda _market: True)
    monkeypatch.setattr(module, "_count_active_universe", lambda market: 10)
    emitted = []
    monkeypatch.setattr(module, "_emit_universe_drift", lambda market, prior: emitted.append((market, prior)))
    no_github_sync = MagicMock()
    no_github_sync.sync_weekly_reference_from_github.return_value = {"status": "missing"}
    monkeypatch.setattr(module, "get_provider_snapshot_service", lambda: no_github_sync)
    monkeypatch.setattr(
        "app.services.official_market_universe_source_service.OfficialMarketUniverseSourceService.fetch_market_snapshot",
        lambda self, market: snapshot,
    )
    monkeypatch.setattr(
        module,
        "_ingest_official_snapshot",
        lambda snap: {"total": len(snap.rows), "added": 1, "updated": 0, "rejected": 0},
    )
    started = []
    completed = []
    monkeypatch.setattr(module, "mark_market_activity_started", lambda *args, **kwargs: started.append(kwargs))
    monkeypatch.setattr(module, "mark_market_activity_completed", lambda *args, **kwargs: completed.append(kwargs))

    module.refresh_official_market_universe.request.id = "task-123"
    module.refresh_official_market_universe.request.retries = 0
    result = module.refresh_official_market_universe.run(market="HK")

    assert result["status"] == "success"
    assert result["snapshot_id"] == snapshot.snapshot_id
    assert result["total"] == 1
    assert emitted == [("HK", 10)]
    assert started[0]["stage_key"] == "universe"
    assert started[0]["lifecycle"] == "weekly_refresh"
    assert completed[0]["stage_key"] == "universe"
    fake_lock.release.assert_called_once_with("task-123", market="HK")


def test_refresh_official_market_universe_retries_when_market_lock_is_busy(monkeypatch):
    import app.tasks.universe_tasks as module
    import app.wiring.bootstrap as bootstrap

    fake_lock = MagicMock()
    fake_lock.acquire.return_value = (False, False)
    fake_lock.get_current_holder.return_value = {"task_name": "weekly_full_refresh", "task_id": "abc"}
    monkeypatch.setattr(bootstrap, "get_data_fetch_lock", lambda: fake_lock)
    monkeypatch.setattr("app.services.runtime_preferences_service.is_market_enabled_now", lambda _market: True)

    retry_calls = []

    def fake_retry(*args, **kwargs):
        retry_calls.append(kwargs)
        raise Retry("retry")

    monkeypatch.setattr(module.refresh_official_market_universe, "retry", fake_retry)
    module.refresh_official_market_universe.request.id = "task-123"
    module.refresh_official_market_universe.request.retries = 1

    with pytest.raises(Retry):
        module.refresh_official_market_universe.run(market="JP")

    assert retry_calls[0]["countdown"] == 600
    assert retry_calls[0]["max_retries"] == 12
    fake_lock.release.assert_not_called()


def test_refresh_official_market_universe_does_not_ingest_on_fetch_failure(monkeypatch):
    import app.tasks.universe_tasks as module
    import app.wiring.bootstrap as bootstrap

    fake_lock = MagicMock()
    fake_lock.acquire.return_value = (True, False)
    monkeypatch.setattr(bootstrap, "get_data_fetch_lock", lambda: fake_lock)
    monkeypatch.setattr("app.services.runtime_preferences_service.is_market_enabled_now", lambda _market: True)
    monkeypatch.setattr(module, "_count_active_universe", lambda market: 10)
    monkeypatch.setattr(module, "_emit_universe_drift", lambda market, prior: None)
    no_github_sync = MagicMock()
    no_github_sync.sync_weekly_reference_from_github.return_value = {"status": "missing"}
    monkeypatch.setattr(module, "get_provider_snapshot_service", lambda: no_github_sync)
    monkeypatch.setattr(
        "app.services.official_market_universe_source_service.OfficialMarketUniverseSourceService.fetch_market_snapshot",
        MagicMock(side_effect=RuntimeError("upstream unavailable")),
    )
    ingest_mock = MagicMock()
    monkeypatch.setattr(module, "_ingest_official_snapshot", ingest_mock)

    module.refresh_official_market_universe.request.id = "task-123"
    module.refresh_official_market_universe.request.retries = 0

    with pytest.raises(RuntimeError, match="upstream unavailable"):
        module.refresh_official_market_universe.run(market="TW")

    ingest_mock.assert_not_called()
    fake_lock.release.assert_called_once_with("task-123", market="TW")


# ---------------------------------------------------------------------------
# CA / TMX
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "instrument_type,expected_excluded",
    [
        ("Common Shares", False),
        ("Class A Subordinate Voting Shares", False),
        ("Trust Units", False),
        ("Limited Partnership Units", False),
        ("Preferred Shares", False),
        ("ETF", True),
        ("Exchange-Traded Fund", True),
        ("Closed-End Fund", True),
        ("Mutual Fund", True),
        ("Notes 6.5%", True),
        ("Convertible Debentures", True),
        ("Subscription Receipt", True),
        ("Warrants", True),
        ("Rights", True),
        # False-positive guards: substrings that include excluded tokens but
        # are NOT excluded instrument types.
        ("Footnotes Reference", False),
        ("Bondsmith Common Shares", False),
        ("Notable Common Shares", False),
    ],
)
def test_ca_instrument_exclusion_matches_whole_words_only(instrument_type, expected_excluded):
    service = OfficialMarketUniverseSourceService()

    assert service._ca_is_excluded_instrument(instrument_type.lower()) is expected_excluded


def test_parse_ca_rows_filters_excluded_instruments_and_normalizes_symbols():
    service = OfficialMarketUniverseSourceService()
    payload = json.dumps(
        {
            "results": [
                {"symbol": "RY", "name": "Royal Bank of Canada", "instrumentType": "Common Shares"},
                {"symbol": "BIP.UN", "name": "Brookfield Infra", "instrumentType": "Trust Units"},
                {"symbol": "XIU", "name": "iShares S&P/TSX 60", "instrumentType": "ETF"},
                {"symbol": "XYZ", "name": "Some Note Issuer", "instrumentType": "Notes 6.5%"},
                {"symbol": "", "name": "No symbol", "instrumentType": "Common Shares"},
                "not a dict",
            ]
        }
    ).encode("utf-8")

    rows = service.parse_ca_rows(payload, exchange="TSX")

    assert [row["symbol"] for row in rows] == ["RY", "BIP.UN"]
    assert all(row["exchange"] == "TSX" for row in rows)


def test_parse_ca_rows_handles_alternate_payload_shapes():
    service = OfficialMarketUniverseSourceService()

    list_payload = json.dumps(
        [{"ticker": "SHOP", "issuerName": "Shopify", "type": "Common Shares"}]
    ).encode("utf-8")
    rows = service.parse_ca_rows(list_payload, exchange="TSX")
    assert rows[0]["symbol"] == "SHOP"
    assert rows[0]["name"] == "Shopify"

    companies_payload = json.dumps(
        {"companies": [{"rootTicker": "NVA", "companyName": "Nova", "securityType": "Common Shares"}]}
    ).encode("utf-8")
    rows = service.parse_ca_rows(companies_payload, exchange="TSXV")
    assert rows[0]["symbol"] == "NVA"
    assert rows[0]["exchange"] == "TSXV"


def test_parse_ca_rows_rejects_invalid_payload():
    service = OfficialMarketUniverseSourceService()

    with pytest.raises(ValueError, match="Invalid TMX directory payload"):
        service.parse_ca_rows(b"not json{", exchange="TSX")

    with pytest.raises(ValueError, match="Unsupported CA exchange"):
        service.parse_ca_rows(b"[]", exchange="NYSE")


def _ca_letter_payload(symbols_by_letter: dict[str, list[dict]]) -> dict[str, _FetchedSource]:
    """Build a {url: _FetchedSource} map for the TMX letter-bucket fetcher."""
    base_tsx = "https://www.tsx.com/json/company-directory/search/tsx/"
    base_tsxv = "https://www.tsx.com/json/company-directory/search/tsxv/"
    out: dict[str, _FetchedSource] = {}
    for letter in (chr(c) for c in range(ord("A"), ord("Z") + 1)):
        for board, base in (("TSX", base_tsx), ("TSXV", base_tsxv)):
            results = symbols_by_letter.get(f"{board}:{letter}", [])
            payload = json.dumps({"results": results}).encode("utf-8")
            out[f"{base}{letter}"] = _FetchedSource(
                url=f"{base}{letter}",
                content=payload,
                fetched_at=f"2026-05-09T0{0 if letter < 'M' else 1}:00:00+00:00",
                last_modified="Fri, 09 May 2026 12:00:00 GMT",
                tls_verification_disabled=False,
            )
    return out


def test_fetch_ca_snapshot_iterates_letter_buckets_and_dedupes(monkeypatch):
    from app.config import settings as app_settings

    monkeypatch.setattr(
        app_settings,
        "ca_universe_source_tsx_url",
        "https://www.tsx.com/json/company-directory/search/tsx/{initial}",
    )
    monkeypatch.setattr(
        app_settings,
        "ca_universe_source_tsxv_url",
        "https://www.tsx.com/json/company-directory/search/tsxv/{initial}",
    )

    fixtures = _ca_letter_payload(
        {
            "TSX:R": [
                {"symbol": "RY", "name": "Royal Bank", "instrumentType": "Common Shares"},
                {"symbol": "RCI.B", "name": "Rogers Class B", "instrumentType": "Class B Shares"},
                # Duplicate within the same bucket (different fields) — first wins.
                {"symbol": "RY", "name": "Royal Bank duplicate", "instrumentType": "Common Shares"},
            ],
            "TSX:S": [
                {"symbol": "SHOP", "name": "Shopify", "instrumentType": "Common Shares"},
                # ETF — should be filtered out by parse_ca_rows.
                {"symbol": "XIU", "name": "iShares S&P/TSX 60", "instrumentType": "ETF"},
            ],
            "TSXV:N": [
                {"symbol": "NVA", "name": "Nova Mining", "instrumentType": "Common Shares"},
            ],
        }
    )

    service = OfficialMarketUniverseSourceService()
    monkeypatch.setattr(
        service,
        "_http_get",
        lambda url, allow_insecure_fallback=False: fixtures[url],
    )

    snapshot = service.fetch_ca_snapshot()

    symbols = [row["symbol"] for row in snapshot.rows]
    assert symbols == ["RCI.B", "RY", "SHOP", "NVA"]
    assert snapshot.source_metadata["row_counts"] == {"tsx": 3, "tsxv": 1}
    assert snapshot.source_metadata["fetch_mode"] == {"tsx": "letter_buckets", "tsxv": "letter_buckets"}
    assert snapshot.source_metadata["fetch_attempts"]["tsx"] == [
        chr(c) for c in range(ord("A"), ord("Z") + 1)
    ]
    assert snapshot.source_metadata["fetch_errors"]["tsx"] == {}


def test_fetch_ca_snapshot_tolerates_per_letter_failures(monkeypatch):
    from app.config import settings as app_settings

    monkeypatch.setattr(
        app_settings,
        "ca_universe_source_tsx_url",
        "https://www.tsx.com/json/company-directory/search/tsx/{initial}",
    )
    monkeypatch.setattr(
        app_settings,
        "ca_universe_source_tsxv_url",
        "https://www.tsx.com/json/company-directory/search/tsxv/{initial}",
    )

    fixtures = _ca_letter_payload(
        {
            "TSX:R": [
                {"symbol": "RY", "name": "Royal Bank", "instrumentType": "Common Shares"},
            ],
            "TSXV:N": [
                {"symbol": "NVA", "name": "Nova Mining", "instrumentType": "Common Shares"},
            ],
        }
    )

    failing_letter_url = "https://www.tsx.com/json/company-directory/search/tsx/Q"

    def fake_http_get(url, allow_insecure_fallback=False):
        if url == failing_letter_url:
            raise requests.exceptions.ConnectionError("synthetic failure")
        return fixtures[url]

    service = OfficialMarketUniverseSourceService()
    monkeypatch.setattr(service, "_http_get", fake_http_get)

    snapshot = service.fetch_ca_snapshot()

    assert "Q" in snapshot.source_metadata["fetch_errors"]["tsx"]
    assert "RY" in [row["symbol"] for row in snapshot.rows]
    assert "NVA" in [row["symbol"] for row in snapshot.rows]


def test_fetch_ca_snapshot_raises_when_no_rows_returned_anywhere(monkeypatch):
    from app.config import settings as app_settings

    monkeypatch.setattr(
        app_settings,
        "ca_universe_source_tsx_url",
        "https://www.tsx.com/json/company-directory/search/tsx/{initial}",
    )
    monkeypatch.setattr(
        app_settings,
        "ca_universe_source_tsxv_url",
        "https://www.tsx.com/json/company-directory/search/tsxv/{initial}",
    )

    empty_payload = json.dumps({"results": []}).encode("utf-8")

    def fake_http_get(url, allow_insecure_fallback=False):
        return _FetchedSource(
            url=url,
            content=empty_payload,
            fetched_at="2026-05-09T00:00:00+00:00",
            last_modified=None,
            tls_verification_disabled=False,
        )

    service = OfficialMarketUniverseSourceService()
    monkeypatch.setattr(service, "_http_get", fake_http_get)

    with pytest.raises(ValueError, match="no equity rows for TSX, TSXV"):
        service.fetch_ca_snapshot()


def test_fetch_ca_snapshot_raises_when_one_board_returns_no_rows(monkeypatch):
    """A full TSX or TSXV outage must surface as a hard error rather than
    publishing a half-empty CA snapshot."""
    from app.config import settings as app_settings

    monkeypatch.setattr(
        app_settings,
        "ca_universe_source_tsx_url",
        "https://www.tsx.com/json/company-directory/search/tsx/{initial}",
    )
    monkeypatch.setattr(
        app_settings,
        "ca_universe_source_tsxv_url",
        "https://www.tsx.com/json/company-directory/search/tsxv/{initial}",
    )

    fixtures = _ca_letter_payload(
        {
            # TSX has rows on letter R, TSXV has rows on no letter.
            "TSX:R": [
                {"symbol": "RY", "name": "Royal Bank", "instrumentType": "Common Shares"},
            ],
        }
    )

    service = OfficialMarketUniverseSourceService()
    monkeypatch.setattr(
        service,
        "_http_get",
        lambda url, allow_insecure_fallback=False: fixtures[url],
    )

    with pytest.raises(ValueError, match="no equity rows for TSXV"):
        service.fetch_ca_snapshot()


def test_fetch_ca_snapshot_uses_single_url_when_template_lacks_placeholder(monkeypatch):
    from app.config import settings as app_settings

    monkeypatch.setattr(
        app_settings,
        "ca_universe_source_tsx_url",
        "https://example.invalid/tsx-mirror.json",
    )
    monkeypatch.setattr(
        app_settings,
        "ca_universe_source_tsxv_url",
        "https://example.invalid/tsxv-mirror.json",
    )

    payloads = {
        "https://example.invalid/tsx-mirror.json": _FetchedSource(
            url="tsx",
            content=json.dumps(
                {"results": [{"symbol": "RY", "name": "Royal Bank", "instrumentType": "Common Shares"}]}
            ).encode("utf-8"),
            fetched_at="2026-05-09T00:00:00+00:00",
            last_modified="Fri, 09 May 2026 00:00:00 GMT",
            tls_verification_disabled=False,
        ),
        "https://example.invalid/tsxv-mirror.json": _FetchedSource(
            url="tsxv",
            content=json.dumps(
                {"results": [{"symbol": "NVA", "name": "Nova", "instrumentType": "Common Shares"}]}
            ).encode("utf-8"),
            fetched_at="2026-05-09T00:00:00+00:00",
            last_modified="Fri, 09 May 2026 00:00:00 GMT",
            tls_verification_disabled=False,
        ),
    }

    service = OfficialMarketUniverseSourceService()
    monkeypatch.setattr(
        service,
        "_http_get",
        lambda url, allow_insecure_fallback=False: payloads[url],
    )

    snapshot = service.fetch_ca_snapshot()

    assert snapshot.source_metadata["fetch_mode"] == {
        "tsx": "single_url",
        "tsxv": "single_url",
    }
    assert snapshot.source_metadata["fetch_attempts"] == {
        "tsx": ["single"],
        "tsxv": ["single"],
    }
    assert {row["symbol"] for row in snapshot.rows} == {"RY", "NVA"}


# ---------------------------------------------------------------------------
# DE (Deutsche Boerse / Xetra) snapshot tests
# ---------------------------------------------------------------------------


_DE_CSV_URL = (
    "https://www.cashmarket.deutsche-boerse.com/resource/blob/1528/"
    "c06ff55cb683eed417e40d1cd4bad215/data/t7-xetr-allTradableInstruments.csv"
)


def _xetra_csv_content(rows: list[dict[str, str]]) -> bytes:
    """Build a synthetic Xetra all-tradable-instruments CSV.

    Mirrors the real file shape: two metadata header rows, then the column
    header on line 3, then data rows. Only the columns the parser reads are
    populated; everything else is left empty (the real file has 154 columns
    but the parser only depends on Product/Instrument Status, Instrument,
    ISIN, WKN, Mnemonic, MIC Code, Instrument Type).
    """
    columns = [
        "Product Status",
        "Instrument Status",
        "Instrument",
        "ISIN",
        "Product ID",
        "Instrument ID",
        "WKN",
        "Mnemonic",
        "MIC Code",
        "CCP eligible Code",
        "Trading Model Type",
        "Product Assignment Group",
        "Product Assignment Group Description",
        "Designated Sponsor Member ID",
        "Designated Sponsor",
        "Price Range Value",
        "Price Range Percentage",
        "Minimum Quote Size",
        "Instrument Type",
    ]
    lines = ["Market:;XETR", "Date Last Update:;11.05.2026", ";".join(columns)]
    for row in rows:
        cells = [row.get(col, "") for col in columns]
        lines.append(";".join(cells))
    return ("\n".join(lines) + "\n").encode("utf-8")


def _xetra_row(**overrides) -> dict[str, str]:
    """Build a single Common Stock row with sensible defaults."""
    base = {
        "Product Status": "Active",
        "Instrument Status": "Active",
        "Instrument": "Test Co",
        "ISIN": "DE0001234567",
        "WKN": "000123456",
        "Mnemonic": "TEST",
        "MIC Code": "XETR",
        "Instrument Type": "CS",
    }
    base.update({k: str(v) for k, v in overrides.items()})
    return base


def _write_de_baseline_csv(tmp_path, symbols: list[str] | None = None) -> str:
    """Write a fallback CSV requiring the given symbols.

    Pass an empty list to make the CSV-superset safety check vacuous (header
    only) — use this when the test exercises live parsing in isolation.
    """
    csv_path = tmp_path / "de_baseline.csv"
    rows = symbols or []
    lines = ["symbol,name,exchange,index,isin"]
    for sym in rows:
        lines.append(f"{sym},Co for {sym},XETR,DAX,DE000{sym.replace('.DE','').ljust(8,'0')}")
    csv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return str(csv_path)


def _fetched_xetra(content: bytes) -> _FetchedSource:
    return _FetchedSource(
        url=_DE_CSV_URL,
        content=content,
        fetched_at="2026-05-11T05:00:00+00:00",
        last_modified="Sun, 11 May 2026 05:00:00 GMT",
        tls_verification_disabled=False,
    )


def test_fetch_de_snapshot_filters_xetra_common_stock(monkeypatch, tmp_path):
    """The live path filters the Xetra CSV down to active Common Stock and
    publishes one snapshot row per surviving instrument."""
    from app.config import settings as app_settings

    monkeypatch.setattr(app_settings, "de_universe_source_url", _DE_CSV_URL)
    monkeypatch.setattr(
        app_settings, "de_universe_fallback_csv_path",
        _write_de_baseline_csv(tmp_path),
    )
    monkeypatch.setattr(app_settings, "de_live_min_universe_size", 0)

    csv_bytes = _xetra_csv_content([
        _xetra_row(Mnemonic="SAP", ISIN="DE0007164600", WKN="000716460", Instrument="SAP SE"),
        _xetra_row(Mnemonic="ALV", ISIN="DE0008404005", WKN="000840400", Instrument="ALLIANZ"),
        # Instrument inactive — dropped
        _xetra_row(
            Mnemonic="DELIST", ISIN="DE000DELIST0", **{"Instrument Status": "Inactive"}
        ),
        # Product status not yet tradable (``Published``) — dropped even
        # though the instrument record is Active. Codex P2 on PR #169.
        _xetra_row(
            Mnemonic="PUB1", ISIN="DE000PUB10000", **{"Product Status": "Published"},
        ),
        # ETF — dropped
        _xetra_row(
            Mnemonic="ETF1", ISIN="DE000ETF00001", **{"Instrument Type": "ETF"},
        ),
        # ETN — dropped
        _xetra_row(
            Mnemonic="ETN1", ISIN="DE000ETN00001", **{"Instrument Type": "ETN"},
        ),
        # Mnemonic too long — dropped (would not pass the DE adapter regex)
        _xetra_row(Mnemonic="TOOLONGTICKER", ISIN="DE000TOOLONG0"),
    ])

    service = OfficialMarketUniverseSourceService()
    monkeypatch.setattr(service, "_http_get", lambda url, allow_insecure_fallback=False, extra_headers=None: _fetched_xetra(csv_bytes))

    snapshot = service.fetch_de_snapshot()

    assert snapshot.market == "DE"
    assert snapshot.source_name == "dbg_official"
    assert snapshot.source_metadata["fetch_mode"] == "live_http"
    assert snapshot.snapshot_id.startswith("xetra-allinstruments-")
    symbols = [row["symbol"] for row in snapshot.rows]
    assert symbols == ["ALV.DE", "SAP.DE"]
    # Both surviving rows are tagged XETR
    assert all(row["exchange"] == "XETR" for row in snapshot.rows)
    assert snapshot.source_metadata["row_counts"] == {"xetra": 2, "frankfurt": 0, "total": 2}

    # Lock in the live-path row schema so downstream consumers can rely on
    # isin/wkn being present. CodeRabbit nitpick on PR #169.
    rows_by_symbol = {row["symbol"]: row for row in snapshot.rows}
    assert rows_by_symbol["SAP.DE"]["isin"] == "DE0007164600"
    assert rows_by_symbol["SAP.DE"]["wkn"] == "716460"  # leading zeros stripped
    assert rows_by_symbol["ALV.DE"]["isin"] == "DE0008404005"
    assert rows_by_symbol["ALV.DE"]["wkn"] == "840400"


def test_fetch_de_snapshot_falls_back_on_http_error(monkeypatch, tmp_path):
    """RequestException from the live fetch routes to CSV fallback."""
    from app.config import settings as app_settings

    fallback_csv = tmp_path / "de_fallback.csv"
    fallback_csv.write_text(
        "symbol,name,exchange,index\n"
        "SAP.DE,SAP SE,XETR,DAX\n"
        "ALV.DE,Allianz SE,XETR,DAX\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(app_settings, "de_universe_source_url", _DE_CSV_URL)
    monkeypatch.setattr(app_settings, "de_universe_fallback_csv_path", str(fallback_csv))

    def fake_http_get(url, allow_insecure_fallback=False, extra_headers=None):
        raise requests.exceptions.ConnectionError("synthetic blob 404 / DNS outage")

    service = OfficialMarketUniverseSourceService()
    monkeypatch.setattr(service, "_http_get", fake_http_get)

    snapshot = service.fetch_de_snapshot()

    assert snapshot.source_metadata["fetch_mode"] == "csv_fallback"
    assert snapshot.source_name == "de_manual_csv"
    assert "synthetic blob 404" in snapshot.source_metadata["fetch_errors"]["live_http"]
    assert {row["symbol"] for row in snapshot.rows} == {"SAP.DE", "ALV.DE"}
    assert snapshot.snapshot_id.startswith("de-csv-fallback-")


def test_fetch_de_snapshot_publishes_live_when_baseline_symbol_missing(monkeypatch, tmp_path):
    """A healthy live Xetra universe should not collapse to the tiny curated
    fallback CSV just because one seed symbol is no longer present."""
    from app.config import settings as app_settings

    monkeypatch.setattr(app_settings, "de_universe_source_url", _DE_CSV_URL)
    # Baseline requires SAP.DE *and* ALV.DE — live CSV only contains SAP.
    monkeypatch.setattr(
        app_settings, "de_universe_fallback_csv_path",
        _write_de_baseline_csv(tmp_path, ["SAP.DE", "ALV.DE"]),
    )
    monkeypatch.setattr(app_settings, "de_live_min_universe_size", 1)

    csv_bytes = _xetra_csv_content([
        _xetra_row(Mnemonic="SAP", ISIN="DE0007164600", WKN="000716460", Instrument="SAP SE"),
    ])
    service = OfficialMarketUniverseSourceService()
    monkeypatch.setattr(service, "_http_get", lambda url, allow_insecure_fallback=False, extra_headers=None: _fetched_xetra(csv_bytes))

    snapshot = service.fetch_de_snapshot()

    assert snapshot.source_name == "dbg_official"
    assert snapshot.source_metadata["fetch_mode"] == "live_http"
    assert snapshot.source_metadata["baseline_missing_symbols"] == ["ALV.DE"]
    assert snapshot.source_metadata["baseline_missing_count"] == 1
    assert snapshot.source_metadata["baseline_status"] == "missing_symbols"
    assert {row["symbol"] for row in snapshot.rows} == {"SAP.DE"}


def test_fetch_de_snapshot_falls_back_when_universe_too_small(monkeypatch, tmp_path):
    """A live universe below the configured minimum size triggers fallback —
    catches the blob-URL-rotated case where the response is technically valid
    but covers a tiny subset of Xetra."""
    from app.config import settings as app_settings

    monkeypatch.setattr(app_settings, "de_universe_source_url", _DE_CSV_URL)
    monkeypatch.setattr(
        app_settings, "de_universe_fallback_csv_path",
        _write_de_baseline_csv(tmp_path),  # empty header-only baseline
    )
    monkeypatch.setattr(app_settings, "de_live_min_universe_size", 5)

    # Two rows survives the filter, which is below the configured floor of 5.
    csv_bytes = _xetra_csv_content([
        _xetra_row(Mnemonic="SAP", ISIN="DE0007164600", Instrument="SAP SE"),
        _xetra_row(Mnemonic="ALV", ISIN="DE0008404005", Instrument="Allianz"),
    ])
    service = OfficialMarketUniverseSourceService()
    monkeypatch.setattr(service, "_http_get", lambda url, allow_insecure_fallback=False, extra_headers=None: _fetched_xetra(csv_bytes))

    # No bundled fallback rows for this test — empty baseline CSV — so the
    # fetcher will raise because there's nothing to fall back to.
    with pytest.raises(ValueError, match="no fallback CSV rows"):
        service.fetch_de_snapshot()


def test_parse_de_xetra_csv_raises_on_missing_header():
    """File without the expected ``Product Status`` header column should raise."""
    service = OfficialMarketUniverseSourceService()
    bogus = b"some;completely;different;file\nfoo;bar;baz;qux\n"
    with pytest.raises(ValueError, match="Product Status"):
        service._parse_de_xetra_csv(bogus)


def test_parse_de_xetra_csv_strips_wkn_zero_padding():
    """The published CSV pads WKN to 9 chars; parser should normalize."""
    service = OfficialMarketUniverseSourceService()
    csv_bytes = _xetra_csv_content([
        _xetra_row(Mnemonic="SAP", ISIN="DE0007164600", WKN="000716460", Instrument="SAP SE"),
    ])
    rows = service._parse_de_xetra_csv(csv_bytes)
    assert len(rows) == 1
    assert rows[0]["symbol"] == "SAP.DE"
    assert rows[0]["wkn"] == "716460"


def test_fetch_de_snapshot_sends_browser_user_agent(monkeypatch, tmp_path):
    """Deutsche Boerse Cash Market 403s the default bot-style User-Agent.
    The live path must override with a browser-like UA so the GH Actions
    runner actually receives the CSV instead of falling straight back to
    the bundled seed."""
    from app.config import settings as app_settings

    monkeypatch.setattr(app_settings, "de_universe_source_url", _DE_CSV_URL)
    monkeypatch.setattr(
        app_settings, "de_universe_fallback_csv_path",
        _write_de_baseline_csv(tmp_path),
    )
    monkeypatch.setattr(app_settings, "de_live_min_universe_size", 0)

    csv_bytes = _xetra_csv_content([
        _xetra_row(Mnemonic="SAP", ISIN="DE0007164600", Instrument="SAP SE"),
    ])
    captured_headers: list[dict] = []

    def fake_http_get(url, allow_insecure_fallback=False, extra_headers=None):
        captured_headers.append(extra_headers or {})
        return _fetched_xetra(csv_bytes)

    service = OfficialMarketUniverseSourceService()
    monkeypatch.setattr(service, "_http_get", fake_http_get)

    service.fetch_de_snapshot()

    assert captured_headers, "expected the live path to invoke _http_get"
    headers = captured_headers[0]
    assert headers.get("User-Agent", "").startswith("Mozilla/5.0"), (
        f"expected Mozilla UA, got {headers.get('User-Agent')!r}"
    )
    # The accompanying headers help the request blend in with browser
    # traffic (some CDN bot-detection systems flag UA-only spoofs).
    assert "Accept" in headers
    assert "Accept-Language" in headers
    assert "Referer" in headers and "xetra.com" in headers["Referer"]


def test_parse_de_xetra_csv_tolerates_utf8_bom():
    """If Deutsche Boerse ever ships the CSV with a UTF-8 BOM, the first cell
    becomes ``"﻿Product Status"`` and the exact header match would never
    fire. Codex P2 on PR #169."""
    service = OfficialMarketUniverseSourceService()
    csv_bytes = b"\xef\xbb\xbf" + _xetra_csv_content([
        _xetra_row(Mnemonic="SAP", ISIN="DE0007164600", Instrument="SAP SE"),
    ])
    rows = service._parse_de_xetra_csv(csv_bytes)
    assert [row["symbol"] for row in rows] == ["SAP.DE"]


def test_load_de_csv_fallback_returns_empty_when_path_missing(monkeypatch, tmp_path):
    from app.config import settings as app_settings

    monkeypatch.setattr(
        app_settings,
        "de_universe_fallback_csv_path",
        str(tmp_path / "does-not-exist.csv"),
    )
    service = OfficialMarketUniverseSourceService()
    assert service._load_de_csv_fallback() == []


def test_load_de_csv_fallback_emits_isin_for_schema_parity(monkeypatch, tmp_path):
    """The fallback rows must include isin/wkn so the schema matches the
    live path; downstream consumers rely on field presence."""
    from app.config import settings as app_settings

    csv_path = tmp_path / "seed.csv"
    csv_path.write_text(
        "symbol,name,exchange,index,isin\n"
        "SAP.DE,SAP SE,XETR,DAX,DE0007164600\n"
        "ALV.DE,Allianz SE,XETR,DAX,DE0008404005\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(app_settings, "de_universe_fallback_csv_path", str(csv_path))

    rows = OfficialMarketUniverseSourceService._load_de_csv_fallback()
    rows_by_symbol = {row["symbol"]: row for row in rows}
    assert rows_by_symbol["SAP.DE"]["isin"] == "DE0007164600"
    assert rows_by_symbol["SAP.DE"]["wkn"] == ""
    # All rows carry the same 8 keys as the live path.
    expected_keys = {"symbol", "name", "exchange", "sector", "industry",
                     "market_cap", "isin", "wkn"}
    for row in rows:
        assert set(row.keys()) == expected_keys


@pytest.mark.parametrize("content", ["symbol,name,isin\n", ""], ids=["headers-only", "zero-byte"])
def test_fetch_de_snapshot_reports_an_empty_baseline_as_unavailable(monkeypatch, tmp_path, content):
    from app.config import settings as app_settings

    empty = tmp_path / "empty.csv"
    empty.write_text(content, encoding="utf-8")
    monkeypatch.setattr(app_settings, "de_universe_source_url", _DE_CSV_URL)
    monkeypatch.setattr(app_settings, "de_universe_fallback_csv_path", str(empty))
    monkeypatch.setattr(app_settings, "de_live_min_universe_size", 0)

    csv_bytes = _xetra_csv_content([
        _xetra_row(Mnemonic="SAP", ISIN="DE0007164600", Instrument="SAP SE"),
    ])
    service = OfficialMarketUniverseSourceService()
    monkeypatch.setattr(
        service, "_http_get",
        lambda url, allow_insecure_fallback=False, extra_headers=None: _fetched_xetra(csv_bytes),
    )

    snapshot = service.fetch_de_snapshot()

    assert snapshot.source_metadata["baseline_status"] == "baseline_unavailable"


def test_fetch_de_snapshot_warns_when_baseline_csv_missing(monkeypatch, tmp_path, caplog):
    """When the baseline CSV file is absent from disk the superset safety
    check is trivially vacuous — emit a loud warning so the gap is observable."""
    from app.config import settings as app_settings

    monkeypatch.setattr(app_settings, "de_universe_source_url", _DE_CSV_URL)
    monkeypatch.setattr(
        app_settings,
        "de_universe_fallback_csv_path",
        str(tmp_path / "totally-missing.csv"),
    )
    monkeypatch.setattr(app_settings, "de_live_min_universe_size", 0)

    csv_bytes = _xetra_csv_content([
        _xetra_row(Mnemonic="SAP", ISIN="DE0007164600", Instrument="SAP SE"),
    ])
    service = OfficialMarketUniverseSourceService()
    monkeypatch.setattr(
        service, "_http_get",
        lambda url, allow_insecure_fallback=False, extra_headers=None: _fetched_xetra(csv_bytes),
    )

    with caplog.at_level("WARNING"):
        snapshot = service.fetch_de_snapshot()

    assert snapshot.source_metadata["fetch_mode"] == "live_http"
    assert snapshot.source_metadata["baseline_status"] == "baseline_unavailable"
    assert any(
        "baseline CSV at" in record.message and "missing on disk" in record.message
        for record in caplog.records
    ), f"Expected missing-baseline warning, got: {[r.message for r in caplog.records]}"


# ---------------------------------------------------------------------------
# Singapore (SG) coverage
# ---------------------------------------------------------------------------

_SG_API_URL = "https://api.sgx.com/securities/v1.1?excludetypes=bonds"


def _fetched_sg(content: bytes, *, last_modified: str | None = None) -> _FetchedSource:
    return _FetchedSource(
        url=_SG_API_URL,
        content=content,
        fetched_at="2026-05-15T00:00:00+00:00",
        last_modified=last_modified,
        tls_verification_disabled=False,
    )


def test_fetch_sg_snapshot_parses_sgx_api_json(monkeypatch):
    """Live SGX API JSON yields canonical .SI rows from Mainboard and Catalist."""
    from app.config import settings as app_settings

    monkeypatch.setattr(app_settings, "sg_universe_source_url", _SG_API_URL)
    monkeypatch.setattr(app_settings, "sg_live_min_universe_size", 1)

    service = OfficialMarketUniverseSourceService()
    monkeypatch.setattr(
        service, "_http_get",
        lambda url, allow_insecure_fallback=False, extra_headers=None: _fetched_sg(
            _fixture_bytes("sgx_securities_fixture.json")
        ),
    )

    snapshot = service.fetch_market_snapshot("SG")

    assert snapshot.market == "SG"
    assert snapshot.source_name == "sgx_official"
    assert snapshot.source_metadata["fetch_mode"] == "live_http"
    symbols = {row["symbol"] for row in snapshot.rows}
    # Mainboard + Catalist stocks survive. Dropped: placeholder/null row,
    # REIT (A17U), Business Trust (NS8U), ETF (ES3, type=etfs),
    # warrant (VT2W, type=companywarrants), and malformed ticker.
    assert symbols == {"D05.SI", "O39.SI", "U11.SI", "C6L.SI", "5E2.SI"}
    dbs = next(row for row in snapshot.rows if row["symbol"] == "D05.SI")
    # SGX does not expose ICB classification, ISIN, or market cap in the
    # default response, so these fields are emitted empty.
    assert dbs["name"] == "DBS GROUP HOLDINGS LTD"
    assert dbs["sector"] == ""
    assert dbs["industry"] == ""
    assert dbs["market_cap"] is None
    assert dbs["isin"] == ""
    assert dbs["listing_tier"] == "MAINBOARD"
    assert snapshot.snapshot_id.startswith("sgx-securities-")


def test_fetch_sg_snapshot_falls_back_on_http_error(monkeypatch, tmp_path):
    """RequestException from the live fetch routes to the bundled CSV fallback."""
    from app.config import settings as app_settings

    fallback_csv = tmp_path / "sg_fallback.csv"
    fallback_csv.write_text(
        "symbol,name,exchange,index,isin\n"
        "D05.SI,DBS Group,XSES,STI,SG1L01001701\n"
        "O39.SI,OCBC,XSES,STI,SG1S04926220\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(app_settings, "sg_universe_source_url", _SG_API_URL)
    monkeypatch.setattr(app_settings, "sg_universe_fallback_csv_path", str(fallback_csv))

    service = OfficialMarketUniverseSourceService()
    monkeypatch.setattr(
        service, "_http_get",
        lambda url, allow_insecure_fallback=False, extra_headers=None: (_ for _ in ()).throw(
            requests.exceptions.ConnectionError("synthetic SGX outage")
        ),
    )

    snapshot = service.fetch_market_snapshot("SG")

    assert snapshot.market == "SG"
    assert snapshot.source_name == "sg_manual_csv"
    assert snapshot.source_metadata["fetch_mode"] == "csv_fallback"
    assert "synthetic SGX outage" in snapshot.source_metadata["fetch_errors"]["live_http"]
    assert {row["symbol"] for row in snapshot.rows} == {"D05.SI", "O39.SI"}
    assert snapshot.snapshot_id.startswith("sg-csv-fallback-")


def test_fetch_sg_snapshot_uses_fallback_when_url_blank(monkeypatch, tmp_path):
    """Blank ``sg_universe_source_url`` forces CSV fallback without an HTTP attempt."""
    from app.config import settings as app_settings

    fallback_csv = tmp_path / "sg_fallback.csv"
    fallback_csv.write_text(
        "symbol,name,exchange,index,isin\n"
        "D05.SI,DBS Group,XSES,STI,SG1L01001701\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(app_settings, "sg_universe_source_url", "")
    monkeypatch.setattr(app_settings, "sg_universe_fallback_csv_path", str(fallback_csv))

    service = OfficialMarketUniverseSourceService()

    def fail_if_called(*_args, **_kwargs):
        raise AssertionError("_http_get must not be called when source URL is blank")

    monkeypatch.setattr(service, "_http_get", fail_if_called)

    snapshot = service.fetch_market_snapshot("SG")

    assert snapshot.source_name == "sg_manual_csv"
    assert snapshot.source_metadata["fetch_mode"] == "csv_fallback"
    assert {row["symbol"] for row in snapshot.rows} == {"D05.SI"}


def test_fetch_sg_snapshot_falls_back_when_universe_too_small(monkeypatch, tmp_path):
    """A live universe below the configured minimum size triggers fallback."""
    from app.config import settings as app_settings

    fallback_csv = tmp_path / "sg_fallback.csv"
    fallback_csv.write_text(
        "symbol,name,exchange,index,isin\n"
        "D05.SI,DBS Group,XSES,STI,SG1L01001701\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(app_settings, "sg_universe_source_url", _SG_API_URL)
    monkeypatch.setattr(app_settings, "sg_universe_fallback_csv_path", str(fallback_csv))
    monkeypatch.setattr(app_settings, "sg_live_min_universe_size", 100)

    service = OfficialMarketUniverseSourceService()
    monkeypatch.setattr(
        service, "_http_get",
        lambda url, allow_insecure_fallback=False, extra_headers=None: _fetched_sg(
            json.dumps({"data": [
                {"nc": "D05", "N": "DBS Group"},
                {"nc": "O39", "N": "OCBC"},
            ]}).encode("utf-8")
        ),
    )

    snapshot = service.fetch_market_snapshot("SG")

    assert snapshot.source_name == "sg_manual_csv"
    assert snapshot.source_metadata["fetch_mode"] == "csv_fallback"
    assert "below 100 threshold" in snapshot.source_metadata["fetch_errors"]["live_http"]
    assert {row["symbol"] for row in snapshot.rows} == {"D05.SI"}


def test_parse_sg_api_json_handles_alternate_payload_shapes():
    """The SGX API has shipped several wrapping shapes; the parser must walk them."""
    nested = json.dumps({"data": {"prices": [{"nc": "Z74", "N": "Singtel"}]}}).encode("utf-8")
    rows = OfficialMarketUniverseSourceService._parse_sg_api_json(nested)
    assert [r["symbol"] for r in rows] == ["Z74.SI"]

    bare = json.dumps([{"nc": "F34", "N": "Wilmar"}]).encode("utf-8")
    rows_bare = OfficialMarketUniverseSourceService._parse_sg_api_json(bare)
    assert [r["symbol"] for r in rows_bare] == ["F34.SI"]


def test_parse_sg_api_json_raises_on_invalid_json():
    with pytest.raises(ValueError, match="not valid JSON"):
        OfficialMarketUniverseSourceService._parse_sg_api_json(b"not json")


def test_parse_sg_api_json_drops_reits_business_trusts_and_stapled():
    """SGX returns REITs/Business Trusts as ``type=stocks`` so the parser
    relies on the issuer name to reject them. Stapled securities are also
    excluded from supported SG coverage."""
    payload = json.dumps({
        "data": {"prices": [
            {"type": "stocks", "nc": "A17U", "n": "CAPITALAND ASCENDAS REIT", "m": "MAINBOARD"},
            {"type": "stocks", "nc": "NS8U", "n": "HUTCHISON PORT HOLDINGS TRUST", "m": "MAINBOARD"},
            {"type": "stocks", "nc": "HMN", "n": "CAPITALAND ASCOTT TRUST", "m": "MAINBOARD"},
            {"type": "stocks", "nc": "STPL", "n": "EXAMPLE STAPLED SECURITIES", "m": "MAINBOARD"},
            {"type": "stocks", "nc": "D05", "n": "DBS GROUP HOLDINGS LTD", "m": "MAINBOARD"},
        ]}
    }).encode("utf-8")

    rows = OfficialMarketUniverseSourceService._parse_sg_api_json(payload)
    assert [r["symbol"] for r in rows] == ["D05.SI"]


def test_parse_sg_api_json_drops_non_stock_instrument_types():
    """SGX returns warrants, listed certificates, ETFs, and other instrument
    classes in the same payload. Only ``type=stocks`` rows survive."""
    payload = json.dumps({
        "data": {"prices": [
            {"type": "stocks", "nc": "D05", "n": "DBS GROUP HOLDINGS LTD", "m": "MAINBOARD"},
            {"type": "companywarrants", "nc": "VT2W", "n": "17LIVE W281207", "m": "MAINBOARD"},
            {"type": "etfs", "nc": "ES3", "n": "SPDR STI ETF", "m": "MAINBOARD"},
            {"type": "listedcertificates", "nc": None, "n": None, "m": None},
            {"type": "structuredwarrants", "nc": "ABCW", "n": "Some Warrant", "m": "MAINBOARD"},
        ]}
    }).encode("utf-8")

    rows = OfficialMarketUniverseSourceService._parse_sg_api_json(payload)
    assert [r["symbol"] for r in rows] == ["D05.SI"]


def test_parse_sg_api_json_drops_non_equity_boards():
    """Only Mainboard and Catalist listings survive. Other venues (e.g.,
    GlobalQuote, structured-product boards) are excluded."""
    payload = json.dumps({
        "data": {"prices": [
            {"type": "stocks", "nc": "D05", "n": "DBS", "m": "MAINBOARD"},
            {"type": "stocks", "nc": "5E2", "n": "Seatrium", "m": "CATALIST"},
            {"type": "stocks", "nc": "XXX", "n": "Foreign Quote", "m": "GLOBALQUOTE"},
            {"type": "stocks", "nc": "YYY", "n": "No Board"},
        ]}
    }).encode("utf-8")

    rows = OfficialMarketUniverseSourceService._parse_sg_api_json(payload)
    # MAINBOARD, CATALIST, and missing board (permissive) all survive.
    assert {r["symbol"] for r in rows} == {"D05.SI", "5E2.SI", "YYY.SI"}
    by_symbol = {row["symbol"]: row for row in rows}
    assert by_symbol["D05.SI"]["listing_tier"] == "MAINBOARD"
    assert by_symbol["5E2.SI"]["listing_tier"] == "CATALIST"
    assert by_symbol["YYY.SI"]["listing_tier"] == ""


def test_sg_is_excluded_instrument_matches_trust_at_word_boundary():
    """Bare ``trust`` matches only as a whole token so ``Trustco`` and similar
    issuer names are not falsely excluded."""
    excluded = OfficialMarketUniverseSourceService._sg_is_excluded_instrument
    assert excluded("Hutchison Port Holdings Trust", "", "") is True
    assert excluded("CapitaLand Ascendas REIT", "Real Estate", "Industrial REITs") is True
    assert excluded("Example Stapled Securities", "", "Stapled Securities") is True
    assert excluded("Trustco Holdings", "Financials", "Diversified Financials") is False
    assert excluded("DBS Group Holdings Ltd", "Banks", "Banks") is False


def test_parse_sg_api_json_handles_empty_dict_payload():
    """An unrecognized response shape returns no rows rather than raising."""
    rows = OfficialMarketUniverseSourceService._parse_sg_api_json(b'{"foo": "bar"}')
    assert rows == []


# ---------------------------------------------------------------------------
# MY (Bursa Malaysia) live fetch
# ---------------------------------------------------------------------------

_MY_API_URL = (
    "https://www.bursamalaysia.com/api/v1/equities_prices"
    "?legacy=1&format=json&perPage=2000&board=MAIN-MKT,ACE-MKT&page=1"
)


def _fetched_my(
    content: bytes,
    *,
    url: str = _MY_API_URL,
    last_modified: str | None = None,
) -> _FetchedSource:
    return _FetchedSource(
        url=url,
        content=content,
        fetched_at="2026-05-25T00:00:00+00:00",
        last_modified=last_modified,
        tls_verification_disabled=False,
    )


def _my_fallback_csv_text(count: int = 1) -> str:
    rows = ["symbol,name,exchange,index,isin"]
    for idx in range(count):
        if idx == 0:
            rows.append("1155.KL,Malayan Banking,XKLS,FBMKLCI,MYL1155OO000")
        else:
            rows.append(f"{2000 + idx:04d}.KL,Issuer {idx},XKLS,,")
    return "\n".join(rows) + "\n"


def test_bundled_my_fallback_covers_full_main_and_ace_universe():
    """The committed MY fallback must stay broad enough for static builds."""

    rows = OfficialMarketUniverseSourceService._load_my_csv_fallback()

    assert len(rows) >= 300
    assert any(row["symbol"] == "1155.KL" for row in rows)
    vitrox = next(row for row in rows if row["symbol"] == "0097.KL")
    assert "VITROX" in vitrox["name"].upper()


def test_fetch_my_snapshot_parses_bursa_api_json(monkeypatch):
    """Live Bursa API JSON yields canonical .KL rows from Main + ACE markets."""
    from app.config import settings as app_settings

    monkeypatch.setattr(app_settings, "my_universe_source_url", _MY_API_URL)
    monkeypatch.setattr(app_settings, "my_live_min_universe_size", 1)

    service = OfficialMarketUniverseSourceService()
    monkeypatch.setattr(
        service,
        "_http_get",
        lambda url, allow_insecure_fallback=False, extra_headers=None: _fetched_my(
            _fixture_bytes("bursa_equities_fixture.json")
        ),
    )

    snapshot = service.fetch_market_snapshot("MY")

    assert snapshot.market == "MY"
    assert snapshot.source_name == "bursa_official"
    assert snapshot.source_metadata["fetch_mode"] == "live_http"
    symbols = {row["symbol"] for row in snapshot.rows}
    # Survives: Maybank, Public Bank, Tenaga, Inari (ACE). Dropped:
    # Pavilion REIT, business trust, MyETF, -WA warrant, invalid ticker,
    # LEAP-market row, and duplicate Maybank code.
    assert symbols == {"1155.KL", "1295.KL", "5347.KL", "0166.KL"}
    maybank = next(row for row in snapshot.rows if row["symbol"] == "1155.KL")
    assert maybank["name"] == "MALAYAN BANKING BHD"
    assert maybank["exchange"] == "XKLS"
    assert maybank["sector"] == "Financial Services"
    assert maybank["industry"] == "Banks"
    assert maybank["isin"] == "MYL1155OO000"
    assert maybank["market_cap"] is None
    assert snapshot.snapshot_id.startswith("bursa-equities-")


def test_fetch_my_snapshot_falls_back_on_http_error(monkeypatch, tmp_path):
    """RequestException from the live fetch routes to the bundled CSV fallback."""
    from app.config import settings as app_settings

    fallback_csv = tmp_path / "my_fallback.csv"
    fallback_csv.write_text(
        "symbol,name,exchange,index,isin\n"
        "1155.KL,Malayan Banking,XKLS,FBMKLCI,MYL1155OO000\n"
        "1295.KL,Public Bank,XKLS,FBMKLCI,MYL1295OO007\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(app_settings, "my_universe_source_url", _MY_API_URL)
    monkeypatch.setattr(app_settings, "my_universe_fallback_csv_path", str(fallback_csv))
    monkeypatch.setattr(app_settings, "my_live_min_universe_size", 0)

    service = OfficialMarketUniverseSourceService()
    monkeypatch.setattr(
        service,
        "_http_get",
        lambda url, allow_insecure_fallback=False, extra_headers=None: (_ for _ in ()).throw(
            requests.exceptions.ConnectionError("synthetic Bursa outage")
        ),
    )

    snapshot = service.fetch_market_snapshot("MY")

    assert snapshot.market == "MY"
    assert snapshot.source_name == "my_manual_csv"
    assert snapshot.source_metadata["fetch_mode"] == "csv_fallback"
    assert "synthetic Bursa outage" in snapshot.source_metadata["fetch_errors"]["live_http"]
    assert {row["symbol"] for row in snapshot.rows} == {"1155.KL", "1295.KL"}
    assert snapshot.snapshot_id.startswith("my-csv-fallback-")


def test_fetch_my_snapshot_uses_fallback_when_url_blank(monkeypatch, tmp_path):
    """Blank ``my_universe_source_url`` forces CSV fallback without an HTTP attempt."""
    from app.config import settings as app_settings

    fallback_csv = tmp_path / "my_fallback.csv"
    fallback_csv.write_text(_my_fallback_csv_text(), encoding="utf-8")
    monkeypatch.setattr(app_settings, "my_universe_source_url", "")
    monkeypatch.setattr(app_settings, "my_universe_fallback_csv_path", str(fallback_csv))
    monkeypatch.setattr(app_settings, "my_live_min_universe_size", 0)

    service = OfficialMarketUniverseSourceService()

    def fail_if_called(*_args, **_kwargs):
        raise AssertionError("_http_get must not be called when source URL is blank")

    monkeypatch.setattr(service, "_http_get", fail_if_called)

    snapshot = service.fetch_market_snapshot("MY")

    assert snapshot.source_name == "my_manual_csv"
    assert snapshot.source_metadata["fetch_mode"] == "csv_fallback"
    assert {row["symbol"] for row in snapshot.rows} == {"1155.KL"}


def test_fetch_my_snapshot_rejects_tiny_fallback_csv(monkeypatch, tmp_path):
    from app.config import settings as app_settings

    fallback_csv = tmp_path / "my_tiny.csv"
    fallback_csv.write_text(
        "symbol,name,exchange,index,isin\n"
        "1155.KL,Malayan Banking Berhad,XKLS,,\n"
        "1295.KL,Public Bank Berhad,XKLS,,\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(app_settings, "my_universe_source_url", "")
    monkeypatch.setattr(app_settings, "my_universe_fallback_csv_path", str(fallback_csv))
    monkeypatch.setattr(app_settings, "my_live_min_universe_size", 300)

    service = OfficialMarketUniverseSourceService()

    with pytest.raises(ValueError, match="below 300 threshold"):
        service.fetch_market_snapshot("MY")


def test_fetch_my_snapshot_falls_back_when_universe_too_small(monkeypatch, tmp_path):
    """A live universe below the configured minimum size triggers fallback."""
    from app.config import settings as app_settings

    fallback_csv = tmp_path / "my_fallback.csv"
    fallback_csv.write_text(_my_fallback_csv_text(100), encoding="utf-8")
    monkeypatch.setattr(app_settings, "my_universe_source_url", _MY_API_URL)
    monkeypatch.setattr(app_settings, "my_universe_fallback_csv_path", str(fallback_csv))
    monkeypatch.setattr(app_settings, "my_live_min_universe_size", 100)

    service = OfficialMarketUniverseSourceService()
    monkeypatch.setattr(
        service,
        "_http_get",
        lambda url, allow_insecure_fallback=False, extra_headers=None: _fetched_my(
            json.dumps(
                {
                    "data": [
                        {"code": "1155", "name": "Malayan Banking", "board": "MAIN MARKET"},
                        {"code": "1295", "name": "Public Bank", "board": "MAIN MARKET"},
                    ]
                }
            ).encode("utf-8")
        ),
    )

    snapshot = service.fetch_market_snapshot("MY")

    assert snapshot.source_name == "my_manual_csv"
    assert snapshot.source_metadata["fetch_mode"] == "csv_fallback"
    assert "below 100 threshold" in snapshot.source_metadata["fetch_errors"]["live_http"]
    assert len(snapshot.rows) == 100
    assert any(row["symbol"] == "1155.KL" for row in snapshot.rows)


def test_fetch_my_snapshot_walks_paginated_response(monkeypatch):
    """``meta.totalPages > 1`` triggers additional ``&page=N`` fetches."""
    from app.config import settings as app_settings

    base_url = (
        "https://www.bursamalaysia.com/api/v1/equities_prices"
        "?legacy=1&format=json&perPage=2&page=1"
    )
    monkeypatch.setattr(app_settings, "my_universe_source_url", base_url)
    monkeypatch.setattr(app_settings, "my_live_min_universe_size", 1)
    monkeypatch.setattr(app_settings, "my_universe_max_pages", 100)

    pages = {
        1: {
            "meta": {"totalPages": 3},
            "data": [{"code": "1155", "name": "Malayan Banking", "board": "MAIN MARKET"}],
        },
        2: {
            "meta": {"totalPages": 3},
            "data": [{"code": "1295", "name": "Public Bank", "board": "MAIN MARKET"}],
        },
        3: {
            "meta": {"totalPages": 3},
            "data": [{"code": "5347", "name": "Tenaga Nasional", "board": "ACE MARKET"}],
        },
    }
    requested_urls: list[str] = []

    def fake_http_get(url, allow_insecure_fallback=False, extra_headers=None):
        requested_urls.append(url)
        match = re.search(r"[?&]page=(\d+)", url)
        page_number = int(match.group(1)) if match else 1
        return _fetched_my(json.dumps(pages[page_number]).encode("utf-8"), url=url)

    service = OfficialMarketUniverseSourceService()
    monkeypatch.setattr(service, "_http_get", fake_http_get)

    snapshot = service.fetch_market_snapshot("MY")

    assert snapshot.source_name == "bursa_official"
    assert snapshot.source_metadata["page_count"] == 3
    assert {row["symbol"] for row in snapshot.rows} == {
        "1155.KL",
        "1295.KL",
        "5347.KL",
    }
    # Page=1 stayed the configured URL; subsequent pages bumped the param.
    assert requested_urls[0].endswith("page=1")
    assert any(url.endswith("page=2") for url in requested_urls)
    assert any(url.endswith("page=3") for url in requested_urls)


def test_fetch_my_snapshot_caps_runaway_pagination(monkeypatch):
    """A pathological ``totalPages`` value is clamped to ``my_universe_max_pages``."""
    from app.config import settings as app_settings

    monkeypatch.setattr(app_settings, "my_universe_source_url", _MY_API_URL)
    monkeypatch.setattr(app_settings, "my_live_min_universe_size", 1)
    monkeypatch.setattr(app_settings, "my_universe_max_pages", 2)

    fetch_calls = {"count": 0}

    def fake_http_get(url, allow_insecure_fallback=False, extra_headers=None):
        fetch_calls["count"] += 1
        # Pretend the server claims 10,000 pages on every response.
        payload = {
            "meta": {"totalPages": 10_000},
            "data": [
                {
                    "code": f"{1000 + fetch_calls['count']:04d}",
                    "name": f"Issuer {fetch_calls['count']}",
                    "board": "MAIN MARKET",
                }
            ],
        }
        return _fetched_my(json.dumps(payload).encode("utf-8"), url=url)

    service = OfficialMarketUniverseSourceService()
    monkeypatch.setattr(service, "_http_get", fake_http_get)

    snapshot = service.fetch_market_snapshot("MY")

    assert snapshot.source_metadata["page_count"] == 2
    assert fetch_calls["count"] == 2
    # Sanity: clamp prevented an unbounded loop.
    assert len(snapshot.rows) == 2


def test_parse_my_api_json_handles_alternate_payload_shapes():
    """The Bursa API has shipped several wrapping shapes; the parser walks them."""
    nested = json.dumps(
        {"data": {"data_list": [{"code": "1155", "name": "Maybank", "board": "MAIN MARKET"}]}}
    ).encode("utf-8")
    rows = OfficialMarketUniverseSourceService._parse_my_api_json(nested)
    assert [r["symbol"] for r in rows] == ["1155.KL"]

    bare = json.dumps([{"stock_code": "1295", "company_name": "Public Bank"}]).encode("utf-8")
    rows_bare = OfficialMarketUniverseSourceService._parse_my_api_json(bare)
    assert [r["symbol"] for r in rows_bare] == ["1295.KL"]


def test_parse_my_api_json_raises_on_invalid_json():
    with pytest.raises(ValueError, match="not valid JSON"):
        OfficialMarketUniverseSourceService._parse_my_api_json(b"not json")


def test_parse_my_api_json_drops_reits_trusts_etfs_and_warrants():
    """Bursa returns REITs, trusts, ETFs and warrants alongside common equities."""
    payload = json.dumps(
        {
            "data": [
                {"code": "5212", "name": "PAVILION REIT", "board": "MAIN MARKET", "sub_sector": "REITs"},
                {"code": "5283", "name": "ECO WORLD BUSINESS TRUST", "board": "MAIN MARKET"},
                {"code": "0820", "name": "MYETF DOW JONES U.S. TITANS 50", "board": "MAIN MARKET", "sector": "ETF"},
                {"code": "5279", "name": "PETRON MALAYSIA-WA", "board": "MAIN MARKET"},
                {"code": "1155", "name": "MALAYAN BANKING BHD", "board": "MAIN MARKET"},
            ]
        }
    ).encode("utf-8")
    rows = OfficialMarketUniverseSourceService._parse_my_api_json(payload)
    assert [r["symbol"] for r in rows] == ["1155.KL"]


def test_parse_my_api_json_drops_non_equity_boards():
    """Only Main Market and ACE Market listings survive; LEAP and others are excluded."""
    payload = json.dumps(
        {
            "data": [
                {"code": "1155", "name": "Maybank", "board": "MAIN MARKET"},
                {"code": "0166", "name": "Inari", "board": "ACE-MKT"},
                {"code": "9999", "name": "LEAP Listed", "board": "LEAP MARKET"},
                {"code": "8888", "name": "No Board"},
            ]
        }
    ).encode("utf-8")
    rows = OfficialMarketUniverseSourceService._parse_my_api_json(payload)
    # Main, ACE, and missing-board (permissive) survive; LEAP is rejected.
    assert {r["symbol"] for r in rows} == {"1155.KL", "0166.KL", "8888.KL"}


def test_my_is_excluded_instrument_matches_at_word_boundary():
    """Bare ``trust`` / ``etf`` match only as tokens so non-exotic issuers are kept."""
    excluded = OfficialMarketUniverseSourceService._my_is_excluded_instrument
    assert excluded("Pavilion REIT", "Real Estate", "REITs") is True
    assert excluded("Eco World Business Trust", "Property", "Trusts") is True
    assert excluded("MyETF Dow Jones", "ETF", "ETF") is True
    assert excluded("Petron Malaysia-WA", "", "") is True
    # ``Trustco`` is not a trust; ``ETFGroup`` is not an ETF — both must survive.
    assert excluded("Trustco Holdings", "Financials", "Diversified Financials") is False
    assert excluded("ETFGroup Holdings", "Industrials", "Diversified") is False
    assert excluded("Malayan Banking Bhd", "Financials", "Banks") is False


def test_parse_my_api_json_handles_empty_dict_payload():
    """An unrecognized response shape returns no rows rather than raising."""
    rows = OfficialMarketUniverseSourceService._parse_my_api_json(b'{"foo": "bar"}')
    assert rows == []


def test_extract_my_total_pages_reads_common_meta_shapes():
    """``totalPages`` can live in ``meta``, ``pagination``, or the root object."""
    assert OfficialMarketUniverseSourceService._extract_my_total_pages(
        {"meta": {"totalPages": 5}, "data": []}
    ) == 5
    assert OfficialMarketUniverseSourceService._extract_my_total_pages(
        {"pagination": {"total_pages": 7}, "data": []}
    ) == 7
    assert OfficialMarketUniverseSourceService._extract_my_total_pages(
        {"totalPages": 3, "data": []}
    ) == 3
    # Missing pagination metadata -> treat as single-page.
    assert OfficialMarketUniverseSourceService._extract_my_total_pages({"data": []}) == 1
    assert OfficialMarketUniverseSourceService._extract_my_total_pages([]) == 1


def test_with_query_param_replaces_existing_value_and_appends_missing():
    """``_with_query_param`` powers Bursa pagination — it must rewrite cleanly."""
    method = OfficialMarketUniverseSourceService._with_query_param
    # Replaces existing value.
    assert method(
        "https://example.com/api?page=1&perPage=20", "page", "3"
    ) == "https://example.com/api?page=3&perPage=20"
    # Appends to existing query string.
    assert method(
        "https://example.com/api?perPage=20", "page", "2"
    ) == "https://example.com/api?perPage=20&page=2"
    # Adds query string when none exists.
    assert method(
        "https://example.com/api", "page", "1"
    ) == "https://example.com/api?page=1"


# ---------------------------------------------------------------------------
# Australia (ASX) live CSV fetch
# ---------------------------------------------------------------------------

_AU_ASX_URL = "https://www.asx.com.au/asx/research/ASXListedCompanies.csv"


def _fetched_au(
    content: bytes,
    *,
    url: str = _AU_ASX_URL,
    last_modified: str | None = None,
) -> _FetchedSource:
    return _FetchedSource(
        url=url,
        content=content,
        fetched_at="2026-05-30T00:00:00+00:00",
        last_modified=last_modified,
        tls_verification_disabled=False,
    )


def _au_fallback_csv_text(
    count: int = 1,
    *,
    preamble: str = "ASX listed companies as at Sat May 30 00:00:00 AEST 2026",
) -> str:
    rows = [
        preamble,
        "",
        "Company name,ASX code,GICS industry group",
    ]
    for idx in range(count):
        if idx == 0:
            rows.append('"BHP GROUP LIMITED","BHP","Materials"')
        else:
            rows.append(f'"Issuer {idx}","A{idx:03d}","Capital Goods"')
    return "\n".join(rows) + "\n"


def test_fetch_au_snapshot_parses_asx_live_csv(monkeypatch):
    from app.config import settings as app_settings

    monkeypatch.setattr(app_settings, "au_universe_source_url", _AU_ASX_URL)
    monkeypatch.setattr(app_settings, "au_live_min_universe_size", 1)

    service = OfficialMarketUniverseSourceService()
    monkeypatch.setattr(
        service,
        "_http_get",
        lambda url, allow_insecure_fallback=False, extra_headers=None: _fetched_au(
            _fixture_bytes("asx_listed_companies_fixture.csv")
        ),
    )

    snapshot = service.fetch_market_snapshot("AU")

    assert snapshot.market == "AU"
    assert snapshot.source_name == "asx_official_public_csv"
    assert snapshot.snapshot_as_of == "2026-05-30"
    assert snapshot.source_metadata["fetch_mode"] == "live_http"
    assert snapshot.source_metadata["source_urls"] == [_AU_ASX_URL]
    assert snapshot.source_metadata["row_counts"] == {"xasx": 3, "total": 3}
    assert snapshot.source_metadata["filters"] == {
        "source": "ASX listed companies public CSV",
        "symbol_regex": r"^[A-Z0-9]{2,6}$",
        "excluded_name_regex": asx_source_module._AU_SECURITISATION_NAME_RE.pattern,
    }
    assert snapshot.snapshot_id.startswith("asx-listed-companies-")
    symbols = [row["symbol"] for row in snapshot.rows]
    assert symbols == ["14D.AX", "BHP.AX", "CBA.AX"]
    by_symbol = {row["symbol"]: row for row in snapshot.rows}
    assert by_symbol["14D.AX"]["exchange"] == "XASX"
    assert by_symbol["14D.AX"]["industry"] == "Capital Goods"


def test_fetch_au_snapshot_falls_back_on_http_error(monkeypatch, tmp_path):
    from app.config import settings as app_settings

    fallback_csv = tmp_path / "au_fallback.csv"
    fallback_csv.write_text(
        _au_fallback_csv_text(
            2,
            preamble="ASX listed companies as at Fri May 29 00:00:00 AEST 2026",
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(app_settings, "au_universe_source_url", _AU_ASX_URL)
    monkeypatch.setattr(app_settings, "au_universe_fallback_csv_path", str(fallback_csv))
    monkeypatch.setattr(app_settings, "au_live_min_universe_size", 0)

    service = OfficialMarketUniverseSourceService()
    monkeypatch.setattr(
        service,
        "_http_get",
        lambda url, allow_insecure_fallback=False, extra_headers=None: (_ for _ in ()).throw(
            requests.exceptions.ConnectionError("synthetic ASX outage")
        ),
    )

    snapshot = service.fetch_market_snapshot("AU")

    assert snapshot.source_name == "au_manual_csv"
    assert snapshot.snapshot_as_of == "2026-05-29"
    assert snapshot.source_metadata["fetch_mode"] == "csv_fallback"
    assert "synthetic ASX outage" in snapshot.source_metadata["fetch_errors"]["live_http"]
    assert snapshot.source_metadata["source_urls"] == [_AU_ASX_URL]
    assert snapshot.source_metadata["row_counts"] == {"xasx": 2, "total": 2}
    assert snapshot.source_metadata["filters"] == {
        "source": "ASX listed companies public CSV",
        "symbol_regex": r"^[A-Z0-9]{2,6}$",
        "excluded_name_regex": asx_source_module._AU_SECURITISATION_NAME_RE.pattern,
    }
    assert {row["symbol"] for row in snapshot.rows} == {"BHP.AX", "A001.AX"}
    assert snapshot.snapshot_id.startswith("au-csv-fallback-")
    assert snapshot.source_metadata["fallback_csv_path"] == str(fallback_csv)


def test_fetch_au_snapshot_uses_fallback_when_url_blank(monkeypatch, tmp_path):
    from app.config import settings as app_settings

    fallback_csv = tmp_path / "au_fallback.csv"
    fallback_csv.write_text(_au_fallback_csv_text(), encoding="utf-8")
    monkeypatch.setattr(app_settings, "au_universe_source_url", "")
    monkeypatch.setattr(app_settings, "au_universe_fallback_csv_path", str(fallback_csv))
    monkeypatch.setattr(app_settings, "au_live_min_universe_size", 0)

    service = OfficialMarketUniverseSourceService()

    def fail_if_called(*_args, **_kwargs):
        raise AssertionError("_http_get must not be called when source URL is blank")

    monkeypatch.setattr(service, "_http_get", fail_if_called)

    snapshot = service.fetch_market_snapshot("AU")

    assert snapshot.source_name == "au_manual_csv"
    assert snapshot.source_metadata["fetch_mode"] == "csv_fallback"
    assert [row["symbol"] for row in snapshot.rows] == ["BHP.AX"]


def test_fetch_au_snapshot_rejects_tiny_fallback_csv(monkeypatch, tmp_path):
    from app.config import settings as app_settings

    fallback_csv = tmp_path / "au_tiny.csv"
    fallback_csv.write_text(_au_fallback_csv_text(2), encoding="utf-8")
    monkeypatch.setattr(app_settings, "au_universe_source_url", "")
    monkeypatch.setattr(app_settings, "au_universe_fallback_csv_path", str(fallback_csv))
    monkeypatch.setattr(app_settings, "au_live_min_universe_size", 1500)

    service = OfficialMarketUniverseSourceService()

    with pytest.raises(ValueError, match="below 1500 threshold"):
        service.fetch_market_snapshot("AU")


def test_parse_au_asx_csv_raises_on_missing_header():
    with pytest.raises(ValueError, match="ASX CSV header not found"):
        ASXOfficialUniverseSource.parse_asx_csv(
            b"Company,Code,Industry\nBHP,BHP,Materials\n"
        )


def test_parse_au_asx_csv_excludes_securitisation_trusts_but_keeps_equity_trusts():
    """#481: RMBS/ABS trusts are debt Yahoo never prices."""
    rows = ASXOfficialUniverseSource.parse_asx_csv(
        b"Company name,ASX code,GICS industry group\n"
        b"BHP GROUP LIMITED,BHP,Materials\n"
        b"PUMA SERIES 2023-1 TRUST,PUT,Not Applic\n"
        b"ALLIED CREDIT ABS TRUST 2025-1P,AC2,Not Applic\n"
        b"MA MONEY RESIDENTIAL SECURITISATION TRUST 2025-1,ML2,Not Applic\n"
        b"FIRSTMAC MORTGAGE FUNDING TRUST NO.4 SERIES 4-2019,FM4,Not Applic\n"
        b"CARINDALE PROPERTY TRUST,CDP,Equity Real Estate Investment Trusts (REITs)\n"
        b"DOMINION INCOME TRUST 1,DN1,Not Applic\n"
    )

    assert [row["symbol"] for row in rows] == ["BHP.AX", "CDP.AX", "DN1.AX"]


def test_bundled_au_fallback_covers_broad_asx_universe():
    rows = ASXOfficialUniverseSource.load_csv_fallback()
    symbols = {row["symbol"] for row in rows}

    assert len(rows) >= 1500
    assert {"BHP.AX", "CBA.AX"} <= symbols


# ── JPX listing source (#521) ───────────────────────────────────────────

_JPX_PAGE = "https://www.jpx.co.jp/markets/statistics-equities/misc/01.html"
_JPX_OLD_XLS = "https://www.jpx.co.jp/markets/statistics-equities/misc/tvdivq0000001vg2-att/data_j.xls"


def _fetched(url: str, content: bytes) -> _FetchedSource:
    return _FetchedSource(
        url=url,
        content=content,
        fetched_at="2026-10-05T01:00:00+00:00",
        last_modified="Mon, 05 Oct 2026 00:00:30 GMT",
        tls_verification_disabled=False,
    )


def _jp_http(monkeypatch, service, responses):
    calls: list[str] = []

    def http_get(url, allow_insecure_fallback=False, extra_headers=None):
        calls.append(url)
        response = responses.get(url)
        if isinstance(response, Exception):
            raise response
        if response is None:
            raise requests.HTTPError(f"404 Client Error: Not Found for url: {url}")
        return response

    monkeypatch.setattr(service, "_http_get", http_get)
    return calls


def test_parse_jp_rows_reads_the_xlsx_listing():
    snapshot = OfficialMarketUniverseSourceService().parse_jp_rows(
        _fixture_bytes("jp_data_j_fixture.xlsx")
    )

    assert snapshot.snapshot_as_of == "2026-03-31"
    assert [row["symbol"] for row in snapshot.rows] == ["1301.T", "7203.T"]


def test_parse_jp_frame_reads_compact_yyyymmdd_dates():
    # The live JPX file stores 日付 as an integer such as 20260930.
    frame = pd.DataFrame([{
        "日付": 20260930,
        "コード": 7203,
        "銘柄名": "Toyota",
        "市場・商品区分": "プライム（内国株式）",
        "33業種区分": "輸送用機器",
        "17業種区分": "自動車・輸送機",
    }])

    _rows, snapshot_date = OfficialMarketUniverseSourceService()._parse_jp_frame(frame)

    assert snapshot_date == date(2026, 9, 30)


def test_fetch_jp_snapshot_follows_the_listing_page_link(monkeypatch):
    service = OfficialMarketUniverseSourceService()
    moved = "https://www.jpx.co.jp/markets/statistics-equities/misc/newfolder-att/data_j.xlsx"
    page = b'<a href="/markets/statistics-equities/misc/newfolder-att/data_j.xlsx">Excel</a>'
    monkeypatch.setattr(
        "app.services.official_market_universe_source_service.settings.jp_universe_source_url",
        _JPX_OLD_XLS,
    )
    calls = _jp_http(monkeypatch, service, {
        _JPX_PAGE: _fetched(_JPX_PAGE, page),
        moved: _fetched(moved, _fixture_bytes("jp_data_j_fixture.xlsx")),
    })

    snapshot = service.fetch_jp_snapshot()

    assert calls == [_JPX_PAGE, moved]
    assert snapshot.source_metadata["source_urls"] == [moved]
    assert snapshot.source_metadata["discovered_from"] == _JPX_PAGE
    assert [row["symbol"] for row in snapshot.rows] == ["1301.T", "7203.T"]


@pytest.mark.parametrize(
    "page_response",
    [
        _fetched(_JPX_PAGE, b"<html>no spreadsheet link</html>"),
        requests.ConnectionError("listing page unreachable"),
    ],
)
def test_fetch_jp_snapshot_falls_back_to_the_configured_url(monkeypatch, page_response):
    service = OfficialMarketUniverseSourceService()
    configured = "https://www.jpx.co.jp/markets/statistics-equities/misc/tvdivq0000001vg2-att/data_j.xlsx"
    monkeypatch.setattr(
        "app.services.official_market_universe_source_service.settings.jp_universe_source_url",
        configured,
    )
    _jp_http(monkeypatch, service, {
        _JPX_PAGE: page_response,
        configured: _fetched(configured, _fixture_bytes("jp_data_j_fixture.xls")),
    })

    snapshot = service.fetch_jp_snapshot()

    assert snapshot.source_metadata["source_urls"] == [configured]
    assert snapshot.source_metadata["discovered_from"] is None
    assert len(snapshot.rows) == 2


def test_fetch_jp_snapshot_reports_both_failures_when_the_file_moved(monkeypatch):
    service = OfficialMarketUniverseSourceService()
    monkeypatch.setattr(
        "app.services.official_market_universe_source_service.settings.jp_universe_source_url",
        _JPX_OLD_XLS,
    )
    _jp_http(monkeypatch, service, {_JPX_PAGE: _fetched(_JPX_PAGE, b"<html></html>")})

    with pytest.raises(requests.HTTPError) as exc:
        service.fetch_jp_snapshot()

    assert "404" in str(exc.value)
    assert "no working data_j spreadsheet link" in str(exc.value)


@pytest.mark.parametrize(
    "page_html",
    [
        b"<a href='/markets/x-att/data_j.xlsx'>Excel</a>",
        b'<a href = "/markets/x-att/data_j.xlsx?20261001">Excel</a>',
        # A leftover legacy link listed first must not win over the xlsx.
        b'<a href="/markets/old-att/data_j.xls">old</a> <a href="/markets/x-att/data_j.xlsx">new</a>',
    ],
)
def test_jp_listing_link_discovery_tolerates_markup_variants(monkeypatch, page_html):
    service = OfficialMarketUniverseSourceService()
    _jp_http(monkeypatch, service, {_JPX_PAGE: _fetched(_JPX_PAGE, page_html)})

    url = service._discover_jp_listing_url()

    assert url.startswith("https://www.jpx.co.jp/markets/x-att/data_j.xlsx")


def test_fetch_jp_snapshot_retries_the_configured_url_when_the_discovered_link_fails(monkeypatch):
    service = OfficialMarketUniverseSourceService()
    configured = "https://www.jpx.co.jp/markets/statistics-equities/misc/tvdivq0000001vg2-att/data_j.xlsx"
    monkeypatch.setattr(
        "app.services.official_market_universe_source_service.settings.jp_universe_source_url",
        configured,
    )
    page = b'<a href="/markets/not-yet-uploaded-att/data_j.xlsx">Excel</a>'
    calls = _jp_http(monkeypatch, service, {
        _JPX_PAGE: _fetched(_JPX_PAGE, page),
        "https://www.jpx.co.jp/markets/not-yet-uploaded-att/data_j.xlsx": requests.ConnectionError("reset"),
        configured: _fetched(configured, _fixture_bytes("jp_data_j_fixture.xlsx")),
    })

    snapshot = service.fetch_jp_snapshot()

    assert calls[-1] == configured
    assert snapshot.source_metadata["source_urls"] == [configured]


def test_parse_jp_rows_names_non_excel_content():
    with pytest.raises(ValueError, match="not an Excel workbook"):
        OfficialMarketUniverseSourceService().parse_jp_rows(b"<html>maintenance</html>")


def test_coerce_date_treats_missing_datetimes_as_missing():
    coerce = OfficialMarketUniverseSourceService._coerce_date
    assert coerce(pd.NaT) is None
    assert coerce(float("nan")) is None


def test_jp_listing_link_is_html_decoded_and_resolved_against_the_final_page_url(monkeypatch):
    service = OfficialMarketUniverseSourceService()
    redirected = "https://www.jpx.co.jp/markets/moved/listing/01.html"
    page = b'<a href="x-att/data_j.xlsx?a=1&amp;b=2">Excel</a>'
    _jp_http(monkeypatch, service, {_JPX_PAGE: _fetched(redirected, page)})

    url = service._discover_jp_listing_url()

    assert url == "https://www.jpx.co.jp/markets/moved/listing/x-att/data_j.xlsx?a=1&b=2"

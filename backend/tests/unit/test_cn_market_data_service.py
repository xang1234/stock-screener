from __future__ import annotations

from datetime import date
import signal
import time

import pandas as pd
import pytest
import requests

import app.services.cn_market_data_service as cn_market_data_module
from app.services.cn_market_data_service import (
    CnDependencyError,
    CnMarketDataService,
)


_SIGALRM_AVAILABLE = hasattr(signal, "SIGALRM") and hasattr(signal, "setitimer")


def test_cn_market_data_service_maps_akshare_spot_rows_to_listing_rows():
    frame = pd.DataFrame(
        [
            {
                "代码": "600519",
                "名称": "贵州茅台",
                "总市值": 2_500_000_000_000,
                "流通市值": 2_400_000_000_000,
                "市盈率-动态": 28.4,
                "市净率": 8.1,
                "所属行业": "酿酒行业",
            },
            {
                "代码": "000001",
                "名称": "平安银行",
                "总市值": 210_000_000_000,
                "所属行业": "银行",
            },
            {
                "代码": "920118",
                "名称": "太湖雪",
                "所属行业": "纺织服装",
            },
        ]
    )

    class FakeAkshare:
        @staticmethod
        def stock_zh_a_spot_em():
            return frame

    service = CnMarketDataService(akshare_module=FakeAkshare())

    rows = service.listing_rows(as_of=date(2026, 4, 30))

    assert [row["symbol"] for row in rows] == ["600519.SS", "000001.SZ", "920118.BJ"]
    assert rows[0]["exchange"] == "SSE"
    assert rows[0]["board"] == "SSE_MAIN"
    assert rows[0]["sector"] == "Consumer Staples"
    assert rows[0]["industry"] == "酿酒行业"
    assert rows[0]["pe_ratio"] == 28.4
    assert rows[1]["exchange"] == "SZSE"
    assert rows[1]["sector"] == "Financials"
    assert rows[2]["exchange"] == "BJSE"
    assert rows[2]["sector"] == "Consumer Discretionary"


def test_cn_market_data_service_preserves_zero_listing_numeric_fields():
    frame = pd.DataFrame(
        [
            {
                "代码": "600519",
                "名称": "贵州茅台",
                "最新价": 0,
                "总市值": 0,
                "流通市值": 0,
                "市盈率-动态": 0,
                "市净率": 0,
                "股息率": 0,
                "所属行业": "酿酒行业",
            },
        ]
    )

    class FakeAkshare:
        @staticmethod
        def stock_zh_a_spot_em():
            return frame

    service = CnMarketDataService(akshare_module=FakeAkshare())

    row = service.listing_rows(as_of=date(2026, 4, 30))[0]

    assert row["market_cap"] == 0
    assert row["float_market_cap"] == 0
    assert row["shares_outstanding"] is None
    assert row["pe_ratio"] == 0
    assert row["price_to_book"] == 0
    assert row["dividend_yield"] == 0


def test_cn_market_data_service_falls_back_to_code_name_list_when_spot_fails(monkeypatch):
    monkeypatch.setattr(cn_market_data_module.time, "sleep", lambda _delay: None)
    class FallbackAkshare:
        @staticmethod
        def stock_zh_a_spot_em():
            raise requests.exceptions.ConnectionError("eastmoney disconnected")

        @staticmethod
        def stock_info_a_code_name():
            return pd.DataFrame(
                [
                    {"code": "600519", "name": "贵州茅台"},
                    {"code": "000001", "name": "平安银行"},
                    {"code": "920118", "name": "太湖雪"},
                ]
            )

    service = CnMarketDataService(akshare_module=FallbackAkshare(), timeout_seconds=1)

    rows = service.listing_rows(as_of=date(2026, 4, 30))

    assert [row["symbol"] for row in rows] == ["600519.SS", "000001.SZ", "920118.BJ"]
    assert rows[0]["name"] == "贵州茅台"
    assert rows[0]["market_cap"] is None
    assert rows[1]["exchange"] == "SZSE"
    assert rows[2]["exchange"] == "BJSE"


def test_cn_market_data_service_falls_back_to_code_name_list_when_spot_is_empty():
    class FallbackAkshare:
        @staticmethod
        def stock_zh_a_spot_em():
            return pd.DataFrame()

        @staticmethod
        def stock_info_a_code_name():
            return pd.DataFrame([{"code": 688001, "name": "华兴源创"}])

    service = CnMarketDataService(akshare_module=FallbackAkshare(), timeout_seconds=1)

    rows = service.listing_rows(as_of=date(2026, 4, 30))

    assert rows[0]["symbol"] == "688001.SS"
    assert rows[0]["board"] == "SSE_STAR"


def test_cn_market_data_service_retries_transient_spot_disconnect(monkeypatch):
    sleeps: list[float] = []
    attempts = {"count": 0}

    class FlakyAkshare:
        @staticmethod
        def stock_zh_a_spot_em():
            attempts["count"] += 1
            if attempts["count"] == 1:
                raise requests.exceptions.ConnectionError("eastmoney disconnected")
            return pd.DataFrame([{"代码": "600519", "名称": "贵州茅台"}])

    monkeypatch.setattr(cn_market_data_module.time, "sleep", lambda delay: sleeps.append(delay))

    service = CnMarketDataService(akshare_module=FlakyAkshare(), timeout_seconds=1)

    rows = service.listing_rows(as_of=date(2026, 4, 30))

    assert attempts["count"] == 2
    assert sleeps == [5.0]
    assert rows[0]["symbol"] == "600519.SS"


def test_cn_market_data_service_does_not_retry_deterministic_spot_errors(monkeypatch):
    sleeps: list[float] = []
    attempts = {"count": 0}

    class BrokenAkshare:
        @staticmethod
        def stock_zh_a_spot_em():
            attempts["count"] += 1
            raise TypeError("unexpected listing schema")

    monkeypatch.setattr(cn_market_data_module.time, "sleep", lambda delay: sleeps.append(delay))

    service = CnMarketDataService(akshare_module=BrokenAkshare(), timeout_seconds=1)

    with pytest.raises(TypeError, match="unexpected listing schema"):
        service.listing_rows(as_of=date(2026, 4, 30))

    assert attempts["count"] == 1
    assert sleeps == []


def test_cn_market_data_service_retries_transient_code_name_disconnect(monkeypatch):
    sleeps: list[float] = []
    fallback_attempts = {"count": 0}

    class FlakyFallbackAkshare:
        @staticmethod
        def stock_zh_a_spot_em():
            raise requests.exceptions.ConnectionError("spot source disconnected")

        @staticmethod
        def stock_info_a_code_name():
            fallback_attempts["count"] += 1
            if fallback_attempts["count"] == 1:
                raise requests.exceptions.ConnectionError("code-name source disconnected")
            return pd.DataFrame([{"code": "000001", "name": "平安银行"}])

    monkeypatch.setattr(cn_market_data_module.time, "sleep", lambda delay: sleeps.append(delay))

    service = CnMarketDataService(akshare_module=FlakyFallbackAkshare(), timeout_seconds=1)

    rows = service.listing_rows(as_of=date(2026, 4, 30))

    assert fallback_attempts["count"] == 2
    assert sleeps == [5.0, 10.0, 5.0]
    assert rows[0]["symbol"] == "000001.SZ"


@pytest.mark.skipif(not _SIGALRM_AVAILABLE, reason="SIGALRM timers are unavailable on this platform")
def test_cn_market_data_service_falls_back_to_code_name_list_when_spot_times_out():
    class FallbackAkshare:
        @staticmethod
        def stock_zh_a_spot_em():
            time.sleep(5)
            return pd.DataFrame([{"代码": "600519", "名称": "贵州茅台"}])

        @staticmethod
        def stock_info_a_code_name():
            return pd.DataFrame([{"code": "000001", "name": "平安银行"}])

    service = CnMarketDataService(akshare_module=FallbackAkshare(), timeout_seconds=1)
    started_at = time.monotonic()

    rows = service.listing_rows(as_of=date(2026, 4, 30))

    assert time.monotonic() - started_at < 3
    assert rows[0]["symbol"] == "000001.SZ"
    assert rows[0]["name"] == "平安银行"


def test_cn_timeout_helper_restores_existing_signal_timer():
    if not _SIGALRM_AVAILABLE:
        pytest.skip("SIGALRM timers are unavailable on this platform")

    import app.services.cn_market_data_service as module

    previous_handler = signal.getsignal(signal.SIGALRM)
    previous_timer = signal.getitimer(signal.ITIMER_REAL)

    def temporary_handler(signum, frame):
        del signum, frame

    try:
        signal.signal(signal.SIGALRM, temporary_handler)
        signal.setitimer(signal.ITIMER_REAL, 10.0)

        result = module._call_with_timeout(
            lambda: "ok",
            timeout_seconds=1,
            operation_name="test fetch",
        )

        restored_delay, restored_interval = signal.getitimer(signal.ITIMER_REAL)
        assert result == "ok"
        assert restored_delay > 8.0
        assert restored_interval == 0.0
        assert signal.getsignal(signal.SIGALRM) is temporary_handler
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous_handler)
        if previous_timer[0] > 0 or previous_timer[1] > 0:
            signal.setitimer(signal.ITIMER_REAL, *previous_timer)


@pytest.mark.skipif(not _SIGALRM_AVAILABLE, reason="SIGALRM timers are unavailable on this platform")
def test_cn_market_data_service_times_out_listing_fetch():
    class SlowAkshare:
        @staticmethod
        def stock_zh_a_spot_em():
            time.sleep(5)
            return pd.DataFrame([{"代码": "600519", "名称": "贵州茅台"}])

    class UnavailableBaoStock:
        login_calls = 0

        class LoginResult:
            error_code = "unavailable"

        @classmethod
        def login(cls):
            cls.login_calls += 1
            return cls.LoginResult()

    service = CnMarketDataService(
        akshare_module=SlowAkshare(),
        baostock_module=UnavailableBaoStock(),
        timeout_seconds=1,
    )
    started_at = time.monotonic()

    with pytest.raises(requests.exceptions.Timeout, match="CN A-share listing fetch timed out"):
        service.listing_rows(as_of=date(2026, 4, 30))

    assert time.monotonic() - started_at < 3
    assert UnavailableBaoStock.login_calls == 1


class _FakeBaoLogin:
    def __init__(self, error_code: str = "0") -> None:
        self.error_code = error_code


class _FakeBaoQuery:
    error_code = "0"
    fields = ["code", "tradeStatus", "code_name"]

    def __init__(self, rows: list[list[str]]) -> None:
        self._remaining = list(rows)

    def next(self) -> bool:
        return bool(self._remaining)

    def get_row_data(self) -> list[str]:
        return self._remaining.pop(0)


class _FakeBaoStockListing:
    def __init__(
        self,
        rows: list[list[str]],
        *,
        login_error_code: str = "0",
        query_error_code: str = "0",
    ) -> None:
        self._rows = rows
        self._login_error_code = login_error_code
        self._query_error_code = query_error_code
        self.login_calls = 0
        self.logout_calls = 0
        self.query_calls = 0

    def login(self) -> _FakeBaoLogin:
        self.login_calls += 1
        return _FakeBaoLogin(self._login_error_code)

    def query_all_stock(self, day: str) -> _FakeBaoQuery:
        self.query_calls += 1
        query = _FakeBaoQuery(self._rows)
        query.error_code = self._query_error_code
        return query

    def logout(self) -> None:
        self.logout_calls += 1


def test_cn_market_data_service_falls_back_to_baostock_when_akshare_fails():
    class FailingAkshare:
        @staticmethod
        def stock_zh_a_spot_em():
            raise requests.exceptions.Timeout("eastmoney listing timed out")

        @staticmethod
        def stock_info_a_code_name():
            raise requests.exceptions.Timeout("code-name listing timed out")

    baostock = _FakeBaoStockListing(
        [
            ["sh.600519", "1", "贵州茅台"],
            ["sz.000001", "1", "平安银行"],
        ]
    )

    service = CnMarketDataService(
        akshare_module=FailingAkshare(),
        baostock_module=baostock,
        timeout_seconds=1,
    )

    rows = service.listing_rows(as_of=date(2026, 5, 9))

    assert [row["symbol"] for row in rows] == ["600519.SS", "000001.SZ"]
    assert all(row["market_cap"] is None for row in rows)
    assert all(row["pe_ratio"] is None for row in rows)
    assert all(row["shares_outstanding"] is None for row in rows)
    assert rows[0]["exchange"] == "SSE"
    assert rows[0]["board"] == "SSE_MAIN"
    assert rows[0]["sector"] == "Other"
    assert rows[0]["name"] == "贵州茅台"
    assert rows[1]["exchange"] == "SZSE"
    assert baostock.login_calls == 1
    assert baostock.logout_calls == 1


def test_cn_market_data_service_reraises_akshare_error_when_baostock_login_fails():
    class FailingAkshare:
        @staticmethod
        def stock_zh_a_spot_em():
            raise requests.exceptions.Timeout("eastmoney listing timed out")

    baostock = _FakeBaoStockListing(rows=[], login_error_code="10001")

    service = CnMarketDataService(
        akshare_module=FailingAkshare(),
        baostock_module=baostock,
        timeout_seconds=1,
    )

    with pytest.raises(
        requests.exceptions.Timeout, match="eastmoney listing timed out"
    ):
        service.listing_rows(as_of=date(2026, 5, 9))

    assert baostock.login_calls == 1


def test_cn_market_data_service_does_not_fall_back_to_baostock_on_deterministic_error():
    """Schema/parser bugs in AKShare must fail fast, not be masked by BaoStock."""

    class BrokenAkshare:
        @staticmethod
        def stock_zh_a_spot_em():
            raise TypeError("unexpected listing schema")

    baostock_calls = {"login": 0}

    class FakeBaoStock:
        @staticmethod
        def login():  # pragma: no cover - should not be called
            baostock_calls["login"] += 1
            raise AssertionError("BaoStock must not be queried for deterministic AKShare errors")

    service = CnMarketDataService(
        akshare_module=BrokenAkshare(),
        baostock_module=FakeBaoStock(),
        timeout_seconds=1,
    )

    with pytest.raises(TypeError, match="unexpected listing schema"):
        service.listing_rows(as_of=date(2026, 5, 9))

    assert baostock_calls["login"] == 0


def test_cn_market_data_service_raises_when_all_listing_sources_return_empty():
    """An outage that returns empty (rather than raising) must still surface as a hard failure."""

    class EmptyAkshare:
        @staticmethod
        def stock_zh_a_spot_em():
            return pd.DataFrame()

        @staticmethod
        def stock_info_a_code_name():
            return pd.DataFrame()

    baostock = _FakeBaoStockListing(rows=[])

    service = CnMarketDataService(
        akshare_module=EmptyAkshare(),
        baostock_module=baostock,
        timeout_seconds=1,
    )

    with pytest.raises(CnDependencyError, match="no rows"):
        service.listing_rows(as_of=date(2026, 5, 9))


def test_cn_market_data_service_baostock_listing_skips_suspended_and_beijing_codes(monkeypatch):
    monkeypatch.setattr(cn_market_data_module.time, "sleep", lambda _delay: None)
    class FailingAkshare:
        @staticmethod
        def stock_zh_a_spot_em():
            raise requests.exceptions.ConnectionError("eastmoney down")

        @staticmethod
        def stock_info_a_code_name():
            raise requests.exceptions.ConnectionError("code-name down")

    baostock = _FakeBaoStockListing(
        [
            ["sh.600519", "1", "贵州茅台"],
            ["sz.000002", "0", "万科A (suspended)"],
            ["bj.920118", "1", "太湖雪 (Beijing)"],
            ["sz.300750", "1", "宁德时代"],
        ]
    )

    service = CnMarketDataService(
        akshare_module=FailingAkshare(),
        baostock_module=baostock,
        timeout_seconds=1,
    )

    rows = service.listing_rows(as_of=date(2026, 5, 9))

    assert [row["symbol"] for row in rows] == ["600519.SS", "300750.SZ"]
    assert rows[1]["board"] == "SZSE_CHINEXT"


def test_cn_market_data_service_skips_baostock_ohlcv_for_beijing_codes():
    class FakeBaoStock:
        def login(self):  # pragma: no cover - should not be called
            raise AssertionError("BaoStock should not be queried for Beijing Stock Exchange codes")

    service = CnMarketDataService(akshare_module=object(), baostock_module=FakeBaoStock())

    assert service._daily_ohlcv_from_baostock("920118", start="20260401", end="20260430") == []


def test_cn_market_data_service_tries_akshare_for_beijing_codes_during_ohlcv_cooldown():
    frame = pd.DataFrame(
        [
            {"日期": "2026-04-29", "开盘": 10.0, "最高": 11.0, "最低": 9.0, "收盘": 10.5, "成交量": 1000},
        ]
    )

    class FakeAkshare:
        calls = 0

        @classmethod
        def stock_zh_a_hist(cls, **kwargs):
            cls.calls += 1
            assert kwargs["symbol"] == "920118"
            return frame

    class FakeBaoStock:
        def login(self):  # pragma: no cover - should not be called
            raise AssertionError("BaoStock should not be queried for Beijing Stock Exchange codes")

    service = CnMarketDataService(akshare_module=FakeAkshare(), baostock_module=FakeBaoStock())
    service._akshare_ohlcv_disabled_until = time.monotonic() + 300

    rows = service.daily_ohlcv("920118", start="20260401", end="20260430")

    assert FakeAkshare.calls == 1
    assert rows[0].date == "2026-04-29"
    assert rows[0].close == 10.5


def test_cn_market_data_service_maps_akshare_ohlcv_to_yfinance_shape():
    frame = pd.DataFrame(
        [
            {"日期": "2026-04-28", "开盘": 0.0, "最高": 0.0, "最低": 0.0, "收盘": 0.0, "成交量": 0, "成交额": 0},
            {"日期": "2026-04-29", "开盘": 104.0, "最高": 106.0, "最低": 103.0, "收盘": 105.0, "成交量": 234567},
        ]
    )
    calls = []

    class FakeAkshare:
        @staticmethod
        def stock_zh_a_hist(**kwargs):
            calls.append(kwargs)
            return frame

    service = CnMarketDataService(akshare_module=FakeAkshare())

    result = service.daily_ohlcv_dataframe("600519", period="1mo", end=date(2026, 4, 30))

    assert calls[0]["symbol"] == "600519"
    assert calls[0]["period"] == "daily"
    assert result is not None
    assert list(result.columns) == ["Open", "High", "Low", "Close", "Adj Close", "Volume"]
    assert result.index[0].date().isoformat() == "2026-04-28"
    assert result.iloc[0]["Open"] == 0
    assert result.iloc[0]["Volume"] == 0
    assert result.iloc[-1]["Close"] == 105.0


def test_cn_market_data_service_skips_a_share_fetch_for_conflicting_sse_index_suffix():
    class FakeAkshare:
        @staticmethod
        def stock_zh_a_hist(**kwargs):  # pragma: no cover - should not be called
            raise AssertionError(f"CN index symbols must not hit A-share OHLCV: {kwargs}")

    class FakeBaoStock:
        def login(self):  # pragma: no cover - should not be called
            raise AssertionError("BaoStock should not be queried for suffix-conflicting CN index symbols")

    service = CnMarketDataService(akshare_module=FakeAkshare(), baostock_module=FakeBaoStock())

    result = service.daily_ohlcv_dataframe("000001.SS", period="1mo", end=date(2026, 4, 30))

    assert result is None


def test_cn_market_data_service_fetches_suffix_conflicting_index_from_index_feed():
    frame = pd.DataFrame(
        [
            {"date": "2026-03-01", "open": 90.0, "high": 91.0, "low": 89.0, "close": 90.5, "volume": 100},
            {"date": "2026-04-29", "open": 104.0, "high": 106.0, "low": 103.0, "close": 105.0, "volume": 234567},
        ]
    )
    calls = []

    class FakeAkshare:
        @staticmethod
        def stock_zh_index_daily(**kwargs):
            calls.append(kwargs)
            return frame

        @staticmethod
        def stock_zh_a_hist(**kwargs):  # pragma: no cover - should not be called
            raise AssertionError(f"CN index benchmark must use index feed, not A-share OHLCV: {kwargs}")

    service = CnMarketDataService(akshare_module=FakeAkshare())

    result = service.index_ohlcv_dataframe("000001.SS", period="1mo", end=date(2026, 4, 30))

    assert calls == [{"symbol": "sh000001"}]
    assert result is not None
    assert result.index.date.tolist() == [date(2026, 4, 29)]
    assert result.iloc[-1]["Close"] == 105.0


_PRIMARY_BAR_0429 = {"date": "2026-04-29", "open": 104.0, "high": 106.0, "low": 103.0, "close": 105.0, "volume": 234567}


@pytest.mark.parametrize(
    ("symbol", "primary", "required_as_of_date", "expected_calls"),
    [
        pytest.param(
            "000001.SS",
            [_PRIMARY_BAR_0429],
            date(2026, 4, 30),
            [("daily", {"symbol": "sh000001"}), ("daily_em", {"symbol": "sh000001"})],
            id="primary_index_feed_is_stale",
        ),
        pytest.param(
            "000001.SS",
            [
                _PRIMARY_BAR_0429,
                {"date": "2026-04-30", "open": None, "high": None, "low": None, "close": None, "volume": 0},
            ],
            date(2026, 4, 30),
            [("daily", {"symbol": "sh000001"}), ("daily_em", {"symbol": "sh000001"})],
            id="required_primary_bar_is_non_finite",
        ),
        pytest.param(
            "000001.SS",
            RuntimeError("primary index feed unavailable"),
            None,
            [("daily", {"symbol": "sh000001"}), ("daily_em", {"symbol": "sh000001"})],
            id="primary_index_feed_fails",
        ),
        pytest.param(
            "000300.SS",
            [_PRIMARY_BAR_0429],
            date(2026, 4, 30),
            [("daily", {"symbol": "sh000300"}), ("daily_em", {"symbol": "csi000300"})],
            id="csi300_uses_csi_symbol",
        ),
    ],
)
def test_cn_market_data_service_falls_back_to_em_index_feed(symbol, primary, required_as_of_date, expected_calls):
    em_frame = pd.DataFrame(
        [
            {"date": "2026-04-30", "open": 105.0, "high": 107.0, "low": 104.0, "close": 106.0, "volume": 345678},
        ]
    )
    calls = []

    class FakeAkshare:
        @staticmethod
        def stock_zh_index_daily(**kwargs):
            calls.append(("daily", kwargs))
            if isinstance(primary, Exception):
                raise primary
            return pd.DataFrame(primary)

        @staticmethod
        def stock_zh_index_daily_em(**kwargs):
            calls.append(("daily_em", kwargs))
            return em_frame

        @staticmethod
        def stock_zh_a_hist(**kwargs):  # pragma: no cover - should not be called
            raise AssertionError(f"CN index benchmark must use index feed, not A-share OHLCV: {kwargs}")

    service = CnMarketDataService(akshare_module=FakeAkshare())

    result = service.index_ohlcv_dataframe(
        symbol,
        period="1mo",
        end=date(2026, 4, 30),
        required_as_of_date=required_as_of_date,
    )

    assert calls == expected_calls
    assert result is not None
    assert result.index.date.tolist() == [date(2026, 4, 30)]
    assert result.iloc[-1]["Close"] == 106.0


def test_cn_market_data_service_wraps_akshare_ohlcv_fetch_in_timeout_helper(monkeypatch):
    frame = pd.DataFrame(
        [
            {
                "日期": "2026-04-29",
                "开盘": 104.0,
                "最高": 106.0,
                "最低": 103.0,
                "收盘": 105.0,
                "成交量": 234567,
            },
        ]
    )
    helper_calls = []

    class FakeAkshare:
        @staticmethod
        def stock_zh_a_hist(**kwargs):  # pragma: no cover - should be called only by helper
            raise AssertionError("AKShare OHLCV must be invoked via timeout helper")

    def fake_call_with_timeout(fetcher, *, timeout_seconds: int, operation_name: str):
        del fetcher
        helper_calls.append((timeout_seconds, operation_name))
        return frame

    monkeypatch.setattr(cn_market_data_module, "_call_with_timeout", fake_call_with_timeout)
    service = CnMarketDataService(akshare_module=FakeAkshare(), timeout_seconds=7)

    result = service.daily_ohlcv_dataframe("600519", period="1mo", end=date(2026, 4, 30))

    assert helper_calls == [(7, "CN OHLCV fetch for 600519")]
    assert result is not None
    assert result.iloc[-1]["Close"] == 105.0


def test_cn_market_data_service_skips_akshare_after_repeated_ohlcv_transport_failures():
    class FakeAkshare:
        calls = 0

        @classmethod
        def stock_zh_a_hist(cls, **kwargs):
            cls.calls += 1
            raise ConnectionError("remote disconnected")

    class FakeLogin:
        error_code = "0"

    class FakeQuery:
        error_code = "0"
        fields = ["date", "open", "high", "low", "close", "volume", "amount"]

        def __init__(self):
            self._remaining = [
                ["2026-04-29", "10", "11", "9", "10.5", "1000", "10500"],
            ]

        def next(self):
            return bool(self._remaining)

        def get_row_data(self):
            return self._remaining.pop(0)

    class FakeBaoStock:
        queries = 0

        @staticmethod
        def login():
            return FakeLogin()

        @classmethod
        def query_history_k_data_plus(cls, *args, **kwargs):
            cls.queries += 1
            return FakeQuery()

        @staticmethod
        def logout():
            return None

    service = CnMarketDataService(
        akshare_module=FakeAkshare(),
        baostock_module=FakeBaoStock(),
    )

    for _ in range(3):
        rows = service.daily_ohlcv("002153", start="20260401", end="20260430")
        assert rows[0].close == 10.5

    assert FakeAkshare.calls == 2
    assert FakeBaoStock.queries == 3


class _FakeBaoOhlcvQuery:
    fields = ["date", "open", "high", "low", "close", "volume", "amount"]

    def __init__(self, error_code: str = "0") -> None:
        self.error_code = error_code
        self._remaining = (
            [["2026-04-29", "10", "11", "9", "10.5", "1000", "10500"]]
            if error_code == "0"
            else []
        )

    def next(self) -> bool:
        return bool(self._remaining)

    def get_row_data(self) -> list[str]:
        return self._remaining.pop(0)


class _FakeBaoStockOhlcv:
    """Counts logins; ``drop_after`` queries fail once, like a dropped socket."""

    def __init__(
        self, *, drop_after: int | None = None, raise_on_drop: bool = False
    ) -> None:
        self.logins = 0
        self.logouts = 0
        self.queries = 0
        self._drop_after = drop_after
        self._raise_on_drop = raise_on_drop

    def login(self) -> _FakeBaoLogin:
        self.logins += 1
        return _FakeBaoLogin()

    def logout(self) -> None:
        self.logouts += 1

    def query_history_k_data_plus(self, *args, **kwargs) -> _FakeBaoOhlcvQuery:
        self.queries += 1
        if self._drop_after is not None and self.queries == self._drop_after + 1:
            if self._raise_on_drop:
                raise BrokenPipeError(32, "Broken pipe")
            return _FakeBaoOhlcvQuery(error_code="10002007")
        return _FakeBaoOhlcvQuery()


def _baostock_only_service(baostock: _FakeBaoStockOhlcv) -> CnMarketDataService:
    service = CnMarketDataService(akshare_module=object(), baostock_module=baostock)
    service._akshare_ohlcv_disabled_until = float("inf")
    return service


def test_cn_baostock_ohlcv_logs_in_per_call_outside_a_session():
    baostock = _FakeBaoStockOhlcv()
    service = _baostock_only_service(baostock)

    for _ in range(2):
        assert service.daily_ohlcv("600000", start="20260401", end="20260430")[0].close == 10.5

    assert (baostock.logins, baostock.logouts) == (2, 2)


def test_cn_baostock_session_reuses_one_login_across_calls():
    baostock = _FakeBaoStockOhlcv()
    service = _baostock_only_service(baostock)

    with service.baostock_session():
        for code in ("600000", "000001", "600519"):
            assert service.daily_ohlcv(code, start="20260401", end="20260430")[0].close == 10.5
        assert baostock.logouts == 0

    assert (baostock.logins, baostock.logouts, baostock.queries) == (1, 1, 3)


def test_cn_baostock_session_relogs_in_once_after_a_dropped_query():
    baostock = _FakeBaoStockOhlcv(drop_after=1)
    service = _baostock_only_service(baostock)

    with service.baostock_session():
        first = service.daily_ohlcv("600000", start="20260401", end="20260430")
        second = service.daily_ohlcv("000001", start="20260401", end="20260430")

    assert first[0].close == 10.5
    assert second[0].close == 10.5
    assert (baostock.logins, baostock.queries) == (2, 3)


def test_cn_baostock_session_relogs_in_once_after_a_raised_query():
    baostock = _FakeBaoStockOhlcv(drop_after=1, raise_on_drop=True)
    service = _baostock_only_service(baostock)

    with service.baostock_session():
        service.daily_ohlcv("600000", start="20260401", end="20260430")
        second = service.daily_ohlcv("000001", start="20260401", end="20260430")
        third = service.daily_ohlcv("600519", start="20260401", end="20260430")

    assert second[0].close == 10.5
    assert third[0].close == 10.5
    assert (baostock.logins, baostock.queries) == (2, 4)


def test_cn_market_data_service_raises_dependency_error_when_akshare_missing(monkeypatch):
    import app.services.cn_market_data_service as module

    def fake_import(name):
        raise ModuleNotFoundError(name)

    monkeypatch.setattr(module.importlib, "import_module", fake_import)
    service = CnMarketDataService()

    with pytest.raises(CnDependencyError, match="akshare is required"):
        service.listing_rows()


def test_cn_market_data_service_keeps_ohlcv_on_global_timeout_by_default(monkeypatch):
    """OHLCV path must not pick up the longer CN listing default."""
    from app.config import settings as settings_module

    monkeypatch.setattr(settings_module, "universe_source_timeout_seconds", 60)
    monkeypatch.setattr(settings_module, "universe_source_timeout_seconds_cn", 300)

    service = CnMarketDataService(akshare_module=object())

    assert service._timeout_seconds == 60
    assert service._listing_timeout_seconds == 300


def test_cn_market_data_service_explicit_timeout_applies_to_both_paths(monkeypatch):
    """An explicit timeout_seconds (e.g. from tests) must apply to listing too."""
    from app.config import settings as settings_module

    monkeypatch.setattr(settings_module, "universe_source_timeout_seconds", 60)
    monkeypatch.setattr(settings_module, "universe_source_timeout_seconds_cn", 300)

    service = CnMarketDataService(akshare_module=object(), timeout_seconds=2)

    assert service._timeout_seconds == 2
    assert service._listing_timeout_seconds == 2


def test_cn_market_data_service_listing_timeout_can_be_overridden_independently(monkeypatch):
    from app.config import settings as settings_module

    monkeypatch.setattr(settings_module, "universe_source_timeout_seconds", 60)
    monkeypatch.setattr(settings_module, "universe_source_timeout_seconds_cn", 300)

    service = CnMarketDataService(
        akshare_module=object(),
        listing_timeout_seconds=120,
    )

    assert service._timeout_seconds == 60
    assert service._listing_timeout_seconds == 120


def test_cn_market_data_service_uses_listing_timeout_for_spot_fetch(monkeypatch):
    helper_calls: list[tuple[int, str]] = []

    def fake_call_with_timeout(fetcher, *, timeout_seconds: int, operation_name: str):
        helper_calls.append((timeout_seconds, operation_name))
        return fetcher()

    class FakeAkshare:
        @staticmethod
        def stock_zh_a_spot_em():
            return pd.DataFrame([{"代码": "600519", "名称": "贵州茅台"}])

    monkeypatch.setattr(cn_market_data_module, "_call_with_timeout", fake_call_with_timeout)

    service = CnMarketDataService(
        akshare_module=FakeAkshare(),
        timeout_seconds=60,
        listing_timeout_seconds=240,
    )
    service.listing_rows(as_of=date(2026, 4, 30))

    assert helper_calls == [(240, "CN A-share listing fetch")]


class _UnreachableAkshare:
    def __init__(self) -> None:
        self.spot_calls = 0

    def stock_zh_a_spot_em(self):
        self.spot_calls += 1
        raise requests.exceptions.ConnectionError("Connection aborted")


class _UnreachableBaoStock:
    def login(self):
        raise OSError("baostock unreachable")


def test_failed_listing_is_not_refetched_for_every_symbol(monkeypatch):
    # #522: every CN symbol's core fundamentals re-ran the failing listing
    # fetch and its retries (~65 s/symbol on GitHub runners).
    monkeypatch.setattr(cn_market_data_module.time, "sleep", lambda _delay: None)
    clock = {"now": 1000.0}
    monkeypatch.setattr(cn_market_data_module.time, "monotonic", lambda: clock["now"])
    akshare = _UnreachableAkshare()
    service = CnMarketDataService(
        akshare_module=akshare, baostock_module=_UnreachableBaoStock(), timeout_seconds=1
    )

    with pytest.raises(requests.exceptions.ConnectionError):
        service.listing_rows()
    first_attempts = akshare.spot_calls

    with pytest.raises(requests.exceptions.ConnectionError):
        service.core_fundamentals("600519")
    with pytest.raises(requests.exceptions.ConnectionError):
        service.listing_rows()
    assert akshare.spot_calls == first_attempts

    clock["now"] += cn_market_data_module._CN_LISTING_FAILURE_COOLDOWN_SECONDS + 1
    with pytest.raises(requests.exceptions.ConnectionError):
        service.listing_rows()
    assert akshare.spot_calls == 2 * first_attempts


def test_statement_fundamentals_bounds_the_akshare_call(monkeypatch):
    calls = []

    def fake_call_with_timeout(fetcher, *, timeout_seconds, operation_name):
        calls.append((timeout_seconds, operation_name))
        raise requests.exceptions.Timeout("slow")

    monkeypatch.setattr(cn_market_data_module, "_call_with_timeout", fake_call_with_timeout)

    class _Akshare:
        @staticmethod
        def stock_financial_analysis_indicator(symbol, start_year):
            raise AssertionError("must go through the timeout wrapper")

    class _NoBaoStock:
        def login(self):
            return _FakeBaoLogin("1")

    service = CnMarketDataService(
        akshare_module=_Akshare(), baostock_module=_NoBaoStock(), timeout_seconds=7
    )

    assert service.statement_fundamentals("600519") == {}
    assert calls == [
        (7, "CN statement fundamentals fetch"),
        (7, "CN BaoStock statement fundamentals fetch"),
    ]


def test_a_deterministic_listing_failure_is_also_remembered(monkeypatch):
    # Eastmoney's 200-with-null-data makes AKShare raise TypeError.
    monkeypatch.setattr(cn_market_data_module.time, "sleep", lambda _delay: None)

    class _NullDataAkshare:
        spot_calls = 0

        def stock_zh_a_spot_em(self):
            self.spot_calls += 1
            raise TypeError("'NoneType' object is not subscriptable")

    akshare = _NullDataAkshare()
    service = CnMarketDataService(akshare_module=akshare, timeout_seconds=1)

    for _ in range(3):
        with pytest.raises(TypeError):
            service.listing_rows()

    assert akshare.spot_calls == 1


def test_remembered_listing_failure_does_not_grow_its_traceback(monkeypatch):
    monkeypatch.setattr(cn_market_data_module.time, "sleep", lambda _delay: None)
    service = CnMarketDataService(
        akshare_module=_UnreachableAkshare(), baostock_module=_UnreachableBaoStock(), timeout_seconds=1
    )
    depths = []
    for _ in range(4):
        try:
            service.listing_rows()
        except requests.exceptions.ConnectionError as exc:
            depth, tb = 0, exc.__traceback__
            while tb is not None:
                depth, tb = depth + 1, tb.tb_next
            depths.append(depth)

    assert depths[1] == depths[2] == depths[3]


# Real provider rows, read on 2026-12-20. AKShare 1.20.1 returns Sina's reports
# oldest first; Sina sends 销售毛利率(%) blank.
_NAN = float("nan")
_SINA_COLUMNS = (
    "日期", "净资产收益率(%)", "摊薄每股收益(元)", "销售净利率(%)", "销售毛利率(%)", "主营业务成本率(%)",
    "产权比率(%)", "资产负债率(%)", "流动比率", "速动比率",
)
_SINA_MOUTAI = [
    (date(2025, 12, 31), 33.65, 68.1245, 50.5279, _NAN, 8.8204, 19.5348, 16.4154, 5.09, 3.8518),
    (date(2026, 9, 30), 23.77, 53.3702, 50.9405, _NAN, 10.4189, 13.38, 11.9016, 7.1867, 5.5505),
]
_SINA_BEIJING_920118 = [(date(2026, 9, 30), 7.57, 0.8777, 3.4483, _NAN, 89.8344, 109.029, 52.7231, 1.6319, 1.378)]
# Its revenue column leaves out the securities business: Yahoo has 28.58 and 18.45.
_SINA_FINANCIAL_GROUP_600061 = [(date(2026, 9, 30), 5.29, 0.4849, 6743.3329, _NAN, 37.8646, 432.4701, 83.7427, 1.2467, 1.2467)]
_SINA_ZERO_COST_688197 = [(date(2026, 6, 30), -9.86, -0.4106, -218.0693, _NAN, 0.0, 16.4518, 14.6897, 6.5121, 6.4575)]
_SINA_BANK_000001 = [(date(2026, 9, 30), 7.04, 2.0193, _NAN, _NAN, _NAN, 0, 90.6474, _NAN, _NAN)]

_BAO_PROFIT_FIELDS = ["code", "pubDate", "statDate", "roeAvg", "npMargin", "gpMargin", "netProfit", "epsTTM", "MBRevenue", "totalShare", "liqaShare"]
_BAO_PROFIT_ROWS = {
    ("sz.002594", 2026, 3): ["sz.002594", "2026-10-30", "2026-09-30", "0.087229", "0.039809", "0.185192", "22544099000.000000", "3.469359", "", "9117197565.00", "3487068722.00"],
    ("sz.002594", 2025, 4): ["sz.002594", "2026-03-28", "2025-12-31", "0.151180", "0.041993", "0.177445", "33760758000.000000", "3.577747", "803964958000.000000", "9117197565.00", "3486613500.00"],
    ("sz.002594", 2025, 3): ["sz.002594", "2025-10-31", "2025-09-30", "0.108333", "0.042792", "0.178736", "24231664000.000000", "4.206271", "", "9117197565.00", "3487241823.00"],
    ("sh.600061", 2026, 3): ["sh.600061", "2026-10-27", "2026-09-30", "0.053250", "67.433329", "0.621354", "3100179072.750000", "0.542024", "", "6394097773.00", "6394097773.00"],
    ("sz.000001", 2026, 3): ["sz.000001", "2026-10-24", "2026-09-30", "0.070740", "0.380078", "", "39186000000.000000", "2.240554", "", "19405918198.00", "19405684991.00"],
}
_BAO_BALANCE_FIELDS = ["code", "pubDate", "statDate", "currentRatio", "quickRatio", "cashRatio", "YOYLiability", "liabilityToAsset", "assetToEquity"]
_BAO_BALANCE_ROWS = {
    ("sz.002594", 2026, 3): ["sz.002594", "2026-10-30", "2026-09-30", "0.835946", "0.396936", "0.142105", "0.041359", "0.706200", "3.403673"],
    ("sz.002594", 2025, 4): ["sz.002594", "2026-03-28", "2025-12-31", "0.792969", "0.497484", "0.277419", "0.069310", "0.007074", "3.418166"],
    ("sz.002594", 2025, 3): ["sz.002594", "2025-10-31", "2025-09-30", "0.870322", "0.560843", "0.354545", "0.080728", "0.007135", "3.490444"],
    ("sh.600061", 2026, 3): ["sh.600061", "2026-10-27", "2026-09-30", "1.246697", "1.246697", "0.854404", "0.207385", "0.837427", "6.151101"],
    ("sz.000001", 2026, 3): ["sz.000001", "2026-10-24", "2026-09-30", "", "", "", "0.027972", "0.906474", "10.692192"],
}


class _StatementBaoStock:
    """Serves the rows above once published; before that BaoStock sends no row."""

    def __init__(self, today: date, *, failing: tuple = ()) -> None:
        self._today = today
        self._failing = failing  # ("profit" or "balance", year, quarter)

    def login(self) -> _FakeBaoLogin:
        return _FakeBaoLogin()

    def logout(self) -> None:
        pass

    def _query(self, kind, fields, rows, code, year, quarter) -> _FakeBaoQuery:
        row = rows.get((code, year, quarter))
        query = _FakeBaoQuery([row] if row and row[1] <= self._today.isoformat() else [])
        query.fields = fields
        if (kind, year, quarter) == self._failing:
            query = _FakeBaoQuery([])
            query.error_code = "10002007"
        return query

    def query_profit_data(self, code, year, quarter) -> _FakeBaoQuery:
        return self._query("profit", _BAO_PROFIT_FIELDS, _BAO_PROFIT_ROWS, code, year, quarter)

    def query_balance_data(self, code, year, quarter) -> _FakeBaoQuery:
        return self._query("balance", _BAO_BALANCE_FIELDS, _BAO_BALANCE_ROWS, code, year, quarter)

    def query_operation_data(self, code, year, quarter) -> _FakeBaoQuery:
        return _FakeBaoQuery([])


def _statement(code: str, *, sina=(), today: date = date(2026, 12, 20), failing: tuple = ()):
    class FakeAkshare:
        def stock_financial_analysis_indicator(self, **_kwargs):
            return pd.DataFrame(sina, columns=_SINA_COLUMNS)

    service = CnMarketDataService(
        akshare_module=FakeAkshare(), baostock_module=_StatementBaoStock(today, failing=failing)
    )
    return service.statement_fundamentals(code, as_of=today)


@pytest.mark.parametrize(
    ("code", "sina", "expected"),
    [
        pytest.param(
            "600519",
            _SINA_MOUTAI,
            {"profit_margin": 50.9405, "gross_margin": 89.5811, "current_ratio": 7.1867, "quick_ratio": 5.5505},
            id="newest-report",
        ),
        pytest.param(
            "920118",
            _SINA_BEIJING_920118,
            {"profit_margin": 3.4483, "gross_margin": 10.1656, "current_ratio": 1.6319, "quick_ratio": 1.378},
            id="beijing",
        ),
        pytest.param(
            "600061",
            _SINA_FINANCIAL_GROUP_600061,
            {"current_ratio": 1.2467, "quick_ratio": 1.2467},
            id="financial-group-has-no-safe-margin",
        ),
        pytest.param(
            "688197",
            _SINA_ZERO_COST_688197,
            {"profit_margin": -218.0693, "current_ratio": 6.5121, "quick_ratio": 6.4575},
            id="zero-cost-ratio-is-missing",
        ),
    ],
)
def test_cn_sina_statement_offers_only_comparable_ratios(code, sina, expected):
    """No return on equity or EPS (both count from January), and no debt/equity:
    产权比率 and 资产负债率 measure liabilities, not debt (#933, #938)."""
    assert _statement(code, sina=sina) == pytest.approx(expected)


def test_cn_bank_gets_baostock_figures_and_no_zero_debt_to_equity():
    """Sina sends a bank's 产权比率 as 0 and its margins and liquidity blank."""
    assert _statement("000001", sina=_SINA_BANK_000001) == pytest.approx(
        {"eps_current": 2.240554, "profit_margin": 38.01}
    )


@pytest.mark.parametrize(
    ("today", "expected"),
    [
        pytest.param(
            date(2026, 12, 20),
            {"eps_current": 3.469359, "profit_margin": 3.98, "gross_margin": 18.52, "current_ratio": 0.835946, "quick_ratio": 0.396936},
            id="q4-has-not-ended",
        ),
        pytest.param(
            date(2026, 4, 10),
            {"eps_current": 3.577747, "profit_margin": 4.2, "gross_margin": 17.74, "current_ratio": 0.792969, "quick_ratio": 0.497484},
            id="q1-not-filed-annual-is",
        ),
        pytest.param(
            date(2026, 3, 20),
            {"eps_current": 4.206271, "profit_margin": 4.28, "gross_margin": 17.87, "current_ratio": 0.870322, "quick_ratio": 0.560843},
            id="annual-not-filed",
        ),
        pytest.param(date(2026, 7, 10), {}, id="nothing-filed-for-three-quarters"),
    ],
)
def test_cn_baostock_statement_uses_the_latest_filed_quarter(monkeypatch, today, expected):
    if not expected:
        monkeypatch.delitem(_BAO_PROFIT_ROWS, ("sz.002594", 2025, 4))  # leaves 2025 Q3, four quarters back

    assert _statement("002594", today=today) == pytest.approx(expected)


def test_cn_baostock_statement_reaches_back_three_quarters_in_april(monkeypatch):
    """Neither the annual nor the first-quarter report is due before 30 April."""
    monkeypatch.delitem(_BAO_PROFIT_ROWS, ("sz.002594", 2025, 4))

    assert _statement("002594", today=date(2026, 4, 10))["eps_current"] == 4.206271  # 2025 Q3


def test_cn_baostock_financial_group_has_no_safe_margin():
    assert _statement("600061") == pytest.approx(
        {"eps_current": 0.542024, "current_ratio": 1.246697, "quick_ratio": 1.246697}
    )


def test_cn_baostock_profit_error_is_not_read_as_an_unfiled_quarter():
    """Otherwise an outage would pass off an older quarter as the latest."""
    assert _statement("002594", failing=("profit", 2026, 3)) == {}


def test_cn_baostock_balance_error_keeps_the_profit_fields():
    assert _statement("002594", failing=("balance", 2026, 3)) == pytest.approx(
        {"eps_current": 3.469359, "profit_margin": 3.98, "gross_margin": 18.52}
    )

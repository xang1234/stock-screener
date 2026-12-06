"""Integration tests proving HybridFundamentalsService Phase 3 honours the
routing policy: non-US symbols must not hit finviz.
"""
from __future__ import annotations

from unittest.mock import MagicMock

from app.domain.providers.data_plan import DATASET_FUNDAMENTALS, PLAN_VERSION
from app.services.hybrid_fundamentals_service import HybridFundamentalsService


def _make_service() -> HybridFundamentalsService:
    finviz = MagicMock()
    finviz._rate_limiter = MagicMock()
    finviz.get_finviz_only_fields.return_value = {"short_float": 0.05}
    price_cache = MagicMock()
    price_cache.get_many.return_value = {}
    price_cache.get_historical_data.return_value = None
    svc = HybridFundamentalsService(
        include_finviz=True,
        finviz_service=finviz,
        price_cache=price_cache,
    )
    # Replace bulk fetcher so we don't hit yfinance in tests.
    svc.bulk_fetcher = MagicMock()
    svc.bulk_fetcher.fetch_batch_fundamentals.return_value = {}
    return svc


def _make_cn_data_source() -> MagicMock:
    data_source = MagicMock()
    data_source.get_combined_data.side_effect = lambda symbol, market=None: {
        "fundamentals": {
            "symbol": symbol,
            "market": market,
            "market_cap": 123.0,
            "data_source": "akshare+baostock",
        },
        "growth": {"eps_growth_qq": 12.5},
        "data_source": "akshare+baostock",
    }
    return data_source


class TestPhase3PolicyFiltering:
    def test_single_symbol_hk_suffix_uses_hk_plan_and_skips_finviz(self):
        svc = _make_service()
        svc.bulk_fetcher.fetch_batch_fundamentals.return_value = {
            "0700.HK": {"market_cap": 123.0}
        }

        result = svc.fetch_fundamentals(
            "0700.HK",
            include_technicals=False,
            include_finviz=True,
        )

        svc.finviz_service.get_finviz_only_fields.assert_not_called()
        svc.bulk_fetcher.fetch_batch_fundamentals.assert_called_once()
        assert result["market_cap"] == 123.0
        assert result["provider_data_plan"] == {
            "version": PLAN_VERSION,
            "dataset": DATASET_FUNDAMENTALS,
            "market": "HK",
            "mic": None,
            "providers": ["yfinance"],
        }

    def test_non_us_symbols_are_excluded_from_finviz_phase(self):
        svc = _make_service()
        symbols = ["AAPL", "0700.HK", "7203.T", "2330.TW"]
        market_by_symbol = {
            "AAPL": "US",
            "0700.HK": "HK",
            "7203.T": "JP",
            "2330.TW": "TW",
        }

        svc.fetch_fundamentals_batch(
            symbols,
            include_technicals=False,
            include_finviz=True,
            market_by_symbol=market_by_symbol,
        )

        # Only AAPL (US) should have finviz called.
        called_symbols = [
            call.args[0] for call in svc.finviz_service.get_finviz_only_fields.call_args_list
        ]
        assert called_symbols == ["AAPL"]

    def test_missing_market_defaults_to_us(self):
        svc = _make_service()
        symbols = ["AAPL", "MSFT"]
        # No market_by_symbol provided — legacy behaviour: all treated as US.
        svc.fetch_fundamentals_batch(
            symbols, include_technicals=False, include_finviz=True
        )
        called_symbols = [
            call.args[0] for call in svc.finviz_service.get_finviz_only_fields.call_args_list
        ]
        assert sorted(called_symbols) == ["AAPL", "MSFT"]

    def test_all_non_us_batch_skips_finviz_entirely(self):
        svc = _make_service()
        symbols = ["0700.HK", "7203.T"]
        market_by_symbol = {"0700.HK": "HK", "7203.T": "JP"}

        svc.fetch_fundamentals_batch(
            symbols,
            include_technicals=False,
            include_finviz=True,
            market_by_symbol=market_by_symbol,
        )

        svc.finviz_service.get_finviz_only_fields.assert_not_called()

    def test_yfinance_phase_fetches_each_market_under_its_own_market(self):
        # The fetcher's breaker, 429 accounting, rate budget and backoff all
        # key on ``market``; a mixed call with no market bypasses every one.
        svc = _make_service()
        calls = []

        def fetch_batch_fundamentals(batch_symbols, **kwargs):
            calls.append((list(batch_symbols), kwargs.get("market")))
            return {symbol: {"market_cap": 1.0} for symbol in batch_symbols}

        svc.bulk_fetcher.fetch_batch_fundamentals.side_effect = fetch_batch_fundamentals
        symbols = ["0700.HK", "7203.T", "0005.HK", "AAPL"]

        result = svc.fetch_fundamentals_batch(
            symbols,
            include_technicals=False,
            include_finviz=False,
            market_by_symbol={"0700.HK": "HK", "7203.T": "JP", "0005.HK": "HK", "AAPL": "US"},
        )

        assert calls == [
            (["0700.HK", "0005.HK"], "HK"),
            (["7203.T"], "JP"),
            (["AAPL"], "US"),
        ]
        assert all(result[symbol]["market_cap"] == 1.0 for symbol in symbols)

    def test_single_symbol_fetch_passes_its_market(self):
        svc = _make_service()

        svc.fetch_fundamentals("0700.HK", include_technicals=False, include_finviz=False)

        kwargs = svc.bulk_fetcher.fetch_batch_fundamentals.call_args.kwargs
        assert kwargs.get("market") == "HK"

    def test_cn_symbols_use_cn_provider_path_and_skip_yfinance_batch(self):
        svc = _make_service()
        svc._data_source_service = _make_cn_data_source()
        symbols = ["920118.BJ", "000001.SZ"]
        market_by_symbol = {"920118.BJ": "CN", "000001.SZ": "CN"}

        result = svc.fetch_fundamentals_batch(
            symbols,
            include_technicals=False,
            include_finviz=False,
            market_by_symbol=market_by_symbol,
        )

        svc.bulk_fetcher.fetch_batch_fundamentals.assert_not_called()
        assert svc._data_source_service.get_combined_data.call_count == 2
        assert result["920118.BJ"]["data_source"] == "akshare+baostock"
        assert result["920118.BJ"]["eps_growth_qq"] == 12.5
        assert result["920118.BJ"]["provider_data_plan"] == {
            "version": PLAN_VERSION,
            "dataset": DATASET_FUNDAMENTALS,
            "market": "CN",
            "mic": "XBSE",
            "providers": ["akshare", "baostock"],
        }

    def test_mixed_cn_batch_only_sends_non_cn_symbols_to_yfinance(self):
        svc = _make_service()
        svc._data_source_service = _make_cn_data_source()
        svc.bulk_fetcher.fetch_batch_fundamentals.return_value = {
            "AAPL": {"market_cap": 456.0}
        }
        symbols = ["920118.BJ", "AAPL"]
        market_by_symbol = {"920118.BJ": "CN", "AAPL": "US"}

        result = svc.fetch_fundamentals_batch(
            symbols,
            include_technicals=False,
            include_finviz=False,
            market_by_symbol=market_by_symbol,
        )

        svc.bulk_fetcher.fetch_batch_fundamentals.assert_called_once()
        assert svc.bulk_fetcher.fetch_batch_fundamentals.call_args.args[0] == ["AAPL"]
        assert result["920118.BJ"]["market"] == "CN"
        assert result["AAPL"]["market_cap"] == 456.0

    def test_cn_suffix_without_market_map_skips_yfinance_and_finviz(self):
        svc = _make_service()
        svc._data_source_service = _make_cn_data_source()

        result = svc.fetch_fundamentals_batch(
            ["920118.BJ"],
            include_technicals=False,
            include_finviz=True,
            market_by_symbol=None,
        )

        svc.bulk_fetcher.fetch_batch_fundamentals.assert_not_called()
        svc.finviz_service.get_finviz_only_fields.assert_not_called()
        assert result["920118.BJ"]["market"] == "CN"

    def test_progress_callback_reaches_completion_when_finviz_phase_is_empty(self):
        svc = _make_service()
        symbols = ["0700.HK", "7203.T"]
        market_by_symbol = {"0700.HK": "HK", "7203.T": "JP"}
        progress_calls = []

        svc.fetch_fundamentals_batch(
            symbols,
            include_technicals=False,
            include_finviz=True,
            progress_callback=lambda current, total: progress_calls.append((current, total)),
            market_by_symbol=market_by_symbol,
        )

        assert progress_calls
        assert progress_calls[-1] == (len(symbols), len(symbols))

    def test_batch_results_record_provider_plan_provenance(self):
        svc = _make_service()
        svc.bulk_fetcher.fetch_batch_fundamentals.return_value = {
            "AAPL": {"market_cap": 456.0},
            "0700.HK": {"market_cap": 123.0},
        }

        result = svc.fetch_fundamentals_batch(
            ["AAPL", "0700.HK"],
            include_technicals=False,
            include_finviz=False,
            market_by_symbol={"AAPL": "US", "0700.HK": "HK"},
        )

        assert result["AAPL"]["provider_data_plan"]["providers"] == [
            "finviz",
            "yfinance",
        ]
        assert result["0700.HK"]["provider_data_plan"] == {
            "version": PLAN_VERSION,
            "dataset": DATASET_FUNDAMENTALS,
            "market": "HK",
            "mic": None,
            "providers": ["yfinance"],
        }

    def test_progress_callback_reports_yfinance_batch_progress_without_finviz(self):
        svc = _make_service()
        symbols = [f"{index:04d}.HK" for index in range(100)]
        market_by_symbol = {symbol: "HK" for symbol in symbols}
        progress_calls = []

        def fake_fetch_batch_fundamentals(batch_symbols, **kwargs):
            kwargs["progress_callback"](50, 100)
            kwargs["progress_callback"](100, 100)
            return {symbol: {"market_cap": 1.0} for symbol in batch_symbols}

        svc.bulk_fetcher.fetch_batch_fundamentals.side_effect = fake_fetch_batch_fundamentals

        svc.fetch_fundamentals_batch(
            symbols,
            include_technicals=False,
            include_finviz=False,
            progress_callback=lambda current, total: progress_calls.append((current, total)),
            market_by_symbol=market_by_symbol,
        )

        assert (15, 100) in progress_calls
        assert (30, 100) in progress_calls
        assert progress_calls[-1] == (100, 100)

    def test_progress_callback_uses_integer_nonzero_phase1_checkpoint_for_tiny_batch(self):
        svc = _make_service()
        progress_calls = []

        def fake_fetch_batch_fundamentals(batch_symbols, **kwargs):
            kwargs["progress_callback"](1, 1)
            return {symbol: {"market_cap": 1.0} for symbol in batch_symbols}

        svc.bulk_fetcher.fetch_batch_fundamentals.side_effect = fake_fetch_batch_fundamentals

        svc.fetch_fundamentals_batch(
            ["0700.HK"],
            include_technicals=False,
            include_finviz=False,
            progress_callback=lambda current, total: progress_calls.append((current, total)),
            market_by_symbol={"0700.HK": "HK"},
        )

        assert progress_calls
        assert all(isinstance(current, int) for current, _total in progress_calls)
        assert all(current >= 1 for current, _total in progress_calls)

def test_deadline_stops_native_first_fetches_mid_batch(monkeypatch):
    # #522: a slow CN batch must not run past the weekly job's soft deadline.
    import app.services.hybrid_fundamentals_service as hybrid_module

    clock = {"now": 0.0}
    monkeypatch.setattr(hybrid_module.time, "monotonic", lambda: clock["now"])
    svc = _make_service()
    data_source = _make_cn_data_source()
    original = data_source.get_combined_data.side_effect

    def slow(symbol, market=None):
        clock["now"] += 60.0
        return original(symbol, market=market)

    data_source.get_combined_data.side_effect = slow
    svc._data_source_service = data_source
    symbols = ["600000.SS", "600001.SS", "600002.SS", "600003.SS"]

    result = svc.fetch_fundamentals_batch(
        symbols,
        include_technicals=True,
        include_finviz=False,
        market_by_symbol={symbol: "CN" for symbol in symbols},
        deadline=100.0,
    )

    # Two fetches (t=60, t=120); the third is not started after the deadline.
    assert list(result) == ["600000.SS", "600001.SS"]
    assert data_source.get_combined_data.call_count == 2
    # Past the deadline, technicals read stored prices only; no provider fetch.
    svc.price_cache.get_many.assert_not_called()
    svc.price_cache.get_many_cached_only.assert_called_once_with(
        ["600000.SS", "600001.SS"], period="2y"
    )


def test_technicals_use_stored_prices_when_too_little_budget_remains(monkeypatch):
    import app.services.hybrid_fundamentals_service as hybrid_module

    monkeypatch.setattr(hybrid_module.time, "monotonic", lambda: 0.0)
    svc = _make_service()
    svc._data_source_service = _make_cn_data_source()

    # Five minutes left: a provider fallback for the chunk may not finish.
    svc.fetch_fundamentals_batch(
        ["600000.SS"],
        include_technicals=True,
        include_finviz=False,
        market_by_symbol={"600000.SS": "CN"},
        deadline=300.0,
    )

    svc.price_cache.get_many.assert_not_called()
    svc.price_cache.get_many_cached_only.assert_called_once_with(["600000.SS"], period="2y")


def test_deadline_stops_yfinance_batches_and_trims_unattempted_symbols(monkeypatch):
    # #543 review: yfinance-routed markets (HK/JP/TW) run one bulk call per chunk.
    import app.services.hybrid_fundamentals_service as hybrid_module

    clock = {"now": 0.0}
    monkeypatch.setattr(hybrid_module.time, "monotonic", lambda: clock["now"])
    svc = _make_service()
    calls = {}

    def fetch_batch_fundamentals(symbols, **kwargs):
        calls.update(kwargs)
        clock["now"] = 200.0  # the budget ran out after the first batch
        return {symbols[0]: {"market_cap": 1.0}}

    svc.bulk_fetcher.fetch_batch_fundamentals.side_effect = fetch_batch_fundamentals
    symbols = ["0001.HK", "0002.HK", "0003.HK"]

    result = svc.fetch_fundamentals_batch(
        symbols,
        include_technicals=False,
        include_finviz=False,
        market_by_symbol={symbol: "HK" for symbol in symbols},
        deadline=100.0,
    )

    assert calls["deadline"] == 100.0
    assert list(result) == ["0001.HK"]


def test_deadline_skips_later_market_groups(monkeypatch):
    import app.services.hybrid_fundamentals_service as hybrid_module

    clock = {"now": 0.0}
    monkeypatch.setattr(hybrid_module.time, "monotonic", lambda: clock["now"])
    svc = _make_service()
    fetched_markets = []

    def fetch_batch_fundamentals(symbols, **kwargs):
        fetched_markets.append(kwargs.get("market"))
        clock["now"] = 200.0
        return {symbol: {"market_cap": 1.0} for symbol in symbols}

    svc.bulk_fetcher.fetch_batch_fundamentals.side_effect = fetch_batch_fundamentals

    result = svc.fetch_fundamentals_batch(
        ["0001.HK", "7203.T"],
        include_technicals=False,
        include_finviz=False,
        market_by_symbol={"0001.HK": "HK", "7203.T": "JP"},
        deadline=100.0,
    )

    assert fetched_markets == ["HK"]
    assert list(result) == ["0001.HK"]


def test_deadline_stops_finviz_phase_and_keeps_fetched_results(monkeypatch):
    import app.services.hybrid_fundamentals_service as hybrid_module

    clock = {"now": 0.0}
    monkeypatch.setattr(hybrid_module.time, "monotonic", lambda: clock["now"])
    svc = _make_service()
    svc.bulk_fetcher.fetch_batch_fundamentals.side_effect = (
        lambda symbols, **kwargs: {symbol: {"market_cap": 1.0} for symbol in symbols}
    )

    def slow_finviz(symbol, market=None):
        clock["now"] += 60.0
        return {"short_float": 0.05}

    svc.finviz_service.get_finviz_only_fields.side_effect = slow_finviz
    symbols = ["AAPL", "MSFT", "NVDA", "AMZN"]

    result = svc.fetch_fundamentals_batch(
        symbols,
        include_technicals=False,
        include_finviz=True,
        market_by_symbol={symbol: "US" for symbol in symbols},
        deadline=100.0,
    )

    # Finviz runs at t=0 and t=60; nothing starts at t=120.
    called = [call.args[0] for call in svc.finviz_service.get_finviz_only_fields.call_args_list]
    assert called == ["AAPL", "MSFT"]
    assert list(result) == symbols
    assert result["MSFT"]["short_float"] == 0.05
    assert "short_float" not in result["NVDA"]
    assert result["NVDA"]["market_cap"] == 1.0

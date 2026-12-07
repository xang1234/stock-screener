"""Unit tests for ScanOrchestrator with injected fakes.

Verifies:
- Single and multi-screener composite scoring
- All composite methods (weighted_average, maximum, minimum)
- Defensive handling of unknown composite_method strings
- Rating thresholds and pass-rate adjustments
- Insufficient data and all-screeners-fail error paths
- Pre-fetched data skips the provider
"""

from __future__ import annotations

from datetime import date

import pandas as pd
from app.analysis.patterns.policy import SetupEngineDataRequirements
from app.domain.relative_strength import BALANCED_RS_FORMULA_VERSION
from app.domain.scanning.ports import (
    CanonicalStockRsSource,
    MarketRsResolution,
    StockDataProvider,
)
from app.scanners.base_screener import (
    BaseStockScreener,
    DataRequirements,
    ScreenerResult,
    StockData,
)
from app.scanners.scan_orchestrator import ScanOrchestrator, _setup_engine_has_history
from app.scanners.scan_result_assembler import ScanResultAssembler
from app.scanners.screener_registry import ScreenerRegistry

SETUP_ENGINE_RUNNABLE_BARS = SetupEngineDataRequirements().min_history_bars + 40

# ── Fakes ───────────────────────────────────────────────────────────


class FakeDataProvider(StockDataProvider):
    """Returns pre-built StockData from a dict keyed by symbol."""

    def __init__(self, stock_data_map: dict[str, StockData]):
        self._map = stock_data_map
        self.prepare_data_called = False
        self.last_requirements = None

    def prepare_data(self, symbol: str, requirements: object) -> StockData:
        self.prepare_data_called = True
        self.last_requirements = requirements
        return self._map[symbol]

    def prepare_data_bulk(
        self,
        symbols: list[str],
        requirements: object,
        *,
        allow_partial: bool = True,
        batch_only_prices: bool = False,
        batch_only_fundamentals: bool = False,
    ) -> dict[str, object]:
        return {s: self._map[s] for s in symbols if s in self._map}

    def apply_market_rs_resolution(self, results, resolution) -> None:
        for symbol, item in results.items():
            item.rs_source = resolution.stock_source(symbol)


def _make_stock_data(symbol: str = "TEST", n_days: int = 200) -> StockData:
    """Build a StockData with n_days of synthetic price data."""
    dates = pd.date_range(end="2026-01-15", periods=n_days, freq="B")
    df = pd.DataFrame(
        {
            "Open": 100.0,
            "High": 105.0,
            "Low": 95.0,
            "Close": 100.0,
            "Volume": 1_000_000,
        },
        index=dates,
    )
    benchmark = df.copy()
    return StockData(
        symbol=symbol,
        price_data=df,
        benchmark_data=benchmark,
    )


def _make_rs_leadership_stock_data(symbol: str = "TEST") -> StockData:
    """Build full-history data where RS breaks out before price."""
    dates = pd.date_range(end="2026-01-06", periods=260, freq="B")
    close = pd.Series(100.0, index=dates)
    close.iloc[-40] = 120.0
    close.iloc[-1] = 110.0
    benchmark_close = pd.Series(100.0, index=dates)
    benchmark_close.iloc[-1] = 80.0

    price_data = pd.DataFrame(
        {
            "Open": close,
            "High": close * 1.02,
            "Low": close * 0.98,
            "Close": close,
            "Volume": 1_000_000,
        },
        index=dates,
    )
    benchmark_data = price_data.copy()
    benchmark_data["Close"] = benchmark_close
    return StockData(
        symbol=symbol,
        price_data=price_data,
        benchmark_data=benchmark_data,
    )


def make_fake_screener_class(
    name: str, score: float, passes: bool
) -> type[BaseStockScreener]:
    """Factory that creates a BaseStockScreener subclass with fixed results."""

    class FakeScreener(BaseStockScreener):
        @property
        def screener_name(self) -> str:
            return name

        def get_data_requirements(self, criteria=None) -> DataRequirements:
            return DataRequirements()

        def scan_stock(self, symbol, data, criteria=None) -> ScreenerResult:
            rating = "Strong Buy" if passes else "Pass"
            return ScreenerResult(
                score=score,
                passes=passes,
                rating=rating,
                breakdown={"test": score},
                details={"test_detail": True},
                screener_name=name,
            )

        def calculate_rating(self, score, details) -> str:
            return "Strong Buy" if score >= 80 else "Pass"

    # Give each fake a unique class name for registry compatibility
    FakeScreener.__name__ = f"FakeScreener_{name}"
    FakeScreener.__qualname__ = f"FakeScreener_{name}"
    return FakeScreener


class RecordingScreener(BaseStockScreener):
    def __init__(
        self,
        *,
        name: str,
        score: float = 70.0,
        passes: bool = True,
        rating: str = "Buy",
        details: dict | None = None,
    ) -> None:
        self._name = name
        self._score = score
        self._passes = passes
        self._rating = rating
        self._details = details or {}
        self.calls = 0

    @property
    def screener_name(self) -> str:
        return self._name

    def get_data_requirements(self, criteria=None) -> DataRequirements:
        return DataRequirements()

    def scan_stock(self, symbol, data, criteria=None) -> ScreenerResult:
        self.calls += 1
        return ScreenerResult(
            score=self._score,
            passes=self._passes,
            rating=self._rating,
            breakdown={"score": self._score},
            details=dict(self._details),
            screener_name=self._name,
        )

    def calculate_rating(self, score, details) -> str:
        return self._rating


def _build_orchestrator(
    screener_configs: list[tuple[str, float, bool]],
    n_days: int = 200,
) -> tuple[ScanOrchestrator, FakeDataProvider, ScreenerRegistry]:
    """Helper to build an orchestrator with fake screeners and data.

    Args:
        screener_configs: List of (name, score, passes) tuples.
        n_days: Number of days of synthetic price data.

    Returns:
        (orchestrator, data_provider, registry)
    """
    stock_data = _make_stock_data("TEST", n_days=n_days)
    provider = FakeDataProvider({"TEST": stock_data})
    registry = ScreenerRegistry()

    for name, score, passes in screener_configs:
        cls = make_fake_screener_class(name, score, passes)
        registry.register(cls)

    orchestrator = ScanOrchestrator(data_provider=provider, registry=registry)
    return orchestrator, provider, registry


# ── Tests ───────────────────────────────────────────────────────────


class TestScanOrchestratorScoring:
    def test_delegates_successful_result_assembly(self):
        stock_data = _make_stock_data("TEST", n_days=260)
        provider = FakeDataProvider({"TEST": stock_data})
        registry = ScreenerRegistry()
        registry.register(make_fake_screener_class("alpha", 75.0, True))

        class RecordingAssembler:
            def __init__(self):
                self.request = None

            def assemble(self, request):
                self.request = request
                return {"symbol": request.symbol, "assembled": True}

        assembler = RecordingAssembler()
        orchestrator = ScanOrchestrator(
            data_provider=provider,
            registry=registry,
            result_assembler=assembler,
        )

        result = orchestrator.scan_stock_multi("TEST", ["alpha"])

        assert result == {"symbol": "TEST", "assembled": True}
        assert assembler.request.screener_results["alpha"].score == 75.0

    def test_pinned_market_rs_resolution_prevents_latest_reresolution(self):
        stock_data = _make_stock_data("TEST")
        stock_data.market = "US"
        provider = FakeDataProvider({"TEST": stock_data})
        registry = ScreenerRegistry()
        registry.register(make_fake_screener_class("alpha", 75.0, True))

        class UnexpectedReader:
            @staticmethod
            def get(**_kwargs):
                raise AssertionError("latest Market RS must not be resolved")

        pinned = MarketRsResolution.canonical(
            market="US",
            as_of_date=date(2026, 1, 15),
            formula_version=BALANCED_RS_FORMULA_VERSION,
            run_id=42,
            universe_size=5000,
            ratings_by_symbol={
                "TEST": {
                    "rs_rating": 87,
                    "rs_rating_1m": 80,
                    "rs_rating_3m": 85,
                    "rs_rating_12m": 90,
                }
            },
        )
        orchestrator = ScanOrchestrator(
            data_provider=provider,
            registry=registry,
            market_rs_reader=UnexpectedReader(),
        )

        result = orchestrator.scan_stock_multi(
            "TEST",
            ["alpha"],
            market_rs_resolution=pinned,
        )

        assert result["rs_formula_version"] == BALANCED_RS_FORMULA_VERSION
        assert result["market_rs_run_id"] == 42
        assert result["rs_universe_size"] == 5000

    def test_single_screener_scoring(self):
        """Single screener: composite score equals the screener's score."""
        orch, _, _ = _build_orchestrator([("alpha", 75.0, True)])
        result = orch.scan_stock_multi("TEST", ["alpha"], composite_method="weighted_average")

        assert result["composite_score"] == 75.0
        assert result["alpha_score"] == 75.0
        assert result["screeners_passed"] == 1

    def test_weighted_average_two_screeners(self):
        """Two screeners: weighted_average is the arithmetic mean."""
        orch, _, _ = _build_orchestrator([
            ("alpha", 80.0, True),
            ("beta", 60.0, True),
        ])
        result = orch.scan_stock_multi("TEST", ["alpha", "beta"], composite_method="weighted_average")

        assert result["composite_score"] == 70.0

    def test_maximum_composite_method(self):
        """'maximum' string selects the highest score."""
        orch, _, _ = _build_orchestrator([
            ("alpha", 90.0, True),
            ("beta", 60.0, True),
        ])
        result = orch.scan_stock_multi("TEST", ["alpha", "beta"], composite_method="maximum")

        assert result["composite_score"] == 90.0

    def test_minimum_composite_method(self):
        """'minimum' string selects the lowest score."""
        orch, _, _ = _build_orchestrator([
            ("alpha", 90.0, True),
            ("beta", 60.0, True),
        ])
        result = orch.scan_stock_multi("TEST", ["alpha", "beta"], composite_method="minimum")

        assert result["composite_score"] == 60.0

    def test_unknown_method_defaults_to_weighted_average(self):
        """Unknown composite_method string falls back to weighted_average."""
        orch, _, _ = _build_orchestrator([
            ("alpha", 80.0, True),
            ("beta", 60.0, True),
        ])
        result = orch.scan_stock_multi("TEST", ["alpha", "beta"], composite_method="some_nonsense")

        # Falls back to weighted_average = (80 + 60) / 2 = 70
        assert result["composite_score"] == 70.0

    def test_rs_line_leadership_metrics_are_promoted_to_result(self):
        stock_data = _make_rs_leadership_stock_data()
        provider = FakeDataProvider({"TEST": stock_data})
        registry = ScreenerRegistry()
        registry.register(make_fake_screener_class("alpha", 75.0, True))
        orch = ScanOrchestrator(data_provider=provider, registry=registry)

        result = orch.scan_stock_multi("TEST", ["alpha"], composite_method="weighted_average")

        assert result["rs_line_new_high"] is True
        assert result["rs_line_new_high_before_price"] is True
        assert result["rs_line_blue_dot_recent"] is True
        assert result["rs_line_new_high_date"] == "2026-01-06"


class TestScanOrchestratorRating:
    def test_rating_strong_buy(self):
        """Composite >= 80 with all passing → 'Strong Buy'."""
        orch, _, _ = _build_orchestrator([("alpha", 85.0, True)])
        result = orch.scan_stock_multi("TEST", ["alpha"], composite_method="weighted_average")

        assert result["rating"] == "Strong Buy"

    def test_rating_downgrade_low_pass_rate(self):
        """Score in Buy range (70-80) but < half pass → downgraded to Watch."""
        orch, _, _ = _build_orchestrator([
            ("alpha", 95.0, True),
            ("beta", 70.0, False),
            ("gamma", 70.0, False),
        ])
        result = orch.scan_stock_multi(
            "TEST", ["alpha", "beta", "gamma"], composite_method="weighted_average"
        )

        # Average: (95 + 70 + 70) / 3 ≈ 78.33 → base = "Buy" (70-80 range)
        # 1 of 3 passed = less than half → downgrade to "Watch"
        assert result["rating"] == "Watch"

    def test_rating_pass_when_none_pass(self):
        """No screeners pass → 'Pass' regardless of score."""
        orch, _, _ = _build_orchestrator([
            ("alpha", 90.0, False),
            ("beta", 85.0, False),
        ])
        result = orch.scan_stock_multi("TEST", ["alpha", "beta"], composite_method="weighted_average")

        assert result["rating"] == "Pass"


class TestScanOrchestratorErrorPaths:
    def test_insufficient_data_returns_error(self):
        """StockData with 30-251 bars produces an ipo-weighted insufficient-history row."""
        orch, _, _ = _build_orchestrator([("alpha", 85.0, True)], n_days=50)
        result = orch.scan_stock_multi("TEST", ["alpha"], composite_method="weighted_average")

        assert result["rating"] == "Insufficient Data"
        assert result["composite_score"] is None
        assert result["result_status"] == "insufficient_history"
        assert result["scan_mode"] == "ipo_weighted"
        assert result["is_scannable"] is False

    def test_all_screeners_fail_returns_error(self):
        """When all screeners raise exceptions → error result."""
        stock_data = _make_stock_data("TEST", n_days=200)
        provider = FakeDataProvider({"TEST": stock_data})
        registry = ScreenerRegistry()

        # Create a screener that always raises
        class FailingScreener(BaseStockScreener):
            @property
            def screener_name(self) -> str:
                return "failing"

            def get_data_requirements(self, criteria=None) -> DataRequirements:
                return DataRequirements()

            def scan_stock(self, symbol, data, criteria=None) -> ScreenerResult:
                raise RuntimeError("Boom!")

            def calculate_rating(self, score, details) -> str:
                return "Pass"

        registry.register(FailingScreener)
        orch = ScanOrchestrator(data_provider=provider, registry=registry)

        result = orch.scan_stock_multi("TEST", ["failing"], composite_method="weighted_average")

        assert result["rating"] == "Error"
        assert "Screener execution failed" in result.get("error", "")

    def test_any_screener_exception_promotes_the_symbol_to_error(self):
        stock_data = _make_stock_data("TEST", n_days=260)
        provider = FakeDataProvider({"TEST": stock_data})
        registry = ScreenerRegistry()

        class PassingScreener(RecordingScreener):
            def __init__(self) -> None:
                super().__init__(name="ipo", score=85.0, passes=True, rating="Strong Buy")

        class FailingScreener(BaseStockScreener):
            @property
            def screener_name(self) -> str:
                return "minervini"

            def get_data_requirements(self, criteria=None) -> DataRequirements:
                return DataRequirements()

            def scan_stock(self, symbol, data, criteria=None) -> ScreenerResult:
                raise RuntimeError("Boom!")

            def calculate_rating(self, score, details) -> str:
                return "Pass"

        registry.register(PassingScreener)
        registry.register(FailingScreener)
        orch = ScanOrchestrator(data_provider=provider, registry=registry)

        result = orch.scan_stock_multi("TEST", ["ipo", "minervini"], composite_method="weighted_average")

        assert result["rating"] == "Error"
        assert result["result_status"] == "error"
        assert "minervini" in result.get("error", "")

    def test_listing_only_rows_remain_visible_below_thirty_bars(self):
        stock_data = _make_stock_data("TEST", n_days=20)
        provider = FakeDataProvider({"TEST": stock_data})
        registry = ScreenerRegistry()

        registry.register(type("FakeIpo", (RecordingScreener,), {
            "__init__": lambda self: RecordingScreener.__init__(self, name="ipo", score=80.0),
        }))
        registry.register(type("FakeMinervini", (RecordingScreener,), {
            "__init__": lambda self: RecordingScreener.__init__(self, name="minervini", score=90.0),
        }))

        orch = ScanOrchestrator(data_provider=provider, registry=registry)
        result = orch.scan_stock_multi("TEST", ["ipo", "minervini"], composite_method="weighted_average")

        assert result["rating"] == "Insufficient Data"
        assert result["composite_score"] is None
        assert result["result_status"] == "insufficient_history"
        assert result["data_status"] == "insufficient_history"
        assert result["scan_mode"] == "listing_only"
        assert result["is_scannable"] is False
        assert result["history_bars"] == 20
        assert result["applicable_screeners"] == []
        assert result["unavailable_screeners"] == ["ipo", "minervini"]
        assert result["price_change_1d"] == 0.0
        assert result["price_sparkline_data"] is None
        assert result["price_trend"] is None
        assert result["rs_sparkline_data"] is None
        assert result["rs_trend"] is None
        assert result["adr_percent"] == 10.0
        assert result["rs_rating_1m"] is None

    def test_young_ipo_insufficient_rows_include_partial_metrics_when_history_allows(self):
        stock_data = _make_stock_data("TEST", n_days=30)
        provider = FakeDataProvider({"TEST": stock_data})
        registry = ScreenerRegistry()

        registry.register(type("FakeMinervini", (RecordingScreener,), {
            "__init__": lambda self: RecordingScreener.__init__(self, name="minervini", score=90.0),
        }))

        orch = ScanOrchestrator(data_provider=provider, registry=registry)
        result = orch.scan_stock_multi("TEST", ["minervini"], composite_method="weighted_average")

        assert result["rating"] == "Insufficient Data"
        assert result["composite_score"] is None
        assert result["scan_mode"] == "ipo_weighted"
        assert result["is_scannable"] is False
        assert len(result["price_sparkline_data"]) == 30
        assert result["price_trend"] == 0
        assert result["price_change_1d"] == 0.0
        assert len(result["rs_sparkline_data"]) == 30
        assert result["rs_trend"] == 0
        assert result["adr_percent"] == 10.0
        assert result["rs_rating_1m"] is None
        assert result["rs_rating"] is None
        assert result["rs_rating_3m"] is None
        assert result["rs_rating_12m"] is None
        assert result["stage"] is None
        assert result["ma_alignment"] is None

    def test_young_ipo_adr_requires_twenty_valid_ohlc_rows(self):
        stock_data = _make_stock_data("TEST", n_days=20)
        stock_data.price_data.iloc[-1, stock_data.price_data.columns.get_loc("High")] = None
        provider = FakeDataProvider({"TEST": stock_data})
        registry = ScreenerRegistry()

        registry.register(type("FakeIpo", (RecordingScreener,), {
            "__init__": lambda self: RecordingScreener.__init__(self, name="ipo", score=90.0),
        }))

        orch = ScanOrchestrator(data_provider=provider, registry=registry)
        result = orch.scan_stock_multi("TEST", ["ipo"], composite_method="weighted_average")

        assert result["adr_percent"] is None

    def test_young_ipo_nan_price_change_stays_null(self):
        stock_data = _make_stock_data("TEST", n_days=20)
        stock_data.price_data.iloc[-1, stock_data.price_data.columns.get_loc("Close")] = None
        provider = FakeDataProvider({"TEST": stock_data})
        registry = ScreenerRegistry()

        registry.register(type("FakeIpo", (RecordingScreener,), {
            "__init__": lambda self: RecordingScreener.__init__(self, name="ipo", score=90.0),
        }))

        orch = ScanOrchestrator(data_provider=provider, registry=registry)
        result = orch.scan_stock_multi("TEST", ["ipo"], composite_method="weighted_average")

        assert result["price_change_1d"] is None

    def test_partial_young_ipo_composite_uses_only_applicable_screeners(self):
        stock_data = _make_stock_data("TEST", n_days=60)
        provider = FakeDataProvider({"TEST": stock_data})
        registry = ScreenerRegistry()

        class FakeIPO(RecordingScreener):
            def __init__(self) -> None:
                super().__init__(
                    name="ipo",
                    score=70.0,
                    passes=True,
                    rating="Buy",
                    details={"ipo_date": "2026-01-02"},
                )

        class FakeMinervini(RecordingScreener):
            def __init__(self) -> None:
                super().__init__(name="minervini", score=95.0, passes=True, rating="Strong Buy")

        registry.register(FakeIPO)
        registry.register(FakeMinervini)
        orch = ScanOrchestrator(data_provider=provider, registry=registry)

        result = orch.scan_stock_multi("TEST", ["ipo", "minervini"], composite_method="weighted_average")

        assert result["result_status"] == "ok"
        assert result["data_status"] == "insufficient_history"
        assert result["scan_mode"] == "ipo_weighted"
        assert result["is_scannable"] is True
        assert result["history_bars"] == 60
        assert result["applicable_screeners"] == ["ipo"]
        assert result["unavailable_screeners"] == ["minervini"]
        assert result["screeners_run"] == ["ipo"]
        assert result["ipo_score"] == 70.0
        assert result["ipo_bonus"] > 0
        assert result["composite_reason"] == "ipo_uplift"
        assert result["composite_score"] > 70.0
        assert len(result["price_sparkline_data"]) == 30
        assert len(result["rs_sparkline_data"]) == 30
        assert result["adr_percent"] == 10.0
        assert result["rs_rating_1m"] is None

    def test_partial_young_ipo_without_strong_ipo_score_gets_no_bonus(self):
        stock_data = _make_stock_data("TEST", n_days=60)
        provider = FakeDataProvider({"TEST": stock_data})
        registry = ScreenerRegistry()

        class FakeIPO(RecordingScreener):
            def __init__(self) -> None:
                super().__init__(name="ipo", score=55.0, passes=False, rating="Watch")

        registry.register(FakeIPO)
        orch = ScanOrchestrator(data_provider=provider, registry=registry)

        result = orch.scan_stock_multi("TEST", ["ipo"], composite_method="weighted_average")

        assert result["scan_mode"] == "ipo_weighted"
        assert result["ipo_bonus"] == 0
        assert result["composite_score"] == 55.0

    def test_ipo_weighted_screener_insufficient_data_degrades_symbol(self):
        stock_data = _make_stock_data("TEST", n_days=210)
        provider = FakeDataProvider({"TEST": stock_data})
        registry = ScreenerRegistry()

        class FakeIPO(RecordingScreener):
            def __init__(self) -> None:
                super().__init__(name="ipo", score=80.0, passes=True, rating="Strong Buy")

        class FakeCustom(RecordingScreener):
            def __init__(self) -> None:
                super().__init__(
                    name="custom",
                    score=0.0,
                    passes=False,
                    rating="Insufficient Data",
                    details={"reason": "missing_fundamentals"},
                )

        registry.register(FakeIPO)
        registry.register(FakeCustom)
        orch = ScanOrchestrator(data_provider=provider, registry=registry)

        result = orch.scan_stock_multi("TEST", ["ipo", "custom"], composite_method="weighted_average")

        assert result["result_status"] == "insufficient_history"
        assert result["rating"] == "Insufficient Data"
        assert result["composite_score"] is None
        assert result["scan_mode"] == "ipo_weighted"
        assert result["is_scannable"] is False
        assert result["applicable_screeners"] == ["ipo"]
        assert result["unavailable_screeners"] == ["custom"]
        assert result["reason"] == (
            "Insufficient data from runnable screeners: custom (missing_fundamentals)"
        )

    def test_mid_history_non_scannable_rows_keep_ipo_weighted_band(self):
        stock_data = _make_stock_data("TEST", n_days=120)
        provider = FakeDataProvider({"TEST": stock_data})
        registry = ScreenerRegistry()

        class FakeMinervini(RecordingScreener):
            def __init__(self) -> None:
                super().__init__(name="minervini", score=95.0, passes=True, rating="Strong Buy")

        registry.register(FakeMinervini)
        orch = ScanOrchestrator(data_provider=provider, registry=registry)

        result = orch.scan_stock_multi("TEST", ["minervini"], composite_method="weighted_average")

        assert result["result_status"] == "insufficient_history"
        assert result["scan_mode"] == "ipo_weighted"
        assert result["is_scannable"] is False
        assert result["history_bars"] == 120
        assert result["unavailable_screeners"] == ["minervini"]

    def test_full_history_non_scannable_rows_keep_full_band(self):
        stock_data = _make_stock_data("TEST", n_days=SETUP_ENGINE_RUNNABLE_BARS)
        provider = FakeDataProvider({"TEST": stock_data})
        registry = ScreenerRegistry()

        class FakeSetupEngine(RecordingScreener):
            def __init__(self) -> None:
                super().__init__(
                    name="setup_engine",
                    score=0.0,
                    passes=False,
                    rating="Insufficient Data",
                    details={"reason": "insufficient_weekly_bars"},
                )

        registry.register(FakeSetupEngine)
        orch = ScanOrchestrator(data_provider=provider, registry=registry)

        result = orch.scan_stock_multi("TEST", ["setup_engine"], composite_method="weighted_average")

        assert result["result_status"] == "insufficient_history"
        assert result["scan_mode"] == "full"
        assert result["is_scannable"] is False
        assert result["history_bars"] == SETUP_ENGINE_RUNNABLE_BARS

    def test_full_history_screener_insufficient_data_degrades_symbol_instead_of_excluding_it(self):
        stock_data = _make_stock_data("TEST", n_days=SETUP_ENGINE_RUNNABLE_BARS)
        provider = FakeDataProvider({"TEST": stock_data})
        registry = ScreenerRegistry()

        class FakeIPO(RecordingScreener):
            def __init__(self) -> None:
                super().__init__(name="ipo", score=85.0, passes=True, rating="Strong Buy")

        class FakeSetupEngine(RecordingScreener):
            def __init__(self) -> None:
                super().__init__(
                    name="setup_engine",
                    score=0.0,
                    passes=False,
                    rating="Insufficient Data",
                    details={"reason": "missing_benchmark_history"},
                )

        registry.register(FakeIPO)
        registry.register(FakeSetupEngine)
        orch = ScanOrchestrator(data_provider=provider, registry=registry)

        result = orch.scan_stock_multi("TEST", ["ipo", "setup_engine"], composite_method="weighted_average")

        assert result["result_status"] == "insufficient_history"
        assert result["rating"] == "Insufficient Data"
        assert result["composite_score"] is None
        assert result["scan_mode"] == "full"
        assert result["is_scannable"] is False
        assert result["applicable_screeners"] == ["ipo"]
        assert result["unavailable_screeners"] == ["setup_engine"]
        assert "setup_engine" in result["reason"]


class TestScanOrchestratorDataFlow:
    def test_materializes_opportunity_projection_after_local_dollar_volume(self):
        """Break caught: persisting a scan row before the opportunity projection is attached."""
        stock_data = _make_stock_data("TEST", n_days=SETUP_ENGINE_RUNNABLE_BARS)
        stock_data.market = "US"
        stock_data.exchange = "NASDAQ"
        stock_data.benchmark_symbol = "SPY"
        stock_data.fundamentals = {
            "avg_volume": 2_000_000,
        }
        stock_data.event_calendar_available = True
        stock_data.rs_source = CanonicalStockRsSource(
            formula_version=BALANCED_RS_FORMULA_VERSION,
            run_id=1,
            universe_size=5000,
            ratings={"rs_rating": 90, "rs_rating_1m": 90, "rs_rating_3m": 85, "rs_rating_12m": 90},
        )
        provider = FakeDataProvider({"TEST": stock_data})
        registry = ScreenerRegistry()

        class FakeMinervini(RecordingScreener):
            def __init__(self) -> None:
                super().__init__(
                    name="minervini",
                    score=90.0,
                    passes=True,
                    details={
                        "stage": 2,
                        "ma_alignment": True,
                    },
                )

        class FakeSetupEngine(RecordingScreener):
            def __init__(self) -> None:
                super().__init__(
                    name="setup_engine",
                    score=90.0,
                    passes=True,
                    details={
                        "setup_engine": {
                            "pattern_primary": "vcp",
                            "bb_squeeze": True,
                            "tight_closes_count": 3,
                            "quiet_days_10d": 3,
                            "volume_vs_50d": 0.7,
                            "rs_vs_spy_65d": 0.08,
                            "rs_line_new_high": True,
                            "rs_line_blue_dot": False,
                            "setup_ready": True,
                            "in_early_zone": True,
                            "extended_from_pivot": False,
                            "explain": {"invalidation_flags": []},
                        }
                    },
                )

        registry.register(FakeMinervini)
        registry.register(FakeSetupEngine)
        orchestrator = ScanOrchestrator(data_provider=provider, registry=registry)

        result = orchestrator.scan_stock_multi(
            "TEST",
            ["minervini", "setup_engine"],
            criteria={
                "setup_engine_parameters": {
                    "volume_vs_50d_max_for_ready": 0.75,
                }
            },
        )

        assert result["avg_dollar_volume"] == 200_000_000
        assert result["correction_survivor"] is True
        assert result["resilience_score"] is not None
        assert result["action_state"] == "setup_ready"
        assert result["opportunity_state"]["metrics"]["volume_dry_up_max"] == 0.75

    def test_policy_error_degrades_one_row_without_turning_scan_into_error(self):
        """Break caught: one policy exception aborting the symbol instead of persisting safe evidence."""
        stock_data = _make_stock_data("TEST", n_days=260)
        stock_data.market = "US"
        stock_data.exchange = "NASDAQ"
        stock_data.benchmark_symbol = "SPY"
        stock_data.fundamentals = {"next_earnings_date": None}
        provider = FakeDataProvider({"TEST": stock_data})
        registry = ScreenerRegistry()
        registry.register(make_fake_screener_class("alpha", 75.0, True))
        def fail_policy(*_args, **_kwargs):
            raise RuntimeError("sensitive policy detail")

        orchestrator = ScanOrchestrator(
            data_provider=provider,
            registry=registry,
            result_assembler=ScanResultAssembler(
                opportunity_projector=fail_policy
            ),
        )

        result = orchestrator.scan_stock_multi("TEST", ["alpha"])

        assert result["result_status"] == "ok"
        assert result["action_state"] == "data_limited"
        assert result["opportunity_state"]["action_reasons"] == [
            "opportunity_policy_error"
        ]
        assert "sensitive policy detail" not in str(result["opportunity_state"])

    def test_insufficient_history_row_has_explicit_data_limited_projection(self):
        """Break caught: persisting an insufficient row without the four-field contract."""
        stock_data = _make_stock_data("TEST", n_days=20)
        stock_data.market = "HK"
        stock_data.exchange = "HKEX"
        stock_data.benchmark_symbol = "^HSI"
        provider = FakeDataProvider({"TEST": stock_data})
        registry = ScreenerRegistry()
        registry.register(make_fake_screener_class("ipo", 75.0, True))
        orchestrator = ScanOrchestrator(data_provider=provider, registry=registry)

        result = orchestrator.scan_stock_multi("TEST", ["ipo"])

        assert result["result_status"] == "insufficient_history"
        assert result["correction_survivor"] is False
        assert result["resilience_score"] is None
        assert result["action_state"] == "data_limited"
        assert result["opportunity_state"]["market"] == "HK"
        assert result["opportunity_state"]["mic"] == "XHKG"

    def test_merged_requirements_request_opportunity_evidence(self):
        stock_data = _make_stock_data("TEST", n_days=260)
        provider = FakeDataProvider({"TEST": stock_data})
        registry = ScreenerRegistry()
        registry.register(make_fake_screener_class("alpha", 75.0, True))
        orch = ScanOrchestrator(data_provider=provider, registry=registry)

        requirements = orch.get_merged_requirements(["alpha"])

        assert requirements.needs_benchmark is True
        assert requirements.needs_event_calendar is True

    def test_pre_merged_requirements_are_upgraded_for_opportunity_evidence(self):
        stock_data = _make_stock_data("TEST", n_days=260)
        provider = FakeDataProvider({"TEST": stock_data})
        registry = ScreenerRegistry()
        registry.register(make_fake_screener_class("alpha", 75.0, True))
        orch = ScanOrchestrator(data_provider=provider, registry=registry)

        orch.scan_stock_multi(
            "TEST",
            ["alpha"],
            composite_method="weighted_average",
            pre_merged_requirements=DataRequirements(needs_benchmark=False),
        )

        assert provider.last_requirements.needs_benchmark is True
        assert provider.last_requirements.needs_event_calendar is True

    def test_merged_requirements_skip_setup_engine_when_disabled(self, monkeypatch):
        class SetupEngine(make_fake_screener_class("setup_engine", 50.0, True)):
            def get_data_requirements(self, criteria=None) -> DataRequirements:
                return DataRequirements(needs_fundamentals=True)

        registry = ScreenerRegistry()
        registry.register(make_fake_screener_class("alpha", 75.0, True))
        registry.register(SetupEngine)
        orch = ScanOrchestrator(data_provider=FakeDataProvider({}), registry=registry)
        names = ["alpha", "setup_engine"]

        monkeypatch.setattr("app.scanners.scan_orchestrator.settings.setup_engine_enabled", False)
        assert orch.get_merged_requirements(names).needs_fundamentals is False
        monkeypatch.setattr("app.scanners.scan_orchestrator.settings.setup_engine_enabled", True)
        assert orch.get_merged_requirements(names).needs_fundamentals is True

    def test_pre_merged_requirements_skip_screener_merge(self):
        class NeedsFundamentals(make_fake_screener_class("alpha", 75.0, True)):
            def get_data_requirements(self, criteria=None) -> DataRequirements:
                return DataRequirements(needs_fundamentals=True)

        provider = FakeDataProvider({"TEST": _make_stock_data("TEST", n_days=260)})
        registry = ScreenerRegistry()
        registry.register(NeedsFundamentals)
        orch = ScanOrchestrator(data_provider=provider, registry=registry)

        orch.scan_stock_multi(
            "TEST",
            ["alpha"],
            pre_merged_requirements=DataRequirements(needs_fundamentals=False),
        )

        assert provider.last_requirements.needs_fundamentals is False

    def test_pre_fetched_data_skips_provider(self):
        """When pre_fetched_data is passed, provider.prepare_data is not called."""
        stock_data = _make_stock_data("TEST", n_days=200)
        provider = FakeDataProvider({"TEST": stock_data})
        registry = ScreenerRegistry()

        cls = make_fake_screener_class("alpha", 75.0, True)
        registry.register(cls)

        orch = ScanOrchestrator(data_provider=provider, registry=registry)

        result = orch.scan_stock_multi(
            "TEST", ["alpha"],
            composite_method="weighted_average",
            pre_fetched_data=stock_data,
        )

        assert provider.prepare_data_called is False
        assert result["composite_score"] == 75.0


def test_setup_engine_history_counts_a_local_holiday_week_as_complete():
    # 259 bars ending Thursday 2026-03-19: 51 full weeks plus Mon-Thu of the
    # week Japan closes Friday for the Vernal Equinox. NYSE trades that Friday.
    index = pd.bdate_range(end="2026-03-19", periods=259)
    price_data = pd.DataFrame(
        {"Open": 100.0, "High": 101.0, "Low": 99.0, "Close": 100.0, "Volume": 1_000.0},
        index=index,
    )

    def stock(market: str) -> StockData:
        return StockData(
            symbol="7203",
            price_data=price_data,
            benchmark_data=pd.DataFrame(),
            market=market,
        )

    assert _setup_engine_has_history(stock("JP")) is True
    assert _setup_engine_has_history(stock("US")) is False

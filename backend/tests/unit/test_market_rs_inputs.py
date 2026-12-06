from datetime import date

import pytest

from app.config import settings
from app.models.stock import StockPrice
from app.services.market_rs_inputs import (
    MarketRsInputLoader,
    MarketRsInputUnavailable,
)
from app.services.point_in_time_universe_service import (
    PointInTimeUniverse,
    PointInTimeUniverseUnavailable,
)

ANCHORS = {
    0: date(2026, 4, 10),
    1: date(2026, 4, 9),
    5: date(2026, 4, 3),
    21: date(2026, 3, 10),
    63: date(2026, 1, 9),
    126: date(2025, 10, 10),
    189: date(2025, 7, 11),
    252: date(2025, 4, 10),
}


class _UniverseStub:
    def __init__(self, symbols):
        self.symbols = tuple(symbols)

    def resolve(self, _db, *, market, as_of_date):
        return PointInTimeUniverse(
            market=market,
            as_of_date=as_of_date,
            symbols=self.symbols,
            universe_hash="u" * 64,
        )


class _CalendarStub:
    @staticmethod
    def session_anchors(_market, _as_of_date, *, offsets):
        assert set(offsets) == {1, 5, 21, 63, 126, 189, 252}
        return dict(ANCHORS)

    @staticmethod
    def calendar_metadata(market):
        return {
            "market": market,
            "calendar_id": "XNYS",
            "provider_calendar_id": "XNYS",
            "calendar_provider": "exchange_calendars",
        }


class _CalendarWithMetadata(_CalendarStub):
    @staticmethod
    def calendar_metadata(market):
        return {
            "market": market,
            "calendar_id": "XTKS",
            "provider_calendar_id": "JPX",
            "calendar_provider": "pandas_market_calendars",
        }


class _BenchmarkRegistryStub:
    def __init__(self, candidates=("SPY",)):
        self.candidates = list(candidates)

    @staticmethod
    def normalize_market(market):
        return market.upper()

    def get_candidate_symbols(self, _market):
        return list(self.candidates)

    def get_primary_symbol(self, _market):
        return self.candidates[0]


def _loader(symbols, *, candidates=("SPY",)):
    return MarketRsInputLoader(
        point_in_time_universe=_UniverseStub(symbols),
        market_calendar=_CalendarStub(),
        benchmark_registry=_BenchmarkRegistryStub(candidates),
    )


def _price(symbol, offset, *, adjusted, close=None):
    return StockPrice(
        symbol=symbol,
        date=ANCHORS[offset],
        adj_close=adjusted,
        close=adjusted if close is None else close,
    )


def _complete_rows(symbol, values, *, close_multiplier=1.0):
    return [
        _price(
            symbol,
            offset,
            adjusted=values[offset],
            close=values[offset] * close_multiplier,
        )
        for offset in ANCHORS
    ]


def test_load_uses_adjusted_prices_and_excludes_only_insufficient_history(db_session):
    db_session.add_all(
        [
            *_complete_rows(
                "AAA",
                {
                    0: 120.0,
                    1: 115.0,
                    5: 112.0,
                    21: 100.0,
                    63: 90.0,
                    126: 80.0,
                    189: 70.0,
                    252: 60.0,
                },
                close_multiplier=10.0,
            ),
            *_complete_rows(
                "BBB",
                {
                    0: 90.0,
                    1: 88.0,
                    5: 85.0,
                    21: 80.0,
                    63: 75.0,
                    126: 70.0,
                    189: 65.0,
                    252: 60.0,
                },
            ),
            *[
                _price("YOUNG", offset, adjusted=50.0)
                for offset in ANCHORS
                if offset != 252
            ],
            *_complete_rows(
                "SPY",
                {
                    0: 110.0,
                    1: 108.0,
                    5: 105.0,
                    21: 100.0,
                    63: 100.0,
                    126: 100.0,
                    189: 100.0,
                    252: 100.0,
                },
            ),
        ]
    )
    db_session.commit()

    inputs = _loader(("AAA", "BBB", "YOUNG")).load(
        db_session, market="US", as_of_date=ANCHORS[0]
    )

    assert inputs.benchmark_symbol == "SPY"
    assert inputs.expected_symbols == ("AAA", "BBB", "YOUNG")
    assert set(inputs.excess_returns_by_symbol) == {"AAA", "BBB"}
    assert inputs.exclusions == {"YOUNG": "missing_adjusted_252_session_anchor"}
    assert inputs.current_price_coverage == pytest.approx(1.0)
    assert inputs.excess_returns_by_symbol["AAA"]["1d"] == pytest.approx(
        (120.0 / 115.0 - 1.0) - (110.0 / 108.0 - 1.0)
    )
    assert inputs.excess_returns_by_symbol["AAA"]["1w"] == pytest.approx(
        (120.0 / 112.0 - 1.0) - (110.0 / 105.0 - 1.0)
    )
    assert inputs.excess_returns_by_symbol["AAA"]["1m"] == pytest.approx(
        (120.0 / 100.0 - 1.0) - (110.0 / 100.0 - 1.0)
    )


def test_load_chooses_first_complete_benchmark_candidate(db_session):
    db_session.add_all(
        [
            *_complete_rows("AAA", {offset: 100.0 + offset for offset in ANCHORS}),
            *[
                _price("SPY", offset, adjusted=100.0)
                for offset in ANCHORS
                if offset != 252
            ],
            *_complete_rows("VTI", {offset: 100.0 for offset in ANCHORS}),
        ]
    )
    db_session.commit()

    inputs = _loader(("AAA",), candidates=("SPY", "VTI")).load(
        db_session, market="US", as_of_date=ANCHORS[0]
    )

    assert inputs.benchmark_symbol == "VTI"


def test_load_fails_when_no_benchmark_has_every_exact_anchor(db_session):
    db_session.add_all(
        [
            *_complete_rows("AAA", {offset: 100.0 for offset in ANCHORS}),
            *[
                _price("SPY", offset, adjusted=100.0)
                for offset in ANCHORS
                if offset != 252
            ],
        ]
    )
    db_session.commit()

    with pytest.raises(MarketRsInputUnavailable) as exc_info:
        _loader(("AAA",)).load(db_session, market="US", as_of_date=ANCHORS[0])

    assert exc_info.value.reason_code == "benchmark_adjusted_anchor_missing"
    assert exc_info.value.benchmark_symbol == "SPY"
    assert exc_info.value.expected_symbol_count == 1
    assert exc_info.value.diagnostics["calendar_metadata"] == {
        "market": "US",
        "calendar_id": "XNYS",
        "provider_calendar_id": "XNYS",
        "calendar_provider": "exchange_calendars",
    }


def test_missing_benchmark_anchor_reports_price_backed_calendar_diagnostics(
    db_session,
):
    db_session.add_all(
        [
            *_complete_rows("AAA", {offset: 100.0 for offset in ANCHORS}),
            *[
                _price("^N225", offset, adjusted=100.0)
                for offset in ANCHORS
                if offset != 21
            ],
        ]
    )
    db_session.commit()
    loader = MarketRsInputLoader(
        point_in_time_universe=_UniverseStub(("AAA",)),
        market_calendar=_CalendarWithMetadata(),
        benchmark_registry=_BenchmarkRegistryStub(candidates=("^N225",)),
    )

    with pytest.raises(MarketRsInputUnavailable) as exc_info:
        loader.load(db_session, market="JP", as_of_date=ANCHORS[0])

    assert str(exc_info.value) == (
        "No JP benchmark has every exact RS session anchor "
        f"(^N225 missing {ANCHORS[21].isoformat()})"
    )
    diagnostics = exc_info.value.diagnostics
    assert diagnostics["missing_anchor_dates"] == {"^N225": [ANCHORS[21].isoformat()]}
    assert diagnostics["benchmark_anchor_price_coverage"]["^N225"] == pytest.approx(
        7 / 8
    )
    assert diagnostics["calendar_metadata"] == {
        "market": "JP",
        "calendar_id": "XTKS",
        "provider_calendar_id": "JPX",
        "calendar_provider": "pandas_market_calendars",
    }


def test_load_fails_when_current_price_coverage_is_below_ninety_percent(db_session):
    symbols = tuple(f"S{index}" for index in range(10))
    db_session.add_all(
        [
            *[_price(symbol, 0, adjusted=100.0) for symbol in symbols[:8]],
            *_complete_rows("SPY", {offset: 100.0 for offset in ANCHORS}),
        ]
    )
    db_session.commit()

    with pytest.raises(MarketRsInputUnavailable) as exc_info:
        _loader(symbols).load(db_session, market="US", as_of_date=ANCHORS[0])

    assert (
        exc_info.value.reason_code == "current_adjusted_price_coverage_below_threshold"
    )
    assert exc_info.value.diagnostics["current_price_coverage"] == pytest.approx(0.8)


def test_load_leaves_dormant_symbols_out_of_coverage(db_session):
    # 89 current, 1 one session behind, 3 dormant (history ends a month ago),
    # 1 never priced (a small share, so it leaves too), and 1 priced three
    # sessions ago, between the sampled anchors (a short gap still counts).
    current = [f"S{index}" for index in range(89)]
    dormant = ["D0", "D1", "D2"]
    symbols = (*current, "BEHIND", *dormant, "NEVER", "GAP")
    db_session.add_all(
        [
            *[_price(symbol, 0, adjusted=100.0) for symbol in current],
            _price("BEHIND", 1, adjusted=100.0),
            *[_price(symbol, 21, adjusted=100.0) for symbol in dormant],
            _price("GAP", 21, adjusted=100.0),
            StockPrice(symbol="GAP", date=date(2026, 4, 7), adj_close=100.0, close=100.0),
            *_complete_rows("SPY", {offset: 100.0 for offset in ANCHORS}),
        ]
    )
    db_session.commit()

    inputs = _loader(symbols).load(db_session, market="US", as_of_date=ANCHORS[0])

    # 89 of 91 (BEHIND and GAP missing), not 89 of 95.
    assert inputs.current_price_coverage == pytest.approx(89 / 91)


def test_load_leaves_dormant_symbols_without_anchor_prices_out_of_coverage(db_session):
    # Dormant histories that end before the 252-session anchor, or between two
    # sampled anchors, have no anchor price at all; they are still dormant.
    current = [f"S{index}" for index in range(86)]
    behind = [f"B{index}" for index in range(8)]
    db_session.add_all(
        [
            *[_price(symbol, 0, adjusted=100.0) for symbol in current],
            *[_price(symbol, 1, adjusted=100.0) for symbol in behind],
            *[
                StockPrice(symbol=symbol, date=last, adj_close=100.0, close=100.0)
                for symbol, last in {
                    "OLD0": date(2024, 1, 2),
                    "OLD1": date(2023, 6, 1),
                    "BETWEEN0": date(2026, 2, 16),
                    "BETWEEN1": date(2025, 12, 1),
                }.items()
            ],
            *_complete_rows("SPY", {offset: 100.0 for offset in ANCHORS}),
        ]
    )
    db_session.commit()

    inputs = _loader(
        (*current, *behind, "OLD0", "OLD1", "BETWEEN0", "BETWEEN1")
    ).load(db_session, market="US", as_of_date=ANCHORS[0])

    # 86 of 94, not 86 of 98 (87.8%, below the 90% US threshold).
    assert inputs.current_price_coverage == pytest.approx(86 / 94)


def test_load_leaves_never_priced_symbols_out_of_coverage(db_session):
    # CN on 2026-12-04: ~5% of the universe are delisted codes with no price
    # rows at all, and a BJSE outage cost another ~6%; together they sank
    # coverage to 88.6% although 93% of priceable symbols were current.
    current = [f"S{index}" for index in range(93)]
    behind = [f"B{index}" for index in range(5)]
    never = ["N0", "N1", "N2", "N3"]
    db_session.add_all(
        [
            *[_price(symbol, 0, adjusted=100.0) for symbol in current],
            *[_price(symbol, 1, adjusted=100.0) for symbol in behind],
            *_complete_rows("SPY", {offset: 100.0 for offset in ANCHORS}),
        ]
    )
    db_session.commit()

    inputs = _loader((*current, *behind, *never)).load(
        db_session, market="US", as_of_date=ANCHORS[0]
    )

    # 93 of 98, not 93 of 102.
    assert inputs.current_price_coverage == pytest.approx(93 / 98)


def test_load_counts_symbols_with_only_invalid_stored_prices(db_session):
    # Rows without a usable adjusted close are a data problem, not a delisting:
    # those symbols keep counting as missing current prices.
    current = [f"S{index}" for index in range(86)]
    behind = [f"B{index}" for index in range(8)]
    invalid = [f"X{index}" for index in range(6)]
    db_session.add_all(
        [
            *[_price(symbol, 0, adjusted=100.0) for symbol in current],
            *[_price(symbol, 1, adjusted=100.0) for symbol in behind],
            *[_price(symbol, 0, adjusted=None, close=100.0) for symbol in invalid],
            *_complete_rows("SPY", {offset: 100.0 for offset in ANCHORS}),
        ]
    )
    db_session.commit()

    with pytest.raises(MarketRsInputUnavailable) as exc_info:
        _loader((*current, *behind, *invalid)).load(
            db_session, market="US", as_of_date=ANCHORS[0]
        )

    diagnostics = exc_info.value.diagnostics
    assert diagnostics["current_price_coverage"] == pytest.approx(0.86)
    assert diagnostics["never_priced_symbol_count"] == 0


def test_load_counts_never_priced_symbols_beyond_the_share_cap(db_session):
    # A fifth of the universe without a single row is a failed fetch or a lost
    # bundle, not delistings: those symbols keep counting as missing.
    symbols = tuple(f"S{index}" for index in range(10))
    db_session.add_all(
        [
            *[_price(symbol, 0, adjusted=100.0) for symbol in symbols[:8]],
            *_complete_rows("SPY", {offset: 100.0 for offset in ANCHORS}),
        ]
    )
    db_session.commit()

    with pytest.raises(MarketRsInputUnavailable) as exc_info:
        _loader(symbols).load(db_session, market="US", as_of_date=ANCHORS[0])

    diagnostics = exc_info.value.diagnostics
    assert diagnostics["current_price_coverage"] == pytest.approx(0.8)
    assert diagnostics["never_priced_symbol_count"] == 2
    assert diagnostics["never_priced_excluded"] is False


def test_load_counts_dormant_symbols_beyond_the_share_cap(db_session):
    # Half the universe stops a month ago: a stale bundle or an outage, not delistings.
    current = [f"S{index}" for index in range(10)]
    stale = [f"D{index}" for index in range(10)]
    db_session.add_all(
        [
            *[_price(symbol, 0, adjusted=100.0) for symbol in current],
            *[_price(symbol, 21, adjusted=100.0) for symbol in stale],
            *_complete_rows("SPY", {offset: 100.0 for offset in ANCHORS}),
        ]
    )
    db_session.commit()

    with pytest.raises(MarketRsInputUnavailable) as exc_info:
        _loader((*current, *stale)).load(db_session, market="US", as_of_date=ANCHORS[0])

    diagnostics = exc_info.value.diagnostics
    assert diagnostics["current_price_coverage"] == pytest.approx(0.5)
    assert diagnostics["dormant_symbol_count"] == 10
    assert diagnostics["dormant_excluded"] is False


def test_load_allows_ca_current_price_coverage_matching_configured_policy(
    db_session,
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(settings, "market_rs_min_current_price_coverage_ca", 0.70)
    symbols = tuple(f"S{index}" for index in range(20))
    db_session.add_all(
        [
            *[_price(symbol, 0, adjusted=100.0) for symbol in symbols[:15]],
            *_complete_rows("^GSPTSE", {offset: 100.0 for offset in ANCHORS}),
        ]
    )
    db_session.commit()

    inputs = _loader(symbols, candidates=("^GSPTSE",)).load(
        db_session, market="CA", as_of_date=ANCHORS[0]
    )

    assert inputs.current_price_coverage == pytest.approx(0.75)
    assert set(inputs.exclusions) == set(symbols)


@pytest.mark.parametrize(
    ("market", "benchmark", "covered_count", "symbol_count", "expected_coverage"),
    [
        ("HK", "^HSI", 76, 100, 0.76),
        ("IN", "^NSEI", 49, 100, 0.49),
        ("MY", "^KLSE", 87, 100, 0.87),
        ("SG", "^STI", 58, 100, 0.58),
        ("TW", "^TWII", 55, 100, 0.55),
    ],
)
def test_load_allows_static_asia_current_price_coverage_actuals(
    db_session,
    market,
    benchmark,
    covered_count,
    symbol_count,
    expected_coverage,
):
    symbols = tuple(f"S{index}" for index in range(symbol_count))
    db_session.add_all(
        [
            *[_price(symbol, 0, adjusted=100.0) for symbol in symbols[:covered_count]],
            *_complete_rows(benchmark, {offset: 100.0 for offset in ANCHORS}),
        ]
    )
    db_session.commit()

    inputs = _loader(symbols, candidates=(benchmark,)).load(
        db_session, market=market, as_of_date=ANCHORS[0]
    )

    assert inputs.current_price_coverage == pytest.approx(expected_coverage)
    assert set(inputs.exclusions) == set(symbols)


def test_load_allows_de_static_current_price_coverage_actual(db_session):
    symbols = tuple(f"S{index}" for index in range(101))
    db_session.add_all(
        [
            *[_price(symbol, 0, adjusted=100.0) for symbol in symbols[:90]],
            *_complete_rows("^GDAXI", {offset: 100.0 for offset in ANCHORS}),
        ]
    )
    db_session.commit()

    inputs = _loader(symbols, candidates=("^GDAXI",)).load(
        db_session, market="DE", as_of_date=ANCHORS[0]
    )

    assert inputs.current_price_coverage == pytest.approx(90 / 101)
    assert set(inputs.exclusions) == set(symbols)


def test_load_uses_configured_market_specific_current_price_threshold(
    db_session,
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(settings, "market_rs_min_current_price_coverage_ca", 0.80)
    symbols = tuple(f"S{index}" for index in range(20))
    db_session.add_all(
        [
            *[_price(symbol, 0, adjusted=100.0) for symbol in symbols[:15]],
            *_complete_rows("^GSPTSE", {offset: 100.0 for offset in ANCHORS}),
        ]
    )
    db_session.commit()

    with pytest.raises(MarketRsInputUnavailable) as exc_info:
        _loader(symbols, candidates=("^GSPTSE",)).load(
            db_session, market="CA", as_of_date=ANCHORS[0]
        )

    assert (
        exc_info.value.reason_code == "current_adjusted_price_coverage_below_threshold"
    )
    assert exc_info.value.diagnostics["current_price_coverage"] == pytest.approx(0.75)
    assert exc_info.value.diagnostics[
        "minimum_current_price_coverage"
    ] == pytest.approx(0.80)


def test_load_translates_unavailable_historical_universe_to_input_failure(db_session):
    class _UnavailableUniverse:
        @staticmethod
        def resolve(_db, *, market, as_of_date):
            raise PointInTimeUniverseUnavailable(
                f"{market} historical universe for {as_of_date} is incomplete"
            )

    loader = MarketRsInputLoader(
        point_in_time_universe=_UnavailableUniverse(),
        market_calendar=_CalendarStub(),
        benchmark_registry=_BenchmarkRegistryStub(),
    )

    with pytest.raises(MarketRsInputUnavailable) as exc_info:
        loader.load(db_session, market="US", as_of_date=ANCHORS[0])

    assert exc_info.value.reason_code == "point_in_time_universe_unavailable"
    assert exc_info.value.diagnostics == {
        "error": "US historical universe for 2026-04-10 is incomplete"
    }


def _rows_without(symbol, missing_offsets):
    return [
        _price(symbol, offset, adjusted=100.0 + offset)
        for offset in ANCHORS
        if offset not in missing_offsets
    ]


def test_load_measures_interior_anchor_gaps_without_failing(db_session):
    # #539: fresh current prices and long history, but one interior anchor
    # session (the 21-session one) is missing for most of the market. The
    # loader still ranks the rest (live RS stays partial); static publication
    # enforces the limit.
    db_session.add_all(
        [
            *_complete_rows("SPY", {offset: 100.0 + offset for offset in ANCHORS}),
            *_complete_rows("AAA", {offset: 100.0 + offset for offset in ANCHORS}),
            *_rows_without("BBB", {21}),
            *_rows_without("CCC", {21}),
            *_rows_without("DDD", {21}),
        ]
    )
    db_session.flush()

    inputs = _loader(["AAA", "BBB", "CCC", "DDD"]).load(
        db_session, market="AU", as_of_date=ANCHORS[0]
    )

    assert set(inputs.excess_returns_by_symbol) == {"AAA"}
    assert inputs.history_gaps == {
        "symbol_count": 3,
        "share": 0.75,
        "count_by_anchor": {"2026-03-10": 3},
        "samples": ["BBB", "CCC", "DDD"],
        "current_prices_available": 4,
    }


def test_load_keeps_short_histories_out_of_the_anchor_gap_guard(db_session):
    # New listings start after the old anchors: an expected exclusion, not a gap.
    db_session.add_all(
        [
            *_complete_rows("SPY", {offset: 100.0 + offset for offset in ANCHORS}),
            *_complete_rows("AAA", {offset: 100.0 + offset for offset in ANCHORS}),
            *_rows_without("BBB", {21, 63, 126, 189, 252}),
            *_rows_without("CCC", {21, 63, 126, 189, 252}),
        ]
    )
    db_session.flush()

    inputs = _loader(["AAA", "BBB", "CCC"]).load(
        db_session, market="AU", as_of_date=ANCHORS[0]
    )

    assert set(inputs.excess_returns_by_symbol) == {"AAA"}
    assert inputs.exclusions == {
        "BBB": "missing_adjusted_21_session_anchor",
        "CCC": "missing_adjusted_21_session_anchor",
    }
    assert inputs.history_gaps["symbol_count"] == 0


def _young_rows(symbol, offsets, *, current):
    return [
        _price(symbol, offset, adjusted=current if offset == 0 else 100.0)
        for offset in offsets
    ]


def test_load_classifies_young_gap_and_too_new_listings_without_changing_exclusions(
    db_session,
):
    # Ten symbols, one without a current price, keep US coverage at the 90% floor.
    eligible = ("AAA", "BBB", "CCC", "DDD", "EEE", "FFF", "GGG")
    db_session.add_all(
        [
            *[
                _price("SPY", offset, adjusted=105.0 if offset == 0 else 100.0)
                for offset in ANCHORS
            ],
            *[
                row
                for symbol in eligible
                for row in _complete_rows(symbol, {offset: 100.0 + offset for offset in ANCHORS})
            ],
            *_young_rows("YNG", (0, 1, 5, 21, 63), current=110.0),
            *_rows_without("GAP", {63}),
            *_young_rows("NEW", (0,), current=110.0),
            *_rows_without("NOCUR", {0}),
        ]
    )
    db_session.commit()

    inputs = _loader((*eligible, "YNG", "GAP", "NEW", "NOCUR")).load(
        db_session, market="US", as_of_date=ANCHORS[0]
    )

    assert set(inputs.excess_returns_by_symbol) == set(eligible)
    assert inputs.exclusions == {
        "YNG": "missing_adjusted_126_session_anchor",
        "GAP": "missing_adjusted_63_session_anchor",
        "NEW": "missing_adjusted_1_session_anchor",
        "NOCUR": "missing_adjusted_current_session_anchor",
    }
    assert inputs.history_gaps == {
        "symbol_count": 1,
        "share": pytest.approx(1 / 10),
        "count_by_anchor": {"2026-01-09": 1},
        "samples": ["GAP"],
        "current_prices_available": 10,
    }
    assert inputs.current_price_coverage == pytest.approx(10 / 11)
    assert inputs.young_excess_returns_by_symbol == {
        "YNG": {
            "1d": pytest.approx(0.05),
            "1w": pytest.approx(0.05),
            "1m": pytest.approx(0.05),
            "3m": pytest.approx(0.05),
        }
    }


def test_load_keeps_a_broken_anchor_date_row_out_of_both_young_and_gap_buckets(
    db_session,
):
    # Y2's first row sits on the 126 anchor date with an invalid price: today
    # it is neither a gap (first < anchor) nor rateable, and that stays so.
    db_session.add_all(
        [
            *_complete_rows("SPY", {offset: 100.0 for offset in ANCHORS}),
            *_complete_rows("AAA", {offset: 100.0 + offset for offset in ANCHORS}),
            *_young_rows("Y2", (0, 1, 5, 21, 63), current=110.0),
            _price("Y2", 126, adjusted=float("inf")),
        ]
    )
    db_session.commit()

    inputs = _loader(("AAA", "Y2")).load(db_session, market="US", as_of_date=ANCHORS[0])

    assert inputs.exclusions == {"Y2": "missing_adjusted_126_session_anchor"}
    assert inputs.young_excess_returns_by_symbol == {}
    assert inputs.history_gaps["symbol_count"] == 0
    assert inputs.history_gaps["samples"] == []


def test_load_does_not_treat_infinite_adjusted_price_as_dormant(db_session):
    # A symbol whose only historical row has +Inf adjusted close must stay in
    # the coverage denominator rather than being excluded as dormant.
    current = [f"S{i}" for i in range(35)]
    behind = [f"B{i}" for i in range(3)]
    symbols = (*current, *behind, "OLD", "INF")
    db_session.add_all(
        [
            *_complete_rows("SPY", {offset: 100.0 for offset in ANCHORS}),
            *[_price(symbol, 0, adjusted=100.0) for symbol in current],
            *[_price(symbol, 1, adjusted=100.0) for symbol in behind],
            StockPrice(symbol="OLD", date=date(2024, 1, 2), adj_close=100.0, close=100.0),
            StockPrice(symbol="INF", date=date(2024, 1, 2), adj_close=float("inf"), close=100.0),
        ]
    )
    db_session.commit()

    with pytest.raises(MarketRsInputUnavailable) as exc_info:
        _loader(symbols).load(db_session, market="US", as_of_date=ANCHORS[0])

    assert exc_info.value.reason_code == "current_adjusted_price_coverage_below_threshold"
    assert exc_info.value.diagnostics["dormant_symbol_count"] == 1
    assert exc_info.value.diagnostics["current_price_coverage"] == pytest.approx(35 / 39)

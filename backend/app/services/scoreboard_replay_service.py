"""Replay price-only preset screens into scoreboard ledger days, point in time.

For session D of a market, the screeners a preset needs score prices cut at D with RS
from D's Market RS run (``backtest_replay_service.score_runs``). Each result becomes
the scan row the static site would publish, and today's preset definitions are matched
against those rows. A replayed day rests on D's close, so it is published at that close
and its picks enter at the next session's open, as a live day's do.

It reads the database and never writes to it or reaches a provider.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from types import SimpleNamespace
from typing import Any

from sqlalchemy.orm import Session

from app.contracts.filter_expression import expression_from_payload
from app.domain.scanning.filter_expression_evaluator import evaluate_expression
from app.infra.db.repositories.feature_store_repo import _map_feature_to_scan_result
from app.scripts.scoreboard_ledger import LedgerDay, Origin, PresetMatch, definition_hash
from app.services.backtest_replay_service import _runs_to_replay, minervini_orchestrator, score_runs
from app.services.market_calendar_service import MarketCalendarService
from app.services.preset_screens import PRESET_SCREENS, resolve_preset_screens_for_defaults
from app.services.static_scan_bundle_exporter import StaticScanBundleExporter

_MINERVINI = frozenset({"minervini"})
_WITH_SETUP_ENGINE = frozenset({"minervini", "setup_engine"})

# Each replayable preset and the screeners whose fields its filters read. The others need
# what a replay cannot cut at D: canslim, growth and kell_growth read EPS or sales growth,
# ipo its IPO score, leaders_in_leading_groups group ranks, correction_survivors
# opportunity state, and vol_break five years of prices.
REPLAY_PRESETS: dict[str, frozenset[str]] = {
    **dict.fromkeys(
        (
            "minervini", "vcp", "blue_dot_leaders", "episodic_pivot", "momentum", "rs_power", "new_highs",
            "tight", "pocket_pivot", "power_trend", "gainers_4pct", "movers_9m", "movers_20_weekly", "club_97",
        ),
        _MINERVINI,
    ),
    **dict.fromkeys(
        (
            "accumulation", "se_cup_handle", "se_double_bottom", "se_high_tight_flag", "se_first_pullback",
            "se_three_weeks_tight", "se_nr7_inside_day",
        ),
        _WITH_SETUP_ENGINE,
    ),
}


@dataclass(frozen=True)
class ReplayedSession:
    as_of_date: date
    scored: int
    errors: int
    seconds: float
    failure: str | None
    # None when the session failed, so nothing may be written for it.
    day: LedgerDay | None


def _scan_row(result: Mapping[str, Any]) -> dict[str, Any]:
    """The static site's row for a result, built as a feature-store row with no
    universe or fundamentals join. Its RS line fields fall back to the result's own."""
    feature = SimpleNamespace(
        symbol=result["symbol"],
        details_json=dict(result),
        composite_score=result.get("composite_score"),
        overall_rating=None,
        rs_line_new_high=None,
        rs_line_new_high_before_price=None,
        rs_line_blue_dot_recent=None,
        rs_line_new_high_date=None,
    )
    return StaticScanBundleExporter.serialize_scan_row(
        _map_feature_to_scan_result(feature, {}, False, include_setup_payload=False)
    )


def replay_presets(screeners: Collection[str]) -> frozenset[str]:
    """The replayable presets whose screeners all run in ``screeners``."""
    return frozenset(preset for preset, needed in REPLAY_PRESETS.items() if needed <= set(screeners))


def preset_matches(
    results: Iterable[Mapping[str, Any]], market: str, screeners: Collection[str]
) -> dict[str, PresetMatch]:
    """Today's definition and matching symbols of every replayable preset whose screeners all ran."""
    rows = [_scan_row(result) for result in results]
    StaticScanBundleExporter.annotate_percentile_ranks(rows)
    presets = resolve_preset_screens_for_defaults(
        PRESET_SCREENS, StaticScanBundleExporter.resolve_static_default_filters(market)
    )
    replayed = replay_presets(screeners)
    matches = {}
    for preset in presets:
        if preset["id"] not in replayed:
            continue
        expression = expression_from_payload(preset["filter_expression"])
        matches[preset["id"]] = PresetMatch(
            definition_hash(preset["filter_expression"]),
            tuple(sorted(row["symbol"] for row in rows if evaluate_expression(row, expression))),
        )
    return matches


def replay_days(
    session_factory: Callable[[], Session],
    market: str,
    *,
    start: date | None,
    end: date | None,
    screeners: Sequence[str],
    skip: Collection[date] = (),
    calendar: MarketCalendarService | None = None,
) -> Iterator[ReplayedSession]:
    """Replay every session in [start, end] with a completed Market RS run, oldest first,
    except the dates in ``skip``. Funds and young stocks the run only placed are scored,
    because the site's screens list them."""
    calendar = calendar or MarketCalendarService()
    db = session_factory()
    try:
        runs = [
            run
            for run in _runs_to_replay(db, market, start=start, end=end, skip_existing=False)
            if run[0] not in skip
        ]
        for session in score_runs(
            session_factory, db, market, runs, orchestrator=minervini_orchestrator(), screeners=screeners, site_universe=True
        ):
            # A disabled screener is dropped without an error, which would write its presets empty.
            missing = [
                name
                for name in screeners
                if session.results and not any(name in result.get("screeners_run", ()) for result in session.results)
            ]
            failure = (
                session.failure
                or (None if session.results else "no symbol scored")
                or (f"{', '.join(missing)} did not run" if missing else None)
            )
            day = None if failure else LedgerDay(
                as_of_date=session.as_of_date,
                published_at=calendar.session_close(market, session.as_of_date),
                origin=Origin.REPLAY,
                presets=preset_matches(session.results, market, screeners),
            )
            yield ReplayedSession(
                as_of_date=session.as_of_date,
                scored=len(session.results),
                errors=session.errors,
                seconds=session.seconds,
                failure=failure,
                day=day,
            )
    finally:
        db.close()

"""Canonical market-calendar facts and stored earnings observations (read-only)."""

from __future__ import annotations

import logging
from datetime import datetime
from typing import TYPE_CHECKING, Any

from app.models.stock import StockFundamental
from app.services import yahoo_earnings_calendar

from ..models import EarningsLookupArgs, MarketCalendarStatusArgs, ToolEnvelope
from .envelope import InvalidToolArguments, ToolSourceUnavailable, citation, envelope, facts_from


if TYPE_CHECKING:
    from ..market_copilot import MarketCopilotService


logger = logging.getLogger(__name__)


# Names reported next to the stored observation. They identify the canonical
# modules to a consumer; neither module exports a source constant, so the values
# are literals here and have to be kept in step with the module names.
EARNINGS_SOURCE = "xang_yahoo_calendar"
_CALENDAR_SOURCE = "xang_market_calendar_service"


def _calendar_error(market: str, exc: BaseException) -> ToolSourceUnavailable:
    """Log the cause and report the one calendar failure code."""
    # The message is written for the caller; the cause belongs in the log,
    # otherwise an expired calendar and a missing data root look identical.
    logger.warning(
        "calendar lookup failed for %s: %s",
        market,
        type(exc).__name__,
        exc_info=True,
    )
    return ToolSourceUnavailable(
        "calendar_unavailable",
        "The canonical market calendar could not answer for this market.",
    )


def market_calendar_status(
    copilot: MarketCopilotService, args: MarketCalendarStatusArgs
) -> ToolEnvelope:
    """Return the canonical calendar facts the run-freshness check needs.

    ``last_completed_trading_day`` is the day a published run must carry: a
    run is published after the close, so while a session is running the
    newest run that can exist belongs to the previous session. Judging
    freshness against anything later would call that run stale for the whole
    session. ``is_market_open`` answers "a session is running now" for
    consumers that need it; it does not change what counts as fresh.
    """

    # Resolving the calendar is a lookup of its own: the process-scoped
    # service builds the coverage registry on first use, and a malformed
    # manifest raises CalendarManifestError - a ValueError. It must not be
    # reported as a bad market, so it is guarded separately.
    try:
        calendar = copilot._calendar()
    except Exception as exc:  # noqa: BLE001 - provider/catalog drift
        raise _calendar_error(args.market, exc) from exc

    try:
        market = calendar.normalize_market(args.market)
    except ValueError as exc:
        raise InvalidToolArguments(f"Unsupported market: {args.market}") from exc
    except Exception as exc:  # noqa: BLE001 - provider/catalog drift
        raise _calendar_error(args.market, exc) from exc

    now = copilot._now()
    try:
        market_now = calendar.market_now(market, now=now)
        market_date = market_now.date()
        is_trading_day = bool(calendar.is_trading_day(market, market_date))
        last_completed = calendar.last_completed_trading_day(market, now=now)
        market_timezone = str(calendar.market_timezone(market))
        is_open = bool(calendar.is_market_open(market, now=now))
    except Exception as exc:  # noqa: BLE001 - missing coverage, provider drift
        raise _calendar_error(market, exc) from exc

    if is_open:
        summary = (
            f"{market} is in session on {market_date.isoformat()}; the last completed "
            f"session is {last_completed.isoformat()}."
        )
    elif is_trading_day:
        summary = (
            f"{market} has a session on {market_date.isoformat()} that is not open now; "
            f"the last completed session is {last_completed.isoformat()}."
        )
    else:
        summary = (
            f"{market} has no session on {market_date.isoformat()}; the last completed "
            f"session is {last_completed.isoformat()}."
        )

    payload = {
        "market": market,
        "market_timezone": market_timezone,
        "market_now": market_now.isoformat(),
        "market_date": market_date.isoformat(),
        "is_trading_day": is_trading_day,
        "is_market_open": is_open,
        "last_completed_trading_day": last_completed.isoformat(),
        "calendar_source": _CALENDAR_SOURCE,
    }

    facts = facts_from(
        {key: value for key, value in payload.items() if key != "calendar_source"},
        _CALENDAR_SOURCE,
        as_of=market_date,
        key_dates={"last_completed_trading_day": last_completed},
    )

    return envelope(
        summary,
        facts=facts,
        citations=[
            citation(
                _CALENDAR_SOURCE,
                "canonical market calendar",
                f"market={market}, day={market_date.isoformat()}",
                market_date,
            )
        ],
        next_actions=[],
        freshness=copilot._freshness(
            market_date,
            generated_at=now,
            market_calendar=_CALENDAR_SOURCE,
        ),
        **payload,
    )


def build_earnings_observation(
    copilot: MarketCopilotService,
    symbol: str,
    row: StockFundamental | None,
    now: datetime,
) -> tuple[dict[str, Any], str]:
    """Compute canonical stored earnings observation payload and summary."""
    rules = yahoo_earnings_calendar
    # Freshness is judged in the symbol's own market date: 0700.HK at 08:00
    # HKT must not be measured against the previous Eastern date. A plain
    # US ticker has no suffix and keeps the Eastern date the scanners use.
    reference, reference_basis = copilot._earnings_reference_date(symbol, now)

    payload: dict[str, Any] = {
        "symbol": symbol,
        "next_earnings_date": None,
        "event_calendar_as_of_date": None,
        "source": EARNINGS_SOURCE,
        "freshness_status": "unknown",
        "date_confirmation": "unknown",
        "available": False,
        "reasons": [],
        "generated_at": now.isoformat(),
        "freshness_reference_date": reference.isoformat(),
        "freshness_reference_basis": reference_basis,
        "event_calendar_max_age_days": rules.EVENT_CALENDAR_MAX_AGE_DAYS,
        "event_calendar_producer_refresh_after_days": (
            rules.EVENT_CALENDAR_PRODUCER_REFRESH_AFTER_DAYS
        ),
        "event_calendar_future_tolerance_days": rules.EVENT_CALENDAR_FUTURE_TOLERANCE_DAYS,
    }

    if row is None:
        payload["reasons"].append("symbol_not_found")
        summary = f"No stored earnings observation exists for {symbol}."
    else:
        observed = row.event_calendar_as_of_date
        if observed is None:
            payload["reasons"].append("observation_date_missing")
            summary = (
                f"{symbol} has no event-calendar observation date; the freshness is unknown."
            )
        else:
            payload["event_calendar_as_of_date"] = observed.isoformat()
            age_days = (reference - observed).days
            payload["observation_age_days"] = age_days

            if not rules.is_event_calendar_observation_fresh(observed, reference_date=reference):
                # The canonical rule decides; the branch only names the side.
                if age_days > rules.EVENT_CALENDAR_MAX_AGE_DAYS:
                    payload["freshness_status"] = "stale"
                    payload["reasons"].append("observation_stale")
                    summary = (
                        f"The earnings observation for {symbol} is {age_days} days old "
                        f"and no longer counts as evidence."
                    )
                else:
                    payload["freshness_status"] = "invalid"
                    payload["reasons"].append("observation_date_in_future")
                    summary = (
                        f"The earnings observation for {symbol} is dated in the future, "
                        "beyond the accepted tolerance."
                    )
            else:
                payload["freshness_status"] = "ok"
                stored_next, is_evidence = rules.persisted_next_earnings_date(
                    {
                        "event_calendar_as_of_date": observed,
                        "next_earnings_date": row.next_earnings_date,
                    },
                    as_of_date=reference,
                )
                if not is_evidence:
                    # The column is a SQL date and the canonical helper
                    # treats a missing date as usable evidence, so the only
                    # remaining cause is a date before the reference date.
                    # With a weekly producer cadence that is a normal state,
                    # not damaged storage: report it as stale.
                    payload["freshness_status"] = "stale"
                    payload["reasons"].append("earnings_date_in_past")
                    summary = (
                        f"The earnings observation for {symbol} is current, but its stored "
                        f"date {row.next_earnings_date.isoformat()} has already passed."
                    )
                elif stored_next is None:
                    payload["available"] = True
                    payload["reasons"].extend(
                        ["no_upcoming_earnings_date", "date_confirmation_unrecorded"]
                    )
                    summary = (
                        f"The earnings observation for {symbol} is current and reports no "
                        "upcoming date."
                    )
                else:
                    payload["next_earnings_date"] = stored_next.isoformat()
                    payload["available"] = True
                    payload["reasons"].append("date_confirmation_unrecorded")
                    summary = (
                        f"The earnings observation for {symbol} is current; the next stored "
                        f"date is {stored_next.isoformat()}, unconfirmed."
                    )

    return payload, summary


def earnings_lookup(copilot: MarketCopilotService, args: EarningsLookupArgs) -> ToolEnvelope:
    """Read one stored earnings observation; never fetch, never guess.

    The freshness verdict comes from ``app.services.yahoo_earnings_calendar``
    - the same module the scanners use. This handler only names *which*
    side of the window was missed; it re-derives no threshold.

    Contract notes (kept from the temporary gateway, deviations named):

    * ``available`` answers "is there a usable observation", not "is a date
      known": a fresh observation that knows of no upcoming date is
      ``available=True`` with
      ``reasons=["no_upcoming_earnings_date", "date_confirmation_unrecorded"]``.
    * ``date_confirmation`` stays ``unknown``: ``stock_fundamentals`` stores
      no confirmation proof, so neither ``confirmed`` nor ``estimated`` can
      be claimed.
    * Deviations from the gateway: a malformed symbol and an unreadable
      database are ``isError`` responses here (``invalid_arguments`` /
      ``database_unavailable``) instead of a success payload, because a
      consumer must not read a filled-in envelope off a failed lookup.
    """

    now = copilot._now()
    try:
        with copilot._session_scope() as db:
            row = (
                db.query(StockFundamental)
                .filter(StockFundamental.symbol == args.symbol)
                .first()
            )
    except Exception as exc:  # noqa: BLE001 - fail closed on every driver error
        logger.warning("earnings lookup failed for %s: %s", args.symbol, type(exc).__name__)
        raise ToolSourceUnavailable(
            "database_unavailable",
            "The stored earnings observation could not be read.",
        ) from exc

    payload, summary = build_earnings_observation(copilot, args.symbol, row, now)

    fact_keys = (
        "symbol",
        "freshness_status",
        "date_confirmation",
        "available",
        "event_calendar_as_of_date",
        "next_earnings_date",
        "observation_age_days",
    )
    facts = facts_from(
        {key: payload[key] for key in fact_keys if payload.get(key) is not None},
        EARNINGS_SOURCE,
    )

    next_actions: list[str] = []
    if payload["freshness_status"] == "stale":
        next_actions.append(
            "Refresh the fundamentals snapshot before treating this date as evidence."
        )
    elif payload["freshness_status"] == "invalid":
        next_actions.append("Inspect the stored event-calendar observation for this symbol.")
    elif not payload["available"]:
        next_actions.append("No usable observation is stored for this symbol.")

    return envelope(
        summary,
        facts=facts,
        citations=[
            citation(
                "stock_fundamentals",
                "stored event-calendar observation",
                f"symbol={args.symbol}",
                payload["event_calendar_as_of_date"],
            )
        ],
        next_actions=next_actions,
        freshness=copilot._freshness(
            None,
            generated_at=now,
            earnings_calendar=EARNINGS_SOURCE,
            fundamentals="stock_fundamentals",
        ),
        **payload,
    )

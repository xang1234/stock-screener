"""Daily evidence briefing: one cited, deduplicated batch of per-theme changes."""

from __future__ import annotations

from datetime import timedelta
from uuid import UUID, uuid4

import pytest
from sqlalchemy import event

from app.database import SessionLocal, engine
from app.models.theme import ContentItem
from app.models.theme_basket import EconomicThemeBasketSession as Basket
from app.models.theme_intelligence import (
    ThemeDevelopmentEvent,
    ThemeDevelopmentObservation,
)
from app.services.theme_baskets import CALC_VERSION
from app.services.theme_briefing import read_briefing
from app.services.theme_history import capture_generation
from app.wiring.bootstrap import get_market_calendar_service
from tests.conftest import _reset_test_database
from tests.unit.test_economic_theme_history import _member, _publish, _scaffold, _theme
from tests.unit.test_theme_baskets import _before_open, d
from tests.unit.test_theme_market import FRIDAY, NOW, _after_close, _get, _row, _scan

X, Y = str(uuid4()), str(uuid4())


@pytest.fixture
def scaffold(db_session):
    return _scaffold(db_session)


def _development(
    db, key, *, status="announced", classification="new_event", support="present", citations=None
):
    item = ContentItem(source_type="news", external_id=key, content=key)
    development = ThemeDevelopmentEvent(
        pipeline="fundamental",
        event_key=key,
        canonical_event_key=key,
        development_identity=uuid4(),
        identity={"actor": key},
    )
    db.add_all([item, development])
    db.flush()
    row = ThemeDevelopmentObservation(
        event_id=development.id,
        content_item_id=item.id,
        pipeline="fundamental",
        analysis_channel="fundamental",
        development_support=support,
        revision="v1",
        observation_key=key,
        facts={"summary": f"{key} summary", "status": status},
        citations=[{"source_id": "s1", "quote": f"{key} quote", "url": f"https://example.com/{key}"}]
        if citations is None
        else citations,
        classification=classification,
        available_at=NOW - timedelta(days=30),
        superseded=False,
    )
    db.add(row)
    db.commit()
    return row.id


def _frozen_dev(db, dev_id):
    row = db.get(ThemeDevelopmentObservation, dev_id)
    if row is None:
        return {"observation_id": dev_id, "development_support": "present"}
    return {
        "observation_id": row.id,
        "analysis_channel": row.analysis_channel,
        "development_support": row.development_support,
        "classification": row.classification,
        "facts": dict(row.facts or {}),
        "citations": list(row.citations or []),
    }


def _release(db, scaffold, published_at, themes, *, redirects=()):
    """Publish and capture ``{theme_id: (name, members, development_ids)}``."""

    generation_id = _publish(
        db,
        scaffold,
        [
            _theme(
                theme_id,
                name,
                members,
                developments=[_frozen_dev(db, dev) for dev in devs],
            )
            for theme_id, (name, members, devs) in themes.items()
        ],
        published_at=published_at,
        redirects=redirects,
    )
    assert capture_generation(SessionLocal, generation_id, source="test")["status"] == "captured"
    return str(generation_id)


def _basket(db, theme, day, generation_id, value, *, market="US"):
    db.add(
        Basket(
            economic_theme_id=UUID(theme),
            market=market,
            calc_version=CALC_VERSION,
            session_date=day,
            generation_id=UUID(generation_id),
            entry_date=day,
            benchmark_symbol="SPY",
            eligible_count=10,
            priced_count=10,
            returns={},
            breadth={},
            breadth_change={
                "metric": "pct_above_50ma",
                "sessions": 5,
                "value": value,
                "valid_count": 8 if value is not None else 0,
                "eligible_count": 10 if value is not None else None,
                "reason": None if value is not None else "insufficient_history",
                "added_count": 1 if value is not None else None,
                "removed_count": 2 if value is not None else None,
            },
        )
    )
    db.commit()


def _brief(db, market="US", **kwargs):
    return read_briefing(db, market=market, as_of=NOW, **kwargs)


def _items(view, item_type=None):
    return [
        item
        for session in view["sessions"]
        for item in session["items"]
        if item_type in (None, item["item_type"])
    ]


def test_a_quiet_window_lists_each_session_newest_first_with_no_items(db_session, scaffold):
    empty = _brief(db_session, days=5)
    dev = _development(db_session, "a")
    _release(db_session, scaffold, _before_open(d(4)), {X: ("Memory", [_member(1, "MU")], [dev])})
    _release(db_session, scaffold, _before_open(d(2)), {X: ("Memory", [_member(1, "MU")], [dev])})

    view = _brief(db_session, days=5)

    assert (empty["generation_id"], _items(empty)) == (None, [])
    assert [session["session_date"] for session in view["sessions"]] == [
        d(back).isoformat() for back in range(5)
    ]
    assert _items(view) == []
    assert view["delivery"] == "in_app"
    assert (view["market_data"]["is_stale"], view["market_data"]["reason"]) == (
        True,
        "no_scan_in_window",
    )


def test_a_new_development_is_a_cited_fact_on_its_publication_session_without_direction(
    db_session, scaffold
):
    old = _development(db_session, "old")
    new = _development(
        db_session,
        "new",
        citations=[
            {"source_id": "s1", "quote": "Capacity doubled", "url": "https://example.com/a"},
            {"source_id": "s2", "quote": "Mirror", "url": "javascript:alert(1)"},
        ],
    )
    _release(db_session, scaffold, _before_open(d(4)), {X: ("Memory", [], [old])})
    second = _release(db_session, scaffold, _before_open(d(1)), {X: ("Memory", [], [old, new])})

    [item] = _items(_brief(db_session))

    assert item["item_type"] == "material_fact"
    # Published before d(1) opened, so d(2) was the last session to have closed.
    assert item["session_date"] == d(2).isoformat()
    assert (item["economic_theme_id"], item["generation_id"], item["item_ref_id"]) == (
        X,
        second,
        str(new),
    )
    assert item["item_id"] == f"{X}|US|{d(2).isoformat()}|material_fact|{new}"
    detail = item["detail"]
    assert (detail["summary"], detail["direction"], detail["direction_reason"]) == (
        "new summary",
        None,
        "no_validated_direction_label",
    )
    assert [(c["url"], c["url_reason"]) for c in detail["citations"]] == [
        ("https://example.com/a", None),
        (None, "unsafe_url"),
    ]
    assert detail["citation_reason"] is None


def test_a_development_without_citations_says_so(db_session, scaffold):
    _release(db_session, scaffold, _before_open(d(4)), {X: ("Memory", [], [])})
    bare = _development(db_session, "bare", citations=[])
    _release(db_session, scaffold, _before_open(d(1)), {X: ("Memory", [], [bare])})

    [item] = _items(_brief(db_session))

    assert (item["detail"]["citations"], item["detail"]["citation_reason"]) == (
        [],
        "citation_unavailable",
    )


def test_only_explicit_labels_make_evidence_adverse(db_session, scaffold):
    denied = _development(db_session, "denied", status="denied")
    contradiction = _development(db_session, "contradiction", classification="contradiction")
    confirmed = _development(db_session, "confirmed", status="confirmed", classification="material_update")
    repeated = _development(db_session, "repeated", classification="repeated_coverage")
    absent = _development(db_session, "absent", support="absent")
    _release(db_session, scaffold, _before_open(d(4)), {X: ("Memory", [], [])})
    _release(
        db_session,
        scaffold,
        _before_open(d(1)),
        {X: ("Memory", [], [denied, contradiction, confirmed, repeated, absent])},
    )

    found = {
        int(item["item_ref_id"]): (item["item_type"], item["detail"]["adverse_reason"])
        for item in _items(_brief(db_session))
    }

    assert found == {
        denied: ("adverse_evidence", "status_denied"),
        contradiction: ("adverse_evidence", "contradiction"),
        confirmed: ("material_fact", None),
    }


def test_replays_republications_and_merged_copies_yield_one_item_per_change(
    db_session, scaffold
):
    old = _development(db_session, "old")
    new = _development(db_session, "new")
    _release(
        db_session, scaffold, _before_open(d(4)), {X: ("Memory", [], [old]), Y: ("HBM", [], [old])}
    )
    first = _release(
        db_session,
        scaffold,
        _before_open(d(2)),
        {X: ("Memory", [], [old, new]), Y: ("HBM", [], [old, new])},
    )
    # The same content again in the same session, then Y merged into X.
    _release(
        db_session,
        scaffold,
        _before_open(d(2)) + timedelta(minutes=5),
        {X: ("Memory", [], [old, new]), Y: ("HBM", [], [old, new])},
    )
    _release(
        db_session, scaffold, _before_open(d(1)), {X: ("Memory", [], [old, new])}, redirects=[(Y, X)]
    )

    view = _brief(db_session)

    assert [
        (item["economic_theme_id"], item["item_ref_id"], item["generation_id"])
        for item in _items(view)
    ] == [(X, str(new), first)]
    assert view == _brief(db_session)
    assert {"source_theme_id": Y, "canonical_theme_id": X} in view["redirects"]


def test_breadth_changes_disclose_turnover_and_coverage(db_session, scaffold):
    generation = _release(db_session, scaffold, _before_open(d(5)), {X: ("Memory", [], [])})
    _basket(db_session, X, d(1), generation, 20.0)
    _basket(db_session, X, d(2), generation, 5.0)
    _basket(db_session, X, d(3), generation, None)

    [item] = _items(_brief(db_session))

    assert (item["item_type"], item["session_date"], item["generation_id"]) == (
        "breadth_change",
        d(1).isoformat(),
        generation,
    )
    assert item["display_name"] == "Memory"
    assert item["detail"] == {
        "metric": "pct_above_50ma",
        "sessions": 5,
        "value": 20.0,
        "valid_count": 8,
        "eligible_count": 10,
        "added_count": 1,
        "removed_count": 2,
    }


def test_stage2_entrants_compare_consecutive_session_scans_and_keep_hk_symbols(
    db_session, scaffold
):
    hk = get_market_calendar_service().trading_days("HK", FRIDAY - timedelta(days=10), FRIDAY)
    generation = _release(
        db_session,
        scaffold,
        _before_open(d(5)),
        {
            X: (
                "Internet",
                [
                    _member(700, "0700.HK", "HK"),
                    _member(5, "0005.HK", "HK"),
                    _member(9988, "9988.HK", "HK"),
                ],
                [],
            )
        },
    )
    before = _scan(
        db_session,
        "HK",
        rows=[("0700.HK", _row(stage=1)), ("0005.HK", _row(stage=2))],
        completed_at=_after_close(hk[-2]),
    )
    after = _scan(
        db_session,
        "HK",
        rows=[("0700.HK", _row(stage=2)), ("0005.HK", _row(stage=2)), ("9988.HK", _row(stage=2))],
        completed_at=_after_close(hk[-1]),
    )

    view = _brief(db_session, market="HK", days=1)
    [item] = _items(view, "stage2_entry")

    assert (item["session_date"], item["market"], item["scan_id"], item["generation_id"]) == (
        hk[-1].isoformat(),
        "HK",
        after.scan_id,
        generation,
    )
    assert item["detail"] == {
        "security_id": 700,
        "canonical_symbol": "0700.HK",
        "previous_stage": 1,
        "stage": 2,
        "previous_scan_id": before.scan_id,
    }


def test_newly_passing_profiles_need_two_scans_of_the_same_strategy(db_session, scaffold):
    _release(
        db_session,
        scaffold,
        _before_open(d(5)),
        {X: ("Memory", [_member(1, "MU"), _member(2, "NVDA")], [])},
    )
    _scan(
        db_session,
        rows=[("MU", _row(passes=False)), ("NVDA", _row(passes=False))],
        completed_at=_after_close(d(2)),
    )
    same = _scan(
        db_session,
        rows=[("MU", _row(passes=True)), ("NVDA", _row(passes=False))],
        completed_at=_after_close(d(1)),
    )
    changed = _scan(
        db_session,
        rows=[("MU", _row(passes=True)), ("NVDA", _row(passes=True))],
        completed_at=_after_close(d(0)),
    )
    changed.screener_types = ["canslim"]
    db_session.commit()

    view = _brief(db_session, days=2)
    today, yesterday = view["sessions"]

    assert [(item["item_type"], item["detail"]["canonical_symbol"], item["scan_id"]) for item in yesterday["items"]] == [
        ("profile_pass", "MU", same.scan_id)
    ]
    assert today["items"] == []
    assert today["suppressed"] == [
        {
            "item_type": "profile_pass",
            "reason": "strategy_changed",
            "scan_id": changed.scan_id,
            "previous_scan_id": same.scan_id,
        }
    ]


def test_stale_market_data_is_marked(db_session, scaffold):
    _release(db_session, scaffold, _before_open(d(5)), {X: ("Memory", [_member(1, "MU")], [])})
    scan = _scan(db_session, rows=[("MU", _row())], completed_at=_after_close(d(2)))

    view = _brief(db_session, days=3)

    assert view["market_data"] == {
        "last_completed_session": FRIDAY.isoformat(),
        "scan_id": scan.scan_id,
        "scan_as_of_date": d(2).isoformat(),
        "is_stale": True,
        "missed_sessions": 2,
        "reason": "stale_after_missed_session",
        "basket_session_date": None,
    }
    assert [session["suppressed"][0]["reason"] for session in view["sessions"][:2]] == [
        "no_scan_for_session",
        "no_scan_for_session",
    ]


def _seed_scale(db, count):
    scaffold = _scaffold(db)
    themes = [str(uuid4()) for _ in range(count)]
    members = {
        theme: [_member(index * 10 + slot, f"S{index}X{slot}") for slot in range(5)]
        for index, theme in enumerate(themes)
    }
    devs = {theme: _development(db, f"dev-{theme}") for theme in themes}
    _release(db, scaffold, _before_open(d(5)), {theme: ("T", members[theme], []) for theme in themes})
    generation = _release(
        db, scaffold, _before_open(d(1)), {theme: ("T", members[theme], [devs[theme]]) for theme in themes}
    )
    symbols = [member[1] for rows in members.values() for member in rows]
    _scan(db, rows=[(symbol, _row(stage=1)) for symbol in symbols], completed_at=_after_close(d(2)))
    _scan(db, rows=[(symbol, _row(stage=2)) for symbol in symbols], completed_at=_after_close(d(1)))
    for theme in themes:
        _basket(db, theme, d(1), generation, 15.0)


def test_uncaptured_trailing_publication_flags_history_gap(db_session, scaffold):
    _release(db_session, scaffold, _before_open(d(5)), {X: ("Memory", [], [])})
    # Publish a newer release in the briefing window without capturing it to history.
    _publish(
        db_session,
        scaffold,
        [_theme(X, "Memory", [])],
        published_at=_after_close(d(1)),
    )

    view = _brief(db_session, days=3)

    assert "history_gap" in view["degraded_reasons"]


def test_evidence_comparison_is_skipped_across_an_uncaptured_publication(db_session, scaffold):
    dev_id = _development(db_session, "g2-dev")
    _release(db_session, scaffold, _before_open(d(5)), {X: ("Memory", [], [])})
    # G2 introduces dev_id but is never captured.
    _publish(
        db_session,
        scaffold,
        [_theme(X, "Memory", [], developments=[{"observation_id": dev_id, "development_support": "present"}])],
        published_at=_after_close(d(2)),
    )
    # G3 retains dev_id; its parent is G2 (uncaptured), so G3 must not be diffed against G1.
    _release(db_session, scaffold, _after_close(d(1)), {X: ("Memory", [], [dev_id])})

    view = _brief(db_session, days=3)

    assert "history_gap" in view["degraded_reasons"]
    assert _items(view, "material_fact") == []


def test_frozen_bundle_classification_wins_over_later_mutable_development_change(
    db_session, scaffold
):
    dev_id = _development(db_session, "reclassified-dev", classification="repeated_coverage")
    _release(db_session, scaffold, _before_open(d(5)), {X: ("Memory", [], [])})
    frozen_dev = {
        "observation_id": dev_id,
        "analysis_channel": "fundamental",
        "development_support": "present",
        "classification": "repeated_coverage",
        "facts": {"summary": "Repeated summary", "status": "announced"},
        "citations": [],
    }
    gen2 = _publish(
        db_session,
        scaffold,
        [_theme(X, "Memory", [], developments=[frozen_dev])],
        published_at=_after_close(d(1)),
    )
    assert capture_generation(SessionLocal, gen2, source="test")["status"] == "captured"
    # Mutate live row to new_event after publication.
    live_row = db_session.get(ThemeDevelopmentObservation, dev_id)
    live_row.classification = "new_event"
    db_session.commit()

    view = _brief(db_session, days=3)

    assert _items(view, "material_fact") == []


def test_missing_frozen_development_omits_item_and_flags_unavailable(db_session, scaffold):
    dev_id = _development(db_session, "live-only-dev")
    _release(db_session, scaffold, _before_open(d(5)), {X: ("Memory", [], [])})
    # Publish a bundle with only an observation_id stub (no frozen classification/facts).
    gen2 = _publish(
        db_session,
        scaffold,
        [_theme(X, "Memory", [], developments=[{"observation_id": dev_id, "development_support": "present"}])],
        published_at=_after_close(d(1)),
    )
    assert capture_generation(SessionLocal, gen2, source="test")["status"] == "captured"

    view = _brief(db_session, days=3)

    assert _items(view, "material_fact") == []
    assert "development_unavailable" in view["degraded_reasons"]


def test_member_missing_from_a_compared_scan_emits_member_scan_unavailable(db_session, scaffold):
    _release(
        db_session,
        scaffold,
        _before_open(d(5)),
        {X: ("Memory", [_member("MU", "MU", "US"), _member("NVDA", "NVDA", "US")], [])},
    )
    _scan(db_session, rows=[("MU", _row(rs=80.0, stage=2, passes=True))], completed_at=_after_close(d(2)))
    _scan(
        db_session,
        rows=[("MU", _row(rs=82.0, stage=2, passes=True)), ("NVDA", _row(rs=90.0, stage=2, passes=True))],
        completed_at=_after_close(d(1)),
    )

    view = _brief(db_session, days=3)
    d1_session = next(s for s in view["sessions"] if s["session_date"] == d(1).isoformat())

    assert {
        "item_type": "stage2_entry",
        "reason": "member_scan_unavailable",
        "economic_theme_id": X,
        "missing_count": 1,
    } in d1_session["suppressed"]


def test_statement_count_stays_flat_from_10_to_100_themes():
    counts = {}
    for count in (10, 100):
        _reset_test_database()
        with SessionLocal() as db:
            _seed_scale(db, count)
            db.expunge_all()
            executed = []

            def record(*args, executed=executed):
                executed.append(args[2])

            event.listen(engine, "before_cursor_execute", record)
            try:
                view = _brief(db, days=3)
            finally:
                event.remove(engine, "before_cursor_execute", record)
            assert [len(_items(view, kind)) for kind in ("material_fact", "breadth_change")] == [
                count,
                count,
            ]
            assert len(_items(view, "stage2_entry")) == count * 5
            counts[count] = len(executed)

    assert counts[10] == counts[100]


@pytest.mark.asyncio
async def test_the_briefing_route_is_not_read_as_a_theme_id(db_session, scaffold):
    _release(db_session, scaffold, _before_open(d(5)), {X: ("Memory", [], [])})

    ok = await _get(db_session, "/api/v1/economic-themes/briefing", {"market": "hk", "days": 2})
    too_long = await _get(db_session, "/api/v1/economic-themes/briefing", {"market": "US", "days": 15})
    unsupported = await _get(db_session, "/api/v1/economic-themes/briefing", {"market": "ZZ"})

    assert ok.status_code == 200
    assert (ok.json()["market"], len(ok.json()["sessions"])) == ("HK", 2)
    assert (too_long.status_code, unsupported.status_code) == (422, 422)

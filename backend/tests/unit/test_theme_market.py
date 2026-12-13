from __future__ import annotations

from datetime import date, datetime, time, timedelta, timezone
from uuid import uuid4

import httpx
import pytest
from fastapi import FastAPI
from sqlalchemy import event

from app.api.v1 import economic_themes
from app.database import get_db
from app.infra.db.models.feature_store import FeatureRun, StockFeatureDaily
from app.models.scan_result import Scan, ScanResult
from app.models.stock_universe import StockUniverse
from app.services.theme_market import (
    ScanIncompatible,
    ScanNotFound,
    read_theme_companies,
)
from tests.unit.test_economic_theme_history import _member, _publish, _scaffold, _theme

NOW = datetime(2026, 12, 11, 23, 0, tzinfo=timezone.utc)
FRIDAY = date(2026, 12, 11)
THEME = str(uuid4())
MEMBERS = [
    _member(1, "MU", kind="constituent"),
    _member(1, "MU", kind="supplier", family="family-2"),
    _member(2, "NVDA"),
    _member(3, "AMD"),
    _member(4, "0700.HK", market="HK"),
    _member(None, None, market=None),
]


def _after_close(day: date) -> datetime:
    return datetime.combine(day, time(22, 0), tzinfo=timezone.utc)


@pytest.fixture
def scaffold(db_session):
    return _scaffold(db_session)


@pytest.fixture
def published(db_session, scaffold):
    db_session.add_all(
        [
            StockUniverse(symbol="MU", name="Micron", market="US", currency="USD"),
            StockUniverse(
                symbol="0700.HK",
                name="Tencent",
                market="HK",
                currency="HKD",
                timezone="Asia/Hong_Kong",
            ),
        ]
    )
    return _publish(
        db_session,
        scaffold,
        [_theme(THEME, "AI Memory", MEMBERS)],
        published_at=NOW - timedelta(days=2),
    )


def _scan(
    db,
    market="US",
    *,
    rows=(),
    status="completed",
    universe_type="market",
    completed_at=None,
    started_at=None,
    run=None,
    published_source=None,
):
    completed_at = completed_at or _after_close(FRIDAY)
    scan = Scan(
        scan_id=str(uuid4()),
        status=status,
        universe_type=universe_type,
        universe_market=market,
        screener_types=["minervini"],
        composite_method="weighted_average",
        started_at=started_at or completed_at - timedelta(minutes=10),
        completed_at=completed_at if status == "completed" else None,
        feature_run_id=run.id if run is not None else None,
        metadata_json=None
        if published_source is None
        else {"published_source": published_source},
    )
    db.add(scan)
    db.flush()
    db.add_all(
        ScanResult(scan_id=scan.scan_id, symbol=symbol, **fields) for symbol, fields in rows
    )
    db.commit()
    return scan


def _row(*, rs=88.0, stage=2, rating="Buy", passes=True, price=101.5, score=82.0):
    return {
        "rs_rating": rs,
        "stage": stage,
        "rating": rating,
        "price": price,
        "composite_score": score,
        "details": {
            "passes_template": passes,
            "stage_name": f"Stage {stage}",
            "setup_engine": {
                "pattern_primary": "cup_with_handle",
                "setup_score": 74.0,
                "setup_ready": True,
                "pivot_price": 104.0,
            },
        },
    }


def _published_run(db, as_of, rows):
    run = FeatureRun(as_of_date=as_of, run_type="daily_snapshot", status="published")
    db.add(run)
    db.flush()
    db.add_all(
        StockFeatureDaily(
            run_id=run.id,
            symbol=symbol,
            as_of_date=as_of,
            composite_score=details.pop("composite_score", None),
            details_json=details,
        )
        for symbol, details in rows
    )
    db.flush()
    return run


def _read(db, market="US", **kwargs):
    return read_theme_companies(db, THEME, market=market, now=NOW, **kwargs)


def _by_symbol(view):
    return {row["canonical_symbol"]: row for row in view["companies"]}


def test_a_market_read_lists_only_that_markets_members_against_its_own_scan(
    db_session, published
):
    us_scan = _scan(db_session, "US", rows=[("MU", _row()), ("NVDA", _row(rs=91.0))])
    hk_scan = _scan(db_session, "HK", rows=[("0700.HK", _row(price=402.6))])

    us = _read(db_session, "US")
    hk = _read(db_session, "HK")

    assert us["generation_id"] == str(published)
    assert us["economic_theme_id"] == THEME
    assert us["market"] == "US"
    assert us["scan"]["scan_id"] == us_scan.scan_id
    assert [row["canonical_symbol"] for row in us["companies"]] == ["MU", "NVDA", "AMD"]
    assert us["coverage"] == {
        "total_theme_securities": 4,
        "market_securities": 3,
        "matched_in_scan": 2,
        "missing_from_scan": 1,
        "symbol_unavailable_in_market": 0,
        "unresolved_exposure_count": 1,
        "excluded_other_market_count": 1,
        "reason": None,
    }
    assert hk["scan"]["scan_id"] == hk_scan.scan_id
    assert [
        (row["canonical_symbol"], row["market"], row["price"], row["currency"])
        for row in hk["companies"]
    ] == [("0700.HK", "HK", 402.6, "HKD")]
    assert _by_symbol(us)["MU"]["currency"] == "USD"


def test_duplicate_claims_on_one_security_make_one_row_with_every_kind(
    db_session, published
):
    _scan(db_session, rows=[("MU", _row())])

    rows = [row for row in _read(db_session)["companies"] if row["security_id"] == 1]

    assert len(rows) == 1
    assert sorted(item["exposure_kind"] for item in rows[0]["exposures"]) == [
        "constituent",
        "supplier",
    ]


def test_a_matched_member_carries_the_scans_own_values(db_session, published):
    _scan(
        db_session,
        rows=[
            ("MU", _row()),
            ("NVDA", _row(rs=0.0, score=0.0, passes=False, rating="Pass", stage=1)),
        ],
    )

    rows = _by_symbol(_read(db_session))

    assert {key: rows["MU"][key] for key in ("status", "reason", "passes")} == {
        "status": "matched",
        "reason": None,
        "passes": True,
    }
    assert rows["MU"]["setup"] == {
        "pattern": "cup_with_handle",
        "score": 74.0,
        "ready": True,
        "pivot_price": 104.0,
    }
    assert (rows["MU"]["stage"], rows["MU"]["stage_name"], rows["MU"]["rating"]) == (
        2,
        "Stage 2",
        "Buy",
    )
    assert (rows["NVDA"]["rs_rating"], rows["NVDA"]["composite_score"]) == (0.0, 0.0)
    assert rows["NVDA"]["passes"] is False


def test_a_member_missing_from_the_scan_is_unknown_never_failed(db_session, published):
    _scan(db_session, rows=[("MU", _row())])

    amd = _by_symbol(_read(db_session))["AMD"]

    assert amd["status"] == "unknown"
    assert amd["reason"] == "not_in_scan"
    assert amd["passes"] is None
    assert [amd[key] for key in ("rs_rating", "stage", "composite_score", "setup")] == [
        None,
        None,
        None,
        None,
    ]


def test_no_completed_market_scan_lists_every_member_unknown(db_session, published):
    _scan(db_session, "HK", rows=[("0700.HK", _row())])
    _scan(db_session, "US", status="failed")

    view = _read(db_session)

    assert view["scan"] is None
    assert view["scan_status"] == "unavailable"
    assert view["scan_reason"] == "no_completed_market_scan"
    assert {
        (row["status"], row["reason"], row["passes"], row["rs_rating"])
        for row in view["companies"]
    } == {("unknown", "no_completed_market_scan", None, None)}
    assert len(view["companies"]) == 3
    assert view["coverage"]["matched_in_scan"] is None
    assert view["coverage"]["missing_from_scan"] is None


def test_a_market_member_without_a_symbol_is_unknown_for_that_reason(
    db_session, scaffold
):
    theme = str(uuid4())
    members = [_member(1, "MU"), _member(2, "nvda"), _member(3, "AMD"), _member(4, None)]
    _publish(
        db_session,
        scaffold,
        [_theme(theme, "Chips", members)],
        published_at=NOW - timedelta(days=1),
    )

    def statuses(view):
        return [
            (row["canonical_symbol"], row["status"], row["reason"])
            for row in view["companies"]
        ]

    unscanned = read_theme_companies(db_session, theme, market="US", now=NOW)
    _scan(db_session, rows=[("MU", _row()), ("NVDA", _row())])
    view = read_theme_companies(db_session, theme, market="US", now=NOW)

    assert statuses(unscanned)[-1] == (None, "unknown", "symbol_unavailable")
    assert statuses(view) == [
        ("MU", "matched", None),
        ("nvda", "matched", None),
        ("AMD", "unknown", "not_in_scan"),
        (None, "unknown", "symbol_unavailable"),
    ]
    assert view["coverage"] == {
        "total_theme_securities": 4,
        "market_securities": 4,
        "matched_in_scan": 2,
        "missing_from_scan": 1,
        "symbol_unavailable_in_market": 1,
        "unresolved_exposure_count": 1,
        "excluded_other_market_count": 0,
        "reason": None,
    }


def test_unpublished_exposures_leave_every_count_unknown_beside_a_scan(
    db_session, scaffold
):
    theme = str(uuid4())
    _publish(
        db_session,
        scaffold,
        [_theme(theme, "Chips", constituents=None)],
        published_at=NOW - timedelta(days=1),
    )
    _scan(db_session, rows=[("MU", _row())])

    view = read_theme_companies(db_session, theme, market="US", now=NOW)

    assert view["scan_status"] == "available"
    assert view["companies"] == []
    assert view["coverage"] == {
        "total_theme_securities": None,
        "market_securities": None,
        "matched_in_scan": None,
        "missing_from_scan": None,
        "symbol_unavailable_in_market": None,
        "unresolved_exposure_count": None,
        "excluded_other_market_count": None,
        "reason": "exposures_not_published",
    }


def test_auto_selection_skips_unfinished_failed_and_symbol_list_scans(
    db_session, published
):
    market = _scan(db_session, completed_at=_after_close(FRIDAY - timedelta(days=1)))
    later = _after_close(FRIDAY)
    _scan(db_session, status="failed", started_at=later)
    _scan(db_session, status="running", started_at=later)
    _scan(db_session, universe_type="custom", rows=[("MU", _row())], completed_at=later)
    _scan(db_session, universe_type="test", rows=[("MU", _row())], completed_at=later)

    view = _read(db_session)

    assert view["scan"]["scan_id"] == market.scan_id
    assert view["scan_status"] == "available"


def test_a_feature_run_scan_reads_the_published_run_rows(db_session, published):
    run = _published_run(
        db_session,
        FRIDAY,
        [
            (
                "MU",
                {
                    "rs_rating": 93.0,
                    "stage": 2,
                    "rating": "Strong Buy",
                    "passes_template": True,
                    "current_price": 99.0,
                    "composite_score": 90.0,
                },
            )
        ],
    )
    scan = _scan(db_session, run=run)
    scan.completed_at = None
    db_session.commit()

    view = _read(db_session)
    mu = _by_symbol(view)["MU"]

    assert view["scan"]["feature_run_id"] == run.id
    assert view["scan"]["as_of_date"] == "2026-12-11"
    assert (mu["rs_rating"], mu["rating"], mu["price"], mu["composite_score"]) == (
        93.0,
        "Strong Buy",
        99.0,
        90.0,
    )
    assert mu["passes"] is True
    assert mu["setup"] is None
    assert _by_symbol(view)["NVDA"]["reason"] == "not_in_scan"


@pytest.mark.parametrize(
    ("completed_on", "missed", "stale", "reason"),
    [
        (FRIDAY, 0, False, None),
        (FRIDAY - timedelta(days=1), 1, True, "stale_after_missed_session"),
        (FRIDAY - timedelta(days=4), 4, True, "stale_after_missed_session"),
    ],
)
def test_a_scan_is_stale_after_one_missed_market_session(
    db_session, published, completed_on, missed, stale, reason
):
    _scan(db_session, completed_at=_after_close(completed_on))

    scan = _read(db_session)["scan"]

    assert scan["as_of_date"] == completed_on.isoformat()
    assert (scan["missed_sessions"], scan["is_stale"], scan["stale_reason"]) == (
        missed,
        stale,
        reason,
    )


def test_a_scan_finished_before_the_close_dates_to_the_prior_session(
    db_session, published
):
    _scan(db_session, completed_at=datetime(2026, 12, 11, 15, 0, tzinfo=timezone.utc))

    scan = _read(db_session)["scan"]

    assert (scan["as_of_date"], scan["missed_sessions"], scan["is_stale"]) == (
        "2026-12-10",
        1,
        True,
    )


def test_a_snapshot_scan_dates_to_its_published_session_not_its_completion(
    db_session, published
):
    _scan(
        db_session,
        completed_at=_after_close(FRIDAY),
        published_source={
            "data_mode": "last_published",
            "market": "US",
            "as_of_date": "2026-12-08",
        },
    )

    scan = _read(db_session)["scan"]

    assert (
        scan["as_of_date"],
        scan["missed_sessions"],
        scan["is_stale"],
        scan["stale_reason"],
    ) == ("2026-12-08", 3, True, "stale_after_missed_session")


def test_staleness_is_unknown_when_the_calendar_cannot_answer(db_session, published):
    class ExpiredCalendar:
        def last_completed_trading_day(self, market, now=None):
            raise RuntimeError("calendar coverage expired")

    _scan(db_session)

    scan = _read(db_session, calendar=ExpiredCalendar())["scan"]

    assert (scan["is_stale"], scan["missed_sessions"], scan["stale_reason"]) == (
        None,
        None,
        "calendar_unavailable",
    )


def test_a_pinned_scan_replaces_the_latest_one(db_session, published):
    older = _scan(
        db_session,
        rows=[("AMD", _row())],
        completed_at=_after_close(FRIDAY - timedelta(days=1)),
    )
    _scan(db_session)
    custom = _scan(db_session, universe_type="custom", rows=[("MU", _row())])

    pinned = _read(db_session, scan_id=older.scan_id)
    watchlist = _read(db_session, scan_id=custom.scan_id)

    assert pinned["scan"]["scan_id"] == older.scan_id
    assert _by_symbol(pinned)["AMD"]["status"] == "matched"
    assert watchlist["scan"]["universe_type"] == "custom"
    assert watchlist["coverage"]["matched_in_scan"] == 1


def test_a_pinned_symbol_list_scan_takes_its_market_from_its_published_source(
    db_session, published
):
    tagged = _scan(
        db_session,
        None,
        universe_type="custom",
        rows=[("MU", _row())],
        published_source={"market": "US", "as_of_date": "2026-12-11"},
    )
    untagged = _scan(db_session, None, universe_type="custom", rows=[("MU", _row())])

    view = _read(db_session, scan_id=tagged.scan_id)
    with pytest.raises(ScanIncompatible) as raised:
        _read(db_session, scan_id=untagged.scan_id)

    assert view["scan"]["scan_id"] == tagged.scan_id
    assert view["scan"]["as_of_date"] == "2026-12-11"
    assert view["coverage"]["matched_in_scan"] == 1
    assert str(raised.value) == "scan_market_mismatch"


@pytest.mark.parametrize("bad_as_of", ["not-a-date", "2026-12-11T00:00:00Z", 20261211])
def test_malformed_published_source_as_of_date_falls_back_to_completed_at(
    db_session, published, bad_as_of
):
    scan = _scan(
        db_session,
        completed_at=datetime(2026, 12, 11, 22, 0, tzinfo=timezone.utc),
        published_source={"market": "US", "as_of_date": bad_as_of},
    )

    view = _read(db_session, scan_id=scan.scan_id)

    assert view["scan"]["as_of_date"] == "2026-12-11"
    assert view["scan"]["missed_sessions"] == 0
    assert view["scan"]["is_stale"] is False
    assert view["scan"]["stale_reason"] is None


def test_scan_result_repo_get_by_symbols_normalizes_and_skips_blanks(db_session):
    from app.infra.db.repositories.scan_result_repo import SqlScanResultRepository

    scan = _scan(db_session, rows=[("MU", _row(rs=91.0)), ("0700.HK", _row(rs=84.0))])
    repo = SqlScanResultRepository(db_session)

    assert repo.get_by_symbols(scan.scan_id, []) == {}
    assert repo.get_by_symbols(scan.scan_id, ["", "   "]) == {}
    found = repo.get_by_symbols(scan.scan_id, [" mu ", "MU", "0700.hk", ""])
    assert set(found) == {"MU", "0700.HK"}
    assert found["MU"].extended_fields["rs_rating"] == 91.0


@pytest.mark.parametrize(
    ("scan_kwargs", "error", "code"),
    [
        ({"market": "HK"}, ScanIncompatible, "scan_market_mismatch"),
        ({"status": "running"}, ScanIncompatible, "scan_not_completed"),
        (None, ScanNotFound, "scan_not_found"),
    ],
)
def test_an_unusable_pinned_scan_is_refused(
    db_session, published, scan_kwargs, error, code
):
    scan_id = _scan(db_session, **scan_kwargs).scan_id if scan_kwargs else "missing"

    with pytest.raises(error) as raised:
        _read(db_session, scan_id=scan_id)

    assert str(raised.value) == code


@pytest.mark.parametrize("source", ["scan_results", "feature_run"])
def test_query_count_does_not_grow_with_company_count(db_session, scaffold, source):
    small, large = str(uuid4()), str(uuid4())
    symbols = [f"S{index:03d}" for index in range(100)]
    _publish(
        db_session,
        scaffold,
        [
            _theme(small, "Small", [_member(i, s) for i, s in enumerate(symbols[:10])]),
            _theme(large, "Large", [_member(i, s) for i, s in enumerate(symbols)]),
        ],
        published_at=NOW - timedelta(days=1),
    )
    if source == "feature_run":
        _scan(
            db_session,
            run=_published_run(db_session, FRIDAY, [(s, {"stage": 2}) for s in symbols]),
        )
    else:
        _scan(db_session, rows=[(symbol, _row()) for symbol in symbols])
    engine = db_session.get_bind()

    def statements(theme_id):
        db_session.expunge_all()
        executed = []

        def record(*args):
            executed.append(args[2])

        event.listen(engine, "before_cursor_execute", record)
        try:
            view = read_theme_companies(db_session, theme_id, market="US", now=NOW)
        finally:
            event.remove(engine, "before_cursor_execute", record)
        return view["coverage"]["matched_in_scan"], len(executed)

    statements(large)
    small_matched, small_count = statements(small)
    large_matched, large_count = statements(large)

    assert (small_matched, large_matched) == (10, 100)
    assert small_count == large_count


async def _get(db_session, path, params=None):
    app = FastAPI()
    app.include_router(economic_themes.router, prefix="/api/v1/economic-themes")

    def session_override():
        yield db_session

    app.dependency_overrides[get_db] = session_override
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        return await client.get(path, params=params)


@pytest.mark.asyncio
async def test_endpoint_follows_a_merge_and_keeps_a_pinned_generation(
    db_session, scaffold
):
    target = str(uuid4())
    first = _publish(
        db_session,
        scaffold,
        [_theme(THEME, "AI Memory", MEMBERS), _theme(target, "Chips", [_member(9, "INTC")])],
        published_at=NOW - timedelta(days=2),
    )
    _publish(
        db_session,
        scaffold,
        [_theme(target, "Chips", [_member(9, "INTC")])],
        published_at=NOW - timedelta(days=1),
        redirects=[(THEME, target)],
    )
    _scan(db_session, rows=[("INTC", _row()), ("MU", _row())])
    path = f"/api/v1/economic-themes/{THEME}/companies"

    current = await _get(db_session, path, {"market": "us"})
    pinned = await _get(db_session, path, {"market": "US", "generation_id": str(first)})

    assert current.status_code == pinned.status_code == 200
    assert current.json()["requested_economic_theme_id"] == THEME
    assert current.json()["economic_theme_id"] == target
    assert current.json()["market"] == "US"
    assert [row["canonical_symbol"] for row in current.json()["companies"]] == ["INTC"]
    assert pinned.json()["generation_id"] == str(first)
    assert pinned.json()["economic_theme_id"] == THEME
    assert [row["canonical_symbol"] for row in pinned.json()["companies"]] == [
        "MU",
        "NVDA",
        "AMD",
    ]
    assert pinned.json()["companies_contract_version"] == "economic-theme-companies-v1"


@pytest.mark.asyncio
async def test_endpoint_reports_each_refusal_with_a_code(db_session, published):
    hk_scan = _scan(db_session, "HK")
    path = f"/api/v1/economic-themes/{THEME}/companies"

    cases = [
        ({"market": "XX"}, 422, "unsupported_market"),
        ({"market": "US", "generation_id": str(uuid4())}, 404, "generation_not_found"),
        ({"market": "US", "scan_id": "missing"}, 404, "scan_not_found"),
        ({"market": "US", "scan_id": hk_scan.scan_id}, 422, "scan_market_mismatch"),
    ]
    for params, status, code in cases:
        response = await _get(db_session, path, params)
        assert (response.status_code, response.json()["detail"]) == (
            status,
            {"code": code},
        )
    unknown = await _get(
        db_session, f"/api/v1/economic-themes/{uuid4()}/companies", {"market": "US"}
    )
    assert (unknown.status_code, unknown.json()["detail"]) == (
        404,
        {"code": "economic_theme_not_found"},
    )
    assert (await _get(db_session, path)).status_code == 422

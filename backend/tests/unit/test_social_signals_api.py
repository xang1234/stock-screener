from __future__ import annotations

import httpx
import pytest

from app.database import get_db
from app.main import app


@pytest.fixture
def social_runtime(db_session):
    from app.services.social_source_admin_service import SocialSourceAdminService

    admin = SocialSourceAdminService(db_session)
    admin.ensure_seed_sources()
    return admin


async def _request(db_session, method, path, **kwargs):
    app.dependency_overrides[get_db] = lambda: db_session
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            return await client.request(method, path, **kwargs)
    finally:
        app.dependency_overrides.pop(get_db, None)


def _publish_rows(
    db, records, *, observations=None, context=None,
    theme_evidence=None, projection=None, generated_at=None, published_at=None,
    before_publish=None,
):
    from app.infra.db.models.social_signals import (
        SocialSignalRun, SocialSignalRunPointer, SocialSignalSnapshot,
    )
    from app.infra.db.repositories.social_signal_writer import serialized

    run = SocialSignalRun(
        id="published-1", registry_id=1, registry_version=2,
        mode="live", provider="official", status="running",
        source_outcomes_json={
            "1": {"read_status": "success", "history_status": "limited"},
            "2": {"read_status": "success", "history_status": "limited"},
        },
        application_progress_json={
            "sources": {
                "1": {"list_id": "111", "name": "One", "version": 1},
                "2": {"list_id": "222", "name": "Two", "version": 1},
            },
            "observations": observations or {"1": {}, "2": {}},
        },
        prepared_json={
            "context": context or {"formula_version": "social-signal-v1"},
            "theme_evidence": theme_evidence or [],
            "projection": projection or {},
        },
        feature_run_ids_json={}, exposure_dates_json={}, coverage_json={},
        created_at=generated_at or records[0].latest_mention,
        completed_at=published_at or records[0].latest_mention,
        published_at=published_at or records[0].latest_mention,
    )
    db.add(run)
    db.flush()
    for record in records:
        db.add(SocialSignalSnapshot(
            run_id=run.id, window_days=record.window_days,
            candidate_key=record.candidate_key,
            canonical_symbol=record.canonical_symbol or None,
            market=record.market, state=record.candidate_state,
            social_score=record.social_score,
            confirmation_score=record.confirmation_score,
            queue_score=record.queue_score,
            explanation_json={"record": serialized(record), "evidence_run_id": run.id},
            coverage_json={"evidence_run_id": run.id, "reasons": list(record.coverage)},
            resolution_policy_version="social-resolution-v1",
            formula_version=record.formula_version,
            latest_mention=record.latest_mention,
            mention_count=record.mention_count,
            observed_list_count=record.observed_list_count,
            enabled_list_count=record.enabled_list_count,
            normalization_scope=record.normalization_scope,
        ))
    if before_publish is not None:
        before_publish(run)  # pinned work can only be linked while running
    db.commit()
    run = db.get(SocialSignalRun, "published-1")
    assert run.status == "running"
    run.status = "published"
    db.add(SocialSignalRunPointer(key="latest_published", run_id=run.id))
    db.commit()


@pytest.mark.asyncio
async def test_social_read_routes_require_server_session(db_session, monkeypatch):
    from app.services import server_auth

    monkeypatch.setattr(server_auth.settings, "server_auth_enabled", True)
    monkeypatch.setattr(server_auth.settings, "server_auth_password", "server-secret")
    monkeypatch.setattr(server_auth.settings, "server_auth_session_secret", "signing-secret")

    response = await _request(
        db_session,
        "GET",
        "/api/v1/social-signals/queue?market=US&window=7d",
    )
    assert response.status_code == 401


@pytest.mark.asyncio
async def test_off_runtime_returns_typed_unsupported_summary(
    db_session, social_runtime, monkeypatch
):
    from app.services import server_auth

    monkeypatch.setattr(server_auth.settings, "server_auth_enabled", False)
    response = await _request(
        db_session, "GET", "/api/v1/social-signals/summary?market=US"
    )

    assert response.status_code == 200
    assert {key: response.json()[key] for key in (
        "supported", "available", "reason_code", "market"
    )} == {
        "supported": False,
        "available": False,
        "reason_code": "social_signals_disabled",
        "market": "US",
    }


@pytest.mark.asyncio
async def test_live_without_publication_is_typed_unavailable(
    db_session, social_runtime, monkeypatch
):
    from app.services import server_auth

    monkeypatch.setattr(server_auth.settings, "server_auth_enabled", False)
    runtime = social_runtime.read_runtime()
    social_runtime.apply_runtime("live", "official", runtime.version, "admin")

    response = await _request(
        db_session,
        "GET",
        "/api/v1/social-signals/queue?market=US&window=7d&view=actionable&rank_mode=blended&page=1&page_size=50",
    )

    assert response.status_code == 200
    payload = response.json()
    assert {key: payload[key] for key in (
        "supported", "available", "reason_code", "market", "window", "view",
        "rank_mode", "page", "page_size", "total", "items",
    )} == {
        "supported": True,
        "available": False,
        "reason_code": "no_published_run",
        "market": "US",
        "window": "7d",
        "view": "actionable",
        "rank_mode": "blended",
        "page": 1,
        "page_size": 50,
        "total": 0,
        "items": [],
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(("second_status", "expected_status"), [
    ("success", "processing"),
    ("failed", "collection_failed"),
])
async def test_unpublished_queue_shows_attempt_status_and_admin_health_the_detail(
    db_session, social_runtime, monkeypatch, second_status, expected_status
):
    from datetime import datetime, timezone

    from app.infra.db.models.social_signals import SocialSignalRun
    from app.services import server_auth

    monkeypatch.setattr(server_auth.settings, "server_auth_enabled", False)
    runtime = social_runtime.read_runtime()
    current = social_runtime.apply_runtime(
        "live", "xui", runtime.version, "admin"
    )
    started = datetime(2026, 9, 8, 5, 49, 14, tzinfo=timezone.utc)
    db_session.add(SocialSignalRun(
        id="failed-collection-1", registry_id=1,
        registry_version=current.version, mode="live", provider="xui",
        status="running",
        source_outcomes_json={
            "1": {
                "read_status": "failed", "processing_status": "failed",
                "history_status": "limited", "received_count": 0,
                "coverage_reason_codes": ["provider_unavailable"],
            },
            "2": {
                "read_status": second_status, "processing_status": "pending",
                "history_status": "warming_up", "received_count": 50,
                "coverage_reason_codes": ["bounded_provider_read"],
            },
        },
        application_progress_json={
            "sources": {
                "1": {"name": "Minervini", "list_id": "private-list-1"},
                "2": {"name": "AI Investing", "list_id": "private-list-2"},
            },
            "observations": {"2": {"observed_at": started.isoformat()}},
        },
        feature_run_ids_json={}, exposure_dates_json={}, coverage_json={},
        created_at=started,
    ))
    db_session.commit()

    response = await _request(
        db_session, "GET",
        "/api/v1/social-signals/queue?market=US&window=7d",
    )

    assert response.status_code == 200
    assert response.json()["latest_attempt"] == {"status": expected_status}
    encoded = response.text.lower()
    assert "private-list-1" not in encoded
    assert "minervini" not in encoded

    from app.api.v1 import config

    monkeypatch.setattr(config.settings, "admin_api_key", "admin-secret")
    monkeypatch.setattr("app.services.redis_pool.get_coordination_redis_client", lambda: None)
    operations = await _request(db_session, "GET", "/api/v1/operations/social-signals")
    assert operations.status_code == 200
    assert operations.json()["run_status"] == "running"
    assert "latest_live_attempt" not in operations.json()
    assert "minervini" not in operations.text.lower()
    assert "ai investing" not in operations.text.lower()

    health = await _request(
        db_session, "GET", "/api/v1/social-signals/admin/health",
        headers={"X-Admin-Key": "admin-secret"},
    )
    assert health.status_code == 200
    assert health.json()["latest_live_attempt"] == {
        "run_id": "failed-collection-1",
        "status": expected_status,
        "failure_reason": None,
        "started_at": "2026-09-08T05:49:14+00:00",
        "completed_at": None,
        "sources": [
            {
                "name": "Minervini", "read_status": "failed",
                "received_count": 0, "history_status": "limited",
                "reason_codes": ["provider_unavailable"],
            },
            {
                "name": "AI Investing", "read_status": second_status,
                "received_count": 50, "history_status": "warming_up",
                "reason_codes": ["bounded_provider_read"],
            },
        ],
        "unanalyzed_posts": 0,
    }


@pytest.mark.parametrize(("run_status", "failure", "expected"), [
    ("failed", {"reason_code": "analysis_failed"}, "analysis_failed"),
    ("failed", {"reason_code": "publication_failed"}, "publication_failed"),
    ("staged", None, "not_published"),
    ("failed", {"reason_code": "something_new"}, "not_published"),
    ("published", None, None),
])
def test_latest_live_attempt_says_why_a_collected_run_did_not_publish(
    db_session, social_runtime, run_status, failure, expected
):
    from datetime import datetime, timezone

    from app.infra.db.models.social_signals import SocialSignalRun
    from app.services.social_signal_query_service import SocialSignalQueries

    runtime = social_runtime.read_runtime()
    current = social_runtime.apply_runtime("live", "xui", runtime.version, "admin")
    progress = {"sources": {"1": {"name": "Minervini", "list_id": "private-list-1"}}}
    if failure:
        progress["failure"] = failure
    db_session.add(SocialSignalRun(
        id="run-1", registry_id=1, registry_version=current.version, mode="live", provider="xui",
        status=run_status,
        source_outcomes_json={"1": {"read_status": "success", "history_status": "limited", "received_count": 3}},
        application_progress_json=progress,
        feature_run_ids_json={}, exposure_dates_json={}, coverage_json={},
        created_at=datetime(2026, 9, 8, 5, 49, 14, tzinfo=timezone.utc),
    ))
    db_session.commit()

    attempt = SocialSignalQueries(db_session).latest_live_attempt()

    assert (attempt["status"], attempt["failure_reason"]) == (
        "published" if run_status == "published" else "failed", expected)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "query",
    [
        "market=XX&window=7d",
        "market=US&window=3d",
        "market=US&window=7d&view=invalid",
        "market=US&window=7d&rank_mode=invalid",
        "market=US&window=7d&page_size=101",
    ],
)
async def test_queue_rejects_unsupported_controls(db_session, monkeypatch, query):
    from app.services import server_auth

    monkeypatch.setattr(server_auth.settings, "server_auth_enabled", False)
    response = await _request(
        db_session, "GET", f"/api/v1/social-signals/queue?{query}"
    )
    assert response.status_code == 422


@pytest.mark.asyncio
async def test_published_queue_keeps_rank_modes_and_unranked_sections_separate(
    db_session, social_runtime, monkeypatch
):
    from datetime import datetime, timezone
    from decimal import Decimal
    from app.domain.social_signals.records import SocialSnapshotRecord
    from app.services import server_auth

    monkeypatch.setattr(server_auth.settings, "server_auth_enabled", False)
    runtime = social_runtime.read_runtime()
    social_runtime.apply_runtime("live", "official", runtime.version, "admin")
    now = datetime(2026, 9, 7, 12, tzinfo=timezone.utc)

    def row(key, state, social, confirmation, queue, symbol, market="US"):
        return SocialSnapshotRecord(
            "published-1", key, symbol or None, market, state,
            Decimal(str(social)) if social is not None else None,
            Decimal(str(confirmation)) if confirmation is not None else None,
            Decimal(str(queue)) if queue is not None else None,
            (("state_reasons", state),), (), now, symbol, key, 7, 2, 2, 2,
        )

    _publish_rows(db_session, (
        row("US:AAA", "actionable", 90, 15, 60, "AAA"),
        row("US:BBB", "actionable", 70, 95, 80, "BBB"),
        row("US:SPY", "context", None, None, None, "SPY"),
        row("unresolved:z", "unresolved", None, None, None, "$ZZZ", None),
    ))

    blended = await _request(
        db_session, "GET",
        "/api/v1/social-signals/queue?market=US&window=7d&view=all&rank_mode=blended",
    )
    pure = await _request(
        db_session, "GET",
        "/api/v1/social-signals/queue?market=US&window=7d&view=all&rank_mode=pure_social",
    )
    actionable = await _request(
        db_session, "GET",
        "/api/v1/social-signals/queue?market=US&window=7d&view=actionable&rank_mode=blended",
    )

    assert [item["canonical_symbol"] for item in blended.json()["items"]] == [
        "BBB", "AAA",
    ]
    assert [item["canonical_symbol"] for item in pure.json()["items"]] == [
        "AAA", "BBB",
    ]
    assert [item["canonical_symbol"] for item in actionable.json()["items"]] == [
        "BBB", "AAA",
    ]
    assert pure.json()["items"][0]["confirmation_score"] == 15.0

    context = await _request(
        db_session, "GET",
        "/api/v1/social-signals/context?market=US&window=7d&page=1&page_size=50",
    )
    unresolved = await _request(
        db_session, "GET",
        "/api/v1/social-signals/unresolved?window=7d&page=1&page_size=50",
    )
    assert [item["canonical_symbol"] for item in context.json()["items"]] == ["SPY"]
    assert unresolved.status_code == 200
    assert [item["canonical_symbol"] for item in unresolved.json()["items"]] == ["$ZZZ"]
    assert unresolved.json()["market"] is None


def test_reader_takes_a_null_market_only_for_unresolved_rows(db_session):
    from contextlib import nullcontext
    from app.infra.db.repositories.published_social_signal_reader import (
        PublishedSocialSignalReader,
    )

    reader = PublishedSocialSignalReader(lambda: nullcontext(db_session))

    with pytest.raises(ValueError, match="invalid_market_or_window"):
        reader.queue(None, 7, "context", "blended", 1, 50, run_id="published-1")
    assert reader.queue(None, 7, "unresolved", "blended", 1, 50, run_id="published-1").total == 0


def test_published_queue_freshness_uses_oldest_successful_collection(
    db_session, social_runtime, monkeypatch,
):
    from datetime import datetime, timedelta, timezone
    from decimal import Decimal

    from app.domain.social_signals.records import SocialSnapshotRecord
    from app.services.social_signal_query_service import SocialSignalQueries

    runtime = social_runtime.read_runtime()
    social_runtime.apply_runtime("live", "official", runtime.version, "admin")
    now = datetime(2026, 9, 7, 12, tzinfo=timezone.utc)
    monkeypatch.setattr("app.services.social_signal_query_service.settings.social_stale_after_hours", 7)
    record = SocialSnapshotRecord(
        "published-1", "US:AAA", "AAA", "US", "actionable",
        Decimal("82"), Decimal("79"), Decimal("81"), (), (), now,
        "AAA", "US:AAA", 7, 4, 2, 2,
    )
    _publish_rows(db_session, (record,), observations={
        "1": {"observed_at": (now - timedelta(hours=8)).isoformat()},
        "2": {"observed_at": (now - timedelta(hours=1)).isoformat()},
    }, generated_at=now, published_at=now)

    payload = SocialSignalQueries(
        db_session, clock=lambda: now,
    ).queue(
        market="US", window="7d", view="actionable",
        rank_mode="blended", page=1, page_size=50,
    )

    assert payload["stale"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize(("feature_freshness", "sessions_behind"), [
    ({"fresh": True, "reason": None, "sessions_behind": 1}, 1),
    ({"fresh": False, "reason": "stale_session", "sessions_behind": 2}, None),
])
async def test_published_queue_exposes_frozen_candidate_context(
    db_session, social_runtime, monkeypatch, feature_freshness, sessions_behind
):
    from datetime import datetime, timezone
    from decimal import Decimal
    from app.domain.social_signals.records import SocialSnapshotRecord
    from app.services import server_auth

    monkeypatch.setattr(server_auth.settings, "server_auth_enabled", False)
    runtime = social_runtime.read_runtime()
    social_runtime.apply_runtime("live", "official", runtime.version, "admin")
    now = datetime(2026, 9, 7, 12, tzinfo=timezone.utc)
    record = SocialSnapshotRecord(
        "published-1", "US:AAA", "AAA", "US", "actionable",
        Decimal("82"), Decimal("79"), Decimal("81"),
        (("state_reasons", "legacy_reason"),), (), now, "AAA", "US:AAA",
        7, 4, 2, 2,
    )
    context = {
        "formula_version": "social-signal-v1",
        "candidates": [{
            "candidate_key": "US:AAA",
            "window_days": 7,
            "state_input": {
                "security_kind": "stock", "setup_score": "77",
                "setup_ready": True, "market_exposure": "65",
            },
            "state_decision": {"reasons": ["setup_ready", "theme_confirmed"]},
            "social_result": {
                "components": [["authors", {"value": "80"}]],
                "acceleration": "2.5", "post_memberships": ["111"],
            },
            "confirmation": {"components": [
                ["setup", {"value": "77"}],
                ["rs", {"value": "91"}],
                ["group", {"value": "88"}],
                ["theme", {
                    "value": "83", "selected_key": "ai_infrastructure",
                }],
            ]},
        }],
        "market_batches": [{
            "inputs": [{
                "candidate_key": "US:AAA", "rs_rating_1m": "89",
                "rs_rating_3m": "93", "group_rank": 4,
            }],
            "facts": [["AAA", {"feature_freshness": {
                "required_session": "2026-09-04", "actual_session": "2026-09-03",
                **feature_freshness,
            }}]],
        }],
    }
    _publish_rows(db_session, (record,), context=context)

    response = await _request(
        db_session, "GET",
        "/api/v1/social-signals/queue?market=US&window=7d",
    )

    assert response.status_code == 200
    explanation = response.json()["items"][0]["explanation"]
    assert explanation["state_reasons"] == ["setup_ready", "theme_confirmed"]
    assert explanation["security_kind"] == "stock"
    assert explanation["setup_score"] == "77"
    assert explanation["readiness"] == "ready"
    assert explanation["market_exposure"] == "65"
    assert explanation["rs_rating_1m"] == "89"
    assert explanation["rs_rating_3m"] == "93"
    assert explanation["group_rank"] == 4
    assert explanation["theme"] == "ai_infrastructure"
    assert explanation["acceleration"] == "2.5"
    assert explanation["post_memberships"] == ["111"]
    assert explanation["source_names"] == ["One"]
    assert explanation["feature_sessions_behind"] == sessions_behind
    assert explanation["feature_required_session"] == "2026-09-04"


def _publish_states(db, rows, *, exposure):
    from datetime import datetime, timezone
    from decimal import Decimal
    from app.domain.social_signals.records import SocialSnapshotRecord

    now = datetime(2026, 10, 31, 12, tzinfo=timezone.utc)
    records = tuple(SocialSnapshotRecord(
        "published-1", f"US:{symbol}", symbol, "US", state,
        *(None if queue is None else Decimal(queue),) * 3,
        (("state_reasons", ",".join(reasons)),), (), now, symbol, f"US:{symbol}",
        7, 4, 2, 2,
    ) for symbol, state, reasons, queue in rows)
    _publish_rows(db, records, context={
        "formula_version": "social-signal-v1",
        "candidates": [{
            "candidate_key": f"US:{symbol}", "window_days": 7,
            "state_input": {"market_exposure": exposure},
            "state_decision": {"reasons": reasons},
        } for symbol, _, reasons, _ in rows],
        "market_batches": [{
            "inputs": [{"candidate_key": f"US:{symbol}"} for symbol, *_ in rows],
            "facts": [[symbol, {"feature_freshness": {
                "required_session": "2026-10-30", "fresh": "stale_features" not in reasons,
            }}] for symbol, _, reasons, _ in rows],
        }],
    })


@pytest.mark.asyncio
@pytest.mark.parametrize(("rows", "exposure", "symbols", "fallback"), [
    pytest.param([
        ("AAA", "watch", ["setup_not_ready"], 80),
        ("BBB", "risk_off", ["market_exposure_below_50"], 90),
        ("CCC", "risk_off", ["market_exposure_below_50"], 70),
    ], "42", ["AAA"], {
        "from": "actionable", "to": "watch",
        "reason_code": "market_exposure_below_50",
        "reason_params": {"market_exposure": "42", "floor": 50},
        "watch_count": 1, "risk_off_count": 2,
    }, id="ready_setups_under_risk_off"),
    pytest.param([
        ("BBB", "risk_off", ["market_exposure_below_50"], 90),
        ("CCC", "risk_off", ["market_exposure_below_50"], 70),
    ], "42", [], {
        "from": "actionable", "to": "watch",
        "reason_code": "market_exposure_below_50",
        "reason_params": {"market_exposure": "42", "floor": 50},
        "watch_count": 0, "risk_off_count": 2,
    }, id="watch_empty_risk_off_full"),
    pytest.param([
        ("AAA", "watch", ["missing_setup_readiness", "stale_features"], 80),
        ("BBB", "watch", ["missing_setup_readiness", "stale_features"], 70),
        ("CCC", "watch", ["setup_not_ready"], 60),
    ], "65", ["AAA", "BBB", "CCC"], {
        "from": "actionable", "to": "watch", "reason_code": "stale_features",
        "reason_params": {"count": 2, "required_session": "2026-10-30"},
        "watch_count": 3, "risk_off_count": 0,
    }, id="stale_features_name_their_session"),
    pytest.param([
        ("AAA", "watch", ["stale_features", "missing_setup_readiness"], 80),
        ("BBB", "watch", ["missing_setup_readiness"], 70),
        ("CCC", "watch", ["missing_setup_score"], 60),
    ], "65", ["AAA", "BBB", "CCC"], {
        "from": "actionable", "to": "watch", "reason_code": "stale_features",
        "reason_params": {"count": 1, "required_session": "2026-10-30"},
        "watch_count": 3, "risk_off_count": 0,
    }, id="stale_features_outrank_a_more_common_shared_reason"),
    pytest.param([
        ("AAA", "watch", ["stale_features"], 80),
        ("BBB", "watch", ["setup_not_ready"], 70),
        ("CCC", "watch", ["setup_not_ready"], 60),
    ], "65", ["AAA", "BBB", "CCC"], {
        "from": "actionable", "to": "watch", "reason_code": "stale_features",
        "reason_params": {"count": 1, "required_session": "2026-10-30"},
        "watch_count": 3, "risk_off_count": 0,
    }, id="stale_features_outrank_a_more_common_reason"),
    pytest.param([
        ("AAA", "watch", ["setup_not_ready"], 80),
        ("BBB", "watch", ["liquidity_rejected"], 70),
        ("CCC", "watch", ["setup_not_ready"], 60),
    ], "65", ["AAA", "BBB", "CCC"], {
        "from": "actionable", "to": "watch", "reason_code": "setup_not_ready",
        "reason_params": {"count": 2}, "watch_count": 3, "risk_off_count": 0,
    }, id="most_common_watch_reason"),
    pytest.param([
        ("AAA", "actionable", [], 80),
        ("BBB", "watch", ["setup_not_ready"], 70),
    ], "65", ["AAA"], None, id="actionable_rows_need_no_fallback"),
    pytest.param([
        ("SPY", "context", ["market_context"], None),
    ], "65", [], None, id="nothing_to_fall_back_to"),
])
async def test_empty_actionable_falls_back_to_watch_with_a_reason(
    db_session, social_runtime, monkeypatch, rows, exposure, symbols, fallback,
):
    from app.services import server_auth

    monkeypatch.setattr(server_auth.settings, "server_auth_enabled", False)
    runtime = social_runtime.read_runtime()
    social_runtime.apply_runtime("live", "official", runtime.version, "admin")
    _publish_states(db_session, rows, exposure=exposure)

    response = await _request(
        db_session, "GET",
        "/api/v1/social-signals/queue?market=US&window=7d&view=actionable",
    )

    payload = response.json()
    assert response.status_code == 200
    assert [item["canonical_symbol"] for item in payload["items"]] == symbols
    assert payload["total"] == len(symbols)
    assert payload["view"] == "actionable"
    assert payload["fallback"] == fallback
    summary = await _request(db_session, "GET", "/api/v1/social-signals/summary?market=US")
    assert [item["canonical_symbol"] for item in summary.json()["top_signals"]] == [
        symbol for symbol, state, *_ in rows if state == "actionable"
    ]
    assert summary.json()["fallback"] == fallback


@pytest.mark.asyncio
async def test_filtered_empty_actionable_does_not_fall_back_to_watch(
    db_session, social_runtime, monkeypatch,
):
    from app.services import server_auth

    monkeypatch.setattr(server_auth.settings, "server_auth_enabled", False)
    runtime = social_runtime.read_runtime()
    social_runtime.apply_runtime("live", "official", runtime.version, "admin")
    _publish_states(db_session, [
        ("AAA", "watch", ["setup_not_ready"], 80),
        ("BBB", "watch", ["setup_not_ready"], 70),
    ], exposure="65")
    path = "/api/v1/social-signals/queue?market=US&window=7d&view=actionable"

    filtered = (await _request(db_session, "GET", f"{path}&ticker=AAA")).json()
    unfiltered = (await _request(db_session, "GET", path)).json()

    assert (filtered["total"], filtered["items"], filtered["fallback"]) == (0, [], None)
    assert unfiltered["fallback"]["reason_code"] == "setup_not_ready"
    assert [item["canonical_symbol"] for item in unfiltered["items"]] == ["AAA", "BBB"]


@pytest.mark.asyncio
async def test_watch_fallback_pages_the_watch_rows(db_session, social_runtime, monkeypatch):
    from app.services import server_auth

    monkeypatch.setattr(server_auth.settings, "server_auth_enabled", False)
    runtime = social_runtime.read_runtime()
    social_runtime.apply_runtime("live", "official", runtime.version, "admin")
    _publish_states(db_session, [
        ("AAA", "watch", ["setup_not_ready"], 80),
        ("BBB", "watch", ["stale_features"], 70),
        ("CCC", "watch", ["setup_not_ready"], 60),
    ], exposure="65")

    payload = (await _request(
        db_session, "GET",
        "/api/v1/social-signals/queue?market=US&window=7d&view=actionable&page=2&page_size=1",
    )).json()

    assert payload["total"] == 3
    assert [item["canonical_symbol"] for item in payload["items"]] == ["BBB"]
    assert payload["items"][0]["explanation"]["state_reasons"] == ["stale_features"]
    assert payload["fallback"]["reason_params"] == {"count": 1, "required_session": "2026-10-30"}


def _publish_empty_run_during_reads(db, monkeypatch):
    """After each published-row read, point latest_published at an empty newer run."""
    from app.infra.db.models.social_signals import SocialSignalRun, SocialSignalRunPointer
    from app.infra.db.repositories.published_social_signal_reader import (
        PublishedSocialSignalReader,
    )

    old = db.get(SocialSignalRun, "published-1")
    db.add(SocialSignalRun(
        id="published-2", registry_id=1, registry_version=2, mode="live",
        provider="official", status="published", source_outcomes_json={},
        application_progress_json={"sources": {}, "observations": {}},
        prepared_json={"context": {}}, feature_run_ids_json={},
        exposure_dates_json={}, coverage_json={}, created_at=old.created_at,
        completed_at=old.completed_at, published_at=old.published_at,
    ))
    db.commit()
    read = PublishedSocialSignalReader.queue

    def publish_during_read(self, *args, **kwargs):
        page = read(self, *args, **kwargs)
        db.get(SocialSignalRunPointer, "latest_published").run_id = "published-2"
        db.flush()
        return page

    monkeypatch.setattr(PublishedSocialSignalReader, "queue", publish_during_read)


@pytest.mark.asyncio
async def test_watch_fallback_reads_the_run_the_actionable_read_used(
    db_session, social_runtime, monkeypatch,
):
    from app.services import server_auth

    monkeypatch.setattr(server_auth.settings, "server_auth_enabled", False)
    runtime = social_runtime.read_runtime()
    social_runtime.apply_runtime("live", "official", runtime.version, "admin")
    _publish_states(db_session, [("AAA", "watch", ["setup_not_ready"], 80)], exposure="65")
    _publish_empty_run_during_reads(db_session, monkeypatch)

    payload = (await _request(
        db_session, "GET",
        "/api/v1/social-signals/queue?market=US&window=7d&view=actionable",
    )).json()

    assert payload["run_id"] == "published-1"
    assert [item["canonical_symbol"] for item in payload["items"]] == ["AAA"]
    assert payload["fallback"]["reason_code"] == "setup_not_ready"


@pytest.mark.asyncio
async def test_summary_counts_sources_of_the_run_its_signals_came_from(
    db_session, social_runtime, monkeypatch,
):
    from app.services import server_auth

    monkeypatch.setattr(server_auth.settings, "server_auth_enabled", False)
    runtime = social_runtime.read_runtime()
    social_runtime.apply_runtime("live", "official", runtime.version, "admin")
    _publish_states(db_session, [("AAA", "actionable", [], 80)], exposure="65")
    _publish_empty_run_during_reads(db_session, monkeypatch)

    payload = (await _request(
        db_session, "GET", "/api/v1/social-signals/summary?market=US",
    )).json()

    assert [item["canonical_symbol"] for item in payload["top_signals"]] == ["AAA"]
    assert (payload["enabled_source_count"], payload["participating_source_count"]) == (2, 2)


@pytest.mark.asyncio
async def test_queue_filters_before_server_pagination(
    db_session, social_runtime, monkeypatch
):
    from datetime import datetime, timezone
    from decimal import Decimal

    from app.domain.social_signals.records import SocialSnapshotRecord
    from app.services import server_auth

    monkeypatch.setattr(server_auth.settings, "server_auth_enabled", False)
    runtime = social_runtime.read_runtime()
    social_runtime.apply_runtime("live", "official", runtime.version, "admin")
    now = datetime(2026, 9, 7, 12, tzinfo=timezone.utc)

    def record(symbol, score):
        return SocialSnapshotRecord(
            "published-1", f"US:{symbol}", symbol, "US", "actionable",
            Decimal(str(score)), Decimal("50"), Decimal(str(score)), (), (),
            now, symbol, f"US:{symbol}", 7, 1, 1, 2,
        )

    context = {
        "formula_version": "social-signal-v1",
        "candidates": [
            {
                "candidate_key": "US:AAA", "window_days": 7,
                "state_input": {"security_kind": "stock"},
                "social_result": {"post_memberships": [["post-a", ["2"]]]},
                "confirmation": {"components": [["theme", {"selected_key": "cooling"}]]},
            },
            {
                "candidate_key": "US:BBB", "window_days": 7,
                "state_input": {"security_kind": "etf"},
                "social_result": {"post_memberships": [["post-b", ["1"]]]},
                "confirmation": {"components": [["theme", {"selected_key": "banks"}]]},
            },
        ],
    }
    _publish_rows(db_session, (record("BBB", 90), record("AAA", 80)), context=context)

    response = await _request(
        db_session,
        "GET",
        "/api/v1/social-signals/queue?market=US&window=7d&view=all"
        "&page=1&page_size=1&source=Two&theme=cool&instrument=stock&ticker=AA",
    )

    assert response.status_code == 200
    assert response.json()["total"] == 1
    assert [item["canonical_symbol"] for item in response.json()["items"]] == ["AAA"]


@pytest.mark.asyncio
async def test_theme_pulse_keeps_social_and_market_strength_distinct(
    db_session, social_runtime, monkeypatch
):
    from datetime import datetime, timezone
    from decimal import Decimal
    from app.domain.social_signals.records import SocialSnapshotRecord
    from app.services import server_auth

    monkeypatch.setattr(server_auth.settings, "server_auth_enabled", False)
    runtime = social_runtime.read_runtime()
    social_runtime.apply_runtime("live", "official", runtime.version, "admin")
    now = datetime(2026, 9, 7, 12, tzinfo=timezone.utc)
    record = SocialSnapshotRecord(
        "published-1", "HK:0700", "0700", "HK", "watch",
        Decimal("84"), Decimal("71"), Decimal("78.8"), (), (), now,
        "0700", "HK:0700", 7, 2, 2, 2,
    )
    context = {"formula_version": "social-signal-v1", "candidates": [{
        "candidate_key": "HK:0700", "window_days": 7,
        "social_result": {"social_score": "84", "components": []},
        "confirmation": {"components": []}, "state_input": {},
        "state_decision": {"reasons": []},
    }]}
    evidence = [{
        "theme_key": "ai_datacentres", "market": "HK",
        "benchmark_symbol": "HSI", "accepted_company_count": 5,
        "components": [["basket_rs_vs_benchmark", "70"], ["avg_rs_rating", "72"]],
        "measured_company_counts": [["basket_rs_vs_benchmark", 4], ["avg_rs_rating", 4]],
        "reasons": [], "membership": [{"canonical_symbol": "0700"}],
    }]
    projection = {"proposals": [
        {"theme_key": "ai_datacentres"}, {"theme_key": "robotics"},
    ], "resolutions": [
        {"market": "HK", "symbol": "0700", "company_count_eligible": True,
         "company_id": "tencent"},
        {"market": "HK", "symbol": "9988", "company_count_eligible": True,
         "company_id": "alibaba"},
    ]}
    _publish_rows(
        db_session, (record,), context=context,
        theme_evidence=evidence, projection=projection,
    )

    response = await _request(
        db_session, "GET", "/api/v1/social-signals/theme-pulse?market=HK"
    )

    assert response.status_code == 200
    by_key = {item["theme_key"]: item for item in response.json()["items"]}
    assert by_key["ai_datacentres"]["social_strength"] == 84.0
    assert by_key["ai_datacentres"]["market_strength"] == 71.0
    assert by_key["ai_datacentres"]["measured_company_count"] == 4
    assert by_key["ai_datacentres"]["benchmark_symbol"] == "HSI"
    assert by_key["robotics"]["status"] == "discovering"
    assert by_key["robotics"]["social_strength"] is None
    assert by_key["robotics"]["market_strength"] is None


@pytest.mark.asyncio
async def test_evidence_is_run_scoped_canonical_and_limited_to_three_plain_excerpts(
    db_session, social_runtime, monkeypatch
):
    from datetime import datetime, timedelta, timezone
    from decimal import Decimal
    from app.domain.social_signals.records import SocialSnapshotRecord
    from app.infra.db.models.social_signals import SocialPostTicker, SocialSignalRun
    from app.models.stock_universe import StockUniverse
    from app.models.theme import ContentItem
    from app.services import server_auth
    from app.services.social_company_identity_service import SocialCompanyIdentityService

    monkeypatch.setattr(server_auth.settings, "server_auth_enabled", False)
    runtime = social_runtime.read_runtime()
    runtime = social_runtime.apply_runtime("live", "official", runtime.version, "admin")
    SocialCompanyIdentityService(db_session, admin_authorized=True).replace([
        {"symbol": "AAA", "company_id": "issuer-aaa",
         "verification_reference": "issuer register 2026-09-01",
         "verified_at": "2026-09-01T00:00:00+00:00"},
        {"symbol": "BBB", "company_id": "issuer-aaa",
         "verification_reference": "issuer register 2026-09-01",
         "verified_at": "2026-09-01T00:00:00+00:00"},
    ], expected_version=runtime.version, actor="test")
    now = datetime(2026, 9, 7, 12, tzinfo=timezone.utc)
    security = StockUniverse(symbol="AAA", market="US", exchange="NASDAQ", is_active=True)
    related_security = StockUniverse(
        symbol="BBB", market="HK", exchange="HKEX", is_active=True,
    )
    db_session.add_all([security, related_security])
    db_session.flush()
    inputs = []
    for number in range(4):
        item = ContentItem(
            source_id=1, source_type="twitter", external_id=f"p-{number}",
            content="x" * 400, url=f"https://example.invalid/{number}",
            author=f"author{number}", published_at=now - timedelta(hours=number),
            fetched_at=now,
        )
        db_session.add(item)
        db_session.flush()
        db_session.add(SocialPostTicker(
            content_item_id=item.id, candidate_key="US:AAA", raw_token="$AAA",
            stock_universe_id=security.id, canonical_symbol="AAA", market="US",
            mic="XNAS", local_code="AAA", resolution_state="resolved",
            resolution_policy_version="social-resolution-v1", explanation_json={},
        ))
        inputs.append({
            "content_item_id": item.id,
            "post": {
                "provider": "official", "provider_post_id": f"p-{number}",
                "source_id": "1", "text": "x" * 400,
                "url": f"https://example.invalid/{number}",
                "author_handle": f"author{number}",
                "created_at": (now - timedelta(hours=number)).isoformat(),
                "observed_at": now.isoformat(), "likes": number,
                "reposts": 0, "replies": 0, "quotes": None,
                "bookmarks": None, "views": None,
                "canonical_url": None, "is_repost": False,
                "quoted_text": None, "has_new_thesis": None,
                "canonical_claim_key": None,
            },
        })
    retained_input = inputs.pop(0)
    db_session.add(SocialSignalRun(
        id="older-evidence", registry_id=1, registry_version=2,
        mode="live", provider="official", status="completed",
        source_outcomes_json={
            "1": {"read_status": "success", "history_status": "limited"},
            "2": {"read_status": "success", "history_status": "limited"},
        },
        application_progress_json={
            "sources": {
                "1": {"list_id": "111", "name": "One", "version": 1},
                "2": {"list_id": "222", "name": "Two", "version": 1},
            },
            "observations": {
                "1": {"inputs": [retained_input]}, "2": {"inputs": []},
            },
        }, feature_run_ids_json={}, exposure_dates_json={}, coverage_json={},
        created_at=now - timedelta(days=1), completed_at=now - timedelta(days=1),
    ))
    db_session.commit()
    record = SocialSnapshotRecord(
        "published-1", "US:AAA", "AAA", "US", "watch",
        Decimal("80"), Decimal("50"), Decimal("68"),
        (("state_reasons", "setup_not_ready"),), (), now, "AAA", "US:AAA",
        7, 4, 1, 2,
    )
    observations = {
        "1": {"inputs": inputs, "observed_at": now.isoformat()},
        "2": {"inputs": [], "observed_at": now.isoformat()},
    }
    _publish_rows(db_session, (record,), observations=observations)

    response = await _request(
        db_session, "GET",
        "/api/v1/social-signals/candidates/US:AAA/evidence?window=7d",
    )

    assert response.status_code == 200
    payload = response.json()
    assert len(payload["posts"]) == 3
    assert payload["posts"][0]["post_id"] == "p-0"
    assert all(len(post["excerpt"]) <= 280 for post in payload["posts"])
    assert payload["posts"][0]["url"] == "https://x.com/author0/status/p-0"
    assert payload["posts"][0]["source_names"] == ["One"]
    assert payload["related_listings"] == [
        {"market": "HK", "canonical_symbol": "BBB"},
    ]


@pytest.mark.asyncio
async def test_evidence_lists_this_candidates_extracted_claims_supported_first(
    db_session, social_runtime, monkeypatch
):
    from dataclasses import asdict
    from datetime import datetime, timedelta, timezone
    from decimal import Decimal
    from app.domain.social_signals.records import (
        ExtractionClaim, ExtractionPostJudgment, ExtractionResult, SocialPostRecord,
        SocialSnapshotRecord,
    )
    from app.infra.db.models.social_analysis import SocialExtractionWork, SocialRunWork
    from app.models.stock_universe import StockUniverse
    from app.models.theme import ContentItem
    from app.services import server_auth
    from app.services.social_extraction_service import SocialExtractionService

    monkeypatch.setattr(server_auth.settings, "server_auth_enabled", False)
    runtime = social_runtime.read_runtime()
    social_runtime.apply_runtime("live", "official", runtime.version, "admin")
    now = datetime(2026, 9, 7, 12, tzinfo=timezone.utc)
    security = StockUniverse(symbol="AAA", market="US", exchange="NASDAQ", is_active=True)
    db_session.add_all([security, StockUniverse(symbol="ZZZ", market="US", is_active=True)])
    text = "$AAA signed a 20-year nuclear PPA with a hyperscaler; $ZZZ supplies the turbines"
    from hashlib import sha256
    from app.domain.social_signals.records import SocialPreparedEvidence
    article_text = "AAA expects the reactor restart to add 800 MW by 2028"
    article = SocialPreparedEvidence(
        id="a" * 64, kind="article", url="https://publisher.example.com/aaa-restart",
        text=article_text, original_text_sha256="b" * 64,
        text_sha256=sha256(article_text.encode()).hexdigest(),
        available_at=now - timedelta(hours=1), provenance_json='{"policy_version":"live-attachment-v1"}',
    )
    post = SocialPostRecord(
        "official", "p-1", "1", text, "https://example.invalid/1", "analyst",
        now - timedelta(hours=2), now, prepared_evidence=(article,), evidence_digest="d" * 64,
    )
    item = ContentItem(source_id=1, source_type="twitter", external_id="p-1", content=text,
                       url=post.url, author="analyst", published_at=post.created_at, fetched_at=now)
    db_session.add(item)
    db_session.flush()
    # No SocialPostTicker row: scoring also attaches posts through cashtags in the
    # text and claim tokens, so claims must not depend on a stored ticker mapping.
    record = SocialSnapshotRecord(
        "published-1", "US:AAA", "AAA", "US", "watch",
        Decimal("80"), Decimal("50"), Decimal("68"),
        (("state_reasons", "setup_not_ready"),), (), now, "AAA", "US:AAA", 7, 1, 1, 2,
    )
    serialized_post = {**asdict(post), "created_at": post.created_at.isoformat(),
                       "observed_at": post.observed_at.isoformat(),
                       "prepared_evidence": [{**asdict(article),
                                              "available_at": article.available_at.isoformat()}]}

    def claim(token, theme, relationship, excerpt, support, evidence_id=None):
        return ExtractionClaim("p-1", theme.lower().replace(" ", "-"), theme, token,
                               relationship, excerpt, support, (), evidence_id)

    input_hash = SocialExtractionService.input_hash((post,))
    result = ExtractionResult(input_hash, "synthetic", "actual", "v1", "v1", (
        claim("$AAA", "Data center power", "power supplier",
              "$AAA signed a 20-year nuclear PPA with a hyperscaler", "uncertain"),
        claim("$ZZZ", "Data center power", "equipment supplier", "$ZZZ supplies the turbines", "supported"),
        claim("$AAA", "Nuclear power", "generator", "signed a 20-year nuclear PPA", "supported"),
        claim("AAA", "Nuclear restarts", "operator", "add 800 MW by 2028", "supported", "a" * 64),
    ), 1, 1, (ExtractionPostJudgment("p-1", True, "aaa-nuclear-ppa", "news", "bullish"),))
    work = SocialExtractionWork(
        content_item_id=item.id, input_hash=input_hash, prompt_version="v1", schema_version="v1",
        selected_model="requested", actual_provider="synthetic", actual_model="actual",
        result_json=asdict(result), state="succeeded", input_snapshot_json=serialized_post,
        created_at=now, updated_at=now,
    )

    # An earlier revision of the same post, saved first; only the newest work counts.
    from dataclasses import replace
    old_post = replace(post, text="$AAA draft: nuclear deal coming")
    old_hash = SocialExtractionService.input_hash((old_post,))
    old_snapshot = {**serialized_post, "text": old_post.text}
    old_result = ExtractionResult(old_hash, "synthetic", "actual", "v1", "v1", (
        claim("$AAA", "Stale theme", "rumor", "nuclear deal coming", "supported"),
    ), 1, 1, (ExtractionPostJudgment("p-1", True, "aaa-draft", "chatter", "bearish"),))
    old_work = SocialExtractionWork(
        content_item_id=item.id, input_hash=old_hash, prompt_version="v1", schema_version="v1",
        selected_model="requested", actual_provider="synthetic", actual_model="actual",
        result_json=asdict(old_result), state="succeeded", input_snapshot_json=old_snapshot,
        created_at=now, updated_at=now,
    )

    def link_work(run):
        for saved, saved_hash in ((old_work, old_hash), (work, input_hash)):
            db_session.add(saved)
            db_session.flush()
            db_session.add(SocialRunWork(run_id=run.id, work_id=saved.id, input_hash=saved_hash,
                                         included_at=now))

    _publish_rows(db_session, (record,), observations={
        "1": {"inputs": [{"content_item_id": item.id, "post": serialized_post}],
              "observed_at": now.isoformat()},
        "2": {"inputs": [], "observed_at": now.isoformat()},
    }, before_publish=link_work)

    response = await _request(
        db_session, "GET", "/api/v1/social-signals/candidates/US:AAA/evidence?window=7d",
    )

    assert response.status_code == 200
    # The newest work's post hints label the source post; the stale revision's do not.
    [source_post] = response.json()["posts"]
    assert (source_post["post_kind"], source_post["stance"]) == ("news", "bullish")
    shared = {"post_id": "p-1", "author_handle": "analyst", "created_at": "2026-09-07T10:00:00Z",
              "url": "https://x.com/analyst/status/p-1"}
    # Attachment-backed wording is attributed to its article, not to the poster.
    assert response.json()["claims"] == [
        {**shared, "theme": "Nuclear power", "relationship": "generator",
         "excerpt": "signed a 20-year nuclear PPA", "support": "supported",
         "source": "post", "source_url": None},
        {**shared, "theme": "Nuclear restarts", "relationship": "operator",
         "excerpt": "add 800 MW by 2028", "support": "supported",
         "source": "article", "source_url": "https://publisher.example.com/aaa-restart"},
        {**shared, "theme": "Data center power", "relationship": "power supplier",
         "excerpt": "$AAA signed a 20-year nuclear PPA with a hyperscaler", "support": "uncertain",
         "source": "post", "source_url": None},
    ]


@pytest.mark.asyncio
async def test_unresolved_candidate_posts_still_carry_post_hints(
    db_session, social_runtime, monkeypatch
):
    from dataclasses import asdict
    from datetime import datetime, timedelta, timezone
    from app.domain.social_signals.records import (
        ExtractionPostJudgment, ExtractionResult, SocialPostRecord, SocialSnapshotRecord,
    )
    from app.infra.db.models.social_analysis import SocialExtractionWork, SocialRunWork
    from app.models.theme import ContentItem
    from app.services import server_auth
    from app.services.social_extraction_service import SocialExtractionService

    monkeypatch.setattr(server_auth.settings, "server_auth_enabled", False)
    runtime = social_runtime.read_runtime()
    social_runtime.apply_runtime("live", "official", runtime.version, "admin")
    now = datetime(2026, 9, 7, 12, tzinfo=timezone.utc)
    # $XYZ is in no universe, so the candidate is unresolved: no market, no claims.
    post = SocialPostRecord("official", "p-9", "1", "$XYZ breakout over the pivot",
                            "https://example.invalid/9", "trader", now - timedelta(hours=1), now)
    item = ContentItem(source_id=1, source_type="twitter", external_id="p-9", content=post.text,
                       url=post.url, author="trader", published_at=post.created_at, fetched_at=now)
    db_session.add(item)
    db_session.flush()
    snapshot = {**asdict(post), "created_at": post.created_at.isoformat(),
                "observed_at": post.observed_at.isoformat()}
    input_hash = SocialExtractionService.input_hash((post,))
    work = SocialExtractionWork(
        content_item_id=item.id, input_hash=input_hash, prompt_version="v1", schema_version="v1",
        selected_model="requested", actual_provider="synthetic", actual_model="actual",
        result_json=asdict(ExtractionResult(input_hash, "synthetic", "actual", "v1", "v1", (), 1, 1,
            (ExtractionPostJudgment("p-9", False, None, "setup", "bullish"),))),
        state="succeeded", input_snapshot_json=snapshot, created_at=now, updated_at=now,
    )

    def link_work(run):
        db_session.add(work)
        db_session.flush()
        db_session.add(SocialRunWork(run_id=run.id, work_id=work.id, input_hash=input_hash,
                                     included_at=now))

    record = SocialSnapshotRecord(
        "published-1", "unresolved:$xyz", None, None, "unresolved", None, None, None,
        (), (), now, "$XYZ", "unresolved:$xyz", 7, 1, 1, 2,
    )
    _publish_rows(db_session, (record,), observations={
        "1": {"inputs": [{"content_item_id": item.id, "post": snapshot}], "observed_at": now.isoformat()},
        "2": {"inputs": [], "observed_at": now.isoformat()},
    }, before_publish=link_work)

    response = await _request(
        db_session, "GET", "/api/v1/social-signals/candidates/unresolved:$xyz/evidence?window=7d",
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["claims"] == []
    [source_post] = payload["posts"]
    assert (source_post["post_kind"], source_post["stance"]) == ("setup", "bullish")


@pytest.mark.asyncio
async def test_admin_routes_require_admin_key_even_when_social_is_off(
    db_session, social_runtime, monkeypatch
):
    from app.api.v1 import config
    from app.services import server_auth

    monkeypatch.setattr(server_auth.settings, "server_auth_enabled", False)
    monkeypatch.setattr(config.settings, "admin_api_key", "admin-secret")

    denied = await _request(
        db_session, "GET", "/api/v1/social-signals/admin/runtime"
    )
    allowed = await _request(
        db_session, "GET", "/api/v1/social-signals/admin/runtime",
        headers={"X-Admin-Key": "admin-secret"},
    )

    assert denied.status_code == 401
    assert allowed.status_code == 200
    assert allowed.json()["mode"] == "off"
    assert allowed.json()["provider"] == "disabled"
    assert allowed.json()["version"] >= 1


@pytest.mark.asyncio
async def test_admin_runtime_and_source_lifecycle_are_audited_and_redacted(
    db_session, social_runtime, monkeypatch
):
    from app.api.v1 import config
    from app.interfaces.tasks import social_signal_tasks
    from app.services import server_auth

    class Dispatched:
        id = "validation-task"

    monkeypatch.setattr(server_auth.settings, "server_auth_enabled", False)
    monkeypatch.setattr(config.settings, "admin_api_key", "admin-secret")
    monkeypatch.setattr(
        social_signal_tasks.validate_social_source, "apply_async",
        lambda **_kwargs: Dispatched(),
    )
    headers = {"X-Admin-Key": "admin-secret"}
    runtime = social_runtime.read_runtime()
    changed = await _request(
        db_session, "PATCH", "/api/v1/social-signals/admin/runtime",
        headers=headers, json={"mode": "validation", "provider": "official",
                               "expected_version": runtime.version},
    )
    assert changed.status_code == 200

    created = await _request(
        db_session, "POST", "/api/v1/social-signals/admin/sources",
        headers=headers, json={"name": "  Asia Semis  ",
                               "list_ref": "https://x.com/i/lists/123456"},
    )
    assert created.status_code == 201
    source = created.json()
    assert (source["name"], source["list_id"], source["lifecycle"]) == (
        "Asia Semis", "123456", "pending"
    )

    stale = await _request(
        db_session, "PATCH", f"/api/v1/social-signals/admin/sources/{source['source_id']}",
        headers=headers, json={"name": "Nope", "expected_version": 999},
    )
    assert stale.status_code == 409

    renamed = await _request(
        db_session, "PATCH", f"/api/v1/social-signals/admin/sources/{source['source_id']}",
        headers=headers, json={"name": "Asia Chips", "expected_version": source["version"]},
    )
    assert renamed.status_code == 200
    renamed_source = renamed.json()
    assert renamed_source["list_id"] == "123456"

    queued = await _request(
        db_session, "POST",
        f"/api/v1/social-signals/admin/sources/{source['source_id']}/test",
        headers=headers, json={"expected_version": renamed_source["version"]},
    )
    assert queued.status_code == 202
    assert queued.json()["task_id"] == "validation-task"

    listing = await _request(
        db_session, "GET", "/api/v1/social-signals/admin/sources",
        headers=headers,
    )
    encoded = listing.text.lower()
    assert listing.status_code == 200
    assert all(secret not in encoded for secret in (
        "cookie", "storage_state", "config_path", "stderr", "xui-reader"
    ))
    current = next(row for row in listing.json() if row["source_id"] == source["source_id"])
    assert current["test_progress"] == "queued"
    assert [event["action"] for event in current["audit"]] == [
        "created", "renamed", "test_requested",
    ]


@pytest.mark.asyncio
async def test_admin_source_test_dispatch_failure_is_visible_and_retryable(
    db_session, social_runtime, monkeypatch
):
    from app.api.v1 import config
    from app.interfaces.tasks import social_signal_tasks
    from app.services import server_auth

    class Dispatched:
        id = "retry-task"

    monkeypatch.setattr(server_auth.settings, "server_auth_enabled", False)
    monkeypatch.setattr(config.settings, "admin_api_key", "admin-secret")
    runtime = social_runtime.read_runtime()
    social_runtime.apply_runtime(
        "validation", "official", runtime.version, "admin"
    )
    source = social_runtime.create_source("Retryable", "123457", "admin")
    headers = {"X-Admin-Key": "admin-secret"}
    monkeypatch.setattr(
        social_signal_tasks.validate_social_source,
        "apply_async",
        lambda **_kwargs: (_ for _ in ()).throw(ConnectionError("broker down")),
    )

    failed = await _request(
        db_session, "POST",
        f"/api/v1/social-signals/admin/sources/{source.source_id}/test",
        headers=headers, json={"expected_version": source.version},
    )

    assert failed.status_code == 503
    assert failed.json()["detail"] == {"code": "source_test_dispatch_failed"}
    current = next(
        row for row in social_runtime.list_sources()
        if row.source_id == source.source_id
    )
    assert current.test_progress is None
    assert current.test_outcome.status == "failed"

    monkeypatch.setattr(
        social_signal_tasks.validate_social_source,
        "apply_async",
        lambda **_kwargs: Dispatched(),
    )
    retried = await _request(
        db_session, "POST",
        f"/api/v1/social-signals/admin/sources/{source.source_id}/test",
        headers=headers, json={"expected_version": current.version},
    )
    assert retried.status_code == 202
    assert retried.json()["task_id"] == "retry-task"


@pytest.mark.asyncio
async def test_admin_company_identity_configuration_is_optimistic(
    db_session, social_runtime, monkeypatch
):
    from app.api.v1 import config
    from app.services import server_auth

    monkeypatch.setattr(server_auth.settings, "server_auth_enabled", False)
    monkeypatch.setattr(config.settings, "admin_api_key", "admin-secret")
    headers = {"X-Admin-Key": "admin-secret"}
    before = await _request(
        db_session, "GET", "/api/v1/social-signals/admin/company-identities",
        headers=headers,
    )
    db_session.rollback()
    updated = await _request(
        db_session, "PATCH", "/api/v1/social-signals/admin/company-identities",
        headers=headers, json={"expected_version": before.json()["registry_version"], "entries": [{
            "symbol": "BRK.B", "company_id": "berkshire-hathaway",
            "verification_reference": "issuer filing 2026-01-01",
            "verified_at": "2026-01-01T00:00:00+00:00",
        }]},
    )
    conflict = await _request(
        db_session, "PATCH", "/api/v1/social-signals/admin/company-identities",
        headers=headers, json={"expected_version": before.json()["registry_version"], "entries": []},
    )

    assert updated.status_code == 200, updated.text
    assert updated.json()["entries"][0]["company_id"] == "berkshire-hathaway"
    assert conflict.status_code == 409


@pytest.mark.asyncio
async def test_admin_analysis_retry_replays_the_work_linked_generation(
    db_session, social_runtime, monkeypatch
):
    from datetime import datetime, timezone
    from types import SimpleNamespace

    from app.api.v1 import config
    from app.infra.db.models.social_analysis import SocialExtractionWork, SocialRunWork
    from app.infra.db.models.social_signals import SocialSignalRun
    from app.interfaces.tasks.social_signal_tasks import resume_social_analysis
    from app.models.theme import ContentItem
    from app.services import server_auth

    monkeypatch.setattr(server_auth.settings, "server_auth_enabled", False)
    monkeypatch.setattr(config.settings, "admin_api_key", "admin-secret")
    runtime = social_runtime.read_runtime()
    runtime = social_runtime.apply_runtime(
        "validation", "official", runtime.version, "admin"
    )
    now = datetime(2026, 9, 7, tzinfo=timezone.utc)
    item = ContentItem(
        source_type="twitter", external_id="retry-item", content="$AAA",
        url="https://x.com/a/status/retry", published_at=now,
    )
    db_session.add(item)
    db_session.flush()
    work = SocialExtractionWork(
        content_item_id=item.id,
        input_hash="retry-hash",
        prompt_version="v1",
        schema_version="v1",
        selected_model="model",
        input_snapshot_json={},
        state="failed_terminal",
        error_code="original_error",
        requested_by_admin=False,
        created_at=now,
        updated_at=now,
    )
    db_session.add(work)
    db_session.flush()
    run = SocialSignalRun(
        id="retry-generation", registry_id=1, registry_version=runtime.version,
        mode="validation", provider="official", status="running",
        source_outcomes_json={}, application_progress_json={
            "sources": {}, "observations": {},
        }, feature_run_ids_json={}, exposure_dates_json={}, coverage_json={},
        created_at=now,
    )
    db_session.add(run)
    db_session.flush()
    db_session.add(SocialRunWork(
        run_id=run.id, work_id=work.id, input_hash=work.input_hash,
        included_at=now,
    ))
    db_session.commit()
    calls = []
    def dispatch(**kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            raise RuntimeError("synthetic dispatch failure")
        return SimpleNamespace(id="retry-task")
    monkeypatch.setattr(resume_social_analysis, "apply_async", dispatch)

    with pytest.raises(RuntimeError, match="synthetic dispatch failure"):
        await _request(
            db_session,
            "POST",
            f"/api/v1/social-signals/admin/analysis/{work.id}/retry",
            headers={"X-Admin-Key": "admin-secret"},
        )
    db_session.refresh(work)
    assert (work.state, work.error_code, work.requested_by_admin) == (
        "failed_terminal", "original_error", False,
    )

    response = await _request(
        db_session,
        "POST",
        f"/api/v1/social-signals/admin/analysis/{work.id}/retry",
        headers={"X-Admin-Key": "admin-secret"},
    )

    assert response.status_code == 202
    assert calls == [
        {"args": ["retry-generation"], "queue": "social_ingestion"},
        {"args": ["retry-generation"], "queue": "social_ingestion"},
    ]


@pytest.mark.asyncio
async def test_admin_analysis_retry_finds_the_generation_that_marked_the_work_unavailable(
    db_session, social_runtime, monkeypatch
):
    from datetime import datetime, timezone
    from types import SimpleNamespace

    from app.api.v1 import config
    from app.infra.db.models.social_analysis import SocialExtractionWork
    from app.infra.db.models.social_signals import SocialSignalRun
    from app.interfaces.tasks.social_signal_tasks import resume_social_analysis
    from app.models.theme import ContentItem
    from app.services import server_auth

    monkeypatch.setattr(server_auth.settings, "server_auth_enabled", False)
    monkeypatch.setattr(config.settings, "admin_api_key", "admin-secret")
    runtime = social_runtime.read_runtime()
    now = datetime(2026, 9, 7, tzinfo=timezone.utc)
    item = ContentItem(source_type="twitter", external_id="gap-item", content="$AAA",
                       url="https://x.com/a/status/gap", published_at=now)
    db_session.add(item)
    db_session.flush()
    work = SocialExtractionWork(
        content_item_id=item.id, input_hash="gap-hash", prompt_version="v1",
        schema_version="v1", selected_model="model", input_snapshot_json={},
        state="failed_terminal", error_code="malformed_json", requested_by_admin=False,
        created_at=now, updated_at=now,
    )
    db_session.add(work)
    db_session.flush()
    db_session.add(SocialSignalRun(
        id="gap-generation", registry_id=1, registry_version=runtime.version,
        mode="live", provider="official", status="published", source_outcomes_json={},
        application_progress_json={"sources": {}, "observations": {}, "current_manifest": {
            "required_inputs": [], "carry_in_work_ids": [], "audit_work_ids": [work.id],
            "unavailable_inputs": [{"content_item_id": item.id, "input_hash": "gap-hash",
                                    "disposition": "unavailable"}],
        }}, feature_run_ids_json={}, exposure_dates_json={}, coverage_json={}, created_at=now,
    ))
    db_session.commit()
    calls = []
    monkeypatch.setattr(resume_social_analysis, "apply_async",
                        lambda **kwargs: calls.append(kwargs) or SimpleNamespace(id="retry-task"))

    response = await _request(
        db_session, "POST", f"/api/v1/social-signals/admin/analysis/{work.id}/retry",
        headers={"X-Admin-Key": "admin-secret"},
    )

    assert response.status_code == 202
    assert calls == [{"args": ["gap-generation"], "queue": "social_ingestion"}]


@pytest.mark.asyncio
@pytest.mark.parametrize(("generation_status", "progress"), [
    ("running", {}),
    ("failed", {"failure": {"reason_code": "generation_superseded"}}),
])
async def test_admin_analysis_retry_rejects_a_generation_that_resume_would_skip(
    db_session, social_runtime, monkeypatch, generation_status, progress
):
    from datetime import datetime, timedelta, timezone

    from app.api.v1 import config
    from app.infra.db.models.social_analysis import SocialExtractionWork
    from app.infra.db.models.social_signals import SocialSignalRun
    from app.interfaces.tasks.social_signal_tasks import resume_social_analysis
    from app.models.theme import ContentItem
    from app.services import server_auth

    monkeypatch.setattr(server_auth.settings, "server_auth_enabled", False)
    monkeypatch.setattr(config.settings, "admin_api_key", "admin-secret")
    runtime = social_runtime.read_runtime()
    now = datetime(2026, 9, 7, tzinfo=timezone.utc)
    item = ContentItem(source_type="twitter", external_id="stale-item", content="$AAA",
                       url="https://x.com/a/status/stale", published_at=now)
    db_session.add(item)
    db_session.flush()
    work = SocialExtractionWork(
        content_item_id=item.id, input_hash="stale-hash", prompt_version="v1",
        schema_version="v1", selected_model="model", input_snapshot_json={},
        state="failed_terminal", error_code="malformed_json", requested_by_admin=False,
        created_at=now, updated_at=now,
    )
    db_session.add(work)
    db_session.flush()
    for run_id, status, created_at, audit, extra in (
        ("deferred-generation", generation_status, now, [work.id], progress),
        ("newer-generation", "published", now + timedelta(hours=6), [], {}),
    ):
        db_session.add(SocialSignalRun(
            id=run_id, registry_id=1, registry_version=runtime.version, mode="live",
            provider="official", status=status, source_outcomes_json={},
            application_progress_json={**extra, "sources": {}, "observations": {}, "current_manifest": {
                "required_inputs": [], "carry_in_work_ids": [], "audit_work_ids": audit,
            }}, feature_run_ids_json={}, exposure_dates_json={}, coverage_json={},
            created_at=created_at,
        ))
    db_session.commit()
    monkeypatch.setattr(resume_social_analysis, "apply_async",
                        lambda **kwargs: pytest.fail("a superseded generation must not be resumed"))

    response = await _request(
        db_session, "POST", f"/api/v1/social-signals/admin/analysis/{work.id}/retry",
        headers={"X-Admin-Key": "admin-secret"},
    )

    db_session.refresh(work)
    assert (response.status_code, response.json()["detail"]["code"], work.state) == (
        409, "work_generation_superseded", "failed_terminal")


@pytest.mark.asyncio
async def test_validation_preview_includes_staged_association_proposals(
    db_session, social_runtime, monkeypatch
):
    from datetime import datetime, timezone

    from app.api.v1 import config
    from app.infra.db.models.social_signals import SocialSignalRun
    from app.services import server_auth

    monkeypatch.setattr(server_auth.settings, "server_auth_enabled", False)
    monkeypatch.setattr(config.settings, "admin_api_key", "admin-secret")
    runtime = social_runtime.read_runtime()
    runtime = social_runtime.apply_runtime(
        "validation", "official", runtime.version, "admin"
    )
    now = datetime(2026, 9, 7, tzinfo=timezone.utc)
    db_session.add(SocialSignalRun(
        id="validation-associations", registry_id=1,
        registry_version=runtime.version, mode="validation", provider="official",
        status="staged", source_outcomes_json={},
        application_progress_json={"sources": {}, "observations": {}},
        prepared_json={"projection": {
            "proposals": [{
                "post_id": "post-1", "theme_key": "cooling",
                "raw_theme": "Cooling", "company_token": "$AAA",
                "relationship": "supplies", "support": "supported",
            }],
            "resolutions": [{
                "raw_token": "$AAA", "status": "resolved", "symbol": "AAA",
                "market": "US", "reason_codes": [],
            }],
        }}, feature_run_ids_json={}, exposure_dates_json={}, coverage_json={},
        created_at=now, completed_at=now,
    ))
    db_session.commit()

    response = await _request(
        db_session,
        "GET",
        "/api/v1/social-signals/admin/validation/validation-associations",
        headers={"X-Admin-Key": "admin-secret"},
    )

    assert response.status_code == 200
    assert response.json()["associations"] == [{
        "post_id": "post-1", "theme_key": "cooling", "raw_theme": "Cooling",
        "company_token": "$AAA", "relationship": "supplies",
        "support": "supported", "resolution": {
            "raw_token": "$AAA", "status": "resolved", "symbol": "AAA",
            "market": "US", "reason_codes": [],
        },
    }]


@pytest.mark.asyncio
async def test_admin_associations_list_economic_associations_in_economic_mode(
    db_session, monkeypatch
):
    from app.api.v1 import config
    from app.services import server_auth
    from tests.unit.economic_taxonomy_reader_helpers import (
        seed_generation,
        seed_social_associations,
    )

    monkeypatch.setattr(server_auth.settings, "server_auth_enabled", False)
    monkeypatch.setattr(config.settings, "admin_api_key", "admin-secret")
    headers = {"X-Admin-Key": "admin-secret"}
    seeded = seed_generation(db_session)
    rows = seed_social_associations(db_session, seeded)
    db_session.commit()

    listed = await _request(
        db_session, "GET", "/api/v1/social-signals/admin/associations", headers=headers
    )
    proposed = await _request(
        db_session, "GET", "/api/v1/social-signals/admin/associations",
        headers=headers, params={"state": "proposed"},
    )

    assert listed.status_code == 200
    by_symbol = {row["canonical_symbol"]: row for row in listed.json()}
    assert set(by_symbol) == {"MU", "NVDA", "AMD"}
    # Every row is decided by its economic id and revision; no legacy id (#515).
    assert all(row["association_id"] is None and row["version"] is None for row in by_symbol.values())
    assert by_symbol["MU"]["economic_association_id"] == str(rows["MU"].id)
    assert by_symbol["MU"]["origin"] == "legacy_bridge"
    assert by_symbol["MU"]["state"] == "accepted"
    assert by_symbol["MU"]["theme_name"] == "AI Memory"
    assert by_symbol["MU"]["economic_revision"] == 1
    assert by_symbol["NVDA"]["economic_association_id"] == str(rows["NVDA"].id)
    assert by_symbol["NVDA"]["origin"] == "economic"
    assert by_symbol["NVDA"]["theme_name"] == "Semiconductors"
    assert {row["canonical_symbol"] for row in proposed.json()} == {"NVDA", "AMD"}


@pytest.mark.asyncio
async def test_admin_decides_an_economic_association_by_its_id(db_session, monkeypatch):
    from app.api.v1 import config
    from app.services import server_auth
    from tests.unit.economic_taxonomy_reader_helpers import (
        seed_generation,
        seed_social_associations,
    )

    monkeypatch.setattr(server_auth.settings, "server_auth_enabled", False)
    monkeypatch.setattr(config.settings, "admin_api_key", "admin-secret")
    headers = {"X-Admin-Key": "admin-secret"}
    seeded = seed_generation(db_session)
    rows = seed_social_associations(db_session, seeded)
    nvda_id, legacy_id = rows["NVDA"].id, rows["legacy"].id
    db_session.commit()  # the endpoint begins its own transaction on this session
    path = f"/api/v1/social-signals/admin/economic-associations/{nvda_id}/decision"

    stale = await _request(
        db_session, "POST", path, headers=headers,
        json={"target": "accepted", "reason": "reviewed", "expected_revision": 2},
    )
    decided = await _request(
        db_session, "POST", path, headers=headers,
        json={"target": "accepted", "reason": "reviewed", "expected_revision": 1},
    )
    legacy = await _request(
        db_session, "POST",
        f"/api/v1/social-signals/admin/associations/{legacy_id}/decision",
        headers=headers,
        json={"target": "rejected", "reason": "reviewed", "expected_version": 3},
    )

    assert stale.status_code == 409
    assert decided.status_code == 200
    assert decided.json() == {
        "economic_association_id": str(nvda_id), "status": "accepted",
    }
    assert legacy.status_code == 422
    assert legacy.json()["detail"]["code"] == "economic_association_decision_required"


@pytest.mark.asyncio
async def test_economic_decision_reports_an_unknown_association_and_a_fenced_write(
    db_session, monkeypatch
):
    from uuid import uuid4

    from app.api.v1 import config
    from app.models.economic_taxonomy_runtime import TaxonomyAuthority
    from app.services import server_auth
    from tests.unit.economic_taxonomy_reader_helpers import (
        seed_generation,
        seed_social_associations,
    )

    monkeypatch.setattr(server_auth.settings, "server_auth_enabled", False)
    monkeypatch.setattr(config.settings, "admin_api_key", "admin-secret")
    headers = {"X-Admin-Key": "admin-secret"}
    seeded = seed_generation(db_session)
    rows = seed_social_associations(db_session, seeded)
    nvda_id = rows["NVDA"].id
    db_session.get(TaxonomyAuthority, 1).writes_fenced = True
    db_session.commit()
    body = {"target": "accepted", "reason": "reviewed", "expected_revision": 1}

    unknown = await _request(
        db_session, "POST",
        f"/api/v1/social-signals/admin/economic-associations/{uuid4()}/decision",
        headers=headers, json=body,
    )
    fenced = await _request(
        db_session, "POST",
        f"/api/v1/social-signals/admin/economic-associations/{nvda_id}/decision",
        headers=headers, json=body,
    )

    assert unknown.status_code == 404
    assert unknown.json()["detail"]["code"] == "association_not_found"
    assert fenced.status_code == 409
    assert fenced.json()["detail"]["code"] == "authority_writes_fenced"


@pytest.mark.asyncio
async def test_association_decision_requires_live_mode_reason_and_current_version(
    db_session, social_runtime, monkeypatch
):
    from datetime import datetime, timezone
    from app.api.v1 import config
    from app.infra.db.models.social_analysis import SocialThemeAssociation, SocialThemeDecision
    from app.models.theme import ThemeCluster
    from app.services import server_auth

    monkeypatch.setattr(server_auth.settings, "server_auth_enabled", False)
    monkeypatch.setattr(config.settings, "admin_api_key", "admin-secret")
    headers = {"X-Admin-Key": "admin-secret"}
    theme = ThemeCluster(
        name="Robotics", display_name="Robotics", canonical_key="robotics",
        pipeline="technical", aliases=[], lifecycle_state="candidate", is_active=True,
    )
    db_session.add(theme)
    db_session.flush()
    now = datetime(2026, 9, 7, tzinfo=timezone.utc)
    association = SocialThemeAssociation(
        theme_cluster_id=theme.id, market="JP", canonical_symbol="6954",
        state="proposed", origin="social", decision_owner="system",
        evidence_work_ids=[], policy_version="policy-v1", version=1,
        first_seen_at=now, updated_at=now,
    )
    db_session.add(association)
    db_session.flush()
    association_id = association.id
    db_session.commit()

    off = await _request(
        db_session, "POST",
        f"/api/v1/social-signals/admin/associations/{association_id}/decision",
        headers=headers, json={"target": "accepted", "reason": "reviewed filing",
                               "expected_version": 1},
    )
    assert off.status_code == 422
    runtime = social_runtime.read_runtime()
    social_runtime.apply_runtime("live", "official", runtime.version, "admin")
    accepted = await _request(
        db_session, "POST",
        f"/api/v1/social-signals/admin/associations/{association_id}/decision",
        headers=headers, json={"target": "accepted", "reason": " reviewed filing ",
                               "expected_version": 1},
    )
    stale = await _request(
        db_session, "POST",
        f"/api/v1/social-signals/admin/associations/{association_id}/decision",
        headers=headers, json={"target": "rejected", "reason": "changed",
                               "expected_version": 1},
    )

    assert accepted.status_code == 200
    assert stale.status_code == 409
    decision = db_session.query(SocialThemeDecision).one()
    assert (decision.before_state, decision.after_state, decision.reason) == (
        "proposed", "accepted", "reviewed filing"
    )


def test_admin_analysis_names_no_signal_skips_and_refusals_instead_of_provider_error(db_session):
    from datetime import datetime, timezone

    from app.api.v1.social_signals import admin_analysis
    from app.domain.social_signals.records import SKIPPED_NO_SIGNAL
    from app.infra.db.models.social_analysis import SocialExtractionWork
    from app.models.theme import ContentItem

    now = datetime(2026, 9, 7, tzinfo=timezone.utc)
    item = ContentItem(source_type="twitter", external_id="gated", content="coffee?")
    db_session.add(item)
    db_session.flush()
    for code in (SKIPPED_NO_SIGNAL, "provider_rejected", "malformed_json"):
        db_session.add(SocialExtractionWork(content_item_id=item.id, input_hash=code, prompt_version="v",
            schema_version="v", selected_model="m", input_snapshot_json={}, state="failed_terminal",
            error_code=code, created_at=now, updated_at=now))
        db_session.flush()

    assert [row["error_code"] for row in admin_analysis(state=None, limit=10, db=db_session)] == [
        SKIPPED_NO_SIGNAL, "provider_rejected", "provider_error"
    ]


@pytest.mark.asyncio
async def test_symbol_lookup_returns_listed_rows_of_the_published_window(
    db_session, social_runtime, monkeypatch
):
    from dataclasses import replace
    from datetime import datetime, timezone
    from decimal import Decimal
    from app.domain.social_signals.records import SocialSnapshotRecord
    from app.services import server_auth

    monkeypatch.setattr(server_auth.settings, "server_auth_enabled", False)
    runtime = social_runtime.read_runtime()
    social_runtime.apply_runtime("live", "official", runtime.version, "admin")
    now = datetime(2026, 9, 7, 12, tzinfo=timezone.utc)

    def row(key, state, queue, symbol, market="US"):
        score = Decimal(str(queue)) if queue is not None else None
        return SocialSnapshotRecord(
            "published-1", key, symbol or None, market, state, score, score, score,
            (("state_reasons", state),), (), now, symbol, key, 7, 2, 2, 2,
        )

    _publish_rows(db_session, (
        row("US:AAA", "actionable", 60, "AAA"),
        replace(row("US:AAA", "watch", 10, "AAA"), window_days=1),
        row("HK:0700.HK", "risk_off", 40, "0700.HK", "HK"),
        row("US:SPY", "context", None, "SPY"),
        row("unresolved:$zzz", "unresolved", None, "$ZZZ", None),
    ))

    response = await _request(
        db_session, "GET",
        "/api/v1/social-signals/symbols?window=7d&symbols=SPY,AAA,0700.HK,BBB,$ZZZ",
    )

    assert response.status_code == 200
    assert response.json() == {
        "supported": True, "available": True, "reason_code": None, "window": "7d",
        "items": [
            {"candidate_key": "HK:0700.HK", "canonical_symbol": "0700.HK", "market": "HK",
             "state": "risk_off", "queue_score": 40.0, "social_score": 40.0,
             "confirmation_score": 40.0, "mention_count": 2},
            {"candidate_key": "US:AAA", "canonical_symbol": "AAA", "market": "US",
             "state": "actionable", "queue_score": 60.0, "social_score": 60.0,
             "confirmation_score": 60.0, "mention_count": 2},
            {"candidate_key": "US:SPY", "canonical_symbol": "SPY", "market": "US",
             "state": "context", "queue_score": None, "social_score": None,
             "confirmation_score": None, "mention_count": 2},
        ],
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(("mode", "provider", "reason_code"), [
    ("off", "disabled", "social_signals_disabled"),
    ("live", "official", "no_published_run"),
])
async def test_symbol_lookup_is_typed_unavailable_without_a_live_publication(
    db_session, social_runtime, monkeypatch, mode, provider, reason_code,
):
    from app.services import server_auth

    monkeypatch.setattr(server_auth.settings, "server_auth_enabled", False)
    runtime = social_runtime.read_runtime()
    if mode != runtime.mode:
        social_runtime.apply_runtime(mode, provider, runtime.version, "admin")

    response = await _request(
        db_session, "GET", "/api/v1/social-signals/symbols?symbols=AAA",
    )

    assert response.status_code == 200
    assert response.json() == {
        "supported": mode == "live", "available": False, "reason_code": reason_code,
        "window": "7d", "items": [],
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("symbols", [
    ",".join(f"S{index}" for index in range(101)), " , ",
])
async def test_symbol_lookup_takes_one_page_of_symbols(db_session, monkeypatch, symbols):
    from app.services import server_auth

    monkeypatch.setattr(server_auth.settings, "server_auth_enabled", False)
    response = await _request(
        db_session, "GET", "/api/v1/social-signals/symbols", params={"symbols": symbols},
    )

    assert response.status_code == 422

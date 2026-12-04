"""Unit tests for local runtime bootstrap status behavior."""

from __future__ import annotations

from types import SimpleNamespace

import pytest


@pytest.fixture(autouse=True)
def _no_bootstrap_manifest(monkeypatch):
    from app.services import runtime_preferences_service as module

    repository = SimpleNamespace(load=lambda _db: None)
    monkeypatch.setattr(
        module,
        "BootstrapRunManifestRepository",
        lambda: repository,
        raising=False,
    )


class _FakeBootstrapReadinessService:
    def __init__(
        self,
        module,
        *,
        empty_system,
        market_results,
        calls=None,
        balanced_publications=frozenset(),
    ):
        self._module = module
        self._empty_system = empty_system
        self._market_results = {
            market: (core_ready, scan_ready)
            for market, core_ready, scan_ready in market_results
        }
        self._balanced_publications = frozenset(balanced_publications)
        self.calls = calls if calls is not None else []
        self.empty_system_checks = 0

    def is_empty_system(self, db):
        self.empty_system_checks += 1
        return self._empty_system

    def evaluate_market(
        self,
        db,
        market,
        *,
        bootstrap_started_at=None,
        awaiting_balanced_publication=False,
    ):
        self.calls.append((db, market, bootstrap_started_at))
        core_ready, scan_ready = self._market_results[market]
        return self._module.MarketBootstrapReadiness(
            market=market,
            core_ready=core_ready,
            scan_ready=scan_ready,
            rs_ready=(
                not awaiting_balanced_publication
                or market in self._balanced_publications
            ),
        )


def test_non_empty_resume_state_does_not_require_bootstrap(monkeypatch):
    from app.services import runtime_preferences_service as module

    prefs = module.RuntimePreferences(
        primary_market="US",
        enabled_markets=["US"],
        bootstrap_state="not_started",
    )

    monkeypatch.setattr(module, "get_runtime_preferences", lambda _db: prefs)
    monkeypatch.setattr(
        module,
        "get_bootstrap_readiness_service",
        lambda: _FakeBootstrapReadinessService(
            module,
            empty_system=False,
            market_results=[("US", False, False)],
        ),
    )

    status = module.get_runtime_bootstrap_status(object())

    assert status.empty_system is False
    assert status.bootstrap_required is False
    assert status.bootstrap_state == "not_started"


def test_failed_fresh_activation_requires_pending_balanced_formula(monkeypatch):
    from app.services import runtime_preferences_service as module

    prefs = module.RuntimePreferences(
        primary_market="US",
        enabled_markets=["US"],
        bootstrap_state="failed",
    )
    manifest = SimpleNamespace(pending_balanced_activation_markets=("US",))
    repository = SimpleNamespace(load=lambda _db: manifest)
    monkeypatch.setattr(module, "get_runtime_preferences", lambda _db: prefs)
    monkeypatch.setattr(
        module,
        "BootstrapRunManifestRepository",
        lambda: repository,
        raising=False,
    )
    monkeypatch.setattr(
        module,
        "get_bootstrap_readiness_service",
        lambda: _FakeBootstrapReadinessService(
            module,
            empty_system=False,
            market_results=[("US", True, True)],
        ),
    )

    status = module.get_runtime_bootstrap_status(object())

    assert status.bootstrap_state == "failed"
    assert status.bootstrap_required is True


def test_failed_fresh_activation_is_ready_once_the_publication_commits(monkeypatch):
    from app.services import runtime_preferences_service as module

    prefs = module.RuntimePreferences(
        primary_market="US",
        enabled_markets=["US"],
        bootstrap_state="failed",
    )
    manifest = SimpleNamespace(pending_balanced_activation_markets=("US",))
    monkeypatch.setattr(module, "get_runtime_preferences", lambda _db: prefs)
    monkeypatch.setattr(
        module,
        "BootstrapRunManifestRepository",
        lambda: SimpleNamespace(load=lambda _db: manifest),
        raising=False,
    )
    monkeypatch.setattr(
        module,
        "get_bootstrap_readiness_service",
        lambda: _FakeBootstrapReadinessService(
            module,
            empty_system=False,
            market_results=[("US", True, True)],
            balanced_publications={"US"},
        ),
    )

    status = module.get_runtime_bootstrap_status(object())

    assert status.bootstrap_state == "ready"
    assert status.bootstrap_required is False


def test_running_bootstrap_becomes_ready_when_primary_market_has_scan(monkeypatch):
    from app.services import runtime_preferences_service as module

    prefs = module.RuntimePreferences(
        primary_market="US",
        enabled_markets=["US", "HK"],
        bootstrap_state="running",
    )

    monkeypatch.setattr(module, "get_runtime_preferences", lambda _db: prefs)
    monkeypatch.setattr(
        module,
        "get_bootstrap_readiness_service",
        lambda: _FakeBootstrapReadinessService(
            module,
            empty_system=False,
            market_results=[
                ("US", True, True),
                ("HK", False, False),
            ],
        ),
    )

    status = module.get_runtime_bootstrap_status(object())

    assert status.empty_system is False
    assert status.bootstrap_required is False
    assert status.bootstrap_state == "ready"


def test_failed_bootstrap_stays_required_until_primary_market_has_scan(monkeypatch):
    from app.services import runtime_preferences_service as module

    prefs = module.RuntimePreferences(
        primary_market="US",
        enabled_markets=["US", "HK"],
        bootstrap_state="failed",
    )

    monkeypatch.setattr(module, "get_runtime_preferences", lambda _db: prefs)
    monkeypatch.setattr(
        module,
        "get_bootstrap_readiness_service",
        lambda: _FakeBootstrapReadinessService(
            module,
            empty_system=False,
            market_results=[
                ("US", True, False),
                ("HK", True, False),
            ],
        ),
    )

    status = module.get_runtime_bootstrap_status(object())

    assert status.empty_system is False
    assert status.bootstrap_required is True
    assert status.bootstrap_state == "failed"


def test_bootstrap_ready_does_not_wait_for_secondary_market_scans(monkeypatch):
    from app.services import runtime_preferences_service as module

    prefs = module.RuntimePreferences(
        primary_market="US",
        enabled_markets=["US", "HK"],
        bootstrap_state="running",
    )

    monkeypatch.setattr(module, "get_runtime_preferences", lambda _db: prefs)
    monkeypatch.setattr(
        module,
        "get_bootstrap_readiness_service",
        lambda: _FakeBootstrapReadinessService(
            module,
            empty_system=False,
            market_results=[
                ("US", True, True),
                ("HK", True, False),
            ],
        ),
    )

    status = module.get_runtime_bootstrap_status(object())

    assert status.bootstrap_required is False
    assert status.bootstrap_state == "ready"


def test_bootstrap_status_evaluates_only_the_primary_market(monkeypatch):
    from app.services import runtime_preferences_service as module

    prefs = module.RuntimePreferences(
        primary_market="US",
        enabled_markets=["US", "HK"],
        bootstrap_state="ready",
    )
    db = object()
    calls = []

    monkeypatch.setattr(module, "get_runtime_preferences", lambda _db: prefs)
    monkeypatch.setattr(
        module,
        "get_bootstrap_readiness_service",
        lambda: _FakeBootstrapReadinessService(
            module,
            empty_system=False,
            market_results=[
                ("US", True, True),
                ("HK", False, True),
            ],
            calls=calls,
        ),
    )

    status = module.get_runtime_bootstrap_status(db)

    assert calls == [(db, "US", None)]
    assert status.bootstrap_required is False
    assert status.bootstrap_state == "ready"


def test_bootstrap_status_passes_bootstrap_start_boundary_to_readiness(monkeypatch):
    from datetime import datetime, timezone

    from app.services import runtime_preferences_service as module

    bootstrap_started_at = datetime(2026, 5, 4, 9, 30, tzinfo=timezone.utc)
    prefs = module.RuntimePreferences(
        primary_market="US",
        enabled_markets=["US"],
        bootstrap_state="running",
        bootstrap_started_at=bootstrap_started_at,
    )
    db = object()
    calls = []

    monkeypatch.setattr(module, "get_runtime_preferences", lambda _db: prefs)
    monkeypatch.setattr(
        module,
        "get_bootstrap_readiness_service",
        lambda: _FakeBootstrapReadinessService(
            module,
            empty_system=False,
            market_results=[("US", True, True)],
            calls=calls,
        ),
    )

    status = module.get_runtime_bootstrap_status(db)

    assert calls == [(db, "US", bootstrap_started_at)]
    assert status.bootstrap_state == "ready"


def test_save_runtime_preferences_preserves_running_bootstrap_start_boundary() -> None:
    from datetime import datetime, timezone

    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    from app.database import Base
    from app.models.app_settings import AppSetting
    from app.services import runtime_preferences_service as module

    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    db = sessionmaker(engine)()
    try:
        existing_started_at = datetime(2026, 5, 4, 9, 30, tzinfo=timezone.utc)
        db.add(
            AppSetting(
                key=module.BOOTSTRAP_STARTED_AT_KEY,
                value=existing_started_at.isoformat(),
                category=module.RUNTIME_SETTINGS_CATEGORY,
            )
        )
        db.add(
            AppSetting(
                key=module.BOOTSTRAP_STATE_KEY,
                value="running",
                category=module.RUNTIME_SETTINGS_CATEGORY,
            )
        )
        db.commit()

        prefs = module.save_runtime_preferences(
            db,
            primary_market="US",
            enabled_markets=["US", "HK"],
            bootstrap_state="running",
        )

        persisted_started_at = (
            db.query(AppSetting)
            .filter(AppSetting.key == module.BOOTSTRAP_STARTED_AT_KEY)
            .one()
        )
        assert prefs.bootstrap_started_at == existing_started_at
        assert persisted_started_at.value == existing_started_at.isoformat()
    finally:
        db.close()
        engine.dispose()


def test_save_runtime_preferences_resets_bootstrap_start_boundary_for_new_attempt() -> (
    None
):
    from datetime import datetime, timezone

    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    from app.database import Base
    from app.models.app_settings import AppSetting
    from app.services import runtime_preferences_service as module

    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    db = sessionmaker(engine)()
    try:
        old_started_at = datetime(2020, 1, 1, tzinfo=timezone.utc)
        db.add(
            AppSetting(
                key=module.BOOTSTRAP_STARTED_AT_KEY,
                value=old_started_at.isoformat(),
                category=module.RUNTIME_SETTINGS_CATEGORY,
            )
        )
        db.add(
            AppSetting(
                key=module.BOOTSTRAP_STATE_KEY,
                value="failed",
                category=module.RUNTIME_SETTINGS_CATEGORY,
            )
        )
        db.commit()

        before_save = datetime.now(timezone.utc)
        prefs = module.save_runtime_preferences(
            db,
            primary_market="US",
            enabled_markets=["US"],
            bootstrap_state="running",
        )
        after_save = datetime.now(timezone.utc)

        persisted_started_at = (
            db.query(AppSetting)
            .filter(AppSetting.key == module.BOOTSTRAP_STARTED_AT_KEY)
            .one()
        )
        assert prefs.bootstrap_started_at is not None
        assert before_save <= prefs.bootstrap_started_at <= after_save
        assert persisted_started_at.value == prefs.bootstrap_started_at.isoformat()
    finally:
        db.close()
        engine.dispose()


def test_ready_primary_market_skips_the_empty_system_probe(monkeypatch):
    from app.services import runtime_preferences_service as module

    prefs = module.RuntimePreferences(
        primary_market="US",
        enabled_markets=["US", "HK"],
        bootstrap_state="ready",
    )
    service = _FakeBootstrapReadinessService(
        module,
        empty_system=True,
        market_results=[("US", True, True), ("HK", False, False)],
    )
    monkeypatch.setattr(module, "get_runtime_preferences", lambda _db: prefs)
    monkeypatch.setattr(module, "get_bootstrap_readiness_service", lambda: service)

    status = module.get_runtime_bootstrap_status(object())

    assert service.empty_system_checks == 0
    assert status.empty_system is False
    assert status.bootstrap_state == "ready"


def test_not_started_bootstrap_checks_only_for_an_empty_system(monkeypatch):
    from app.services import runtime_preferences_service as module

    prefs = module.RuntimePreferences(
        primary_market="US",
        enabled_markets=["US"],
        bootstrap_state="not_started",
    )
    calls = []
    service = _FakeBootstrapReadinessService(
        module,
        empty_system=True,
        market_results=[("US", True, True)],
        calls=calls,
    )
    monkeypatch.setattr(module, "get_runtime_preferences", lambda _db: prefs)
    monkeypatch.setattr(module, "get_bootstrap_readiness_service", lambda: service)

    status = module.get_runtime_bootstrap_status(object())

    assert calls == []
    assert service.empty_system_checks == 1
    assert status.empty_system is True
    assert status.bootstrap_required is True


def test_get_runtime_preferences_reads_every_setting_in_one_query() -> None:
    from sqlalchemy import create_engine, event
    from sqlalchemy.orm import sessionmaker

    from app.database import Base
    from app.models.app_settings import AppSetting
    from app.services import runtime_preferences_service as module

    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    db = sessionmaker(engine)()
    try:
        for key, value in (
            (module.PRIMARY_MARKET_KEY, "HK"),
            (module.ENABLED_MARKETS_KEY, '["us"]'),
            (module.BOOTSTRAP_STATE_KEY, "running"),
            (module.BOOTSTRAP_STARTED_AT_KEY, "2026-05-04T09:30:00+00:00"),
        ):
            db.add(
                AppSetting(
                    key=key, value=value, category=module.RUNTIME_SETTINGS_CATEGORY
                )
            )
        db.commit()
        statements = []
        event.listen(
            engine,
            "before_cursor_execute",
            lambda *args: statements.append(args[2]),
        )

        prefs = module.get_runtime_preferences(db)

        assert len(statements) == 1
        assert prefs.primary_market == "HK"
        assert prefs.enabled_markets == ["HK", "US"]
        assert prefs.bootstrap_state == "running"
        assert prefs.bootstrap_started_at is not None
    finally:
        db.close()
        engine.dispose()

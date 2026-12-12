"""Economic theme measurement: event contract, runtime switches and storage.

Clients POST batches of 1 to 20 typed events. Every value is an enum, a UUID,
a bounded integer, a UTC timestamp or a supported market code, so the store
can hold no free text, symbols, URLs, source content or portfolio data.
``event_id`` is the primary key, so retries and replays converge on one row.

Measurement and the workspace stage are separate switches, both off/control
by default (``THEME_MEASUREMENT_*`` environment variables). A stage is exposed
only once every PR that builds it has landed (``COMPLETE_WORKSPACE_STAGES``).
"""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
from functools import lru_cache
from typing import Literal
from uuid import UUID

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy.orm import Session

from app.tasks.market_queues import SUPPORTED_MARKETS, normalize_market

SCHEMA_VERSION = 1
MAX_BATCH_EVENTS = 20
MAX_BODY_BYTES = 32 * 1024
SESSION_EVENTS_PER_MINUTE = 120
EVENTS_PER_MINUTE = 3000

WorkspaceStage = Literal["control", "discovery", "research", "rotation", "briefing"]
# D-F complete discovery, G-J research, K-M rotation, N briefing. Each lands
# here only with its last PR, so an operator cannot expose a partial stage.
COMPLETE_WORKSPACE_STAGES: frozenset[str] = frozenset({"control"})

Environment = Literal["production", "development", "demo", "test"]
EventName = Literal[
    "entry",
    "catalog_ready",
    "catalog_error",
    "theme_open",
    "evidence_open",
    "relationship_open",
    "follow_changed",
    "company_open",
    "scan_submitted",
    "scan_completed",
    "results_viewed",
    "watchlist_added",
    "action_failed",
    "briefing_open",
]
Surface = Literal["overview", "detail", "scan", "stock", "watchlist", "briefing"]
ENTRY_SURFACES = frozenset({"overview", "detail"})
# member/non_member: the client resolved the security against the selected
# theme's pinned membership. The rest name why an action cannot qualify or
# how it failed.
Reason = Literal[
    "member",
    "non_member",
    "duplicate",
    "automatic",
    "historical",
    "followed",
    "unfollowed",
    "network",
    "server",
    "timeout",
    "rejected",
    "unavailable",
]


class ThemeMeasurementSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="THEME_MEASUREMENT_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    enabled: bool = False
    workspace_stage: WorkspaceStage = "control"
    # A production server stores only production events: static, demo and
    # test traffic never reaches production measurement.
    environment: Environment = "production"
    release: str = Field(default="unknown", pattern=r"^(?:[0-9a-f]{7,40}|unknown)$")
    # Off means session-only descriptive mode: device keys are dropped.
    device_keys_allowed: bool = False
    # Empty means no experiment: every device gets the configured stage.
    experiment_salt: str = Field(default="", max_length=64)


@lru_cache(maxsize=1)
def measurement_settings() -> ThemeMeasurementSettings:
    return ThemeMeasurementSettings()


def theme_measurement_runtime(*, themes_enabled: bool) -> dict[str, object]:
    """Switches the frontend reads from /v1/app-capabilities."""
    settings = measurement_settings()
    stage = settings.workspace_stage
    return {
        "enabled": settings.enabled and themes_enabled,
        "workspace_stage": (
            stage if themes_enabled and stage in COMPLETE_WORKSPACE_STAGES else "control"
        ),
        "schema_version": SCHEMA_VERSION,
        "environment": settings.environment,
        "release": settings.release,
        "device_keys_allowed": settings.device_keys_allowed,
        "experiment_salt": settings.experiment_salt or None,
    }


class ThemeEventIn(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[1]
    event_id: UUID
    session_id: UUID
    occurred_at: AwareDatetime
    event: EventName
    surface: Surface
    assignment: WorkspaceStage
    stage: WorkspaceStage
    release: str = Field(pattern=r"^(?:[0-9a-f]{7,40}|unknown)$")
    environment: Environment
    device_key: UUID | None = None
    generation_id: UUID | None = None
    theme_id: UUID | None = None
    market: str | None = None
    correlation_id: UUID | None = None
    reason: Reason | None = None
    eligible_count: int | None = Field(default=None, ge=0, le=100_000)
    duration_ms: int | None = Field(default=None, ge=0, le=86_400_000)

    @field_validator("occurred_at")
    @classmethod
    def _utc(cls, value: datetime) -> datetime:
        return value.astimezone(timezone.utc)

    @field_validator("market")
    @classmethod
    def _supported_market(cls, value: str | None) -> str | None:
        if value is None:
            return None
        try:
            market = normalize_market(value)
        except ValueError:
            market = None  # its message echoes the value, which may be a symbol
        if market not in SUPPORTED_MARKETS:
            raise ValueError("unsupported market")
        return market

    @model_validator(mode="after")
    def _entry_route(self) -> "ThemeEventIn":
        if self.event == "entry" and self.surface not in ENTRY_SURFACES:
            raise ValueError("entry surface must be overview or detail")
        return self


class ThemeEventBatch(BaseModel):
    model_config = ConfigDict(extra="forbid")

    events: list[ThemeEventIn] = Field(min_length=1, max_length=MAX_BATCH_EVENTS)


class MinuteRateLimiter:
    """Per-session and total event budgets over one-minute windows.

    ponytail: per-process counters, so the total budget scales with the worker
    count. Move to the coordination Redis if floods ever span workers.
    """

    def __init__(self) -> None:
        self._minute: int | None = None
        self._total = 0
        self._by_session: Counter[UUID] = Counter()

    def allow(self, batch: ThemeEventBatch, now: float) -> bool:
        minute = int(now // 60)
        if minute != self._minute:
            self._minute, self._total, self._by_session = minute, 0, Counter()
        wanted = Counter(event.session_id for event in batch.events)
        if self._total + len(batch.events) > EVENTS_PER_MINUTE or any(
            self._by_session[session] + count > SESSION_EVENTS_PER_MINUTE
            for session, count in wanted.items()
        ):
            return False
        self._total += len(batch.events)
        self._by_session.update(wanted)
        return True


def store_theme_events(
    db: Session,
    batch: ThemeEventBatch,
    *,
    received_at: datetime,
    settings: ThemeMeasurementSettings,
) -> dict[str, int | str]:
    """Insert new events and skip known event IDs. Safe to retry."""
    # Imported here so the contract loads without a database (report replays).
    from app.models.theme_event import ThemeEvent

    rows = []
    for event in batch.events:
        if settings.environment == "production" and event.environment != "production":
            continue
        row = event.model_dump()
        if not settings.device_keys_allowed:
            row["device_key"] = None
        rows.append({**row, "received_at": received_at})
    stored = 0
    if rows:
        if db.get_bind().dialect.name == "postgresql":
            from sqlalchemy.dialects.postgresql import insert
        else:
            from sqlalchemy.dialects.sqlite import insert
        result = db.execute(
            insert(ThemeEvent).values(rows).on_conflict_do_nothing(index_elements=["event_id"])
        )
        db.commit()
        stored = result.rowcount
    return {
        "status": "stored",
        "stored": stored,
        "duplicates": len(rows) - stored,
        "excluded": len(batch.events) - len(rows),
    }

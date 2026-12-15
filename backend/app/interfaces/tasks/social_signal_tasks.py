"""Dedicated Celery entry points for the private Social Signal pipeline."""

from __future__ import annotations

import asyncio
from dataclasses import asdict
from datetime import datetime, timezone

from sqlalchemy import func, select

from app.celery_app import celery_app


def _now(value=None):
    if value is None:
        return datetime.now(timezone.utc)
    parsed = datetime.fromisoformat(value) if isinstance(value, str) else value
    return parsed.replace(tzinfo=timezone.utc) if parsed.tzinfo is None else parsed.astimezone(timezone.utc)


def _run_result(value):
    result = asdict(value)
    result["coverage_summary"] = list(value.coverage_summary)
    result["reason_codes"] = list(value.reason_codes)
    return result


def _schedule_resume(run_id, now):
    from app.config import settings
    from app.database import SessionLocal
    from app.services.social_llm_budget_service import SocialLLMBudgetService
    reset = SocialLLMBudgetService(
        SessionLocal,
        daily_limit_usd=settings.social_llm_daily_budget_usd,
        budget_timezone=settings.social_llm_budget_timezone,
    ).status(now).next_reset_at
    resume_social_analysis.apply_async(args=[run_id], eta=reset, queue="social_ingestion")


@celery_app.task(
    bind=True,
    name="app.interfaces.tasks.social_signal_tasks.refresh_social_signals",
)
def refresh_social_signals(self, origin="scheduled", scheduled_for=None):
    from celery.exceptions import MaxRetriesExceededError

    from app.wiring.use_case_factories import get_refresh_social_signals_use_case
    now = _now(scheduled_for)
    replay = {}
    if origin == "attachment-evidence":
        # New attachment text changes saved posts, not the lists, so X is not read again.
        saved_run_id, collecting = _latest_attachment_replay_run(now)
        if collecting:
            try:
                raise self.retry(countdown=30, max_retries=20)
            except MaxRetriesExceededError:
                return {"status": "skipped", "reason_codes": ["collection_in_progress"]}
        if saved_run_id is None:
            return {"status": "skipped", "reason_codes": ["no_resumable_generation"]}
        replay = {"saved_run_id": saved_run_id, "refresh_prepared_evidence": True}
    result = asyncio.run(get_refresh_social_signals_use_case().execute(origin, now, **replay))
    if result.processing_status == "deferred" and "analysis_incomplete" in result.reason_codes:
        _schedule_resume(result.run_id, now)
    return _run_result(result)


def _latest_publication(db):
    """A generation created before the latest publication would republish stale reads."""
    from app.infra.db.models.social_signals import SocialSignalRun
    return db.scalar(select(func.max(SocialSignalRun.created_at)).where(SocialSignalRun.status == "published"))


def _resume_superseded(run_id):
    from app.database import SessionLocal
    from app.infra.db.models.social_signals import SocialSignalRun
    with SessionLocal() as db:
        run = db.get(SocialSignalRun, run_id)
        if run is None:
            return False
        if run.status == "failed":
            return run.application_progress_json.get("failure", {}).get("reason_code") == "generation_superseded"
        # A publication closes the older generations it can see; one created
        # later with an older timestamp is caught here. Admin retries of
        # published or analysis-failed generations are deliberate.
        published_at = _latest_publication(db)
        return run.status == "running" and published_at is not None and run.created_at <= published_at


def _social_enabled(db):
    from app.infra.db.models.social_signals import SocialSourceRegistry
    registry = db.get(SocialSourceRegistry, 1)
    return registry is not None and registry.mode != "off" and registry.provider != "disabled"


def _collected(run):
    """Every source read settled, and at least one succeeded."""
    sources = set(run.application_progress_json.get("sources", {}))
    outcomes = run.source_outcomes_json
    return (
        set(run.application_progress_json.get("observations", {})) == sources
        and set(outcomes) == sources
        and all(outcome.get("read_status") in {"success", "failed"} for outcome in outcomes.values())
        and any(outcome.get("read_status") == "success" for outcome in outcomes.values())
    )


def _current_replay_scope(db):
    from app.infra.db.models.social_signals import (
        SocialSourceConfiguration,
        SocialSourceRegistry,
    )
    from app.models.theme import ContentSource

    registry = db.get(SocialSourceRegistry, 1)
    if registry is None or registry.mode not in {"live", "validation"} or registry.provider == "disabled":
        return None, None
    sources = db.scalars(
        select(SocialSourceConfiguration)
        .where(SocialSourceConfiguration.lifecycle_state == "enabled")
        .order_by(SocialSourceConfiguration.content_source_id)
    ).all()
    if len(sources) < 2:
        return None, None
    pins = {}
    for source in sources:
        content_source = db.get(ContentSource, source.content_source_id)
        if content_source is None:
            return None, None
        pins[str(source.content_source_id)] = {
            "list_id": source.x_list_id,
            "name": content_source.name,
            "version": source.version,
        }
    return registry.provider, pins


def _compatible_replay_run(run, provider, current_pins, *, require_observations):
    payload = run.application_progress_json
    provenance = payload.get("historical", {
        "sources": payload.get("sources", {}),
        "provider": run.provider,
    })
    if provenance.get("provider") != provider:
        return False
    saved_sources = provenance.get("sources", {})
    observations = payload.get("observations", {})
    return all(
        saved_sources.get(source_id) == pin
        and (not require_observations or source_id in observations)
        for source_id, pin in current_pins.items()
    )


def _latest_attachment_replay_run(now):
    """The newest generation, once its reads are saved.

    When a newer generation is still reading its lists, the replay waits for it
    to settle instead of publishing older reads over it or dropping the new
    attachment evidence.
    """
    from app.database import SessionLocal
    from app.infra.db.models.social_signals import SocialSignalRun
    from app.infra.db.repositories.social_refresh_support import RETAINED_EVIDENCE
    with SessionLocal() as db:
        provider, current_pins = _current_replay_scope(db)
        if provider is None:
            return None, False
        for run_id in db.scalars(select(SocialSignalRun.id).where(
            SocialSignalRun.status.in_(("published", "running", "staged", "failed")),
            SocialSignalRun.created_at >= now - RETAINED_EVIDENCE,
        ).order_by(SocialSignalRun.created_at.desc(), SocialSignalRun.id.desc())):
            run = db.get(SocialSignalRun, run_id)
            if run is None:
                continue
            if _collected(run):
                if _compatible_replay_run(run, provider, current_pins, require_observations=True):
                    return run.id, False
                continue
            if run.status == "running" and _compatible_replay_run(
                run, provider, current_pins, require_observations=False
            ):
                return None, True
        return None, False


def _latest_resumable_run(now):
    from app.database import SessionLocal
    from app.infra.db.models.social_signals import SocialSignalRun
    from app.infra.db.repositories.social_refresh_support import RETAINED_EVIDENCE
    with SessionLocal() as db:
        if not _social_enabled(db):
            return None
        recent = SocialSignalRun.created_at >= now - RETAINED_EVIDENCE
        candidates = select(SocialSignalRun.id).where(SocialSignalRun.status == "running", recent)
        published_at = _latest_publication(db)
        if published_at is not None:
            candidates = candidates.where(SocialSignalRun.created_at > published_at)
        replayed_run_ids = set(db.scalars(select(
            SocialSignalRun.application_progress_json[("replay", "saved_run_id")].as_string()
        ).where(recent)))
        candidate_ids = db.scalars(candidates.order_by(
            SocialSignalRun.created_at.desc(), SocialSignalRun.id.desc()
        )).all()
        runs = (db.get(SocialSignalRun, run_id) for run_id in candidate_ids if run_id not in replayed_run_ids)
        return next((run.id for run in runs if _collected(run)), None)


@celery_app.task(
    bind=True,
    name="app.interfaces.tasks.social_signal_tasks.resume_social_analysis",
)
def resume_social_analysis(self, saved_run_id=None, scheduled_for=None):
    from app.wiring.use_case_factories import get_refresh_social_signals_use_case
    if saved_run_id is not None and _resume_superseded(saved_run_id):
        return {"status": "skipped", "reason_codes": ["generation_superseded"]}
    now = _now(scheduled_for)
    saved_run_id = saved_run_id or _latest_resumable_run(now)
    if saved_run_id is None:
        return {"status": "skipped", "reason_codes": ["no_resumable_generation"]}
    result = asyncio.run(get_refresh_social_signals_use_case().execute(
        f"budget-resume:{saved_run_id}", now, saved_run_id=saved_run_id
    ))
    if result.processing_status == "deferred":
        _schedule_resume(result.run_id, now)
    return _run_result(result)


@celery_app.task(
    bind=True,
    name="app.interfaces.tasks.social_signal_tasks.validate_social_source",
)
def validate_social_source(self, source_id, actor="admin"):
    from app.use_cases.social_signals.validate_source import SocialSourceValidationDeferred
    from app.wiring.use_case_factories import get_validate_social_source_use_case
    try:
        outcome = get_validate_social_source_use_case().execute(int(source_id), actor)
    except SocialSourceValidationDeferred as exc:
        raise self.retry(exc=exc, countdown=30, max_retries=20)
    result = asdict(outcome)
    result["tested_at"] = outcome.tested_at.isoformat()
    return result


__all__ = ["refresh_social_signals", "resume_social_analysis", "validate_social_source"]

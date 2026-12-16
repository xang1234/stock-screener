"""Operator recovery of live attachments that failed for a since-fixed cause."""

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker

from app.database import Base
from app.models.theme import ContentAttachment, ContentItem

NOW = datetime(2026, 12, 16, tzinfo=timezone.utc)
RECENT = NOW - timedelta(days=1)


@pytest.fixture
def sessions():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    return sessionmaker(bind=engine)


def attach(sessions, *rows):
    with sessions.begin() as db:
        item = ContentItem(source_type="twitter", external_id="1", content="post")
        db.add(item)
        db.flush()
        for number, (status, error_code, observed_at) in enumerate(rows):
            db.add(
                ContentAttachment(
                    content_item_id=item.id,
                    kind="image",
                    url=f"https://pbs.twimg.com/media/{number}.jpg",
                    reference_key=str(number),
                    status=status,
                    error_code=error_code,
                    observed_at=observed_at,
                    attempt_count=3,
                    next_attempt_at=observed_at + timedelta(minutes=8),
                    prepared_text="evidence" if status == "partial" else None,
                )
            )
    return states(sessions)


def states(sessions):
    with sessions() as db:
        return [
            (row.status, row.error_code, row.attempt_count, row.next_attempt_at is None)
            for row in db.scalars(select(ContentAttachment).order_by(ContentAttachment.id))
        ]


def test_dry_run_counts_and_apply_requeues_only_recent_matching_failures(sessions):
    from app.services.live_attachment_worker import prepare_pending_attachment
    from scripts.requeue_failed_attachments import requeue, summary

    before = attach(
        sessions,
        ("failed", "model_auth_failed", RECENT),
        ("failed", "model_auth_failed", NOW - timedelta(days=30)),
        ("failed", "article_content_unavailable", RECENT),
        ("partial", "model_auth_failed", RECENT),
    )

    assert summary(sessions, NOW - timedelta(days=14)) == {
        ("failed", "model_auth_failed"): 1,
        ("failed", "article_content_unavailable"): 1,
        ("partial", "model_auth_failed"): 1,
    }
    assert requeue(sessions, NOW, error_code="model_auth_failed", since_days=14) == 1
    assert states(sessions) == before

    assert requeue(
        sessions, NOW, error_code="model_auth_failed", since_days=14, apply=True
    ) == 1
    assert states(sessions) == [("pending", None, 0, True), *before[1:]]
    assert requeue(
        sessions, NOW, error_code="model_auth_failed", since_days=14, apply=True
    ) == 0

    def prepare(kind, url):
        return SimpleNamespace(
            text="Chart text", original_text="Chart text", content_sha256="a" * 64,
            final_url=url, status="complete", provenance={},
        )

    assert prepare_pending_attachment(sessions, prepare, now=NOW)
    assert states(sessions)[0][0] == "complete"


def test_cli_defaults_to_a_dry_run(sessions, monkeypatch, capsys):
    from app import database
    from scripts import requeue_failed_attachments

    before = attach(sessions, ("failed", "model_auth_failed", datetime.now(timezone.utc)))
    monkeypatch.setattr(database, "SessionLocal", sessions)

    assert requeue_failed_attachments.main(["--error-code", "model_auth_failed"]) == 0

    out = capsys.readouterr().out
    assert "failed model_auth_failed: 1" in out
    assert "would requeue 1 failed model_auth_failed attachments" in out
    assert states(sessions) == before

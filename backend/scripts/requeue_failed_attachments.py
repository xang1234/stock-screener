"""Count live attachments by status and error code, and requeue failed ones
whose cause is fixed, such as a rejected provider key (model_auth_failed).

Only attachments observed in the last --since-days days count. With
--error-code, a dry run prints how many failed attachments with that code it
would requeue; --apply returns them to pending with a fresh attempt budget in
one statement. Attachments that already hold evidence (partial) stay as they
are. Running it again finds nothing new to requeue.
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def summary(session_factory, since):
    from sqlalchemy import func, select

    from app.models.theme import ContentAttachment

    with session_factory() as db:
        rows = db.execute(
            select(ContentAttachment.status, ContentAttachment.error_code, func.count())
            .where(ContentAttachment.observed_at >= since)
            .group_by(ContentAttachment.status, ContentAttachment.error_code)
        )
        return {(status, code): count for status, code, count in rows}


def requeue(session_factory, now, *, error_code, since_days=14, apply=False):
    from sqlalchemy import func, select, update

    from app.models.theme import ContentAttachment

    match = (
        ContentAttachment.status == "failed",
        ContentAttachment.error_code == error_code,
        ContentAttachment.observed_at >= now - timedelta(days=since_days),
    )
    if not apply:
        with session_factory() as db:
            return db.scalar(select(func.count()).select_from(ContentAttachment).where(*match))
    with session_factory.begin() as db:
        return db.execute(
            update(ContentAttachment)
            .where(*match)
            .values(
                status="pending",
                attempt_count=0,
                error_code=None,
                next_attempt_at=None,
                lease_token=None,
                lease_until=None,
            )
        ).rowcount


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--error-code", help="requeue failed attachments with this error code")
    parser.add_argument("--since-days", type=int, default=14, help="observed within this many days (default 14)")
    parser.add_argument("--apply", action="store_true", help="write the requeue instead of only counting")
    args = parser.parse_args(argv)
    if args.since_days <= 0:
        parser.error("--since-days must be positive")
    if args.apply and not args.error_code:
        parser.error("--apply needs --error-code")
    from app.database import SessionLocal

    now = datetime.now(timezone.utc)
    counts = summary(SessionLocal, now - timedelta(days=args.since_days))
    for (status, code), count in sorted(counts.items(), key=str):
        print(f"{status} {code or '-'}: {count}")
    if args.error_code:
        count = requeue(
            SessionLocal, now, error_code=args.error_code, since_days=args.since_days, apply=args.apply
        )
        verb = "requeued" if args.apply else "would requeue"
        print(f"{verb} {count} failed {args.error_code} attachments")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

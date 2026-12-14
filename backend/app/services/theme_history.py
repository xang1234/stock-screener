"""Point-in-time history of published Economic Theme generations.

Capture copies one verified published bundle into immutable rows: one per
generation, one per theme in it. Capture only reads a sealed bundle through
the hash-checking reader, so a rerun, a race or a crash converges on the same
rows, and nothing is inferred from current membership.

A history read selects generations by release time (``published_at``), never by
metric date, so a late publication stays invisible until it was published.
"""

from __future__ import annotations

import base64
import logging
from collections import defaultdict
from collections.abc import Iterable
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from itertools import pairwise
from uuid import UUID

from sqlalchemy import exists, func, null, or_, select, text, tuple_, union_all
from sqlalchemy.dialects import postgresql, sqlite
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.models.economic_taxonomy_runtime import (
    ServingGeneration,
    ServingGenerationEvent,
)
from app.models.theme_history import (
    EconomicThemeHistoryGap as Gap,
)
from app.models.theme_history import (
    EconomicThemeHistoryGeneration as Generation,
)
from app.models.theme_history import (
    EconomicThemeHistoryObservation as Observation,
)
from app.services.economic_theme_read_service import (
    EconomicThemeReader,
    EconomicThemeReadError,
)
from app.services.theme_research import RANKING_VIEWS, read_theme_research
from app.utils.datetime_utils import as_aware_utc

logger = logging.getLogger(__name__)

HISTORY_CONTRACT_VERSION = "economic-theme-history-v1"
DEFAULT_DAYS = 90
MAX_DAYS = 366
MAX_GENERATIONS = 500
RANK_BASELINE_DAYS = 7
RANK_WINDOW_DAYS = 30


class ThemeHistoryNotFound(LookupError):
    pass


class ThemeHistoryInvalidCursor(ValueError):
    pass


def capture_generation(session_factory, generation_id: UUID, *, source: str) -> dict:
    """Capture one published generation in its own transaction."""

    result = {"generation_id": str(generation_id)}
    with session_factory() as db:
        published = db.execute(
            select(
                ServingGenerationEvent.created_at,
                ServingGenerationEvent.details,
                ServingGeneration.expected_parent_generation_id,
            )
            .join(
                ServingGeneration,
                ServingGeneration.id == ServingGenerationEvent.serving_generation_id,
            )
            .where(
                ServingGenerationEvent.serving_generation_id == generation_id,
                ServingGenerationEvent.event_type == "published",
            )
        ).first()
        if published is None:
            return {**result, "status": "unavailable", "reason": "generation_not_published"}
        try:
            research = read_theme_research(db, generation_id)
        except EconomicThemeReadError as exc:
            return {**result, "status": "unavailable", "reason": str(exc)}
        catalog = research.catalog
        list_view = research.list_view()
        db.add(
            Generation(
                generation_id=generation_id,
                parent_generation_id=published.expected_parent_generation_id,
                published_at=as_aware_utc(published.created_at),
                authority_mode=str((published.details or {}).get("mode") or "unknown"),
                metrics_as_of=_parse(catalog.get("metrics_as_of")),
                metrics_formula_version=catalog.get("metrics_formula_version"),
                metrics_revision_id=UUID(catalog["metrics_revision_id"]),
                taxonomy_version_id=UUID(catalog["taxonomy_version_id"]),
                manifest_hash=catalog["generation_input_manifest_hash"],
                bundle_hash=catalog["generation"]["reader_snapshot_semantic_hash"],
                ranking_cohorts=list_view["ranking_cohorts"],
                redirects=[
                    {
                        "source_theme_id": str(row["source_theme_id"]),
                        "target_theme_id": str(row["target_theme_id"]),
                    }
                    for row in catalog.get("redirects", [])
                ],
                theme_count=len(catalog["themes"]),
                capture_source=source,
            )
        )
        try:
            # The generation row is flushed first: observations reference it.
            db.flush()
            db.add_all(_observations(list_view, generation_id, research))
            db.commit()
        except IntegrityError:
            db.rollback()
            if db.get(Generation, generation_id) is None:
                # The bundle itself repeats a key; nothing was written.
                return {**result, "status": "unavailable", "reason": "history_rows_conflict"}
            # Another worker captured it first, from the same immutable bundle.
            return {**result, "status": "already_captured"}
        return {**result, "status": "captured", "theme_count": len(catalog["themes"])}


def catch_up(session_factory, *, limit: int = 50) -> dict:
    """Capture up to ``limit`` of the oldest published generations history lacks.

    One transaction per generation, so an interrupted run keeps what it
    committed. A generation that cannot be captured is reported and stepped
    over, so it never blocks the newer ones behind it.
    """

    report = {"captured": 0, "already_captured": 0, "unavailable": [], "remaining": 0}
    # Failures stay uncaptured, ahead of everything not yet tried.
    skipped = 0
    while (done := report["captured"] + report["already_captured"]) < limit:
        with session_factory() as db:
            batch = list(
                db.scalars(_uncaptured_published().offset(skipped).limit(limit - done))
            )
        if not batch:
            break
        for generation_id in batch:
            try:
                outcome = capture_generation(session_factory, generation_id, source="catch_up")
            except Exception as exc:  # one bad generation must not stop the rest
                logger.exception("Economic theme history capture failed for %s", generation_id)
                outcome = {
                    "generation_id": str(generation_id),
                    "status": "unavailable",
                    "reason": f"capture_failed:{type(exc).__name__}",
                }
            if outcome["status"] == "unavailable":
                report["unavailable"].append(
                    {"generation_id": outcome["generation_id"], "reason": outcome["reason"]}
                )
                skipped += 1
            else:
                report[outcome["status"]] += 1
    with session_factory() as db:
        report["remaining"] = db.scalar(
            select(func.count()).select_from(_uncaptured_published().subquery())
        )
    return report


def record_gaps(session_factory, unavailable: list[dict]) -> None:
    """Record each publication history cannot capture, so GC cannot erase its gap.

    ``unavailable`` takes ``catch_up``'s rows. Safe to rerun or race: a gap
    already recorded is kept as it is, and a captured generation is skipped.
    Raises LookupError when a generation has no published event to date its
    gap from, so the caller must not prune.
    """

    reasons = {UUID(row["generation_id"]): row["reason"] for row in unavailable}
    if not reasons:
        return
    with session_factory() as db:
        published_at = dict(
            db.execute(
                select(ServingGenerationEvent.serving_generation_id, ServingGenerationEvent.created_at)
                .where(
                    ServingGenerationEvent.event_type == "published",
                    ServingGenerationEvent.serving_generation_id.in_(reasons),
                )
            ).all()
        )
        missing = reasons.keys() - published_at.keys()
        if missing:
            raise LookupError(f"generation_not_published:{','.join(sorted(map(str, missing)))}")
        captured = set(
            db.scalars(select(Generation.generation_id).where(Generation.generation_id.in_(reasons)))
        )
        rows = [
            {
                "generation_id": generation_id,
                "published_at": as_aware_utc(published_at[generation_id]),
                "reason": reason,
            }
            for generation_id, reason in reasons.items()
            if generation_id not in captured
        ]
        if not rows:
            return
        dialect = postgresql if db.get_bind().dialect.name == "postgresql" else sqlite
        db.execute(
            dialect.insert(Gap).values(rows).on_conflict_do_nothing(index_elements=["generation_id"])
        )
        db.commit()


@contextmanager
def _one_snapshot(db: Session):
    if db.get_bind().dialect.name != "postgresql":
        yield db
        return
    # PostgreSQL fixes a transaction's isolation at its first query, and the
    # caller's session may already be inside one.
    with Session(bind=db.get_bind()) as snapshot:
        snapshot.execute(text("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY"))
        yield snapshot


def read_history(
    db: Session,
    theme_id: UUID,
    *,
    as_of: datetime,
    days: int,
    limit: int | None = None,
    cursor: str | None = None,
) -> dict:
    """One page of the releases in the window, captured or not, oldest first.

    A page holds up to ``limit`` releases (``MAX_GENERATIONS`` by default).
    Pass a page's ``next_cursor`` back with the same ``as_of`` and ``days``
    for the next one; joined, the pages equal one read of the whole window.
    """

    limit = MAX_GENERATIONS if limit is None else limit
    with _one_snapshot(db) as snapshot:
        return _read_history(
            snapshot, theme_id, as_of=as_of, days=days, limit=limit, cursor=cursor
        )


def _read_history(
    db: Session, theme_id: UUID, *, as_of: datetime, days: int, limit: int, cursor: str | None
) -> dict:
    as_of = as_aware_utc(as_of)
    try:
        start = as_of - timedelta(days=days)
    except OverflowError:  # an as_of near year 1 predates any history
        raise ThemeHistoryNotFound("economic_theme_history_not_found") from None
    if not 1 <= limit <= MAX_GENERATIONS:
        raise ValueError("invalid_limit")
    after, predecessor_id = (None, None) if cursor is None else _decode_cursor(cursor, start, as_of)

    def past_boundary(published_at, generation_id):
        if after is None:
            return published_at > start
        return tuple_(published_at, generation_id) > after

    releases = _captured_and_uncaptured_releases()
    ordered = (
        select(releases.c.published_at, releases.c.generation_id, Generation)
        .select_from(releases)
        .outerjoin(Generation, Generation.generation_id == releases.c.generation_id)
        .order_by(releases.c.published_at, releases.c.generation_id)
    )
    page = db.execute(
        ordered.where(
            past_boundary(releases.c.published_at, releases.c.generation_id),
            releases.c.published_at <= as_of,
        ).limit(limit + 1)
    ).all()
    has_more = len(page) > limit
    anchor = db.scalars(
        select(Generation)
        .where(Generation.published_at <= start)
        .order_by(Generation.published_at.desc(), Generation.generation_id.desc())
        .limit(1)
    ).first()
    # The cursor names the last captured generation the caller was shown, since
    # a release captured between page requests must not become the predecessor.
    cursor_predecessor = None
    if predecessor_id is not None:
        cursor_predecessor = db.scalars(
            select(Generation).where(
                Generation.generation_id == predecessor_id,
                tuple_(Generation.published_at, Generation.generation_id) <= after,
            )
        ).first()
        if cursor_predecessor is None:
            raise ThemeHistoryInvalidCursor("invalid_cursor")
    lead = []
    if after is None and anchor is not None:
        first_uncaptured_before_window = db.execute(
            ordered.where(
                tuple_(releases.c.published_at, releases.c.generation_id)
                > (anchor.published_at, anchor.generation_id),
                releases.c.published_at <= start,
            ).limit(1)
        ).all()
        lead = [(anchor.published_at, anchor.generation_id, anchor)] + first_uncaptured_before_window
    points = [(as_aware_utc(moment), *rest) for moment, *rest in lead + page]
    shown = points[:-1] if has_more else points
    timeline = [header for *_, header in shown if header is not None]

    window_filter = (
        or_(Generation.published_at > start, Generation.generation_id == anchor.generation_id)
        if anchor is not None
        else Generation.published_at > start
    )
    canonical, lineage = _lineage(
        db.scalars(
            select(Generation.redirects)
            .where(window_filter, Generation.published_at <= as_of)
            .order_by(Generation.published_at, Generation.generation_id)
        ),
        str(theme_id),
    )
    rows: dict = {}
    for row in db.scalars(
        select(Observation).where(
            Observation.generation_id.in_([header.generation_id for header in timeline]),
            Observation.economic_theme_id.in_([UUID(value) for value in lineage]),
        )
    ):
        rows.setdefault(row.generation_id, []).append(row)
    if not rows and not db.scalar(
        select(
            exists().where(
                Observation.economic_theme_id.in_([UUID(value) for value in lineage]),
                Observation.generation_id == Generation.generation_id,
                Generation.published_at <= as_of,
            )
        )
    ):
        raise ThemeHistoryNotFound("economic_theme_history_not_found")

    parents = {header.parent_generation_id for header in timeline} - {None}
    known = set(
        db.scalars(select(releases.c.generation_id).where(releases.c.generation_id.in_(parents)))
    )

    generations, gaps = [], []
    if after is None and anchor is None:
        gaps.append(_gap(start, points[0][0] if points else as_of, "history_unavailable"))
    previous = cursor_predecessor
    for index, (moment, generation_id, point) in enumerate(shown):
        until = points[index + 1][0] if index + 1 < len(points) else None
        if point is None:
            gaps.append(_gap(moment, until or as_of, "generation_not_captured", generation_id))
            continue
        if (
            previous is not None
            and point.parent_generation_id is not None
            and point.parent_generation_id != previous.generation_id
            and point.parent_generation_id not in known
        ):
            gaps.append(
                _gap(
                    as_aware_utc(previous.published_at),
                    moment,
                    "parent_generation_unavailable",
                    point.parent_generation_id,
                )
            )
        observed = sorted(rows.get(point.generation_id, []), key=lambda row: str(row.economic_theme_id))
        generations.append(
            {
                "generation_id": str(point.generation_id),
                "published_at": moment.isoformat(),
                "available_until": until.isoformat() if until else None,
                "metrics_as_of": _iso(point.metrics_as_of),
                "authority_mode": point.authority_mode,
                "manifest_hash": point.manifest_hash,
                "bundle_hash": point.bundle_hash,
                "metrics_formula_version": point.metrics_formula_version,
                "methodology_changed": None
                if previous is None
                else previous.metrics_formula_version != point.metrics_formula_version,
                "ranking_cohorts": point.ranking_cohorts,
                "status": "observed" if observed else "absent",
                "observations": [_observation_view(row) for row in observed],
            }
        )
        previous = point
    return {
        "history_contract_version": HISTORY_CONTRACT_VERSION,
        "requested_economic_theme_id": str(theme_id),
        "canonical_economic_theme_id": canonical,
        "lineage_theme_ids": sorted(lineage),
        "as_of": as_of.isoformat(),
        "window_start": start.isoformat(),
        "days": days,
        "generations": generations,
        "gaps": gaps,
        "has_more": has_more,
        "next_cursor": (
            _encode_cursor(*shown[-1][:2], previous.generation_id if previous else None)
            if has_more
            else None
        ),
    }


def read_rank_context(
    db: Session,
    *,
    generation_id: str,
    published_at: datetime | None,
    ranks: dict[str, dict[str, int | None]],
    canonical: dict[str, str],
) -> tuple[dict, dict[str, dict]]:
    """Compare a generation's ranks with captured history: (window, rank_change by theme).

    ``ranks`` holds the generation's own rank per theme and view, and
    ``canonical`` maps a merged theme ID to its live one. The baseline is the
    latest captured release at least ``RANK_BASELINE_DAYS`` older, within
    ``RANK_WINDOW_DAYS``. A release history lacks between the baseline (or the
    7-day mark) and this one is a gap, and a gap leaves every rank change
    unknown. ``unchanged_since`` walks back through consecutive captured
    releases whose ranks all equal these, so it never crosses a gap;
    ``publications_count`` counts that run, this release included.
    """

    window = {
        "baseline_generation_id": None,
        "baseline_published_at": None,
        "publications_count": 1,
        "unchanged_since": None,
        "has_gap": False,
        "reason": "generation_unpublished",
    }
    if published_at is None:
        return window, {}
    start = published_at - timedelta(days=RANK_WINDOW_DAYS)
    current = UUID(generation_id)
    releases = _captured_and_uncaptured_releases()
    earlier = db.execute(
        select(
            releases.c.generation_id,
            releases.c.published_at,
            Generation.generation_id.is_not(None),
        )
        .select_from(releases)
        .outerjoin(Generation, Generation.generation_id == releases.c.generation_id)
        .where(
            releases.c.published_at > start,
            releases.c.published_at <= published_at,
            releases.c.generation_id != current,
        )
        .order_by(releases.c.published_at.desc(), releases.c.generation_id.desc())
    ).all()
    rank_columns = [Observation.rankings[(view, "rank")].as_integer() for view in RANKING_VIEWS]
    ranked_rows = db.execute(
        select(Observation.generation_id, Observation.economic_theme_id, *rank_columns)
        .join(Generation, Generation.generation_id == Observation.generation_id)
        .where(
            Generation.published_at > start,
            Generation.published_at <= published_at,
            Generation.generation_id != current,
            or_(*(column.is_not(None) for column in rank_columns)),
        )
    ).all()

    cutoff = published_at - timedelta(days=RANK_BASELINE_DAYS)
    baseline = next(
        ((release, at) for release, at, captured in earlier if captured and as_aware_utc(at) <= cutoff),
        None,
    )
    gap_after = as_aware_utc(baseline[1]) if baseline else cutoff
    has_gap = any(not captured and as_aware_utc(at) > gap_after for _, at, captured in earlier)

    ranked: dict[UUID, set] = defaultdict(set)
    previous: dict[str, dict[str, int]] = defaultdict(dict)
    for release, theme_id, *values in ranked_rows:
        live = canonical.get(str(theme_id), str(theme_id))
        for view, rank in zip(RANKING_VIEWS, values):
            if rank is None:
                continue
            ranked[release].add((live, view, rank))
            if baseline and release == baseline[0]:
                previous[live][view] = min(rank, previous[live].get(view, rank))
    now_ranked = {
        (theme_id, view, rank)
        for theme_id, views in ranks.items()
        for view, rank in views.items()
        if rank is not None
    }
    count, since = 1, None
    for release, at, captured in earlier:
        if not captured or ranked.get(release, set()) != now_ranked:
            break
        count, since = count + 1, at

    window = {
        "baseline_generation_id": str(baseline[0]) if baseline else None,
        "baseline_published_at": _iso(baseline[1]) if baseline else None,
        "publications_count": count,
        "unchanged_since": _iso(since),
        "has_gap": has_gap,
        "reason": "history_gap" if has_gap else None if baseline else "baseline_unavailable",
    }
    if has_gap or baseline is None:
        return window, {}
    return window, {
        theme_id: {
            view: _rank_move(previous[theme_id].get(view), rank, window["baseline_published_at"])
            for view, rank in views.items()
        }
        for theme_id, views in ranks.items()
    }


def first_seen_at(
    db: Session,
    *,
    published_at: datetime | None,
    canonical: dict[str, str],
    theme_ids: Iterable[str] | None = None,
) -> dict[str, str]:
    """Earliest captured release, by then, holding each live theme or one merged into it."""

    if published_at is None:
        return {}
    query = (
        select(Observation.economic_theme_id, func.min(Generation.published_at))
        .join(Generation, Generation.generation_id == Observation.generation_id)
        .where(Generation.published_at <= published_at)
        .group_by(Observation.economic_theme_id)
    )
    if theme_ids is not None:
        query = query.where(Observation.economic_theme_id.in_([UUID(value) for value in theme_ids]))
    first: dict[str, datetime] = {}
    for theme_id, at in db.execute(query):
        live = canonical.get(str(theme_id), str(theme_id))
        at = as_aware_utc(at)
        if live not in first or at < first[live]:
            first[live] = at
    return {theme_id: at.isoformat() for theme_id, at in first.items()}


def _rank_move(previous: int | None, current: int | None, previous_published_at: str) -> dict:
    return {
        "previous_rank": previous,
        "delta": None if previous is None or current is None else previous - current,
        "previous_published_at": previous_published_at,
    }


def _encode_cursor(
    published_at: datetime, generation_id: UUID, predecessor_id: UUID | None
) -> str:
    raw = f"{published_at.isoformat()} {generation_id} {predecessor_id or '-'}".encode()
    return base64.urlsafe_b64encode(raw).decode().rstrip("=")


def _decode_cursor(
    cursor: str, start: datetime, as_of: datetime
) -> tuple[tuple[datetime, UUID], UUID | None]:
    try:
        raw = base64.urlsafe_b64decode(cursor + "=" * (-len(cursor) % 4)).decode()
        published_at, generation_id, predecessor = raw.split(" ")
        after = (as_aware_utc(datetime.fromisoformat(published_at)), UUID(generation_id))
        predecessor_id = None if predecessor == "-" else UUID(predecessor)
    except (ValueError, OverflowError):
        raise ThemeHistoryInvalidCursor("invalid_cursor") from None
    if not start < after[0] <= as_of:
        raise ThemeHistoryInvalidCursor("invalid_cursor")
    return after, predecessor_id


def gap_manifest(db: Session, *, verify: bool = False) -> dict:
    """Every hole in captured history that the database can still prove.

    ``verify`` re-reads each uncaptured bundle to name why it is missing. A
    gap recorded before GC pruned its bundle keeps the reason found then.
    """

    with _one_snapshot(db) as snapshot:
        return _gap_manifest(snapshot, verify=verify)


def _gap_manifest(db: Session, *, verify: bool) -> dict:
    headers = db.execute(
        select(
            Generation.generation_id,
            Generation.parent_generation_id,
            Generation.published_at,
            Generation.metrics_formula_version,
        ).order_by(Generation.published_at, Generation.generation_id)
    ).all()
    missing = _uncaptured_releases()
    uncaptured = db.execute(
        select(missing).order_by(missing.c.published_at, missing.c.generation_id)
    ).all()
    known = {row.generation_id for row in headers} | {row.generation_id for row in uncaptured}
    return {
        "history_contract_version": HISTORY_CONTRACT_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "captured_generation_count": len(headers),
        "history_starts_at": _iso(headers[0].published_at) if headers else None,
        "uncaptured": [
            {
                "generation_id": str(row.generation_id),
                "published_at": _iso(row.published_at),
                "reason": row.reason
                or (_verify(db, row.generation_id) if verify else "capture_pending"),
            }
            for row in uncaptured
        ],
        "parent_gaps": [
            {
                "generation_id": str(row.generation_id),
                "published_at": _iso(row.published_at),
                "missing_parent_generation_id": str(row.parent_generation_id),
                "reason": "parent_generation_unavailable",
            }
            for row in headers
            if row.parent_generation_id is not None and row.parent_generation_id not in known
        ],
        "methodology_breaks": [
            {
                "generation_id": str(row.generation_id),
                "published_at": _iso(row.published_at),
                "from": before.metrics_formula_version,
                "to": row.metrics_formula_version,
            }
            for before, row in pairwise(headers)
            if before.metrics_formula_version != row.metrics_formula_version
        ],
    }


def _uncaptured_releases():
    captured = select(Generation.generation_id)
    published = ServingGenerationEvent.event_type == "published"
    event_pruned = Gap.generation_id.not_in(
        select(ServingGenerationEvent.serving_generation_id).where(published)
    )
    return union_all(
        select(
            ServingGenerationEvent.serving_generation_id.label("generation_id"),
            ServingGenerationEvent.created_at.label("published_at"),
            null().label("reason"),
        ).where(published, ServingGenerationEvent.serving_generation_id.not_in(captured)),
        select(Gap.generation_id, Gap.published_at, Gap.reason).where(
            Gap.generation_id.not_in(captured),
            event_pruned,
        ),
    ).subquery()


def _captured_and_uncaptured_releases():
    missing = _uncaptured_releases()
    return union_all(
        select(Generation.generation_id, Generation.published_at),
        select(missing.c.generation_id, missing.c.published_at),
    ).subquery()


def _uncaptured_published():
    return (
        select(ServingGenerationEvent.serving_generation_id)
        .where(
            ServingGenerationEvent.event_type == "published",
            ServingGenerationEvent.serving_generation_id.not_in(
                select(Generation.generation_id)
            ),
        )
        .order_by(ServingGenerationEvent.created_at, ServingGenerationEvent.serving_generation_id)
    )


def _observations(list_view: dict, generation_id: UUID, research) -> list[Observation]:
    raw = {theme["economic_theme_id"]: theme for theme in research.catalog["themes"]}
    observations = []
    for summary in list_view["themes"]:
        theme = raw[summary["economic_theme_id"]]
        members, unresolved = _members(theme.get("constituents"))
        observations.append(
            Observation(
                generation_id=generation_id,
                economic_theme_id=UUID(summary["economic_theme_id"]),
                display_name=summary["display_name"],
                lifecycle=summary["lifecycle"],
                rankings=summary["rankings"],
                members=members,
                unresolved_exposure_count=unresolved,
                source_refs=_source_refs(theme),
                # As the research view shows them: merged endpoints followed,
                # so a merge target keeps the rows its merged themes held.
                relationships=sorted(
                    research.relationships[summary["economic_theme_id"]],
                    key=lambda row: (str(row["relationship_id"]), row["role"]),
                ),
            )
        )
    return observations


def _members(constituents) -> tuple[list[dict], int]:
    """One row per security with every exposure kind it holds."""

    by_security: dict = {}
    unresolved = 0
    for row in constituents or []:
        security_id = row.get("security_id")
        if security_id is None:
            unresolved += 1
            continue
        member = by_security.setdefault(
            security_id,
            {
                "security_id": security_id,
                "canonical_symbol": row.get("canonical_symbol"),
                "market": row.get("market"),
                "exposure_kinds": set(),
            },
        )
        if row.get("exposure_kind") is not None:
            member["exposure_kinds"].add(row["exposure_kind"])
    members = sorted(by_security.values(), key=lambda member: str(member["security_id"]))
    for member in members:
        member["exposure_kinds"] = sorted(member["exposure_kinds"])
    return members, unresolved


def _source_refs(theme: dict) -> dict:
    families = {
        (row.get("payload") or {}).get("source_family_id")
        for row in theme.get("constituents") or []
    }
    for metric in (theme.get("metrics") or {}).values():
        families.update((metric.get("components") or {}).get("direct_source_family_ids") or [])
    return {
        "source_family_ids": sorted(map(str, families - {None})),
        "development_observation_ids": sorted(
            (row.get("observation_id") for row in theme.get("developments") or []),
            key=str,
        ),
        "signal_ids": sorted(str(row.get("signal_id")) for row in theme.get("signals") or []),
    }


def _lineage(ordered_redirect_lists: Iterable[list[dict]], theme_id: str) -> tuple[str, set[str]]:
    """The canonical ID at the window's end and every ID merged into it.

    Only redirects published by then count, so a later merge never rewrites
    an earlier read.
    """

    target_of: dict[str, str] = {}
    for redirects in ordered_redirect_lists:
        for row in redirects:
            target_of[row["source_theme_id"]] = row["target_theme_id"]

    def follow(value: str) -> str:
        seen = set()
        while value in target_of and value not in seen:
            seen.add(value)
            value = target_of[value]
        return value

    canonical = follow(theme_id)
    return canonical, {canonical} | {source for source in target_of if follow(source) == canonical}


def _observation_view(row: Observation) -> dict:
    return {
        "economic_theme_id": str(row.economic_theme_id),
        "display_name": row.display_name,
        "lifecycle": row.lifecycle,
        "rankings": row.rankings,
        "member_count": len(row.members),
        "members": row.members,
        "unresolved_exposure_count": row.unresolved_exposure_count,
        "source_refs": row.source_refs,
        "relationships": row.relationships,
    }


def _gap(start: datetime, end: datetime, reason: str, generation_id=None) -> dict:
    return {
        "start": start.isoformat(),
        "end": end.isoformat(),
        "reason": reason,
        "generation_id": str(generation_id) if generation_id else None,
    }


def _verify(db: Session, generation_id: UUID) -> str:
    try:
        EconomicThemeReader(db).read_catalog(generation_id)
    except EconomicThemeReadError as exc:
        return str(exc)
    return "capture_pending"


def _parse(value) -> datetime | None:
    return as_aware_utc(datetime.fromisoformat(value)) if value else None


def _iso(value) -> str | None:
    return as_aware_utc(value).isoformat() if value else None

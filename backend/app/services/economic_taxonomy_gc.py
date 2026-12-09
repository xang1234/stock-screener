"""Prune economic taxonomy artifacts that no kept serving generation reaches."""

from __future__ import annotations

from dataclasses import dataclass

from sqlalchemy import delete, func, select, text, union, update
from sqlalchemy.orm import Session

from app.infra.db.models.social_analysis import EconomicSocialAssociationRevision
from app.models.economic_taxonomy_runtime import (
    GenerationInputManifest,
    InterpretationSelection,
    InterpretationSet,
    MetricsRevision,
    ProjectionCheckpoint,
    ReaderSnapshotBundle,
    ReaderSnapshotEntry,
    ReaderSnapshotPointer,
    ServingGeneration,
    ServingGenerationEvent,
    TaxonomyAuthority,
    TaxonomyProjectionDeliveryAttempt,
    TaxonomyProjectionDeliveryEvent,
    TaxonomyProjectionEvent,
    ThemeMetric,
)


@dataclass(frozen=True)
class EconomicGcReport:
    dry_run: bool
    deleted: dict[str, int]
    detached_parent_links: int


def prune_economic_storage(
    session: Session,
    *,
    keep_published_generations: int = 5,
    include_superseded: bool = True,
    dry_run: bool = True,
) -> EconomicGcReport:
    """Delete, or only count when ``dry_run``, unreachable economic artifacts.

    Generations are pruned only when retired (abandoned or superseded) and
    outside the protected set. A kept generation whose parent is pruned has
    its parent link set to NULL. Interpretation sets and manifests are pruned
    whenever nothing kept references them. Parent ids are fixed before the
    first delete, so a writer that references one mid-run fails the
    transaction on its foreign key instead of losing child rows. The caller
    commits or rolls back.
    """

    if keep_published_generations < 0:
        raise ValueError("keep_published_generations must be >= 0")

    generations = {
        row.id: row
        for row in session.execute(
            select(
                ServingGeneration.id,
                ServingGeneration.expected_parent_generation_id,
                ServingGeneration.interpretation_set_id,
                ServingGeneration.metrics_revision_id,
                ServingGeneration.generation_input_manifest_id,
                ServingGeneration.reader_snapshot_bundle_id,
            )
        )
    }
    doomed_generations = (
        _unprotected_generations(session, generations, keep_published_generations)
        if include_superseded
        else set()
    )
    kept = [row for gid, row in generations.items() if gid not in doomed_generations]
    doomed = [generations[gid] for gid in doomed_generations]
    detached = [
        row.id for row in kept if row.expected_parent_generation_id in doomed_generations
    ]

    pointer_bundles = set(
        session.scalars(select(ReaderSnapshotPointer.reader_snapshot_bundle_id))
    )
    doomed_bundles = (
        {row.reader_snapshot_bundle_id for row in doomed}
        - {row.reader_snapshot_bundle_id for row in kept}
        - pointer_bundles
    )
    doomed_metrics = {row.metrics_revision_id for row in doomed} - {
        row.metrics_revision_id for row in kept
    }

    metrics = session.execute(
        select(
            MetricsRevision.id,
            MetricsRevision.interpretation_set_id,
            MetricsRevision.generation_input_manifest_id,
        )
    ).all()
    kept_metrics = [row for row in metrics if row.id not in doomed_metrics]
    sets = dict(
        session.execute(
            select(InterpretationSet.id, InterpretationSet.generation_input_manifest_id)
        ).all()
    )
    doomed_sets = (
        sets.keys()
        - {row.interpretation_set_id for row in kept}
        - {row.interpretation_set_id for row in kept_metrics}
    )
    bundles = dict(
        session.execute(
            select(
                ReaderSnapshotBundle.id, ReaderSnapshotBundle.generation_input_manifest_id
            )
        ).all()
    )
    doomed_manifests = (
        set(session.scalars(select(GenerationInputManifest.id)))
        - {row.generation_input_manifest_id for row in kept}
        - {row.generation_input_manifest_id for row in kept_metrics}
        - {manifest for set_id, manifest in sets.items() if set_id not in doomed_sets}
        - {
            manifest
            for bundle_id, manifest in bundles.items()
            if bundle_id not in doomed_bundles
        }
    )

    doomed_projection_events = select(TaxonomyProjectionEvent.id).where(
        TaxonomyProjectionEvent.serving_generation_id.in_(doomed_generations)
    )
    doomed_attempts = select(TaxonomyProjectionDeliveryAttempt.id).where(
        TaxonomyProjectionDeliveryAttempt.projection_event_id.in_(
            doomed_projection_events
        )
    )
    steps = (
        (
            TaxonomyProjectionDeliveryEvent,
            TaxonomyProjectionDeliveryEvent.delivery_attempt_id.in_(doomed_attempts),
        ),
        (
            TaxonomyProjectionDeliveryAttempt,
            TaxonomyProjectionDeliveryAttempt.projection_event_id.in_(
                doomed_projection_events
            ),
        ),
        (
            TaxonomyProjectionEvent,
            TaxonomyProjectionEvent.serving_generation_id.in_(doomed_generations),
        ),
        (
            ServingGenerationEvent,
            ServingGenerationEvent.serving_generation_id.in_(doomed_generations),
        ),
        # One statement: doomed generations may parent each other, and the
        # foreign key is checked once the statement ends.
        (ServingGeneration, ServingGeneration.id.in_(doomed_generations)),
        (
            ReaderSnapshotEntry,
            ReaderSnapshotEntry.reader_snapshot_bundle_id.in_(doomed_bundles),
        ),
        (ReaderSnapshotBundle, ReaderSnapshotBundle.id.in_(doomed_bundles)),
        (ThemeMetric, ThemeMetric.metrics_revision_id.in_(doomed_metrics)),
        (MetricsRevision, MetricsRevision.id.in_(doomed_metrics)),
        (
            InterpretationSelection,
            InterpretationSelection.interpretation_set_id.in_(doomed_sets),
        ),
        (InterpretationSet, InterpretationSet.id.in_(doomed_sets)),
        (GenerationInputManifest, GenerationInputManifest.id.in_(doomed_manifests)),
    )

    if not dry_run and session.get_bind().dialect.name == "postgresql":
        session.execute(text("SET LOCAL stockscanner.economic_gc = 'on'"))
    if not dry_run and detached:
        session.execute(
            update(ServingGeneration)
            .where(ServingGeneration.id.in_(detached))
            .values(expected_parent_generation_id=None)
            .execution_options(synchronize_session=False)
        )
    # ponytail: every delete shares one transaction; commit per batch of
    # interpretation sets if WAL growth or lock time hurts on large runs.
    deleted = {}
    for model, criteria in steps:
        if dry_run:
            count = session.scalar(
                select(func.count()).select_from(model).where(criteria)
            )
        else:
            count = session.execute(
                delete(model)
                .where(criteria)
                .execution_options(synchronize_session=False)
            ).rowcount
        deleted[model.__tablename__] = int(count)
    return EconomicGcReport(
        dry_run=dry_run, deleted=deleted, detached_parent_links=len(detached)
    )


def _unprotected_generations(
    session: Session, generations: dict, keep_published: int
) -> set:
    retired = set(
        session.scalars(
            select(ServingGenerationEvent.serving_generation_id).where(
                ServingGenerationEvent.event_type.in_(("abandoned", "superseded"))
            )
        )
    )
    newest_published = session.scalars(
        select(ServingGenerationEvent.serving_generation_id)
        .where(ServingGenerationEvent.event_type == "published")
        .group_by(ServingGenerationEvent.serving_generation_id)
        .order_by(func.max(ServingGenerationEvent.created_at).desc())
        .limit(keep_published)
    )
    referenced_projection_events = union(
        select(ProjectionCheckpoint.projection_event_id),
        select(EconomicSocialAssociationRevision.projection_event_id),
    )
    projected = session.scalars(
        select(TaxonomyProjectionEvent.serving_generation_id).where(
            TaxonomyProjectionEvent.id.in_(referenced_projection_events)
        )
    )
    # live_ancestor_generation_id walks from a shadow generation to its parent.
    shadow = set(
        session.scalars(
            select(ServingGenerationEvent.serving_generation_id).where(
                ServingGenerationEvent.event_type == "prepared",
                ServingGenerationEvent.details["target_mode"].as_string() == "shadow",
            )
        )
    )
    unretired = generations.keys() - retired
    pending = [
        *unretired,
        *(generations[gid].expected_parent_generation_id for gid in unretired),
        *newest_published,
        *projected,
        *session.scalars(select(ReaderSnapshotPointer.serving_generation_id)),
        *session.scalars(select(TaxonomyAuthority.serving_generation_id)),
    ]
    protected = set()
    while pending:
        generation_id = pending.pop()
        if generation_id in generations and generation_id not in protected:
            protected.add(generation_id)
            if generation_id in shadow:
                pending.append(generations[generation_id].expected_parent_generation_id)
    return generations.keys() - protected

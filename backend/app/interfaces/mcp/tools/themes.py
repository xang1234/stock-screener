"""Theme reads, routed by Theme authority.

Every legacy Theme model the MCP tools read is read here, behind
``EconomicThemeReader.source_name``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from sqlalchemy import desc, func
from sqlalchemy.orm import Session

from app.models.theme import ThemeAlert, ThemeCluster, ThemeConstituent, ThemeMetrics
from app.services.economic_theme_read_service import EconomicThemeReader, distinct_constituents

from ..models import ThemeStateArgs, ToolEnvelope
from .envelope import citation, envelope, fact
from .lookup import escape_like_pattern


if TYPE_CHECKING:
    from ..market_copilot import MarketCopilotService


def theme_state(copilot: MarketCopilotService, args: ThemeStateArgs) -> ToolEnvelope:
    with copilot._session_scope() as db:
        economic = EconomicThemeReader(db)
        if economic.source_name == "economic":
            return _economic_theme_state(copilot, economic, args)
        if args.theme_name:
            theme = _resolve_theme(db, args.theme_name)
            if theme is None:
                return envelope(
                    f"No active theme matched {args.theme_name!r}.",
                    facts=[],
                    citations=[],
                    next_actions=["Use a broader theme name or omit theme_name to inspect the ranked theme snapshot."],
                    freshness=copilot._freshness(),
                    themes=[],
                )

            metrics = (
                db.query(ThemeMetrics)
                .filter(ThemeMetrics.theme_cluster_id == theme.id)
                .order_by(ThemeMetrics.date.desc())
                .first()
            )
            constituents = (
                db.query(ThemeConstituent)
                .filter(ThemeConstituent.theme_cluster_id == theme.id, ThemeConstituent.is_active == True)
                .order_by(desc(ThemeConstituent.confidence), desc(ThemeConstituent.mention_count))
                .limit(args.limit)
                .all()
            )
            alerts = (
                db.query(ThemeAlert)
                .filter(ThemeAlert.theme_cluster_id == theme.id, ThemeAlert.is_dismissed == False)
                .order_by(ThemeAlert.triggered_at.desc())
                .limit(args.limit)
                .all()
            )

            theme_payload = _theme_record(theme, metrics)
            return envelope(
                f"Theme {theme.display_name} has {len(constituents)} active constituents and {len(alerts)} active alerts.",
                facts=[
                    fact("theme_cluster_id", theme.id, "theme_clusters"),
                    fact("active_constituents", len(constituents), "theme_constituents"),
                    fact("active_alerts", len(alerts), "theme_alerts"),
                ],
                citations=[
                    citation("theme_cluster", theme.display_name, f"theme_clusters:{theme.id}", theme.last_seen_at.date() if theme.last_seen_at else None),
                ],
                next_actions=[] if alerts else ["Review the theme's latest metrics and constituent quality for new alert opportunities."],
                freshness=copilot._freshness(
                    as_of_date=metrics.date if metrics is not None else None,
                    theme_metrics=metrics.date.isoformat() if metrics is not None else None,
                    theme_alerts=alerts[0].triggered_at.isoformat() if alerts else None,
                ),
                theme=theme_payload,
                constituents=[_theme_constituent_record(row) for row in constituents],
                alerts=[_alert_record(row) for row in alerts],
            )

        latest_metrics_date = db.query(func.max(ThemeMetrics.date)).scalar()
        ranked_themes = []
        if latest_metrics_date is not None:
            ranked_rows = (
                db.query(ThemeCluster, ThemeMetrics)
                .join(ThemeMetrics, ThemeMetrics.theme_cluster_id == ThemeCluster.id)
                .filter(ThemeMetrics.date == latest_metrics_date, ThemeCluster.is_active == True)
                .order_by(ThemeMetrics.rank.asc().nullslast(), desc(ThemeMetrics.momentum_score))
                .limit(args.limit)
                .all()
            )
            ranked_themes = [_theme_record(theme, metrics) for theme, metrics in ranked_rows]

        alerts = recent_alerts(db, limit=min(args.limit, 10))

    return envelope(
        f"Theme snapshot includes {len(ranked_themes)} ranked themes and {len(alerts)} unread alerts.",
        facts=[
            fact("ranked_themes", len(ranked_themes), "theme_metrics", latest_metrics_date),
            fact("unread_alerts", len(alerts), "theme_alerts", latest_metrics_date),
        ],
        citations=[],
        next_actions=[] if ranked_themes else ["Run the theme pipeline to populate current theme metrics."],
        freshness=copilot._freshness(
            as_of_date=latest_metrics_date,
            theme_metrics=latest_metrics_date.isoformat() if latest_metrics_date is not None else None,
            theme_alerts=alerts[0]["triggered_at"] if alerts else None,
        ),
        themes=ranked_themes,
        alerts=alerts,
    )


def _economic_theme_state(
    copilot: MarketCopilotService, reader: EconomicThemeReader, args: ThemeStateArgs
) -> ToolEnvelope:
    catalog = reader.read_current_catalog()
    if args.theme_name:
        theme = reader.find_theme(args.theme_name)
        if theme is None:
            return envelope(
                f"No published Economic Theme matched {args.theme_name!r}.",
                facts=[],
                citations=[],
                next_actions=[
                    "Use a broader theme name or omit theme_name to inspect the published generation."
                ],
                freshness=copilot._freshness(),
                themes=[],
            )
        theme_id = str(theme["economic_theme_id"])
        listed = distinct_constituents(theme, "exposure_kind")
        stocks = len({row.get("security_id") for row in listed})
        constituents = listed[: args.limit]
        return envelope(
            f"Economic Theme {theme['display_name']} has {stocks} published constituents.",
            facts=[
                fact("economic_theme_id", theme_id, "economic_themes"),
                fact(
                    "published_constituents",
                    stocks,
                    "reader_snapshot_bundles",
                ),
            ],
            citations=[
                citation(
                    "economic_theme",
                    theme["display_name"],
                    f"economic_themes:{theme_id}",
                )
            ],
            next_actions=[],
            freshness=copilot._freshness(
                theme_generation=catalog["generation_id"],
                theme_published_at=catalog["generation"].get("published_at"),
            ),
            theme=theme,
            constituents=constituents,
            alerts=[],
            unavailable={"theme_alerts": "not_defined_for_economic_taxonomy"},
        )

    ranked_themes = reader.ranked_themes(limit=args.limit)
    return envelope(
        f"Published Economic Theme generation includes {len(ranked_themes)} ranked themes; legacy alerts are unavailable.",
        facts=[
            fact(
                "ranked_themes", len(ranked_themes), "reader_snapshot_bundles"
            ),
            fact(
                "generation_id", catalog["generation_id"], "serving_generations"
            ),
        ],
        citations=[],
        next_actions=(
            []
            if ranked_themes
            else ["Publish an Economic Theme generation with calculated metrics."]
        ),
        freshness=copilot._freshness(
            theme_generation=catalog["generation_id"],
            theme_published_at=catalog["generation"].get("published_at"),
        ),
        themes=ranked_themes,
        alerts=[],
        unavailable={"theme_alerts": "not_defined_for_economic_taxonomy"},
    )


def recent_alerts(db: Session, limit: int) -> list[dict[str, Any]] | None:
    """Unread legacy alerts, or None under economic authority, where they are unavailable."""
    if EconomicThemeReader(db).source_name == "economic":
        return None  # legacy-only, as /themes/alerts in economic mode (#475)
    rows = (
        db.query(ThemeAlert)
        .filter(ThemeAlert.is_dismissed == False, ThemeAlert.is_read == False)
        .order_by(ThemeAlert.triggered_at.desc())
        .limit(limit)
        .all()
    )
    return [_alert_record(row) for row in rows]


def symbol_themes(db: Session, symbol: str, run: Any) -> tuple[list[dict[str, Any]], bool]:
    """The symbol's active themes and whether metrics are present.

    Under economic authority the boolean reflects whether any theme in the
    current generation has a ``momentum_score`` (not tied to ``run.as_of_date``);
    under legacy authority it reflects metrics for ``run.as_of_date``.
    """
    economic = EconomicThemeReader(db)
    if economic.source_name == "economic":
        themes = economic.theme_summaries_for_symbol(symbol)
        return themes, any(row.get("momentum_score") is not None for row in themes)
    constituent_base_query = (
        db.query(ThemeConstituent, ThemeCluster)
        .join(
            ThemeCluster,
            ThemeCluster.id == ThemeConstituent.theme_cluster_id,
        )
        .filter(
            ThemeConstituent.symbol == symbol,
            ThemeConstituent.is_active.is_(True),
            ThemeCluster.is_active.is_(True),
        )
        .order_by(ThemeCluster.display_name.asc())
    )
    if run is not None:
        constituent_rows = (
            constituent_base_query.add_entity(ThemeMetrics)
            .outerjoin(
                ThemeMetrics,
                (ThemeMetrics.theme_cluster_id == ThemeCluster.id)
                & (ThemeMetrics.date == run.as_of_date),
            )
            .all()
        )
    else:
        constituent_rows = [
            (constituent, cluster, None)
            for constituent, cluster in constituent_base_query.all()
        ]
    themes = [
        {
            "display_name": cluster.display_name,
            "canonical_key": cluster.canonical_key,
            "category": cluster.category,
            "lifecycle_state": cluster.lifecycle_state,
            "confidence": constituent.confidence,
            "mention_count": constituent.mention_count,
            "momentum_score": getattr(metrics, "momentum_score", None),
            "status": getattr(metrics, "status", None),
        }
        for constituent, cluster, metrics in constituent_rows
    ]
    return themes, any(metrics is not None for _, _, metrics in constituent_rows)


def _resolve_theme(db: Session, theme_name: str) -> ThemeCluster | None:
    exact = (
        db.query(ThemeCluster)
        .filter(ThemeCluster.is_active == True, func.lower(ThemeCluster.display_name) == theme_name.lower())
        .first()
    )
    if exact is not None:
        return exact
    escaped = escape_like_pattern(theme_name)
    return (
        db.query(ThemeCluster)
        .filter(ThemeCluster.is_active == True, ThemeCluster.display_name.ilike(f"%{escaped}%", escape="\\"))
        .order_by(ThemeCluster.last_seen_at.desc().nullslast(), ThemeCluster.id.desc())
        .first()
    )


def _theme_record(theme: ThemeCluster, metrics: ThemeMetrics | None) -> dict[str, Any]:
    return {
        "id": theme.id,
        "display_name": theme.display_name,
        "canonical_key": theme.canonical_key,
        "category": theme.category,
        "lifecycle_state": theme.lifecycle_state,
        "is_emerging": theme.is_emerging,
        "is_validated": theme.is_validated,
        "last_seen_at": theme.last_seen_at.isoformat() if theme.last_seen_at else None,
        "metrics": None if metrics is None else {
            "date": metrics.date.isoformat(),
            "rank": metrics.rank,
            "momentum_score": metrics.momentum_score,
            "mentions_7d": metrics.mentions_7d,
            "basket_rs_vs_spy": metrics.basket_rs_vs_spy,
            "avg_rs_rating": metrics.avg_rs_rating,
            "status": metrics.status,
        },
    }


def _theme_constituent_record(row: ThemeConstituent) -> dict[str, Any]:
    return {
        "symbol": row.symbol,
        "confidence": row.confidence,
        "mention_count": row.mention_count,
        "source": row.source,
        "is_active": row.is_active,
    }


def _alert_record(row: ThemeAlert) -> dict[str, Any]:
    return {
        "id": row.id,
        "theme_cluster_id": row.theme_cluster_id,
        "alert_type": row.alert_type,
        "title": row.title,
        "description": row.description,
        "severity": row.severity,
        "related_tickers": row.related_tickers or [],
        "metrics": row.metrics or {},
        "triggered_at": row.triggered_at.isoformat() if row.triggered_at else None,
        "is_read": row.is_read,
    }

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import date
from typing import Any, Mapping

from app.domain.markets import get_market_catalog
from app.infra.db.models.feature_store import FeatureRun, StockFeatureDaily
from app.models.industry import IBDIndustryGroup
from app.services.feature_run_rs_identity import (
    FeatureRunRsIdentityError,
    resolve_feature_run_rs_identity,
)
from app.services.group_rank_snapshot_reader import (
    GroupRankSnapshotReader,
    GroupSnapshotIntegrityError,
    GroupSnapshotUnavailable,
)

logger = logging.getLogger(__name__)


@dataclass
class FeatureRunGroupMetadata:
    """The group fields one feature run's rows carry for a ranking date.

    ``apply`` counts every row it sees, so ``stats`` reports the rows passed
    through it.
    """

    feature_run_id: int
    market: str
    ranking_date: date
    rs_formula_version: str
    group_rankings_supported: bool
    ranks_by_group: Mapping[str, int]
    classifier_groups: Mapping[str, str]
    taxonomy_service: Any
    total_rows: int = 0
    updated_rows: int = 0
    missing_industry_rows: int = 0
    missing_rank_rows: int = 0

    def apply(
        self,
        symbol: str,
        details: Mapping[str, Any] | None,
    ) -> dict[str, Any] | None:
        """``details`` with the group fields set, or None when they already are."""
        # US rows read only the stored classifier; other markets prefer their taxonomy.
        entry = (
            None
            if self.market == "US"
            else self.taxonomy_service.get(symbol, market=self.market)
        )
        industry_group = (
            entry.industry_group if entry else None
        ) or self.classifier_groups.get(symbol)
        group_rank = self.ranks_by_group.get(industry_group) if industry_group else None
        fields: dict[str, Any] = {
            "ibd_industry_group": industry_group,
            "ibd_group_rank": group_rank,
            "ibd_group_rank_date": (
                self.ranking_date.isoformat() if group_rank is not None else None
            ),
            "market_themes": entry.themes_list() if entry else [],
        }
        if entry and entry.sector:
            fields["gics_sector"] = entry.sector
        if entry and entry.industry:
            fields["gics_industry"] = entry.industry

        self.total_rows += 1
        if industry_group is None:
            self.missing_industry_rows += 1
        elif self.group_rankings_supported and group_rank is None:
            self.missing_rank_rows += 1

        current = dict(details or {})
        if all(
            (
                list(current.get(key) or [])
                if key == "market_themes"
                else current.get(key)
            )
            == value
            for key, value in fields.items()
        ):
            return None
        self.updated_rows += 1
        return {**current, **fields}

    def stats(self) -> dict[str, int | str]:
        result: dict[str, int | str] = {
            "run_id": self.feature_run_id,
            "ranking_date": self.ranking_date.isoformat(),
            "total_rows": self.total_rows,
            "updated_rows": self.updated_rows,
            "missing_industry_rows": self.missing_industry_rows,
            "missing_rank_rows": self.missing_rank_rows,
            "rs_formula_version": self.rs_formula_version,
        }
        if not self.group_rankings_supported:
            result["status"] = "skipped"
            result["reason"] = "group_rankings_not_supported"
        return result


class FeatureRunGroupEnrichmentService:
    def __init__(
        self,
        *,
        session_factory,
        taxonomy_service,
        snapshot_reader: GroupRankSnapshotReader,
        batch_size: int,
    ) -> None:
        self._session_factory = session_factory
        self._taxonomy_service = taxonomy_service
        self._snapshot_reader = snapshot_reader
        self._batch_size = max(1, int(batch_size))

    def load_for_snapshot(
        self,
        *,
        feature_run_id: int,
        ranking_date: date,
    ) -> FeatureRunGroupMetadata | None:
        """The group fields for a run's rows before they are written.

        None while the run's group ranks cannot be read yet; ``enrich`` writes
        the fields once they can.
        """
        db = self._session_factory()
        try:
            return self._load(db, feature_run_id=feature_run_id, ranking_date=ranking_date)
        except (
            FeatureRunRsIdentityError,
            GroupSnapshotUnavailable,
            GroupSnapshotIntegrityError,
        ) as exc:
            logger.warning(
                "Feature run %d: group metadata left to post-publish enrichment: %s",
                feature_run_id,
                exc,
            )
            return None
        finally:
            db.close()

    def enrich(
        self,
        *,
        feature_run_id: int,
        ranking_date: date,
    ) -> dict[str, int | str]:
        db = self._session_factory()
        try:
            metadata = self._load(
                db,
                feature_run_id=feature_run_id,
                ranking_date=ranking_date,
            )
            for batch in self._iter_feature_rows(db, feature_run_id):
                batch_updated = False
                for row in batch:
                    details = metadata.apply(row.symbol, row.details_json)
                    if details is not None:
                        row.details_json = details
                        batch_updated = True
                if batch_updated:
                    db.flush()
                db.expunge_all()

            db.commit()
            return metadata.stats()
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()

    def _load(
        self,
        db,
        *,
        feature_run_id: int,
        ranking_date: date,
    ) -> FeatureRunGroupMetadata:
        feature_run = (
            db.query(FeatureRun).filter(FeatureRun.id == feature_run_id).first()
        )
        resolution = resolve_feature_run_rs_identity(
            feature_run,
            ranking_date=ranking_date,
        )
        identity = resolution.identity
        group_rankings_supported = (
            get_market_catalog().get(identity.market).capabilities.group_rankings
        )
        ranks_by_group: dict[str, int] = {}
        if group_rankings_supported:
            snapshot_rows = self._snapshot_reader.load_publication(
                db,
                publication=resolution.publication,
                include_top_symbol_names=False,
            )
            if not snapshot_rows:
                raise GroupSnapshotUnavailable(identity)
            ranks_by_group = {
                str(row["industry_group"]): int(row["rank"]) for row in snapshot_rows
            }
        return FeatureRunGroupMetadata(
            feature_run_id=feature_run_id,
            market=identity.market,
            ranking_date=ranking_date,
            rs_formula_version=identity.formula_version,
            group_rankings_supported=group_rankings_supported,
            ranks_by_group=ranks_by_group,
            classifier_groups=dict(
                db.query(IBDIndustryGroup.symbol, IBDIndustryGroup.industry_group)
                .filter(IBDIndustryGroup.market == identity.market)
                .all()
            ),
            taxonomy_service=self._taxonomy_service,
        )

    def _iter_feature_rows(self, db, feature_run_id: int):
        last_symbol: str | None = None
        while True:
            query = db.query(StockFeatureDaily).filter(
                StockFeatureDaily.run_id == feature_run_id
            )
            if last_symbol is not None:
                query = query.filter(StockFeatureDaily.symbol > last_symbol)
            batch = (
                query.order_by(StockFeatureDaily.symbol)
                .limit(self._batch_size)
                .all()
            )
            if not batch:
                break
            last_symbol = str(batch[-1].symbol)
            yield batch

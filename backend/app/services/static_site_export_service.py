"""Static site export service for the daily GitHub Pages build."""

from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

from sqlalchemy.orm import Session, sessionmaker

from app.domain.common.query import SortOrder, SortSpec
from app.domain.feature_store.run_metadata import feature_run_market
from app.domain.markets.catalog import get_market_catalog
from app.domain.relative_strength import (
    BALANCED_RS_FORMULA_VERSION,
    GroupSnapshotIdentity,
)
from app.domain.scanning.default_filters import (
    DEFAULT_SCAN_FILTERS_BY_MARKET,
    DEFAULT_SCAN_FILTERS_FALLBACK,
)
from app.domain.scanning.filter_expression_model import FilterExpression
from app.domain.scanning.materialization import (
    config_has_opportunity_state_materialization,
)
from app.infra.db.models.feature_store import FeatureRun, FeatureRunPointer
from app.infra.db.repositories.feature_store_repo import SqlFeatureStoreRepository
from app.services.atomic_directory_publisher import AtomicDirectoryPublisher
from app.services.earnings_calendar_service import get_weekly_earnings_calendar
from app.services.feature_run_rs_identity import resolve_feature_run_rs_identity
from app.services.group_rank_snapshot_reader import GroupRankSnapshotReader
from app.services.key_market_history import build_key_market_entries
from app.services.market_exposure_service import build_exposure_payload
from app.services.snapshot_date_coherence import (
    SnapshotSectionDates,
    build_snapshot_freshness,
)
from app.services.market_calendar_service import MarketCalendarService
from app.services.static_artifact_combiner import (
    StaticArtifactCombiner,
    annotate_publication_lag,
)
from app.services.static_breadth_contributor_exporter import (
    StaticBreadthContributorExporter,
    StaticBreadthContributorUnavailable,
)
from app.services.static_breadth_section_builder import (
    StaticBreadthEngineInputFactory,
    StaticBreadthSectionBuilder,
)
from app.services.static_chart_bundle_exporter import (
    StaticChartBundleConfig,
    StaticChartBundleExporter,
)
from app.services.static_cot_section import StaticCotSection
from app.services.static_group_section_builder import StaticGroupSectionBuilder
from app.services.static_group_matrix import export_group_matrix
from app.services.static_home_dashboard_sections import build_dashboard_sections
from app.services.static_groups_rrg_export import (
    StaticGroupsRRGDatabasePayloadSource,
    StaticGroupsRRGPayloadSource,
    StaticGroupsRRGUnavailableError,
)
from app.services.static_market_artifact_contract import (
    STATIC_MARKET_METADATA_FILENAME,
    STATIC_SITE_SCHEMA_VERSION,
)
from app.services.static_options_section import StaticOptionsSection
from app.services.static_scan_bundle_exporter import (
    SCAN_BUNDLE_SCHEMA_VERSION as _SCAN_BUNDLE_SCHEMA_VERSION,
)
from app.services.static_scan_bundle_exporter import (
    SCAN_CHUNK_SIZE,
    StaticScanBundleExporter,
    StaticScanBundleRequest,
)
from app.services.static_site_errors import (
    NoPublishedStaticMarketArtifact,
    StaticSiteSectionUnavailableError,
)
from app.services.static_site_manifest import (
    build_static_site_manifest,
    coerce_datetime,
    static_market_metadata_path,
    write_static_market_metadata,
)
from app.services.static_social_isolation import (
    StaticSocialIsolationError,
    assert_live_only_static_isolation,
    write_isolated_json,
)
from app.services.ui_snapshot_service import UISnapshotService
from app.wiring.bootstrap import (
    get_benchmark_cache,
    get_fundamentals_cache,
    get_group_rank_service,
    get_price_cache,
)

logger = logging.getLogger(__name__)

_STATIC_EARNINGS_PER_DAY = 20
_STATIC_EARNINGS_ENTRY_FIELDS = {
    "symbol",
    "name",
    "market",
    "earnings_date",
    "market_cap",
    "market_cap_usd",
    "currency",
    "eps_next_q",
    "last_surprise_pct",
}
_STATIC_EARNINGS_FIELDS = {
    "week_start": True,
    "week_end": True,
    "total": True,
    "truncated": True,
    "days": {
        "__all__": {
            "date": True,
            "weekday": True,
            "count": True,
            "entries": {"__all__": _STATIC_EARNINGS_ENTRY_FIELDS},
        }
    },
}

SCAN_BUNDLE_SCHEMA_VERSION = _SCAN_BUNDLE_SCHEMA_VERSION
CHART_BUNDLE_SCHEMA_VERSION = "static-charts-v1"
STATIC_CHART_LIMIT = 200
STATIC_CHART_PERIOD = "6mo"
STATIC_CHART_PERIOD_DAYS = 180
STATIC_CHART_LOOKUP_BATCH_SIZE = 250
# Canonical per-market defaults live in the domain layer (shared with the
# Daily Snapshot service); these aliases preserve this module's public names.
STATIC_DEFAULT_SCAN_FILTERS_BY_MARKET = DEFAULT_SCAN_FILTERS_BY_MARKET
STATIC_DEFAULT_SCAN_FILTERS_FALLBACK = DEFAULT_SCAN_FILTERS_FALLBACK


STATIC_CHART_PRESET_TOP_N = 200
STATIC_CHART_TOP_N_GROUPS = 50
STATIC_BREADTH_HISTORY_LOOKBACK_DAYS = 90
STATIC_BREADTH_ATTRIBUTION_LOOKBACK_DAYS = 10
STATIC_BREADTH_ATTRIBUTION_MARKETS = ("US",)
STATIC_DEFAULT_MARKET = "US"
_MARKET_CATALOG = get_market_catalog()
STATIC_SUPPORTED_MARKETS = tuple(_MARKET_CATALOG.supported_market_codes())
STATIC_MARKET_DISPLAY = {
    market: _MARKET_CATALOG.get(market).label for market in STATIC_SUPPORTED_MARKETS
}
STATIC_GROUP_HISTORY_RUNS = 40


@dataclass(frozen=True)
class StaticSiteExportResult:
    """Summary of one static-site export run."""

    output_dir: Path
    generated_at: str
    as_of_date: str
    warnings: tuple[str, ...]
    manifest: dict[str, Any]


class StaticSiteExportService:
    """Generate a static JSON bundle for the read-only frontend."""

    def __init__(
        self,
        session_factory: sessionmaker,
        *,
        rrg_payload_source: StaticGroupsRRGPayloadSource | None = None,
        group_section_builder: StaticGroupSectionBuilder | None = None,
        price_cache=None,
        fundamentals_cache=None,
        benchmark_cache=None,
        chart_config: StaticChartBundleConfig | None = None,
        breadth_engine_input_factory: StaticBreadthEngineInputFactory | None = None,
        breadth_contributor_exporter: StaticBreadthContributorExporter | None = None,
        options_section: StaticOptionsSection | None = None,
        cot_section: StaticCotSection | None = None,
    ) -> None:
        self._session_factory = session_factory
        self._rrg_payload_source = (
            rrg_payload_source
            if rrg_payload_source is not None
            else StaticGroupsRRGDatabasePayloadSource(
                schema_version=STATIC_SITE_SCHEMA_VERSION,
            )
        )
        self._ui_snapshot_service = UISnapshotService(session_factory)
        self._price_cache = (
            price_cache if price_cache is not None else get_price_cache()
        )
        self._fundamentals_cache = (
            fundamentals_cache
            if fundamentals_cache is not None
            else get_fundamentals_cache()
        )
        self._benchmark_cache = (
            benchmark_cache if benchmark_cache is not None else get_benchmark_cache()
        )
        self._group_section_builder = (
            group_section_builder
            or StaticGroupSectionBuilder(
                snapshot_reader=GroupRankSnapshotReader(),
                rank_history_reader=get_group_rank_service(),
            )
        )
        self._chart_exporter = StaticChartBundleExporter(
            price_cache=self._price_cache,
            fundamentals_cache=self._fundamentals_cache,
            benchmark_cache=self._benchmark_cache,
            json_writer=self._write_json,
            scan_row_serializer=self._serialize_scan_row,
            config=chart_config,
        )
        self._scan_bundle_exporter = StaticScanBundleExporter(
            json_writer=self._write_json,
        )
        self._breadth_builder = StaticBreadthSectionBuilder(
            ui_snapshot_service=self._ui_snapshot_service,
            price_cache=self._price_cache,
            benchmark_cache=self._benchmark_cache,
            engine_input_factory=breadth_engine_input_factory,
        )
        self._breadth_contributor_exporter = (
            breadth_contributor_exporter
            or StaticBreadthContributorExporter(json_writer=self._write_json)
        )
        self._options_section = options_section or StaticOptionsSection(
            json_writer=self._write_json,
        )
        self._cot_section = cot_section or StaticCotSection()

    def export(
        self,
        output_dir: Path,
        *,
        clean: bool = True,
        markets: tuple[str, ...] | None = None,
        write_manifest: bool = True,
        feature_run_ids_by_market: Mapping[str, int] | None = None,
        options_fallback_dir: Path | None = None,
        cot_fallback_dir: Path | None = None,
    ) -> StaticSiteExportResult:
        output_dir = Path(output_dir)
        generated_at = (
            datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")
        )
        warnings: list[str] = []
        global_assets: dict[str, Any] = {}

        with self._session_factory() as db:
            selected_markets = tuple(
                str(market).strip().upper()
                for market in (markets or STATIC_SUPPORTED_MARKETS)
            )
            run_overrides = {
                str(market).strip().upper(): int(run_id)
                for market, run_id in (feature_run_ids_by_market or {}).items()
            }
            available_markets = [
                market
                for market in selected_markets
                if self._resolve_static_feature_run(
                    db,
                    market=market,
                    feature_run_id=run_overrides.get(market),
                )
                is not None
            ]
            if not available_markets:
                latest_run = self._get_latest_published_run(db)
                if latest_run is None:
                    raise NoPublishedStaticMarketArtifact(
                        "No published feature run is available for static-site export",
                        markets=selected_markets,
                    )
                raise NoPublishedStaticMarketArtifact(
                    "No market-scoped published feature runs are available for static-site export",
                    markets=selected_markets,
                )

            def populate(stage_dir: Path) -> dict[str, Any]:
                market_entries: dict[str, dict[str, Any]] = {}
                for market in available_markets:
                    warning_count_before = len(warnings)
                    market_entries[market] = self._export_market_bundle(
                        db=db,
                        output_dir=stage_dir,
                        market=market,
                        generated_at=generated_at,
                        warnings=warnings,
                        feature_run_id=run_overrides.get(market),
                    )
                    self._write_market_metadata(
                        output_dir=stage_dir,
                        generated_at=generated_at,
                        market=market,
                        entry=market_entries[market],
                        warnings=warnings[warning_count_before:],
                    )

                if "US" in market_entries:
                    options_result = self._options_section.compose_live(
                        db=db,
                        output_dir=stage_dir,
                        generated_at=generated_at,
                        equity_entry=market_entries["US"],
                        fallback_options_dir=options_fallback_dir,
                    )
                    warnings.extend(options_result.warnings)
                    if options_result.selected:
                        self._write_market_metadata(
                            output_dir=stage_dir,
                            generated_at=generated_at,
                            market="US",
                            entry=market_entries["US"],
                            warnings=warnings,
                        )

                cot_result = self._cot_section.compose_live(
                    db=db,
                    output_dir=stage_dir,
                    generated_at=generated_at,
                    fallback_cot_dir=cot_fallback_dir,
                    global_assets=global_assets,
                )
                warnings.extend(cot_result.warnings)

                manifest = self._build_manifest(
                    market_entries=market_entries,
                    generated_at=generated_at,
                    warnings=warnings,
                    global_assets=global_assets,
                )
                if write_manifest:
                    self._write_json(stage_dir / "manifest.json", manifest)
                return manifest

            manifest = AtomicDirectoryPublisher().publish(
                output_dir,
                populate,
                validate=self.assert_live_only_isolation,
                clean=clean,
            )

        return StaticSiteExportResult(
            output_dir=output_dir,
            generated_at=generated_at,
            as_of_date=manifest["as_of_date"],
            warnings=tuple(warnings),
            manifest=manifest,
        )

    @classmethod
    def combine_market_artifacts(
        cls,
        artifacts_dir: Path,
        output_dir: Path,
        *,
        fallback_artifacts_dir: Path | None = None,
        clean: bool = True,
        required_markets: Iterable[str] = (),
        optional_markets: Iterable[str] = (),
        options_artifacts_dir: Path | None = None,
        fallback_options_artifacts_dir: Path | None = None,
        cot_artifacts_dir: Path | None = None,
        fallback_cot_artifacts_dir: Path | None = None,
        calendar: Any | None = None,
    ) -> StaticSiteExportResult:
        combined = StaticArtifactCombiner(
            schema_version=STATIC_SITE_SCHEMA_VERSION,
            supported_markets=STATIC_SUPPORTED_MARKETS,
            default_market=STATIC_DEFAULT_MARKET,
            metadata_filename=STATIC_MARKET_METADATA_FILENAME,
        ).combine(
            artifacts_dir=Path(artifacts_dir),
            fallback_artifacts_dir=(
                Path(fallback_artifacts_dir)
                if fallback_artifacts_dir is not None
                else None
            ),
            output_dir=Path(output_dir),
            required_markets=required_markets,
            optional_markets=optional_markets,
            clean=clean,
        )
        manifest = combined.manifest
        annotate_publication_lag(
            manifest,
            calendar if calendar is not None else MarketCalendarService(),
        )
        warnings = list(combined.warnings)
        options_result = StaticOptionsSection(
            enabled=(
                options_artifacts_dir is not None
                or fallback_options_artifacts_dir is not None
            ),
            json_writer=cls._write_json,
        ).compose_combined(
            output_dir=Path(output_dir),
            manifest=manifest,
            current_options_dir=options_artifacts_dir,
            fallback_options_dir=fallback_options_artifacts_dir,
            market_metadata_path=(Path(output_dir) / cls._market_metadata_path("US")),
        )
        warnings.extend(options_result.warnings)
        cot_result = StaticCotSection(
            enabled=(
                cot_artifacts_dir is not None
                or fallback_cot_artifacts_dir is not None
            )
        ).compose_combined(
            output_dir=Path(output_dir),
            current_cot_dir=cot_artifacts_dir,
            fallback_cot_dir=fallback_cot_artifacts_dir,
            global_assets=manifest.setdefault("assets", {}),
        )
        warnings.extend(cot_result.warnings)
        cls._write_json(Path(output_dir) / "manifest.json", manifest)
        cls.assert_live_only_isolation(Path(output_dir))
        return StaticSiteExportResult(
            output_dir=combined.output_dir,
            generated_at=combined.generated_at,
            as_of_date=combined.as_of_date,
            warnings=tuple(warnings),
            manifest=manifest,
        )

    def _export_market_bundle(
        self,
        *,
        db: Session,
        output_dir: Path,
        market: str,
        generated_at: str,
        warnings: list[str],
        feature_run_id: int | None = None,
    ) -> dict[str, Any]:
        latest_run = self._resolve_static_feature_run(
            db,
            market=market,
            feature_run_id=feature_run_id,
        )
        if latest_run is None:
            raise NoPublishedStaticMarketArtifact(
                f"No published feature run is available for static-site export market {market}",
                markets=(market,),
            )
        opportunity_state_available = config_has_opportunity_state_materialization(
            latest_run.config_json
        )

        formula_version = BALANCED_RS_FORMULA_VERSION
        # Rejects a run without a complete balanced RS identity before any
        # scan rows are exported.
        resolve_feature_run_rs_identity(latest_run, ranking_date=latest_run.as_of_date)

        path_prefix = Path("markets") / market.lower()
        scan_rows, filter_options = self._load_scan_export_source(db, latest_run)
        scan_manifest, serialized_rows = self._export_scan_bundle(
            db=db,
            output_dir=output_dir,
            generated_at=generated_at,
            run=latest_run,
            rows=scan_rows,
            filter_options=filter_options,
            path_prefix=path_prefix,
            market=market,
        )
        # The rest of the market reads serialized_rows; free the loaded rows
        # before the Group and RRG queries.
        del scan_rows
        groups_payload = self._build_optional_section_payload(
            section=f"{market} groups",
            warnings=warnings,
            generated_at=generated_at,
            expected_as_of_date=latest_run.as_of_date,
            build=lambda: self._build_groups_payload(
                db=db,
                generated_at=generated_at,
                expected_as_of_date=latest_run.as_of_date,
                market=market,
                latest_run=latest_run,
                formula_version=formula_version,
                serialized_rows=serialized_rows,
            ),
        )
        rrg_payload = self._build_optional_section_payload(
            section=f"{market} rrg",
            warnings=warnings,
            generated_at=generated_at,
            expected_as_of_date=latest_run.as_of_date,
            build=lambda: self._rrg_payload_source.build(
                db=db,
                generated_at=generated_at,
                expected_as_of_date=latest_run.as_of_date,
                market=market,
                formula_version=formula_version,
            ),
        )
        chart_manifest = self._export_chart_bundle(
            output_dir=output_dir,
            generated_at=generated_at,
            run=latest_run,
            rows=(),
            serialized_rows=serialized_rows,
            path_prefix=path_prefix,
            groups_payload=groups_payload,
            preset_screens=scan_manifest.get("preset_screens"),
        )
        breadth_payload = self._build_optional_section_payload(
            section=f"{market} breadth",
            warnings=warnings,
            generated_at=generated_at,
            expected_as_of_date=latest_run.as_of_date,
            build=lambda: self._build_breadth_payload(
                db=db,
                generated_at=generated_at,
                expected_as_of_date=latest_run.as_of_date,
                market=market,
            ),
        )
        home_payload = self._build_home_payload(
            db=db,
            generated_at=generated_at,
            latest_run=latest_run,
            market=market,
            scan_manifest=scan_manifest,
            breadth_payload=breadth_payload,
            groups_payload=groups_payload,
            serialized_rows=serialized_rows,
            chart_manifest=chart_manifest,
        )
        contributor_calculation_signatures = breadth_payload.pop(
            "_contributor_calculation_signatures",
            None,
        )

        scan_manifest["charts"] = {
            "path": chart_manifest["path"],
            "limit": chart_manifest["limit"],
            "symbols_total": chart_manifest["symbols_total"],
            "available": chart_manifest["available"],
        }
        self._write_json(
            output_dir / path_prefix / "scan" / "manifest.json", scan_manifest
        )

        skipped_chart_symbols = chart_manifest.get("skipped_symbols") or []
        if skipped_chart_symbols:
            preview = ", ".join(skipped_chart_symbols[:5])
            warnings.append(
                f"Static charts skipped {len(skipped_chart_symbols)} {market} symbols without cached "
                f"{STATIC_CHART_PERIOD} price history"
                + (f": {preview}" if preview else "")
            )

        breadth_path = path_prefix / "breadth.json"
        groups_path = path_prefix / "groups.json"
        groups_rrg_path = path_prefix / "groups_rrg.json"
        home_path = path_prefix / "home.json"
        rrg_available = bool(rrg_payload.get("available", False))
        self._write_json(output_dir / breadth_path, breadth_payload)
        self._write_json(output_dir / groups_path, groups_payload)
        self._write_json(output_dir / home_path, home_payload)

        assets: dict[str, Any] = {
            "charts": {
                "path": chart_manifest["path"],
                "limit": chart_manifest["limit"],
                "symbols_total": chart_manifest["symbols_total"],
            },
        }
        matrix_asset = export_group_matrix(
            db, output_dir=output_dir, market=market,
            feature_run_id=latest_run.id, generated_at=generated_at,
        )
        if matrix_asset is not None:
            assets["groups_matrix"] = matrix_asset
        breadth_contributor_asset = self._export_breadth_contributors(
            db=db,
            output_dir=output_dir,
            path_prefix=path_prefix,
            breadth_payload=breadth_payload,
            expected_calculation_signatures=contributor_calculation_signatures,
            market=market,
            warnings=warnings,
        )
        if breadth_contributor_asset is not None:
            assets["breadth_contributors"] = breadth_contributor_asset
        # Only publish the RRG asset/file for markets that actually have it, so
        # the static page hides the RRG toggle (gated on assets.groups_rrg.path)
        # instead of offering an empty view that triggers a wasted fetch.
        if rrg_available:
            self._write_json(output_dir / groups_rrg_path, rrg_payload)
            assets["groups_rrg"] = {"path": groups_rrg_path.as_posix()}

        return {
            "market": market,
            "display_name": STATIC_MARKET_DISPLAY.get(market, market),
            "feature_run_id": latest_run.id,
            "as_of_date": latest_run.as_of_date.isoformat(),
            "rs_formula_version": formula_version,
            "market_rs_run_id": scan_manifest.get(
                "market_rs_run_id",
                groups_payload.get("market_rs_run_id"),
            ),
            "rs_as_of_date": scan_manifest.get(
                "rs_as_of_date",
                groups_payload.get(
                    "rs_as_of_date",
                    latest_run.as_of_date.isoformat(),
                ),
            ),
            "rs_universe_size": scan_manifest.get(
                "rs_universe_size",
                groups_payload.get("rs_universe_size"),
            ),
            "features": {
                "scan": True,
                "opportunity_state": opportunity_state_available,
                "breadth": bool(breadth_payload.get("available", True)),
                "groups": bool(groups_payload.get("available", False)),
                "rrg": rrg_available,
                "charts": bool(chart_manifest.get("available", False)),
            },
            "pages": {
                "home": {"path": home_path.as_posix()},
                "scan": {"path": (path_prefix / "scan" / "manifest.json").as_posix()},
                "breadth": {"path": breadth_path.as_posix()},
                "groups": {"path": groups_path.as_posix()},
            },
            "assets": assets,
            "freshness": home_payload.get("freshness", {}),
        }

    def _export_breadth_contributors(
        self,
        *,
        db: Session,
        output_dir: Path,
        path_prefix: Path,
        breadth_payload: dict[str, Any],
        market: str,
        warnings: list[str],
        expected_calculation_signatures: dict[str, str] | None = None,
    ) -> dict[str, str] | None:
        try:
            return self._breadth_contributor_exporter.export(
                db,
                output_dir,
                path_prefix,
                breadth_payload,
                expected_calculation_signatures,
            )
        except StaticBreadthContributorUnavailable as exc:
            warning = f"Static breadth contributor data unavailable for {market}: {exc}"
            logger.warning(warning)
            warnings.append(warning)
            return None

    def _build_groups_payload(
        self,
        *,
        db: Session,
        generated_at: str,
        expected_as_of_date: date,
        market: str,
        latest_run: FeatureRun,
        formula_version: str,
        serialized_rows: list[dict[str, Any]],
    ) -> dict[str, Any]:
        return self._group_section_builder.build(
            db=db,
            generated_at=generated_at,
            identity=GroupSnapshotIdentity(
                market, expected_as_of_date, formula_version
            ),
            latest_run=latest_run,
            serialized_rows=serialized_rows,
        )

    def _export_chart_bundle(self, **kwargs) -> dict[str, Any]:
        return self._chart_exporter.export(**kwargs)

    def _build_breadth_payload(self, **kwargs) -> dict[str, Any]:
        market = str(kwargs.get("market") or STATIC_DEFAULT_MARKET).upper()
        market_profile = _MARKET_CATALOG.get(market)
        if not market_profile.capabilities.breadth:
            raise StaticSiteSectionUnavailableError(
                section="breadth",
                reason=f"Market {market} does not support breadth.",
            )
        kwargs["market"] = market
        if kwargs.get("serialized_rows") is not None and kwargs.get("db") is None:
            with self._session_factory() as db:
                return self._breadth_builder.build(db=db, **kwargs)
        return self._breadth_builder.build(**kwargs)

    @staticmethod
    def _market_metadata_path(market: str) -> Path:
        return static_market_metadata_path(market)

    def _write_market_metadata(
        self,
        *,
        output_dir: Path,
        generated_at: str,
        market: str,
        entry: dict[str, Any],
        warnings: list[str],
    ) -> None:
        write_static_market_metadata(
            output_dir=output_dir,
            generated_at=generated_at,
            market=market,
            entry=entry,
            warnings=warnings,
            json_writer=self._write_json,
        )

    @staticmethod
    def _build_manifest(
        *,
        market_entries: dict[str, dict[str, Any]],
        generated_at: str,
        warnings: list[str],
        global_assets: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        return build_static_site_manifest(
            market_entries=market_entries,
            generated_at=generated_at,
            warnings=warnings,
            supported_markets=STATIC_SUPPORTED_MARKETS,
            default_market=STATIC_DEFAULT_MARKET,
            global_assets=global_assets,
        )

    def _build_optional_section_payload(
        self,
        *,
        section: str,
        warnings: list[str],
        generated_at: str,
        expected_as_of_date: date,
        build,
    ) -> dict[str, Any]:
        try:
            return build()
        except (
            StaticGroupsRRGUnavailableError,
            StaticSiteSectionUnavailableError,
        ) as exc:
            warnings.append(
                f"Static {section} data unavailable for {expected_as_of_date.isoformat()}: {exc.reason}"
            )
            return self._build_unavailable_payload(
                generated_at=generated_at,
                expected_as_of_date=expected_as_of_date,
                message=exc.reason,
            )

    @staticmethod
    def _build_unavailable_payload(
        *,
        generated_at: str,
        expected_as_of_date: date,
        message: str,
    ) -> dict[str, Any]:
        return {
            "schema_version": STATIC_SITE_SCHEMA_VERSION,
            "generated_at": generated_at,
            "available": False,
            "expected_as_of_date": expected_as_of_date.isoformat(),
            "message": message,
            "payload": {},
        }

    def _get_latest_published_run(
        self, db: Session, market: str | None = None
    ) -> FeatureRun | None:
        normalized_market = market.upper() if market is not None else None
        pointer_key = (
            f"latest_published_market:{normalized_market}"
            if market is not None
            else "latest_published"
        )
        pointer = (
            db.query(FeatureRunPointer)
            .filter(FeatureRunPointer.key == pointer_key)
            .first()
        )
        if pointer is not None:
            run = db.query(FeatureRun).filter(FeatureRun.id == pointer.run_id).first()
            if (
                run is not None
                and run.status == "published"
                and (
                    normalized_market is None
                    or feature_run_market(run) == normalized_market
                )
            ):
                return run

        query = (
            db.query(FeatureRun)
            .filter(FeatureRun.status == "published")
            .order_by(FeatureRun.published_at.desc(), FeatureRun.id.desc())
        )
        if market is None:
            return query.first()
        for run in query.all():
            if feature_run_market(run) == normalized_market:
                return run
        return None

    def _resolve_static_feature_run(
        self,
        db: Session,
        *,
        market: str,
        feature_run_id: int | None,
    ) -> FeatureRun | None:
        normalized_market = str(market or "").strip().upper()
        if feature_run_id is None:
            return self._get_latest_published_run(db, market=normalized_market)
        run = db.get(FeatureRun, int(feature_run_id))
        if run is None:
            raise NoPublishedStaticMarketArtifact(
                f"Feature run {feature_run_id} does not exist for static market {normalized_market}",
                markets=(normalized_market,),
            )
        if run.status != "published":
            raise NoPublishedStaticMarketArtifact(
                f"Feature run {feature_run_id} is not published for static market {normalized_market}",
                markets=(normalized_market,),
            )
        if feature_run_market(run) != normalized_market:
            raise NoPublishedStaticMarketArtifact(
                f"Feature run {feature_run_id} is not scoped to static market {normalized_market}",
                markets=(normalized_market,),
            )
        return run

    def _load_scan_export_rows(
        self,
        db: Session,
        run: FeatureRun,
        *,
        include_sparklines: bool,
    ) -> list[Any]:
        repo = SqlFeatureStoreRepository(db)
        return repo.query_all_as_scan_results(
            run.id,
            FilterExpression(),
            SortSpec(field="composite_score", order=SortOrder.DESC),
            include_sparklines=include_sparklines,
            include_setup_payload=False,
        )

    def _load_scan_export_source(
        self, db: Session, run: FeatureRun
    ) -> tuple[list[Any], Any]:
        repo = SqlFeatureStoreRepository(db)
        rows = self._load_scan_export_rows(
            db,
            run,
            include_sparklines=True,
        )
        filter_options = repo.get_filter_options_for_run(run.id)
        return rows, filter_options

    def _export_scan_bundle(
        self,
        *,
        db: Session,
        output_dir: Path,
        generated_at: str,
        run: FeatureRun,
        rows: list[Any] | None = None,
        filter_options: Any | None = None,
        path_prefix: Path | None = None,
        market: str | None = None,
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        if rows is None or filter_options is None:
            rows, filter_options = self._load_scan_export_source(db, run)
        exported = self._scan_bundle_exporter.export_scan_bundle(
            StaticScanBundleRequest(
                output_dir=output_dir,
                generated_at=generated_at,
                run=run,
                rows=rows,
                filter_options=filter_options,
                path_prefix=path_prefix,
                market=market,
                row_serializer=self._serialize_scan_row,
                chunk_size=SCAN_CHUNK_SIZE,
            )
        )
        return exported.manifest, list(exported.serialized_rows)

    def _build_home_payload(
        self,
        *,
        db: Session,
        generated_at: str,
        latest_run: FeatureRun,
        market: str,
        scan_manifest: dict[str, Any],
        breadth_payload: dict[str, Any],
        groups_payload: dict[str, Any],
        serialized_rows: list[dict[str, Any]] | None = None,
        chart_manifest: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        key_markets = build_key_market_entries(
            db,
            market,
            as_of_date=latest_run.as_of_date,
        )
        top_groups = (
            ((groups_payload.get("payload") or {}).get("rankings") or {}).get(
                "rankings"
            )
            or []
        )[:10]

        breadth_current = ((breadth_payload.get("payload") or {}).get("current")) or {}
        exposure_payload = build_exposure_payload(
            db, market, as_of_date=latest_run.as_of_date
        )
        exposure_date = (
            exposure_payload.get("date") if isinstance(exposure_payload, dict) else None
        )
        snapshot_date = latest_run.as_of_date.isoformat()
        market_entry = get_market_catalog().get(market)
        breadth_date = breadth_current.get("date")
        groups_date = ((groups_payload.get("payload") or {}).get("rankings") or {}).get(
            "date"
        )
        freshness = build_snapshot_freshness(
            base_freshness={
                "scan_run_id": latest_run.id,
                "scan_as_of_date": snapshot_date,
                "scan_published_at": coerce_datetime(latest_run.published_at),
            },
            anchor=latest_run.as_of_date,
            market_timezone=market_entry.display_timezone,
            section_dates=SnapshotSectionDates.from_raw(
                breadth=breadth_date,
                groups=groups_date,
                exposure=exposure_date,
            ),
            key_markets=key_markets,
            groups_applicable=market_entry.capabilities.group_rankings,
        )

        payload = {
            "schema_version": STATIC_SITE_SCHEMA_VERSION,
            "generated_at": generated_at,
            "as_of_date": snapshot_date,
            "market": market,
            "market_display_name": STATIC_MARKET_DISPLAY.get(market, market),
            "freshness": freshness,
            "key_markets": key_markets,
            "market_health_exposure": exposure_payload,
            "scan_summary": {
                "run_id": latest_run.id,
                "rows_total": scan_manifest.get("rows_total", 0),
                "default_filtered_rows_total": scan_manifest.get(
                    "default_filtered_rows_total", 0
                ),
                "top_results": scan_manifest.get("preview_rows", []),
            },
            "top_groups": top_groups,
        }
        earnings_calendar = self._build_earnings_calendar(
            db, market=market, as_of_date=latest_run.as_of_date
        )
        if earnings_calendar is not None:
            payload["earnings_calendar"] = earnings_calendar
        if serialized_rows is not None:
            payload["dashboard_sections"] = build_dashboard_sections(
                serialized_rows=serialized_rows,
                scan_manifest=scan_manifest,
                chart_entries=(chart_manifest or {}).get("entries") or (),
            )
        return payload

    @staticmethod
    def _build_earnings_calendar(
        db: Session, *, market: str, as_of_date: date
    ) -> dict[str, Any] | None:
        """This and next workweek of expected reporters, or None when both are empty."""
        weeks = []
        anchor = as_of_date
        for _ in range(2):
            week = get_weekly_earnings_calendar(
                db,
                market=market,
                week_start=anchor,
                limit_per_day=_STATIC_EARNINGS_PER_DAY,
                reference_date=as_of_date,
            )
            # Watchlists belong to the operator; the static site is public.
            weeks.append(week.model_dump(mode="json", include=_STATIC_EARNINGS_FIELDS))
            anchor = week.week_start + timedelta(days=7)
        if not any(week["total"] for week in weeks):
            return None
        return {"weeks": weeks}

    def _serialize_scan_row(self, row) -> dict[str, Any]:
        return self._scan_bundle_exporter.serialize_scan_row(row)

    @staticmethod
    def resolve_static_default_filters(
        market: str | None,
    ) -> dict[str, int | None]:
        return StaticScanBundleExporter.resolve_static_default_filters(market)

    @staticmethod
    def _apply_static_default_filters(
        rows: list[dict[str, Any]],
        *,
        default_filters: dict[str, int | None] | None = None,
    ) -> list[dict[str, Any]]:
        return StaticScanBundleExporter.apply_static_default_filters(
            rows,
            default_filters=default_filters,
        )

    @staticmethod
    def _write_json(path: Path, payload: dict[str, Any]) -> None:
        write_isolated_json(path, payload)

    @staticmethod
    def assert_live_only_isolation(output_dir: Path) -> None:
        assert_live_only_static_isolation(output_dir)
